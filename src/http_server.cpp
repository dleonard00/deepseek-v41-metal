// Native C++20 Bare-Metal Metal 4.1 + NAX HTTP/SSE Server for DeepSeek-V4.1-Flash-1214 (M5 Ultra).
// Zero Python in the hot loop; direct POSIX sockets + TCP_NODELAY; O(1) UTF-8 streaming detokenizer;
// 0-ULP bit-exact 128K tail-edit multi-checkpoint prefix cache; 8-slot batched DSpark (M_tot <= 32);
// 100% OpenAI /v1/chat/completions + /v1/completions + Anthropic /v1/messages (NS & SSE) + /v1/models + /health parity.

#include <arpa/inet.h>
#include <dispatch/dispatch.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <list>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "engine.hpp"
#include "json_mini.hpp"
#include "mm_sidecar_client.hpp"
#include "tokenizer_bpe.hpp"

using namespace ds41;

static std::atomic<bool> g_shutdown{false};
static int g_listen_fd = -1;

static void handle_sig(int) {
    g_shutdown.store(true);
    if (g_listen_fd >= 0) {
        ::shutdown(g_listen_fd, SHUT_RDWR);
        ::close(g_listen_fd);
        g_listen_fd = -1;
    }
}

static uint64_t hash_tokens(const int32_t* p, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)(uint32_t)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static std::string make_id(const char* prefix) {
    static std::atomic<uint64_t> seq{1};
    uint64_t s = seq.fetch_add(1, std::memory_order_relaxed);
    uint64_t t = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
    char buf[64];
    snprintf(buf, sizeof(buf), "%s%08llx%08llx", prefix, (unsigned long long)(t & 0xFFFFFFFFull), (unsigned long long)s);
    return std::string(buf);
}

struct TokenEvent {
    bool is_error = false;
    std::string error_msg;
    int32_t token_id = 0;
    int cached_tokens = 0;
    int finish_reason = 0; // 0=none, 1=stop, 2=length
};

struct GenRequest {
    std::string req_id;
    std::vector<int32_t> prompt_ids;
    int max_tokens = 1024;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    std::vector<std::string> stop_strings;
    bool start_in_thinking = false;
    bool no_dspark = false;

    // Optional multimodal prefill payload (empty for text-only requests!)
    bool is_multimodal = false;
    std::vector<int32_t>  mm_positions;
    std::vector<uint16_t> mm_embeds_bf16;
    std::vector<uint8_t>  mm_token_types;

    // Output queue (lock + cv, zero asyncio overhead!)
    std::mutex q_mtx;
    std::condition_variable q_cv;
    std::deque<TokenEvent> out_q;
    std::atomic<bool> cancelled{false};

    // Scheduler internal state
    int slot = -1;
    int cached_tokens = 0;
    std::vector<int32_t> gen_ids;
    int prev_keep = 0;
    int prev_tap_off = 0;
    int pld_cooldown = 0;
    int pld_streak = 0;
    uint64_t rng_state = 0;
    double cal_num[5] = {2.0, 2.0, 2.0, 2.0, 2.0};
    double cal_den[5] = {2.0, 2.0, 2.0, 2.0, 2.0};

    void init_rng_and_cal() {
        static std::atomic<uint64_t> seed_ctr{0x9E3779B97F4A7C15ull};
        uint64_t t = (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count();
        rng_state = t ^ (seed_ctr.fetch_add(0xBF58476D1CE4E5B9ull) * 0x94D049BB133111EBull);
        if (rng_state == 0) rng_state = 0x9E3779B97F4A7C15ull;
        if (temperature > 0.0f) {
            double init_n[5] = {1.5, 1.4, 1.3, 1.2, 1.1};
            for (int i = 0; i < 5; ++i) { cal_num[i] = init_n[i]; cal_den[i] = 2.0; }
        }
    }

    void push_event(TokenEvent ev) {
        {
            std::lock_guard<std::mutex> lk(q_mtx);
            out_q.push_back(std::move(ev));
        }
        q_cv.notify_one();
    }

    bool pop_event(TokenEvent& out) {
        std::unique_lock<std::mutex> lk(q_mtx);
        q_cv.wait(lk, [&]() { return !out_q.empty() || cancelled.load() || g_shutdown.load(); });
        if (out_q.empty()) return false;
        out = std::move(out_q.front());
        out_q.pop_front();
        return true;
    }

    // Timed pop for SSE keepalives during long 262K prefills
    bool pop_event_for(TokenEvent& out, int timeout_ms, bool& timed_out) {
        timed_out = false;
        std::unique_lock<std::mutex> lk(q_mtx);
        bool ready = q_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() {
            return !out_q.empty() || cancelled.load() || g_shutdown.load();
        });
        if (!ready) {
            timed_out = true;
            return true;
        }
        if (out_q.empty()) return false;
        out = std::move(out_q.front());
        out_q.pop_front();
        return true;
    }
};

struct PrefixEntry {
    std::vector<int32_t> tokens;
    uint64_t h = 0;
    int pidx = -1;
    bool encoder_only = false;
};

// Move 37 R10: Deferred Post-TTFT Zero-Cost Exact-Repeat Cache (< 2 ms warm TTFT, 0-ULP bit-exact!)
struct ExactRepeatSnap {
    bool valid = false;
    uint64_t hash = 0;
    std::vector<int32_t> tokens;
    int pos = 0;
    int comp_len[KV_SRC_COUNT] = {0, 0, 0, 0};
    int64_t engram_hist[3] = {-1, -1, -1};
    int dspark_offset = 0;
    int32_t greedy_tok0 = 0;
    std::vector<float> logits_row;      // [VOCAB_SIZE] = 517 KB (exact T>0 support!)
    std::vector<float> carry_kv[3];     // [512] F32 when pos % 2 == 1
    std::vector<float> carry_g[3];      // [512] F32 when pos % 2 == 1
    std::vector<uint8_t> dspark_kv;     // 3 * 128 * 512 * 2 = 384 KB
};

class NativeScheduler {
public:
    Engine& eng;
    std::string model_id;
    double ready_s = 0.0;

    std::mutex pend_mtx;
    std::condition_variable pend_cv;
    std::deque<std::shared_ptr<GenRequest>> pending;
    std::atomic<uint32_t> inflight_tok{0};
    std::atomic<bool> clear_cache_req{false};
    std::atomic<bool> stop_flag{false};
    std::thread worker;

    // 0-ULP Bit-Exact Multi-Checkpoint Tail-Edit LRU Prefix Cache + Live-Slot Sub-Prefix + Deferred Exact-Repeat Cache
    std::list<PrefixEntry> prefix_lru;
    static constexpr size_t MAX_PREFIX_ENTRIES = (size_t)MAX_PREFIX_SLOTS;
    std::vector<int32_t> slot_tokens[MAX_SLOTS];
    int slot_dec_valid_from[MAX_SLOTS] = {};
    ExactRepeatSnap exact_snap[MAX_SLOTS];

    // Recalibrated M5 Ultra R10 measured DSpark EMA timings (ms)
    double t_ver_ema[7] = {0.0, 21.0, 26.0, 30.6, 35.0, 39.2, 43.2};
    double t_drf_ema = 2.6;
    // Move 37 R10 HETERO_BATCH concave per-B_tot (1..256) verification latency curve (ms)
    double t_ver_bt_ema[MAX_M_VERIFY + 1] = {};
    double t_drf_batch_ema = 3.5;

    // Telemetry
    std::atomic<uint64_t> total_cycles{0};
    std::atomic<uint64_t> total_proposed{0};
    std::atomic<uint64_t> total_accepted{0};
    std::atomic<uint64_t> total_emitted{0};
    std::atomic<uint64_t> total_pld_hits{0};

    NativeScheduler(Engine& e, std::string mid, double rs)
        : eng(e), model_id(std::move(mid)), ready_s(rs) {
        // Initialize concave coupon-collector MoE verify latency table (ms) for M_tot = 1..256
        // Calibrated to R10 M5 Ultra 80C 3-Way Wave MoE + 9 KiB BM=64 dense (M=64 ~144ms, M=128 ~177ms, M=192 ~192ms, M=256 ~211ms!)
        t_ver_bt_ema[0] = 0.0;
        for (int b = 1; b <= MAX_M_VERIFY; ++b) {
            double exp_e = 384.0 * (1.0 - std::pow(378.0 / 384.0, (double)b));
            if (b <= 64) {
                double dense_adj = (b > 32) ? 0.62 : 0.78;
                t_ver_bt_ema[b] = 15.5 + dense_adj * exp_e;
            } else if (b <= 128) {
                t_ver_bt_ema[b] = 144.0 + (177.0 - 144.0) * (double)(b - 64) / 64.0;
            } else if (b <= 192) {
                t_ver_bt_ema[b] = 177.0 + (192.0 - 177.0) * (double)(b - 128) / 64.0;
            } else {
                t_ver_bt_ema[b] = 192.0 + (211.0 - 192.0) * (double)(b - 192) / 64.0;
            }
        }
        worker = std::thread([this]() { run_loop(); });
    }

    ~NativeScheduler() { shutdown(); }

    void shutdown() {
        stop_flag.store(true);
        pend_cv.notify_all();
        if (worker.joinable()) worker.join();
        for (auto& e : prefix_lru) {
            if (e.pidx >= 0) eng.free_prefix_gpu(e.pidx);
        }
        prefix_lru.clear();
    }

    void submit(std::shared_ptr<GenRequest> req, bool release_tok = false) {
        {
            std::lock_guard<std::mutex> lk(pend_mtx);
            pending.push_back(std::move(req));
            if (release_tok) inflight_tok.fetch_sub(1, std::memory_order_acq_rel);
        }
        pend_cv.notify_one();
    }

    // Move 37 R8 Escalating N-Gram Prompt-Lookup Hybrid (PLD) with Edit-Boundary >=10-Gram Cooldown Bypass!
    // Scans prompt_ids + gen_ids (up to 32K lookback) for exact min_ng-gram suffix match; strictly lossless greedy!
    static int try_prompt_lookup_r5(const std::vector<int32_t>& prompt_ids,
                                    const std::vector<int32_t>& gen_ids,
                                    int max_k, int32_t* out_toks, int min_ng = 8) {
        if (max_k < 3) return 0;
        const size_t np = prompt_ids.size();
        const size_t ng_gen = gen_ids.size();
        const size_t total = np + ng_gen;
        if (total < 64u || total <= (size_t)min_ng + 2u) return 0;
        auto tok_at = [&](size_t idx) -> int32_t {
            return (idx < np) ? prompt_ids[idx] : gen_ids[idx - np];
        };
        const int32_t last0 = tok_at(total - 1u);
        const int32_t last1 = tok_at(total - 2u);
        const size_t min_pos_base = (total > 32768u) ? (total - 32768u) : 0u;
        const int ng = std::max(6, min_ng);
        const size_t lo = std::max(min_pos_base, (size_t)(ng - 1));
        for (size_t pos = total - 2u; pos >= lo; --pos) {
            if (tok_at(pos) == last0 && tok_at(pos - 1u) == last1) {
                bool ok = true;
                for (int j = 2; j < ng; ++j) {
                    if (tok_at(pos - (size_t)j) != tok_at(total - 1u - (size_t)j)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    size_t avail = total - 1u - pos;
                    int k = (int)std::min<size_t>((size_t)max_k, avail);
                    if (k >= 3) {
                        for (int i = 0; i < k; ++i) out_toks[i] = tok_at(pos + 1u + (size_t)i);
                        return k;
                    }
                }
            }
            if (pos == lo) break;
        }
        return 0;
    }

    // Find longest 0-ULP valid cached prefix:
    // - Full checkpoint (!encoder_only): requires kl < N (at least 1 suffix token)
    // - Encoder-only checkpoint (encoder_only): requires kl <= N - 128 (so CED tail=128 completely refills L21..39 + dspark_kv!)
    std::pair<int, int> find_best_prefix(const std::vector<int32_t>& prompt_ids, bool& out_is_enc_only) {
        out_is_enc_only = false;
        size_t n = prompt_ids.size();
        if (n <= 1 || prefix_lru.empty()) return {-1, 0};

        auto best_it = prefix_lru.end();
        size_t best_len = 0;
        for (auto it = prefix_lru.begin(); it != prefix_lru.end(); ++it) {
            size_t kl = it->tokens.size();
            if (kl <= best_len) continue;
            if (it->encoder_only) {
                if (kl + (size_t)SWA_WIN > n) continue; // MUST leave >= 128 tokens for 0-ULP bit-exact CED tail!
            } else {
                if (kl >= n) continue;
            }
            if (std::memcmp(prompt_ids.data(), it->tokens.data(), kl * sizeof(int32_t)) == 0) {
                best_len = kl;
                best_it = it;
            }
        }
        if (best_it != prefix_lru.end()) {
            int pidx = best_it->pidx;
            out_is_enc_only = best_it->encoder_only;
            prefix_lru.splice(prefix_lru.begin(), prefix_lru, best_it); // MRU
            return {pidx, (int)best_len};
        }
        return {-1, 0};
    }

    void save_prefix_at(int slot, int target_pos, const std::vector<int32_t>& prompt_ids, bool encoder_only) {
        if (target_pos < 32 || target_pos > (int)prompt_ids.size()) return;
        uint64_t h = hash_tokens(prompt_ids.data(), (size_t)target_pos);
        for (auto it = prefix_lru.begin(); it != prefix_lru.end(); ++it) {
            if (it->h == h && it->tokens.size() == (size_t)target_pos &&
                std::memcmp(it->tokens.data(), prompt_ids.data(), (size_t)target_pos * sizeof(int32_t)) == 0) {
                // Upgrade encoder_only -> full if saving full at same pos
                if (it->encoder_only && !encoder_only) {
                    eng.free_prefix_gpu(it->pidx);
                    prefix_lru.erase(it);
                    break;
                }
                prefix_lru.splice(prefix_lru.begin(), prefix_lru, it);
                return;
            }
        }
        while (prefix_lru.size() >= MAX_PREFIX_ENTRIES) {
            eng.free_prefix_gpu(prefix_lru.back().pidx);
            prefix_lru.pop_back();
        }
        int32_t last3[3] = {
            target_pos >= 3 ? prompt_ids[(size_t)(target_pos - 3)] : -1,
            target_pos >= 2 ? prompt_ids[(size_t)(target_pos - 2)] : -1,
            target_pos >= 1 ? prompt_ids[(size_t)(target_pos - 1)] : -1,
        };
        int pidx = eng.save_prefix_gpu_at(slot, target_pos, last3, encoder_only);
        if (pidx >= 0) {
            PrefixEntry e;
            e.tokens.assign(prompt_ids.begin(), prompt_ids.begin() + target_pos);
            e.h = h;
            e.pidx = pidx;
            e.encoder_only = encoder_only;
            prefix_lru.push_front(std::move(e));
        }
    }

    void flush_pending_dspark(std::vector<std::shared_ptr<GenRequest>>& active) {
        for (auto& r : active) {
            if (r->prev_keep > 0) {
                eng.dspark_append_context(r->slot, r->prev_keep, r->prev_tap_off);
                r->prev_keep = 0;
                r->prev_tap_off = 0;
            }
        }
    }

    // Move 37 R8: Zero-Copy Live-Slot Exact Sub-Prefix Match (0 GPU blits, arbitrary even edit offset!)
    bool find_live_slot_subprefix(const std::vector<int32_t>& prompt_ids, int need_seq,
                                  const std::vector<int>& free_slots,
                                  int& out_slot_idx_in_free, int& out_match_len, bool& out_enc_only) const {
        out_slot_idx_in_free = -1;
        out_match_len = 0;
        out_enc_only = false;
        const int n = (int)prompt_ids.size();
        if (n < 64) return false;
        for (size_t fi = 0; fi < free_slots.size(); ++fi) {
            int s = free_slots[fi];
            if (s < 0 || s >= MAX_SLOTS || !eng.slots[s].allocated) continue;
            const auto& sl = eng.slots[s];
            if (need_seq > sl.max_seq) continue;
            const auto& stoks = slot_tokens[s];
            if (stoks.size() < 64 || sl.pos < 64) continue;
            int lim = std::min({(int)stoks.size(), sl.pos, n - 1});
            int m = 0;
            while (m < lim && stoks[(size_t)m] == prompt_ids[(size_t)m]) ++m;
            int m_even = m & ~1;
            if (m_even < 64) continue;
            // Ring buffer integrity check: [m_even - 128 .. m_even - 1] must still be live in sl.kv_win!
            if ((sl.pos - m_even) > (sl.win_cap - SWA_WIN)) continue;
            bool enc_only = false;
            if (m_even >= slot_dec_valid_from[s] && (n - m_even) >= 1) {
                // All 40 layers are 100% 0-ULP live in sl.kv_win[0..39] + sl.kv_comp!
                // If rem < SWA_WIN and we rolled back past the end of prompt, prefer enc_only only when rem >= SWA_WIN;
                // for rem < SWA_WIN with m_even >= slot_dec_valid_from[s], target L0..39 is 0-ULP exact!
                enc_only = false;
            } else if ((n - m_even) >= SWA_WIN) {
                enc_only = true;
            } else {
                // Roll back to n - SWA_WIN (even) if still inside ring buffer so CED tail=128 refills L21..39 0-ULP!
                int cand = (n - SWA_WIN) & ~1;
                if (cand >= 64 && cand <= m_even && (sl.pos - cand) <= (sl.win_cap - SWA_WIN)) {
                    m_even = cand;
                    enc_only = true;
                } else {
                    continue;
                }
            }
            if (m_even > out_match_len) {
                out_match_len = m_even;
                out_slot_idx_in_free = (int)fi;
                out_enc_only = enc_only;
            }
        }
        return out_slot_idx_in_free >= 0;
    }

    int pop_eligible_slot(std::vector<int>& free_slots, int need_seq, int prompt_len) const {
        bool need_tier0 = (need_seq > MAX_SEQ_LAZY)  || (prompt_len > (WIN_CAP_LAZY  - SWA_WIN));
        bool need_tier1 = (need_seq > MAX_SEQ_TIER2) || (prompt_len > (WIN_CAP_TIER2 - SWA_WIN));
        // Always prefer lowest eligible slot index: c1..c4 stay in eager 0..3 (+0.00 GiB),
        // c5..c16 grow into Tier 1 (16K), c17..c64 grow into Tier 2 (4K, ~14.6 MiB/slot)!
        int best_fi = -1;
        for (size_t i = 0; i < free_slots.size(); ++i) {
            int s = free_slots[i];
            if (need_tier0 && s >= EAGER_SLOTS) continue;
            if (need_tier1 && s >= TIER1_END) continue;
            if (best_fi < 0 || s < free_slots[(size_t)best_fi]) best_fi = (int)i;
        }
        if (best_fi < 0) return -1;
        int slot = free_slots[(size_t)best_fi];
        free_slots.erase(free_slots.begin() + best_fi);
        return slot;
    }

    // Move 37 R10: Deferred Post-TTFT Zero-Cost Exact-Repeat Cache lookup (0 GPU dispatches -> < 2 ms warm TTFT!)
    int find_exact_repeat_slot(const std::vector<int32_t>& prompt_ids, int need_seq,
                               const std::vector<int>& free_slots) const {
        const int n = (int)prompt_ids.size();
        if (n < 16) return -1;
        const uint64_t h = hash_tokens(prompt_ids.data(), (size_t)n);
        for (size_t fi = 0; fi < free_slots.size(); ++fi) {
            int s = free_slots[fi];
            if (s < 0 || s >= MAX_SLOTS || !eng.slots[s].allocated) continue;
            const auto& es = exact_snap[s];
            if (!es.valid || es.pos != n || es.hash != h) continue;
            const auto& sl = eng.slots[s];
            if (need_seq > sl.max_seq) continue;
            if (sl.pos < n || (sl.pos - n) > (sl.win_cap - SWA_WIN)) continue;
            if (slot_dec_valid_from[s] > std::max(0, n - SWA_WIN)) continue;
            if (es.tokens.size() == prompt_ids.size() &&
                std::memcmp(es.tokens.data(), prompt_ids.data(), prompt_ids.size() * sizeof(int32_t)) == 0) {
                return (int)fi;
            }
        }
        return -1;
    }

    // Serve exact-repeat hit directly from live slot KV + cached logits/DSpark snapshot (ZERO GPU dispatches before TTFT!)
    void prefill_exact_repeat_hit(std::shared_ptr<GenRequest>& req, int slot) {
        req->slot = slot;
        auto& sl = eng.slots[slot];
        const auto& es = exact_snap[slot];
        sl.pos = es.pos;
        std::memcpy(sl.comp_len, es.comp_len, sizeof(sl.comp_len));
        std::memcpy(sl.engram_hist, es.engram_hist, sizeof(sl.engram_hist));
        sl.dspark_offset = es.dspark_offset;
        sl.has_verify_stash = false;
        if ((es.pos & 1) != 0) {
            for (int k = 0; k < 3; ++k) {
                std::memcpy(sl.comp_carry_kv[k].cpu_ptr, es.carry_kv[k].data(), HEAD_DIM * sizeof(float));
                std::memcpy(sl.comp_carry_g[k].cpu_ptr,  es.carry_g[k].data(),  HEAD_DIM * sizeof(float));
            }
        }
        for (int m = 0; m < N_MTP_LAYERS; ++m) {
            std::memcpy(sl.dspark_kv[m].cpu_ptr,
                        es.dspark_kv.data() + (size_t)m * 128u * 512u * 2u,
                        128u * 512u * 2u);
        }
        slot_tokens[slot] = es.tokens;
        req->cached_tokens = es.pos;

        int32_t tok0 = (req->temperature <= 0.0f)
            ? es.greedy_tok0
            : Engine::sample_from_logits_host(es.logits_row.data(), req->temperature, req->top_p, req->top_k, req->rng_state);
        req->gen_ids.push_back(tok0);
        total_emitted.fetch_add(1, std::memory_order_relaxed);
        bool is_stop = (tok0 == StreamTextDecoder::EOS_ID);
        bool is_len  = ((int)req->gen_ids.size() >= req->max_tokens);
        bool done = is_stop || is_len;
        req->push_event({false, "", tok0, req->cached_tokens, done ? (is_stop ? 1 : 2) : 0});
        if (done) {
            req->prev_keep = -1;
            return;
        }
        float inv_t = (req->temperature > 0.0f) ? (1.0f / std::max(req->temperature, 1e-6f)) : 0.0f;
        if (!eng.forward_slot(slot, &tok0, 1, true, false, true, false, nullptr,
                              false, 0, nullptr, 0, 0, &inv_t)) {
            req->push_event({true, "prime step failed", 0, 0, 0});
            req->prev_keep = -1;
            return;
        }
        slot_tokens[slot].push_back(tok0);
        int32_t tok1 = eng.sample_row_exact(0, req->temperature, req->top_p, req->top_k, req->rng_state);
        req->gen_ids.push_back(tok1);
        total_emitted.fetch_add(1, std::memory_order_relaxed);
        is_stop = (tok1 == StreamTextDecoder::EOS_ID);
        is_len  = ((int)req->gen_ids.size() >= req->max_tokens);
        done = is_stop || is_len;
        req->push_event({false, "", tok1, req->cached_tokens, done ? (is_stop ? 1 : 2) : 0});
        if (done) {
            req->prev_keep = -1;
            return;
        }
        req->prev_tap_off = 0;
        req->prev_keep = 1;
    }

    void prefill_req(std::shared_ptr<GenRequest>& req, int slot, int live_match = 0, bool live_enc_only = false) {
        req->slot = slot;
        exact_snap[slot].valid = false;
        bool restored_enc_only = false;
        int cached_len = 0;
        const int n_total = (int)req->prompt_ids.size();

        if (req->is_multimodal) {
            // Multimodal path: NEVER reuse or save text-only prefix KV (prevents placeholder ID collisions!)
            eng.reset_slot(slot);
            slot_tokens[slot].clear();
            slot_dec_valid_from[slot] = 0;
            bool use_ced = (n_total >= 384);
            int ced_tail_ov = SWA_WIN;
            float inv_t = (req->temperature > 0.0f) ? (1.0f / std::max(req->temperature, 1e-6f)) : 0.0f;
            if (!eng.prefill_embeds_slot(slot, req->prompt_ids.data(), n_total,
                                         req->mm_positions, req->mm_embeds_bf16, req->mm_token_types,
                                         true, nullptr, use_ced, true, ced_tail_ov, &inv_t)) {
                req->push_event({true, "prefill_embeds_slot failed", 0, 0, 0});
                req->prev_keep = -1;
                return;
            }
            // Reclaim multimodal host buffers immediately after prefill
            req->mm_embeds_bf16.clear(); req->mm_embeds_bf16.shrink_to_fit();
            req->mm_positions.clear();   req->mm_positions.shrink_to_fit();
            req->mm_token_types.clear(); req->mm_token_types.shrink_to_fit();

            int32_t tok0 = eng.sample_row_exact(0, req->temperature, req->top_p, req->top_k, req->rng_state);
            int tail_rows = eng.last_prefill_tail_rows;
            req->gen_ids.push_back(tok0);
            total_emitted.fetch_add(1, std::memory_order_relaxed);
            bool is_stop = (tok0 == StreamTextDecoder::EOS_ID);
            bool is_len  = ((int)req->gen_ids.size() >= req->max_tokens);
            bool done = is_stop || is_len;
            req->push_event({false, "", tok0, 0, done ? (is_stop ? 1 : 2) : 0});
            if (tail_rows > 0) eng.dspark_append_context(slot, tail_rows, 0);
            if (done) {
                req->prev_keep = -1;
                return;
            }
            // Prime DSpark with tok0 (1-tok exact AR step — pure text token!)
            if (!eng.forward_slot(slot, &tok0, 1, true, false, true, false, nullptr,
                                  false, 0, nullptr, 0, 0, &inv_t)) {
                req->push_event({true, "prime step failed", 0, 0, 0});
                req->prev_keep = -1;
                return;
            }
            int32_t tok1 = eng.sample_row_exact(0, req->temperature, req->top_p, req->top_k, req->rng_state);
            req->gen_ids.push_back(tok1);
            total_emitted.fetch_add(1, std::memory_order_relaxed);
            is_stop = (tok1 == StreamTextDecoder::EOS_ID);
            is_len  = ((int)req->gen_ids.size() >= req->max_tokens);
            done = is_stop || is_len;
            req->push_event({false, "", tok1, 0, done ? (is_stop ? 1 : 2) : 0});
            if (done) {
                req->prev_keep = -1;
                return;
            }
            req->prev_tap_off = 0;
            req->prev_keep = 1;
            return;
        }

        if (live_match > 0) {
            int32_t last3[3] = {
                live_match >= 3 ? req->prompt_ids[(size_t)(live_match - 3)] : -1,
                live_match >= 2 ? req->prompt_ids[(size_t)(live_match - 2)] : -1,
                live_match >= 1 ? req->prompt_ids[(size_t)(live_match - 1)] : -1,
            };
            if (eng.truncate_slot_for_reuse(slot, live_match, last3, live_enc_only)) {
                cached_len = live_match;
                restored_enc_only = live_enc_only;
                req->cached_tokens = cached_len;
            }
        }
        if (cached_len == 0) {
            auto [pidx, p_cl] = find_best_prefix(req->prompt_ids, restored_enc_only);
            eng.reset_slot(slot);
            if (pidx >= 0 && p_cl > 0) {
                if (eng.restore_prefix_gpu(slot, pidx)) {
                    cached_len = p_cl;
                    req->cached_tokens = cached_len;
                } else {
                    cached_len = 0;
                    restored_enc_only = false;
                }
            }
        }

        const int rem_len = n_total - cached_len;
        const int32_t* rem_ptr = req->prompt_ids.data() + cached_len;

        // Cold prefill uses exact ced_tail = 128 (minimum compute, ZERO redundant tail work!)
        // When restored from an encoder_only checkpoint, rem_len >= 128 so CED tail=128 refills L21..39 + dspark_kv bit-exact!
        bool use_ced = (cached_len > 0 || n_total >= 384);
        int ced_tail_ov = SWA_WIN; // 128!
        float inv_t = (req->temperature > 0.0f) ? (1.0f / std::max(req->temperature, 1e-6f)) : 0.0f;

        if (!eng.prefill_slot(slot, rem_ptr, rem_len, true, nullptr, use_ced, true, ced_tail_ov, &inv_t,
                              restored_enc_only ? cached_len : 0)) {
            slot_tokens[slot].clear();
            slot_dec_valid_from[slot] = 0;
            req->push_event({true, "prefill_slot failed", 0, 0, 0});
            req->prev_keep = -1;
            return;
        }
        int32_t tok0 = eng.sample_row_exact(0, req->temperature, req->top_p, req->top_k, req->rng_state);
        int tail_start = eng.last_prefill_tail_start;
        int tail_rows  = eng.last_prefill_tail_rows;
        slot_tokens[slot] = req->prompt_ids;
        slot_dec_valid_from[slot] = (cached_len == 0 || restored_enc_only) ? tail_start : std::min(slot_dec_valid_from[slot], tail_start);

        // Emit tok0 IMMEDIATELY BEFORE saving checkpoints or appending DSpark (minimum TTFT!)
        req->gen_ids.push_back(tok0);
        total_emitted.fetch_add(1, std::memory_order_relaxed);
        bool is_stop = (tok0 == StreamTextDecoder::EOS_ID);
        bool is_len  = ((int)req->gen_ids.size() >= req->max_tokens);
        bool done = is_stop || is_len;
        req->push_event({false, "", tok0, req->cached_tokens, done ? (is_stop ? 1 : 2) : 0});

        // Post-TTFT: snapshot exact-repeat logits BEFORE prime step, finalize DSpark append + save 0-ULP checkpoints!
        bool want_save = (n_total >= 64);
        int cut_exact = (n_total - 1) & ~1;
        if (want_save && cut_exact >= tail_start && cut_exact > cached_len) {
            int n1 = cut_exact - tail_start;
            if (n1 > 0) eng.dspark_append_context(slot, n1, 0);
            save_prefix_at(slot, cut_exact, req->prompt_ids, false);
            if (n_total > cut_exact) {
                eng.dspark_append_context(slot, n_total - cut_exact, std::max(0, n1));
            }
        } else if (tail_rows > 0) {
            eng.dspark_append_context(slot, tail_rows, 0);
        }

        // Move 37 R10: Deferred Post-TTFT Zero-Cost Exact-Repeat Snapshot (~0.1 ms CPU memcpy, 0 GPU dispatches!)
        if (n_total >= 16) {
            auto& es = exact_snap[slot];
            const auto& sl = eng.slots[slot];
            es.hash = hash_tokens(req->prompt_ids.data(), (size_t)n_total);
            es.tokens = req->prompt_ids;
            es.pos = sl.pos;
            std::memcpy(es.comp_len, sl.comp_len, sizeof(es.comp_len));
            std::memcpy(es.engram_hist, sl.engram_hist, sizeof(es.engram_hist));
            es.dspark_offset = sl.dspark_offset;
            es.greedy_tok0 = ((const int32_t*)eng.lg_argmax_buf.cpu_ptr)[0];
            es.logits_row.resize(VOCAB_SIZE);
            std::memcpy(es.logits_row.data(), eng.logits_buf.cpu_ptr, (size_t)VOCAB_SIZE * sizeof(float));
            if ((sl.pos & 1) != 0) {
                for (int k = 0; k < 3; ++k) {
                    es.carry_kv[k].resize(HEAD_DIM);
                    es.carry_g[k].resize(HEAD_DIM);
                    std::memcpy(es.carry_kv[k].data(), sl.comp_carry_kv[k].cpu_ptr, HEAD_DIM * sizeof(float));
                    std::memcpy(es.carry_g[k].data(),  sl.comp_carry_g[k].cpu_ptr,  HEAD_DIM * sizeof(float));
                }
            }
            es.dspark_kv.resize((size_t)N_MTP_LAYERS * 128u * 512u * 2u);
            for (int m = 0; m < N_MTP_LAYERS; ++m) {
                std::memcpy(es.dspark_kv.data() + (size_t)m * 128u * 512u * 2u,
                            sl.dspark_kv[m].cpu_ptr, 128u * 512u * 2u);
            }
            es.valid = true;
        }

        // Save 0-ULP even-aligned encoder-only tail-edit checkpoints (for fast <1s 128K tail edits!)
        // Only save checkpoints strictly inside the live kv_win[0..20] ring buffer (within sl.win_cap - 128 of n_total)!
        if (cached_len == 0 && n_total >= 512) {
            const int offsets[] = {256, 512, 1024, 2048, 4096};
            int slot_ring = eng.slots[slot].win_cap - SWA_WIN;
            for (int off : offsets) {
                int cp = (n_total - off) & ~1;
                if (cp >= 256 && cp < cut_exact && (n_total - cp) <= slot_ring) {
                    save_prefix_at(slot, cp, req->prompt_ids, true);
                }
            }
        }

        if (done) {
            req->prev_keep = -1;
            return;
        }

        // Prime DSpark with tok0 (1-tok exact AR step so DSpark KV cache includes tok0!)
        if (!eng.forward_slot(slot, &tok0, 1, true, false, true, false, nullptr,
                              false, 0, nullptr, 0, 0, &inv_t)) {
            req->push_event({true, "prime step failed", 0, 0, 0});
            req->prev_keep = -1;
            return;
        }
        slot_tokens[slot].push_back(tok0);
        int32_t tok1 = eng.sample_row_exact(0, req->temperature, req->top_p, req->top_k, req->rng_state);
        req->gen_ids.push_back(tok1);
        total_emitted.fetch_add(1, std::memory_order_relaxed);
        is_stop = (tok1 == StreamTextDecoder::EOS_ID);
        is_len  = ((int)req->gen_ids.size() >= req->max_tokens);
        done = is_stop || is_len;
        req->push_event({false, "", tok1, req->cached_tokens, done ? (is_stop ? 1 : 2) : 0});
        if (done) {
            req->prev_keep = -1;
            return;
        }
        req->prev_tap_off = 0;
        req->prev_keep = 1;
    }

    // Batched concurrent short-prompt prefill + batched prime step (reads 287 GiB weights ONCE for all 2..8 streams!)
    void prefill_batch(std::vector<std::shared_ptr<GenRequest>>& reqs,
                       std::vector<int>& slots_b,
                       std::vector<std::shared_ptr<GenRequest>>& active,
                       std::vector<int>& free_slots) {
        const int n_b = (int)reqs.size();
        int slot_ids[MAX_SLOTS], rem_lens[MAX_SLOTS], m_offs[MAX_SLOTS];
        const int32_t* rem_ptrs[MAX_SLOTS];
        float inv_ts[MAX_SLOTS];
        int m_tot = 0;
        for (int i = 0; i < n_b; ++i) {
            auto& r = reqs[(size_t)i];
            int sl = slots_b[(size_t)i];
            r->slot = sl;
            exact_snap[sl].valid = false;
            slot_ids[i] = sl;
            bool enc_only = false;
            auto [pidx, cached_len] = find_best_prefix(r->prompt_ids, enc_only);
            eng.reset_slot(sl);
            if (pidx >= 0 && cached_len > 0 && !enc_only && eng.restore_prefix_gpu(sl, pidx)) {
                r->cached_tokens = cached_len;
            } else {
                cached_len = 0;
            }
            int rl = (int)r->prompt_ids.size() - cached_len;
            rem_ptrs[i] = r->prompt_ids.data() + cached_len;
            rem_lens[i] = rl;
            m_offs[i]   = m_tot;
            m_tot      += rl;
            inv_ts[i]   = (r->temperature > 0.0f) ? (1.0f / std::max(r->temperature, 1e-6f)) : 0.0f;
        }

        if (!eng.forward_batched_verify(n_b, slot_ids, rem_ptrs, rem_lens, true, false, nullptr, inv_ts, true)) {
            for (int i = 0; i < n_b; ++i) {
                reqs[(size_t)i]->push_event({true, "batched prefill failed", 0, 0, 0});
                free_slots.push_back(slot_ids[i]);
            }
            return;
        }

        // Emit tok0 simultaneously for ALL requests in batch (ZERO inter-stream prefill stall!)
        int alive_idx[MAX_SLOTS], p_slots[MAX_SLOTS], p_ones[MAX_SLOTS];
        int32_t tok0_arr[MAX_SLOTS];
        const int32_t* p_tok_ptrs[MAX_SLOTS];
        float p_inv_ts[MAX_SLOTS];
        int n_alive = 0;

        for (int i = 0; i < n_b; ++i) {
            auto& r = reqs[(size_t)i];
            slot_tokens[slot_ids[i]] = r->prompt_ids;
            slot_dec_valid_from[slot_ids[i]] = 0;
            int32_t tok0 = eng.sample_row_exact(i, r->temperature, r->top_p, r->top_k, r->rng_state);
            r->gen_ids.push_back(tok0);
            total_emitted.fetch_add(1, std::memory_order_relaxed);
            bool is_stop = (tok0 == StreamTextDecoder::EOS_ID);
            bool is_len  = ((int)r->gen_ids.size() >= r->max_tokens);
            bool done = is_stop || is_len;
            r->push_event({false, "", tok0, r->cached_tokens, done ? (is_stop ? 1 : 2) : 0});
            if (done) {
                free_slots.push_back(slot_ids[i]);
            } else {
                alive_idx[n_alive]  = i;
                p_slots[n_alive]    = slot_ids[i];
                tok0_arr[n_alive]   = tok0;
                p_tok_ptrs[n_alive] = &tok0_arr[n_alive];
                p_ones[n_alive]     = 1;
                p_inv_ts[n_alive]   = inv_ts[i];
                ++n_alive;
            }
        }
        if (n_alive == 0) return;

        // Append DSpark context for all alive slots in ONE Metal CB, then run ONE Batched Prime Step!
        int app_slots[MAX_SLOTS], app_offs[MAX_SLOTS], app_rows[MAX_SLOTS];
        for (int k = 0; k < n_alive; ++k) {
            int i = alive_idx[k];
            app_slots[k] = slot_ids[i];
            app_offs[k]  = m_offs[i];
            app_rows[k]  = rem_lens[i];
        }
        eng.dspark_append_context_batch(n_alive, app_slots, app_offs, app_rows);

        if (!eng.forward_batched_verify(n_alive, p_slots, p_tok_ptrs, p_ones, true, false, nullptr, p_inv_ts, false)) {
            for (int k = 0; k < n_alive; ++k) {
                reqs[(size_t)alive_idx[k]]->push_event({true, "batched prime failed", 0, 0, 0});
                free_slots.push_back(p_slots[k]);
            }
            return;
        }
        for (int k = 0; k < n_alive; ++k) {
            auto& r = reqs[(size_t)alive_idx[k]];
            slot_tokens[p_slots[k]].push_back(tok0_arr[k]);
            int32_t tok1 = eng.sample_row_exact(k, r->temperature, r->top_p, r->top_k, r->rng_state);
            r->gen_ids.push_back(tok1);
            total_emitted.fetch_add(1, std::memory_order_relaxed);
            bool is_stop = (tok1 == StreamTextDecoder::EOS_ID);
            bool is_len  = ((int)r->gen_ids.size() >= r->max_tokens);
            bool done = is_stop || is_len;
            r->push_event({false, "", tok1, r->cached_tokens, done ? (is_stop ? 1 : 2) : 0});
            if (done) {
                free_slots.push_back(p_slots[k]);
            } else {
                r->prev_tap_off = k;
                r->prev_keep = 1;
                active.push_back(std::move(r));
            }
        }
    }

    int choose_bayes_r(const GenRequest& req, const float* conf, int max_r) const {
        if (max_r <= 1) return 1;
        double p_hat[5];
        for (int j = 0; j < max_r - 1; ++j) {
            double p_raw = 1.0 / (1.0 + std::exp(-(double)conf[j] * 1.8 - 0.1));
            double mult = std::max(0.35, std::min(1.8, req.cal_num[j] / std::max(req.cal_den[j], 1e-3)));
            p_hat[j] = std::max(0.02, std::min(0.99, p_raw * mult));
        }
        // Include R=1 candidate (skips useless draft verification when p_0 is very low at T>0!)
        double best_rate = 1.0 / (t_ver_ema[1] + t_drf_ema);
        int best_r = 1;
        double cum_p = 1.0;
        double e_emit = 1.0;
        for (int k = 1; k < max_r; ++k) {
            cum_p *= p_hat[k - 1];
            e_emit += cum_p;
            int cand_r = k + 1;
            double rate = e_emit / (t_ver_ema[cand_r] + t_drf_ema);
            if (rate > best_rate) {
                best_rate = rate;
                best_r = cand_r;
            }
        }
        return best_r;
    }

    static void update_cal(GenRequest& req, const float* conf, const uint8_t* acc_flags, int n_flags) {
        int lim = std::min(n_flags, 5);
        for (int k = 0; k < lim; ++k) {
            double p_raw = 1.0 / (1.0 + std::exp(-(double)conf[k] * 1.8 - 0.1));
            req.cal_den[k] = 0.92 * req.cal_den[k] + p_raw;
            req.cal_num[k] = 0.92 * req.cal_num[k] + (acc_flags[k] ? 1.0 : 0.0);
        }
    }

    void run_loop() {
        mm_set_qos_interactive();
        std::vector<std::shared_ptr<GenRequest>> active;
        std::vector<int> free_slots;
        for (int s = 0; s < MAX_SLOTS; ++s) free_slots.push_back(s);

        while (!stop_flag.load()) {
            if (clear_cache_req.exchange(false) && active.empty()) {
                for (auto& e : prefix_lru) {
                    if (e.pidx >= 0) eng.free_prefix_gpu(e.pidx);
                }
                prefix_lru.clear();
                for (int s = 0; s < MAX_SLOTS; ++s) {
                    slot_tokens[s].clear();
                    slot_dec_valid_from[s] = 0;
                    exact_snap[s].valid = false;
                }
            }
            // 1. Admit pending requests if slots are free (with concurrent short-prompt batch prefill!)
            if (!free_slots.empty()) {
                std::vector<std::shared_ptr<GenRequest>> admit_q;
                {
                    std::unique_lock<std::mutex> lk(pend_mtx);
                    if (pending.empty() && active.empty()) {
                        pend_cv.wait_for(lk, std::chrono::milliseconds(5), [&]() {
                            return !pending.empty() || stop_flag.load();
                        });
                    }
                    // Move 37 R10: Atomic accept()->TokGuard burst coalescing + 3 ms burst-only grace:
                    // ZERO wait penalty on c=1 (pending.size()==1 && inflight_tok==0),
                    // 100% single-wave coalescing for c8/c16/c32/c64 bursts!
                    if (!pending.empty() && inflight_tok.load(std::memory_order_acquire) > 0 &&
                        pending.size() < free_slots.size()) {
                        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(12);
                        pend_cv.wait_until(lk, deadline, [&]() {
                            return inflight_tok.load(std::memory_order_acquire) == 0 ||
                                   pending.size() >= free_slots.size() || stop_flag.load();
                        });
                    }
                    if (pending.size() >= 2 && pending.size() < free_slots.size() && !stop_flag.load()) {
                        auto max_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(15);
                        while (pending.size() < free_slots.size() && !stop_flag.load()) {
                            size_t before = pending.size();
                            auto step_end = std::min(max_end, std::chrono::steady_clock::now() + std::chrono::milliseconds(3));
                            pend_cv.wait_until(lk, step_end, [&]() {
                                return pending.size() >= free_slots.size() || stop_flag.load();
                            });
                            if (inflight_tok.load(std::memory_order_acquire) > 0 && pending.size() < free_slots.size()) {
                                auto extra = std::min(max_end, std::chrono::steady_clock::now() + std::chrono::milliseconds(4));
                                pend_cv.wait_until(lk, extra, [&]() {
                                    return inflight_tok.load(std::memory_order_acquire) == 0 ||
                                           pending.size() >= free_slots.size() || stop_flag.load();
                                });
                            }
                            if (pending.size() == before || std::chrono::steady_clock::now() >= max_end) break;
                        }
                    }
                    while (!pending.empty() && admit_q.size() < free_slots.size()) {
                        auto r = std::move(pending.front());
                        pending.pop_front();
                        if (r && !r->cancelled.load()) admit_q.push_back(std::move(r));
                    }
                }
                if (!admit_q.empty()) {
                    if (!active.empty()) flush_pending_dspark(active);
                    std::vector<std::shared_ptr<GenRequest>> short_reqs, other_reqs;
                    int short_sum = 0;
                    for (auto& r : admit_q) {
                        if (r->is_multimodal) {
                            other_reqs.push_back(std::move(r));
                            continue;
                        }
                        bool enc_only = false;
                        auto [pidx, cl] = find_best_prefix(r->prompt_ids, enc_only);
                        int rem = (int)r->prompt_ids.size() - ((!enc_only && pidx >= 0) ? cl : 0);
                        if (!enc_only && (int)r->prompt_ids.size() <= 512 && rem >= 1 && rem <= 128 &&
                            (short_sum + rem) <= 3072 && !r->no_dspark) {
                            short_sum += rem;
                            short_reqs.push_back(std::move(r));
                        } else {
                            other_reqs.push_back(std::move(r));
                        }
                    }
                    if (short_reqs.size() >= 2) {
                        std::vector<int> slots_b;
                        slots_b.reserve(short_reqs.size());
                        for (size_t i = 0; i < short_reqs.size(); ++i) {
                            int need = std::min(MAX_SEQ, (int)short_reqs[i]->prompt_ids.size() + short_reqs[i]->max_tokens + 64);
                            int s = pop_eligible_slot(free_slots, need, (int)short_reqs[i]->prompt_ids.size());
                            if (s < 0) break;
                            slots_b.push_back(s);
                        }
                        if (slots_b.size() < short_reqs.size()) {
                            // Re-queue any unslotted requests cleanly
                            std::lock_guard<std::mutex> lk(pend_mtx);
                            for (size_t i = slots_b.size(); i < short_reqs.size(); ++i) {
                                pending.push_front(std::move(short_reqs[i]));
                            }
                            short_reqs.resize(slots_b.size());
                        }
                        if (short_reqs.size() >= 2) {
                            prefill_batch(short_reqs, slots_b, active, free_slots);
                        } else if (short_reqs.size() == 1) {
                            free_slots.push_back(slots_b[0]);
                            other_reqs.insert(other_reqs.begin(), std::move(short_reqs[0]));
                        }
                    } else if (short_reqs.size() == 1) {
                        other_reqs.insert(other_reqs.begin(), std::move(short_reqs[0]));
                    }
                    for (auto& r : other_reqs) {
                        int need = std::min(MAX_SEQ, (int)r->prompt_ids.size() + r->max_tokens + 64);
                        int exact_fi = r->is_multimodal ? -1 : find_exact_repeat_slot(r->prompt_ids, need, free_slots);
                        int slot = -1;
                        if (exact_fi >= 0) {
                            slot = free_slots[(size_t)exact_fi];
                            free_slots.erase(free_slots.begin() + exact_fi);
                            prefill_exact_repeat_hit(r, slot);
                        } else if (r->is_multimodal) {
                            slot = pop_eligible_slot(free_slots, need, (int)r->prompt_ids.size());
                            if (slot < 0) {
                                std::lock_guard<std::mutex> lk(pend_mtx);
                                pending.push_front(std::move(r));
                                continue;
                            }
                            prefill_req(r, slot, 0, false);
                        } else {
                            int live_fi = -1, live_m = 0;
                            bool live_enc = false;
                            bool has_live = find_live_slot_subprefix(r->prompt_ids, need, free_slots, live_fi, live_m, live_enc);
                            bool pool_enc = false;
                            auto [pidx, pool_m] = find_best_prefix(r->prompt_ids, pool_enc);
                            // Prefer zero-copy live-slot sub-prefix whenever it matches >= prefix_pool (0 GPU blits!)
                            if (has_live && live_m >= pool_m) {
                                slot = free_slots[(size_t)live_fi];
                                free_slots.erase(free_slots.begin() + live_fi);
                                prefill_req(r, slot, live_m, live_enc);
                            } else {
                                slot = pop_eligible_slot(free_slots, need, (int)r->prompt_ids.size());
                                if (slot < 0) {
                                    std::lock_guard<std::mutex> lk(pend_mtx);
                                    pending.push_front(std::move(r));
                                    continue;
                                }
                                prefill_req(r, slot, 0, false);
                            }
                        }
                        if (r->prev_keep == -1) {
                            free_slots.push_back(slot);
                        } else {
                            active.push_back(std::move(r));
                        }
                    }
                }
            }

            if (active.empty()) continue;

            // Drop cancelled requests
            for (size_t i = 0; i < active.size();) {
                if (active[i]->cancelled.load()) {
                    free_slots.push_back(active[i]->slot);
                    active.erase(active.begin() + (ptrdiff_t)i);
                } else {
                    ++i;
                }
            }
            if (active.empty()) continue;

            // 2. Single-stream fast path (c=1) vs Batched multi-stream verify (c=2..8, M_tot <= 32)!
            if (active.size() == 1) {
                auto& req = active[0];
                int rem_budget = req->max_tokens - (int)req->gen_ids.size();
                if (rem_budget <= 1 || req->no_dspark) {
                    int32_t last_tok = req->gen_ids.back();
                    float inv_t = (req->temperature > 0.0f) ? (1.0f / std::max(req->temperature, 1e-6f)) : 0.0f;
                    eng.forward_slot(req->slot, &last_tok, 1, true, false, false, false, nullptr,
                                     false, 0, nullptr, 0, 0, &inv_t);
                    if (!req->is_multimodal) slot_tokens[req->slot].push_back(last_tok);
                    int32_t nxt = eng.sample_row_exact(0, req->temperature, req->top_p, req->top_k, req->rng_state);
                    req->gen_ids.push_back(nxt);
                    total_emitted.fetch_add(1, std::memory_order_relaxed);
                    bool is_stop = (nxt == StreamTextDecoder::EOS_ID);
                    bool is_len  = ((int)req->gen_ids.size() >= req->max_tokens);
                    bool done = is_stop || is_len;
                    req->push_event({false, "", nxt, req->cached_tokens, done ? (is_stop ? 1 : 2) : 0});
                    if (done) {
                        free_slots.push_back(req->slot);
                        active.clear();
                    }
                    continue;
                }

                int max_b = std::min(5, rem_budget - 1);
                int32_t prop[128] = {};
                float conf[8] = {};
                static bool no_pld = (std::getenv("DS41_NO_PLD") != nullptr);
                bool used_pld = false;
                double dt_drf = 0.0;
                int R = 1;

                // Move 37 R9: Escalating K=7->15->31->63->127 (R<=128) PLD + Edit-Boundary >=10-Gram Cooldown Bypass!
                if (!no_pld && req->temperature <= 0.0f) {
                    static const int pld_ladder[5] = {7, 15, 31, 63, 127};
                    bool bypassing_cd = (req->pld_cooldown > 0);
                    int min_ng = bypassing_cd ? 10 : 8;
                    int ladder_idx = bypassing_cd ? 1 : std::min(req->pld_streak, 4);
                    int pld_cap = std::min(pld_ladder[ladder_idx], std::min(127, rem_budget - 1));
                    int32_t pld_toks[128] = {};
                    int k_pld = try_prompt_lookup_r5(req->prompt_ids, req->gen_ids, pld_cap, pld_toks, min_ng);
                    if (k_pld >= 3) {
                        if (bypassing_cd) {
                            req->pld_cooldown = 0;
                            req->pld_streak = 1;
                        }
                        auto td0 = std::chrono::steady_clock::now();
                        // CRITICAL: keep dspark_kv 100% synced before forward_slot overwrites dspark_tap_buf!
                        if (req->prev_keep > 0) {
                            eng.dspark_append_context(req->slot, req->prev_keep, req->prev_tap_off);
                            req->prev_keep = 0;
                        }
                        dt_drf = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                        prop[0] = req->gen_ids.back();
                        for (int i = 0; i < k_pld; ++i) prop[i + 1] = pld_toks[i];
                        R = k_pld + 1;
                        used_pld = true;
                        total_pld_hits.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                if (!used_pld) {
                    req->pld_streak = 0;
                    if (req->pld_cooldown > 0) --req->pld_cooldown;
                    auto td0 = std::chrono::steady_clock::now();
                    eng.dspark_append_and_propose(req->slot, req->prev_tap_off, req->prev_keep,
                                                  req->gen_ids.back(), max_b, true, prop, conf, nullptr);
                    dt_drf = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                    t_drf_ema = 0.85 * t_drf_ema + 0.15 * dt_drf;
                    R = choose_bayes_r(*req, conf, max_b + 1);
                }
                float inv_t = (req->temperature > 0.0f) ? (1.0f / std::max(req->temperature, 1e-6f)) : 0.0f;
                float inv_ts[128];
                for (int i = 0; i < R; ++i) inv_ts[i] = inv_t;

                auto tv0 = std::chrono::steady_clock::now();
                bool ok = eng.forward_slot(req->slot, prop, R, true, true, true, R > 1, nullptr,
                                           false, 0, nullptr, 0, 0, inv_ts);
                double dt_ver = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                if (!ok) {
                    req->push_event({true, "verify failed", 0, 0, 0});
                    free_slots.push_back(req->slot);
                    active.clear();
                    continue;
                }
                if (R <= 6) {
                    double dt_clamped = std::max(0.6 * t_ver_ema[R], std::min(1.4 * t_ver_ema[R], dt_ver));
                    t_ver_ema[R] = 0.75 * t_ver_ema[R] + 0.25 * dt_clamped;
                    if (R > 1) t_ver_ema[R] = std::min(t_ver_ema[R], 2.2 * t_ver_ema[1]);
                    for (int k = 2; k <= 6; ++k) {
                        if (t_ver_ema[k] < t_ver_ema[k - 1] + 2.0) t_ver_ema[k] = t_ver_ema[k - 1] + 2.0;
                        if (t_ver_ema[k] > t_ver_ema[k - 1] + 5.2) t_ver_ema[k] = t_ver_ema[k - 1] + 5.2;
                    }
                }
                static bool trace_c1 = (std::getenv("DS41_TRACE_C1") != nullptr);

                int32_t emitted[128];
                uint8_t acc_flags[128] = {};
                int keep = 0;
                for (int k = 0; k < R; ++k) {
                    int acc = 0;
                    int32_t draft_tok = (k < R - 1) ? prop[k + 1] : -1;
                    int32_t tok = eng.sample_row_exact(k, req->temperature, req->top_p, req->top_k,
                                                       req->rng_state, draft_tok, &acc);
                    emitted[keep++] = tok;
                    if (k < R - 1) {
                        acc_flags[k] = (uint8_t)acc;
                        if (!acc) break;
                    }
                }
                if (trace_c1) {
                    fprintf(stderr, "[trace_c1] pos=%d R=%d keep=%d pld=%d streak=%d drf=%.2fms ver=%.2fms\n",
                            eng.slots[req->slot].pos, R, keep, used_pld ? 1 : 0, req->pld_streak, dt_drf, dt_ver);
                }
                if (R > 1) {
                    if (used_pld) {
                        if (keep == R) {
                            req->pld_streak = std::min(req->pld_streak + 1, 4);
                        } else {
                            req->pld_streak = 0;
                            if (keep < 3) req->pld_cooldown = 8;
                        }
                    } else {
                        update_cal(*req, conf, acc_flags, std::min(keep, R - 1));
                    }
                    if (keep < R) eng.rollback_slot(req->slot, keep);
                }
                if (!req->is_multimodal) {
                    for (int i = 0; i < keep; ++i) slot_tokens[req->slot].push_back(prop[i]);
                }
                req->prev_tap_off = 0;
                req->prev_keep = keep;

                total_cycles.fetch_add(1, std::memory_order_relaxed);
                total_proposed.fetch_add((uint64_t)(R - 1), std::memory_order_relaxed);
                total_accepted.fetch_add((uint64_t)std::max(0, keep - 1), std::memory_order_relaxed);
                total_emitted.fetch_add((uint64_t)keep, std::memory_order_relaxed);

                bool finished = false;
                for (int i = 0; i < keep; ++i) {
                    int32_t tok = emitted[i];
                    req->gen_ids.push_back(tok);
                    bool is_stop = (tok == StreamTextDecoder::EOS_ID);
                    bool is_len  = ((int)req->gen_ids.size() >= req->max_tokens);
                    if (is_stop || is_len) {
                        req->push_event({false, "", tok, req->cached_tokens, is_stop ? 1 : 2});
                        finished = true;
                        break;
                    } else {
                        req->push_event({false, "", tok, req->cached_tokens, 0});
                    }
                }
                if (finished) {
                    free_slots.push_back(req->slot);
                    active.clear();
                }
            } else {
                // Batched Multi-Stream DSpark + Verify (c = 2..16, M_tot <= 64)!
                int n_reqs = (int)active.size();
                int32_t props_flat[MAX_SLOTS * 8] = {};
                float   confs_flat[MAX_SLOTS * 8] = {};

                int spec_idx[MAX_SLOTS];
                int ns = 0;
                for (int idx = 0; idx < n_reqs; ++idx) {
                    auto& r = active[(size_t)idx];
                    int rem_budget = r->max_tokens - (int)r->gen_ids.size();
                    if (rem_budget <= 1 || r->no_dspark) {
                        props_flat[idx * 8 + 0] = r->gen_ids.back();
                        if (!r->no_dspark && r->prev_keep > 0) {
                            eng.dspark_append_context(r->slot, r->prev_keep, r->prev_tap_off);
                            r->prev_keep = 0;
                        }
                    } else {
                        spec_idx[ns++] = idx;
                    }
                }

                // Move 37 R10: 3-Way Concurrent Wave MoE + 9 KiB BM=64 dense unlocks M_tot<=256 for c17..c64!
                const int m_cap = (n_reqs <= 8) ? 64 : ((n_reqs <= 16) ? 128 : MAX_M_VERIFY);
                const int dspark_B = std::min(5, m_cap / std::max(1, ns));
                if (ns > 0) {
                    int s_slots[MAX_SLOTS], s_offs[MAX_SLOTS], s_keeps[MAX_SLOTS];
                    int32_t s_anchs[MAX_SLOTS];
                    int32_t s_props[MAX_SLOTS * 8] = {};
                    float   s_confs[MAX_SLOTS * 8] = {};
                    for (int k = 0; k < ns; ++k) {
                        auto& r = active[(size_t)spec_idx[k]];
                        s_slots[k] = r->slot;
                        s_offs[k]  = r->prev_tap_off;
                        s_keeps[k] = r->prev_keep;
                        s_anchs[k] = r->gen_ids.back();
                    }
                    auto td0 = std::chrono::steady_clock::now();
                    eng.dspark_append_and_propose_batch(ns, s_slots, s_offs, s_keeps, s_anchs, dspark_B, true, s_props, s_confs);
                    double dt_db = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                    t_drf_batch_ema = 0.85 * t_drf_batch_ema + 0.15 * dt_db;
                    for (int k = 0; k < ns; ++k) {
                        std::memcpy(props_flat + spec_idx[k] * 8, s_props + k * 8, 8 * sizeof(int32_t));
                        std::memcpy(confs_flat + spec_idx[k] * 8, s_confs + k * 8, 8 * sizeof(float));
                    }
                }

                // Move 37 HETERO_BATCH: Per-Stream Marginal-Gain Global-Optimum Bayes Packing (B_tot <= 64, c2..c16!)
                int lens[MAX_SLOTS], max_rs[MAX_SLOTS];
                double cum_ps[MAX_SLOTS][6];
                struct MargCand { double gain; int idx; };
                MargCand cands[MAX_SLOTS * 5];
                int n_cands = 0;
                int m_base = 0;
                double e_base = 0.0;
                const int max_r_cap = dspark_B + 1;
                for (int idx = 0; idx < n_reqs; ++idx) {
                    auto& r = active[(size_t)idx];
                    int rem_budget = r->max_tokens - (int)r->gen_ids.size();
                    lens[idx] = 1;
                    m_base += 1;
                    e_base += 1.0;
                    cum_ps[idx][0] = 1.0;
                    if (rem_budget <= 1 || r->no_dspark) {
                        max_rs[idx] = 1;
                    } else {
                        int mr = std::min(max_r_cap, rem_budget);
                        max_rs[idx] = mr;
                        double prod = 1.0;
                        for (int j = 0; j < mr - 1; ++j) {
                            double p_raw = 1.0 / (1.0 + std::exp(-(double)confs_flat[idx * 8 + j] * 1.8 - 0.1));
                            double mult = std::max(0.35, std::min(1.8, r->cal_num[j] / std::max(r->cal_den[j], 1e-3)));
                            prod *= std::max(0.02, std::min(0.99, p_raw * mult));
                            cum_ps[idx][j + 1] = prod;
                            cands[n_cands++] = {prod, idx};
                        }
                    }
                }
                std::stable_sort(cands, cands + n_cands, [](const MargCand& a, const MargCand& b) {
                    return a.gain > b.gain;
                });
                int max_add = std::min(n_cands, m_cap - m_base);
                double best_rate = e_base / (t_drf_batch_ema + t_ver_bt_ema[m_base]);
                int best_k = 0;
                double e_acc = e_base;
                for (int k = 1; k <= max_add; ++k) {
                    e_acc += cands[k - 1].gain;
                    double rate = e_acc / (t_drf_batch_ema + t_ver_bt_ema[m_base + k]);
                    if (rate > best_rate) {
                        best_rate = rate;
                        best_k = k;
                    }
                }
                for (int k = 0; k < best_k; ++k) lens[cands[k].idx] += 1;
                int m_tot = m_base + best_k;

                int slot_ids[MAX_SLOTS];
                const int32_t* tok_ptrs[MAX_SLOTS];
                float inv_ts[MAX_M_VERIFY];
                int mt = 0;
                for (int idx = 0; idx < n_reqs; ++idx) {
                    auto& r = active[(size_t)idx];
                    slot_ids[idx] = r->slot;
                    tok_ptrs[idx] = props_flat + idx * 8;
                    float it = (r->temperature > 0.0f) ? (1.0f / std::max(r->temperature, 1e-6f)) : 0.0f;
                    for (int k = 0; k < lens[idx]; ++k) inv_ts[mt++] = it;
                }

                auto tv0 = std::chrono::steady_clock::now();
                bool ok = eng.forward_batched_verify(n_reqs, slot_ids, tok_ptrs, lens, true, true, nullptr, inv_ts);
                double dt_vb = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                if (!ok) {
                    for (auto& r : active) {
                        r->push_event({true, "batched verify failed", 0, 0, 0});
                        free_slots.push_back(r->slot);
                    }
                    active.clear();
                    continue;
                }
                if (m_tot >= 2 && m_tot <= MAX_M_VERIFY && dt_vb < 600.0) {
                    double clamped = std::max(0.65 * t_ver_bt_ema[m_tot], std::min(1.45 * t_ver_bt_ema[m_tot], dt_vb));
                    t_ver_bt_ema[m_tot] = 0.80 * t_ver_bt_ema[m_tot] + 0.20 * clamped;
                    if (m_tot > 2) {
                        double scale = clamped / std::max(1.0, t_ver_bt_ema[m_tot]);
                        t_ver_bt_ema[m_tot - 1] = 0.94 * t_ver_bt_ema[m_tot - 1] + 0.06 * (t_ver_bt_ema[m_tot - 1] * scale);
                    }
                    if (m_tot < MAX_M_VERIFY) {
                        double scale = clamped / std::max(1.0, t_ver_bt_ema[m_tot]);
                        t_ver_bt_ema[m_tot + 1] = 0.94 * t_ver_bt_ema[m_tot + 1] + 0.06 * (t_ver_bt_ema[m_tot + 1] * scale);
                    }
                    for (int b = 2; b <= MAX_M_VERIFY; ++b) {
                        if (t_ver_bt_ema[b] < t_ver_bt_ema[b - 1] + 0.5) t_ver_bt_ema[b] = t_ver_bt_ema[b - 1] + 0.5;
                    }
                }

                int r_offs[MAX_SLOTS];
                bool any_stoch = false;
                {
                    int o_acc = 0;
                    for (int idx = 0; idx < n_reqs; ++idx) {
                        r_offs[idx] = o_acc;
                        o_acc += lens[idx];
                        if (active[(size_t)idx]->temperature > 0.0f) any_stoch = true;
                    }
                }
                int32_t emitted_all[MAX_SLOTS][8] = {};
                uint8_t acc_flags_all[MAX_SLOTS][8] = {};
                int keeps_all[MAX_SLOTS] = {};

                // Move 37 R10: 8-thread parallel exact Leviathan-Chen batch sampling (zero CPU bottleneck on c32/c64 T=0.6!)
                if (any_stoch && n_reqs >= 4) {
                    struct SampCtx {
                        const Engine* eng;
                        std::vector<std::shared_ptr<GenRequest>>* active;
                        const int* lens;
                        const int* r_offs;
                        const int32_t* props_flat;
                        int32_t (*emitted_all)[8];
                        uint8_t (*acc_flags_all)[8];
                        int* keeps_all;
                    } sctx{&eng, &active, lens, r_offs, props_flat, emitted_all, acc_flags_all, keeps_all};
                    dispatch_apply_f((size_t)n_reqs, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &sctx,
                                     [](void* vp, size_t idx_s) {
                                         auto* c = (SampCtx*)vp;
                                         int idx = (int)idx_s;
                                         auto& r = (*c->active)[idx_s];
                                         int R = c->lens[idx];
                                         int off = c->r_offs[idx];
                                         const int32_t* prop = c->props_flat + idx * 8;
                                         int keep = 0;
                                         for (int k = 0; k < R; ++k) {
                                             int acc = 0;
                                             int32_t draft_tok = (k < R - 1) ? prop[k + 1] : -1;
                                             int32_t tok = c->eng->sample_row_exact(off + k, r->temperature, r->top_p, r->top_k,
                                                                                    r->rng_state, draft_tok, &acc);
                                             c->emitted_all[idx][keep++] = tok;
                                             if (k < R - 1) {
                                                 c->acc_flags_all[idx][k] = (uint8_t)acc;
                                                 if (!acc) break;
                                             }
                                         }
                                         c->keeps_all[idx] = keep;
                                     });
                } else {
                    for (int idx = 0; idx < n_reqs; ++idx) {
                        auto& r = active[(size_t)idx];
                        int R = lens[idx];
                        int off = r_offs[idx];
                        const int32_t* prop = props_flat + idx * 8;
                        int keep = 0;
                        for (int k = 0; k < R; ++k) {
                            int acc = 0;
                            int32_t draft_tok = (k < R - 1) ? prop[k + 1] : -1;
                            int32_t tok = eng.sample_row_exact(off + k, r->temperature, r->top_p, r->top_k,
                                                               r->rng_state, draft_tok, &acc);
                            emitted_all[idx][keep++] = tok;
                            if (k < R - 1) {
                                acc_flags_all[idx][k] = (uint8_t)acc;
                                if (!acc) break;
                            }
                        }
                        keeps_all[idx] = keep;
                    }
                }

                std::vector<std::shared_ptr<GenRequest>> next_active;
                total_cycles.fetch_add(1, std::memory_order_relaxed);
                for (int idx = 0; idx < n_reqs; ++idx) {
                    auto& r = active[(size_t)idx];
                    int R = lens[idx];
                    int off = r_offs[idx];
                    const int32_t* prop = props_flat + idx * 8;
                    int keep = keeps_all[idx];
                    if (R > 1) {
                        update_cal(*r, confs_flat + idx * 8, acc_flags_all[idx], std::min(keep, R - 1));
                        if (keep < R) eng.rollback_slot(r->slot, keep);
                    }
                    if (!r->is_multimodal) {
                        for (int i = 0; i < keep; ++i) slot_tokens[r->slot].push_back(prop[i]);
                    }
                    r->prev_tap_off = off;
                    r->prev_keep = keep;

                    total_proposed.fetch_add((uint64_t)std::max(0, R - 1), std::memory_order_relaxed);
                    total_accepted.fetch_add((uint64_t)std::max(0, keep - 1), std::memory_order_relaxed);
                    total_emitted.fetch_add((uint64_t)keep, std::memory_order_relaxed);

                    bool finished = false;
                    for (int i = 0; i < keep; ++i) {
                        int32_t tok = emitted_all[idx][i];
                        r->gen_ids.push_back(tok);
                        bool is_stop = (tok == StreamTextDecoder::EOS_ID);
                        bool is_len  = ((int)r->gen_ids.size() >= r->max_tokens);
                        if (is_stop || is_len) {
                            r->push_event({false, "", tok, r->cached_tokens, is_stop ? 1 : 2});
                            finished = true;
                            break;
                        } else {
                            r->push_event({false, "", tok, r->cached_tokens, 0});
                        }
                    }
                    if (finished) {
                        free_slots.push_back(r->slot);
                    } else {
                        next_active.push_back(std::move(r));
                    }
                }
                active.swap(next_active);
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Minimal Fast HTTP/1.1 + SSE Socket Helpers
// ---------------------------------------------------------------------------
static bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, 0);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static bool send_json_resp(int fd, int status, const char* status_text, const std::string& body) {
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        status, status_text, body.size());
    return send_all(fd, hdr, (size_t)hlen) && send_all(fd, body.data(), body.size());
}

static bool send_sse_headers(int fd) {
    static const char hdr[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n\r\n";
    return send_all(fd, hdr, sizeof(hdr) - 1);
}

static bool read_http_request(int fd, std::string& method, std::string& path, std::string& body) {
    std::string raw;
    raw.reserve(4096);
    char buf[8192];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, (size_t)n);
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > 65536 && hdr_end == std::string::npos) return false;
    }
    size_t line_end = raw.find("\r\n");
    std::string req_line = raw.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    method = req_line.substr(0, sp1);
    path   = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = path.find('?');
    if (qpos != std::string::npos) path.resize(qpos);

    size_t content_len = 0;
    bool chunked = false;
    std::string hdrs = raw.substr(line_end + 2, hdr_end - (line_end + 2));
    std::string hdrs_low = hdrs;
    for (char& c : hdrs_low) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    size_t clp = hdrs_low.find("content-length:");
    if (clp != std::string::npos) {
        content_len = std::strtoull(hdrs_low.c_str() + clp + 15, nullptr, 10);
    }
    if (hdrs_low.find("transfer-encoding:") != std::string::npos && hdrs_low.find("chunked") != std::string::npos) {
        chunked = true;
    }

    body = raw.substr(hdr_end + 4);
    static constexpr size_t MAX_HTTP_BODY_BYTES = 256ull * 1024ull * 1024ull; // 256 MiB for multi-image base64 + 262K prompts!
    if (!chunked) {
        if (content_len > MAX_HTTP_BODY_BYTES) return false;
        body.reserve(content_len);
        while (body.size() < content_len) {
            ssize_t n = ::recv(fd, buf, std::min(sizeof(buf), content_len - body.size()), 0);
            if (n <= 0) return false;
            body.append(buf, (size_t)n);
        }
    } else {
        std::string acc = std::move(body);
        body.clear();
        size_t pos = 0;
        while (true) {
            while (acc.find("\r\n", pos) == std::string::npos) {
                ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) return false;
                acc.append(buf, (size_t)n);
            }
            size_t cr = acc.find("\r\n", pos);
            size_t csz = std::strtoull(acc.substr(pos, cr - pos).c_str(), nullptr, 16);
            pos = cr + 2;
            if (csz == 0) break;
            if (body.size() + csz > MAX_HTTP_BODY_BYTES) return false;
            while (acc.size() < pos + csz + 2) {
                ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) return false;
                acc.append(buf, (size_t)n);
            }
            body.append(acc.data() + pos, csz);
            pos += csz + 2;
        }
    }
    return true;
}

static bool hit_stop_string(const std::string& full_text, const std::vector<std::string>& stops) {
    for (const auto& s : stops) {
        if (!s.empty() && full_text.size() >= s.size() &&
            full_text.find(s, full_text.size() > s.size() + 32 ? full_text.size() - s.size() - 32 : 0) != std::string::npos) {
            return true;
        }
    }
    return false;
}

struct TokGuard {
    NativeScheduler* s;
    bool active = true;
    explicit TokGuard(NativeScheduler* sch, bool already_acquired = false) : s(sch) {
        if (!already_acquired) s->inflight_tok.fetch_add(1, std::memory_order_relaxed);
    }
    void disarm() { active = false; }
    void release_now() {
        if (active) {
            active = false;
            if (s->inflight_tok.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                s->pend_cv.notify_one();
            }
        }
    }
    ~TokGuard() {
        release_now();
    }
};

static void send_json_error(int fd, int status, const char* status_text, const std::string& msg) {
    JsonVal err = JsonVal::make_object();
    err.set("message", JsonVal::make_str(msg));
    err.set("type", JsonVal::make_str(status == 400 ? "invalid_request_error" : "server_error"));
    JsonVal root = JsonVal::make_object();
    root.set("error", std::move(err));
    send_json_resp(fd, status, status_text, root.dump());
}

static void handle_client(int fd, ByteLevelBPE& tok, NativeScheduler& sched, mm_sidecar::Client& mm_client) {
    TokGuard tg(&sched, true); // Move 37 R10: Atomic accept()->TokGuard handoff!
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    std::string method, path, body;
    if (!read_http_request(fd, method, path, body)) {
        ::close(fd);
        return;
    }

    if (method == "GET" && path == "/health") {
        uint64_t cyc = sched.total_cycles.load();
        uint64_t prop = sched.total_proposed.load();
        uint64_t acc = sched.total_accepted.load();
        uint64_t em = sched.total_emitted.load();
        JsonVal j = JsonVal::make_object();
        j.set("status", JsonVal::make_str("ok"));
        j.set("model", JsonVal::make_str(sched.model_id));
        j.set("ready_s", JsonVal::make_double(std::round(sched.ready_s * 100.0) / 100.0));
        j.set("server", JsonVal::make_str("ds41-http-native-cpp"));
        j.set("max_ctx", JsonVal::make_int(MAX_SEQ));
        j.set("vision", JsonVal::make_bool(true));
        j.set("mm_sidecar_running", JsonVal::make_bool(mm_client.is_running()));
        JsonVal ss = JsonVal::make_object();
        ss.set("cycles", JsonVal::make_int((int64_t)cyc));
        ss.set("proposed", JsonVal::make_int((int64_t)prop));
        ss.set("accepted", JsonVal::make_int((int64_t)acc));
        ss.set("emitted", JsonVal::make_int((int64_t)em));
        ss.set("pld_hits", JsonVal::make_int((int64_t)sched.total_pld_hits.load()));
        ss.set("accept_pct", JsonVal::make_double(std::round(10000.0 * (double)acc / (double)std::max<uint64_t>(1, prop)) / 100.0));
        ss.set("mean_emit", JsonVal::make_double(std::round(1000.0 * (double)em / (double)std::max<uint64_t>(1, cyc)) / 1000.0));
        j.set("spec_stats", std::move(ss));
        send_json_resp(fd, 200, "OK", j.dump());
        ::close(fd);
        return;
    }

    if (method == "GET" && path == "/v1/models") {
        JsonVal m = JsonVal::make_object();
        m.set("id", JsonVal::make_str(sched.model_id));
        m.set("object", JsonVal::make_str("model"));
        m.set("created", JsonVal::make_int((int64_t)::time(nullptr)));
        m.set("owned_by", JsonVal::make_str("deepseek-v41-metal"));
        m.set("context_length", JsonVal::make_int(MAX_SEQ));
        m.set("max_model_len", JsonVal::make_int(MAX_SEQ));
        JsonVal mods = JsonVal::make_array();
        mods.push(JsonVal::make_str("text"));
        mods.push(JsonVal::make_str("image"));
        m.set("modalities", std::move(mods));
        JsonVal arr = JsonVal::make_array();
        arr.push(std::move(m));
        JsonVal root = JsonVal::make_object();
        root.set("object", JsonVal::make_str("list"));
        root.set("data", std::move(arr));
        send_json_resp(fd, 200, "OK", root.dump());
        ::close(fd);
        return;
    }

    if (method == "POST" && path == "/v1/clear_cache") {
        sched.clear_cache_req.store(true);
        sched.pend_cv.notify_one();
        // Wait up to 200ms for scheduler to clear when idle
        for (int i = 0; i < 40 && sched.clear_cache_req.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        send_json_resp(fd, 200, "OK", "{\"status\":\"cleared\"}");
        ::close(fd);
        return;
    }

    if (method == "POST" && path == "/v1/tokenize") {
        JsonVal jbody;
        if (!JsonParser::parse(body, jbody)) {
            send_json_resp(fd, 400, "Bad Request", "{\"error\":\"invalid json\"}");
            ::close(fd);
            return;
        }
        std::vector<int32_t> ids;
        bool start_th = false;
        if (const JsonVal* msgs = jbody.get("messages"); msgs && msgs->is_array()) {
            std::string rendered = ByteLevelBPE::render_chat_template(*msgs, jbody, true, start_th);
            ids = tok.encode(rendered);
        } else if (const JsonVal* txt = jbody.get("text"); txt && txt->is_str()) {
            ids = tok.encode(txt->s);
        }
        JsonVal arr = JsonVal::make_array();
        for (int32_t id : ids) arr.push(JsonVal::make_int(id));
        JsonVal res = JsonVal::make_object();
        res.set("tokens", std::move(arr));
        res.set("count", JsonVal::make_int((int64_t)ids.size()));
        res.set("start_in_thinking", JsonVal::make_bool(start_th));
        send_json_resp(fd, 200, "OK", res.dump());
        ::close(fd);
        return;
    }

    if (method == "POST" && path == "/v1/chat/completions") {
        // DSML (<｜DSML｜ calls> / <｜DSML｜ invoke> / <｜DSML｜ parameter>) -> OpenAI tool_calls parser
        struct ParsedToolCall {
            std::string id;
            std::string name;
            std::string arguments;
        };
        auto is_ws_ch = [](char c) -> bool {
            return c == ' ' || c == '\t' || c == '\r' || c == '\n';
        };
        auto trim_str = [&](const std::string& s) -> std::string {
            size_t a = 0, b = s.size();
            while (a < b && is_ws_ch(s[a])) ++a;
            while (b > a && is_ws_ch(s[b - 1])) --b;
            return s.substr(a, b - a);
        };
        auto find_dsml_prefix = [](const std::string& s, size_t from, bool closing, size_t& plen) -> size_t {
            static const std::string fw_open  = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C";
            static const std::string fw_close = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C";
            static const std::string as_open  = "<|DSML|";
            static const std::string as_close = "</|DSML|";
            const std::string& p1 = closing ? fw_close : fw_open;
            const std::string& p2 = closing ? as_close : as_open;
            size_t pos1 = s.find(p1, from);
            size_t pos2 = s.find(p2, from);
            if (pos1 != std::string::npos && (pos2 == std::string::npos || pos1 <= pos2)) {
                plen = p1.size();
                return pos1;
            }
            if (pos2 != std::string::npos) {
                plen = p2.size();
                return pos2;
            }
            plen = 0;
            return std::string::npos;
        };
        auto find_dsml_tag = [&](const std::string& s, size_t from, bool closing,
                                 const char* tag1, const char* tag2,
                                 size_t& tag_start, size_t& attr_start, size_t& attr_end, size_t& tag_end) -> bool {
            size_t cur = from;
            size_t t1len = tag1 ? std::strlen(tag1) : 0;
            size_t t2len = tag2 ? std::strlen(tag2) : 0;
            while (cur < s.size()) {
                size_t plen = 0;
                size_t pos = find_dsml_prefix(s, cur, closing, plen);
                if (pos == std::string::npos) return false;
                size_t p = pos + plen;
                while (p < s.size() && is_ws_ch(s[p])) ++p;
                size_t matched_len = 0;
                if (t1len > 0 && p + t1len <= s.size() && s.compare(p, t1len, tag1) == 0) {
                    size_t after = p + t1len;
                    if (after == s.size() || is_ws_ch(s[after]) || s[after] == '>' || s[after] == '/') {
                        matched_len = t1len;
                    }
                }
                if (matched_len == 0 && t2len > 0 && p + t2len <= s.size() && s.compare(p, t2len, tag2) == 0) {
                    size_t after = p + t2len;
                    if (after == s.size() || is_ws_ch(s[after]) || s[after] == '>' || s[after] == '/') {
                        matched_len = t2len;
                    }
                }
                if (matched_len > 0) {
                    size_t a0 = p + matched_len;
                    size_t q = a0;
                    char in_q = 0;
                    while (q < s.size()) {
                        char c = s[q];
                        if (in_q) {
                            if (c == '\\' && q + 1 < s.size()) { q += 2; continue; }
                            if (c == in_q) in_q = 0;
                        } else {
                            if (c == '"' || c == '\'') in_q = c;
                            else if (c == '>') break;
                        }
                        ++q;
                    }
                    if (q < s.size() && s[q] == '>') {
                        tag_start = pos;
                        attr_start = a0;
                        attr_end = q;
                        tag_end = q + 1;
                        return true;
                    }
                }
                cur = pos + 1;
            }
            return false;
        };
        auto extract_attr = [&](const std::string& attrs, const char* key, std::string& val_out) -> bool {
            size_t klen = std::strlen(key);
            size_t i = 0;
            while (i < attrs.size()) {
                while (i < attrs.size() && is_ws_ch(attrs[i])) ++i;
                if (i >= attrs.size()) break;
                size_t ks = i;
                while (i < attrs.size() && !is_ws_ch(attrs[i]) && attrs[i] != '=' && attrs[i] != '/' && attrs[i] != '>') ++i;
                size_t ke = i;
                while (i < attrs.size() && is_ws_ch(attrs[i])) ++i;
                if (i < attrs.size() && attrs[i] == '=') {
                    ++i;
                    while (i < attrs.size() && is_ws_ch(attrs[i])) ++i;
                    std::string v;
                    if (i < attrs.size() && (attrs[i] == '"' || attrs[i] == '\'')) {
                        char q = attrs[i++];
                        while (i < attrs.size() && attrs[i] != q) {
                            if (attrs[i] == '\\' && i + 1 < attrs.size()) { v.push_back(attrs[i + 1]); i += 2; }
                            else { v.push_back(attrs[i++]); }
                        }
                        if (i < attrs.size() && attrs[i] == q) ++i;
                    } else {
                        while (i < attrs.size() && !is_ws_ch(attrs[i]) && attrs[i] != '>') v.push_back(attrs[i++]);
                    }
                    if (ke - ks == klen && attrs.compare(ks, klen, key) == 0) {
                        val_out = std::move(v);
                        return true;
                    }
                }
            }
            return false;
        };
        auto parse_dsml_invokes = [&](const std::string& block, std::vector<ParsedToolCall>& out) {
            size_t pos = 0;
            size_t is0 = 0, ia0 = 0, ia1 = 0, ie0 = 0;
            while (find_dsml_tag(block, pos, false, "invoke", nullptr, is0, ia0, ia1, ie0)) {
                std::string fn_name;
                extract_attr(block.substr(ia0, ia1 - ia0), "name", fn_name);
                size_t cs0 = 0, ca0 = 0, ca1 = 0, ce0 = 0;
                size_t body_end = block.size();
                size_t next_pos = block.size();
                if (find_dsml_tag(block, ie0, true, "invoke", nullptr, cs0, ca0, ca1, ce0)) {
                    body_end = cs0;
                    next_pos = ce0;
                }
                if (!fn_name.empty()) {
                    std::string inv_body = block.substr(ie0, body_end - ie0);
                    std::string args = "{";
                    bool first_p = true;
                    size_t pcur = 0;
                    size_t ps0 = 0, pa0 = 0, pa1 = 0, pe0 = 0;
                    while (find_dsml_tag(inv_body, pcur, false, "parameter", nullptr, ps0, pa0, pa1, pe0)) {
                        std::string p_attrs = inv_body.substr(pa0, pa1 - pa0);
                        std::string pname, pstr = "true";
                        extract_attr(p_attrs, "name", pname);
                        extract_attr(p_attrs, "string", pstr);
                        size_t pcs0 = 0, pca0 = 0, pca1 = 0, pce0 = 0;
                        if (!find_dsml_tag(inv_body, pe0, true, "parameter", nullptr, pcs0, pca0, pca1, pce0)) break;
                        std::string pval = inv_body.substr(pe0, pcs0 - pe0);
                        if (!pname.empty()) {
                            if (!first_p) args.push_back(',');
                            first_p = false;
                            JsonVal::append_escaped_str(args, pname);
                            args.push_back(':');
                            if (pstr == "false") {
                                std::string tv = trim_str(pval);
                                JsonVal jv;
                                if (!tv.empty() && JsonParser::parse(tv, jv)) {
                                    jv.dump_to(args);
                                } else {
                                    JsonVal::append_escaped_str(args, pval);
                                }
                            } else {
                                JsonVal::append_escaped_str(args, pval);
                            }
                        }
                        pcur = pce0;
                    }
                    args.push_back('}');
                    out.push_back({make_id("call_"), std::move(fn_name), std::move(args)});
                }
                pos = next_pos;
            }
        };
        auto extract_dsml_all = [&](const std::string& raw, std::string& cleaned, std::vector<ParsedToolCall>& out) {
            cleaned.clear();
            out.clear();
            size_t pos = 0;
            size_t s0 = 0, a0 = 0, a1 = 0, e0 = 0;
            bool found_container = false;
            while (find_dsml_tag(raw, pos, false, "calls", "function_calls", s0, a0, a1, e0)) {
                found_container = true;
                cleaned.append(raw, pos, s0 - pos);
                size_t cs0 = 0, ca0 = 0, ca1 = 0, ce0 = 0;
                size_t bend = raw.size();
                size_t npos = raw.size();
                if (find_dsml_tag(raw, e0, true, "calls", "function_calls", cs0, ca0, ca1, ce0)) {
                    bend = cs0;
                    npos = ce0;
                }
                size_t before = out.size();
                parse_dsml_invokes(raw.substr(e0, bend - e0), out);
                if (out.size() == before) {
                    cleaned.append(raw, s0, npos - s0);
                }
                pos = npos;
            }
            if (found_container) {
                cleaned.append(raw, pos, raw.size() - pos);
            } else {
                // Fallback: bare <｜DSML｜ invoke ...> without outer calls wrapper
                size_t cur = 0;
                while (find_dsml_tag(raw, cur, false, "invoke", nullptr, s0, a0, a1, e0)) {
                    cleaned.append(raw, cur, s0 - cur);
                    size_t cs0 = 0, ca0 = 0, ca1 = 0, ce0 = 0;
                    size_t npos = raw.size();
                    if (find_dsml_tag(raw, e0, true, "invoke", nullptr, cs0, ca0, ca1, ce0)) {
                        npos = ce0;
                    }
                    size_t before = out.size();
                    parse_dsml_invokes(raw.substr(s0, npos - s0), out);
                    if (out.size() == before) {
                        cleaned.append(raw, s0, npos - s0);
                    }
                    cur = npos;
                }
                cleaned.append(raw, cur, raw.size() - cur);
            }
            if (!out.empty()) {
                while (!cleaned.empty() && is_ws_ch(cleaned.back())) cleaned.pop_back();
            }
        };

        auto req = std::make_shared<GenRequest>();
        req->req_id = make_id("chatcmpl-");
        bool start_in_thinking = false;
        bool stream = false;
        bool include_usage = true;
        bool release_tok_on_submit = true;

        if (mm_sidecar::has_multimodal_content(body)) {
            // Release burst coalescing token BEFORE blocking on sidecar vision encoding!
            tg.release_now();
            release_tok_on_submit = false;
            mm_sidecar::MMResult mm = mm_client.encode_raw_request(body, "/v1/chat/completions");
            if (!mm.ok) {
                send_json_error(fd, 400, "Bad Request", mm.error.empty() ? "multimodal encode failed" : mm.error);
                ::close(fd);
                return;
            }
            if (mm.num_mm_tokens > 0 && mm.hidden_size != (uint32_t)H_DIM) {
                send_json_error(fd, 500, "Internal Server Error",
                                "mm-sidecar hidden_size mismatch: got " + std::to_string(mm.hidden_size));
                ::close(fd);
                return;
            }
            req->prompt_ids     = std::move(mm.input_ids);
            req->is_multimodal  = (mm.num_mm_tokens > 0);
            req->mm_positions   = std::move(mm.mm_positions);
            req->mm_embeds_bf16 = std::move(mm.mm_embeds_bf16);
            req->mm_token_types = std::move(mm.mm_token_types);
            req->max_tokens     = mm.parsed.max_tokens;
            req->temperature    = mm.parsed.temperature;
            req->top_p          = mm.parsed.top_p;
            req->top_k          = mm.parsed.top_k;
            req->stop_strings   = std::move(mm.parsed.stop_strings);
            start_in_thinking   = mm.parsed.in_thinking;
            stream              = mm.parsed.stream;
            if (body.find("\"include_usage\":false") != std::string::npos ||
                body.find("\"include_usage\": false") != std::string::npos) {
                include_usage = false;
            }
            if (body.find("\"no_dspark\":true") != std::string::npos ||
                body.find("\"no_dspark\": true") != std::string::npos) {
                req->no_dspark = true;
            }
        } else {
            JsonVal jbody;
            if (!JsonParser::parse(body, jbody)) {
                send_json_resp(fd, 400, "Bad Request", "{\"error\":\"invalid json\"}");
                ::close(fd);
                return;
            }
            const JsonVal* msgs = jbody.get("messages");
            if (!msgs || !msgs->is_array() || msgs->a.empty()) {
                send_json_resp(fd, 400, "Bad Request", "{\"error\":\"messages is required\"}");
                ::close(fd);
                return;
            }

            std::string rendered = ByteLevelBPE::render_chat_template(*msgs, jbody, true, start_in_thinking);
            req->prompt_ids = tok.encode(rendered);
            if (const JsonVal* v = jbody.get("max_completion_tokens"); v && v->is_number()) req->max_tokens = (int)v->as_int();
            else if (const JsonVal* v2 = jbody.get("max_tokens"); v2 && v2->is_number()) req->max_tokens = (int)v2->as_int();
            else req->max_tokens = 1024;
            if (const JsonVal* v = jbody.get("temperature"); v && v->is_number()) req->temperature = (float)v->as_double();
            if (const JsonVal* v = jbody.get("top_p"); v && v->is_number()) req->top_p = (float)v->as_double();
            if (const JsonVal* v = jbody.get("top_k"); v && v->is_number()) req->top_k = (int)v->as_int();
            if (const JsonVal* v = jbody.get("stop")) {
                if (v->is_str()) req->stop_strings.push_back(v->s);
                else if (v->is_array()) for (const auto& s : v->a) if (s.is_str()) req->stop_strings.push_back(s.s);
            }
            if (const JsonVal* v = jbody.get("no_dspark"); v && v->is_bool()) req->no_dspark = v->b;
            stream = jbody.get("stream") ? jbody.get("stream")->as_bool(false) : false;
            if (const JsonVal* so = jbody.get("stream_options"); so && so->is_object()) {
                if (const JsonVal* iu = so->get("include_usage"); iu && iu->is_bool()) include_usage = iu->b;
            }
        }

        if (req->prompt_ids.empty()) {
            send_json_error(fd, 400, "Bad Request", "prompt is empty");
            ::close(fd);
            return;
        }
        if (req->prompt_ids.size() >= (size_t)MAX_SEQ) {
            send_json_error(fd, 400, "Bad Request",
                            "prompt_tokens (" + std::to_string(req->prompt_ids.size()) +
                            ") exceeds max_context_length (" + std::to_string(MAX_SEQ) + ")");
            ::close(fd);
            return;
        }
        req->max_tokens = std::max(1, std::min(req->max_tokens, MAX_SEQ - (int)req->prompt_ids.size()));
        req->start_in_thinking = start_in_thinking;
        req->init_rng_and_cal();

        const int prompt_tokens = (int)req->prompt_ids.size();
        const int64_t created = (int64_t)::time(nullptr);
        const std::string req_id = req->req_id;
        if (release_tok_on_submit) tg.disarm();
        sched.submit(req, release_tok_on_submit);

        StreamTextDecoder dec;
        dec.in_thinking = start_in_thinking;

        if (!stream) {
            int comp_toks = 0, cached_toks = 0;
            const char* finish_reason = "length";
            std::string think_all, text_all, dt, dc;
            TokenEvent ev;
            while (req->pop_event(ev)) {
                if (ev.is_error) {
                    send_json_resp(fd, 500, "Internal Server Error", "{\"error\":\"" + ev.error_msg + "\"}");
                    ::close(fd);
                    return;
                }
                ++comp_toks;
                cached_toks = ev.cached_tokens;
                if (ev.token_id != StreamTextDecoder::EOS_ID) {
                    dec.push(ev.token_id, tok.id_to_bytes, tok.is_special, dt, dc);
                    if (!dt.empty()) think_all += dt;
                    if (!dc.empty()) text_all += dc;
                }
                if (!req->stop_strings.empty() && hit_stop_string(text_all, req->stop_strings)) {
                    finish_reason = "stop";
                    req->cancelled.store(true);
                    break;
                }
                if (ev.finish_reason != 0) {
                    finish_reason = (ev.finish_reason == 1) ? "stop" : "length";
                    break;
                }
            }
            std::string cleaned_text;
            std::vector<ParsedToolCall> tool_calls;
            extract_dsml_all(text_all, cleaned_text, tool_calls);
            JsonVal msg = JsonVal::make_object();
            msg.set("role", JsonVal::make_str("assistant"));
            msg.set("content", JsonVal::make_str(tool_calls.empty() ? text_all : cleaned_text));
            if (!think_all.empty()) msg.set("reasoning_content", JsonVal::make_str(think_all));
            if (!tool_calls.empty()) {
                JsonVal tc_arr = JsonVal::make_array();
                for (const auto& tc : tool_calls) {
                    JsonVal fn = JsonVal::make_object();
                    fn.set("name", JsonVal::make_str(tc.name));
                    fn.set("arguments", JsonVal::make_str(tc.arguments));
                    JsonVal obj = JsonVal::make_object();
                    obj.set("id", JsonVal::make_str(tc.id));
                    obj.set("type", JsonVal::make_str("function"));
                    obj.set("function", std::move(fn));
                    tc_arr.push(std::move(obj));
                }
                msg.set("tool_calls", std::move(tc_arr));
                finish_reason = "tool_calls";
            }
            JsonVal ch = JsonVal::make_object();
            ch.set("index", JsonVal::make_int(0));
            ch.set("message", std::move(msg));
            ch.set("finish_reason", JsonVal::make_str(finish_reason));
            JsonVal choices = JsonVal::make_array();
            choices.push(std::move(ch));
            JsonVal ptd = JsonVal::make_object();
            ptd.set("cached_tokens", JsonVal::make_int(cached_toks));
            JsonVal usage = JsonVal::make_object();
            usage.set("prompt_tokens", JsonVal::make_int(prompt_tokens));
            usage.set("completion_tokens", JsonVal::make_int(comp_toks));
            usage.set("total_tokens", JsonVal::make_int(prompt_tokens + comp_toks));
            usage.set("prompt_tokens_details", std::move(ptd));
            JsonVal resp = JsonVal::make_object();
            resp.set("id", JsonVal::make_str(req_id));
            resp.set("object", JsonVal::make_str("chat.completion"));
            resp.set("created", JsonVal::make_int(created));
            resp.set("model", JsonVal::make_str(sched.model_id));
            resp.set("choices", std::move(choices));
            resp.set("usage", std::move(usage));
            send_json_resp(fd, 200, "OK", resp.dump());
            ::close(fd);
            return;
        }

        // Streaming SSE (zero Python, direct TCP send, zero-latency DSML tool_call filter!)
        if (!send_sse_headers(fd)) { req->cancelled.store(true); ::close(fd); return; }
        int comp_toks = 0, cached_toks = 0;
        bool first_sent = false;
        std::string dt, dc, acc_text, frame;
        frame.reserve(512);
        std::string dsml_pend, dsml_buf;
        bool in_dsml = false;
        std::vector<ParsedToolCall> stream_tcs;
        static const std::string kDsmlFw = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C";
        static const std::string kDsmlAs = "<|DSML|";
        auto partial_dsml_keep = [&](const std::string& b) -> size_t {
            size_t best = 0;
            for (const std::string* pat : {&kDsmlFw, &kDsmlAs}) {
                size_t maxk = std::min(b.size(), pat->size() - 1);
                for (size_t k = maxk; k > best; --k) {
                    if (b.compare(b.size() - k, k, *pat, 0, k) == 0) {
                        best = k;
                        break;
                    }
                }
            }
            return best;
        };
        auto filter_dsml_chunk = [&](const std::string& in_c, std::string& emit_c) {
            emit_c.clear();
            if (in_c.empty()) return;
            if (in_dsml) dsml_buf += in_c;
            else dsml_pend += in_c;
            while (true) {
                if (!in_dsml) {
                    size_t plen = 0;
                    size_t pos = find_dsml_prefix(dsml_pend, 0, false, plen);
                    if (pos != std::string::npos) {
                        emit_c.append(dsml_pend, 0, pos);
                        dsml_buf.assign(dsml_pend, pos, dsml_pend.size() - pos);
                        dsml_pend.clear();
                        in_dsml = true;
                        continue;
                    }
                    size_t keep = partial_dsml_keep(dsml_pend);
                    if (dsml_pend.size() > keep) {
                        emit_c.append(dsml_pend, 0, dsml_pend.size() - keep);
                        dsml_pend.erase(0, dsml_pend.size() - keep);
                    }
                    break;
                } else {
                    size_t cs0 = 0, ca0 = 0, ca1 = 0, ce0 = 0;
                    if (find_dsml_tag(dsml_buf, 0, true, "calls", "function_calls", cs0, ca0, ca1, ce0)) {
                        size_t before = stream_tcs.size();
                        parse_dsml_invokes(dsml_buf.substr(0, ce0), stream_tcs);
                        if (stream_tcs.size() == before) {
                            emit_c.append(dsml_buf, 0, ce0);
                        }
                        dsml_pend.assign(dsml_buf, ce0, dsml_buf.size() - ce0);
                        dsml_buf.clear();
                        in_dsml = false;
                        continue;
                    }
                    break;
                }
            }
        };
        auto send_delta_frame = [&](const std::string& r_txt, const std::string& c_txt) -> bool {
            if (first_sent && r_txt.empty() && c_txt.empty()) return true;
            frame.clear();
            frame += "data: {\"id\":\""; frame += req_id;
            frame += "\",\"object\":\"chat.completion.chunk\",\"created\":";
            frame += std::to_string(created);
            frame += ",\"model\":\""; frame += sched.model_id;
            frame += "\",\"choices\":[{\"index\":0,\"delta\":{";
            bool need_comma = false;
            if (!first_sent) {
                frame += "\"role\":\"assistant\"";
                first_sent = true;
                need_comma = true;
            }
            if (!r_txt.empty()) {
                if (need_comma) frame.push_back(',');
                frame += "\"reasoning_content\":";
                JsonVal::append_escaped_str(frame, r_txt);
                need_comma = true;
            }
            if (!c_txt.empty()) {
                if (need_comma) frame.push_back(',');
                frame += "\"content\":";
                JsonVal::append_escaped_str(frame, c_txt);
            }
            frame += "},\"finish_reason\":null}]}\n\n";
            return send_all(fd, frame.data(), frame.size());
        };
        TokenEvent ev;
        bool timed_out = false;
        while (req->pop_event_for(ev, 10000, timed_out)) {
            if (timed_out) {
                static const char ka[] = ": keepalive\n\n";
                if (!send_all(fd, ka, sizeof(ka) - 1)) {
                    req->cancelled.store(true);
                    break;
                }
                continue;
            }
            if (ev.is_error) {
                frame = "data: {\"error\":{\"message\":\"" + ev.error_msg + "\"}}\n\n";
                send_all(fd, frame.data(), frame.size());
                break;
            }
            ++comp_toks;
            cached_toks = ev.cached_tokens;
            dt.clear(); dc.clear();
            if (ev.token_id != StreamTextDecoder::EOS_ID) {
                dec.push(ev.token_id, tok.id_to_bytes, tok.is_special, dt, dc);
            }
            if (!req->stop_strings.empty() && !dc.empty()) {
                acc_text += dc;
                if (hit_stop_string(acc_text, req->stop_strings)) {
                    ev.finish_reason = 1;
                    req->cancelled.store(true);
                }
            }
            std::string emit_c;
            if (!dc.empty()) filter_dsml_chunk(dc, emit_c);
            if (!dt.empty() || !emit_c.empty() || (!first_sent && !in_dsml && dsml_pend.empty())) {
                if (!send_delta_frame(dt, emit_c)) {
                    req->cancelled.store(true);
                    break;
                }
            }
            if (ev.finish_reason != 0) {
                std::string tail_c;
                if (!dsml_pend.empty()) { tail_c += dsml_pend; dsml_pend.clear(); }
                if (in_dsml && !dsml_buf.empty()) {
                    size_t before = stream_tcs.size();
                    parse_dsml_invokes(dsml_buf, stream_tcs);
                    if (stream_tcs.size() == before) tail_c += dsml_buf;
                    dsml_buf.clear();
                    in_dsml = false;
                }
                if (!tail_c.empty()) {
                    if (!send_delta_frame("", tail_c)) break;
                }
                const char* fr = (ev.finish_reason == 1) ? "stop" : "length";
                if (!stream_tcs.empty()) {
                    fr = "tool_calls";
                    frame.clear();
                    frame += "data: {\"id\":\""; frame += req_id;
                    frame += "\",\"object\":\"chat.completion.chunk\",\"created\":";
                    frame += std::to_string(created);
                    frame += ",\"model\":\""; frame += sched.model_id;
                    frame += "\",\"choices\":[{\"index\":0,\"delta\":{";
                    if (!first_sent) {
                        frame += "\"role\":\"assistant\",";
                        first_sent = true;
                    }
                    frame += "\"tool_calls\":[";
                    for (size_t i = 0; i < stream_tcs.size(); ++i) {
                        if (i > 0) frame.push_back(',');
                        frame += "{\"index\":"; frame += std::to_string(i);
                        frame += ",\"id\":"; JsonVal::append_escaped_str(frame, stream_tcs[i].id);
                        frame += ",\"type\":\"function\",\"function\":{\"name\":";
                        JsonVal::append_escaped_str(frame, stream_tcs[i].name);
                        frame += ",\"arguments\":";
                        JsonVal::append_escaped_str(frame, stream_tcs[i].arguments);
                        frame += "}}";
                    }
                    frame += "]},\"finish_reason\":null}]}\n\n";
                    if (!send_all(fd, frame.data(), frame.size())) break;
                }
                frame.clear();
                frame += "data: {\"id\":\""; frame += req_id;
                frame += "\",\"object\":\"chat.completion.chunk\",\"created\":";
                frame += std::to_string(created);
                frame += ",\"model\":\""; frame += sched.model_id;
                frame += "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"";
                frame += fr; frame += "\"}]";
                if (include_usage) {
                    frame += ",\"usage\":{\"prompt_tokens\":"; frame += std::to_string(prompt_tokens);
                    frame += ",\"completion_tokens\":"; frame += std::to_string(comp_toks);
                    frame += ",\"total_tokens\":"; frame += std::to_string(prompt_tokens + comp_toks);
                    frame += ",\"prompt_tokens_details\":{\"cached_tokens\":"; frame += std::to_string(cached_toks);
                    frame += "}}";
                }
                frame += "}\n\ndata: [DONE]\n\n";
                send_all(fd, frame.data(), frame.size());
                break;
            }
        }
        req->cancelled.store(true);
        ::close(fd);
        return;
    }

    if (method == "POST" && path == "/v1/completions") {
        JsonVal jbody;
        if (!JsonParser::parse(body, jbody)) {
            send_json_resp(fd, 400, "Bad Request", "{\"error\":\"invalid json\"}");
            ::close(fd);
            return;
        }
        std::string prompt_str;
        if (const JsonVal* pv = jbody.get("prompt")) {
            if (pv->is_str()) prompt_str = pv->s;
            else if (pv->is_array() && !pv->a.empty() && pv->a[0].is_str()) prompt_str = pv->a[0].s;
        }
        std::vector<int32_t> prompt_ids = tok.encode(prompt_str);
        if (prompt_ids.empty() || prompt_ids[0] != 0) {
            prompt_ids.insert(prompt_ids.begin(), 0); // BOS <｜begin▁of▁sentence｜>
        }

        if (prompt_ids.size() >= (size_t)MAX_SEQ) {
            send_json_error(fd, 400, "Bad Request",
                            "prompt_tokens (" + std::to_string(prompt_ids.size()) +
                            ") exceeds max_context_length (" + std::to_string(MAX_SEQ) + ")");
            ::close(fd);
            return;
        }

        auto req = std::make_shared<GenRequest>();
        req->req_id = make_id("cmpl-");
        req->prompt_ids = std::move(prompt_ids);
        if (const JsonVal* v = jbody.get("max_tokens"); v && v->is_number()) req->max_tokens = (int)v->as_int();
        else req->max_tokens = 256;
        req->max_tokens = std::max(1, std::min(req->max_tokens, MAX_SEQ - (int)req->prompt_ids.size()));
        if (const JsonVal* v = jbody.get("temperature"); v && v->is_number()) req->temperature = (float)v->as_double();
        if (const JsonVal* v = jbody.get("top_p"); v && v->is_number()) req->top_p = (float)v->as_double();
        if (const JsonVal* v = jbody.get("top_k"); v && v->is_number()) req->top_k = (int)v->as_int();
        if (const JsonVal* v = jbody.get("stop")) {
            if (v->is_str()) req->stop_strings.push_back(v->s);
            else if (v->is_array()) for (const auto& s : v->a) if (s.is_str()) req->stop_strings.push_back(s.s);
        }
        req->start_in_thinking = false;
        if (const JsonVal* v = jbody.get("no_dspark"); v && v->is_bool()) req->no_dspark = v->b;
        req->init_rng_and_cal();

        bool stream = jbody.get("stream") ? jbody.get("stream")->as_bool(false) : false;
        bool echo = jbody.get("echo") ? jbody.get("echo")->as_bool(false) : false;
        bool include_usage = true;
        if (const JsonVal* so = jbody.get("stream_options"); so && so->is_object()) {
            if (const JsonVal* iu = so->get("include_usage"); iu && iu->is_bool()) include_usage = iu->b;
        }

        const int prompt_tokens = (int)req->prompt_ids.size();
        const int64_t created = (int64_t)::time(nullptr);
        const std::string req_id = req->req_id;
        tg.disarm();
        sched.submit(req, true);

        StreamTextDecoder dec;
        dec.in_thinking = false;
        dec.has_content = true;

        if (!stream) {
            int comp_toks = 0, cached_toks = 0;
            const char* finish_reason = "length";
            std::string text_all = echo ? prompt_str : std::string();
            std::string dt, dc;
            TokenEvent ev;
            while (req->pop_event(ev)) {
                if (ev.is_error) {
                    send_json_resp(fd, 500, "Internal Server Error", "{\"error\":\"" + ev.error_msg + "\"}");
                    ::close(fd);
                    return;
                }
                ++comp_toks;
                cached_toks = ev.cached_tokens;
                if (ev.token_id != StreamTextDecoder::EOS_ID) {
                    dec.push(ev.token_id, tok.id_to_bytes, tok.is_special, dt, dc);
                    if (!dt.empty()) text_all += dt;
                    if (!dc.empty()) text_all += dc;
                }
                if (!req->stop_strings.empty() && hit_stop_string(text_all, req->stop_strings)) {
                    finish_reason = "stop";
                    req->cancelled.store(true);
                    break;
                }
                if (ev.finish_reason != 0) {
                    finish_reason = (ev.finish_reason == 1) ? "stop" : "length";
                    break;
                }
            }
            JsonVal ch = JsonVal::make_object();
            ch.set("index", JsonVal::make_int(0));
            ch.set("text", JsonVal::make_str(text_all));
            ch.set("logprobs", JsonVal::make_null());
            ch.set("finish_reason", JsonVal::make_str(finish_reason));
            JsonVal choices = JsonVal::make_array();
            choices.push(std::move(ch));
            JsonVal ptd = JsonVal::make_object();
            ptd.set("cached_tokens", JsonVal::make_int(cached_toks));
            JsonVal usage = JsonVal::make_object();
            usage.set("prompt_tokens", JsonVal::make_int(prompt_tokens));
            usage.set("completion_tokens", JsonVal::make_int(comp_toks));
            usage.set("total_tokens", JsonVal::make_int(prompt_tokens + comp_toks));
            usage.set("prompt_tokens_details", std::move(ptd));
            JsonVal resp = JsonVal::make_object();
            resp.set("id", JsonVal::make_str(req_id));
            resp.set("object", JsonVal::make_str("text_completion"));
            resp.set("created", JsonVal::make_int(created));
            resp.set("model", JsonVal::make_str(sched.model_id));
            resp.set("choices", std::move(choices));
            resp.set("usage", std::move(usage));
            send_json_resp(fd, 200, "OK", resp.dump());
            ::close(fd);
            return;
        }

        // Streaming SSE for /v1/completions
        if (!send_sse_headers(fd)) { req->cancelled.store(true); ::close(fd); return; }
        int comp_toks = 0, cached_toks = 0;
        std::string dt, dc, acc_text, frame;
        frame.reserve(512);
        if (echo && !prompt_str.empty()) {
            frame = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + sched.model_id +
                    "\",\"choices\":[{\"index\":0,\"text\":";
            JsonVal::append_escaped_str(frame, prompt_str);
            frame += ",\"logprobs\":null,\"finish_reason\":null}]}\n\n";
            if (!send_all(fd, frame.data(), frame.size())) { req->cancelled.store(true); ::close(fd); return; }
        }
        TokenEvent ev;
        bool timed_out = false;
        while (req->pop_event_for(ev, 10000, timed_out)) {
            if (timed_out) {
                static const char ka[] = ": keepalive\n\n";
                if (!send_all(fd, ka, sizeof(ka) - 1)) {
                    req->cancelled.store(true);
                    break;
                }
                continue;
            }
            if (ev.is_error) {
                frame = "data: {\"error\":{\"message\":\"" + ev.error_msg + "\"}}\n\n";
                send_all(fd, frame.data(), frame.size());
                break;
            }
            ++comp_toks;
            cached_toks = ev.cached_tokens;
            dt.clear(); dc.clear();
            if (ev.token_id != StreamTextDecoder::EOS_ID) {
                dec.push(ev.token_id, tok.id_to_bytes, tok.is_special, dt, dc);
            }
            std::string piece = dt + dc;
            if (!req->stop_strings.empty() && !piece.empty()) {
                acc_text += piece;
                if (hit_stop_string(acc_text, req->stop_strings)) {
                    ev.finish_reason = 1;
                    req->cancelled.store(true);
                }
            }
            if (!piece.empty()) {
                frame.clear();
                frame += "data: {\"id\":\""; frame += req_id;
                frame += "\",\"object\":\"text_completion\",\"created\":";
                frame += std::to_string(created);
                frame += ",\"model\":\""; frame += sched.model_id;
                frame += "\",\"choices\":[{\"index\":0,\"text\":";
                JsonVal::append_escaped_str(frame, piece);
                frame += ",\"logprobs\":null,\"finish_reason\":null}]}\n\n";
                if (!send_all(fd, frame.data(), frame.size())) {
                    req->cancelled.store(true);
                    break;
                }
            }
            if (ev.finish_reason != 0) {
                const char* fr = (ev.finish_reason == 1) ? "stop" : "length";
                frame.clear();
                frame += "data: {\"id\":\""; frame += req_id;
                frame += "\",\"object\":\"text_completion\",\"created\":";
                frame += std::to_string(created);
                frame += ",\"model\":\""; frame += sched.model_id;
                frame += "\",\"choices\":[{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":\"";
                frame += fr; frame += "\"}]";
                if (include_usage) {
                    frame += ",\"usage\":{\"prompt_tokens\":"; frame += std::to_string(prompt_tokens);
                    frame += ",\"completion_tokens\":"; frame += std::to_string(comp_toks);
                    frame += ",\"total_tokens\":"; frame += std::to_string(prompt_tokens + comp_toks);
                    frame += ",\"prompt_tokens_details\":{\"cached_tokens\":"; frame += std::to_string(cached_toks);
                    frame += "}}";
                }
                frame += "}\n\ndata: [DONE]\n\n";
                send_all(fd, frame.data(), frame.size());
                break;
            }
        }
        req->cancelled.store(true);
        ::close(fd);
        return;
    }

    if (method == "POST" && path == "/v1/messages") {
        auto req = std::make_shared<GenRequest>();
        req->req_id = make_id("msg_");
        bool start_in_thinking = false;
        bool stream = false;
        bool release_tok_on_submit = true;

        if (mm_sidecar::has_multimodal_content(body)) {
            tg.release_now();
            release_tok_on_submit = false;
            mm_sidecar::MMResult mm = mm_client.encode_raw_request(body, "/v1/messages");
            if (!mm.ok) {
                send_json_error(fd, 400, "Bad Request", mm.error.empty() ? "multimodal encode failed" : mm.error);
                ::close(fd);
                return;
            }
            if (mm.num_mm_tokens > 0 && mm.hidden_size != (uint32_t)H_DIM) {
                send_json_error(fd, 500, "Internal Server Error",
                                "mm-sidecar hidden_size mismatch: got " + std::to_string(mm.hidden_size));
                ::close(fd);
                return;
            }
            req->prompt_ids     = std::move(mm.input_ids);
            req->is_multimodal  = (mm.num_mm_tokens > 0);
            req->mm_positions   = std::move(mm.mm_positions);
            req->mm_embeds_bf16 = std::move(mm.mm_embeds_bf16);
            req->mm_token_types = std::move(mm.mm_token_types);
            req->max_tokens     = mm.parsed.max_tokens;
            req->temperature    = mm.parsed.temperature;
            req->top_p          = mm.parsed.top_p;
            req->top_k          = mm.parsed.top_k;
            req->stop_strings   = std::move(mm.parsed.stop_strings);
            start_in_thinking   = mm.parsed.in_thinking;
            stream              = mm.parsed.stream;
            if (body.find("\"no_dspark\":true") != std::string::npos ||
                body.find("\"no_dspark\": true") != std::string::npos) {
                req->no_dspark = true;
            }
        } else {
            JsonVal jbody;
            if (!JsonParser::parse(body, jbody)) {
                send_json_resp(fd, 400, "Bad Request", "{\"error\":\"invalid json\"}");
                ::close(fd);
                return;
            }
            JsonVal norm_msgs = JsonVal::make_array();
            if (const JsonVal* sp = jbody.get("system")) {
                std::string stxt;
                if (sp->is_str()) stxt = sp->s;
                else if (sp->is_array()) {
                    for (const auto& b : sp->a) {
                        if (b.is_object() && b.get("text")) {
                            if (!stxt.empty()) stxt.push_back('\n');
                            stxt += b.get("text")->as_str();
                        }
                    }
                }
                if (!stxt.empty()) {
                    JsonVal sm = JsonVal::make_object();
                    sm.set("role", JsonVal::make_str("system"));
                    sm.set("content", JsonVal::make_str(stxt));
                    norm_msgs.push(std::move(sm));
                }
            }
            if (const JsonVal* rm = jbody.get("messages"); rm && rm->is_array()) {
                for (const auto& m : rm->a) {
                    if (!m.is_object()) continue;
                    JsonVal nm = JsonVal::make_object();
                    nm.set("role", JsonVal::make_str(m.get("role") ? m.get("role")->as_str() : "user"));
                    nm.set("content", JsonVal::make_str(ByteLevelBPE::extract_text_content(m.get("content"))));
                    norm_msgs.push(std::move(nm));
                }
            }

            // Anthropic default: thinking OFF unless explicitly requested!
            std::string rendered = ByteLevelBPE::render_chat_template(norm_msgs, jbody, false, start_in_thinking);
            req->prompt_ids = tok.encode(rendered);
            if (const JsonVal* v = jbody.get("max_tokens"); v && v->is_number()) req->max_tokens = (int)v->as_int();
            else req->max_tokens = 1024;
            if (const JsonVal* v = jbody.get("temperature"); v && v->is_number()) req->temperature = (float)v->as_double();
            if (const JsonVal* v = jbody.get("top_p"); v && v->is_number()) req->top_p = (float)v->as_double();
            if (const JsonVal* v = jbody.get("top_k"); v && v->is_number()) req->top_k = (int)v->as_int();
            if (const JsonVal* v = jbody.get("stop_sequences"); v && v->is_array()) {
                for (const auto& s : v->a) if (s.is_str()) req->stop_strings.push_back(s.s);
            }
            if (const JsonVal* v = jbody.get("no_dspark"); v && v->is_bool()) req->no_dspark = v->b;
            stream = jbody.get("stream") ? jbody.get("stream")->as_bool(false) : false;
        }

        if (req->prompt_ids.empty()) {
            send_json_error(fd, 400, "Bad Request", "prompt is empty");
            ::close(fd);
            return;
        }
        if (req->prompt_ids.size() >= (size_t)MAX_SEQ) {
            send_json_error(fd, 400, "Bad Request",
                            "prompt_tokens (" + std::to_string(req->prompt_ids.size()) +
                            ") exceeds max_context_length (" + std::to_string(MAX_SEQ) + ")");
            ::close(fd);
            return;
        }
        req->max_tokens = std::max(1, std::min(req->max_tokens, MAX_SEQ - (int)req->prompt_ids.size()));
        req->start_in_thinking = start_in_thinking;
        req->init_rng_and_cal();

        const int prompt_tokens = (int)req->prompt_ids.size();
        const std::string msg_id = req->req_id;
        if (release_tok_on_submit) tg.disarm();
        sched.submit(req, release_tok_on_submit);

        StreamTextDecoder dec;
        dec.in_thinking = start_in_thinking;

        if (!stream) {
            int comp_toks = 0, cached_toks = 0;
            const char* stop_reason = "max_tokens";
            std::string think_all, text_all, dt, dc;
            TokenEvent ev;
            while (req->pop_event(ev)) {
                if (ev.is_error) {
                    send_json_resp(fd, 500, "Internal Server Error", "{\"error\":\"" + ev.error_msg + "\"}");
                    ::close(fd);
                    return;
                }
                ++comp_toks;
                cached_toks = ev.cached_tokens;
                if (ev.token_id != StreamTextDecoder::EOS_ID) {
                    dec.push(ev.token_id, tok.id_to_bytes, tok.is_special, dt, dc);
                    if (!dt.empty()) think_all += dt;
                    if (!dc.empty()) text_all += dc;
                }
                if (!req->stop_strings.empty() && hit_stop_string(text_all, req->stop_strings)) {
                    stop_reason = "stop_sequence";
                    req->cancelled.store(true);
                    break;
                }
                if (ev.finish_reason != 0) {
                    stop_reason = (ev.finish_reason == 1) ? "end_turn" : "max_tokens";
                    break;
                }
            }
            JsonVal blocks = JsonVal::make_array();
            if (!think_all.empty()) {
                JsonVal tb = JsonVal::make_object();
                tb.set("type", JsonVal::make_str("thinking"));
                tb.set("thinking", JsonVal::make_str(think_all));
                blocks.push(std::move(tb));
            }
            {
                JsonVal tb = JsonVal::make_object();
                tb.set("type", JsonVal::make_str("text"));
                tb.set("text", JsonVal::make_str(text_all));
                blocks.push(std::move(tb));
            }
            JsonVal usage = JsonVal::make_object();
            usage.set("input_tokens", JsonVal::make_int(prompt_tokens));
            usage.set("cache_read_input_tokens", JsonVal::make_int(cached_toks));
            usage.set("output_tokens", JsonVal::make_int(comp_toks));
            JsonVal resp = JsonVal::make_object();
            resp.set("id", JsonVal::make_str(msg_id));
            resp.set("type", JsonVal::make_str("message"));
            resp.set("role", JsonVal::make_str("assistant"));
            resp.set("model", JsonVal::make_str(sched.model_id));
            resp.set("content", std::move(blocks));
            resp.set("stop_reason", JsonVal::make_str(stop_reason));
            resp.set("stop_sequence", JsonVal::make_null());
            resp.set("usage", std::move(usage));
            send_json_resp(fd, 200, "OK", resp.dump());
            ::close(fd);
            return;
        }

        // Anthropic SSE
        if (!send_sse_headers(fd)) { req->cancelled.store(true); ::close(fd); return; }
        std::string frame;
        frame.reserve(512);
        frame = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" + msg_id +
                "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + sched.model_id +
                "\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":" + std::to_string(prompt_tokens) +
                ",\"output_tokens\":0}}}\n\n";
        if (!send_all(fd, frame.data(), frame.size())) { req->cancelled.store(true); ::close(fd); return; }

        int comp_toks = 0, cached_toks = 0, block_idx = 0;
        int cur_type = 0; // 0=none, 1=thinking, 2=text
        std::string dt, dc, acc_text;
        TokenEvent ev;
        bool timed_out = false;
        while (req->pop_event_for(ev, 10000, timed_out)) {
            if (timed_out) {
                static const char ka[] = ": keepalive\n\n";
                if (!send_all(fd, ka, sizeof(ka) - 1)) {
                    req->cancelled.store(true);
                    break;
                }
                continue;
            }
            if (ev.is_error) {
                frame = "event: error\ndata: {\"type\":\"error\",\"error\":{\"message\":\"" + ev.error_msg + "\"}}\n\n";
                send_all(fd, frame.data(), frame.size());
                break;
            }
            ++comp_toks;
            cached_toks = ev.cached_tokens;
            dt.clear(); dc.clear();
            if (ev.token_id != StreamTextDecoder::EOS_ID) {
                dec.push(ev.token_id, tok.id_to_bytes, tok.is_special, dt, dc);
            }
            if (!dt.empty()) {
                frame.clear();
                if (cur_type != 1) {
                    if (cur_type != 0) {
                        frame += "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" + std::to_string(block_idx) + "}\n\n";
                        ++block_idx;
                    }
                    cur_type = 1;
                    frame += "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" + std::to_string(block_idx) +
                             ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n";
                }
                frame += "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" + std::to_string(block_idx) +
                         ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":";
                JsonVal::append_escaped_str(frame, dt);
                frame += "}}\n\n";
                if (!send_all(fd, frame.data(), frame.size())) { req->cancelled.store(true); break; }
            }
            if (!dc.empty()) {
                acc_text += dc;
                if (!req->stop_strings.empty() && hit_stop_string(acc_text, req->stop_strings)) {
                    ev.finish_reason = 1;
                    req->cancelled.store(true);
                }
                frame.clear();
                if (cur_type != 2) {
                    if (cur_type != 0) {
                        frame += "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" + std::to_string(block_idx) + "}\n\n";
                        ++block_idx;
                    }
                    cur_type = 2;
                    frame += "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" + std::to_string(block_idx) +
                             ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
                }
                frame += "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" + std::to_string(block_idx) +
                         ",\"delta\":{\"type\":\"text_delta\",\"text\":";
                JsonVal::append_escaped_str(frame, dc);
                frame += "}}\n\n";
                if (!send_all(fd, frame.data(), frame.size())) { req->cancelled.store(true); break; }
            }
            if (ev.finish_reason != 0) {
                const char* sr = (ev.finish_reason == 1) ? "end_turn" : "max_tokens";
                frame.clear();
                if (cur_type != 0) {
                    frame += "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" + std::to_string(block_idx) + "}\n\n";
                }
                frame += "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"";
                frame += sr;
                frame += "\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":";
                frame += std::to_string(comp_toks);
                frame += ",\"cache_read_input_tokens\":";
                frame += std::to_string(cached_toks);
                frame += "}}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
                send_all(fd, frame.data(), frame.size());
                break;
            }
        }
        req->cancelled.store(true);
        ::close(fd);
        return;
    }

    send_json_resp(fd, 404, "Not Found", "{\"error\":\"not found\"}");
    ::close(fd);
}

int main(int argc, char** argv) {
    ::signal(SIGPIPE, SIG_IGN);
    ::signal(SIGINT, handle_sig);
    ::signal(SIGTERM, handle_sig);

    const char* env_model = std::getenv("MODEL_DIR");
    if (!env_model || !env_model[0]) env_model = std::getenv("DS41_MODEL_DIR");
    std::string model_dir = env_model ? std::string(env_model)
        : (std::string(std::getenv("HOME") ? std::getenv("HOME") : ".") + "/models/deepseek/DeepSeek-V4.1-Flash-1214-MLX-Lossless");
    std::string metallib = "build/ds41.metallib";
    std::string engram_bin = "build/engram_meta.bin";
    std::string model_id = std::getenv("MODEL_ID") ? std::getenv("MODEL_ID") : "deepseek-v4.1-flash-1214";
    std::string host = std::getenv("HOST") ? std::getenv("HOST") : "0.0.0.0";
    int port = std::getenv("PORT") ? std::atoi(std::getenv("PORT")) : 8118;
    bool test_tok_only = false;
    bool run_diag = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--model" || a == "--model-dir") && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--metallib" && i + 1 < argc) metallib = argv[++i];
        else if (a == "--engram-bin" && i + 1 < argc) engram_bin = argv[++i];
        else if (a == "--model-id" && i + 1 < argc) model_id = argv[++i];
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--test-tokenizer") test_tok_only = true;
        else if (a == "--diag") run_diag = true;
    }

    auto t0 = std::chrono::steady_clock::now();
    ByteLevelBPE tok;
    if (test_tok_only) {
        if (!tok.load(model_dir)) return 1;
        // Read JSON test cases from stdin, print encoded token IDs per line as JSON array!
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            JsonVal j;
            if (!JsonParser::parse(line, j)) { printf("[]\n"); continue; }
            std::vector<int32_t> ids;
            if (const JsonVal* msgs = j.get("messages"); msgs && msgs->is_array()) {
                bool sth = false;
                bool def_th = j.get("default_thinking") ? j.get("default_thinking")->as_bool(true) : true;
                std::string r = ByteLevelBPE::render_chat_template(*msgs, j, def_th, sth);
                ids = tok.encode(r);
            } else if (const JsonVal* txt = j.get("text"); txt && txt->is_str()) {
                ids = tok.encode(txt->s);
            }
            printf("[");
            for (size_t k = 0; k < ids.size(); ++k) printf("%s%d", k ? "," : "", ids[k]);
            printf("]\n");
            fflush(stdout);
        }
        return 0;
    }

    // Overlap tokenizer JSON parse + regex compile WITH 287 GiB NVMe weight load!
    bool tok_ok = false;
    std::thread tok_thr([&]() { tok_ok = tok.load(model_dir); });
    Engine eng;
    bool eng_ok = eng.init(model_dir, metallib);
    tok_thr.join();
    if (!tok_ok || !eng_ok) return 1;
    if (!load_engram_meta_bin(engram_bin, eng.engram)) return 1;

    if (run_diag) {
        printf("\n=== DS41 LOSSLESS KERNEL BISECT DIAGNOSTIC ===\n");
        // 1. Verify EngramDirectTable gather_rows against direct raw pread!
        for (int t = 0; t < 2; ++t) {
            int64_t test_rows[8] = {0, 1, 7, 12345, 999999, 12345678, 12345, 7};
            std::vector<uint8_t> gw(8 * 256, 0), gs(8 * 8, 0);
            eng.engram.gather_sync(t, test_rows, 8, gw.data(), gs.data());
            int w_err = 0, s_err = 0;
            for (int i = 0; i < 8; ++i) {
                uint8_t rw[256] = {}, rs[8] = {};
                bool okw = pread_exact(eng.engram.tables[t].fd, rw, 256, (off_t)(eng.engram.tables[t].weight_off + (size_t)test_rows[i] * 256u));
                bool oks = pread_exact(eng.engram.tables[t].fd, rs, 8,   (off_t)(eng.engram.tables[t].scale_off  + (size_t)test_rows[i] * 8u));
                if (!okw || std::memcmp(rw, gw.data() + i * 256, 256) != 0) ++w_err;
                if (!oks || std::memcmp(rs, gs.data() + i * 8, 8) != 0) ++s_err;
            }
            printf("[DIAG 1] Engram Table %d: w_err=%d/8 s_err=%d/8 (n_rows=%lld)\n",
                   t, w_err, s_err, (long long)eng.engram.tables[t].n_rows);
        }

        auto argmax_top5 = [&](const float* lg, const char* tag) {
            std::vector<std::pair<float, int>> v(VOCAB_SIZE);
            for (int i = 0; i < VOCAB_SIZE; ++i) v[i] = {lg[i], i};
            std::partial_sort(v.begin(), v.begin() + 5, v.end(), [](auto& a, auto& b){ return a.first > b.first; });
            printf("  %s top5: ", tag);
            for (int i = 0; i < 5; ++i) {
                std::string s = (v[i].second < (int)tok.id_to_bytes.size()) ? tok.id_to_bytes[v[i].second] : "?";
                for (char& c : s) if (c == '\n') c = ' ';
                printf("(%d:'%s' %.2f) ", v[i].second, s.c_str(), v[i].first);
            }
            printf("\n");
            return v[0].second;
        };
        auto compare_logits = [&](const float* a, const float* b, const char* name) {
            double max_d = 0.0, mean_d = 0.0;
            int am_a = 0, am_b = 0;
            int n_nan = 0;
            for (int i = 0; i < VOCAB_SIZE; ++i) {
                if (std::isnan(b[i]) || std::isinf(b[i])) ++n_nan;
                double d = std::fabs((double)a[i] - (double)b[i]);
                if (d > max_d) max_d = d;
                mean_d += d;
                if (a[i] > a[am_a]) am_a = i;
                if (b[i] > b[am_b]) am_b = i;
            }
            printf("[DIAG CMP] %-24s | argmax %d vs %d (%s) | max_diff=%.4f mean_diff=%.5f nan=%d\n",
                   name, am_a, am_b, (am_a == am_b) ? "MATCH" : "MISMATCH!", max_d, mean_d / VOCAB_SIZE, n_nan);
        };

        // 2. Test M=1 sequential oracle vs M=11 (Split-K!) vs M=4
        std::string p_short = "<｜begin▁of▁sentence｜><｜User｜>What is 2+2?<｜Assistant｜></think>";
        std::vector<int32_t> ids_s = tok.encode(p_short);
        printf("[DIAG 2] Short prompt len=%zu\n", ids_s.size());

        std::vector<float> lg_seq(VOCAB_SIZE), lg_batch(VOCAB_SIZE);
        eng.reset_slot(0);
        for (size_t i = 0; i < ids_s.size(); ++i) {
            bool last = (i + 1 == ids_s.size());
            eng.forward_slot(0, &ids_s[i], 1, last, false, false, false, last ? lg_seq.data() : nullptr);
        }
        int t_seq = argmax_top5(lg_seq.data(), "M=1_seq");

        // Generate 16 AR tokens from M=1 sequential state to check coherence!
        std::vector<int32_t> ar_gen;
        int32_t cur = t_seq;
        for (int k = 0; k < 16; ++k) {
            ar_gen.push_back(cur);
            if (cur == StreamTextDecoder::EOS_ID) break;
            eng.forward_slot(0, &cur, 1, true, false, false, false, lg_batch.data());
            cur = (int32_t)(std::max_element(lg_batch.begin(), lg_batch.end()) - lg_batch.begin());
        }
        printf("  M=1_seq AR 16 toks (%zu): ", ar_gen.size());
        for (int32_t id : ar_gen) printf("%d ", id);
        printf("\n  M=1_seq AR text: '");
        for (int32_t id : ar_gen) if (id < (int)tok.id_to_bytes.size()) printf("%s", tok.id_to_bytes[id].c_str());
        printf("'\n");

        // Now run same prompt in ONE forward_slot(M=ids_s.size()) (hits M=9..32 Split-K!)
        eng.reset_slot(0);
        eng.forward_slot(0, ids_s.data(), (int)ids_s.size(), true, false, false, false, lg_batch.data());
        compare_logits(lg_seq.data(), lg_batch.data(), "M=len(9..32) vs M=1_seq");
        argmax_top5(lg_batch.data(), "M=len");

        // Now test M=4 (first 4 tokens -> bypasses Split-K!)
        std::vector<float> lg4_seq(VOCAB_SIZE), lg4_bat(VOCAB_SIZE);
        eng.reset_slot(0);
        for (int i = 0; i < 4; ++i) eng.forward_slot(0, &ids_s[i], 1, i == 3, false, false, false, (i == 3) ? lg4_seq.data() : nullptr);
        eng.reset_slot(0);
        eng.forward_slot(0, ids_s.data(), 4, true, false, false, false, lg4_bat.data());
        compare_logits(lg4_seq.data(), lg4_bat.data(), "M=4 vs M=1_seq");

        // Now test M=6 (DSpark verify width!)
        std::vector<float> lg6_seq(VOCAB_SIZE), lg6_bat(VOCAB_SIZE);
        eng.reset_slot(0);
        for (int i = 0; i < 6; ++i) eng.forward_slot(0, &ids_s[i], 1, i == 5, false, false, false, (i == 5) ? lg6_seq.data() : nullptr);
        eng.reset_slot(0);
        eng.forward_slot(0, ids_s.data(), 6, true, false, false, false, lg6_bat.data());
        compare_logits(lg6_seq.data(), lg6_bat.data(), "M=6 vs M=1_seq");

        // 3. Test M=140 (hits hc_mix_nax_fused + deq_kv_win + csa2_flash_nax + moe_sg_nax + moe_combine_sorted!)
        std::string p_140 = "<｜begin▁of▁sentence｜><｜User｜>";
        for (int i = 0; i < 16; ++i) p_140 += "The capital of France is Paris and 2+2 equals 4. ";
        p_140 += "What is the capital of France?<｜Assistant｜></think>";
        std::vector<int32_t> ids_140 = tok.encode(p_140);
        printf("[DIAG 3] Medium prompt len=%zu\n", ids_140.size());
        std::vector<float> lg140_seq(VOCAB_SIZE), lg140_bat(VOCAB_SIZE);
        eng.reset_slot(0);
        for (size_t i = 0; i < ids_140.size(); ++i) {
            bool last = (i + 1 == ids_140.size());
            eng.forward_slot(0, &ids_140[i], 1, last, false, false, false, last ? lg140_seq.data() : nullptr);
        }
        argmax_top5(lg140_seq.data(), "M140_seq");
        eng.reset_slot(0);
        eng.forward_slot(0, ids_140.data(), (int)ids_140.size(), true, false, false, false, lg140_bat.data());
        compare_logits(lg140_seq.data(), lg140_bat.data(), "M=140+ vs M=1_seq");
        argmax_top5(lg140_bat.data(), "M140_bat");

        // 4. Test c=4 forward_batched_verify vs c=1 forward_slot!
        std::vector<float> lg_c4(16 * VOCAB_SIZE);
        int sids[4] = {0, 1, 2, 3};
        const int32_t* tptrs[4] = {ids_s.data(), ids_s.data(), ids_s.data(), ids_s.data()};
        int lens4[4] = {4, 4, 4, 4};
        for (int r = 0; r < 4; ++r) eng.reset_slot(r);
        eng.forward_batched_verify(4, sids, tptrs, lens4, false, false, lg_c4.data());
        compare_logits(lg4_seq.data(), lg_c4.data() + 3 * VOCAB_SIZE, "c4(M_tot=16) slot0 vs M=1");
        compare_logits(lg4_seq.data(), lg_c4.data() + 15 * VOCAB_SIZE, "c4(M_tot=16) slot3 vs M=1");

        // 5. Layer-by-layer debug_norms on M=4 vs M=1_seq (pinpoints exact layer where 0.86 diff starts!)
        printf("[DIAG 5] Layer norms M=1_seq (4th token) vs M=4:\n");
        eng.reset_slot(0);
        for (int i = 0; i < 4; ++i) {
            eng.debug_norms = (i == 3);
            eng.forward_slot(0, &ids_s[i], 1, false, false, false, false, nullptr);
        }
        printf("--- Now M=4 ---\n");
        eng.reset_slot(0);
        eng.debug_norms = true;
        eng.forward_slot(0, ids_s.data(), 4, false, false, false, false, nullptr);
        eng.debug_norms = false;

        // 6. Binary search chunk_cap between 96 (PASS) and 1977 (FAIL) + exact layer diff!
        {
            std::string hs = "<｜begin▁of▁sentence｜><｜User｜>";
            for (int i = 0; i < 60; ++i) {
                if (i == 30) hs += "\n[CRITICAL ARCHIVE RECORD]: The secret launch passkey for Alpha-4K is COBALT-FALCON-7429.\n\n";
                hs += "Section 101-" + std::to_string(i) + ": Engineers reviewing distributed consensus protocols observed stable variance across sub-bands while coordinating with thermal dissipation telemetry log entry #" + std::to_string(i * 13) + " nominal margins.\n\n";
            }
            hs += "\nQuestion: What is the exact secret launch passkey for Alpha-4K? Reply with just the passkey.<｜Assistant｜></think>";
            std::vector<int32_t> ids4k = tok.encode(hs);
            printf("[DIAG 6] 4K Needle binary search len=%zu\n", ids4k.size());

            auto run_needle = [&](const char* label, int chunk_cap, bool no_hc_nax) {
                eng.diag_no_hc_nax = no_hc_nax;
                eng.reset_slot(0);
                std::vector<float> lg(VOCAB_SIZE);
                for (size_t off = 0; off < ids4k.size(); off += (size_t)chunk_cap) {
                    int ch = (int)std::min<size_t>((size_t)chunk_cap, ids4k.size() - off);
                    bool last = (off + (size_t)ch >= ids4k.size());
                    eng.forward_slot(0, ids4k.data() + off, ch, last, false, false, false, last ? lg.data() : nullptr);
                }
                std::string ans;
                int32_t t = (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
                for (int k = 0; k < 12; ++k) {
                    if (t == StreamTextDecoder::EOS_ID) break;
                    if (t < (int)tok.id_to_bytes.size()) ans += tok.id_to_bytes[t];
                    eng.forward_slot(0, &t, 1, true, false, false, false, lg.data());
                    t = (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
                }
                printf("  [NEEDLE %-18s] ans='%s'\n", label, ans.c_str());
                eng.diag_no_hc_nax = false;
            };
            run_needle("CH=96",          96,   true);
            run_needle("CH=128_NO_HC",   128,  true);
            run_needle("CH=128_HC",      128,  false);
            run_needle("CH=192_NO_HC",   192,  true);
            run_needle("CH=256_NO_HC",   256,  true);
            run_needle("CH=512_NO_HC",   512,  true);
            run_needle("CH=1024_NO_HC",  1024, true);
            run_needle("CH=1977_NO_HC",  1977, true);

            // Compare layer norms on CH=96 vs CH=512_NO_HC on first 512 tokens!
            printf("[DIAG 7] First 512 tokens: CH=96 vs CH=512 (no_hc_nax=true) layer norms:\n");
            eng.diag_no_hc_nax = true;
            eng.reset_slot(0);
            for (int off = 0; off < 512; off += 96) {
                int ch = std::min(96, 512 - off);
                eng.debug_norms = (off + ch == 512);
                eng.forward_slot(0, ids4k.data() + off, ch, false, false, false, false, nullptr);
            }
            printf("--- Now single CH=512 ---\n");
            eng.reset_slot(0);
            eng.debug_norms = true;
            eng.forward_slot(0, ids4k.data(), 512, false, false, false, false, nullptr);
            eng.debug_norms = false;
            eng.diag_no_hc_nax = false;
        }

        printf("=== END DIAGNOSTIC ===\n");
        fflush(stdout);
        return 0;
    }

    double ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    NativeScheduler sched(eng, model_id, ready_s);

    // Lazy multimodal encoder sidecar (ZERO spawn/RAM overhead for text-only requests!)
    mm_sidecar::Config mm_cfg;
    mm_cfg.model_dir = model_dir;
    mm_cfg.family = "deepseek_v41";
    mm_sidecar::Client mm_client(mm_cfg);

    g_listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (g_listen_fd < 0) { perror("socket"); return 1; }
    int one = 1;
    ::setsockopt(g_listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (host == "0.0.0.0" || host.empty()) addr.sin_addr.s_addr = INADDR_ANY;
    else ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);

    if (::bind(g_listen_fd, (sockaddr*)&addr, sizeof(addr)) != 0) { perror("bind"); return 1; }
    if (::listen(g_listen_fd, 256) != 0) { perror("listen"); return 1; }

    printf("[ds41-http] DeepSeek-V4.1-Flash-1214 Native C++ HTTP/SSE Server READY in %.2fs on http://%s:%d (model_id=%s, max_ctx=%d, vision=lazy)\n",
           ready_s, host.c_str(), port, model_id.c_str(), MAX_SEQ);
    fflush(stdout);

    while (!g_shutdown.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(g_listen_fd, (sockaddr*)&cli, &clen);
        if (cfd < 0) {
            if (g_shutdown.load()) break;
            continue;
        }
        // Move 37 R10: Increment inflight_tok BEFORE spawning thread so c8..c64 bursts coalesce 100% into 1 wave!
        sched.inflight_tok.fetch_add(1, std::memory_order_acq_rel);
        std::thread([cfd, &tok, &sched, &mm_client]() {
            handle_client(cfd, tok, sched, mm_client);
        }).detach();
    }

    mm_client.stop();
    sched.shutdown();
    return 0;
}
