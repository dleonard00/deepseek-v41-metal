#include "engine.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace ds41;

static std::vector<int64_t> parse_int_list(const std::string& s, size_t& i) {
    std::vector<int64_t> out;
    while (i < s.size() && s[i] != '[') ++i;
    if (i < s.size()) ++i;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t' || s[i] == ',')) ++i;
        if (i >= s.size() || s[i] == ']') { if (i < s.size()) ++i; break; }
        if (s[i] == '[') {
            auto sub = parse_int_list(s, i);
            out.insert(out.end(), sub.begin(), sub.end());
        } else {
            size_t st = i;
            if (s[i] == '-' || s[i] == '+') ++i;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
            out.push_back(std::stoll(s.substr(st, i - st)));
        }
    }
    return out;
}

static std::vector<int> topk_idx(const float* logits, int V, int K) {
    std::vector<int> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    idx.resize(K);
    return idx;
}

int main(int argc, char** argv) {
    const char* env_model = std::getenv("MODEL_DIR");
    if (!env_model || !env_model[0]) env_model = std::getenv("DS41_MODEL_DIR");
    std::string default_model = env_model ? std::string(env_model)
        : (std::string(std::getenv("HOME") ? std::getenv("HOME") : ".") + "/models/deepseek/DeepSeek-V4.1-Flash-1214-MLX-Lossless");
    std::string model_dir = (argc > 1) ? argv[1] : default_model;
    std::string metallib  = (argc > 2) ? argv[2] : "build/ds41.metallib";
    const char* env_gold  = std::getenv("DS41_GOLDEN_REF");
    std::string golden_p  = (argc > 3) ? argv[3] : (env_gold ? std::string(env_gold) : "ds41_golden_ref.json");

    Engine eng;
    if (!eng.init(model_dir, metallib)) return 1;

    // Load golden ref JSON & compressed token map
    std::ifstream ifs(golden_p);
    if (!ifs) { fprintf(stderr, "Cannot open golden ref %s (pass as argv[3] or set DS41_GOLDEN_REF)\n", golden_p.c_str()); return 1; }
    std::stringstream ss; ss << ifs.rdbuf();
    std::string jtxt = ss.str();

    // Load binary token map
    const char* env_tmap = std::getenv("DS41_ENGRAM_TOKEN_MAP");
    std::string tmap_path = (argc > 4) ? argv[4] : (env_tmap ? std::string(env_tmap) : "ds41_engram_token_map.bin");
    std::ifstream tfs(tmap_path, std::ios::binary);
    if (!tfs) { fprintf(stderr, "Cannot open token map %s\n", tmap_path.c_str()); return 1; }
    tfs.seekg(0, std::ios::end);
    size_t n_vocab = (size_t)tfs.tellg() / sizeof(int32_t);
    tfs.seekg(0, std::ios::beg);
    std::vector<int32_t> tmap(n_vocab);
    tfs.read((char*)tmap.data(), n_vocab * sizeof(int32_t));

    auto find_list = [&](const std::string& key, size_t from = 0) {
        size_t p = jtxt.find("\"" + key + "\"", from);
        return parse_int_list(jtxt, p);
    };
    size_t em_pos = jtxt.find("\"engram_meta\"");
    size_t pad_pos = jtxt.find("\"pad_id\"", em_pos);
    pad_pos = jtxt.find(':', pad_pos) + 1;
    int64_t pad_id = std::stoll(jtxt.substr(pad_pos));
    auto primes_flat  = find_list("primes", em_pos);
    auto mults_flat   = find_list("multipliers", em_pos);
    auto offsets_flat = find_list("offsets", em_pos);

    eng.engram.configure(tmap.data(), (int)n_vocab, pad_id,
                         primes_flat.data(), mults_flat.data(), offsets_flat.data());

    // Extract cases (short_math & long_csa2)
    std::vector<float> logits(8 * VOCAB_SIZE);
    size_t cpos = 0;
    for (int ci = 0; ci < 2; ++ci) {
        size_t p_ids_pos = jtxt.find("\"prompt_ids\"", cpos);
        if (p_ids_pos == std::string::npos) break;
        auto pids64 = parse_int_list(jtxt, p_ids_pos);
        std::vector<int32_t> pids(pids64.begin(), pids64.end());

        size_t g_pos = jtxt.find("\"greedy_ids\"", p_ids_pos);
        auto g_ref = parse_int_list(jtxt, g_pos);
        cpos = g_pos;

        // Verify NgramHash on short_math!
        if (ci == 0) {
            std::vector<int64_t> h0(pids.size() * 24), h1(pids.size() * 24);
            int64_t hist_in[3] = {-1, -1, -1}, hist_out[3];
            eng.engram.compute_hashes(pids.data(), (int)pids.size(), hist_in, h0.data(), h1.data(), hist_out);
            auto ref_h = find_list("sample_hashes_short", em_pos);
            int mism = 0;
            for (int k = 0; k < 24; ++k) if (h0[k] != ref_h[k]) ++mism;
            printf("[PARITY] Engram NgramHash pos0 table0 mismatch=%d/24 (h0[0]=%lld, ref=%lld)\n",
                   mism, (long long)h0[0], (long long)ref_h[0]);
        }

        // 1. Exact Prefill + 16-token AR greedy!
        eng.reset_slot(0);
        auto t0 = std::chrono::steady_clock::now();
        eng.forward_slot(0, pids.data(), (int)pids.size(), true, false, true, false, logits.data());
        double pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        auto t5 = topk_idx(logits.data(), VOCAB_SIZE, 5);
        printf("[CASE %d] n_prompt=%zu | prefill=%.2fms | Top5=[%d, %d, %d, %d, %d] vals=[%.3f, %.3f, %.3f, %.3f, %.3f]\n",
               ci, pids.size(), pre_ms, t5[0], t5[1], t5[2], t5[3], t5[4],
               logits[t5[0]], logits[t5[1]], logits[t5[2]], logits[t5[3]], logits[t5[4]]);

        // Prime DSpark context from prefill taps
        eng.dspark_append_context(0, (int)pids.size());

        // 16-token AR greedy
        std::vector<int32_t> ar_gen;
        ar_gen.push_back(t5[0]);
        double ar_t0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
        int32_t prop0[8] = {};
        float conf0[8] = {};
        for (int s = 0; s < 15; ++s) {
            int32_t tok = ar_gen.back();
            eng.forward_slot(0, &tok, 1, true, false, (s == 0), false, logits.data());
            if (s == 0) {
                eng.dspark_append_context(0, 1);
                eng.dspark_propose(0, tok, 5, false, prop0, conf0);
            }
            auto st5 = topk_idx(logits.data(), VOCAB_SIZE, 5);
            ar_gen.push_back(st5[0]);
        }
        double ar_ms = (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - ar_t0) / 15.0;
        int match_ref = 0;
        for (size_t i = 0; i < std::min(ar_gen.size(), g_ref.size()); ++i) {
            if (ar_gen[i] == g_ref[i]) ++match_ref;
        }
        printf("[CASE %d AR] match_golden=%d/%zu | AR_step=%.2fms (%.1f tok/s) | gen=[%d,%d,%d,%d,%d,%d,%d,%d]\n",
               ci, match_ref, g_ref.size(), ar_ms, 1000.0 / ar_ms,
               ar_gen[0], ar_gen[1], ar_gen[2], ar_gen[3], ar_gen[4], ar_gen[5], ar_gen[6], ar_gen[7]);
        printf("[CASE %d DSpark step0 (BF16 head)] prop=[%d,%d,%d,%d,%d,%d] conf=[%.3f,%.3f,%.3f,%.3f,%.3f]\n",
               ci, prop0[0], prop0[1], prop0[2], prop0[3], prop0[4], prop0[5],
               conf0[0], conf0[1], conf0[2], conf0[3], conf0[4]);

        // 2. Now run full DSpark speculative decode on the same prompt and verify 100% bit-exact AR == DSpark!
        eng.reset_slot(0);
        eng.forward_slot(0, pids.data(), (int)pids.size(), true, false, true, false, logits.data());
        eng.dspark_append_context(0, (int)pids.size());
        std::vector<int32_t> ds_gen;
        ds_gen.push_back(topk_idx(logits.data(), VOCAB_SIZE, 1)[0]);

        // Step 0: AR 1 token to prime DSpark anchor + propose
        {
            int32_t tok = ds_gen.back();
            eng.forward_slot(0, &tok, 1, true, false, true, false, logits.data());
            eng.dspark_append_context(0, 1);
            ds_gen.push_back(topk_idx(logits.data(), VOCAB_SIZE, 1)[0]);
        }
        int total_steps = 0, total_acc = 0;
        double t_ver_sum = 0.0, t_drf_sum = 0.0;
        int prev_keep = 0;
        // Move 37: Bayes-Optimal Cost-Aware Verify Width Pruner using ConfidenceHead!
        // Calibrated to measured M5 Ultra step times T_ver[R] (R=2..6) + T_drf (~2.7ms)!
        double t_ver_ema[7] = {0, 21.0, 25.0, 29.0, 33.0, 36.5, 39.5};
        double t_drf_ema = 2.7;
        for (int mode = 0; mode < 2; ++mode) { // mode 0: fixed R=6; mode 1: Bayes-Optimal ConfidenceHead R* in [2..6]
            eng.reset_slot(0);
            eng.forward_slot(0, pids.data(), (int)pids.size(), true, false, true, false, logits.data());
            eng.dspark_append_context(0, (int)pids.size());
            std::vector<int32_t> run_gen;
            run_gen.push_back(topk_idx(logits.data(), VOCAB_SIZE, 1)[0]);
            {
                int32_t tok = run_gen.back();
                eng.forward_slot(0, &tok, 1, true, false, true, false, logits.data());
                eng.dspark_append_context(0, 1);
                run_gen.push_back(topk_idx(logits.data(), VOCAB_SIZE, 1)[0]);
            }
            total_steps = 0; total_acc = 0; t_ver_sum = 0.0; t_drf_sum = 0.0; prev_keep = 0;
            double cal_num[5] = {2.0, 2.0, 2.0, 2.0, 2.0};
            double cal_den[5] = {2.0, 2.0, 2.0, 2.0, 2.0};
            double r_sum = 0.0;
            while ((int)run_gen.size() < 64) {
                int32_t anchor = run_gen.back();
                int32_t prop[8] = {};
                float conf[8] = {};
                auto td0 = std::chrono::steady_clock::now();
                eng.dspark_append_and_propose(0, 0, prev_keep, anchor, 5, true, prop, conf);
                double dt_drf = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                t_drf_sum += dt_drf;
                t_drf_ema = 0.8 * t_drf_ema + 0.2 * dt_drf;

                int R = 6;
                if (mode == 1) {
                    // Unbiased Martingale-calibrated acceptance probability from ConfidenceHead logit!
                    double p_hat[5];
                    for (int j = 0; j < 5; ++j) {
                        double p_raw = 1.0 / (1.0 + std::exp(-(double)conf[j] * 1.8 - 0.1));
                        double mult = std::clamp(cal_num[j] / std::max(cal_den[j], 1e-3), 0.35, 1.8);
                        p_hat[j] = std::clamp(p_raw * mult, 0.02, 0.99);
                    }
                    double best_rate = -1.0;
                    int best_r = 6;
                    double cum_p = 1.0, e_emit = 1.0;
                    for (int k = 1; k <= 5; ++k) {
                        cum_p *= p_hat[k - 1];
                        e_emit += cum_p;
                        int cand_r = k + 1;
                        double rate = e_emit / (t_ver_ema[cand_r] + t_drf_ema);
                        if (rate > best_rate) { best_rate = rate; best_r = cand_r; }
                    }
                    R = best_r;
                }
                r_sum += R;

                auto tv0 = std::chrono::steady_clock::now();
                eng.forward_slot(0, prop, R, true, true, true, true, logits.data());
                double dt_ver = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                t_ver_sum += dt_ver;
                t_ver_ema[R] = 0.7 * t_ver_ema[R] + 0.3 * dt_ver;

                int accepted = 0;
                for (int k = 0; k < R; ++k) {
                    int32_t targ = topk_idx(logits.data() + (size_t)k * VOCAB_SIZE, VOCAB_SIZE, 1)[0];
                    if (k < R - 1) {
                        double p_raw = 1.0 / (1.0 + std::exp(-(double)conf[k] * 1.8 - 0.1));
                        cal_den[k] = 0.92 * cal_den[k] + p_raw;
                        cal_num[k] = 0.92 * cal_num[k] + ((targ == prop[k + 1]) ? 1.0 : 0.0);
                    }
                    if (k < R - 1 && targ == prop[k + 1]) {
                        run_gen.push_back(targ);
                        ++accepted;
                    } else {
                        run_gen.push_back(targ);
                        break;
                    }
                }
                int keep = accepted + 1;
                if (keep < R) eng.rollback_slot(0, keep);
                prev_keep = keep;
                total_acc += keep;
                ++total_steps;
            }
            int ds_match_ar = 0;
            for (int i = 0; i < 16; ++i) if (run_gen[i] == ar_gen[i]) ++ds_match_ar;
            double avg_ver = t_ver_sum / total_steps;
            double avg_drf = t_drf_sum / total_steps;
            double avg_tok = (double)total_acc / total_steps;
            double tps = avg_tok / ((avg_ver + avg_drf) / 1000.0);
            printf("[CASE %d DSpark %s] AR==DSpark=%d/16 | avg_R=%.2f | avg_acc=%.2f | verify=%.2fms | app+drf=%.2fms | SPEED=%.1f tok/s\n",
                   ci, mode == 0 ? "Fixed-R6" : "Bayes-R*", ds_match_ar, r_sum / total_steps, avg_tok, avg_ver, avg_drf, tps);
        }
    }

    // 2B. Benchmark c4 Batched Concurrent DSpark Verify across R=3, 4, 5, 6!
    {
        std::vector<float> b_logits(24 * VOCAB_SIZE);
        size_t p_ids_pos = jtxt.find("\"prompt_ids\"", jtxt.find("\"prompt_ids\"") + 10);
        auto pids64 = parse_int_list(jtxt, p_ids_pos);
        std::vector<int32_t> pids(pids64.begin(), pids64.end());
        int slot_ids[4] = {0, 1, 2, 3};
        for (int R_try : {3, 4, 5, 6}) {
            std::vector<int32_t> gens[4];
            int prev_keep[4] = {0, 0, 0, 0};
            int prev_off[4]  = {0, 0, 0, 0};
            for (int r = 0; r < 4; ++r) {
                eng.reset_slot(r);
                std::vector<int32_t> pr = pids;
                // Keep chat-template closing tokens intact; vary an earlier content token so slots diverge realistically!
                if (pr.size() > 20) pr[15] = (int32_t)(pr[15] + r);
                eng.forward_slot(r, pr.data(), (int)pr.size(), true, false, true, false, b_logits.data());
                eng.dspark_append_context(r, (int)pr.size());
                gens[r].push_back(topk_idx(b_logits.data(), VOCAB_SIZE, 1)[0]);
                int32_t tok = gens[r].back();
                eng.forward_slot(r, &tok, 1, true, false, true, false, b_logits.data());
                eng.dspark_append_context(r, 1);
                gens[r].push_back(topk_idx(b_logits.data(), VOCAB_SIZE, 1)[0]);
            }
            int tot_emitted = 0;
            double ver_ms = 0.0, drf_ms = 0.0;
            auto tc0 = std::chrono::steady_clock::now();
            for (int cyc = 0; cyc < 12; ++cyc) {
                int32_t props[4][8] = {};
                float   confs[4][8] = {};
                int32_t anchors[4];
                const int32_t* ptrs[4];
                int lens[4] = {R_try, R_try, R_try, R_try};
                for (int r = 0; r < 4; ++r) { anchors[r] = gens[r].back(); ptrs[r] = props[r]; }
                auto td0 = std::chrono::steady_clock::now();
                eng.dspark_append_and_propose_batch(4, slot_ids, prev_off, prev_keep, anchors, R_try - 1, true, &props[0][0], &confs[0][0]);
                drf_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                auto tv0 = std::chrono::steady_clock::now();
                eng.forward_batched_verify(4, slot_ids, ptrs, lens, true, true, b_logits.data());
                ver_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                int off = 0;
                for (int r = 0; r < 4; ++r) {
                    int acc = 0;
                    for (int k = 0; k < lens[r]; ++k) {
                        int32_t targ = topk_idx(b_logits.data() + (size_t)(off + k) * VOCAB_SIZE, VOCAB_SIZE, 1)[0];
                        if (k < lens[r] - 1 && targ == props[r][k + 1]) {
                            gens[r].push_back(targ);
                            ++acc;
                        } else {
                            gens[r].push_back(targ);
                            break;
                        }
                    }
                    int keep = acc + 1;
                    if (keep < lens[r]) eng.rollback_slot(r, keep);
                    prev_off[r]  = off;
                    prev_keep[r] = keep;
                    tot_emitted += keep;
                    off += lens[r];
                }
            }
            double c4_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            printf("[BENCH c4 Batched DSpark R=%d (M=%2d)] %d tok in %.1f ms (ver=%.1fms/step, drf=%.1fms/step) = %.1f agg tok/s (%.1f/stream)\n",
                   R_try, 4 * R_try, tot_emitted, c4_ms, ver_ms / 12.0, drf_ms / 12.0,
                   (double)tot_emitted / (c4_ms / 1000.0), (double)tot_emitted / (4.0 * c4_ms / 1000.0));
        }
    }

    // 3. Benchmark 4K & 16K Prefill (MAX_M=2048 + CED!)
    eng.prof_prefill = true;
    for (int plen : {4096, 16384}) {
        std::vector<int32_t> pbuf(plen);
        for (int i = 0; i < plen; ++i) pbuf[i] = 100 + (i % 5000);
        eng.reset_slot(0);
        auto t0 = std::chrono::steady_clock::now();
        eng.prefill_slot(0, pbuf.data(), plen, true, logits.data(), true);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("[BENCH %dK Prefill (CED 2048)] %d tok in %.1f ms = %.1f tok/s\n",
               plen / 1024, plen, ms, (double)plen / (ms / 1000.0));
    }

    return 0;
}
