#include "engine.hpp"
#include <unordered_map>

using namespace ds41;

struct DS41Handle {
    Engine eng;
    std::unordered_map<uint64_t, PrefixSnapshot> prefix_cache;
    uint64_t next_snap_id = 1;
};

extern "C" {

void* ds41_create(const char* model_dir, const char* metallib_path) {
    auto* h = new DS41Handle();
    if (!h->eng.init(model_dir, metallib_path)) {
        delete h;
        return nullptr;
    }
    return h;
}

void ds41_destroy(void* handle) {
    if (!handle) return;
    delete static_cast<DS41Handle*>(handle);
}

void ds41_configure_engram(void* handle, const int32_t* token_map, int vocab_len, int64_t pad_id,
                           const int64_t* primes_flat, const int64_t* mults_flat, const int64_t* offsets_flat) {
    if (!handle) return;
    static_cast<DS41Handle*>(handle)->eng.engram.configure(
        token_map, vocab_len, pad_id, primes_flat, mults_flat, offsets_flat);
}

void ds41_reset_slot(void* handle, int slot) {
    if (!handle) return;
    static_cast<DS41Handle*>(handle)->eng.reset_slot(slot);
}

int ds41_get_slot_pos(void* handle, int slot) {
    if (!handle) return 0;
    return static_cast<DS41Handle*>(handle)->eng.slots[slot].pos;
}

int ds41_prefill(void* handle, int slot, const int32_t* tokens, int total_len,
                 int capture_dspark, int use_ced, float* out_logits) {
    if (!handle) return -1;
    bool ok = static_cast<DS41Handle*>(handle)->eng.prefill_slot(
        slot, tokens, total_len, capture_dspark != 0, out_logits, use_ced != 0);
    return ok ? 0 : -1;
}

int ds41_forward(void* handle, int slot, const int32_t* tokens, int M,
                 int compute_logits, int logits_all, int capture_dspark,
                 int save_verify_stash, float* out_logits) {
    if (!handle) return -1;
    bool ok = static_cast<DS41Handle*>(handle)->eng.forward_slot(
        slot, tokens, M, compute_logits != 0, logits_all != 0,
        capture_dspark != 0, save_verify_stash != 0, out_logits);
    return ok ? 0 : -1;
}

int ds41_forward_batched_verify(void* handle, int n_reqs, const int* slot_ids,
                                const int32_t* const* tok_ptrs, const int* lens,
                                int capture_dspark, int save_verify_stash, float* out_logits) {
    if (!handle) return -1;
    bool ok = static_cast<DS41Handle*>(handle)->eng.forward_batched_verify(
        n_reqs, slot_ids, tok_ptrs, lens,
        capture_dspark != 0, save_verify_stash != 0, out_logits);
    return ok ? 0 : -1;
}

void ds41_rollback(void* handle, int slot, int keep_count) {
    if (!handle) return;
    static_cast<DS41Handle*>(handle)->eng.rollback_slot(slot, keep_count);
}

void ds41_dspark_append(void* handle, int slot, int n_rows, int tap_row_off) {
    if (!handle) return;
    static_cast<DS41Handle*>(handle)->eng.dspark_append_context(slot, n_rows, tap_row_off);
}

void ds41_dspark_append_and_propose(void* handle, int slot, int tap_row_off, int append_rows,
                                    int32_t anchor_token, int B, int use_fast_q4,
                                    int32_t* out_proposed, float* out_conf, float* out_draft_logits) {
    if (!handle) return;
    static_cast<DS41Handle*>(handle)->eng.dspark_append_and_propose(
        slot, tap_row_off, append_rows, anchor_token, B, use_fast_q4 != 0,
        out_proposed, out_conf, out_draft_logits);
}

void ds41_dspark_append_and_propose_batch(void* handle, int n_reqs, const int* slot_ids,
                                          const int* tap_row_offs, const int* append_rows,
                                          const int32_t* anchor_tokens, int B, int use_fast_q4,
                                          int32_t* out_proposed_flat, float* out_conf_flat) {
    if (!handle) return;
    static_cast<DS41Handle*>(handle)->eng.dspark_append_and_propose_batch(
        n_reqs, slot_ids, tap_row_offs, append_rows, anchor_tokens, B, use_fast_q4 != 0,
        out_proposed_flat, out_conf_flat);
}

void ds41_dspark_propose(void* handle, int slot, int32_t anchor_token, int B, int use_fast_q4,
                         int32_t* out_proposed, float* out_conf, float* out_draft_logits) {
    if (!handle) return;
    static_cast<DS41Handle*>(handle)->eng.dspark_propose(
        slot, anchor_token, B, use_fast_q4 != 0, out_proposed, out_conf, out_draft_logits);
}

uint64_t ds41_save_prefix(void* handle, int slot) {
    if (!handle) return 0;
    auto* h = static_cast<DS41Handle*>(handle);
    uint64_t id = h->next_snap_id++;
    h->prefix_cache[id] = h->eng.save_prefix(slot);
    return id;
}

int ds41_restore_prefix(void* handle, int slot, uint64_t snap_id) {
    if (!handle) return -1;
    auto* h = static_cast<DS41Handle*>(handle);
    auto it = h->prefix_cache.find(snap_id);
    if (it == h->prefix_cache.end()) return -1;
    h->eng.restore_prefix(slot, it->second);
    return 0;
}

void ds41_free_prefix(void* handle, uint64_t snap_id) {
    if (!handle) return;
    static_cast<DS41Handle*>(handle)->prefix_cache.erase(snap_id);
}

// ============================================================================
// Move 37 Round 3 Zero-Copy GPU Sampling & GPU-DMA Prefix Pool C API
// ============================================================================
int ds41_prefill_fast(void* handle, int slot, const int32_t* tokens, int total_len,
                      int capture_dspark, int use_ced, int defer_dspark, int ced_tail_override,
                      float temperature, float top_p, int top_k, uint64_t* rng_state,
                      int32_t* out_tok0, int* out_tail_start, int* out_tail_rows) {
    if (!handle) return -1;
    auto& eng = static_cast<DS41Handle*>(handle)->eng;
    float inv_t = (temperature > 0.0f) ? (1.0f / std::max(temperature, 1e-6f)) : 0.0f;
    bool ok = eng.prefill_slot(slot, tokens, total_len, capture_dspark != 0, nullptr,
                               use_ced != 0, defer_dspark != 0, ced_tail_override, &inv_t);
    if (!ok) return -1;
    uint64_t st = rng_state ? *rng_state : 0x123456789abcdef0ull;
    int32_t tok = eng.sample_row_exact(0, temperature, top_p, top_k, st);
    if (rng_state) *rng_state = st;
    if (out_tok0) *out_tok0 = tok;
    if (out_tail_start) *out_tail_start = eng.last_prefill_tail_start;
    if (out_tail_rows) *out_tail_rows = eng.last_prefill_tail_rows;
    return 0;
}

int ds41_forward_sample_one(void* handle, int slot, const int32_t* tokens, int M,
                            int capture_dspark, float temperature, float top_p, int top_k,
                            uint64_t* rng_state, int32_t* out_tok) {
    if (!handle) return -1;
    auto& eng = static_cast<DS41Handle*>(handle)->eng;
    float inv_t = (temperature > 0.0f) ? (1.0f / std::max(temperature, 1e-6f)) : 0.0f;
    bool ok = eng.forward_slot(slot, tokens, M, true, false, capture_dspark != 0, false,
                               nullptr, false, 0, nullptr, 0, 0, &inv_t);
    if (!ok) return -1;
    uint64_t st = rng_state ? *rng_state : 0x123456789abcdef0ull;
    int32_t tok = eng.sample_row_exact(0, temperature, top_p, top_k, st);
    if (rng_state) *rng_state = st;
    if (out_tok) *out_tok = tok;
    return 0;
}

int ds41_forward_verify_fast(void* handle, int slot, const int32_t* prop, int R,
                             int capture_dspark, int save_verify_stash,
                             float temperature, float top_p, int top_k, uint64_t* rng_state,
                             int32_t* out_emitted, uint8_t* out_acc_flags, int* out_keep) {
    if (!handle || R <= 0 || R > 32) return -1;
    auto& eng = static_cast<DS41Handle*>(handle)->eng;
    float inv_t = (temperature > 0.0f) ? (1.0f / std::max(temperature, 1e-6f)) : 0.0f;
    float inv_ts[32];
    for (int i = 0; i < R; ++i) inv_ts[i] = inv_t;
    bool ok = eng.forward_slot(slot, prop, R, true, true, capture_dspark != 0,
                               save_verify_stash != 0, nullptr, false, 0, nullptr, 0, 0, inv_ts);
    if (!ok) return -1;
    uint64_t st = rng_state ? *rng_state : 0x123456789abcdef0ull;
    int keep = 0;
    for (int k = 0; k < R; ++k) {
        int acc = 0;
        int32_t draft_tok = (k < R - 1) ? prop[k + 1] : -1;
        int32_t tok = eng.sample_row_exact(k, temperature, top_p, top_k, st, draft_tok, &acc);
        out_emitted[keep++] = tok;
        if (k < R - 1) {
            out_acc_flags[k] = (uint8_t)acc;
            if (!acc) break;
        }
    }
    if (rng_state) *rng_state = st;
    if (out_keep) *out_keep = keep;
    return 0;
}

int ds41_forward_batched_verify_fast(void* handle, int n_reqs, const int* slot_ids,
                                     const int32_t* const* tok_ptrs, const int* lens,
                                     int capture_dspark, int save_verify_stash,
                                     const float* temps, const float* top_ps, const int* top_ks,
                                     uint64_t* rng_states,
                                     int32_t* out_emitted_flat, uint8_t* out_acc_flat, int* out_keeps) {
    if (!handle || n_reqs <= 0 || n_reqs > MAX_SLOTS) return -1;
    auto& eng = static_cast<DS41Handle*>(handle)->eng;
    float inv_ts[32];
    int m_tot = 0;
    for (int r = 0; r < n_reqs; ++r) {
        float inv_t = (temps[r] > 0.0f) ? (1.0f / std::max(temps[r], 1e-6f)) : 0.0f;
        for (int k = 0; k < lens[r]; ++k) {
            if (m_tot < 32) inv_ts[m_tot++] = inv_t;
        }
    }
    bool ok = eng.forward_batched_verify(n_reqs, slot_ids, tok_ptrs, lens,
                                         capture_dspark != 0, save_verify_stash != 0,
                                         nullptr, inv_ts);
    if (!ok) return -1;
    int off = 0;
    for (int r = 0; r < n_reqs; ++r) {
        int R = lens[r];
        uint64_t st = rng_states[r];
        int keep = 0;
        const int32_t* prop = tok_ptrs[r];
        int32_t* em = out_emitted_flat + r * 8;
        uint8_t* af = out_acc_flat + r * 8;
        for (int k = 0; k < R; ++k) {
            int acc = 0;
            int32_t draft_tok = (k < R - 1) ? prop[k + 1] : -1;
            int32_t tok = eng.sample_row_exact(off + k, temps[r], top_ps[r], top_ks[r], st, draft_tok, &acc);
            em[keep++] = tok;
            if (k < R - 1) {
                af[k] = (uint8_t)acc;
                if (!acc) break;
            }
        }
        rng_states[r] = st;
        out_keeps[r] = keep;
        off += R;
    }
    return 0;
}

uint64_t ds41_save_prefix_gpu_at(void* handle, int slot, int target_pos, const int32_t* last3_toks) {
    if (!handle) return 0;
    int pidx = static_cast<DS41Handle*>(handle)->eng.save_prefix_gpu_at(slot, target_pos, last3_toks);
    return (pidx >= 0) ? (uint64_t)(pidx + 1) : 0ull;
}

int ds41_restore_prefix_gpu(void* handle, int slot, uint64_t snap_id) {
    if (!handle || snap_id == 0) return -1;
    return static_cast<DS41Handle*>(handle)->eng.restore_prefix_gpu(slot, (int)(snap_id - 1)) ? 0 : -1;
}

void ds41_free_prefix_gpu(void* handle, uint64_t snap_id) {
    if (!handle || snap_id == 0) return;
    static_cast<DS41Handle*>(handle)->eng.free_prefix_gpu((int)(snap_id - 1));
}

} // extern "C"
