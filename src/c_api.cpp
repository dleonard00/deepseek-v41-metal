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

} // extern "C"
