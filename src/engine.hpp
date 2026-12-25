#pragma once
// Bare-Metal Metal 4.1 + NAX Inference Engine for DeepSeek-V4.1-Flash-1214 (M5 Ultra).
// Zero Python/MLX overhead in the hot loop; single-CB Metal 4 execution;
// exact mHC + Engram + CSA2 + MXFP4 MoE + Block-5 DSpark + ConfidenceHead.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include "arena.hpp"
#include "engram.hpp"
#include "metal_bridge.h"
#include "weights.hpp"

namespace ds41 {

// Parameter structs matching metal/kernels_ds41.metal bit-for-bit!
struct EmbedHCParams     { uint32_t M, H; };
struct HCMixParams       { uint32_t M, K; float norm_eps, hc_eps; };
struct HCPreNormParams   { uint32_t M, H; float norm_eps; uint32_t write_quant; };
struct CaptureTapParams  { uint32_t M, H, tap_slot; };
struct QuantActParams    { uint32_t total_elems; };
struct HCPostParams      { uint32_t M, H; };
struct EngramUnpackParams{ uint32_t M; };
struct EngramGateParams  { uint32_t M, H; float norm_eps; };
struct MxFP8GemvParams   { uint32_t M, N, K, M_off, M_tot; };
struct SharedW13Params   { uint32_t M, N, K, M_off; float swiglu_limit; };
struct BF16GemvParams    { uint32_t M, N, K, M_off, out_f32; float scale; };
struct QKVPrepParams     { uint32_t M, q_rank, head_dim, rope_dim, win_cap, start_pos; float norm_eps; };
struct RopeQParams       { uint32_t M, n_heads, head_dim, quant_fp4; };
struct CompressorPoolParams { uint32_t M, ratio, has_carry, n_out, comp_dst_off; float norm_eps; };
struct IdxKPackParams    { uint32_t n_out, dst_off; float norm_eps; };
struct IdxScoreParams    { uint32_t M, N_keys, M_cands, ratio, use_cands; };
struct IdxTopKParams     { uint32_t M, M_cands, topk, use_cands, emit_blocks, ratio; };
struct CSA2AttnParams    { uint32_t M, W_slots, C_slots, win_cap, comp_len, n_splits, win_floor; float scale; };
struct CSA2NaxParams     { uint32_t M, M_off, W_slots, C_slots, win_cap, comp_len, n_splits, win_floor; float scale; };
struct DequantKVParams   { uint32_t n_rows, start_row, win_cap; };
struct CSA2MergeParams   { uint32_t M, M_off, n_splits; };
struct MoEGateParams     { uint32_t M, H, n_experts, topk; float route_scale; };
struct MoEGroupParams    { uint32_t M, topk, n_experts, n_tiles_w13, n_tiles_w2; float route_scale; };
struct MoEMxFP4Params    { uint32_t M, topk, N, K; float swiglu_limit; };
struct MoECombineParams  { uint32_t M, H, topk; };
struct DSparkKVAppendParams { uint32_t M, ring_base; float norm_eps; };
struct DSparkAttnParams  { uint32_t B, ctx_len, ctx_offset; float scale; };
struct Q4GemvParams      { uint32_t M, N, K; };
struct MarkovQ8Params    { uint32_t vocab, step; };
struct NaxGemmParams     { uint32_t M, N, K; };
struct SwiGLUPrefillParams { uint32_t rows, dim, has_weights; float swiglu_limit; };
struct MoEGatherParams     { uint32_t total_rows, K; };
struct SwiGLUSortedParams  { uint32_t rows, dim; float swiglu_limit; };
struct MoESgNaxParams      { uint32_t N, K, is_pair_w13, n_tiles_half, scatter_dst; };
struct MoEBuildBlocksParams { uint32_t M, topk, n_experts, n_tiles_w13, n_tiles_w2, bm; };
struct MoEBucketBuildParams { uint32_t M, topk, n_experts, n_tiles_w13, n_tiles_w2; };
struct BF16NaxParams     { uint32_t M, N, K, out_f32; float scale; };
struct LogitsArgmaxParams { uint32_t M, V; };
struct LogitsFilterParams { uint32_t M, V, max_cands; float inv_temp_default; };
struct SplitKNaxParams    { uint32_t M, N, K, split_k; };
struct SplitKReduceParams { uint32_t total_elems, split_k, quant_fp8; };
struct MarkovBatchParams  { uint32_t vocab, step, B, n_reqs; };
// (Unused Wave R5-1 seg128 params removed — superseded by Wave R5-2c contiguous-half BK=128 NAX!)
struct MoeW13Bk128Params    { uint32_t N, K; float swiglu_limit; uint32_t _pad; };
struct SharedW13Bk128Params { uint32_t M, N, K; float swiglu_limit; };
struct MoEScatterR9Params   { uint32_t M, K, topk; };
struct MoE2BktR9Params      { uint32_t M, topk, n_experts, n_tiles_w13_sm, n_tiles_w2_sm, n_tiles_w13_hi, n_tiles_w2_hi, hot_thresh; };
struct CompStashBatchedParams {
    uint32_t n_reqs, dim;
    uint32_t m_off[64], lens[64], has_carry[64];
    uint64_t carry_kv_addr[64], carry_g_addr[64], dst_kv_addr[64], dst_g_addr[64];
};
struct CompCarryBatchedParams {
    uint32_t n_reqs, dim;
    uint32_t src_row[64], active[64];
    uint64_t carry_kv_addr[64], carry_g_addr[64];
};
// Move 37 Round 10 param structs matching metal/kernels_r10.metal bit-for-bit!
struct HCPostMixR10Params {
    uint32_t M, H;
    float norm_eps, hc_eps;
};
struct MoE3WayR10Params {
    uint32_t M, topk, n_experts;
    uint32_t n_tiles_w13_sm, n_tiles_w2_sm;
    uint32_t n_tiles_w13_hi, n_tiles_w2_hi;
    uint32_t hot_thresh;
};
struct MoEHotR10Params {
    uint32_t N, K;
    float swiglu_limit;
    uint32_t _pad;
};
struct DSparkKVAppRaggedParams {
    uint32_t n_reqs;
    float    norm_eps;
    uint32_t m_off[64];
    uint32_t n_tok[64];
    uint32_t ring_base[64];
    uint64_t kv_ring_addr[64];
};
struct DSparkAttnRaggedParams {
    uint32_t n_reqs, B;
    float    scale;
    uint32_t _pad;
    uint32_t ctx_len[64];
    uint32_t ctx_offset[64];
    uint64_t ctx_ring_addr[64];
};
struct ConfHeadBatchParams { uint32_t n_reqs, B; };
struct QKVPrepRaggedParams {
    uint32_t n_reqs, q_rank, head_dim, rope_dim;
    float    norm_eps;
    uint32_t _pad;
    uint32_t m_off[64];
    uint32_t lens[64];
    uint32_t win_cap[64];
    uint64_t kv_win_addr[64];
};
struct ScatterMMHCParams {
    uint32_t K_mm, H, M, _pad;
};
struct VLChunkInput {
    const uint8_t*  image_mask = nullptr;      // [M] 1=image span token, 0=text token
    const uint16_t* mm_embeds_bf16 = nullptr;  // [n_mm * H_DIM] contiguous BF16
    const int32_t*  mm_local_pos = nullptr;    // [n_mm] indices in 0..M-1
    int             n_mm = 0;
    const uint8_t*  next_image_mask = nullptr; // [next_chunk_M] optional next-chunk image mask
};

static constexpr int MAX_SLOTS     = 64; // Move 37 R10: Elastic 3-Tier KV (4x256K eager + 12x16K lazy + 48x4K lazy!)
static constexpr int EAGER_SLOTS   = 4;  // Slots 0..3 eager full 256K in runtime_arena
static constexpr int TIER1_END     = 16; // Slots 4..15 lazy 16K (~57 MiB/slot); Slots 16..63 lazy 4K (~14.6 MiB/slot)
static constexpr int MAX_PREFIX_SLOTS = 24;
static constexpr int MAX_CANDS     = 1024;
static constexpr int MAX_SEQ       = 262144; // Full 256K context on eager slots 0..3!
static constexpr int MAX_SEQ_LAZY  = 16384;  // Tier 1: 16K context on lazy slots 4..15!
static constexpr int MAX_SEQ_TIER2 = 4096;   // Tier 2: 4K context on lazy slots 16..63 (~14.6 MiB/slot)!
static constexpr int IDX_BATCH     = 256;    // Sub-batch size for >16K indexer scoring (128 MiB max)
static constexpr int MAX_M         = 8448;   // 8448 (66x128) fits 16.4K cold prefill in 2 balanced chunks instead of 3!
static constexpr int WIN_CAP       = 8576;   // >= MAX_M + 128 (eager slots 0..3)!
static constexpr int WIN_CAP_LAZY  = 2048;   // Tier 1 ring cap on lazy slots 4..15
static constexpr int WIN_CAP_TIER2 = 512;    // Tier 2 ring cap on lazy slots 16..63 (10.3 MiB vs 41.2 MiB!)
static constexpr int MAX_M_VERIFY  = 256;    // Move 37 R10: Batched verify / DSpark up to M_tot=256 (unlocks c64 R=3..4!)
static constexpr int CSA2_BATCH   = 512;   // sub-batch size for attn_partial_buf (~670 MB)
static constexpr int CED_MID      = 20;    // last KV-source layer (L0..20 = encoder, L21..39 = decoder)
static constexpr int KV_SRC_COUNT = 4;     // L2, L8, L14, L20
static constexpr int KV_SRC_LAYERS[KV_SRC_COUNT] = {2, 8, 14, 20};

inline int kv_src_idx(int l) {
    if (l == 2) return 0;
    if (l == 8) return 1;
    if (l == 14) return 2;
    if (l == 20) return 3;
    return -1;
}

struct SlotKV {
    bool allocated = false;
    int win_cap = WIN_CAP;
    int max_seq = MAX_SEQ;
    int max_verify_r = 128;
    int pos = 0;
    int comp_len[KV_SRC_COUNT] = {0, 0, 0, 0};
    int64_t engram_hist[3] = {-1, -1, -1};

    // Rollback snapshot state for DSpark verify
    int pos_before = 0;
    int64_t engram_hist_before[3] = {-1, -1, -1};
    std::vector<int32_t> verify_toks;
    bool has_verify_stash = false;

    // DSpark 3-stage context ring offset
    int dspark_offset = 0;

    // GPU buffers
    ergo::Slice kv_win[N_LAYERS];        // [WIN_CAP, 528] U8
    ergo::Slice kv_comp[KV_SRC_COUNT];   // [MAX_SEQ/ratio, 288] U8
    ergo::Slice idx_k[KV_SRC_COUNT];     // [MAX_SEQ/ratio, 68] U8
    ergo::Slice comp_carry_kv[3];        // [512] F32 (for r=2 layers: L2, L8, L14)
    ergo::Slice comp_carry_g[3];         // [512] F32
    // Verify stash for r=2 compressor rollback: [8, 512] F32 holds [old_carry?, new_0..R-1]
    ergo::Slice verify_comp_kv[3];
    ergo::Slice verify_comp_g[3];
    ergo::Slice dspark_kv[N_MTP_LAYERS]; // [128, 512] BF16
};

struct PrefixSnapshot {
    int pos = 0;
    int comp_len[KV_SRC_COUNT] = {0, 0, 0, 0};
    int64_t engram_hist[3] = {-1, -1, -1};
    int dspark_offset = 0;
    std::vector<uint8_t> kv_win_data;    // 40 * min(pos, 128) * 528 B
    std::vector<uint8_t> kv_comp_data[KV_SRC_COUNT];
    std::vector<uint8_t> idx_k_data[KV_SRC_COUNT];
    std::vector<float>   carry_kv[3];
    std::vector<float>   carry_g[3];
    std::vector<uint8_t> dspark_kv_data; // 3 * 128 * 512 * 2 B
};

struct GpuPrefixSlot {
    bool allocated = false;
    bool in_use = false;
    bool encoder_only = false;
    int pos = 0;
    int comp_len[KV_SRC_COUNT] = {0, 0, 0, 0};
    int64_t engram_hist[3] = {-1, -1, -1};
    int dspark_offset = 0;
    ergo::Slice kv_win_packed;           // [N_LAYERS * SWA_WIN * 528] U8 (2.70 MB)
    ergo::Slice kv_comp[KV_SRC_COUNT];   // [MAX_SEQ/ratio, 288] U8
    ergo::Slice idx_k[KV_SRC_COUNT];     // [MAX_SEQ/ratio, 68] U8
    ergo::Slice carry_kv[3];             // [512] F32
    ergo::Slice carry_g[3];              // [512] F32
    ergo::Slice dspark_kv;               // [N_MTP_LAYERS * 128 * 512 * 2] U8 (384 KB)
};

class Engine {
public:
    MMContext* ctx = nullptr;
    std::unique_ptr<ergo::MetalArena> weight_arena;
    std::unique_ptr<ergo::MetalArena> runtime_arena;
    std::unique_ptr<ergo::MetalArena> kv_arena_;    // Split Lazy KV arena for slots 4..15 (+0.00 GiB cold RSS!)
    std::unique_ptr<ergo::MetalArena> prefix_arena; // Lazy GPU-resident prefix pool!
    ModelWeights W;
    EngramEngine engram;
    SlotKV slots[MAX_SLOTS];
    GpuPrefixSlot prefix_pool[MAX_PREFIX_SLOTS];
    int last_prefill_tail_rows = 0;
    int last_prefill_tail_start = 0;

    // Precomputed YaRN RoPE tables on GPU [MAX_SEQ, 32] F32
    ergo::Slice cos_local_gpu, sin_local_gpu;
    ergo::Slice cos_comp_gpu,  sin_comp_gpu;
    // Host mirrors for fast gather into step cos/sin buffers
    std::vector<float> cos_local_host, sin_local_host;
    std::vector<float> cos_comp_host,  sin_comp_host;

    // Shared scratch buffers (sized for MAX_M = 8448)
    ergo::Slice tok_ids_buf;      // [MAX_M] I32
    ergo::Slice q_pos_buf;        // [MAX_M] U32
    ergo::Slice win_slot_buf;     // [MAX_M] U32
    ergo::Slice mm_local_pos_buf; // [MAX_M] I32 (VL scatter positions)
    ergo::Slice image_mask_buf;   // [MAX_M] U8  (VL image_mask: 1=image, 0=text)
    ergo::Slice step_cos_l, step_sin_l; // [MAX_M, 32] F32
    ergo::Slice step_cos_c, step_sin_c; // [MAX_M, 32] F32
    ergo::Slice comp_cos_c, comp_sin_c; // [MAX_M, 32] F32

    // Main activation ping-pong
    ergo::Slice h_buf[2];         // [MAX_M, 4, 5120] BF16
    ergo::Slice pre_buf[2];       // [MAX_M, 4] F32
    ergo::Slice post_buf;         // [MAX_M, 4] F32
    ergo::Slice comb_buf;         // [MAX_M, 16] F32
    ergo::Slice hc_part_buf;      // [MAX_M, 16, 25] F32
    ergo::Slice gate_scores_buf;  // [MAX_M, 384] F32
    ergo::Slice gate_biased_buf;  // [MAX_M, 384] F32
    ergo::Slice x_norm_buf;       // [MAX_M, 5120] BF16
    ergo::Slice x_q_buf;          // [MAX_M, 5120] BF16
    ergo::Slice dspark_tap_buf;   // [MAX_M, 15360] BF16 (captured at L37, 38, 39)
    ergo::Slice dspark_tap_q;     // [MAX_M, 15360] BF16
    ergo::Slice final_h_buf;      // [MAX_M, 5120] BF16
    ergo::Slice logits_buf;       // [8, 129280] F32 (decode / verify / draft)

    // Engram staging (2 tables + next-chunk Table 0 prefetch buffer!)
    ergo::Slice eng_raw_w[3];     // [0]=L1 cur, [1]=L14 cur, [2]=L1 next-chunk prefetch
    ergo::Slice eng_raw_s[3];
    bool has_prefetched_t0 = false;
    ergo::Slice eng_in_q;         // [MAX_M, 6144] BF16
    ergo::Slice eng_wkv_out;      // [MAX_M, 25600] BF16

    // Attention scratch
    ergo::Slice qa_buf;           // [MAX_M, 1280] BF16
    ergo::Slice kvi_buf;          // [MAX_M, 512] BF16
    ergo::Slice qr_q_buf;         // [MAX_M, 1280] BF16
    ergo::Slice q_buf;            // [MAX_M, 64, 512] BF16
    ergo::Slice attn_partial_buf; // [MAX_M, 64, 10, 514] F32 (10 splits max = 640 keys!)
    ergo::Slice attn_out_q;       // [MAX_M, 64, 512] BF16
    ergo::Slice woa_out;          // [MAX_M, 8192] BF16
    ergo::Slice woa_out_q;        // [MAX_M, 8192] BF16
    ergo::Slice wob_out;          // [MAX_M, 5120] BF16
    ergo::Slice kv_win_bf16;      // [WIN_CAP, 512] BF16 (8.5 MiB pre-dequant scratch for zero-dequant Flash CSA2!)
    ergo::Slice kv_comp_bf16;     // [32768, 512] BF16 (32 MiB pre-dequant scratch shared across L2..7/L8..13/L14..19/L20..39!)
    ergo::Slice x_half_buf;       // [MAX_M, 32768] FP16 scratch for 120.8 TFLOPS Apple10 FP16 NAX!

    // Compressor & Indexer scratch
    ergo::Slice comp_kv_f32;      // [MAX_M, 512] F32
    ergo::Slice comp_g_f32;       // [MAX_M, 512] F32
    ergo::Slice comp_latent_buf;  // [MAX_M, 512] BF16
    ergo::Slice idx_k_bf16;       // [MAX_M, 128] BF16
    ergo::Slice idx_q_buf;        // [MAX_M, 32, 128] BF16
    ergo::Slice idx_w_buf;        // [MAX_M, 32] BF16
    ergo::Slice idx_scores_buf;   // [MAX_M, 16384] F32 (32 MB)
    ergo::Slice ci_buf;           // [MAX_M, 512] I32
    ergo::Slice cand_rows_buf;    // [MAX_M, 16384] I32 (32 MB)
    ergo::Slice cand_cnt_buf;     // [MAX_M] U32

    // MoE scratch
    ergo::Slice topk_ids_buf;     // [MAX_M, 6] I32
    ergo::Slice topk_w_buf;       // [MAX_M, 6] F32
    ergo::Slice shared_inter_buf; // [MAX_M, 2304] BF16
    ergo::Slice shared_up_buf;    // [MAX_M, 2304] BF16 (prefill)
    ergo::Slice shared_out_buf;   // [MAX_M, 5120] BF16
    ergo::Slice moe_x_sorted_h;   // [MAX_M * 6, 5120] FP16 (direct-device sorted X for W1/W3!)
    ergo::Slice moe_gate_buf;     // [MAX_M * 6, 2304] BF16 (sorted)
    ergo::Slice moe_up_buf;       // [MAX_M * 6, 2304] BF16 (sorted)
    ergo::Slice moe_inter_buf;    // [MAX_M * 6, 2304] BF16 (decode) or FP16 sorted (prefill!)
    ergo::Slice moe_routed_buf;   // [MAX_M * 6, 5120] BF16

    // Coalesced decode/verify & prefill MoE routing metadata
    ergo::Slice n_uniq_buf;       // [1] U32
    ergo::Slice uniq_exp_buf;     // [1024] I32
    ergo::Slice uniq_start_buf;   // [1024] U32
    ergo::Slice uniq_cnt_buf;     // [1024] U32
    ergo::Slice pair_tok_buf;     // [MAX_M * 6] U32
    ergo::Slice pair_slot_buf;    // [MAX_M * 6] U32
    ergo::Slice moe_inv_buf;      // [MAX_M * 6] U32 (orig -> sorted row for zero-scatter W2!)
    ergo::Slice indirect_w13_buf; // [3] U32
    ergo::Slice indirect_w2_buf;  // [3] U32

    // DSpark scratch
    ergo::Slice dspark_main_x;    // [MAX_M, 5120] BF16
    ergo::Slice dspark_main_xq;   // [MAX_M, 5120] BF16
    ergo::Slice dspark_draft_kv;  // [8, 512] BF16
    ergo::Slice dspark_h_final;   // [8, 5120] BF16
    ergo::Slice dspark_h_norm;    // [8, 5120] BF16
    ergo::Slice dspark_prop_buf;  // [8] I32
    ergo::Slice dspark_conf_buf;  // [8] F32
    ergo::Slice mk_part_max;      // [4, 512] F32
    ergo::Slice mk_part_idx;      // [4, 512] I32
    ergo::Slice sk_part_buf[2];   // 2 x [8, 32, 8192] F32 (16 MB total for parallel Split-K NAX!)

    // GPU Logits Argmax & Exact Top-Candidate Filter scratch (for up to 24 rows)
    ergo::Slice lg_inv_t_buf;     // [24] F32
    ergo::Slice lg_part_val_buf;  // [24, 16] F32
    ergo::Slice lg_part_idx_buf;  // [24, 16] I32
    ergo::Slice lg_meta_buf;      // [24, 4] F32 ([max_val, sum_exp, ...])
    ergo::Slice lg_argmax_buf;    // [24] I32
    ergo::Slice lg_cnt_buf;       // [24] U32
    ergo::Slice lg_cand_val_buf;  // [24, MAX_CANDS] F32
    ergo::Slice lg_cand_idx_buf;  // [24, MAX_CANDS] I32

    // Pipelines
    MMPipeline *p_embed_hc = nullptr, *p_hc_mixes_part = nullptr, *p_hc_mixes_fin = nullptr, *p_hc_pre_norm = nullptr;
    MMPipeline *p_rmsnorm = nullptr, *p_capture_tap = nullptr, *p_act_quant_fp8 = nullptr;
    MMPipeline *p_hc_post = nullptr, *p_hc_pre_only = nullptr;
    MMPipeline *p_eng_unpack = nullptr, *p_eng_gate = nullptr;
    MMPipeline *p_mxfp8_gemv[8] = {}, *p_woa_gemv[8] = {}, *p_shared_w13[8] = {};
    MMPipeline *p_bf16_gemv[8] = {}, *p_qkv_prep = nullptr, *p_rope_q = nullptr;
    MMPipeline *p_comp_pool = nullptr, *p_idx_k_pack = nullptr;
    MMPipeline *p_idx_score = nullptr, *p_idx_topk = nullptr;
    MMPipeline *p_csa2_splitk = nullptr, *p_csa2_pre_nax = nullptr, *p_csa2_merge = nullptr;
    MMPipeline *p_moe_gate_sc = nullptr, *p_moe_gate_tk = nullptr, *p_moe_gate_tk_grp = nullptr, *p_moe_group = nullptr;
    MMPipeline *p_moe_w13_c = nullptr, *p_moe_w2_c = nullptr, *p_moe_combine = nullptr, *p_moe_combine_sorted = nullptr;
    MMPipeline *p_dspark_kv_app = nullptr, *p_dspark_attn = nullptr;
    MMPipeline *p_q4_gemv[8] = {}, *p_mk_step = nullptr, *p_mk_argmax = nullptr, *p_conf_head = nullptr;
    MMPipeline *p_mxfp8_nax = nullptr, *p_mxfp8_nax_32 = nullptr, *p_mxfp8_nax_128 = nullptr, *p_mxfp8_nax_db = nullptr;
    MMPipeline *p_woa_nax = nullptr, *p_woa_nax_32 = nullptr, *p_woa_nax_128 = nullptr, *p_woa_nax_db = nullptr, *p_swiglu_pre = nullptr;
    MMPipeline *p_moe_build_blk = nullptr, *p_moe_gather_h = nullptr, *p_swiglu_sorted_h = nullptr;
    MMPipeline *p_moe_sg_nax_16 = nullptr, *p_moe_sg_nax_32 = nullptr, *p_moe_sg_nax_64 = nullptr, *p_moe_sg_nax_128 = nullptr, *p_moe_nax_8sg_128 = nullptr, *p_bf16_nax = nullptr;
    MMPipeline *p_moe_bn128_16 = nullptr, *p_moe_bn128_32 = nullptr, *p_moe_bn128_64 = nullptr, *p_moe_bn128_128 = nullptr;
    MMPipeline *p_moe_w13_b1 = nullptr, *p_moe_w2_b1 = nullptr, *p_hc_mix_nax_fused = nullptr;
    MMPipeline *p_lg_argmax_part = nullptr, *p_lg_argmax_fin = nullptr, *p_lg_filter_cands = nullptr;
    MMPipeline *p_hc_mixes_part_tiled = nullptr, *p_moe_gate_tk_raw = nullptr;
    MMPipeline *p_csa2_direct = nullptr, *p_csa2_dec_1pass = nullptr, *p_csa2_flash_nax = nullptr, *p_idx_score_nax = nullptr;
    MMPipeline *p_deq_kv_win = nullptr, *p_deq_kv_comp = nullptr;
    MMPipeline *p_moe_build_bkt = nullptr, *p_moe_group_wide = nullptr;
    MMPipeline *p_moe_nax_db_32 = nullptr, *p_moe_nax_db_64 = nullptr, *p_moe_nax_db_128 = nullptr;
    MMPipeline *p_hc_mixes_part_b4 = nullptr, *p_bf16_gemv_1r[8] = {}, *p_bf16_nax_32 = nullptr;
    MMPipeline *p_mxfp8_nax_sk = nullptr, *p_woa_nax_sk = nullptr, *p_splitk_reduce = nullptr;
    MMPipeline *p_moe_gate_sc_batched = nullptr, *p_mk_step_batch = nullptr, *p_mk_argmax_batch = nullptr;
    MMPipeline *p_bf16_to_half = nullptr, *p_mxfp8_nax_h = nullptr, *p_woa_nax_h = nullptr;
    MMPipeline *p_mxfp8_nax_64 = nullptr, *p_woa_nax_64 = nullptr;
    MMPipeline *p_csa2_flash_nax_h64 = nullptr;
    MMPipeline *p_moe_w13_bk128_16 = nullptr, *p_moe_w13_bk128_32 = nullptr, *p_moe_w13_bk128_64 = nullptr, *p_moe_w13_bk128_128 = nullptr;
    MMPipeline *p_moe_w2_bk128_16 = nullptr, *p_moe_w2_bk128_32 = nullptr, *p_moe_w2_bk128_64 = nullptr, *p_moe_w2_bk128_128 = nullptr;
    MMPipeline *p_mxfp8_nax_bk128 = nullptr, *p_woa_nax_bk128_quant = nullptr, *p_shared_w13_nax_bk128 = nullptr;
    // Move 37 Round 6 verified bit-exact kernels
    MMPipeline *p_bf16_nax_bn32 = nullptr;
    MMPipeline *p_csa2_flash_r6_pipe = nullptr;
    MMPipeline *p_moe_gather_h_r6 = nullptr, *p_moe_combine_sorted_r6 = nullptr;
    MMPipeline *p_deq_idx_k = nullptr, *p_idx_score_nax_direct = nullptr;
    // Move 37 Round 7 verified bit-exact kernels
    MMPipeline *p_mxfp8_nax_sk_bm64 = nullptr, *p_woa_nax_sk_bm64 = nullptr;
    MMPipeline *p_moe_build_bkt8 = nullptr;
    MMPipeline *p_moe_w13_r7[8] = {}, *p_moe_w2_r7[8] = {};
    // Move 37 Round 8 zero-blit batched compressor kernels
    MMPipeline *p_comp_stash_batched_r8 = nullptr, *p_comp_carry_batched_r8 = nullptr;
    // Move 37 Round 9 verified production kernels
    MMPipeline *p_csa2_flash_r9_fp4 = nullptr, *p_moe_scatter_r9 = nullptr;
    MMPipeline *p_mxfp8_nax_sk_bm64_r9 = nullptr, *p_woa_nax_sk_bm64_r9 = nullptr;
    MMPipeline *p_q4_nax_bm64_r9 = nullptr;
    MMPipeline *p_moe_grp2bkt_r9 = nullptr, *p_moe_gath_hot_r9 = nullptr;
    MMPipeline *p_moe_w2_scat_r9[2] = {};
    // Move 37 Round 10 verified production kernels
    MMPipeline *p_hc_post_mix_r10 = nullptr;
    MMPipeline *p_mxfp8_nax_r10_bm64 = nullptr, *p_woa_nax_r10_bm64 = nullptr, *p_shared_w13_nax_r10_bm64 = nullptr;
    MMPipeline *p_moe_grp3way_r10 = nullptr;
    MMPipeline *p_moe_w13_hot16_r10 = nullptr, *p_moe_w2_hot16_r10 = nullptr;
    MMPipeline *p_moe_w13_hot64_r10 = nullptr, *p_moe_w2_hot64_r10 = nullptr;
    MMPipeline *p_q4_nax_r10_4kb = nullptr;
    MMPipeline *p_dspark_kv_app_ragged_r10 = nullptr, *p_dspark_attn_ragged_r10 = nullptr;
    MMPipeline *p_conf_head_batch_r10 = nullptr, *p_qkv_prep_ragged_r10 = nullptr;
    // Multimodal VL prefill-only kernels (zero impact on decode!)
    MMPipeline *p_scatter_mm_hc = nullptr, *p_eng_gate_vl = nullptr;
    MMPipeline *p_moe_gate_sc_vl = nullptr, *p_moe_gate_tk_raw_vl = nullptr;

    MMArgTable* at = nullptr;
    bool debug_norms = false;
    bool diag_no_hc_nax = false;
    bool diag_no_comp_bf16 = false;
    bool prof_prefill = false;

    ~Engine() { shutdown(); }

    void shutdown() {
        engram.stop_worker();
        if (ctx) mm_residency_release(ctx);
        if (at) { mm_argtable_destroy(at); at = nullptr; }
        auto dp = [&](MMPipeline*& p) { if (p) { mm_pipeline_destroy(p); p = nullptr; } };
        dp(p_embed_hc); dp(p_hc_mixes_part); dp(p_hc_mixes_fin); dp(p_hc_pre_norm); dp(p_rmsnorm);
        dp(p_capture_tap); dp(p_act_quant_fp8); dp(p_hc_post); dp(p_hc_pre_only);
        dp(p_eng_unpack); dp(p_eng_gate);
        for (int b = 0; b < 8; ++b) {
            dp(p_mxfp8_gemv[b]); dp(p_woa_gemv[b]); dp(p_shared_w13[b]);
            dp(p_bf16_gemv[b]); dp(p_bf16_gemv_1r[b]); dp(p_q4_gemv[b]);
        }
        dp(p_qkv_prep); dp(p_rope_q); dp(p_comp_pool); dp(p_idx_k_pack);
        dp(p_idx_score); dp(p_idx_topk); dp(p_csa2_splitk); dp(p_csa2_pre_nax); dp(p_csa2_merge);
        dp(p_moe_gate_sc); dp(p_moe_gate_tk); dp(p_moe_gate_tk_grp); dp(p_moe_group); dp(p_moe_w13_c); dp(p_moe_w2_c); dp(p_moe_combine); dp(p_moe_combine_sorted);
        dp(p_dspark_kv_app); dp(p_dspark_attn); dp(p_mk_step); dp(p_mk_argmax); dp(p_conf_head);
        dp(p_mxfp8_nax); dp(p_mxfp8_nax_32); dp(p_mxfp8_nax_128); dp(p_mxfp8_nax_db); dp(p_woa_nax); dp(p_woa_nax_32); dp(p_woa_nax_128); dp(p_woa_nax_db); dp(p_swiglu_pre); dp(p_moe_build_blk);
        dp(p_moe_gather_h); dp(p_swiglu_sorted_h); dp(p_moe_sg_nax_16); dp(p_moe_sg_nax_32); dp(p_moe_sg_nax_64); dp(p_moe_sg_nax_128); dp(p_moe_nax_8sg_128); dp(p_bf16_nax);
        dp(p_moe_bn128_16); dp(p_moe_bn128_32); dp(p_moe_bn128_64); dp(p_moe_bn128_128);
        dp(p_moe_w13_b1); dp(p_moe_w2_b1); dp(p_hc_mix_nax_fused);
        dp(p_lg_argmax_part); dp(p_lg_argmax_fin); dp(p_lg_filter_cands);
        dp(p_hc_mixes_part_tiled); dp(p_moe_gate_tk_raw);
        dp(p_csa2_direct); dp(p_csa2_dec_1pass); dp(p_csa2_flash_nax); dp(p_idx_score_nax);
        dp(p_deq_kv_win); dp(p_deq_kv_comp);
        dp(p_moe_build_bkt); dp(p_moe_group_wide);
        dp(p_moe_nax_db_32); dp(p_moe_nax_db_64); dp(p_moe_nax_db_128);
        dp(p_hc_mixes_part_b4); dp(p_bf16_nax_32);
        dp(p_mxfp8_nax_sk); dp(p_woa_nax_sk); dp(p_splitk_reduce);
        dp(p_moe_gate_sc_batched); dp(p_mk_step_batch); dp(p_mk_argmax_batch);
        dp(p_bf16_to_half); dp(p_mxfp8_nax_h); dp(p_woa_nax_h); dp(p_mxfp8_nax_64); dp(p_woa_nax_64);
        dp(p_csa2_flash_nax_h64);
        dp(p_moe_w13_bk128_16); dp(p_moe_w13_bk128_32); dp(p_moe_w13_bk128_64); dp(p_moe_w13_bk128_128);
        dp(p_moe_w2_bk128_16); dp(p_moe_w2_bk128_32); dp(p_moe_w2_bk128_64); dp(p_moe_w2_bk128_128);
        dp(p_mxfp8_nax_bk128); dp(p_woa_nax_bk128_quant); dp(p_shared_w13_nax_bk128);
        dp(p_bf16_nax_bn32);
        dp(p_csa2_flash_r6_pipe); dp(p_moe_gather_h_r6); dp(p_moe_combine_sorted_r6);
        dp(p_deq_idx_k); dp(p_idx_score_nax_direct);
        dp(p_mxfp8_nax_sk_bm64); dp(p_woa_nax_sk_bm64);
        dp(p_moe_build_bkt8);
        for (int b = 0; b < 8; ++b) { dp(p_moe_w13_r7[b]); dp(p_moe_w2_r7[b]); }
        dp(p_comp_stash_batched_r8); dp(p_comp_carry_batched_r8);
        dp(p_csa2_flash_r9_fp4); dp(p_moe_scatter_r9);
        dp(p_mxfp8_nax_sk_bm64_r9); dp(p_woa_nax_sk_bm64_r9);
        dp(p_q4_nax_bm64_r9);
        dp(p_moe_grp2bkt_r9); dp(p_moe_gath_hot_r9);
        dp(p_moe_w2_scat_r9[0]); dp(p_moe_w2_scat_r9[1]);
        dp(p_hc_post_mix_r10);
        dp(p_mxfp8_nax_r10_bm64); dp(p_woa_nax_r10_bm64); dp(p_shared_w13_nax_r10_bm64);
        dp(p_moe_grp3way_r10);
        dp(p_moe_w13_hot16_r10); dp(p_moe_w2_hot16_r10);
        dp(p_moe_w13_hot64_r10); dp(p_moe_w2_hot64_r10);
        dp(p_q4_nax_r10_4kb);
        dp(p_dspark_kv_app_ragged_r10); dp(p_dspark_attn_ragged_r10);
        dp(p_conf_head_batch_r10); dp(p_qkv_prep_ragged_r10);
        dp(p_scatter_mm_hc); dp(p_eng_gate_vl); dp(p_moe_gate_sc_vl); dp(p_moe_gate_tk_raw_vl);
        prefix_arena.reset();
        kv_arena_.reset();
        runtime_arena.reset();
        weight_arena.reset();
        if (ctx) { mm_destroy(ctx); ctx = nullptr; }
    }

    static void build_rope_tables(int max_seq, double base, int orig_seq, double factor,
                                  double beta_fast, double beta_slow,
                                  std::vector<float>& cos_out, std::vector<float>& sin_out) {
        constexpr int D = ROPE_DIM; // 64
        constexpr int HALF = D / 2; // 32
        float freqs[HALF];
        for (int i = 0; i < HALF; ++i) {
            float e = float(2 * i) / float(D);
            double p = std::pow(base, (double)e);
            freqs[i] = 1.0f / (float)p;
        }
        if (orig_seq > 0) {
            auto corrected = [&](double rot) {
                return (double)D * std::log((double)orig_seq / (rot * 2.0 * M_PI)) / (2.0 * std::log(base));
            };
            double low  = std::max(std::floor(corrected(beta_fast)), 0.0);
            double high = std::min(std::ceil(corrected(beta_slow)), (double)(D - 1));
            float denom = (float)std::max(high - low, 1e-3);
            for (int i = 0; i < HALF; ++i) {
                float ramp = std::max(0.0f, std::min(1.0f, ((float)i - (float)low) / denom));
                float smooth = 1.0f - ramp;
                freqs[i] = (freqs[i] / (float)factor) * (1.0f - smooth) + freqs[i] * smooth;
            }
        }
        cos_out.resize((size_t)max_seq * HALF);
        sin_out.resize((size_t)max_seq * HALF);
        for (int pos = 0; pos < max_seq; ++pos) {
            for (int i = 0; i < HALF; ++i) {
                float ang_f = (float)pos * freqs[i];
                double ang = (double)ang_f;
                cos_out[(size_t)pos * HALF + i] = (float)std::cos(ang);
                sin_out[(size_t)pos * HALF + i] = (float)std::sin(ang);
            }
        }
    }

    bool init(const std::string& model_dir, const std::string& metallib_path) {
        mm_set_qos_interactive();
        ctx = mm_init(metallib_path.c_str());
        if (!ctx) { fprintf(stderr, "[engine] mm_init failed\n"); return false; }

        MMDeviceInfo info{};
        mm_get_device_info(ctx, &info);
        printf("[engine] GPU: %s | RAM: %.1f GiB | maxWS: %.1f GiB | Metal4: %u\n",
               info.device_name, info.memory_size / 1073741824.0,
               info.max_recommended_working_set_size / 1073741824.0, info.supports_metal4);

        // Move 37 R8: Overlap Engram open + YaRN RoPE tables + 4-thread parallel PSO creation WITH W.load()!
        struct PsoSpec { MMPipeline** dst; std::string name; };
        std::vector<PsoSpec> pso_specs;
        pso_specs.reserve(160);
        auto add_pso = [&](MMPipeline*& dst, std::string name) { pso_specs.push_back({&dst, std::move(name)}); };
        add_pso(p_embed_hc, "ds41_embed_hc");
        add_pso(p_hc_mixes_part, "ds41_hc_mixes_part");
        add_pso(p_hc_mixes_fin, "ds41_hc_mixes_finish");
        add_pso(p_hc_pre_norm, "ds41_hc_pre_norm_quant");
        add_pso(p_rmsnorm, "ds41_rmsnorm");
        add_pso(p_capture_tap, "ds41_capture_dspark_tap");
        add_pso(p_act_quant_fp8, "ds41_act_quant_fp8");
        add_pso(p_hc_post, "ds41_hc_post");
        add_pso(p_hc_pre_only, "ds41_hc_pre_only");
        add_pso(p_eng_unpack, "ds41_engram_unpack_quant");
        add_pso(p_eng_gate, "ds41_engram_gate_add");
        for (int b = 0; b < 8; ++b) {
            char nb[64];
            snprintf(nb, sizeof(nb), "ds41_mxfp8_gemv_b%d", b + 1);              add_pso(p_mxfp8_gemv[b], nb);
            snprintf(nb, sizeof(nb), "ds41_woa_mxfp8_gemv_quant_b%d", b + 1);    add_pso(p_woa_gemv[b], nb);
            snprintf(nb, sizeof(nb), "ds41_shared_w13_swiglu_quant_b%d", b + 1); add_pso(p_shared_w13[b], nb);
            snprintf(nb, sizeof(nb), "ds41_bf16_gemv_b%d", b + 1);               add_pso(p_bf16_gemv[b], nb);
            snprintf(nb, sizeof(nb), "ds41_bf16_gemv_1r_b%d", b + 1);            add_pso(p_bf16_gemv_1r[b], nb);
            snprintf(nb, sizeof(nb), "ds41_q4_g64_gemv_b%d", b + 1);             add_pso(p_q4_gemv[b], nb);
        }
        add_pso(p_qkv_prep, "ds41_qkv_norm_rope_pack");
        add_pso(p_rope_q, "ds41_rope_q");
        add_pso(p_comp_pool, "ds41_compressor_pool_pack");
        add_pso(p_idx_k_pack, "ds41_indexer_k_norm_rope_pack");
        add_pso(p_idx_score, "ds41_indexer_score");
        add_pso(p_idx_topk, "ds41_indexer_topk");
        add_pso(p_csa2_splitk, "ds41_csa2_splitk");
        add_pso(p_csa2_pre_nax, "ds41_csa2_prefill_nax");
        add_pso(p_csa2_merge, "ds41_csa2_merge_invrope_quant");
        add_pso(p_moe_gate_sc, "ds41_moe_gate_scores");
        add_pso(p_moe_gate_tk, "ds41_moe_gate_topk");
        add_pso(p_moe_gate_tk_grp, "ds41_moe_gate_topk_group");
        add_pso(p_moe_group, "ds41_moe_group_routes");
        add_pso(p_moe_w13_c, "ds41_moe_w13_coalesced");
        add_pso(p_moe_w2_c, "ds41_moe_w2_coalesced");
        add_pso(p_moe_combine, "ds41_moe_combine_hc_post");
        add_pso(p_moe_combine_sorted, "ds41_moe_combine_hc_post_sorted");
        add_pso(p_dspark_kv_app, "ds41_dspark_kv_append");
        add_pso(p_dspark_attn, "ds41_dspark_attn");
        add_pso(p_mk_step, "ds41_markov_q8_step");
        add_pso(p_mk_argmax, "ds41_markov_argmax_final");
        add_pso(p_conf_head, "ds41_confidence_head");
        add_pso(p_mxfp8_nax, "ds41_mxfp8_gemm_nax");
        add_pso(p_mxfp8_nax_32, "ds41_mxfp8_gemm_nax_bm32");
        add_pso(p_mxfp8_nax_128, "ds41_mxfp8_gemm_nax_128x128");
        add_pso(p_mxfp8_nax_db, "ds41_mxfp8_nax_db");
        add_pso(p_woa_nax, "ds41_woa_mxfp8_gemm_nax");
        add_pso(p_woa_nax_32, "ds41_woa_mxfp8_gemm_nax_bm32");
        add_pso(p_woa_nax_128, "ds41_woa_mxfp8_gemm_nax_128x128");
        add_pso(p_woa_nax_db, "ds41_woa_nax_db");
        add_pso(p_swiglu_pre, "ds41_swiglu_quant_prefill");
        add_pso(p_moe_build_blk, "ds41_moe_build_prefill_blocks");
        add_pso(p_moe_gather_h, "ds41_moe_gather_x_half");
        add_pso(p_swiglu_sorted_h, "ds41_swiglu_quant_sorted_h");
        add_pso(p_moe_sg_nax_16, "ds41_moe_mxfp4_sg_nax_bm16");
        add_pso(p_moe_sg_nax_32, "ds41_moe_mxfp4_sg_nax_bm32");
        add_pso(p_moe_sg_nax_64, "ds41_moe_mxfp4_sg_nax_bm64");
        add_pso(p_moe_sg_nax_128, "ds41_moe_mxfp4_sg_nax_bm128");
        add_pso(p_moe_nax_8sg_128, "ds41_moe_mxfp4_nax_8sg_bm128");
        add_pso(p_moe_bn128_16, "ds41_moe_mxfp4_nax_bn128_bm16");
        add_pso(p_moe_bn128_32, "ds41_moe_mxfp4_nax_bn128_bm32");
        add_pso(p_moe_bn128_64, "ds41_moe_mxfp4_nax_bn128_bm64");
        add_pso(p_moe_bn128_128, "ds41_moe_mxfp4_nax_bn128_bm128");
        add_pso(p_moe_w13_b1, "ds41_moe_w13_b1");
        add_pso(p_moe_w2_b1, "ds41_moe_w2_b1");
        add_pso(p_hc_mix_nax_fused, "ds41_hc_mix_nax_fused");
        add_pso(p_bf16_nax, "ds41_bf16_gemm_nax");
        add_pso(p_lg_argmax_part, "ds41_logits_argmax_part");
        add_pso(p_lg_argmax_fin, "ds41_logits_argmax_fin");
        add_pso(p_lg_filter_cands, "ds41_filter_top_candidates_f32");
        add_pso(p_hc_mixes_part_tiled, "ds41_hc_mixes_part_tiled");
        add_pso(p_moe_gate_tk_raw, "ds41_moe_gate_topk_from_raw");
        add_pso(p_csa2_direct, "ds41_csa2_direct");
        add_pso(p_csa2_dec_1pass, "ds41_csa2_dec_1pass");
        add_pso(p_csa2_flash_nax, "ds41_csa2_flash_nax");
        add_pso(p_deq_kv_win, "ds41_dequant_kv_win_bf16");
        add_pso(p_deq_kv_comp, "ds41_dequant_kv_comp_bf16");
        add_pso(p_idx_score_nax, "ds41_indexer_score_nax");
        add_pso(p_moe_build_bkt, "ds41_moe_build_blocks_bucketed");
        add_pso(p_moe_group_wide, "ds41_moe_group_routes_wide");
        add_pso(p_moe_nax_db_32, "ds41_moe_mxfp4_nax_db_bm32");
        add_pso(p_moe_nax_db_64, "ds41_moe_mxfp4_nax_db_bm64");
        add_pso(p_moe_nax_db_128, "ds41_moe_mxfp4_nax_db_bm128");
        add_pso(p_hc_mixes_part_b4, "ds41_hc_mixes_part_b4");
        add_pso(p_bf16_nax_32, "ds41_bf16_gemm_nax_bm32");
        add_pso(p_mxfp8_nax_sk, "ds41_mxfp8_nax_sk");
        add_pso(p_woa_nax_sk, "ds41_woa_nax_sk");
        add_pso(p_splitk_reduce, "ds41_splitk_reduce_bf16");
        add_pso(p_moe_gate_sc_batched, "ds41_moe_gate_scores_batched");
        add_pso(p_mk_step_batch, "ds41_markov_q8_step_batch");
        add_pso(p_mk_argmax_batch, "ds41_markov_argmax_final_batch");
        add_pso(p_bf16_to_half, "ds41_bf16_to_half");
        add_pso(p_mxfp8_nax_h, "ds41_mxfp8_gemm_nax_h");
        add_pso(p_woa_nax_h, "ds41_woa_mxfp8_gemm_nax_h");
        add_pso(p_mxfp8_nax_64, "ds41_mxfp8_gemm_nax_bm64");
        add_pso(p_woa_nax_64, "ds41_woa_mxfp8_gemm_nax_bm64");
        add_pso(p_csa2_flash_nax_h64, "ds41_csa2_flash_nax_h64");
        add_pso(p_moe_w13_bk128_16, "ds41_moe_w13_nax_bk128_bm16");
        add_pso(p_moe_w13_bk128_32, "ds41_moe_w13_nax_bk128_bm32");
        add_pso(p_moe_w13_bk128_64, "ds41_moe_w13_nax_bk128_bm64");
        add_pso(p_moe_w13_bk128_128, "ds41_moe_w13_nax_bk128_bm128");
        add_pso(p_moe_w2_bk128_16, "ds41_moe_w2_nax_bk128_bm16");
        add_pso(p_moe_w2_bk128_32, "ds41_moe_w2_nax_bk128_bm32");
        add_pso(p_moe_w2_bk128_64, "ds41_moe_w2_nax_bk128_bm64");
        add_pso(p_moe_w2_bk128_128, "ds41_moe_w2_nax_bk128_bm128");
        add_pso(p_mxfp8_nax_bk128, "ds41_mxfp8_nax_bk128");
        add_pso(p_woa_nax_bk128_quant, "ds41_woa_nax_bk128_quant");
        add_pso(p_shared_w13_nax_bk128, "ds41_shared_w13_nax_bk128");
        add_pso(p_bf16_nax_bn32, "ds41_bf16_gemm_nax_bn32");
        add_pso(p_csa2_flash_r6_pipe, "ds41_csa2_flash_r6_pipe");
        add_pso(p_moe_gather_h_r6, "ds41_moe_gather_x_half_r6");
        add_pso(p_moe_combine_sorted_r6, "ds41_moe_combine_sorted_r6");
        add_pso(p_deq_idx_k, "ds41_dequant_idx_k_bf16");
        add_pso(p_idx_score_nax_direct, "ds41_indexer_score_nax_direct");
        add_pso(p_mxfp8_nax_sk_bm64, "ds41_mxfp8_nax_sk_bm64");
        add_pso(p_woa_nax_sk_bm64, "ds41_woa_nax_sk_bm64");
        add_pso(p_moe_build_bkt8, "ds41_moe_build_blocks_bkt8");
        static const int bkt8_bms[8] = {16, 32, 48, 64, 80, 96, 112, 128};
        for (int b = 0; b < 8; ++b) {
            char nb13[64], nb2[64];
            snprintf(nb13, sizeof(nb13), "ds41_moe_w13_r7_nl_bm%d", bkt8_bms[b]);
            snprintf(nb2,  sizeof(nb2),  "ds41_moe_w2_r7_nl_bm%d",  bkt8_bms[b]);
            add_pso(p_moe_w13_r7[b], nb13);
            add_pso(p_moe_w2_r7[b], nb2);
        }
        add_pso(p_comp_stash_batched_r8, "ds41_comp_stash_batched_r8");
        add_pso(p_comp_carry_batched_r8, "ds41_comp_carry_batched_r8");
        add_pso(p_csa2_flash_r9_fp4, "ds41_csa2_flash_r9_fp4_16sg");
        add_pso(p_moe_scatter_r9, "ds41_moe_scatter_x_half_r9");
        add_pso(p_mxfp8_nax_sk_bm64_r9, "ds41_mxfp8_nax_sk_bm64_r9");
        add_pso(p_woa_nax_sk_bm64_r9, "ds41_woa_nax_sk_bm64_r9");
        add_pso(p_q4_nax_bm64_r9, "ds41_q4_g64_nax_bm64_r9");
        add_pso(p_moe_grp2bkt_r9, "ds41_moe_group_2bkt_r9");
        add_pso(p_moe_gath_hot_r9, "ds41_moe_gather_hot_r9");
        add_pso(p_moe_w2_scat_r9[0], "ds41_moe_w2_r9_scat_bm16");
        add_pso(p_moe_w2_scat_r9[1], "ds41_moe_w2_r9_scat_bm32");
        // Move 37 Round 10 verified production kernels
        add_pso(p_hc_post_mix_r10, "ds41_hc_post_mix_nax_r10");
        add_pso(p_mxfp8_nax_r10_bm64, "ds41_mxfp8_nax_r10_m64_n64_bk64");
        add_pso(p_woa_nax_r10_bm64, "ds41_woa_nax_r10_m64_n64_bk64");
        add_pso(p_shared_w13_nax_r10_bm64, "ds41_shared_w13_nax_r10_m64_bk64");
        add_pso(p_moe_grp3way_r10, "ds41_moe_group_3way_r10");
        add_pso(p_moe_w13_hot16_r10, "ds41_moe_w13_hot16_r10");
        add_pso(p_moe_w2_hot16_r10, "ds41_moe_w2_hot16_r10");
        add_pso(p_moe_w13_hot64_r10, "ds41_moe_w13_hot64_r10");
        add_pso(p_moe_w2_hot64_r10, "ds41_moe_w2_hot64_r10");
        add_pso(p_q4_nax_r10_4kb, "ds41_q4_g64_nax_r10_4kb");
        add_pso(p_dspark_kv_app_ragged_r10, "ds41_dspark_kv_append_ragged_r10");
        add_pso(p_dspark_attn_ragged_r10, "ds41_dspark_attn_ragged_r10");
        add_pso(p_conf_head_batch_r10, "ds41_conf_head_batch_r10");
        add_pso(p_qkv_prep_ragged_r10, "ds41_qkv_prep_ragged_r10");
        add_pso(p_scatter_mm_hc, "ds41_scatter_mm_hc");
        add_pso(p_eng_gate_vl, "ds41_engram_gate_add_vl");
        add_pso(p_moe_gate_sc_vl, "ds41_moe_gate_scores_vl");
        add_pso(p_moe_gate_tk_raw_vl, "ds41_moe_gate_topk_from_raw_vl");

        std::atomic<size_t> pso_idx{0};
        std::atomic<bool> pso_failed{false};
        std::thread pso_threads[4];
        for (int t = 0; t < 4; ++t) {
            pso_threads[t] = std::thread([&]() {
                while (true) {
                    size_t i = pso_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= pso_specs.size()) break;
                    MMPipeline* p = mm_pipeline_create(ctx, pso_specs[i].name.c_str());
                    if (!p) {
                        fprintf(stderr, "[engine] FAILED to create pipeline: %s\n", pso_specs[i].name.c_str());
                        pso_failed.store(true, std::memory_order_relaxed);
                    }
                    *pso_specs[i].dst = p;
                }
            });
        }
        bool engram_ok = false;
        std::thread engram_rope_thr([&]() {
            engram_ok = engram.open_tables(model_dir);
            build_rope_tables(MAX_SEQ, 10000.0,  0,     1.0,  32.0, 1.0, cos_local_host, sin_local_host);
            build_rope_tables(MAX_SEQ, 160000.0, 65536, 16.0, 32.0, 1.0, cos_comp_host,  sin_comp_host);
        });

        // Single 16 GiB-slab pinned weight arena (exact total_hint avoids unused tail slab slack!)
        weight_arena = std::make_unique<ergo::MetalArena>(ctx, 16ull << 30, 286ull << 30, false, false);
        bool weights_ok = W.load(model_dir, *weight_arena);
        for (int t = 0; t < 4; ++t) pso_threads[t].join();
        engram_rope_thr.join();
        if (!weights_ok || !engram_ok || pso_failed.load()) return false;

        // Runtime arena (4 eager 256K slots + MAX_M=8448 + MAX_M_VERIFY=256 + 64MiB kv_comp_bf16 ~8.24 GiB fits in 8.44 GiB slab!)
        runtime_arena = std::make_unique<ergo::MetalArena>(ctx, 8640ull << 20, 8640ull << 20, false, false);
        auto& ra = *runtime_arena;

        size_t rope_bytes = (size_t)MAX_SEQ * 32 * sizeof(float);
        cos_local_gpu = ra.alloc(rope_bytes); sin_local_gpu = ra.alloc(rope_bytes);
        cos_comp_gpu  = ra.alloc(rope_bytes); sin_comp_gpu  = ra.alloc(rope_bytes);
        std::memcpy(cos_local_gpu.cpu_ptr, cos_local_host.data(), rope_bytes);
        std::memcpy(sin_local_gpu.cpu_ptr, sin_local_host.data(), rope_bytes);
        std::memcpy(cos_comp_gpu.cpu_ptr,  cos_comp_host.data(),  rope_bytes);
        std::memcpy(sin_comp_gpu.cpu_ptr,  sin_comp_host.data(),  rope_bytes);

        // Allocate eager 256K KV caches for slots 0..EAGER_SLOTS-1 (slots 4..63 compact lazy in kv_arena_!)
        for (int s = 0; s < EAGER_SLOTS; ++s) {
            alloc_slot_from_arena(s, ra, WIN_CAP, MAX_SEQ);
        }

        // Allocate scratch buffers
        tok_ids_buf   = ra.alloc(MAX_M * 4u);
        q_pos_buf     = ra.alloc(MAX_M * 4u);
        win_slot_buf  = ra.alloc(MAX_M * 4u);
        mm_local_pos_buf = ra.alloc(MAX_M * 4u);
        image_mask_buf   = ra.alloc(MAX_M);
        step_cos_l    = ra.alloc(MAX_M * 32u * 4u);
        step_sin_l    = ra.alloc(MAX_M * 32u * 4u);
        step_cos_c    = ra.alloc(MAX_M * 32u * 4u);
        step_sin_c    = ra.alloc(MAX_M * 32u * 4u);
        comp_cos_c    = ra.alloc(MAX_M * 32u * 4u);
        comp_sin_c    = ra.alloc(MAX_M * 32u * 4u);

        h_buf[0]      = ra.alloc((size_t)MAX_M * 4u * H_DIM * 2u);
        h_buf[1]      = ra.alloc((size_t)MAX_M * 4u * H_DIM * 2u);
        pre_buf[0]    = ra.alloc((size_t)MAX_M * 4u * 4u);
        pre_buf[1]    = ra.alloc((size_t)MAX_M * 4u * 4u);
        post_buf      = ra.alloc((size_t)MAX_M * 4u * 4u);
        comb_buf      = ra.alloc((size_t)MAX_M * 16u * 4u);
        hc_part_buf   = ra.alloc((size_t)MAX_M * 64u * 25u * 4u);
        gate_scores_buf = ra.alloc((size_t)MAX_M * N_EXPERTS * 4u);
        gate_biased_buf = ra.alloc((size_t)MAX_M * N_EXPERTS * 4u);
        x_norm_buf    = ra.alloc((size_t)MAX_M * H_DIM * 2u);
        x_q_buf       = ra.alloc((size_t)MAX_M * H_DIM * 2u);
        dspark_tap_buf= ra.alloc((size_t)MAX_M * 3u * H_DIM * 2u);
        dspark_tap_q  = ra.alloc((size_t)MAX_M * 3u * H_DIM * 2u);
        final_h_buf   = ra.alloc((size_t)MAX_M * H_DIM * 2u);
        logits_buf    = ra.alloc((size_t)MAX_M_VERIFY * VOCAB_SIZE * 4u);

        for (int t = 0; t < 3; ++t) {
            eng_raw_w[t] = ra.alloc((size_t)MAX_M * 24u * 256u);
            eng_raw_s[t] = ra.alloc((size_t)MAX_M * 24u * 8u);
        }
        eng_in_q      = ra.alloc((size_t)MAX_M * 6144u * 2u);
        eng_wkv_out   = ra.alloc((size_t)MAX_M * 25600u * 2u);

        qa_buf        = ra.alloc((size_t)MAX_M * Q_LORA_RANK * 2u);
        kvi_buf       = ra.alloc((size_t)MAX_M * HEAD_DIM * 2u);
        qr_q_buf      = ra.alloc((size_t)MAX_M * Q_LORA_RANK * 2u);
        q_buf         = ra.alloc((size_t)MAX_M * N_HEADS * HEAD_DIM * 2u);
        attn_partial_buf = ra.alloc((size_t)MAX_M_VERIFY * N_HEADS * 10u * 514u * 4u); // R-invariant Split-K CSA2 up to M_tot=128
        attn_out_q    = ra.alloc((size_t)MAX_M * N_HEADS * HEAD_DIM * 2u);
        woa_out       = ra.alloc((size_t)MAX_M_VERIFY * O_TOTAL * 2u);
        woa_out_q     = ra.alloc((size_t)MAX_M * O_TOTAL * 2u);
        wob_out       = ra.alloc((size_t)MAX_M * H_DIM * 2u);
        kv_win_bf16   = ra.alloc((size_t)WIN_CAP * HEAD_DIM * 2u);
        kv_comp_bf16  = ra.alloc(65600ull * HEAD_DIM * 2u); // 64.06 MiB: holds 262,400 idx_k rows (128 BF16) or 65,600 kv_comp rows (512 BF16)!

        comp_kv_f32   = ra.alloc((size_t)MAX_M * HEAD_DIM * 4u);
        comp_g_f32    = ra.alloc((size_t)MAX_M * HEAD_DIM * 4u);
        comp_latent_buf = ra.alloc((size_t)MAX_M * HEAD_DIM * 2u);
        idx_k_bf16    = ra.alloc((size_t)MAX_M * INDEX_DIM * 2u);
        idx_q_buf     = ra.alloc((size_t)MAX_M * INDEX_HEADS * INDEX_DIM * 2u);
        idx_w_buf     = ra.alloc((size_t)MAX_M * INDEX_HEADS * 2u);
        idx_scores_buf= ra.alloc(std::max((size_t)MAX_M * 16384u, (size_t)IDX_BATCH * MAX_SEQ) * 4u);
        ci_buf        = ra.alloc((size_t)MAX_M * INDEX_TOPK * 4u);
        cand_rows_buf = ra.alloc((size_t)MAX_M * 16384u * 4u);
        cand_cnt_buf  = ra.alloc((size_t)MAX_M * 4u);

        topk_ids_buf  = ra.alloc((size_t)MAX_M * TOP_K * 4u);
        topk_w_buf    = ra.alloc((size_t)MAX_M * TOP_K * 4u);
        shared_inter_buf = ra.alloc((size_t)MAX_M * MOE_INTER * 2u);
        shared_up_buf = ra.alloc((size_t)MAX_M_VERIFY * MOE_INTER * 2u);
        shared_out_buf= ra.alloc((size_t)MAX_M * H_DIM * 2u);
        moe_x_sorted_h= ra.alloc(((size_t)MAX_M * TOP_K + 128u) * H_DIM * 2u);
        moe_gate_buf  = ra.alloc(256u); // obsolete: M>64 fused into ds41_moe_w13_nax_bk128 (-227 MiB!)
        moe_up_buf    = ra.alloc(256u); // obsolete: M>64 fused into ds41_moe_w13_nax_bk128 (-227 MiB!)
        moe_inter_buf = ra.alloc(((size_t)MAX_M * TOP_K + 128u) * MOE_INTER * 2u);
        moe_routed_buf= ra.alloc((size_t)MAX_M * TOP_K * H_DIM * 2u);

        n_uniq_buf    = ra.alloc(32u);
        uniq_exp_buf  = ra.alloc(4096u * 4u);
        uniq_start_buf= ra.alloc(4096u * 4u);
        uniq_cnt_buf  = ra.alloc(4096u * 4u);
        pair_tok_buf  = ra.alloc((size_t)MAX_M * TOP_K * 4u);
        pair_slot_buf = ra.alloc((size_t)MAX_M * TOP_K * 4u);
        moe_inv_buf   = ra.alloc((size_t)MAX_M * TOP_K * 4u);
        indirect_w13_buf = ra.alloc(32u * 4u);
        indirect_w2_buf  = ra.alloc(32u * 4u);

        dspark_main_x  = ra.alloc((size_t)MAX_M * H_DIM * 2u);
        dspark_main_xq = ra.alloc((size_t)MAX_M * H_DIM * 2u);
        dspark_draft_kv= ra.alloc((size_t)MAX_M_VERIFY * HEAD_DIM * 2u);
        dspark_h_final = ra.alloc((size_t)MAX_M_VERIFY * H_DIM * 2u);
        dspark_h_norm  = ra.alloc((size_t)MAX_M_VERIFY * H_DIM * 2u);
        dspark_prop_buf= ra.alloc((size_t)MAX_SLOTS * 16u * 4u);
        dspark_conf_buf= ra.alloc((size_t)MAX_SLOTS * 16u * 4u);
        mk_part_max    = ra.alloc((size_t)MAX_SLOTS * 512u * 4u);
        mk_part_idx    = ra.alloc((size_t)MAX_SLOTS * 512u * 4u);
        sk_part_buf[0] = ra.alloc(8ull * 32u * 8192u * 4u);
        sk_part_buf[1] = ra.alloc(8ull * 32u * 8192u * 4u);

        lg_inv_t_buf    = ra.alloc((size_t)MAX_M_VERIFY * 4u);
        lg_part_val_buf = ra.alloc((size_t)MAX_M_VERIFY * 16u * 4u);
        lg_part_idx_buf = ra.alloc((size_t)MAX_M_VERIFY * 16u * 4u);
        lg_meta_buf     = ra.alloc((size_t)MAX_M_VERIFY * 4u * 4u);
        lg_argmax_buf   = ra.alloc((size_t)MAX_M_VERIFY * 4u);
        lg_cnt_buf      = ra.alloc((size_t)MAX_M_VERIFY * 4u);
        lg_cand_val_buf = ra.alloc((size_t)MAX_M_VERIFY * MAX_CANDS * 4u);
        lg_cand_idx_buf = ra.alloc((size_t)MAX_M_VERIFY * MAX_CANDS * 4u);

        printf("[arena] weights: alloc=%.2f GiB / slabs=%.2f GiB (%zu) | runtime: alloc=%.2f GiB / slabs=%.2f GiB (%zu)\n",
               weight_arena->total_allocated_bytes() / 1073741824.0,
               weight_arena->total_slab_bytes() / 1073741824.0, weight_arena->num_slabs(),
               runtime_arena->total_allocated_bytes() / 1073741824.0,
               runtime_arena->total_slab_bytes() / 1073741824.0, runtime_arena->num_slabs());

        // Commit ALL buffers into Metal 4 residency set!
        if (mm_residency_commit(ctx) != 0) {
            fprintf(stderr, "[engine] mm_residency_commit failed!\n");
            return false;
        }

        // Argument table (all pipelines already compiled in parallel with W.load()!)
        at = mm_argtable_create(ctx, 16);
        bool ok_r7_moe = true;
        for (int b = 0; b < 8; ++b) {
            if (!p_moe_w13_r7[b] || !p_moe_w2_r7[b]) ok_r7_moe = false;
        }

        printf("[engine] DeepSeek-V4.1-Flash-1214 Metal 4.1 + NAX Engine READY!\n");
        fflush(stdout);
        return p_embed_hc && p_bf16_nax && p_bf16_nax_32 && p_bf16_nax_bn32 && p_mxfp8_nax_sk && p_woa_nax_sk && p_splitk_reduce
            && p_mxfp8_nax_sk_bm64 && p_woa_nax_sk_bm64 && p_moe_build_bkt8 && ok_r7_moe
            && p_comp_stash_batched_r8 && p_comp_carry_batched_r8
            && p_csa2_flash_r9_fp4 && p_moe_scatter_r9 && p_mxfp8_nax_sk_bm64_r9 && p_woa_nax_sk_bm64_r9
            && p_q4_nax_bm64_r9 && p_moe_grp2bkt_r9 && p_moe_gath_hot_r9 && p_moe_w2_scat_r9[0] && p_moe_w2_scat_r9[1]
            && p_hc_post_mix_r10 && p_mxfp8_nax_r10_bm64 && p_woa_nax_r10_bm64 && p_shared_w13_nax_r10_bm64
            && p_moe_grp3way_r10 && p_moe_w13_hot16_r10 && p_moe_w2_hot16_r10 && p_moe_w13_hot64_r10 && p_moe_w2_hot64_r10
            && p_q4_nax_r10_4kb && p_dspark_kv_app_ragged_r10 && p_dspark_attn_ragged_r10
            && p_conf_head_batch_r10 && p_qkv_prep_ragged_r10
            && p_scatter_mm_hc && p_eng_gate_vl && p_moe_gate_sc_vl && p_moe_gate_tk_raw_vl
            && p_bf16_to_half && p_mxfp8_nax_h && p_woa_nax_h && p_mxfp8_nax_64 && p_woa_nax_64
            && p_csa2_flash_nax_h64 && p_csa2_flash_r6_pipe
            && p_moe_gather_h_r6 && p_moe_combine_sorted_r6 && p_deq_idx_k && p_idx_score_nax_direct
            && p_moe_w13_bk128_16 && p_moe_w13_bk128_32 && p_moe_w13_bk128_64 && p_moe_w13_bk128_128
            && p_moe_w2_bk128_16 && p_moe_w2_bk128_32 && p_moe_w2_bk128_64 && p_moe_w2_bk128_128
            && p_mxfp8_nax_bk128 && p_woa_nax_bk128_quant && p_shared_w13_nax_bk128
            && p_hc_mixes_part_b4 && p_hc_mix_nax_fused && p_moe_gate_sc_batched && p_mk_step_batch && p_mk_argmax_batch
            && p_moe_w13_b1 && p_moe_w2_b1 && p_moe_bn128_16 && p_moe_bn128_32 && p_moe_bn128_64 && p_moe_bn128_128
            && p_mxfp8_nax_db && p_woa_nax_db && p_deq_kv_win && p_deq_kv_comp && p_moe_combine_sorted
            && p_csa2_flash_nax && p_csa2_dec_1pass && p_csa2_direct && p_idx_score_nax && p_lg_argmax_part && p_lg_filter_cands;
    }

    void alloc_slot_from_arena(int slot, ergo::MetalArena& arena, int w_cap = WIN_CAP, int m_seq = MAX_SEQ, int max_vr = 128) {
        auto& sl = slots[slot];
        sl.win_cap = w_cap;
        sl.max_seq = m_seq;
        sl.max_verify_r = max_vr;
        for (int l = 0; l < N_LAYERS; ++l) {
            sl.kv_win[l] = arena.alloc((size_t)w_cap * 528u);
        }
        for (int k = 0; k < KV_SRC_COUNT; ++k) {
            int r = COMPRESS_RATIOS[KV_SRC_LAYERS[k]];
            size_t cap = (size_t)(m_seq / r);
            sl.kv_comp[k] = arena.alloc(cap * 288u);
            sl.idx_k[k]   = arena.alloc(cap * 68u);
        }
        uint32_t v_rows = (uint32_t)(max_vr + 4);
        for (int k = 0; k < 3; ++k) {
            sl.comp_carry_kv[k]  = arena.alloc(512u * 4u);
            sl.comp_carry_g[k]   = arena.alloc(512u * 4u);
            sl.verify_comp_kv[k] = arena.alloc((size_t)v_rows * 512u * 4u);
            sl.verify_comp_g[k]  = arena.alloc((size_t)v_rows * 512u * 4u);
        }
        for (int m = 0; m < N_MTP_LAYERS; ++m) {
            sl.dspark_kv[m] = arena.alloc(128u * 512u * 2u);
        }
        sl.allocated = true;
    }

    void ensure_slot_allocated(int slot) {
        if (slot < 0 || slot >= MAX_SLOTS || slots[slot].allocated) return;
        if (!kv_arena_) {
            // Move 37 R10 Elastic 3-Tier Lazy KV Arena:
            // Tier 1 (slots 4..15): 16K ctx (~57 MiB/slot) | Tier 2 (slots 16..63): 4K ctx (~14.6 MiB/slot)
            // -> 60 lazy slots total ~1.39 GiB at full c64 (+0.00 GiB cold RSS!)
            kv_arena_ = std::make_unique<ergo::MetalArena>(ctx, 256ull << 20, 512ull << 20, false, false);
        }
        if (slot < TIER1_END) {
            alloc_slot_from_arena(slot, *kv_arena_, WIN_CAP_LAZY, MAX_SEQ_LAZY, 12);
        } else {
            alloc_slot_from_arena(slot, *kv_arena_, WIN_CAP_TIER2, MAX_SEQ_TIER2, 12);
        }
        mm_residency_commit(ctx);
    }

    void reset_slot(int slot) {
        ensure_slot_allocated(slot);
        auto& sl = slots[slot];
        sl.pos = 0;
        for (int k = 0; k < KV_SRC_COUNT; ++k) sl.comp_len[k] = 0;
        sl.engram_hist[0] = sl.engram_hist[1] = sl.engram_hist[2] = -1;
        sl.has_verify_stash = false;
        sl.dspark_offset = 0;
    }

    // Compute optimal Split-K factor for 9 <= M <= 32 MXFP8 NAX (saturates all 80 M5 Ultra cores!)
    static inline uint32_t mxfp8_sk_factor(uint32_t M, uint32_t N, uint32_t K) {
        if (M <= 8u || M > 32u || N < 64u || (K % 128u != 0u) || (K / 128u < 4u)) return 1u;
        uint32_t sk = (N <= 512u) ? 8u : ((N <= 2304u) ? 4u : ((N <= 5120u) ? 2u : 1u));
        while (sk > 1u && (K / 128u) < sk) sk >>= 1u;
        return sk;
    }

    void enc_splitk_reduce(int sk_slot, uint64_t y_addr, uint32_t total_elems, uint32_t sk, uint32_t quant_fp8 = 0u) {
        mm_enc_set_pipeline(ctx, p_splitk_reduce);
        SplitKReduceParams rp{total_elems, sk, quant_fp8};
        mm_argtable_set_addr(at, 0, sk_part_buf[sk_slot].gpu_addr);
        mm_argtable_set_addr(at, 1, y_addr);
        mm_argtable_set_addr(at, 2, mm_push_constants(ctx, &rp, sizeof(rp)));
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, (total_elems + 255u) / 256u, 1, 1, 256, 1, 1);
    }

    void enc_bf16_to_half(uint64_t x_addr, uint64_t y_addr, uint32_t total_elems) {
        mm_enc_set_pipeline(ctx, p_bf16_to_half);
        QuantActParams qp{total_elems};
        mm_argtable_set_addr(at, 0, x_addr);
        mm_argtable_set_addr(at, 1, y_addr);
        mm_argtable_set_addr(at, 2, mm_push_constants(ctx, &qp, sizeof(qp)));
        mm_enc_set_argtable(ctx, at);
        uint32_t n4 = (total_elems + 3u) / 4u;
        mm_enc_dispatch_tg(ctx, (n4 + 255u) / 256u, 1, 1, 256, 1, 1);
    }

    // Launch-only helper: if Split-K applies, writes partial into sk_part_buf[sk_slot] & sets out_sk > 1 (caller reduces after barrier!)
    void enc_mxfp8_launch(uint64_t x_addr, const MxProj& proj, uint64_t y_addr, uint32_t M, uint32_t N, uint32_t K,
                          int sk_slot, uint32_t& out_sk, bool x_is_half = false) {
        out_sk = x_is_half ? 1u : mxfp8_sk_factor(M, N, K);
        if (out_sk > 1u) {
            mm_enc_set_pipeline(ctx, p_mxfp8_nax_sk);
            SplitKNaxParams p{M, N, K, out_sk};
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, proj.w.gpu_addr);
            mm_argtable_set_addr(at, 2, proj.s.gpu_addr);
            mm_argtable_set_addr(at, 3, sk_part_buf[sk_slot].gpu_addr);
            mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (N + 31u) / 32u, out_sk, 1, 128, 1, 1);
            return;
        }
        if (!x_is_half && (M <= 8u || N < 64u || (K % 64u != 0u))) {
            for (uint32_t m0 = 0; m0 < M; m0 += 8u) {
                uint32_t B = std::min(8u, M - m0);
                mm_enc_set_pipeline(ctx, p_mxfp8_gemv[B - 1u]);
                MxFP8GemvParams p{B, N, K, m0, M};
                mm_argtable_set_addr(at, 0, x_addr);
                mm_argtable_set_addr(at, 1, proj.w.gpu_addr);
                mm_argtable_set_addr(at, 2, proj.s.gpu_addr);
                mm_argtable_set_addr(at, 3, y_addr);
                mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (N + 7u) / 8u, 1, 1, 128, 1, 1);
            }
        } else if (!x_is_half && M <= 32u) {
            mm_enc_set_pipeline(ctx, p_mxfp8_nax_32);
            NaxGemmParams p{M, N, K};
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, proj.w.gpu_addr);
            mm_argtable_set_addr(at, 2, proj.s.gpu_addr);
            mm_argtable_set_addr(at, 3, y_addr);
            mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (N + 31u) / 32u, (M + 31u) / 32u, 1, 128, 1, 1);
        } else if (!x_is_half && M <= 128u) {
            // Move 37 R7/R9: 8 KiB 4-TG/core BM=64 BN=32 Split-K NAX extended to M=33..128 (-22% on c32!)
            uint32_t sk = 1u;
            if ((K % 128u == 0u) && (K / 128u >= 4u)) {
                sk = (N <= 512u) ? 4u : ((N <= 2304u) ? 2u : 1u);
                while (sk > 1u && (K / 128u) < sk) sk >>= 1u;
                out_sk = sk;
                mm_enc_set_pipeline(ctx, p_mxfp8_nax_sk_bm64_r9);
                SplitKNaxParams p{M, N, K, sk};
                mm_argtable_set_addr(at, 0, x_addr);
                mm_argtable_set_addr(at, 1, proj.w.gpu_addr);
                mm_argtable_set_addr(at, 2, proj.s.gpu_addr);
                mm_argtable_set_addr(at, 3, (sk > 1u) ? sk_part_buf[sk_slot].gpu_addr : y_addr);
                mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (N + 31u) / 32u, sk, (M + 63u) / 64u, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx, p_mxfp8_nax_64);
                NaxGemmParams p{M, N, K};
                mm_argtable_set_addr(at, 0, x_addr);
                mm_argtable_set_addr(at, 1, proj.w.gpu_addr);
                mm_argtable_set_addr(at, 2, proj.s.gpu_addr);
                mm_argtable_set_addr(at, 3, y_addr);
                mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (N + 63u) / 64u, (M + 63u) / 64u, 1, 128, 1, 1);
            }
        } else if (!x_is_half && M > 128u && (M <= 256u || (M <= 4096u && N <= 2304u)) && (K % 64u == 0u)) {
            // Move 37 R10: 9.000 KiB 3-TG/core Zero-smOut 4-SG BM=64 BN=64 BK=64 Explicit-NAX
            // (-33.3% @ M=192, -22.7% @ M=256, -13.4% on wq_a+wkv @ 4K; 0.000000 BIT-EXACT!)
            mm_enc_set_pipeline(ctx, p_mxfp8_nax_r10_bm64);
            NaxGemmParams p{M, N, K};
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, proj.w.gpu_addr);
            mm_argtable_set_addr(at, 2, proj.s.gpu_addr);
            mm_argtable_set_addr(at, 3, y_addr);
            mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (N + 63u) / 64u, (M + 63u) / 64u, 1, 128, 1, 1);
        } else {
            MMPipeline* pso = x_is_half ? p_mxfp8_nax_h : ((K % 128u == 0u) ? p_mxfp8_nax_bk128 : p_mxfp8_nax);
            mm_enc_set_pipeline(ctx, pso);
            NaxGemmParams p{M, N, K};
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, proj.w.gpu_addr);
            mm_argtable_set_addr(at, 2, proj.s.gpu_addr);
            mm_argtable_set_addr(at, 3, y_addr);
            mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (N + 63u) / 64u, (M + 127u) / 128u, 1, 128, 1, 1);
        }
    }

    // Dispatch helper: MXFP8 projection (GEMV M<=8, Split-K BM32 9..32, BM64 33..64, Direct BF16 NAX BM128 M>64!)
    void enc_mxfp8(uint64_t x_addr, const MxProj& proj, uint64_t y_addr, uint32_t M, uint32_t N, uint32_t K, int sk_slot = 0) {
        uint32_t sk = 1u;
        enc_mxfp8_launch(x_addr, proj, y_addr, M, N, K, sk_slot, sk, false);
        if (sk > 1u) {
            mm_enc_barrier(ctx);
            enc_splitk_reduce(sk_slot, y_addr, M * N, sk, 0u);
        }
    }

    // Parallel pair of MXFP8 projections sharing input x (zero conversion overhead, 1 shared barrier!)
    void enc_mxfp8_pair(uint64_t x_addr,
                        const MxProj& p0, uint64_t y0, uint32_t N0,
                        const MxProj& p1, uint64_t y1, uint32_t N1,
                        uint32_t M, uint32_t K) {
        uint32_t sk0 = 1u, sk1 = 1u;
        enc_mxfp8_launch(x_addr, p0, y0, M, N0, K, 0, sk0, false);
        enc_mxfp8_launch(x_addr, p1, y1, M, N1, K, 1, sk1, false);
        if (sk0 > 1u || sk1 > 1u) {
            mm_enc_barrier(ctx);
            if (sk0 > 1u) enc_splitk_reduce(0, y0, M * N0, sk0, 0u);
            if (sk1 > 1u) enc_splitk_reduce(1, y1, M * N1, sk1, 0u);
        }
    }

    // Grouped wo_a + act_quant_fp8_g32: GEMV M<=8, Split-K=2 NAX 9..32, BM64 NAX 33..64, Direct BF16 NAX M>64!
    void enc_woa_quant(uint64_t x_addr, const MxProj& wo_a_mx, uint64_t y_q_addr, uint32_t M) {
        if (M <= 8u) {
            mm_enc_set_pipeline(ctx, p_woa_gemv[M - 1u]);
            MxFP8GemvParams p{M, O_TOTAL, O_GROUP_IN, 0u, M};
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, wo_a_mx.w.gpu_addr);
            mm_argtable_set_addr(at, 2, wo_a_mx.s.gpu_addr);
            mm_argtable_set_addr(at, 3, y_q_addr);
            mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, O_TOTAL / 32u, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        } else if (M <= 32u) {
            uint32_t sk = 2u;
            mm_enc_set_pipeline(ctx, p_woa_nax_sk);
            SplitKNaxParams p{M, O_LORA_RANK, O_GROUP_IN, sk};
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, wo_a_mx.w.gpu_addr);
            mm_argtable_set_addr(at, 2, wo_a_mx.s.gpu_addr);
            mm_argtable_set_addr(at, 3, sk_part_buf[0].gpu_addr);
            mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, O_LORA_RANK / 32u, sk, O_GROUPS, 128, 1, 1);
            mm_enc_barrier(ctx);
            enc_splitk_reduce(0, y_q_addr, M * O_TOTAL, sk, 1u); // fuses exact act_quant_fp8_g32!
            mm_enc_barrier(ctx);
        } else if (M <= 128u) {
            uint32_t sk = 2u;
            uint32_t m_blks = (M + 63u) / 64u;
            mm_enc_set_pipeline(ctx, p_woa_nax_sk_bm64_r9);
            SplitKNaxParams p{M, O_LORA_RANK, O_GROUP_IN, sk};
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, wo_a_mx.w.gpu_addr);
            mm_argtable_set_addr(at, 2, wo_a_mx.s.gpu_addr);
            mm_argtable_set_addr(at, 3, sk_part_buf[0].gpu_addr);
            mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, O_LORA_RANK / 32u, sk * m_blks, O_GROUPS, 128, 1, 1);
            mm_enc_barrier(ctx);
            enc_splitk_reduce(0, y_q_addr, M * O_TOTAL, sk, 1u); // fuses exact act_quant_fp8_g32!
            mm_enc_barrier(ctx);
        } else if (M <= 256u) {
            // Move 37 R10: 9.000 KiB 3-TG/core Zero-smOut 4-SG BM=64 grouped wo_a + in-register FP8 quant!
            mm_enc_set_pipeline(ctx, p_woa_nax_r10_bm64);
            NaxGemmParams p{M, O_LORA_RANK, O_GROUP_IN};
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, wo_a_mx.w.gpu_addr);
            mm_argtable_set_addr(at, 2, wo_a_mx.s.gpu_addr);
            mm_argtable_set_addr(at, 3, y_q_addr);
            mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, O_LORA_RANK / 64u, (M + 63u) / 64u, O_GROUPS, 128, 1, 1);
            mm_enc_barrier(ctx);
        } else {
            mm_enc_set_pipeline(ctx, p_woa_nax_bk128_quant);
            NaxGemmParams p{M, O_LORA_RANK, O_GROUP_IN};
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, wo_a_mx.w.gpu_addr);
            mm_argtable_set_addr(at, 2, wo_a_mx.s.gpu_addr);
            mm_argtable_set_addr(at, 3, y_q_addr);
            mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, O_LORA_RANK / 64u, (M + 127u) / 128u, O_GROUPS, 128, 1, 1);
            mm_enc_barrier(ctx);
        }
    }

    // Dispatch helper: BF16 projection (1-row/SG zero-spill GEMV for M<=8, BN32 NAX for N<=32, BM32 NAX for 9..32, BM64 NAX for M>32!)
    void enc_bf16(uint64_t x_addr, uint64_t w_addr, uint64_t y_addr, uint32_t M, uint32_t N, uint32_t K,
                  uint32_t out_f32, float scale = 1.0f) {
        if (M > 8u && N <= 32u && (K % 64u == 0u)) {
            // Direct-device NAX BN=32 (11.2x faster on idx_weights_proj N=32, kills 4,224 serial GEMV dispatches!)
            mm_enc_set_pipeline(ctx, p_bf16_nax_bn32);
            BF16NaxParams p{M, N, K, out_f32, scale};
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, w_addr);
            mm_argtable_set_addr(at, 2, y_addr);
            mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1u, (M + 63u) / 64u, 1, 128, 1, 1);
            return;
        }
        if (M <= 8u || N < 64u || (K % 64u != 0u)) {
            bool use_1r = (N >= 512u);
            for (uint32_t m0 = 0; m0 < M; m0 += 8u) {
                uint32_t B = std::min(8u, M - m0);
                mm_enc_set_pipeline(ctx, use_1r ? p_bf16_gemv_1r[B - 1u] : p_bf16_gemv[B - 1u]);
                BF16GemvParams p{B, N, K, m0, out_f32, scale};
                mm_argtable_set_addr(at, 0, x_addr);
                mm_argtable_set_addr(at, 1, w_addr);
                mm_argtable_set_addr(at, 2, y_addr);
                mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (N + 7u) / 8u, 1, 1, use_1r ? 256u : 128u, 1, 1);
            }
        } else if (M <= 32u) {
            mm_enc_set_pipeline(ctx, p_bf16_nax_32);
            BF16NaxParams p{M, N, K, out_f32, scale};
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, w_addr);
            mm_argtable_set_addr(at, 2, y_addr);
            mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (N + 63u) / 64u, (M + 31u) / 32u, 1, 128, 1, 1);
        } else {
            mm_enc_set_pipeline(ctx, p_bf16_nax);
            BF16NaxParams p{M, N, K, out_f32, scale};
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, w_addr);
            mm_argtable_set_addr(at, 2, y_addr);
            mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (N + 63u) / 64u, (M + 63u) / 64u, 1, 128, 1, 1);
        }
    }

    void enc_hc_mixes_part(uint64_t h_addr, const ergo::Slice& fn, uint32_t M) {
        HCMixParams p{M, HC_MULT * H_DIM, NORM_EPS, HC_EPS};
        if (M > 1u) {
            mm_enc_set_pipeline(ctx, p_hc_mixes_part_b4);
            mm_argtable_set_addr(at, 0, h_addr);
            mm_argtable_set_addr(at, 1, fn.gpu_addr);
            mm_argtable_set_addr(at, 2, hc_part_buf.gpu_addr);
            mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 64u, (M + 3u) / 4u, 1, 256, 1, 1);
        } else {
            mm_enc_set_pipeline(ctx, p_hc_mixes_part);
            mm_argtable_set_addr(at, 0, h_addr);
            mm_argtable_set_addr(at, 1, fn.gpu_addr);
            mm_argtable_set_addr(at, 2, hc_part_buf.gpu_addr);
            mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 64u, 1u, 1, 256, 1, 1);
        }
    }

    void enc_hc_mixes_finish(const ergo::Slice& scale, const ergo::Slice& base,
                             uint64_t out_pre, uint64_t out_post, uint64_t out_comb, uint32_t M) {
        HCMixParams p{M, HC_MULT * H_DIM, NORM_EPS, HC_EPS};
        mm_enc_set_pipeline(ctx, p_hc_mixes_fin);
        mm_argtable_set_addr(at, 0, hc_part_buf.gpu_addr);
        mm_argtable_set_addr(at, 1, scale.gpu_addr);
        mm_argtable_set_addr(at, 2, base.gpu_addr);
        mm_argtable_set_addr(at, 3, out_pre);
        mm_argtable_set_addr(at, 4, out_post);
        mm_argtable_set_addr(at, 5, out_comb);
        mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &p, sizeof(p)));
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, M, 1, 1, 32, 1, 1);
    }

    void enc_hc_mixes_nax_fused(uint64_t h_addr, const ergo::Slice& fn, const ergo::Slice& scale, const ergo::Slice& base,
                                uint64_t out_pre, uint64_t out_post, uint64_t out_comb, uint32_t M) {
        HCMixParams p{M, HC_MULT * H_DIM, NORM_EPS, HC_EPS};
        mm_enc_set_pipeline(ctx, p_hc_mix_nax_fused);
        mm_argtable_set_addr(at, 0, h_addr);
        mm_argtable_set_addr(at, 1, fn.gpu_addr);
        mm_argtable_set_addr(at, 2, scale.gpu_addr);
        mm_argtable_set_addr(at, 3, base.gpu_addr);
        mm_argtable_set_addr(at, 4, out_pre);
        mm_argtable_set_addr(at, 5, out_post);
        mm_argtable_set_addr(at, 6, out_comb);
        mm_argtable_set_addr(at, 7, mm_push_constants(ctx, &p, sizeof(p)));
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, (M + 15u) / 16u, 1, 1, 512, 1, 1);
    }

    // Move 37 R10: 6.0 KiB Single-Pass NAX Fused mHC Expand+Mix (-16.4% mHC & -40 barriers/chunk!)
    void enc_hc_post_mix_r10(uint64_t sub_addr, uint64_t h_in_addr, uint64_t post_in_addr, uint64_t comb_in_addr,
                             uint64_t h_out_addr, const ergo::Slice& next_fn, const ergo::Slice& next_scale,
                             const ergo::Slice& next_base, uint64_t out_pre, uint64_t out_post, uint64_t out_comb,
                             uint32_t M) {
        HCPostMixR10Params p{M, H_DIM, NORM_EPS, HC_EPS};
        mm_enc_set_pipeline(ctx, p_hc_post_mix_r10);
        mm_argtable_set_addr(at, 0, sub_addr);
        mm_argtable_set_addr(at, 1, h_in_addr);
        mm_argtable_set_addr(at, 2, post_in_addr);
        mm_argtable_set_addr(at, 3, comb_in_addr);
        mm_argtable_set_addr(at, 4, h_out_addr);
        mm_argtable_set_addr(at, 5, next_fn.gpu_addr);
        mm_argtable_set_addr(at, 6, next_scale.gpu_addr);
        mm_argtable_set_addr(at, 7, next_base.gpu_addr);
        mm_argtable_set_addr(at, 8, out_pre);
        mm_argtable_set_addr(at, 9, out_post);
        mm_argtable_set_addr(at, 10, out_comb);
        mm_argtable_set_addr(at, 11, mm_push_constants(ctx, &p, sizeof(p)));
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, (M + 15u) / 16u, 1, 1, 128, 1, 1);
    }

    void enc_hc_mixes(uint64_t h_addr, const ergo::Slice& fn, const ergo::Slice& scale, const ergo::Slice& base,
                      uint64_t out_pre, uint64_t out_post, uint64_t out_comb, uint32_t M) {
        if (M >= 128u) {
            enc_hc_mixes_nax_fused(h_addr, fn, scale, base, out_pre, out_post, out_comb, M);
            return;
        }
        enc_hc_mixes_part(h_addr, fn, M);
        mm_enc_barrier(ctx);
        enc_hc_mixes_finish(scale, base, out_pre, out_post, out_comb, M);
    }

    void enc_moe_gate_scores_only(uint64_t x_addr, const ergo::Slice& gate_w, const ergo::Slice& gate_bias,
                                  uint32_t M, uint32_t n_experts, uint32_t topk) {
        MoEGateParams p{M, H_DIM, n_experts, topk, ROUTE_SCALE};
        if (M >= 2u && M <= 8u) {
            mm_enc_set_pipeline(ctx, p_moe_gate_sc_batched);
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, gate_w.gpu_addr);
            mm_argtable_set_addr(at, 2, gate_bias.gpu_addr);
            mm_argtable_set_addr(at, 3, gate_scores_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, gate_biased_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, n_experts / 8u, 1u, 1, 256, 1, 1);
        } else {
            mm_enc_set_pipeline(ctx, p_moe_gate_sc);
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, gate_w.gpu_addr);
            mm_argtable_set_addr(at, 2, gate_bias.gpu_addr);
            mm_argtable_set_addr(at, 3, gate_scores_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, gate_biased_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, n_experts / 8u, M, 1, 256, 1, 1);
        }
    }

    void enc_moe_gate_topk_group(uint32_t M, uint32_t n_experts, uint32_t topk) {
        MoEGroupParams p{M, topk, n_experts, MOE_INTER / 32u, H_DIM / 8u, ROUTE_SCALE};
        mm_enc_set_pipeline(ctx, p_moe_gate_tk_grp);
        mm_argtable_set_addr(at, 0, gate_scores_buf.gpu_addr);
        mm_argtable_set_addr(at, 1, gate_biased_buf.gpu_addr);
        mm_argtable_set_addr(at, 2, topk_ids_buf.gpu_addr);
        mm_argtable_set_addr(at, 3, topk_w_buf.gpu_addr);
        mm_argtable_set_addr(at, 4, n_uniq_buf.gpu_addr);
        mm_argtable_set_addr(at, 5, uniq_exp_buf.gpu_addr);
        mm_argtable_set_addr(at, 6, uniq_start_buf.gpu_addr);
        mm_argtable_set_addr(at, 7, uniq_cnt_buf.gpu_addr);
        mm_argtable_set_addr(at, 8, pair_tok_buf.gpu_addr);
        mm_argtable_set_addr(at, 9, pair_slot_buf.gpu_addr);
        mm_argtable_set_addr(at, 10, indirect_w13_buf.gpu_addr);
        mm_argtable_set_addr(at, 11, indirect_w2_buf.gpu_addr);
        mm_argtable_set_addr(at, 12, mm_push_constants(ctx, &p, sizeof(p)));
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
    }

    // Move 37 R9: 2-Bucket Concurrent Wave MoE for M=48..128 (cnt<=4 coalesced GEMV + cnt>=5 BM=16/32 NAX!)
    // Prerequisite: topk_ids_buf & topk_w_buf + shared_inter_buf (SwiGLU+quant) are ready after barrier!
    void enc_moe_2bkt_wave_r9(uint32_t M_tot, uint32_t n_experts, uint32_t topk,
                              const MxProj& shared_w2, const MxProj& experts_w1,
                              const MxProj& experts_w3, const MxProj& experts_w2,
                              bool run_shared_swiglu) {
        {
            mm_enc_set_pipeline(ctx, p_moe_grp2bkt_r9);
            MoE2BktR9Params gp{M_tot, topk, n_experts, MOE_INTER / 32u, H_DIM / 8u, MOE_INTER / 32u, H_DIM / 64u, 5u};
            mm_argtable_set_addr(at, 0, topk_ids_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, n_uniq_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, uniq_exp_buf.gpu_addr);
            mm_argtable_set_addr(at, 3, uniq_start_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, uniq_cnt_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, pair_tok_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, pair_slot_buf.gpu_addr);
            mm_argtable_set_addr(at, 7, indirect_w13_buf.gpu_addr);
            mm_argtable_set_addr(at, 8, indirect_w2_buf.gpu_addr);
            mm_argtable_set_addr(at, 9, mm_push_constants(ctx, &gp, sizeof(gp)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
        }
        if (run_shared_swiglu) {
            mm_enc_set_pipeline(ctx, p_swiglu_pre);
            SwiGLUPrefillParams sp{M_tot, MOE_INTER, 0u, SWIGLU_LIMIT};
            mm_argtable_set_addr(at, 0, shared_inter_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, shared_up_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, topk_w_buf.gpu_addr);
            mm_argtable_set_addr(at, 3, shared_inter_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &sp, sizeof(sp)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (M_tot * MOE_INTER + 255u) / 256u, 1, 1, 256, 1, 1);
        }
        mm_enc_barrier(ctx);

        // Overlap hot-bucket FP16 gather with shared_w2 launch!
        uint32_t sw2_sk = 1u;
        enc_mxfp8_launch(shared_inter_buf.gpu_addr, shared_w2, shared_out_buf.gpu_addr, M_tot, H_DIM, MOE_INTER, 0, sw2_sk);
        {
            uint32_t K_dim = H_DIM;
            mm_enc_set_pipeline(ctx, p_moe_gath_hot_r9);
            mm_argtable_set_addr(at, 0, x_q_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, pair_tok_buf.gpu_addr + 1024u * 4u);
            mm_argtable_set_addr(at, 2, n_uniq_buf.gpu_addr + 3u * 4u);
            mm_argtable_set_addr(at, 3, moe_x_sorted_h.gpu_addr);
            mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &K_dim, sizeof(K_dim)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg_indirect(ctx, indirect_w13_buf.gpu_addr + 48u, 256, 1, 1);
        }
        mm_enc_barrier(ctx);

        if (sw2_sk > 1u) {
            enc_splitk_reduce(0, shared_out_buf.gpu_addr, M_tot * H_DIM, sw2_sk, 0u);
        }
        const uint64_t hot_inter_addr = moe_inter_buf.gpu_addr + 1024ull * MOE_INTER * 2u;

        // Concurrent W13 wave: sm (cnt<=4 coalesced) + hot16 (BM=16 NAX) + hot32 (BM=32 NAX)!
        {
            mm_enc_set_pipeline(ctx, p_moe_w13_c);
            MoEMxFP4Params p{M_tot, topk, MOE_INTER, H_DIM, SWIGLU_LIMIT};
            mm_argtable_set_addr(at, 0, x_q_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, experts_w1.w.gpu_addr);
            mm_argtable_set_addr(at, 2, experts_w1.s.gpu_addr);
            mm_argtable_set_addr(at, 3, experts_w3.w.gpu_addr);
            mm_argtable_set_addr(at, 4, experts_w3.s.gpu_addr);
            mm_argtable_set_addr(at, 5, topk_w_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, n_uniq_buf.gpu_addr);
            mm_argtable_set_addr(at, 7, uniq_exp_buf.gpu_addr);
            mm_argtable_set_addr(at, 8, uniq_start_buf.gpu_addr);
            mm_argtable_set_addr(at, 9, uniq_cnt_buf.gpu_addr);
            mm_argtable_set_addr(at, 10, pair_tok_buf.gpu_addr);
            mm_argtable_set_addr(at, 11, pair_slot_buf.gpu_addr);
            mm_argtable_set_addr(at, 12, moe_inter_buf.gpu_addr);
            mm_argtable_set_addr(at, 13, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg_indirect(ctx, indirect_w13_buf.gpu_addr, 256, 1, 1);
        }
        {
            MoeW13Bk128Params p13{MOE_INTER, H_DIM, SWIGLU_LIMIT, 0u};
            uint64_t p13_addr = mm_push_constants(ctx, &p13, sizeof(p13));
            for (int hb = 0; hb < 2; ++hb) {
                uint32_t sl_off = (hb == 0) ? 512u : 1024u;
                mm_enc_set_pipeline(ctx, p_moe_w13_r7[hb]);
                mm_argtable_set_addr(at, 0, moe_x_sorted_h.gpu_addr);
                mm_argtable_set_addr(at, 1, experts_w1.w.gpu_addr);
                mm_argtable_set_addr(at, 2, experts_w1.s.gpu_addr);
                mm_argtable_set_addr(at, 3, experts_w3.w.gpu_addr);
                mm_argtable_set_addr(at, 4, experts_w3.s.gpu_addr);
                mm_argtable_set_addr(at, 5, topk_w_buf.gpu_addr);
                mm_argtable_set_addr(at, 6, uniq_exp_buf.gpu_addr   + (size_t)sl_off * 4u);
                mm_argtable_set_addr(at, 7, uniq_start_buf.gpu_addr + (size_t)sl_off * 4u);
                mm_argtable_set_addr(at, 8, uniq_cnt_buf.gpu_addr   + (size_t)sl_off * 4u);
                mm_argtable_set_addr(at, 9, pair_slot_buf.gpu_addr + 1024u * 4u);
                mm_argtable_set_addr(at, 10, hot_inter_addr);
                mm_argtable_set_addr(at, 11, n_uniq_buf.gpu_addr + (size_t)(hb + 1) * 4u);
                mm_argtable_set_addr(at, 12, p13_addr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, indirect_w13_buf.gpu_addr + (size_t)(hb + 1) * 16u, 128u, 1, 1);
            }
        }
        mm_enc_barrier(ctx);

        // Concurrent W2 wave: sm (cnt<=4 coalesced) + hot16 (BM=16 scatter NAX) + hot32 (BM=32 scatter NAX)!
        {
            mm_enc_set_pipeline(ctx, p_moe_w2_c);
            MoEMxFP4Params p{M_tot, topk, H_DIM, MOE_INTER, 0.0f};
            mm_argtable_set_addr(at, 0, moe_inter_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, experts_w2.w.gpu_addr);
            mm_argtable_set_addr(at, 2, experts_w2.s.gpu_addr);
            mm_argtable_set_addr(at, 3, n_uniq_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, uniq_exp_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, uniq_start_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, uniq_cnt_buf.gpu_addr);
            mm_argtable_set_addr(at, 7, pair_tok_buf.gpu_addr);
            mm_argtable_set_addr(at, 8, pair_slot_buf.gpu_addr);
            mm_argtable_set_addr(at, 9, moe_routed_buf.gpu_addr);
            mm_argtable_set_addr(at, 10, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg_indirect(ctx, indirect_w2_buf.gpu_addr, 128, 1, 1);
        }
        {
            MoeW13Bk128Params p2{H_DIM, MOE_INTER, 0.0f, 0u};
            uint64_t p2_addr = mm_push_constants(ctx, &p2, sizeof(p2));
            for (int hb = 0; hb < 2; ++hb) {
                uint32_t sl_off = (hb == 0) ? 512u : 1024u;
                mm_enc_set_pipeline(ctx, p_moe_w2_scat_r9[hb]);
                mm_argtable_set_addr(at, 0, hot_inter_addr);
                mm_argtable_set_addr(at, 1, experts_w2.w.gpu_addr);
                mm_argtable_set_addr(at, 2, experts_w2.s.gpu_addr);
                mm_argtable_set_addr(at, 3, uniq_exp_buf.gpu_addr   + (size_t)sl_off * 4u);
                mm_argtable_set_addr(at, 4, uniq_start_buf.gpu_addr + (size_t)sl_off * 4u);
                mm_argtable_set_addr(at, 5, uniq_cnt_buf.gpu_addr   + (size_t)sl_off * 4u);
                mm_argtable_set_addr(at, 6, pair_slot_buf.gpu_addr + 1024u * 4u);
                mm_argtable_set_addr(at, 7, moe_routed_buf.gpu_addr);
                mm_argtable_set_addr(at, 8, n_uniq_buf.gpu_addr + (size_t)(hb + 1) * 4u);
                mm_argtable_set_addr(at, 9, p2_addr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, indirect_w2_buf.gpu_addr + (size_t)(hb + 1) * 16u, 128u, 1, 1);
            }
        }
        mm_enc_barrier(ctx);
    }

    // Move 37 R10: 3-Way Concurrent Wave MoE for M=48..256 (ZERO moe_gather_hot!)
    // - sm (cnt <= 4): coalesced MXFP4 GEMV
    // - hot16 (5 <= cnt <= 16): 8.625 KiB 3-TG Zero-smA Direct-Gather Split-K BM=16 NAX
    // - hot64 (cnt >= 17): 9.0 KiB 3-TG Direct-Gather BM=64 NAX
    // Uses 2048 offset for hot pair/inter arrays (safe for M_tot <= 256, 256*6=1536 < 2048!)
    void enc_moe_3way_wave_r10(uint32_t M_tot, uint32_t n_experts, uint32_t topk,
                               const MxProj& shared_w2, const MxProj& experts_w1,
                               const MxProj& experts_w3, const MxProj& experts_w2,
                               bool run_shared_swiglu) {
        {
            mm_enc_set_pipeline(ctx, p_moe_grp3way_r10);
            MoE3WayR10Params gp{M_tot, topk, n_experts, MOE_INTER / 32u, H_DIM / 8u, MOE_INTER / 32u, H_DIM / 64u, 5u};
            mm_argtable_set_addr(at, 0, topk_ids_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, n_uniq_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, uniq_exp_buf.gpu_addr);
            mm_argtable_set_addr(at, 3, uniq_start_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, uniq_cnt_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, pair_tok_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, pair_slot_buf.gpu_addr);
            mm_argtable_set_addr(at, 7, indirect_w13_buf.gpu_addr);
            mm_argtable_set_addr(at, 8, indirect_w2_buf.gpu_addr);
            mm_argtable_set_addr(at, 9, mm_push_constants(ctx, &gp, sizeof(gp)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
        }
        if (run_shared_swiglu) {
            mm_enc_set_pipeline(ctx, p_swiglu_pre);
            SwiGLUPrefillParams sp{M_tot, MOE_INTER, 0u, SWIGLU_LIMIT};
            mm_argtable_set_addr(at, 0, shared_inter_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, shared_up_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, topk_w_buf.gpu_addr);
            mm_argtable_set_addr(at, 3, shared_inter_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &sp, sizeof(sp)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (M_tot * MOE_INTER + 255u) / 256u, 1, 1, 256, 1, 1);
        }
        mm_enc_barrier(ctx);

        // Launch shared_w2 IN PARALLEL with ALL 3 W13 buckets (ZERO gather barrier!)
        uint32_t sw2_sk = 1u;
        enc_mxfp8_launch(shared_inter_buf.gpu_addr, shared_w2, shared_out_buf.gpu_addr, M_tot, H_DIM, MOE_INTER, 0, sw2_sk);

        const uint64_t hot_pair_tok  = pair_tok_buf.gpu_addr  + 2048u * 4u;
        const uint64_t hot_pair_slot = pair_slot_buf.gpu_addr + 2048u * 4u;
        const uint64_t hot_inter_addr = moe_inter_buf.gpu_addr + 2048ull * MOE_INTER * 2u;

        // W13 Wave: sm (cnt<=4) + hot16 (Zero-smA BM16) + hot64 (Direct-Gather BM64)
        {
            mm_enc_set_pipeline(ctx, p_moe_w13_c);
            MoEMxFP4Params p{M_tot, topk, MOE_INTER, H_DIM, SWIGLU_LIMIT};
            mm_argtable_set_addr(at, 0, x_q_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, experts_w1.w.gpu_addr);
            mm_argtable_set_addr(at, 2, experts_w1.s.gpu_addr);
            mm_argtable_set_addr(at, 3, experts_w3.w.gpu_addr);
            mm_argtable_set_addr(at, 4, experts_w3.s.gpu_addr);
            mm_argtable_set_addr(at, 5, topk_w_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, n_uniq_buf.gpu_addr);
            mm_argtable_set_addr(at, 7, uniq_exp_buf.gpu_addr);
            mm_argtable_set_addr(at, 8, uniq_start_buf.gpu_addr);
            mm_argtable_set_addr(at, 9, uniq_cnt_buf.gpu_addr);
            mm_argtable_set_addr(at, 10, pair_tok_buf.gpu_addr);
            mm_argtable_set_addr(at, 11, pair_slot_buf.gpu_addr);
            mm_argtable_set_addr(at, 12, moe_inter_buf.gpu_addr);
            mm_argtable_set_addr(at, 13, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg_indirect(ctx, indirect_w13_buf.gpu_addr, 256, 1, 1);
        }
        {
            MoEHotR10Params p13{MOE_INTER, H_DIM, SWIGLU_LIMIT, 0u};
            uint64_t p13_addr = mm_push_constants(ctx, &p13, sizeof(p13));
            // hot16
            mm_enc_set_pipeline(ctx, p_moe_w13_hot16_r10);
            mm_argtable_set_addr(at, 0, x_q_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, experts_w1.w.gpu_addr);
            mm_argtable_set_addr(at, 2, experts_w1.s.gpu_addr);
            mm_argtable_set_addr(at, 3, experts_w3.w.gpu_addr);
            mm_argtable_set_addr(at, 4, experts_w3.s.gpu_addr);
            mm_argtable_set_addr(at, 5, topk_w_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, uniq_exp_buf.gpu_addr   + 512u * 4u);
            mm_argtable_set_addr(at, 7, uniq_start_buf.gpu_addr + 512u * 4u);
            mm_argtable_set_addr(at, 8, uniq_cnt_buf.gpu_addr   + 512u * 4u);
            mm_argtable_set_addr(at, 9, hot_pair_tok);
            mm_argtable_set_addr(at, 10, hot_pair_slot);
            mm_argtable_set_addr(at, 11, hot_inter_addr);
            mm_argtable_set_addr(at, 12, n_uniq_buf.gpu_addr + 1u * 4u);
            mm_argtable_set_addr(at, 13, p13_addr);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg_indirect(ctx, indirect_w13_buf.gpu_addr + 1u * 16u, 128u, 1, 1);
            // hot64
            mm_enc_set_pipeline(ctx, p_moe_w13_hot64_r10);
            mm_argtable_set_addr(at, 6, uniq_exp_buf.gpu_addr   + 1024u * 4u);
            mm_argtable_set_addr(at, 7, uniq_start_buf.gpu_addr + 1024u * 4u);
            mm_argtable_set_addr(at, 8, uniq_cnt_buf.gpu_addr   + 1024u * 4u);
            mm_argtable_set_addr(at, 12, n_uniq_buf.gpu_addr + 2u * 4u);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg_indirect(ctx, indirect_w13_buf.gpu_addr + 2u * 16u, 128u, 1, 1);
        }
        mm_enc_barrier(ctx);

        if (sw2_sk > 1u) {
            enc_splitk_reduce(0, shared_out_buf.gpu_addr, M_tot * H_DIM, sw2_sk, 0u);
        }

        // W2 Wave: sm + hot16 + hot64
        {
            mm_enc_set_pipeline(ctx, p_moe_w2_c);
            MoEMxFP4Params p{M_tot, topk, H_DIM, MOE_INTER, 0.0f};
            mm_argtable_set_addr(at, 0, moe_inter_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, experts_w2.w.gpu_addr);
            mm_argtable_set_addr(at, 2, experts_w2.s.gpu_addr);
            mm_argtable_set_addr(at, 3, n_uniq_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, uniq_exp_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, uniq_start_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, uniq_cnt_buf.gpu_addr);
            mm_argtable_set_addr(at, 7, pair_tok_buf.gpu_addr);
            mm_argtable_set_addr(at, 8, pair_slot_buf.gpu_addr);
            mm_argtable_set_addr(at, 9, moe_routed_buf.gpu_addr);
            mm_argtable_set_addr(at, 10, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg_indirect(ctx, indirect_w2_buf.gpu_addr, 128, 1, 1);
        }
        {
            MoEHotR10Params p2{H_DIM, MOE_INTER, 0.0f, 0u};
            uint64_t p2_addr = mm_push_constants(ctx, &p2, sizeof(p2));
            // hot16
            mm_enc_set_pipeline(ctx, p_moe_w2_hot16_r10);
            mm_argtable_set_addr(at, 0, hot_inter_addr);
            mm_argtable_set_addr(at, 1, experts_w2.w.gpu_addr);
            mm_argtable_set_addr(at, 2, experts_w2.s.gpu_addr);
            mm_argtable_set_addr(at, 3, uniq_exp_buf.gpu_addr   + 512u * 4u);
            mm_argtable_set_addr(at, 4, uniq_start_buf.gpu_addr + 512u * 4u);
            mm_argtable_set_addr(at, 5, uniq_cnt_buf.gpu_addr   + 512u * 4u);
            mm_argtable_set_addr(at, 6, hot_pair_slot);
            mm_argtable_set_addr(at, 7, moe_routed_buf.gpu_addr);
            mm_argtable_set_addr(at, 8, n_uniq_buf.gpu_addr + 1u * 4u);
            mm_argtable_set_addr(at, 9, p2_addr);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg_indirect(ctx, indirect_w2_buf.gpu_addr + 1u * 16u, 128u, 1, 1);
            // hot64
            mm_enc_set_pipeline(ctx, p_moe_w2_hot64_r10);
            mm_argtable_set_addr(at, 3, uniq_exp_buf.gpu_addr   + 1024u * 4u);
            mm_argtable_set_addr(at, 4, uniq_start_buf.gpu_addr + 1024u * 4u);
            mm_argtable_set_addr(at, 5, uniq_cnt_buf.gpu_addr   + 1024u * 4u);
            mm_argtable_set_addr(at, 8, n_uniq_buf.gpu_addr + 2u * 4u);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg_indirect(ctx, indirect_w2_buf.gpu_addr + 2u * 16u, 128u, 1, 1);
        }
        mm_enc_barrier(ctx);
    }

    void enc_moe_gate_scores_vl(uint64_t x_addr, const ergo::Slice& gate_w,
                                const ergo::Slice& gate_bias, const ergo::Slice& gate_bias_vl,
                                uint64_t image_mask_addr, uint32_t M, uint32_t n_experts, uint32_t topk) {
        MoEGateParams p{M, H_DIM, n_experts, topk, ROUTE_SCALE};
        mm_enc_set_pipeline(ctx, p_moe_gate_sc_vl);
        mm_argtable_set_addr(at, 0, x_addr);
        mm_argtable_set_addr(at, 1, gate_w.gpu_addr);
        mm_argtable_set_addr(at, 2, gate_bias.gpu_addr);
        mm_argtable_set_addr(at, 3, gate_bias_vl.gpu_addr);
        mm_argtable_set_addr(at, 4, image_mask_addr);
        mm_argtable_set_addr(at, 5, gate_scores_buf.gpu_addr);
        mm_argtable_set_addr(at, 6, gate_biased_buf.gpu_addr);
        mm_argtable_set_addr(at, 7, mm_push_constants(ctx, &p, sizeof(p)));
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, n_experts / 8u, M, 1, 256, 1, 1);
    }

    void enc_moe_gate_vl(uint64_t x_addr, const ergo::Slice& gate_w,
                         const ergo::Slice& gate_bias, const ergo::Slice& gate_bias_vl,
                         uint64_t image_mask_addr, uint32_t M, uint32_t n_experts, uint32_t topk) {
        if (M > 8u && n_experts >= 64u) {
            enc_bf16(x_addr, gate_w.gpu_addr, gate_scores_buf.gpu_addr, M, n_experts, H_DIM, 1u, 1.0f);
            mm_enc_barrier(ctx);
            MoEGateParams p{M, H_DIM, n_experts, topk, ROUTE_SCALE};
            mm_enc_set_pipeline(ctx, p_moe_gate_tk_raw_vl);
            mm_argtable_set_addr(at, 0, gate_scores_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, gate_bias.gpu_addr);
            mm_argtable_set_addr(at, 2, gate_bias_vl.gpu_addr);
            mm_argtable_set_addr(at, 3, image_mask_addr);
            mm_argtable_set_addr(at, 4, topk_ids_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, topk_w_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M, 1, 1, 32, 1, 1);
            return;
        }
        enc_moe_gate_scores_vl(x_addr, gate_w, gate_bias, gate_bias_vl, image_mask_addr, M, n_experts, topk);
        mm_enc_barrier(ctx);

        MoEGateParams p{M, H_DIM, n_experts, topk, ROUTE_SCALE};
        mm_enc_set_pipeline(ctx, p_moe_gate_tk);
        mm_argtable_set_addr(at, 0, gate_scores_buf.gpu_addr);
        mm_argtable_set_addr(at, 1, gate_biased_buf.gpu_addr);
        mm_argtable_set_addr(at, 2, topk_ids_buf.gpu_addr);
        mm_argtable_set_addr(at, 3, topk_w_buf.gpu_addr);
        mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, M, 1, 1, 32, 1, 1);
    }

    void enc_moe_gate(uint64_t x_addr, const ergo::Slice& gate_w, const ergo::Slice& gate_bias,
                      uint32_t M, uint32_t n_experts, uint32_t topk) {
        if (M > 8u && n_experts >= 64u) {
            // Fast 100-TFLOPS NAX BF16 GEMM for raw scores -> fused sqrt(softplus)+bias+TopK!
            enc_bf16(x_addr, gate_w.gpu_addr, gate_scores_buf.gpu_addr, M, n_experts, H_DIM, 1u, 1.0f);
            mm_enc_barrier(ctx);
            MoEGateParams p{M, H_DIM, n_experts, topk, ROUTE_SCALE};
            mm_enc_set_pipeline(ctx, p_moe_gate_tk_raw);
            mm_argtable_set_addr(at, 0, gate_scores_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, gate_bias.gpu_addr);
            mm_argtable_set_addr(at, 2, topk_ids_buf.gpu_addr);
            mm_argtable_set_addr(at, 3, topk_w_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M, 1, 1, 32, 1, 1);
            return;
        }
        enc_moe_gate_scores_only(x_addr, gate_w, gate_bias, M, n_experts, topk);
        mm_enc_barrier(ctx);

        MoEGateParams p{M, H_DIM, n_experts, topk, ROUTE_SCALE};
        mm_enc_set_pipeline(ctx, p_moe_gate_tk);
        mm_argtable_set_addr(at, 0, gate_scores_buf.gpu_addr);
        mm_argtable_set_addr(at, 1, gate_biased_buf.gpu_addr);
        mm_argtable_set_addr(at, 2, topk_ids_buf.gpu_addr);
        mm_argtable_set_addr(at, 3, topk_w_buf.gpu_addr);
        mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, M, 1, 1, 32, 1, 1);
    }

    void enc_act_quant_fp8(uint64_t x_addr, uint64_t y_addr, uint32_t total_elems) {
        mm_enc_set_pipeline(ctx, p_act_quant_fp8);
        QuantActParams p{total_elems};
        mm_argtable_set_addr(at, 0, x_addr);
        mm_argtable_set_addr(at, 1, y_addr);
        mm_argtable_set_addr(at, 2, mm_push_constants(ctx, &p, sizeof(p)));
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, (total_elems + 255u) / 256u, 1, 1, 256, 1, 1);
    }

    // Encode GPU Argmax (all greedy) or Exact Top-Candidate Filter (any T>0) directly after lm_head in SAME CB!
    void enc_post_logits_sample(int n_rows, const float* row_inv_temps) {
        if (n_rows <= 0 || n_rows > MAX_M_VERIFY || !row_inv_temps) return;
        bool any_stoch = false;
        float* inv_dst = (float*)lg_inv_t_buf.cpu_ptr;
        for (int r = 0; r < n_rows; ++r) {
            inv_dst[r] = row_inv_temps[r];
            if (row_inv_temps[r] > 0.0f) any_stoch = true;
        }
        mm_enc_barrier(ctx);
        if (!any_stoch) {
            LogitsArgmaxParams ap{(uint32_t)n_rows, VOCAB_SIZE};
            uint64_t pa = mm_push_constants(ctx, &ap, sizeof(ap));
            mm_enc_set_pipeline(ctx, p_lg_argmax_part);
            mm_argtable_set_addr(at, 0, logits_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, lg_part_val_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, lg_part_idx_buf.gpu_addr);
            mm_argtable_set_addr(at, 3, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 16u, (uint32_t)n_rows, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            mm_enc_set_pipeline(ctx, p_lg_argmax_fin);
            mm_argtable_set_addr(at, 0, lg_part_val_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, lg_part_idx_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, lg_argmax_buf.gpu_addr);
            mm_argtable_set_addr(at, 3, lg_meta_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (uint32_t)n_rows, 1, 1, 32, 1, 1);
        } else {
            LogitsFilterParams fp{(uint32_t)n_rows, VOCAB_SIZE, MAX_CANDS, 0.0f};
            mm_enc_set_pipeline(ctx, p_lg_filter_cands);
            mm_argtable_set_addr(at, 0, logits_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, lg_inv_t_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, lg_meta_buf.gpu_addr);
            mm_argtable_set_addr(at, 3, lg_argmax_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, lg_cnt_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, lg_cand_val_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, lg_cand_idx_buf.gpu_addr);
            mm_argtable_set_addr(at, 7, mm_push_constants(ctx, &fp, sizeof(fp)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (uint32_t)n_rows, 1, 1, 256, 1, 1);
        }
    }

    static inline double next_uniform_f64(uint64_t& s) {
        s += 0x9e3779b97f4a7c15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z = z ^ (z >> 31);
        return (double)(z >> 11) * (1.0 / 9007199254740992.0);
    }

    // 100% mathematically lossless exact sampling from GPU-filtered candidates (with exact C++ fallback!).
    // If draft_tok >= 0: performs exact Leviathan-Chen rejection sampling for delta proposal q = delta_{draft_tok}:
    //   sets *out_accepted = 1 and returns draft_tok w.p. p(draft_tok);
    //   else sets *out_accepted = 0 and samples from p(y) / (1 - p(draft_tok)) for y != draft_tok!
    int32_t sample_row_exact(int row, float temperature, float top_p, int top_k,
                             uint64_t& rng_state, int32_t draft_tok = -1, int* out_accepted = nullptr) const {
        if (temperature <= 0.0f) {
            int32_t argm = ((const int32_t*)lg_argmax_buf.cpu_ptr)[row];
            if (draft_tok >= 0 && out_accepted) *out_accepted = (argm == draft_tok) ? 1 : 0;
            return argm;
        }
        const float inv_t = 1.0f / std::max(temperature, 1e-6f);
        const float* meta = (const float*)lg_meta_buf.cpu_ptr + (size_t)row * 4u;
        const double max_v = (double)meta[0];
        const double sum_exp = std::max((double)meta[1], 1e-30);
        const uint32_t cnt = ((const uint32_t*)lg_cnt_buf.cpu_ptr)[row];

        bool fast_ok = false;
        std::vector<std::pair<double, int32_t>> items;

        if (cnt > 0u && cnt <= MAX_CANDS && (top_k == 0 || (int)cnt >= top_k)) {
            const float* cv = (const float*)lg_cand_val_buf.cpu_ptr + (size_t)row * MAX_CANDS;
            const int32_t* ci = (const int32_t*)lg_cand_idx_buf.cpu_ptr + (size_t)row * MAX_CANDS;
            items.resize(cnt);
            double mass = 0.0;
            for (uint32_t i = 0; i < cnt; ++i) {
                double p = std::exp(((double)cv[i] - max_v) * (double)inv_t) / sum_exp;
                items[i] = {p, ci[i]};
                mass += p;
            }
            // Move 37 R10: 100% mathematically exact inverse-CDF partition fast path for top_p >= 1.0 && top_k == 0!
            // Avoids scanning 129,280 logits on CPU in 99.9%+ of rows while preserving EXACT full-vocab distribution!
            if (top_k == 0 && (top_p <= 0.0f || top_p >= 1.0f)) {
                if (draft_tok >= 0) {
                    double p_acc = -1.0;
                    int draft_pos = -1;
                    for (size_t i = 0; i < items.size(); ++i) {
                        if (items[i].second == draft_tok) { p_acc = items[i].first; draft_pos = (int)i; break; }
                    }
                    if (p_acc < 0.0 && draft_tok < VOCAB_SIZE) {
                        const float* lg = (const float*)logits_buf.cpu_ptr + (size_t)row * VOCAB_SIZE;
                        p_acc = std::exp(((double)lg[draft_tok] - max_v) * (double)inv_t) / sum_exp;
                    }
                    if (p_acc < 0.0) p_acc = 0.0;
                    double u = next_uniform_f64(rng_state);
                    if (u < p_acc) {
                        if (out_accepted) *out_accepted = 1;
                        return draft_tok;
                    }
                    if (out_accepted) *out_accepted = 0;
                    double rem_head = mass;
                    if (draft_pos >= 0) {
                        rem_head -= items[draft_pos].first;
                        items[draft_pos].first = 0.0;
                    }
                    double rem_total = std::max(1.0 - p_acc, rem_head);
                    if (rem_total <= 1e-12) return ((const int32_t*)lg_argmax_buf.cpu_ptr)[row];
                    double r = next_uniform_f64(rng_state) * rem_total;
                    if (r < rem_head) {
                        double acc = 0.0;
                        for (const auto& it : items) {
                            acc += it.first;
                            if (r <= acc) return it.second;
                        }
                        return items.back().second;
                    }
                    // Rare (<0.1%) tail sample strictly from v != draft_tok && v not in items:
                    const float* lg = (const float*)logits_buf.cpu_ptr + (size_t)row * VOCAB_SIZE;
                    std::vector<uint8_t> seen(VOCAB_SIZE, 0);
                    for (const auto& it : items) if (it.second >= 0 && it.second < VOCAB_SIZE) seen[it.second] = 1;
                    if (draft_tok >= 0 && draft_tok < VOCAB_SIZE) seen[draft_tok] = 1;
                    double target = r - rem_head;
                    double acc = 0.0;
                    int32_t last_v = ((const int32_t*)lg_argmax_buf.cpu_ptr)[row];
                    for (int v = 0; v < VOCAB_SIZE; ++v) {
                        if (seen[v]) continue;
                        double pv = std::exp(((double)lg[v] - max_v) * (double)inv_t) / sum_exp;
                        acc += pv;
                        last_v = v;
                        if (target <= acc) return v;
                    }
                    return last_v;
                } else {
                    double r = next_uniform_f64(rng_state);
                    if (r < mass) {
                        double acc = 0.0;
                        for (const auto& it : items) {
                            acc += it.first;
                            if (r <= acc) return it.second;
                        }
                        return items.back().second;
                    }
                    const float* lg = (const float*)logits_buf.cpu_ptr + (size_t)row * VOCAB_SIZE;
                    std::vector<uint8_t> seen(VOCAB_SIZE, 0);
                    for (const auto& it : items) if (it.second >= 0 && it.second < VOCAB_SIZE) seen[it.second] = 1;
                    double target = r - mass;
                    double acc = 0.0;
                    int32_t last_v = ((const int32_t*)lg_argmax_buf.cpu_ptr)[row];
                    for (int v = 0; v < VOCAB_SIZE; ++v) {
                        if (seen[v]) continue;
                        double pv = std::exp(((double)lg[v] - max_v) * (double)inv_t) / sum_exp;
                        acc += pv;
                        last_v = v;
                        if (target <= acc) return v;
                    }
                    return last_v;
                }
            }
            if ((top_k > 0 && (int)cnt >= top_k) || (top_p > 0.0f && top_p < 1.0f && mass >= (double)top_p)) {
                std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
                    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                });
                if (top_k > 0 && (int)items.size() > top_k) {
                    items.resize((size_t)top_k);
                    double s = 0.0;
                    for (auto& it : items) s += it.first;
                    if (s > 0.0) for (auto& it : items) it.first /= s;
                }
                if (top_p > 0.0f && top_p < 1.0f) {
                    double csum = 0.0;
                    size_t keep = 0;
                    for (size_t i = 0; i < items.size(); ++i) {
                        bool take = (i == 0) || (csum < (double)top_p);
                        csum += items[i].first;
                        if (take) keep = i + 1;
                        else break;
                    }
                    items.resize(keep);
                    double s = 0.0;
                    for (auto& it : items) s += it.first;
                    if (s > 0.0) for (auto& it : items) it.first /= s;
                }
                fast_ok = true;
            }
        }

        if (fast_ok) {
            if (draft_tok >= 0) {
                double p_acc = 0.0;
                int draft_pos = -1;
                for (size_t i = 0; i < items.size(); ++i) {
                    if (items[i].second == draft_tok) { p_acc = items[i].first; draft_pos = (int)i; break; }
                }
                double u = next_uniform_f64(rng_state);
                if (u < p_acc) {
                    if (out_accepted) *out_accepted = 1;
                    return draft_tok;
                }
                if (out_accepted) *out_accepted = 0;
                if (draft_pos >= 0) items[draft_pos].first = 0.0;
                double s = 0.0;
                for (const auto& it : items) s += it.first;
                if (s <= 1e-12) return ((const int32_t*)lg_argmax_buf.cpu_ptr)[row];
                double r = next_uniform_f64(rng_state) * s;
                double acc = 0.0;
                for (const auto& it : items) {
                    acc += it.first;
                    if (r <= acc) return it.second;
                }
                return items.back().second;
            } else {
                double r = next_uniform_f64(rng_state);
                double acc = 0.0;
                for (const auto& it : items) {
                    acc += it.first;
                    if (r <= acc) return it.second;
                }
                return items.back().second;
            }
        }

        // Exact unified-memory C++ fallback (zero copy, 100% lossless even for top_p=1.0 or flat entropy!)
        const float* lg = (const float*)logits_buf.cpu_ptr + (size_t)row * VOCAB_SIZE;
        std::vector<double> probs(VOCAB_SIZE);
        double mx = -1e300;
        for (int v = 0; v < VOCAB_SIZE; ++v) {
            double sc = (double)lg[v] * (double)inv_t;
            if (sc > mx) mx = sc;
        }
        double se = 0.0;
        for (int v = 0; v < VOCAB_SIZE; ++v) {
            double ex = std::exp((double)lg[v] * (double)inv_t - mx);
            probs[v] = ex;
            se += ex;
        }
        double inv_se = 1.0 / std::max(se, 1e-30);
        for (int v = 0; v < VOCAB_SIZE; ++v) probs[v] *= inv_se;

        if (top_k > 0 && top_k < VOCAB_SIZE) {
            std::vector<int32_t> idx(VOCAB_SIZE);
            for (int v = 0; v < VOCAB_SIZE; ++v) idx[v] = v;
            std::nth_element(idx.begin(), idx.begin() + top_k, idx.end(),
                             [&](int32_t a, int32_t b) { return probs[a] > probs[b]; });
            std::vector<double> masked(VOCAB_SIZE, 0.0);
            double s = 0.0;
            for (int i = 0; i < top_k; ++i) { masked[idx[i]] = probs[idx[i]]; s += probs[idx[i]]; }
            if (s > 0.0) for (int i = 0; i < top_k; ++i) masked[idx[i]] /= s;
            probs.swap(masked);
        }
        if (top_p > 0.0f && top_p < 1.0f) {
            std::vector<int32_t> idx(VOCAB_SIZE);
            for (int v = 0; v < VOCAB_SIZE; ++v) idx[v] = v;
            std::sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) { return probs[a] > probs[b]; });
            double csum = 0.0, s = 0.0;
            std::vector<double> masked(VOCAB_SIZE, 0.0);
            for (int i = 0; i < VOCAB_SIZE; ++i) {
                bool take = (i == 0) || (csum < (double)top_p);
                csum += probs[idx[i]];
                if (take) { masked[idx[i]] = probs[idx[i]]; s += probs[idx[i]]; }
                else break;
            }
            if (s > 0.0) for (int v = 0; v < VOCAB_SIZE; ++v) masked[v] /= s;
            probs.swap(masked);
        }
        if (draft_tok >= 0) {
            double p_acc = (draft_tok >= 0 && draft_tok < VOCAB_SIZE) ? probs[draft_tok] : 0.0;
            if (next_uniform_f64(rng_state) < p_acc) {
                if (out_accepted) *out_accepted = 1;
                return draft_tok;
            }
            if (out_accepted) *out_accepted = 0;
            if (draft_tok >= 0 && draft_tok < VOCAB_SIZE) probs[draft_tok] = 0.0;
            double s = 0.0;
            for (int v = 0; v < VOCAB_SIZE; ++v) s += probs[v];
            if (s <= 1e-12) return ((const int32_t*)lg_argmax_buf.cpu_ptr)[row];
            double r = next_uniform_f64(rng_state) * s;
            double acc = 0.0;
            for (int v = 0; v < VOCAB_SIZE; ++v) {
                acc += probs[v];
                if (r <= acc) return v;
            }
            return VOCAB_SIZE - 1;
        }
        double r = next_uniform_f64(rng_state);
        double acc = 0.0;
        for (int v = 0; v < VOCAB_SIZE; ++v) {
            acc += probs[v];
            if (r <= acc) return v;
        }
        return VOCAB_SIZE - 1;
    }

    // Exact host-side sampler from a cached logits snapshot (used for Deferred Exact-Repeat Cache when T > 0!)
    static int32_t sample_from_logits_host(const float* lg, float temperature, float top_p, int top_k, uint64_t& rng_state) {
        if (temperature <= 0.0f) {
            int32_t best = 0;
            float bv = lg[0];
            for (int v = 1; v < VOCAB_SIZE; ++v) {
                if (lg[v] > bv) { bv = lg[v]; best = v; }
            }
            return best;
        }
        const double inv_t = 1.0 / std::max((double)temperature, 1e-6);
        std::vector<double> probs(VOCAB_SIZE);
        double mx = -1e300;
        for (int v = 0; v < VOCAB_SIZE; ++v) {
            double sc = (double)lg[v] * inv_t;
            if (sc > mx) mx = sc;
        }
        double se = 0.0;
        for (int v = 0; v < VOCAB_SIZE; ++v) {
            double ex = std::exp((double)lg[v] * inv_t - mx);
            probs[v] = ex;
            se += ex;
        }
        double inv_se = 1.0 / std::max(se, 1e-30);
        for (int v = 0; v < VOCAB_SIZE; ++v) probs[v] *= inv_se;
        if (top_k > 0 && top_k < VOCAB_SIZE) {
            std::vector<int32_t> idx(VOCAB_SIZE);
            for (int v = 0; v < VOCAB_SIZE; ++v) idx[v] = v;
            std::nth_element(idx.begin(), idx.begin() + top_k, idx.end(),
                             [&](int32_t a, int32_t b) { return probs[a] > probs[b]; });
            std::vector<double> masked(VOCAB_SIZE, 0.0);
            double s = 0.0;
            for (int i = 0; i < top_k; ++i) { masked[idx[i]] = probs[idx[i]]; s += probs[idx[i]]; }
            if (s > 0.0) for (int i = 0; i < top_k; ++i) masked[idx[i]] /= s;
            probs.swap(masked);
        }
        if (top_p > 0.0f && top_p < 1.0f) {
            std::vector<int32_t> idx(VOCAB_SIZE);
            for (int v = 0; v < VOCAB_SIZE; ++v) idx[v] = v;
            std::sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) { return probs[a] > probs[b]; });
            double csum = 0.0, s = 0.0;
            std::vector<double> masked(VOCAB_SIZE, 0.0);
            for (int i = 0; i < VOCAB_SIZE; ++i) {
                bool take = (i == 0) || (csum < (double)top_p);
                csum += probs[idx[i]];
                if (take) { masked[idx[i]] = probs[idx[i]]; s += probs[idx[i]]; }
                else break;
            }
            if (s > 0.0) for (int v = 0; v < VOCAB_SIZE; ++v) masked[v] /= s;
            probs.swap(masked);
        }
        double r = next_uniform_f64(rng_state);
        double acc = 0.0;
        for (int v = 0; v < VOCAB_SIZE; ++v) {
            acc += probs[v];
            if (r <= acc) return v;
        }
        return VOCAB_SIZE - 1;
    }

    // Core single-slot forward for M tokens (1 <= M <= MAX_M):
    // - M=1: AR decode
    // - M=2..8: DSpark verify (if save_verify_stash=true, saves rollback state!)
    // - M=9..MAX_M: Prefill chunk!
    // If compute_logits: writes last `logits_rows` rows into `out_logits` (if logits_all=true: all M rows, else last row only!)
    bool forward_slot(int slot, const int32_t* tokens, int M,
                      bool compute_logits, bool logits_all, bool capture_dspark,
                      bool save_verify_stash, float* out_logits,
                      bool skip_decoder = false, int decoder_win_floor = 0,
                      const int32_t* next_chunk_tokens = nullptr, int next_chunk_M = 0,
                      int ced_tail = 0, const float* row_inv_temps = nullptr,
                      const VLChunkInput* vl = nullptr) {
        if (M <= 0 || M > MAX_M) return false;
        ensure_slot_allocated(slot);
        const int M_orig = M;
        auto& sl = slots[slot];
        int start = sl.pos;
        if (start + M > sl.max_seq) {
            fprintf(stderr, "[engine] sequence overflow: %d + %d > %d\n", start, M, sl.max_seq);
            return false;
        }

        // Save verify rollback state if requested
        if (save_verify_stash) {
            sl.pos_before = start;
            std::memcpy(sl.engram_hist_before, sl.engram_hist, sizeof(sl.engram_hist));
            sl.verify_toks.assign(tokens, tokens + M);
            sl.has_verify_stash = true;
        } else {
            sl.has_verify_stash = false;
        }

        // 1. Compute Engram hashes on CPU (~5 us) and overlap SSD Engram reads with GPU compute!
        auto t_fwd0 = std::chrono::steady_clock::now();
        double ms_eng0 = 0.0, ms_eng1 = 0.0;
        std::vector<int64_t> h_t0((size_t)M * 24), h_t1((size_t)M * 24);
        std::vector<int64_t> next_h_t0;
        int64_t new_hist[3];
        bool eng0_async = false;
        bool eng0_from_prefetch = false;
        bool eng1_async = false;
        if (engram.initialized) {
            const uint8_t* cur_imask = (vl && vl->image_mask) ? vl->image_mask : nullptr;
            const uint8_t* nxt_imask = (vl && vl->next_image_mask) ? vl->next_image_mask : nullptr;
            engram.compute_hashes(tokens, M, sl.engram_hist, h_t0.data(), h_t1.data(), new_hist, cur_imask);
            std::memcpy(sl.engram_hist, new_hist, sizeof(new_hist));
            if (next_chunk_tokens && next_chunk_M > 0) {
                next_h_t0.resize((size_t)next_chunk_M * 24);
                std::vector<int64_t> dummy_t1((size_t)next_chunk_M * 24);
                int64_t dummy_hist[3];
                engram.compute_hashes(next_chunk_tokens, next_chunk_M, new_hist, next_h_t0.data(), dummy_t1.data(), dummy_hist, nxt_imask);
            }
            auto te0 = std::chrono::steady_clock::now();
            if (has_prefetched_t0) {
                // Defer wait+swap to L1 so Embed + Layer 0 overlap with the tail of next_T0!
                eng0_from_prefetch = true;
                eng0_async = true;
                has_prefetched_t0 = false;
            } else if (M > 16) {
                // Overlap Table 0 SSD read with Embed + Layer 0 GPU compute!
                engram.prefetch_async(0, h_t0.data(), M * 24,
                                      (uint8_t*)eng_raw_w[0].cpu_ptr, (uint8_t*)eng_raw_s[0].cpu_ptr);
                eng0_async = true;
            } else {
                // Decode/verify (M<=16): sync Table 0 (avoids +0.8ms L1 CB split), overlap Table 1 behind L0..L13!
                engram.gather_sync(0, h_t0.data(), M * 24,
                                   (uint8_t*)eng_raw_w[0].cpu_ptr, (uint8_t*)eng_raw_s[0].cpu_ptr);
                auto te1 = std::chrono::steady_clock::now();
                ms_eng0 = std::chrono::duration<double, std::milli>(te1 - te0).count();
                if (!engram.gather_or_prefetch_async(1, h_t1.data(), M * 24,
                                                     (uint8_t*)eng_raw_w[1].cpu_ptr, (uint8_t*)eng_raw_s[1].cpu_ptr)) {
                    eng1_async = true;
                }
                ms_eng1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te1).count();
            }
        }

        // 2. Populate step token IDs, positions, window ring slots, and RoPE cos/sin tables!
        std::memcpy(tok_ids_buf.cpu_ptr, tokens, (size_t)M * sizeof(int32_t));
        const bool has_vl_mask = (vl != nullptr && vl->image_mask != nullptr);
        if (has_vl_mask) {
            std::memcpy(image_mask_buf.cpu_ptr, vl->image_mask, (size_t)M);
        }
        if (vl && vl->n_mm > 0 && vl->mm_embeds_bf16 && vl->mm_local_pos) {
            std::memcpy(x_norm_buf.cpu_ptr, vl->mm_embeds_bf16, (size_t)vl->n_mm * H_DIM * sizeof(uint16_t));
            std::memcpy(mm_local_pos_buf.cpu_ptr, vl->mm_local_pos, (size_t)vl->n_mm * sizeof(int32_t));
        }
        uint32_t* qp = (uint32_t*)q_pos_buf.cpu_ptr;
        uint32_t* ws = (uint32_t*)win_slot_buf.cpu_ptr;
        for (int i = 0; i < M; ++i) {
            qp[i] = (uint32_t)(start + i);
            ws[i] = (uint32_t)((start + i) % sl.win_cap);
        }
        std::memcpy(step_cos_l.cpu_ptr, cos_local_host.data() + (size_t)start * 32, (size_t)M * 32 * sizeof(float));
        std::memcpy(step_sin_l.cpu_ptr, sin_local_host.data() + (size_t)start * 32, (size_t)M * 32 * sizeof(float));
        std::memcpy(step_cos_c.cpu_ptr, cos_comp_host.data()  + (size_t)start * 32, (size_t)M * 32 * sizeof(float));
        std::memcpy(step_sin_c.cpu_ptr, sin_comp_host.data()  + (size_t)start * 32, (size_t)M * 32 * sizeof(float));

        // Precompute compressed-KV RoPE cos/sin for r=2 and r=1 new compressed rows!
        int n_comp_r2 = ((start % 2) + M) / 2;
        int comp_start_r2 = start / 2;
        // Prepare r=2 cos/sin on host (for L2, L8, L14) — we'll copy into comp_cos_c/comp_sin_c when needed!
        std::vector<float> r2_cos((size_t)std::max(1, n_comp_r2) * 32);
        std::vector<float> r2_sin((size_t)std::max(1, n_comp_r2) * 32);
        for (int o = 0; o < n_comp_r2; ++o) {
            int p_abs = (comp_start_r2 + o) * 2;
            std::memcpy(r2_cos.data() + (size_t)o * 32, cos_comp_host.data() + (size_t)p_abs * 32, 32 * sizeof(float));
            std::memcpy(r2_sin.data() + (size_t)o * 32, sin_comp_host.data() + (size_t)p_abs * 32, 32 * sizeof(float));
        }
        if (n_comp_r2 > 0) {
            std::memcpy(comp_cos_c.cpu_ptr, r2_cos.data(), (size_t)n_comp_r2 * 32 * sizeof(float));
            std::memcpy(comp_sin_c.cpu_ptr, r2_sin.data(), (size_t)n_comp_r2 * 32 * sizeof(float));
        }

        // Wait for Table 1 prefetch BEFORE encoding L14 (in fact, let's split CB at L14 only if Table 1 isn't done yet,
        // or wait right before encoding L14 — encoding takes ~0.2 ms; for decode Table 1 finishes in ~0.05 ms!).
        // Even better: submit L0..L13 in CB1 (or wait before L14 if M > 16)! For M <= 8, wait right before submitting!
        if (engram.initialized && M <= 16) {
            // Both Table 0 and Table 1 already gathered synchronously above via 24T pool + RowCache!
        }

        auto submit_cb = [&]() {
            mm_enc_end(ctx);
            mm_cmd_submit_and_wait(ctx, nullptr);
        };

        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);

        // Step A: Embed + mHC init (+ optional VL soft embedding scatter into all 4 HC streams!)
        int h_cur = 0;
        {
            mm_enc_set_pipeline(ctx, p_embed_hc);
            EmbedHCParams p{(uint32_t)M, H_DIM};
            mm_argtable_set_addr(at, 0, tok_ids_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, W.embed.gpu_addr);
            mm_argtable_set_addr(at, 2, h_buf[h_cur].gpu_addr);
            mm_argtable_set_addr(at, 3, pre_buf[h_cur].gpu_addr);
            mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H_DIM + 255u) / 256u, (uint32_t)M, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }
        if (vl && vl->n_mm > 0 && vl->mm_embeds_bf16 && vl->mm_local_pos) {
            mm_enc_set_pipeline(ctx, p_scatter_mm_hc);
            ScatterMMHCParams sp{(uint32_t)vl->n_mm, H_DIM, (uint32_t)M, 0u};
            mm_argtable_set_addr(at, 0, x_norm_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, mm_local_pos_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, h_buf[h_cur].gpu_addr);
            mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &sp, sizeof(sp)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H_DIM + 255u) / 256u, (uint32_t)vl->n_mm, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }

        int cur_kv_src = -1;
        int cur_cand_len = 0;
        int comp_bf16_src = -1; // tracks which cur_kv_src is currently pre-dequanted in kv_comp_bf16!
        int start_cur = start;

        int layer_limit = skip_decoder ? (CED_MID + 1) : N_LAYERS;
        for (int l = 0; l < layer_limit; ++l) {
            // Exact CED tail slicing at L21: drop non-tail positions (>128 before end) before running decoder L21..39!
            if (l == CED_MID + 1 && ced_tail > 0 && ced_tail < M) {
                int tok_off = M - ced_tail;
                // Copy tail slices to offset 0 via GPU blit (~13 us) so all L21..39 kernels work unchanged!
                mm_enc_copy_buf(ctx, h_buf[h_cur].buf, h_buf[h_cur].offset + (size_t)tok_off * 4u * H_DIM * 2u,
                                h_buf[1 - h_cur].buf, h_buf[1 - h_cur].offset, (size_t)ced_tail * 4u * H_DIM * 2u);
                mm_enc_copy_buf(ctx, pre_buf[h_cur].buf, pre_buf[h_cur].offset + (size_t)tok_off * 4u * 4u,
                                pre_buf[1 - h_cur].buf, pre_buf[1 - h_cur].offset, (size_t)ced_tail * 4u * 4u);
                h_cur = 1 - h_cur;
                // Shift pos, win_slot, RoPE, ci, cand_rows into index 0..ced_tail-1 using scratch or safe forward copy
                mm_enc_copy_buf(ctx, q_pos_buf.buf, q_pos_buf.offset + (size_t)tok_off * 4u,
                                q_pos_buf.buf, q_pos_buf.offset, (size_t)ced_tail * 4u);
                mm_enc_copy_buf(ctx, win_slot_buf.buf, win_slot_buf.offset + (size_t)tok_off * 4u,
                                win_slot_buf.buf, win_slot_buf.offset, (size_t)ced_tail * 4u);
                mm_enc_copy_buf(ctx, step_cos_l.buf, step_cos_l.offset + (size_t)tok_off * 32u * 4u,
                                step_cos_l.buf, step_cos_l.offset, (size_t)ced_tail * 32u * 4u);
                mm_enc_copy_buf(ctx, step_sin_l.buf, step_sin_l.offset + (size_t)tok_off * 32u * 4u,
                                step_sin_l.buf, step_sin_l.offset, (size_t)ced_tail * 32u * 4u);
                mm_enc_copy_buf(ctx, step_cos_c.buf, step_cos_c.offset + (size_t)tok_off * 32u * 4u,
                                step_cos_c.buf, step_cos_c.offset, (size_t)ced_tail * 32u * 4u);
                mm_enc_copy_buf(ctx, step_sin_c.buf, step_sin_c.offset + (size_t)tok_off * 32u * 4u,
                                step_sin_c.buf, step_sin_c.offset, (size_t)ced_tail * 32u * 4u);
                mm_enc_copy_buf(ctx, ci_buf.buf, ci_buf.offset + (size_t)tok_off * INDEX_TOPK * 4u,
                                ci_buf.buf, ci_buf.offset, (size_t)ced_tail * INDEX_TOPK * 4u);
                mm_enc_copy_buf(ctx, cand_rows_buf.buf, cand_rows_buf.offset + (size_t)tok_off * 16384u * 4u,
                                cand_rows_buf.buf, cand_rows_buf.offset, (size_t)ced_tail * 16384u * 4u);
                if (has_vl_mask) {
                    mm_enc_copy_buf(ctx, image_mask_buf.buf, image_mask_buf.offset + (size_t)tok_off,
                                    image_mask_buf.buf, image_mask_buf.offset, (size_t)ced_tail);
                }
                mm_enc_barrier(ctx);
                decoder_win_floor = start + tok_off;
                start_cur = start + tok_off;
                M = ced_tail;
            }
            // Wait Table 0 at L1 (overlapped behind Embed+L0) and immediately chain Table 1 -> next chunk's Table 0!
            if (l == 1 && eng0_async) {
                mm_enc_end(ctx);
                uint64_t tkt = mm_cmd_submit_async(ctx);
                auto te0 = std::chrono::steady_clock::now();
                engram.wait_prefetch();
                if (eng0_from_prefetch) {
                    std::swap(eng_raw_w[0], eng_raw_w[2]);
                    std::swap(eng_raw_s[0], eng_raw_s[2]);
                    eng0_from_prefetch = false;
                }
                ms_eng0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
                bool has_next = !next_h_t0.empty();
                if (!engram.gather_or_prefetch_chained(
                        1, h_t1.data(), M * 24,
                        (uint8_t*)eng_raw_w[1].cpu_ptr, (uint8_t*)eng_raw_s[1].cpu_ptr,
                        has_next ? 0 : -1, has_next ? next_h_t0.data() : nullptr, (int)next_h_t0.size(),
                        (uint8_t*)eng_raw_w[2].cpu_ptr, (uint8_t*)eng_raw_s[2].cpu_ptr)) {
                    eng1_async = true;
                }
                if (has_next) has_prefetched_t0 = true;
                mm_cmd_queue_wait_ticket(ctx, tkt); // Move 37 R9: GPU-side MTL4 waitForEvent (zero CPU stall, strict CB ordering!)
                mm_cmd_begin(ctx);
                mm_enc_begin(ctx);
                eng0_async = false;
            }
            // Wait ONLY for primary Table 1 at L14 (chained next_T0 continues in background during L14..L20 + next Embed+L0!)
            if (l == 14 && eng1_async) {
                mm_enc_end(ctx);
                uint64_t tkt = mm_cmd_submit_async(ctx);
                auto te1 = std::chrono::steady_clock::now();
                engram.wait_primary();
                ms_eng1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te1).count();
                mm_cmd_queue_wait_ticket(ctx, tkt); // GPU-side MTL4 waitForEvent (zero CPU stall, strict CB ordering!)
                mm_cmd_begin(ctx);
                mm_enc_begin(ctx);
                eng1_async = false;
            }

            const auto& blk = W.layers[l];

            // Optional Engram (L1, L14)
            int eng_t = engram_table_idx(l);
            if (eng_t >= 0 && engram.initialized) {
                {
                    mm_enc_set_pipeline(ctx, p_eng_unpack);
                    EngramUnpackParams p{(uint32_t)M};
                    mm_argtable_set_addr(at, 0, eng_raw_w[eng_t].gpu_addr);
                    mm_argtable_set_addr(at, 1, eng_raw_s[eng_t].gpu_addr);
                    mm_argtable_set_addr(at, 2, eng_in_q.gpu_addr);
                    mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, ((uint32_t)M * 6144u + 255u) / 256u, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
                enc_mxfp8(eng_in_q.gpu_addr, blk.eng_wkv, eng_wkv_out.gpu_addr, (uint32_t)M, 25600u, 6144u);
                mm_enc_barrier(ctx);
                {
                    EngramGateParams p{(uint32_t)M, H_DIM, NORM_EPS};
                    if (has_vl_mask) {
                        mm_enc_set_pipeline(ctx, p_eng_gate_vl);
                        mm_argtable_set_addr(at, 0, h_buf[h_cur].gpu_addr);
                        mm_argtable_set_addr(at, 1, eng_wkv_out.gpu_addr);
                        mm_argtable_set_addr(at, 2, blk.eng_q_weight.gpu_addr);
                        mm_argtable_set_addr(at, 3, blk.eng_k_weight.gpu_addr);
                        mm_argtable_set_addr(at, 4, image_mask_buf.gpu_addr);
                        mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                    } else {
                        mm_enc_set_pipeline(ctx, p_eng_gate);
                        mm_argtable_set_addr(at, 0, h_buf[h_cur].gpu_addr);
                        mm_argtable_set_addr(at, 1, eng_wkv_out.gpu_addr);
                        mm_argtable_set_addr(at, 2, blk.eng_q_weight.gpu_addr);
                        mm_argtable_set_addr(at, 3, blk.eng_k_weight.gpu_addr);
                        mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
                    }
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (uint32_t)M, 4, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
                if (debug_norms) {
                    submit_cb();
                    const uint16_t* hp = (const uint16_t*)h_buf[h_cur].cpu_ptr + (size_t)(M - 1) * 4u * H_DIM;
                    double sq = 0.0;
                    for (int i = 0; i < 4 * H_DIM; ++i) { float v = ModelWeights::bf16_to_f32(hp[i]); sq += (double)v * v; }
                    printf("  [DEBUG] L%2d after_engram last_norm=%.5f\n", l, std::sqrt(sq));
                    mm_cmd_begin(ctx);
                    mm_enc_begin(ctx);
                }
            }

            // Capture DSpark target tap BEFORE layer runs (L37, L38, L39 -> mean(h, axis=1)!)
            if (capture_dspark && l >= 37 && l <= 39) {
                mm_enc_set_pipeline(ctx, p_capture_tap);
                CaptureTapParams p{(uint32_t)M, H_DIM, (uint32_t)(l - 37)};
                mm_argtable_set_addr(at, 0, h_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 1, dspark_tap_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H_DIM + 255u) / 256u, (uint32_t)M, 1, 256, 1, 1);
                // no barrier needed yet (reads h_buf[h_cur] only)
            }

            // --- ATTENTION SUBLAYER ---
            int h_next = 1 - h_cur;
            // 1. Overlapped hc_mix (single-pass NAX for M>=128!) + hc_pre_norm_quant (disjoint writes -> saves 1 barrier!)
            bool use_hc_nax = (M >= 128) && !diag_no_hc_nax;
            if (use_hc_nax) {
                enc_hc_mixes_nax_fused(h_buf[h_cur].gpu_addr, blk.hc_attn_fn, blk.hc_attn_scale, blk.hc_attn_base,
                                       pre_buf[h_next].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr, (uint32_t)M);
            } else {
                enc_hc_mixes_part(h_buf[h_cur].gpu_addr, blk.hc_attn_fn, (uint32_t)M);
            }
            {
                mm_enc_set_pipeline(ctx, p_hc_pre_norm);
                HCPreNormParams p{(uint32_t)M, H_DIM, NORM_EPS, 1u};
                mm_argtable_set_addr(at, 0, h_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 1, pre_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 2, blk.attn_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, x_norm_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, x_q_buf.gpu_addr);
                mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (uint32_t)M, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }

            // 2. hc_mixes_finish (M<128 only) overlapped with wq_a & wkv (all disjoint!)
            if (!use_hc_nax) {
                enc_hc_mixes_finish(blk.hc_attn_scale, blk.hc_attn_base,
                                    pre_buf[h_next].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr, (uint32_t)M);
            }
            enc_mxfp8_pair(x_q_buf.gpu_addr,
                           blk.wq_a, qa_buf.gpu_addr, Q_LORA_RANK,
                           blk.wkv,  kvi_buf.gpu_addr, HEAD_DIM,
                           (uint32_t)M, H_DIM);
            mm_enc_barrier(ctx);

            int ratio = blk.compress_ratio;
            uint64_t cos_attn = (ratio > 0) ? step_cos_c.gpu_addr : step_cos_l.gpu_addr;
            uint64_t sin_attn = (ratio > 0) ? step_sin_c.gpu_addr : step_sin_l.gpu_addr;

            // 4. q_norm + kv_norm + RoPE + pack_fp8 into kv_win[l]
            {
                mm_enc_set_pipeline(ctx, p_qkv_prep);
                QKVPrepParams p{(uint32_t)M, Q_LORA_RANK, HEAD_DIM, ROPE_DIM, (uint32_t)sl.win_cap, (uint32_t)start_cur, NORM_EPS};
                mm_argtable_set_addr(at, 0, qa_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, kvi_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, blk.q_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, blk.kv_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, cos_attn);
                mm_argtable_set_addr(at, 5, sin_attn);
                mm_argtable_set_addr(at, 6, qr_q_buf.gpu_addr);
                mm_argtable_set_addr(at, 7, sl.kv_win[l].gpu_addr);
                mm_argtable_set_addr(at, 8, win_slot_buf.gpu_addr);
                mm_argtable_set_addr(at, 9, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (uint32_t)M, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }

            // 5. wq_b -> q_buf + RoPE
            enc_mxfp8(qr_q_buf.gpu_addr, blk.wq_b, q_buf.gpu_addr, (uint32_t)M, N_HEADS * HEAD_DIM, Q_LORA_RANK);
            mm_enc_barrier(ctx);
            {
                mm_enc_set_pipeline(ctx, p_rope_q);
                RopeQParams p{(uint32_t)M, N_HEADS, HEAD_DIM, 0u};
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, cos_attn);
                mm_argtable_set_addr(at, 2, sin_attn);
                mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, N_HEADS * 2u, (uint32_t)M, 1, 32, 1, 1);
            }

            // 6. Optional Compressor (L2, L8, L14, L20) & Indexer (L2, L8, L14, L20, L24, L28, L32, L36)
            if (blk.has_compressor) {
                cur_kv_src = kv_src_idx(l);
                int r = blk.compress_ratio;
                int has_carry = (r > 1) ? (start % r) : 0;
                int n_out = (has_carry + M) / r;
                int dst_off = start / r;

                enc_bf16(x_norm_buf.gpu_addr, blk.comp_wkv.gpu_addr, comp_kv_f32.gpu_addr,
                         (uint32_t)M, HEAD_DIM, H_DIM, 1u, 1.0f);
                if (r > 1) {
                    enc_bf16(x_norm_buf.gpu_addr, blk.comp_wgate.gpu_addr, comp_g_f32.gpu_addr,
                             (uint32_t)M, HEAD_DIM, H_DIM, 1u, 1.0f);
                }
                mm_enc_barrier(ctx);

                // Save r=2 compressor rollback stash if verifying!
                if (r > 1 && save_verify_stash) {
                    size_t row_b = HEAD_DIM * sizeof(float);
                    if (has_carry) {
                        mm_enc_copy_buf(ctx, sl.comp_carry_kv[cur_kv_src].buf, sl.comp_carry_kv[cur_kv_src].offset,
                                        sl.verify_comp_kv[cur_kv_src].buf, sl.verify_comp_kv[cur_kv_src].offset, row_b);
                        mm_enc_copy_buf(ctx, sl.comp_carry_g[cur_kv_src].buf, sl.comp_carry_g[cur_kv_src].offset,
                                        sl.verify_comp_g[cur_kv_src].buf, sl.verify_comp_g[cur_kv_src].offset, row_b);
                    }
                    mm_enc_copy_buf(ctx, comp_kv_f32.buf, comp_kv_f32.offset,
                                    sl.verify_comp_kv[cur_kv_src].buf, sl.verify_comp_kv[cur_kv_src].offset + (size_t)has_carry * row_b,
                                    (size_t)M * row_b);
                    mm_enc_copy_buf(ctx, comp_g_f32.buf, comp_g_f32.offset,
                                    sl.verify_comp_g[cur_kv_src].buf, sl.verify_comp_g[cur_kv_src].offset + (size_t)has_carry * row_b,
                                    (size_t)M * row_b);
                    mm_enc_barrier(ctx);
                }

                uint64_t c_cos = (r == 1) ? step_cos_c.gpu_addr : comp_cos_c.gpu_addr;
                uint64_t c_sin = (r == 1) ? step_sin_c.gpu_addr : comp_sin_c.gpu_addr;
                if (n_out > 0) {
                    mm_enc_set_pipeline(ctx, p_comp_pool);
                    CompressorPoolParams p{(uint32_t)M, (uint32_t)r, (uint32_t)has_carry, (uint32_t)n_out, (uint32_t)dst_off, NORM_EPS};
                    mm_argtable_set_addr(at, 0, comp_kv_f32.gpu_addr);
                    mm_argtable_set_addr(at, 1, (r > 1) ? comp_g_f32.gpu_addr : comp_kv_f32.gpu_addr);
                    mm_argtable_set_addr(at, 2, (r > 1) ? sl.comp_carry_kv[cur_kv_src].gpu_addr : comp_kv_f32.gpu_addr);
                    mm_argtable_set_addr(at, 3, (r > 1) ? sl.comp_carry_g[cur_kv_src].gpu_addr  : comp_kv_f32.gpu_addr);
                    mm_argtable_set_addr(at, 4, blk.comp_norm.gpu_addr);
                    mm_argtable_set_addr(at, 5, c_cos);
                    mm_argtable_set_addr(at, 6, c_sin);
                    mm_argtable_set_addr(at, 7, comp_latent_buf.gpu_addr);
                    mm_argtable_set_addr(at, 8, sl.kv_comp[cur_kv_src].gpu_addr);
                    mm_argtable_set_addr(at, 9, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (uint32_t)n_out, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);

                    // Indexer K: wk(latent) -> k_norm -> compressed RoPE -> pack FP4_G32_E8M0
                    enc_bf16(comp_latent_buf.gpu_addr, blk.idx_wk.gpu_addr, idx_k_bf16.gpu_addr,
                             (uint32_t)n_out, INDEX_DIM, HEAD_DIM, 0u, 1.0f);
                    mm_enc_barrier(ctx);
                    {
                        mm_enc_set_pipeline(ctx, p_idx_k_pack);
                        IdxKPackParams p{(uint32_t)n_out, (uint32_t)dst_off, NORM_EPS};
                        mm_argtable_set_addr(at, 0, idx_k_bf16.gpu_addr);
                        mm_argtable_set_addr(at, 1, blk.idx_k_norm.gpu_addr);
                        mm_argtable_set_addr(at, 2, c_cos);
                        mm_argtable_set_addr(at, 3, c_sin);
                        mm_argtable_set_addr(at, 4, sl.idx_k[cur_kv_src].gpu_addr);
                        mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (uint32_t)n_out, 1, 1, 128, 1, 1);
                        mm_enc_barrier(ctx);
                    }
                }
                // Update r=2 carry if (start + M) % 2 == 1
                if (r > 1 && ((start + M) % 2) == 1) {
                    size_t row_b = HEAD_DIM * sizeof(float);
                    mm_enc_copy_buf(ctx, comp_kv_f32.buf, comp_kv_f32.offset + (size_t)(M - 1) * row_b,
                                    sl.comp_carry_kv[cur_kv_src].buf, sl.comp_carry_kv[cur_kv_src].offset, row_b);
                    mm_enc_copy_buf(ctx, comp_g_f32.buf, comp_g_f32.offset + (size_t)(M - 1) * row_b,
                                    sl.comp_carry_g[cur_kv_src].buf, sl.comp_carry_g[cur_kv_src].offset, row_b);
                    mm_enc_barrier(ctx);
                }
                sl.comp_len[cur_kv_src] = (start + M) / r;
            }

            if (blk.has_indexer) {
                int n_keys = sl.comp_len[cur_kv_src];
                if (n_keys > 0) {
                    // Indexer Q: idx_wq_b(qr_q) -> compressed RoPE + act_quant_fp4_g32
                    enc_mxfp8(qr_q_buf.gpu_addr, blk.idx_wq_b, idx_q_buf.gpu_addr,
                              (uint32_t)M, INDEX_HEADS * INDEX_DIM, Q_LORA_RANK);
                    float w_scale = 1.0f / std::sqrt((float)INDEX_DIM * (float)INDEX_HEADS);
                    enc_bf16(x_norm_buf.gpu_addr, blk.idx_weights_proj.gpu_addr, idx_w_buf.gpu_addr,
                             (uint32_t)M, INDEX_HEADS, H_DIM, 0u, w_scale);
                    mm_enc_barrier(ctx);
                    {
                        mm_enc_set_pipeline(ctx, p_rope_q);
                        RopeQParams p{(uint32_t)M, INDEX_HEADS, INDEX_DIM, 1u};
                        mm_argtable_set_addr(at, 0, idx_q_buf.gpu_addr);
                        mm_argtable_set_addr(at, 1, step_cos_c.gpu_addr);
                        mm_argtable_set_addr(at, 2, step_sin_c.gpu_addr);
                        mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, INDEX_HEADS * (INDEX_DIM / 32u), (uint32_t)M, 1, 32, 1, 1);
                        mm_enc_barrier(ctx);
                    }
                    bool use_cands = (l > CAND_SRC_LAYER) && (cur_cand_len > 0);
                    uint32_t m_cands = use_cands ? (uint32_t)cur_cand_len : (uint32_t)n_keys;
                    bool emit_blks = (l == CAND_SRC_LAYER);
                    if (emit_blks) {
                        cur_cand_len = std::min(CAND_TOPK_BLK * CAND_BLK_SIZE, ((n_keys + 7) / 8) * 8);
                    }
                    // Move 37 R6: Pre-dequant idx_k ONCE into kv_comp_bf16 (64.06 MiB covers up to 262,144 keys!)
                    // for !use_cands && M > 32 && n_keys <= MAX_SEQ -> 1.94x faster direct-device NAX indexer all the way to 256K!
                    bool use_direct_idx = (!use_cands) && (M > 32) && (m_cands >= 32u) && (n_keys <= MAX_SEQ);
                    if (use_direct_idx) {
                        struct { uint32_t n_rows; } dp{(uint32_t)n_keys};
                        mm_enc_set_pipeline(ctx, p_deq_idx_k);
                        mm_argtable_set_addr(at, 0, sl.idx_k[cur_kv_src].gpu_addr);
                        mm_argtable_set_addr(at, 1, kv_comp_bf16.gpu_addr);
                        mm_argtable_set_addr(at, 2, mm_push_constants(ctx, &dp, sizeof(dp)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (uint32_t)n_keys, 1u, 1, 32, 1, 1);
                        mm_enc_barrier(ctx);
                        comp_bf16_src = -1; // ensure kv_comp_bf16 is freshly dequanted for CSA2 below!
                    }
                    int idx_step = (m_cands > 16384u) ? IDX_BATCH : M;
                    for (int m0 = 0; m0 < M; m0 += idx_step) {
                        uint32_t mb = (uint32_t)std::min(idx_step, M - m0);
                        {
                            IdxScoreParams p{mb, (uint32_t)n_keys, m_cands, (uint32_t)ratio, use_cands ? 1u : 0u};
                            if (use_direct_idx) {
                                mm_enc_set_pipeline(ctx, p_idx_score_nax_direct);
                                mm_argtable_set_addr(at, 0, idx_q_buf.gpu_addr + (size_t)m0 * INDEX_HEADS * INDEX_DIM * 2u);
                                mm_argtable_set_addr(at, 1, kv_comp_bf16.gpu_addr);
                                mm_argtable_set_addr(at, 2, idx_w_buf.gpu_addr + (size_t)m0 * INDEX_HEADS * 2u);
                                mm_argtable_set_addr(at, 3, q_pos_buf.gpu_addr + (size_t)m0 * 4u);
                                mm_argtable_set_addr(at, 4, idx_scores_buf.gpu_addr);
                                mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                                mm_enc_set_argtable(ctx, at);
                                mm_enc_dispatch_tg(ctx, (m_cands + 63u) / 64u, mb, 1, 128, 1, 1);
                            } else {
                                mm_argtable_set_addr(at, 0, idx_q_buf.gpu_addr + (size_t)m0 * INDEX_HEADS * INDEX_DIM * 2u);
                                mm_argtable_set_addr(at, 1, sl.idx_k[cur_kv_src].gpu_addr);
                                mm_argtable_set_addr(at, 2, idx_w_buf.gpu_addr + (size_t)m0 * INDEX_HEADS * 2u);
                                mm_argtable_set_addr(at, 3, cand_rows_buf.gpu_addr + (size_t)m0 * 16384u * 4u);
                                mm_argtable_set_addr(at, 4, q_pos_buf.gpu_addr + (size_t)m0 * 4u);
                                mm_argtable_set_addr(at, 5, idx_scores_buf.gpu_addr);
                                mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &p, sizeof(p)));
                                if (m_cands >= 32u) {
                                    mm_enc_set_pipeline(ctx, p_idx_score_nax);
                                    mm_enc_set_argtable(ctx, at);
                                    mm_enc_dispatch_tg(ctx, (m_cands + 63u) / 64u, mb, 1, 128, 1, 1);
                                } else {
                                    mm_enc_set_pipeline(ctx, p_idx_score);
                                    mm_enc_set_argtable(ctx, at);
                                    mm_enc_dispatch_tg(ctx, (m_cands + 3u) / 4u, mb, 1, 128, 1, 1);
                                }
                            }
                            mm_enc_barrier(ctx);
                        }
                        {
                            mm_enc_set_pipeline(ctx, p_idx_topk);
                            IdxTopKParams p{mb, m_cands, INDEX_TOPK, use_cands ? 1u : 0u, emit_blks ? 1u : 0u, (uint32_t)ratio};
                            mm_argtable_set_addr(at, 0, idx_scores_buf.gpu_addr);
                            mm_argtable_set_addr(at, 1, cand_rows_buf.gpu_addr + (size_t)m0 * 16384u * 4u);
                            mm_argtable_set_addr(at, 2, q_pos_buf.gpu_addr + (size_t)m0 * 4u);
                            mm_argtable_set_addr(at, 3, ci_buf.gpu_addr + (size_t)m0 * INDEX_TOPK * 4u);
                            mm_argtable_set_addr(at, 4, cand_rows_buf.gpu_addr + (size_t)m0 * 16384u * 4u);
                            mm_argtable_set_addr(at, 5, cand_cnt_buf.gpu_addr + (size_t)m0 * 4u);
                            mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &p, sizeof(p)));
                            mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg(ctx, mb, 1, 1, 256, 1, 1);
                            mm_enc_barrier(ctx);
                        }
                    }
                }
            } else {
                mm_enc_barrier(ctx); // barrier after rope_q
            }

            // 7. CSA2 Sparse Attention: Direct for short ctx (W+C<=64), Split-K+Merge for M<=32 & W+C>64,
            //    Zero-Dequant Direct-Device Flash NAX for M > 32!
            uint32_t w_slots = (uint32_t)std::min(start_cur + M, SWA_WIN);
            uint32_t c_len   = (ratio > 0 && cur_kv_src >= 0) ? (uint32_t)sl.comp_len[cur_kv_src] : 0u;
            uint32_t c_slots = (c_len > 0u) ? std::min(c_len, (uint32_t)INDEX_TOPK) : 0u;
            uint32_t w_floor = (l > CED_MID) ? (uint32_t)decoder_win_floor : 0u;
            if (M <= 32) {
                uint32_t tot_k = w_slots + c_slots;
                if (tot_k <= 64u) {
                    mm_enc_set_pipeline(ctx, p_csa2_direct);
                    CSA2AttnParams p{(uint32_t)M, w_slots, c_slots, (uint32_t)sl.win_cap, c_len, 1u, w_floor, 1.0f / std::sqrt((float)HEAD_DIM)};
                    mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, sl.kv_win[l].gpu_addr);
                    mm_argtable_set_addr(at, 2, (c_len > 0u) ? sl.kv_comp[cur_kv_src].gpu_addr : sl.kv_win[l].gpu_addr);
                    mm_argtable_set_addr(at, 3, q_pos_buf.gpu_addr);
                    mm_argtable_set_addr(at, 4, ci_buf.gpu_addr);
                    mm_argtable_set_addr(at, 5, blk.attn_sink.gpu_addr);
                    mm_argtable_set_addr(at, 6, cos_attn);
                    mm_argtable_set_addr(at, 7, sin_attn);
                    mm_argtable_set_addr(at, 8, attn_out_q.gpu_addr);
                    mm_argtable_set_addr(at, 9, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 64u, (uint32_t)M, 1, 32, 1, 1);
                    mm_enc_barrier(ctx);
                } else {
                    // 100% R-invariant Split-K CSA2: fixed W_slots=128 locks split boundaries across R=1..6 & c1..c8!
                    uint32_t w_sk = (uint32_t)SWA_WIN;
                    uint32_t n_splits = std::min(10u, 2u + (c_slots + 63u) / 64u);
                    mm_enc_set_pipeline(ctx, p_csa2_splitk);
                    CSA2AttnParams p{(uint32_t)M, w_sk, c_slots, (uint32_t)sl.win_cap, c_len, n_splits, w_floor, 1.0f / std::sqrt((float)HEAD_DIM)};
                    mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, sl.kv_win[l].gpu_addr);
                    mm_argtable_set_addr(at, 2, (c_len > 0u) ? sl.kv_comp[cur_kv_src].gpu_addr : sl.kv_win[l].gpu_addr);
                    mm_argtable_set_addr(at, 3, q_pos_buf.gpu_addr);
                    mm_argtable_set_addr(at, 4, ci_buf.gpu_addr);
                    mm_argtable_set_addr(at, 5, attn_partial_buf.gpu_addr);
                    mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 16u, (uint32_t)M, n_splits, 128, 1, 1);
                    mm_enc_barrier(ctx);

                    mm_enc_set_pipeline(ctx, p_csa2_merge);
                    CSA2MergeParams mp{(uint32_t)M, 0u, n_splits};
                    mm_argtable_set_addr(at, 0, attn_partial_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, blk.attn_sink.gpu_addr);
                    mm_argtable_set_addr(at, 2, cos_attn);
                    mm_argtable_set_addr(at, 3, sin_attn);
                    mm_argtable_set_addr(at, 4, attn_out_q.gpu_addr);
                    mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &mp, sizeof(mp)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 256u, (uint32_t)M, 1, 128, 1, 1);
                    mm_enc_barrier(ctx);
                }
            } else {
                // One-shot exact pre-dequant of active kv_win rows (~0.009 ms) + kv_comp once per KV source!
                int win_lo_min = std::max((int)w_floor, start_cur - 127);
                int win_n_deq  = std::min(sl.win_cap, (start_cur + M) - win_lo_min);
                if (win_n_deq > 0) {
                    mm_enc_set_pipeline(ctx, p_deq_kv_win);
                    DequantKVParams dp{(uint32_t)win_n_deq, (uint32_t)(win_lo_min % sl.win_cap), (uint32_t)sl.win_cap};
                    mm_argtable_set_addr(at, 0, sl.kv_win[l].gpu_addr);
                    mm_argtable_set_addr(at, 1, kv_win_bf16.gpu_addr);
                    mm_argtable_set_addr(at, 2, mm_push_constants(ctx, &dp, sizeof(dp)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 1u, (uint32_t)win_n_deq, 1, 128, 1, 1);
                }
                bool use_h64 = (M > 64);
                // Move 37 R9: 16-SG FP4 Flash CSA2 reads native kv_comp_raw directly (skips p_deq_kv_comp, full speed to 256K!)
                bool use_comp_bf = (!use_h64) && (c_len > 0u && c_len <= 65536u) && !diag_no_comp_bf16;
                if (use_comp_bf && comp_bf16_src != cur_kv_src) {
                    mm_enc_set_pipeline(ctx, p_deq_kv_comp);
                    DequantKVParams dp{c_len, 0u, 0u};
                    mm_argtable_set_addr(at, 0, sl.kv_comp[cur_kv_src].gpu_addr);
                    mm_argtable_set_addr(at, 1, kv_comp_bf16.gpu_addr);
                    mm_argtable_set_addr(at, 2, mm_push_constants(ctx, &dp, sizeof(dp)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 1u, c_len, 1, 128, 1, 1);
                    comp_bf16_src = cur_kv_src;
                }
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, use_h64 ? p_csa2_flash_r9_fp4 : p_csa2_flash_nax);
                CSA2NaxParams p{(uint32_t)M, 0u, w_slots, c_slots, (uint32_t)sl.win_cap, c_len, use_comp_bf ? 1u : 0u, w_floor, 1.0f / std::sqrt((float)HEAD_DIM)};
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, kv_win_bf16.gpu_addr);
                mm_argtable_set_addr(at, 2, kv_comp_bf16.gpu_addr);
                mm_argtable_set_addr(at, 3, q_pos_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, ci_buf.gpu_addr);
                mm_argtable_set_addr(at, 5, blk.attn_sink.gpu_addr);
                mm_argtable_set_addr(at, 6, cos_attn);
                mm_argtable_set_addr(at, 7, sin_attn);
                mm_argtable_set_addr(at, 8, attn_out_q.gpu_addr);
                mm_argtable_set_addr(at, 9, (c_len > 0u) ? sl.kv_comp[cur_kv_src].gpu_addr : sl.kv_win[l].gpu_addr);
                mm_argtable_set_addr(at, 10, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, use_h64 ? 1u : 2u, (uint32_t)M, 1, use_h64 ? 512u : 256u, 1, 1);
                mm_enc_barrier(ctx);
            }

            // 8. Grouped wo_a (fused GEMV M<=8, Split-K=2 NAX+fused quant 9..32, BM128 NAX M>32!) -> wo_b
            enc_woa_quant(attn_out_q.gpu_addr, blk.wo_a_mx, woa_out_q.gpu_addr, (uint32_t)M);
            enc_mxfp8(woa_out_q.gpu_addr, blk.wo_b, wob_out.gpu_addr, (uint32_t)M, H_DIM, O_TOTAL);
            mm_enc_barrier(ctx);

            // 9. hc_post (attn) -> h_buf[h_next]
            // Move 37 R10: For M >= 128, fuse Attn hc_post + FFN hc_mix in 1 single-pass 6.0 KiB NAX kernel (-16.4% mHC & -40 barriers!)
            bool fused_ffn_hc = (M >= 128) && !diag_no_hc_nax;
            if (fused_ffn_hc) {
                enc_hc_post_mix_r10(wob_out.gpu_addr, h_buf[h_cur].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr,
                                    h_buf[h_next].gpu_addr, blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base,
                                    pre_buf[h_cur].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr, (uint32_t)M);
                mm_enc_barrier(ctx);
            } else {
                mm_enc_set_pipeline(ctx, p_hc_post);
                HCPostParams p{(uint32_t)M, H_DIM};
                mm_argtable_set_addr(at, 0, wob_out.gpu_addr);
                mm_argtable_set_addr(at, 1, h_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 2, post_buf.gpu_addr);
                mm_argtable_set_addr(at, 3, comb_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, h_buf[h_next].gpu_addr);
                mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H_DIM + 255u) / 256u, (uint32_t)M, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            if (debug_norms && (l == 1 || l == 26)) {
                submit_cb();
                auto norm_bf16 = [](const void* ptr, int n) {
                    const uint16_t* p = (const uint16_t*)ptr;
                    double s = 0; for (int i = 0; i < n; ++i) { float v = ModelWeights::bf16_to_f32(p[i]); s += (double)v*v; }
                    return std::sqrt(s);
                };
                printf("  [DEBUG L%d ATTN] qa=%.5f kvi=%.5f qr_q=%.5f q=%.5f attn_out_q=%.5f wob=%.5f\n", l,
                       norm_bf16((uint16_t*)qa_buf.cpu_ptr + (M - 1) * Q_LORA_RANK, Q_LORA_RANK),
                       norm_bf16((uint16_t*)kvi_buf.cpu_ptr + (M - 1) * HEAD_DIM, HEAD_DIM),
                       norm_bf16((uint16_t*)qr_q_buf.cpu_ptr + (M - 1) * Q_LORA_RANK, Q_LORA_RANK),
                       norm_bf16((uint16_t*)q_buf.cpu_ptr + (M - 1) * N_HEADS * HEAD_DIM, N_HEADS * HEAD_DIM),
                       norm_bf16((uint16_t*)attn_out_q.cpu_ptr + (M - 1) * N_HEADS * HEAD_DIM, N_HEADS * HEAD_DIM),
                       norm_bf16((uint16_t*)wob_out.cpu_ptr + (M - 1) * H_DIM, H_DIM));
                mm_cmd_begin(ctx);
                mm_enc_begin(ctx);
            }
            h_cur = h_next;
            h_next = 1 - h_cur;

            // --- MoE FFN SUBLAYER ---
            // 10. Overlapped hc_mix (already fused for M>=128!) + hc_pre_norm_quant
            bool use_hc_nax_ffn = fused_ffn_hc;
            if (!fused_ffn_hc) {
                enc_hc_mixes_part(h_buf[h_cur].gpu_addr, blk.hc_ffn_fn, (uint32_t)M);
            }
            {
                mm_enc_set_pipeline(ctx, p_hc_pre_norm);
                HCPreNormParams p{(uint32_t)M, H_DIM, NORM_EPS, 1u};
                mm_argtable_set_addr(at, 0, h_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 1, pre_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 2, blk.ffn_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, x_norm_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, x_q_buf.gpu_addr);
                mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (uint32_t)M, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }

            // 12. Overlapped hc_mixes_finish (M<128 only) + MoE Gate + Shared Expert
            if (!use_hc_nax_ffn) {
                enc_hc_mixes_finish(blk.hc_ffn_scale, blk.hc_ffn_base,
                                    pre_buf[h_next].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr, (uint32_t)M);
            }

            const bool use_vl_gate = has_vl_mask && blk.has_gate_bias_vl;
            if (M <= 64) {
                // Launch moe_gate AND high-occupancy shared_w1/shared_w3 IN PARALLEL!
                if (M <= 32) {
                    if (use_vl_gate) {
                        enc_moe_gate_scores_vl(x_norm_buf.gpu_addr, blk.gate_w, blk.gate_bias, blk.gate_bias_vl,
                                               image_mask_buf.gpu_addr, (uint32_t)M, N_EXPERTS, TOP_K);
                    } else {
                        enc_moe_gate_scores_only(x_norm_buf.gpu_addr, blk.gate_w, blk.gate_bias, (uint32_t)M, N_EXPERTS, TOP_K);
                    }
                } else {
                    if (use_vl_gate) {
                        enc_moe_gate_vl(x_norm_buf.gpu_addr, blk.gate_w, blk.gate_bias, blk.gate_bias_vl,
                                        image_mask_buf.gpu_addr, (uint32_t)M, N_EXPERTS, TOP_K);
                    } else {
                        enc_moe_gate(x_norm_buf.gpu_addr, blk.gate_w, blk.gate_bias, (uint32_t)M, N_EXPERTS, TOP_K);
                    }
                }
                enc_mxfp8_pair(x_q_buf.gpu_addr,
                               blk.shared_w1, shared_inter_buf.gpu_addr, MOE_INTER,
                               blk.shared_w3, shared_up_buf.gpu_addr,    MOE_INTER,
                               (uint32_t)M, H_DIM);
                mm_enc_barrier(ctx);

                // Launch fused moe_gate_topk_group (M<=32) or moe_group_wide (33..64) AND SwiGLU+quant IN PARALLEL!
                if (M <= 32) {
                    enc_moe_gate_topk_group((uint32_t)M, N_EXPERTS, TOP_K);
                } else {
                    mm_enc_set_pipeline(ctx, p_moe_group_wide);
                    MoEGroupParams gp{(uint32_t)M, TOP_K, N_EXPERTS, MOE_INTER / 32u, H_DIM / 8u, ROUTE_SCALE};
                    mm_argtable_set_addr(at, 0, topk_ids_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, n_uniq_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, uniq_exp_buf.gpu_addr);
                    mm_argtable_set_addr(at, 3, uniq_start_buf.gpu_addr);
                    mm_argtable_set_addr(at, 4, uniq_cnt_buf.gpu_addr);
                    mm_argtable_set_addr(at, 5, pair_tok_buf.gpu_addr);
                    mm_argtable_set_addr(at, 6, pair_slot_buf.gpu_addr);
                    mm_argtable_set_addr(at, 7, indirect_w13_buf.gpu_addr);
                    mm_argtable_set_addr(at, 8, indirect_w2_buf.gpu_addr);
                    mm_argtable_set_addr(at, 9, mm_push_constants(ctx, &gp, sizeof(gp)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                }
                {
                    mm_enc_set_pipeline(ctx, p_swiglu_pre);
                    SwiGLUPrefillParams sp{(uint32_t)M, MOE_INTER, 0u, SWIGLU_LIMIT};
                    mm_argtable_set_addr(at, 0, shared_inter_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, shared_up_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, topk_w_buf.gpu_addr);
                    mm_argtable_set_addr(at, 3, shared_inter_buf.gpu_addr);
                    mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &sp, sizeof(sp)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, ((uint32_t)M * MOE_INTER + 255u) / 256u, 1, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx);

                // Launch shared_w2 IN PARALLEL with routed experts w13 (saves 40 barriers!)
                uint32_t sw2_sk = 1u;
                enc_mxfp8_launch(shared_inter_buf.gpu_addr, blk.shared_w2, shared_out_buf.gpu_addr, (uint32_t)M, H_DIM, MOE_INTER, 0, sw2_sk);

                // Coalesced Indirect MXFP4 Routed Experts (dedicated M=1 b1 kernel or 3-pick <=64-reg coalesced!)
                {
                    mm_enc_set_pipeline(ctx, (M == 1) ? p_moe_w13_b1 : p_moe_w13_c);
                    MoEMxFP4Params p{(uint32_t)M, TOP_K, MOE_INTER, H_DIM, SWIGLU_LIMIT};
                    mm_argtable_set_addr(at, 0, x_q_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, blk.experts_w1.w.gpu_addr);
                    mm_argtable_set_addr(at, 2, blk.experts_w1.s.gpu_addr);
                    mm_argtable_set_addr(at, 3, blk.experts_w3.w.gpu_addr);
                    mm_argtable_set_addr(at, 4, blk.experts_w3.s.gpu_addr);
                    mm_argtable_set_addr(at, 5, topk_w_buf.gpu_addr);
                    mm_argtable_set_addr(at, 6, n_uniq_buf.gpu_addr);
                    mm_argtable_set_addr(at, 7, uniq_exp_buf.gpu_addr);
                    mm_argtable_set_addr(at, 8, uniq_start_buf.gpu_addr);
                    mm_argtable_set_addr(at, 9, uniq_cnt_buf.gpu_addr);
                    mm_argtable_set_addr(at, 10, pair_tok_buf.gpu_addr);
                    mm_argtable_set_addr(at, 11, pair_slot_buf.gpu_addr);
                    mm_argtable_set_addr(at, 12, moe_inter_buf.gpu_addr);
                    mm_argtable_set_addr(at, 13, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, indirect_w13_buf.gpu_addr, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
                if (sw2_sk > 1u) {
                    enc_splitk_reduce(0, shared_out_buf.gpu_addr, (uint32_t)M * H_DIM, sw2_sk, 0u);
                }
                {
                    mm_enc_set_pipeline(ctx, (M == 1) ? p_moe_w2_b1 : p_moe_w2_c);
                    MoEMxFP4Params p{(uint32_t)M, TOP_K, H_DIM, MOE_INTER, 0.0f};
                    mm_argtable_set_addr(at, 0, moe_inter_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, blk.experts_w2.w.gpu_addr);
                    mm_argtable_set_addr(at, 2, blk.experts_w2.s.gpu_addr);
                    mm_argtable_set_addr(at, 3, n_uniq_buf.gpu_addr);
                    mm_argtable_set_addr(at, 4, uniq_exp_buf.gpu_addr);
                    mm_argtable_set_addr(at, 5, uniq_start_buf.gpu_addr);
                    mm_argtable_set_addr(at, 6, uniq_cnt_buf.gpu_addr);
                    mm_argtable_set_addr(at, 7, pair_tok_buf.gpu_addr);
                    mm_argtable_set_addr(at, 8, pair_slot_buf.gpu_addr);
                    mm_argtable_set_addr(at, 9, moe_routed_buf.gpu_addr);
                    mm_argtable_set_addr(at, 10, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, indirect_w2_buf.gpu_addr, 128, 1, 1);
                    mm_enc_barrier(ctx);
                }
            } else {
                // Move 37 R7 Prefill MoE (M > 64):
                // - Fused Padded BK=128 Shared W1+W3+SwiGLU+act_quant (reads x_q_buf ONCE, ZERO shared_up_buf!)
                // - Fine-Grained 8-Bucket MXFP4 NAX (BM in {16,32,48,64,80,96,112,128}, unified BK=128 LDS=136,
                //   uint4 TG stores, no-live-prefetch low-reg loop, bfloat4 W2 epilogue -> -11.1% 4K / -9.4% 8K!)
                if (use_vl_gate) {
                    enc_moe_gate_vl(x_norm_buf.gpu_addr, blk.gate_w, blk.gate_bias, blk.gate_bias_vl,
                                    image_mask_buf.gpu_addr, (uint32_t)M, N_EXPERTS, TOP_K);
                } else {
                    enc_moe_gate(x_norm_buf.gpu_addr, blk.gate_w, blk.gate_bias, (uint32_t)M, N_EXPERTS, TOP_K);
                }
                {
                    bool use_bm64_sh = (M <= 256);
                    mm_enc_set_pipeline(ctx, use_bm64_sh ? p_shared_w13_nax_r10_bm64 : p_shared_w13_nax_bk128);
                    SharedW13Bk128Params sp{(uint32_t)M, MOE_INTER, H_DIM, SWIGLU_LIMIT};
                    mm_argtable_set_addr(at, 0, x_q_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, blk.shared_w1.w.gpu_addr);
                    mm_argtable_set_addr(at, 2, blk.shared_w1.s.gpu_addr);
                    mm_argtable_set_addr(at, 3, blk.shared_w3.w.gpu_addr);
                    mm_argtable_set_addr(at, 4, blk.shared_w3.s.gpu_addr);
                    mm_argtable_set_addr(at, 5, shared_inter_buf.gpu_addr);
                    mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &sp, sizeof(sp)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, MOE_INTER / 32u, use_bm64_sh ? (((uint32_t)M + 63u) / 64u) : (((uint32_t)M + 127u) / 128u), 1, 128, 1, 1);
                }
                mm_enc_barrier(ctx);
                // Overlap shared_w2 with 8-bucket builder!
                uint32_t sw2_sk = 1u;
                enc_mxfp8_launch(shared_inter_buf.gpu_addr, blk.shared_w2, shared_out_buf.gpu_addr, (uint32_t)M, H_DIM, MOE_INTER, 0, sw2_sk, false);
                {
                    mm_enc_set_pipeline(ctx, p_moe_build_bkt8);
                    MoEBucketBuildParams p{(uint32_t)M, TOP_K, N_EXPERTS, MOE_INTER / 32u, H_DIM / 64u};
                    mm_argtable_set_addr(at, 0, topk_ids_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, uniq_exp_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, uniq_start_buf.gpu_addr);
                    mm_argtable_set_addr(at, 3, uniq_cnt_buf.gpu_addr);
                    mm_argtable_set_addr(at, 4, pair_tok_buf.gpu_addr);
                    mm_argtable_set_addr(at, 5, pair_slot_buf.gpu_addr);
                    mm_argtable_set_addr(at, 6, indirect_w13_buf.gpu_addr);
                    mm_argtable_set_addr(at, 7, indirect_w2_buf.gpu_addr);
                    mm_argtable_set_addr(at, 8, n_uniq_buf.gpu_addr);
                    mm_argtable_set_addr(at, 9, moe_inv_buf.gpu_addr);
                    mm_argtable_set_addr(at, 10, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
                {
                    // Move 37 R9: Token-Major Read-Once Scatter (-27.8% @ 8K, 6x fewer x_q_buf reads!)
                    mm_enc_set_pipeline(ctx, p_moe_scatter_r9);
                    MoEScatterR9Params sp{(uint32_t)M, H_DIM, TOP_K};
                    mm_argtable_set_addr(at, 0, x_q_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, moe_inv_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_x_sorted_h.gpu_addr);
                    mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &sp, sizeof(sp)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (uint32_t)M, 1u, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
                if (sw2_sk > 1u) {
                    enc_splitk_reduce(0, shared_out_buf.gpu_addr, (uint32_t)M * H_DIM, sw2_sk, 0u);
                }
                {
                    MoeW13Bk128Params p13{MOE_INTER, H_DIM, SWIGLU_LIMIT, 0u};
                    uint64_t p13_addr = mm_push_constants(ctx, &p13, sizeof(p13));
                    for (int bkt = 7; bkt >= 0; --bkt) {
                        mm_enc_set_pipeline(ctx, p_moe_w13_r7[bkt]);
                        mm_argtable_set_addr(at, 0, moe_x_sorted_h.gpu_addr);
                        mm_argtable_set_addr(at, 1, blk.experts_w1.w.gpu_addr);
                        mm_argtable_set_addr(at, 2, blk.experts_w1.s.gpu_addr);
                        mm_argtable_set_addr(at, 3, blk.experts_w3.w.gpu_addr);
                        mm_argtable_set_addr(at, 4, blk.experts_w3.s.gpu_addr);
                        mm_argtable_set_addr(at, 5, topk_w_buf.gpu_addr);
                        mm_argtable_set_addr(at, 6, uniq_exp_buf.gpu_addr   + (size_t)bkt * 512u * 4u);
                        mm_argtable_set_addr(at, 7, uniq_start_buf.gpu_addr + (size_t)bkt * 512u * 4u);
                        mm_argtable_set_addr(at, 8, uniq_cnt_buf.gpu_addr   + (size_t)bkt * 512u * 4u);
                        mm_argtable_set_addr(at, 9, pair_slot_buf.gpu_addr);
                        mm_argtable_set_addr(at, 10, moe_inter_buf.gpu_addr);
                        mm_argtable_set_addr(at, 11, n_uniq_buf.gpu_addr + (size_t)bkt * 4u);
                        mm_argtable_set_addr(at, 12, p13_addr);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, indirect_w13_buf.gpu_addr + (size_t)bkt * 16u, 128u, 1, 1);
                    }
                    mm_enc_barrier(ctx);
                }
                {
                    MoeW13Bk128Params p2{H_DIM, MOE_INTER, 0.0f, 0u};
                    uint64_t p2_addr = mm_push_constants(ctx, &p2, sizeof(p2));
                    for (int bkt = 7; bkt >= 0; --bkt) {
                        mm_enc_set_pipeline(ctx, p_moe_w2_r7[bkt]);
                        mm_argtable_set_addr(at, 0, moe_inter_buf.gpu_addr);
                        mm_argtable_set_addr(at, 1, blk.experts_w2.w.gpu_addr);
                        mm_argtable_set_addr(at, 2, blk.experts_w2.s.gpu_addr);
                        mm_argtable_set_addr(at, 3, uniq_exp_buf.gpu_addr   + (size_t)bkt * 512u * 4u);
                        mm_argtable_set_addr(at, 4, uniq_start_buf.gpu_addr + (size_t)bkt * 512u * 4u);
                        mm_argtable_set_addr(at, 5, uniq_cnt_buf.gpu_addr   + (size_t)bkt * 512u * 4u);
                        mm_argtable_set_addr(at, 6, moe_routed_buf.gpu_addr);
                        mm_argtable_set_addr(at, 7, n_uniq_buf.gpu_addr + (size_t)bkt * 4u);
                        mm_argtable_set_addr(at, 8, p2_addr);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, indirect_w2_buf.gpu_addr + (size_t)bkt * 16u, 128u, 1, 1);
                    }
                    mm_enc_barrier(ctx);
                }
            }

            // 13. Combine routed + shared + hc_post -> h_buf[h_next] (sorted coalesced gather for M>64!)
            if (M > 64) {
                mm_enc_set_pipeline(ctx, p_moe_combine_sorted_r6);
                MoECombineParams p{(uint32_t)M, H_DIM, TOP_K};
                mm_argtable_set_addr(at, 0, moe_routed_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, shared_out_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, h_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 3, post_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, comb_buf.gpu_addr);
                mm_argtable_set_addr(at, 5, moe_inv_buf.gpu_addr);
                mm_argtable_set_addr(at, 6, h_buf[h_next].gpu_addr);
                mm_argtable_set_addr(at, 7, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, H_DIM / 1024u, (uint32_t)M, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            } else {
                mm_enc_set_pipeline(ctx, p_moe_combine);
                MoECombineParams p{(uint32_t)M, H_DIM, TOP_K};
                mm_argtable_set_addr(at, 0, moe_routed_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, shared_out_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, h_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 3, post_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, comb_buf.gpu_addr);
                mm_argtable_set_addr(at, 5, h_buf[h_next].gpu_addr);
                mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H_DIM + 255u) / 256u, (uint32_t)M, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            if (debug_norms && (l == 1 || l == 26)) {
                submit_cb();
                auto norm_bf16 = [](const void* ptr, int n) {
                    const uint16_t* p = (const uint16_t*)ptr;
                    double s = 0; for (int i = 0; i < n; ++i) { float v = ModelWeights::bf16_to_f32(p[i]); s += (double)v*v; }
                    return std::sqrt(s);
                };
                printf("  [DEBUG L%d ATTN] qa=%.5f kvi=%.5f qr_q=%.5f q=%.5f attn_out_q=%.5f wob=%.5f\n", l,
                       norm_bf16((uint16_t*)qa_buf.cpu_ptr + (M - 1) * Q_LORA_RANK, Q_LORA_RANK),
                       norm_bf16((uint16_t*)kvi_buf.cpu_ptr + (M - 1) * HEAD_DIM, HEAD_DIM),
                       norm_bf16((uint16_t*)qr_q_buf.cpu_ptr + (M - 1) * Q_LORA_RANK, Q_LORA_RANK),
                       norm_bf16((uint16_t*)q_buf.cpu_ptr + (M - 1) * N_HEADS * HEAD_DIM, N_HEADS * HEAD_DIM),
                       norm_bf16((uint16_t*)attn_out_q.cpu_ptr + (M - 1) * N_HEADS * HEAD_DIM, N_HEADS * HEAD_DIM),
                       norm_bf16((uint16_t*)wob_out.cpu_ptr + (M - 1) * H_DIM, H_DIM));
                mm_cmd_begin(ctx);
                mm_enc_begin(ctx);
            }
            h_cur = h_next;
            if (debug_norms && (l == 0 || l == 1 || l == 2 || l == 14 || l == 20 || l >= 24)) {
                submit_cb();
                const uint16_t* hp = (const uint16_t*)h_buf[h_cur].cpu_ptr + (size_t)(M - 1) * 4u * H_DIM;
                double sq = 0.0;
                for (int i = 0; i < 4 * H_DIM; ++i) {
                    float v = ModelWeights::bf16_to_f32(hp[i]);
                    sq += (double)v * (double)v;
                }
                const float* pp = (const float*)pre_buf[h_cur].cpu_ptr + (size_t)(M - 1) * 4u;
                printf("  [DEBUG] L%2d after_block last_norm=%.5f pre=[%.4f, %.4f, %.4f, %.4f]\n",
                       l, std::sqrt(sq), pp[0], pp[1], pp[2], pp[3]);
                mm_cmd_begin(ctx);
                mm_enc_begin(ctx);
            }
        }

        // Step B: Final RMSNorm(hc_pre(h, pre)) + exact BF16 lm_head (ONLY when compute_logits && !skip_decoder!)
        int n_logit_rows = 0;
        if (compute_logits && !skip_decoder) {
            {
                mm_enc_set_pipeline(ctx, p_hc_pre_norm);
                HCPreNormParams p{(uint32_t)M, H_DIM, NORM_EPS, 0u};
                mm_argtable_set_addr(at, 0, h_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 1, pre_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 2, W.final_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, final_h_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, final_h_buf.gpu_addr);
                mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (uint32_t)M, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            n_logit_rows = logits_all ? M : 1;
            uint64_t x_lg = final_h_buf.gpu_addr + (logits_all ? 0ull : (size_t)(M - 1) * H_DIM * 2u);
            enc_bf16(x_lg, W.lm_head.gpu_addr, logits_buf.gpu_addr, (uint32_t)n_logit_rows, VOCAB_SIZE, H_DIM, 1u, 1.0f);
            if (row_inv_temps) {
                enc_post_logits_sample(n_logit_rows, row_inv_temps);
            }
        }

        auto t_gpu0 = std::chrono::steady_clock::now();
        submit_cb();
        double ms_gpu = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gpu0).count();
        sl.pos = start + M_orig;
        static bool trace_spike = (std::getenv("DS41_TRACE_C1") != nullptr);
        if (trace_spike && M_orig <= 16) {
            double ms_tot = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_fwd0).count();
            if (ms_tot > 80.0) {
                fprintf(stderr, "[SPIKE M=%d pos=%d] total=%.1fms eng0=%.1fms eng1=%.1fms gpu=%.1fms\n",
                        M_orig, start, ms_tot, ms_eng0, ms_eng1, ms_gpu);
            }
        }
        if (prof_prefill && M_orig > 16) {
            double ms_tot = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_fwd0).count();
            printf("  [CHUNK start=%5d M=%4d skip_dec=%d tail=%3d] total=%.1fms (eng0=%.1fms, eng1_wait=%.1fms, gpu+other=%.1fms)\n",
                   start, M_orig, skip_decoder ? 1 : 0, ced_tail, ms_tot, ms_eng0, ms_eng1, ms_tot - ms_eng0);
        }

        if (compute_logits && !skip_decoder && out_logits) {
            std::memcpy(out_logits, logits_buf.cpu_ptr, (size_t)n_logit_rows * VOCAB_SIZE * sizeof(float));
        }
        return true;
    }

    // High-throughput CED chunked prefill (4096-tok chunks, skips L21..39 on cache-only chunks!)
    // When defer_dspark=true: does NOT run dspark_append_context before returning (emits TTFT tok0 first!),
    // and records `last_prefill_tail_rows` / `last_prefill_tail_start` so caller can save dual checkpoints + append DSpark AFTER TTFT!
    bool prefill_slot(int slot, const int32_t* tokens, int total_len,
                      bool capture_dspark, float* out_logits, bool use_ced = true,
                      bool defer_dspark = false, int ced_tail_override = 0,
                      const float* last_row_inv_temp = nullptr, int init_dec_floor = 0) {
        if (total_len <= 0) return false;
        int want_tail = (ced_tail_override > 0) ? ced_tail_override : SWA_WIN;
        int min_last_chunk = std::max(256, want_tail + 32);
        int off = 0;
        bool had_ced_skip = false;
        int dec_floor = init_dec_floor;
        last_prefill_tail_rows = 0;
        last_prefill_tail_start = slots[slot].pos;
        // Optional env override for asymmetric Chunk-0 ramp-up (default 0: minimizes MoE weight passes!)
        static int ramp0_cfg = []() {
            const char* e = std::getenv("DS41_RAMP_CHUNK0");
            return e ? std::atoi(e) : 0;
        }();
        ensure_slot_allocated(slot);
        const int slot_max_m = std::min(MAX_M, std::max(512, slots[slot].win_cap - SWA_WIN));
        auto pick_chunk = [&](int cur_off) -> int {
            int rem = total_len - cur_off;
            if (rem <= 0) return 0;
            if (use_ced && cur_off == 0 && ramp0_cfg > 0 && rem > (ramp0_cfg + min_last_chunk)) {
                int r0 = (ramp0_cfg & ~1);
                if (r0 >= 512 && r0 < slot_max_m) return r0;
            }
            int c = std::min(rem, slot_max_m);
            if (use_ced && rem > slot_max_m && (rem - c) < min_last_chunk) {
                c = rem - min_last_chunk;
            }
            return c;
        };
        while (off < total_len) {
            int chunk = pick_chunk(off);
            bool is_last = (off + chunk >= total_len);
            bool skip_dec = use_ced && !is_last && ((total_len - (off + chunk)) >= want_tail);
            if (skip_dec) {
                had_ced_skip = true;
            } else if (had_ced_skip) {
                dec_floor = slots[slot].pos;
                had_ced_skip = false;
            }
            int next_off = off + chunk;
            int next_chunk = (next_off < total_len) ? pick_chunk(next_off) : 0;
            int tail_use = (use_ced && is_last && chunk >= 2 * want_tail) ? want_tail : 0;
            int chunk_start_pos = slots[slot].pos;
            if (!forward_slot(slot, tokens + off, chunk, is_last, false,
                              is_last && capture_dspark, false,
                              is_last ? out_logits : nullptr,
                              skip_dec, dec_floor,
                              (next_chunk > 0) ? (tokens + next_off) : nullptr, next_chunk,
                              tail_use,
                              is_last ? last_row_inv_temp : nullptr)) {
                return false;
            }
            if (is_last) {
                last_prefill_tail_rows  = (tail_use > 0) ? tail_use : chunk;
                last_prefill_tail_start = (tail_use > 0) ? (chunk_start_pos + chunk - tail_use) : chunk_start_pos;
                if (capture_dspark && !defer_dspark) {
                    if (tail_use > 0) {
                        slots[slot].dspark_offset += (chunk - tail_use);
                        dspark_append_context(slot, tail_use);
                    } else {
                        dspark_append_context(slot, chunk);
                    }
                } else if (capture_dspark && defer_dspark && tail_use > 0) {
                    slots[slot].dspark_offset += (chunk - tail_use);
                }
            } else if (capture_dspark && !skip_dec) {
                dspark_append_context(slot, chunk);
            } else if (capture_dspark && skip_dec) {
                slots[slot].dspark_offset += chunk;
            }
            off += chunk;
        }
        return true;
    }

    // Multimodal chunked prefill: scatters BF16 vision embeddings into mHC streams,
    // masks Engram out (engram_mask = ~image_mask), and uses ffn.gate.bias_vl on image tokens!
    bool prefill_embeds_slot(int slot, const int32_t* tokens, int total_len,
                             const std::vector<int32_t>& mm_positions,
                             const std::vector<uint16_t>& mm_embeds_bf16,
                             const std::vector<uint8_t>& mm_token_types,
                             bool capture_dspark, float* out_logits, bool use_ced = true,
                             bool defer_dspark = false, int ced_tail_override = 0,
                             const float* last_row_inv_temp = nullptr) {
        if (total_len <= 0) return false;
        // Build per-token image_mask [total_len]: 1 where mm_token_types[i] == 1 (MM_TYPE_IMAGE)
        std::vector<uint8_t> full_image_mask((size_t)total_len, 0u);
        if (mm_token_types.size() == (size_t)total_len) {
            for (int i = 0; i < total_len; ++i) {
                full_image_mask[(size_t)i] = (mm_token_types[(size_t)i] == 1u) ? 1u : 0u;
            }
        } else {
            for (int32_t pos : mm_positions) {
                if (pos >= 0 && pos < total_len) full_image_mask[(size_t)pos] = 1u;
            }
        }

        // Build position -> index map for fast chunk slicing (handles any ordering cleanly!)
        std::vector<int32_t> pos_to_mm_idx((size_t)total_len, -1);
        for (size_t k = 0; k < mm_positions.size(); ++k) {
            int32_t p = mm_positions[k];
            if (p >= 0 && p < total_len) pos_to_mm_idx[(size_t)p] = (int32_t)k;
        }

        int want_tail = (ced_tail_override > 0) ? ced_tail_override : SWA_WIN;
        int min_last_chunk = std::max(256, want_tail + 32);
        int off = 0;
        bool had_ced_skip = false;
        int dec_floor = 0;
        last_prefill_tail_rows = 0;
        last_prefill_tail_start = slots[slot].pos;

        ensure_slot_allocated(slot);
        const int slot_max_m = std::min(MAX_M, std::max(512, slots[slot].win_cap - SWA_WIN));
        auto pick_chunk = [&](int cur_off) -> int {
            int rem = total_len - cur_off;
            if (rem <= 0) return 0;
            int c = std::min(rem, slot_max_m);
            if (use_ced && rem > slot_max_m && (rem - c) < min_last_chunk) {
                c = rem - min_last_chunk;
            }
            return c;
        };

        std::vector<int32_t> chunk_local_pos;
        std::vector<uint16_t> chunk_embeds;
        while (off < total_len) {
            int chunk = pick_chunk(off);
            bool is_last = (off + chunk >= total_len);
            bool skip_dec = use_ced && !is_last && ((total_len - (off + chunk)) >= want_tail);
            if (skip_dec) {
                had_ced_skip = true;
            } else if (had_ced_skip) {
                dec_floor = slots[slot].pos;
                had_ced_skip = false;
            }
            int next_off = off + chunk;
            int next_chunk = (next_off < total_len) ? pick_chunk(next_off) : 0;
            int tail_use = (use_ced && is_last && chunk >= 2 * want_tail) ? want_tail : 0;
            int chunk_start_pos = slots[slot].pos;

            chunk_local_pos.clear();
            chunk_embeds.clear();
            for (int i = 0; i < chunk; ++i) {
                int32_t mi = pos_to_mm_idx[(size_t)(off + i)];
                if (mi >= 0) chunk_local_pos.push_back(i);
            }
            if (!chunk_local_pos.empty()) {
                chunk_embeds.resize(chunk_local_pos.size() * (size_t)H_DIM);
                for (size_t k = 0; k < chunk_local_pos.size(); ++k) {
                    int32_t mi = pos_to_mm_idx[(size_t)(off + chunk_local_pos[k])];
                    std::memcpy(chunk_embeds.data() + k * (size_t)H_DIM,
                                mm_embeds_bf16.data() + (size_t)mi * (size_t)H_DIM,
                                (size_t)H_DIM * sizeof(uint16_t));
                }
            }

            VLChunkInput vl_in;
            vl_in.image_mask      = full_image_mask.data() + off;
            vl_in.mm_embeds_bf16  = chunk_embeds.empty() ? nullptr : chunk_embeds.data();
            vl_in.mm_local_pos    = chunk_local_pos.empty() ? nullptr : chunk_local_pos.data();
            vl_in.n_mm            = (int)chunk_local_pos.size();
            vl_in.next_image_mask = (next_chunk > 0) ? (full_image_mask.data() + next_off) : nullptr;

            if (!forward_slot(slot, tokens + off, chunk, is_last, false,
                              is_last && capture_dspark, false,
                              is_last ? out_logits : nullptr,
                              skip_dec, dec_floor,
                              (next_chunk > 0) ? (tokens + next_off) : nullptr, next_chunk,
                              tail_use,
                              is_last ? last_row_inv_temp : nullptr,
                              &vl_in)) {
                return false;
            }
            if (is_last) {
                last_prefill_tail_rows  = (tail_use > 0) ? tail_use : chunk;
                last_prefill_tail_start = (tail_use > 0) ? (chunk_start_pos + chunk - tail_use) : chunk_start_pos;
                if (capture_dspark && !defer_dspark) {
                    if (tail_use > 0) {
                        slots[slot].dspark_offset += (chunk - tail_use);
                        dspark_append_context(slot, tail_use);
                    } else {
                        dspark_append_context(slot, chunk);
                    }
                } else if (capture_dspark && defer_dspark && tail_use > 0) {
                    slots[slot].dspark_offset += (chunk - tail_use);
                }
            } else if (capture_dspark && !skip_dec) {
                dspark_append_context(slot, chunk);
            } else if (capture_dspark && skip_dec) {
                slots[slot].dspark_offset += chunk;
            }
            off += chunk;
        }
        return true;
    }

    // Exact O(1) rollback after DSpark verify: keep `keep_count` tokens (1 <= keep_count <= verify_len)
    void rollback_slot(int slot, int keep_count) {
        auto& sl = slots[slot];
        if (!sl.has_verify_stash) return;
        int end_pos = sl.pos_before + keep_count;
        sl.pos = end_pos;
        for (int k = 0; k < KV_SRC_COUNT; ++k) {
            int r = COMPRESS_RATIOS[KV_SRC_LAYERS[k]];
            sl.comp_len[k] = end_pos / r;
            if (r > 1 && (end_pos % 2) == 1) {
                int idx_in_stash = (sl.pos_before % 2) + keep_count - 1;
                std::memcpy(sl.comp_carry_kv[k].cpu_ptr,
                            (uint8_t*)sl.verify_comp_kv[k].cpu_ptr + (size_t)idx_in_stash * HEAD_DIM * sizeof(float),
                            HEAD_DIM * sizeof(float));
                std::memcpy(sl.comp_carry_g[k].cpu_ptr,
                            (uint8_t*)sl.verify_comp_g[k].cpu_ptr + (size_t)idx_in_stash * HEAD_DIM * sizeof(float),
                            HEAD_DIM * sizeof(float));
            }
        }
        if (engram.initialized) {
            // Recompute exact 3-token Engram history for the kept prefix!
            int64_t tmp_hist[3];
            std::vector<int64_t> dummy0((size_t)keep_count * 24), dummy1((size_t)keep_count * 24);
            engram.compute_hashes(sl.verify_toks.data(), keep_count, sl.engram_hist_before,
                                  dummy0.data(), dummy1.data(), tmp_hist);
            std::memcpy(sl.engram_hist, tmp_hist, sizeof(tmp_hist));
        }
        sl.has_verify_stash = false;
    }

    // Helper: encode DSpark context append into the CURRENT open Metal command buffer!
    // Uses `step_cos_c / step_sin_c` for append RoPE so it doesn't clobber `step_cos_l / step_sin_l` when fused with propose!
    void enc_dspark_append_slice(int slot, int tap_row_off, int n_rows) {
        if (n_rows <= 0) return;
        auto& sl = slots[slot];
        int skip = (n_rows > SWA_WIN) ? (n_rows - SWA_WIN) : 0;
        int take = n_rows - skip;
        int start = sl.dspark_offset + skip;
        std::memcpy(step_cos_c.cpu_ptr, cos_local_host.data() + (size_t)start * 32, (size_t)take * 32 * sizeof(float));
        std::memcpy(step_sin_c.cpu_ptr, sin_local_host.data() + (size_t)start * 32, (size_t)take * 32 * sizeof(float));

        uint64_t tap_src = dspark_tap_buf.gpu_addr + (size_t)(tap_row_off + skip) * 3u * H_DIM * 2u;
        enc_act_quant_fp8(tap_src, dspark_tap_q.gpu_addr, (uint32_t)take * 3u * H_DIM);
        mm_enc_barrier(ctx);
        enc_mxfp8(dspark_tap_q.gpu_addr, W.mtp0_main_proj, dspark_main_x.gpu_addr, (uint32_t)take, H_DIM, 3u * H_DIM);
        mm_enc_barrier(ctx);
        {
            mm_enc_set_pipeline(ctx, p_rmsnorm);
            HCPreNormParams p{(uint32_t)take, H_DIM, NORM_EPS, 0u};
            mm_argtable_set_addr(at, 0, dspark_main_x.gpu_addr);
            mm_argtable_set_addr(at, 1, W.mtp0_main_norm.gpu_addr);
            mm_argtable_set_addr(at, 2, dspark_main_x.gpu_addr);
            mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (uint32_t)take, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }
        enc_act_quant_fp8(dspark_main_x.gpu_addr, dspark_main_xq.gpu_addr, (uint32_t)take * H_DIM);
        mm_enc_barrier(ctx);

        for (int s = 0; s < N_MTP_LAYERS; ++s) {
            enc_mxfp8(dspark_main_xq.gpu_addr, W.mtp[s].wkv, kvi_buf.gpu_addr, (uint32_t)take, HEAD_DIM, H_DIM);
            mm_enc_barrier(ctx);
            mm_enc_set_pipeline(ctx, p_dspark_kv_app);
            DSparkKVAppendParams p{(uint32_t)take, (uint32_t)(start & 127), NORM_EPS};
            mm_argtable_set_addr(at, 0, kvi_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, W.mtp[s].kv_norm.gpu_addr);
            mm_argtable_set_addr(at, 2, step_cos_c.gpu_addr);
            mm_argtable_set_addr(at, 3, step_sin_c.gpu_addr);
            mm_argtable_set_addr(at, 4, sl.dspark_kv[s].gpu_addr);
            mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (uint32_t)take, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }
        sl.dspark_offset += n_rows;
    }

    // Standalone append (e.g. after prefill)
    void dspark_append_context(int slot, int n_rows, int tap_row_off = 0) {
        if (n_rows <= 0) return;
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        enc_dspark_append_slice(slot, tap_row_off, n_rows);
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
    }

    // Move 37 R10: Single-Pass Batched Multi-Slot DSpark Context Append (1 read of mtp0_main_proj + 3x mtp.wkv + 3x ragged append!)
    // Eliminates both serial n_reqs dispatches AND any step_cos_c aliasing across heterogeneous dspark_offsets!
    void dspark_append_context_batch(int n_reqs, const int* slot_ids, const int* tap_row_offs, const int* n_rows) {
        if (n_reqs <= 0 || n_reqs > MAX_SLOTS) return;
        if (n_reqs == 1) {
            if (n_rows[0] > 0) dspark_append_context(slot_ids[0], n_rows[0], tap_row_offs[0]);
            return;
        }
        int app_offs[MAX_SLOTS], app_takes[MAX_SLOTS], app_starts[MAX_SLOTS];
        int total_app = 0;
        for (int r = 0; r < n_reqs; ++r) {
            auto& sl = slots[slot_ids[r]];
            int ar = n_rows[r];
            int skip = (ar > SWA_WIN) ? (ar - SWA_WIN) : 0;
            int take = (ar > 0) ? (ar - skip) : 0;
            app_offs[r]   = total_app;
            app_takes[r]  = take;
            app_starts[r] = sl.dspark_offset + skip;
            if (take > 0) {
                std::memcpy((float*)step_cos_c.cpu_ptr + (size_t)total_app * 32,
                            cos_local_host.data() + (size_t)app_starts[r] * 32, (size_t)take * 32 * sizeof(float));
                std::memcpy((float*)step_sin_c.cpu_ptr + (size_t)total_app * 32,
                            sin_local_host.data() + (size_t)app_starts[r] * 32, (size_t)take * 32 * sizeof(float));
                total_app += take;
            }
        }
        if (total_app == 0) return;

        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        for (int r = 0; r < n_reqs; ++r) {
            if (app_takes[r] <= 0) continue;
            int skip = n_rows[r] - app_takes[r];
            uint64_t src = dspark_tap_buf.gpu_addr + (size_t)(tap_row_offs[r] + skip) * 3u * H_DIM * 2u;
            uint64_t dst = dspark_tap_q.gpu_addr   + (size_t)app_offs[r] * 3u * H_DIM * 2u;
            enc_act_quant_fp8(src, dst, (uint32_t)app_takes[r] * 3u * H_DIM);
        }
        mm_enc_barrier(ctx);
        enc_mxfp8(dspark_tap_q.gpu_addr, W.mtp0_main_proj, dspark_main_x.gpu_addr, (uint32_t)total_app, H_DIM, 3u * H_DIM);
        mm_enc_barrier(ctx);
        {
            mm_enc_set_pipeline(ctx, p_rmsnorm);
            HCPreNormParams p{(uint32_t)total_app, H_DIM, NORM_EPS, 0u};
            mm_argtable_set_addr(at, 0, dspark_main_x.gpu_addr);
            mm_argtable_set_addr(at, 1, W.mtp0_main_norm.gpu_addr);
            mm_argtable_set_addr(at, 2, dspark_main_x.gpu_addr);
            mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (uint32_t)total_app, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }
        enc_act_quant_fp8(dspark_main_x.gpu_addr, dspark_main_xq.gpu_addr, (uint32_t)total_app * H_DIM);
        mm_enc_barrier(ctx);
        for (int s = 0; s < N_MTP_LAYERS; ++s) {
            enc_mxfp8(dspark_main_xq.gpu_addr, W.mtp[s].wkv, kvi_buf.gpu_addr, (uint32_t)total_app, HEAD_DIM, H_DIM);
            mm_enc_barrier(ctx);
            DSparkKVAppRaggedParams rp{};
            rp.n_reqs = (uint32_t)n_reqs;
            rp.norm_eps = NORM_EPS;
            uint32_t max_take = 0u;
            for (int r = 0; r < n_reqs; ++r) {
                rp.m_off[r] = (uint32_t)app_offs[r];
                rp.n_tok[r] = (uint32_t)app_takes[r];
                rp.ring_base[r] = (uint32_t)(app_starts[r] & 127);
                rp.kv_ring_addr[r] = slots[slot_ids[r]].dspark_kv[s].gpu_addr;
                if ((uint32_t)app_takes[r] > max_take) max_take = (uint32_t)app_takes[r];
            }
            if (max_take > 0u) {
                mm_enc_set_pipeline(ctx, p_dspark_kv_app_ragged_r10);
                mm_argtable_set_addr(at, 0, kvi_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, W.mtp[s].kv_norm.gpu_addr);
                mm_argtable_set_addr(at, 2, step_cos_c.gpu_addr);
                mm_argtable_set_addr(at, 3, step_sin_c.gpu_addr);
                mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &rp, sizeof(rp)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, max_take, (uint32_t)n_reqs, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx);
        }
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
        for (int r = 0; r < n_reqs; ++r) slots[slot_ids[r]].dspark_offset += n_rows[r];
    }

    // Fused Append + Propose in ONE single Metal command buffer (eliminates 1 full GPU sync per cycle!)
    void dspark_append_and_propose(int slot, int tap_row_off, int append_rows,
                                   int32_t anchor_token, int B, bool use_fast_q4,
                                   int32_t* out_proposed, float* out_conf, float* out_draft_logits = nullptr) {
        auto& sl = slots[slot];
        int start = sl.dspark_offset + append_rows;
        int ctx_len = std::min(start, SWA_WIN);

        int32_t ids[8];
        ids[0] = anchor_token;
        for (int i = 1; i < B; ++i) ids[i] = DSPARK_NOISE_ID;
        std::memcpy(tok_ids_buf.cpu_ptr, ids, (size_t)B * sizeof(int32_t));
        ((int32_t*)dspark_prop_buf.cpu_ptr)[0] = anchor_token;

        std::memcpy(step_cos_l.cpu_ptr, cos_local_host.data() + (size_t)start * 32, (size_t)B * 32 * sizeof(float));
        std::memcpy(step_sin_l.cpu_ptr, sin_local_host.data() + (size_t)start * 32, (size_t)B * 32 * sizeof(float));

        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);

        if (append_rows > 0) {
            enc_dspark_append_slice(slot, tap_row_off, append_rows);
        }

        // Embed [anchor, noise, ..., noise] -> 4-stream HC
        int h_cur = 0;
        {
            mm_enc_set_pipeline(ctx, p_embed_hc);
            EmbedHCParams p{(uint32_t)B, H_DIM};
            mm_argtable_set_addr(at, 0, tok_ids_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, W.embed.gpu_addr);
            mm_argtable_set_addr(at, 2, h_buf[h_cur].gpu_addr);
            mm_argtable_set_addr(at, 3, pre_buf[h_cur].gpu_addr);
            mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H_DIM + 255u) / 256u, (uint32_t)B, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }

        for (int s = 0; s < N_MTP_LAYERS; ++s) {
            const auto& blk = W.mtp[s];
            int h_next = 1 - h_cur;

            // Attention sublayer (overlapped hc_mixes!)
            enc_hc_mixes_part(h_buf[h_cur].gpu_addr, blk.hc_attn_fn, (uint32_t)B);
            {
                mm_enc_set_pipeline(ctx, p_hc_pre_norm);
                HCPreNormParams p{(uint32_t)B, H_DIM, NORM_EPS, 1u};
                mm_argtable_set_addr(at, 0, h_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 1, pre_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 2, blk.attn_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, x_norm_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, x_q_buf.gpu_addr);
                mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (uint32_t)B, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }

            enc_hc_mixes_finish(blk.hc_attn_scale, blk.hc_attn_base,
                                pre_buf[h_next].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr, (uint32_t)B);
            enc_mxfp8(x_q_buf.gpu_addr, blk.wq_a, qa_buf.gpu_addr,  (uint32_t)B, Q_LORA_RANK, H_DIM);
            enc_mxfp8(x_q_buf.gpu_addr, blk.wkv,  kvi_buf.gpu_addr, (uint32_t)B, HEAD_DIM, H_DIM);
            mm_enc_barrier(ctx);

            // q_norm -> qr_q_buf (using ds41_rmsnorm + act_quant) & draft_kv -> dspark_draft_kv
            {
                mm_enc_set_pipeline(ctx, p_rmsnorm);
                HCPreNormParams p{(uint32_t)B, Q_LORA_RANK, NORM_EPS, 0u};
                mm_argtable_set_addr(at, 0, qa_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, blk.q_norm.gpu_addr);
                mm_argtable_set_addr(at, 2, qa_buf.gpu_addr);
                mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (uint32_t)B, 1, 1, 256, 1, 1);
            }
            {
                mm_enc_set_pipeline(ctx, p_dspark_kv_app);
                DSparkKVAppendParams p{(uint32_t)B, 0xFFFFFFFFu, NORM_EPS}; // writes to dspark_draft_kv[0..B-1]!
                mm_argtable_set_addr(at, 0, kvi_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, blk.kv_norm.gpu_addr);
                mm_argtable_set_addr(at, 2, step_cos_l.gpu_addr);
                mm_argtable_set_addr(at, 3, step_sin_l.gpu_addr);
                mm_argtable_set_addr(at, 4, dspark_draft_kv.gpu_addr);
                mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (uint32_t)B, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            enc_act_quant_fp8(qa_buf.gpu_addr, qr_q_buf.gpu_addr, (uint32_t)B * Q_LORA_RANK);
            mm_enc_barrier(ctx);
            enc_mxfp8(qr_q_buf.gpu_addr, blk.wq_b, q_buf.gpu_addr, (uint32_t)B, N_HEADS * HEAD_DIM, Q_LORA_RANK);
            mm_enc_barrier(ctx);
            {
                mm_enc_set_pipeline(ctx, p_rope_q);
                RopeQParams p{(uint32_t)B, N_HEADS, HEAD_DIM, 0u};
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, step_cos_l.gpu_addr);
                mm_argtable_set_addr(at, 2, step_sin_l.gpu_addr);
                mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, N_HEADS * 2u, (uint32_t)B, 1, 32, 1, 1);
                mm_enc_barrier(ctx);
            }

            // DSpark attention (FP32 SDPA over ctx_ring + draft_kv + sink + invRoPE + act_quant_fp8!)
            {
                mm_enc_set_pipeline(ctx, p_dspark_attn);
                DSparkAttnParams p{(uint32_t)B, (uint32_t)ctx_len, (uint32_t)start, 1.0f / std::sqrt((float)HEAD_DIM)};
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, sl.dspark_kv[s].gpu_addr);
                mm_argtable_set_addr(at, 2, dspark_draft_kv.gpu_addr);
                mm_argtable_set_addr(at, 3, blk.attn_sink.gpu_addr);
                mm_argtable_set_addr(at, 4, step_cos_l.gpu_addr);
                mm_argtable_set_addr(at, 5, step_sin_l.gpu_addr);
                mm_argtable_set_addr(at, 6, attn_out_q.gpu_addr);
                mm_argtable_set_addr(at, 7, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 16u, (uint32_t)B, 1, 128, 1, 1);
                mm_enc_barrier(ctx);
            }

            // Fused wo_a + act_quant -> wo_b -> hc_post
            {
                mm_enc_set_pipeline(ctx, p_woa_gemv[B - 1]);
                MxFP8GemvParams p{(uint32_t)B, O_TOTAL, O_GROUP_IN, 0u, (uint32_t)B};
                mm_argtable_set_addr(at, 0, attn_out_q.gpu_addr);
                mm_argtable_set_addr(at, 1, blk.wo_a_mx.w.gpu_addr);
                mm_argtable_set_addr(at, 2, blk.wo_a_mx.s.gpu_addr);
                mm_argtable_set_addr(at, 3, woa_out_q.gpu_addr);
                mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, O_TOTAL / 32u, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            enc_mxfp8(woa_out_q.gpu_addr, blk.wo_b, wob_out.gpu_addr, (uint32_t)B, H_DIM, O_TOTAL);
            mm_enc_barrier(ctx);
            {
                mm_enc_set_pipeline(ctx, p_hc_post);
                HCPostParams p{(uint32_t)B, H_DIM};
                mm_argtable_set_addr(at, 0, wob_out.gpu_addr);
                mm_argtable_set_addr(at, 1, h_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 2, post_buf.gpu_addr);
                mm_argtable_set_addr(at, 3, comb_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, h_buf[h_next].gpu_addr);
                mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H_DIM + 255u) / 256u, (uint32_t)B, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            h_cur = h_next;
            h_next = 1 - h_cur;

            // MoE FFN sublayer (128 experts, top-3!)
            enc_hc_mixes_part(h_buf[h_cur].gpu_addr, blk.hc_ffn_fn, (uint32_t)B);
            {
                mm_enc_set_pipeline(ctx, p_hc_pre_norm);
                HCPreNormParams p{(uint32_t)B, H_DIM, NORM_EPS, 1u};
                mm_argtable_set_addr(at, 0, h_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 1, pre_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 2, blk.ffn_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, x_norm_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, x_q_buf.gpu_addr);
                mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (uint32_t)B, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            enc_hc_mixes_finish(blk.hc_ffn_scale, blk.hc_ffn_base,
                                pre_buf[h_next].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr, (uint32_t)B);
            enc_moe_gate_scores_only(x_norm_buf.gpu_addr, blk.gate_w, blk.gate_bias, (uint32_t)B, MTP_EXPERTS, MTP_TOP_K);
            enc_mxfp8_pair(x_q_buf.gpu_addr,
                           blk.shared_w1, shared_inter_buf.gpu_addr, MOE_INTER,
                           blk.shared_w3, shared_up_buf.gpu_addr,    MOE_INTER,
                           (uint32_t)B, H_DIM);
            mm_enc_barrier(ctx);
            enc_moe_gate_topk_group((uint32_t)B, MTP_EXPERTS, MTP_TOP_K);
            {
                mm_enc_set_pipeline(ctx, p_swiglu_pre);
                SwiGLUPrefillParams sp{(uint32_t)B, MOE_INTER, 0u, SWIGLU_LIMIT};
                mm_argtable_set_addr(at, 0, shared_inter_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, shared_up_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, topk_w_buf.gpu_addr);
                mm_argtable_set_addr(at, 3, shared_inter_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &sp, sizeof(sp)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, ((uint32_t)B * MOE_INTER + 255u) / 256u, 1, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx);
            enc_mxfp8(shared_inter_buf.gpu_addr, blk.shared_w2, shared_out_buf.gpu_addr, (uint32_t)B, H_DIM, MOE_INTER);
            {
                mm_enc_set_pipeline(ctx, p_moe_w13_c);
                MoEMxFP4Params p{(uint32_t)B, MTP_TOP_K, MOE_INTER, H_DIM, SWIGLU_LIMIT};
                mm_argtable_set_addr(at, 0, x_q_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, blk.experts_w1.w.gpu_addr);
                mm_argtable_set_addr(at, 2, blk.experts_w1.s.gpu_addr);
                mm_argtable_set_addr(at, 3, blk.experts_w3.w.gpu_addr);
                mm_argtable_set_addr(at, 4, blk.experts_w3.s.gpu_addr);
                mm_argtable_set_addr(at, 5, topk_w_buf.gpu_addr);
                mm_argtable_set_addr(at, 6, n_uniq_buf.gpu_addr);
                mm_argtable_set_addr(at, 7, uniq_exp_buf.gpu_addr);
                mm_argtable_set_addr(at, 8, uniq_start_buf.gpu_addr);
                mm_argtable_set_addr(at, 9, uniq_cnt_buf.gpu_addr);
                mm_argtable_set_addr(at, 10, pair_tok_buf.gpu_addr);
                mm_argtable_set_addr(at, 11, pair_slot_buf.gpu_addr);
                mm_argtable_set_addr(at, 12, moe_inter_buf.gpu_addr);
                mm_argtable_set_addr(at, 13, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, indirect_w13_buf.gpu_addr, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            {
                mm_enc_set_pipeline(ctx, p_moe_w2_c);
                MoEMxFP4Params p{(uint32_t)B, MTP_TOP_K, H_DIM, MOE_INTER, 0.0f};
                mm_argtable_set_addr(at, 0, moe_inter_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, blk.experts_w2.w.gpu_addr);
                mm_argtable_set_addr(at, 2, blk.experts_w2.s.gpu_addr);
                mm_argtable_set_addr(at, 3, n_uniq_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, uniq_exp_buf.gpu_addr);
                mm_argtable_set_addr(at, 5, uniq_start_buf.gpu_addr);
                mm_argtable_set_addr(at, 6, uniq_cnt_buf.gpu_addr);
                mm_argtable_set_addr(at, 7, pair_tok_buf.gpu_addr);
                mm_argtable_set_addr(at, 8, pair_slot_buf.gpu_addr);
                mm_argtable_set_addr(at, 9, moe_routed_buf.gpu_addr);
                mm_argtable_set_addr(at, 10, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, indirect_w2_buf.gpu_addr, 128, 1, 1);
                mm_enc_barrier(ctx);
            }
            {
                mm_enc_set_pipeline(ctx, p_moe_combine);
                MoECombineParams p{(uint32_t)B, H_DIM, MTP_TOP_K};
                mm_argtable_set_addr(at, 0, moe_routed_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, shared_out_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, h_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 3, post_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, comb_buf.gpu_addr);
                mm_argtable_set_addr(at, 5, h_buf[h_next].gpu_addr);
                mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H_DIM + 255u) / 256u, (uint32_t)B, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            h_cur = h_next;
        }

        // hc_pre -> dspark_h_final (for ConfidenceHead!), mtp2_norm -> dspark_h_norm (for lm_head!)
        {
            mm_enc_set_pipeline(ctx, p_hc_pre_only);
            HCPostParams p{(uint32_t)B, H_DIM};
            mm_argtable_set_addr(at, 0, h_buf[h_cur].gpu_addr);
            mm_argtable_set_addr(at, 1, pre_buf[h_cur].gpu_addr);
            mm_argtable_set_addr(at, 2, dspark_h_final.gpu_addr);
            mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H_DIM + 255u) / 256u, (uint32_t)B, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }
        {
            mm_enc_set_pipeline(ctx, p_rmsnorm);
            HCPreNormParams p{(uint32_t)B, H_DIM, NORM_EPS, 0u};
            mm_argtable_set_addr(at, 0, dspark_h_final.gpu_addr);
            mm_argtable_set_addr(at, 1, W.mtp2_norm.gpu_addr);
            mm_argtable_set_addr(at, 2, dspark_h_norm.gpu_addr);
            mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (uint32_t)B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }

        // Draft lm_head: fast Q4_G64 (331 MB -> 4x faster!) or exact BF16 (for parity debug)
        if (use_fast_q4) {
            mm_enc_set_pipeline(ctx, p_q4_gemv[B - 1]);
            Q4GemvParams p{(uint32_t)B, VOCAB_SIZE, H_DIM};
            mm_argtable_set_addr(at, 0, dspark_h_norm.gpu_addr);
            mm_argtable_set_addr(at, 1, W.lm_head_q4_w.gpu_addr);
            mm_argtable_set_addr(at, 2, W.lm_head_q4_s.gpu_addr);
            mm_argtable_set_addr(at, 3, W.lm_head_q4_b.gpu_addr);
            mm_argtable_set_addr(at, 4, logits_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (VOCAB_SIZE + 7u) / 8u, 1, 1, 128, 1, 1);
        } else {
            enc_bf16(dspark_h_norm.gpu_addr, W.lm_head.gpu_addr, logits_buf.gpu_addr, (uint32_t)B, VOCAB_SIZE, H_DIM, 1u, 1.0f);
        }
        mm_enc_barrier(ctx);

        // 5-step SLC-resident Q8_0 Markov chain inside the SAME command buffer!
        for (int step = 0; step < B; ++step) {
            MarkovQ8Params p{VOCAB_SIZE, (uint32_t)step};
            uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
            mm_enc_set_pipeline(ctx, p_mk_step);
            mm_argtable_set_addr(at, 0, dspark_prop_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, W.markov_embed.gpu_addr);
            mm_argtable_set_addr(at, 2, W.markov_head_q8_w.gpu_addr);
            mm_argtable_set_addr(at, 3, W.markov_head_q8_s.gpu_addr);
            mm_argtable_set_addr(at, 4, logits_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, mk_part_max.gpu_addr);
            mm_argtable_set_addr(at, 6, mk_part_idx.gpu_addr);
            mm_argtable_set_addr(at, 7, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 512, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            mm_enc_set_pipeline(ctx, p_mk_argmax);
            mm_argtable_set_addr(at, 0, mk_part_max.gpu_addr);
            mm_argtable_set_addr(at, 1, mk_part_idx.gpu_addr);
            mm_argtable_set_addr(at, 2, dspark_prop_buf.gpu_addr);
            mm_argtable_set_addr(at, 3, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }

        // ConfidenceHead
        {
            mm_enc_set_pipeline(ctx, p_conf_head);
            mm_argtable_set_addr(at, 0, dspark_h_final.gpu_addr);
            mm_argtable_set_addr(at, 1, dspark_prop_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, W.markov_embed.gpu_addr);
            mm_argtable_set_addr(at, 3, W.confidence_proj.gpu_addr);
            mm_argtable_set_addr(at, 4, dspark_conf_buf.gpu_addr);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (uint32_t)B, 1, 1, 256, 1, 1);
        }

        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);

        if (out_proposed) std::memcpy(out_proposed, dspark_prop_buf.cpu_ptr, (size_t)(B + 1) * sizeof(int32_t));
        if (out_conf)     std::memcpy(out_conf,     dspark_conf_buf.cpu_ptr, (size_t)B * sizeof(float));
        if (out_draft_logits) std::memcpy(out_draft_logits, logits_buf.cpu_ptr, (size_t)B * VOCAB_SIZE * sizeof(float));
    }

    void dspark_propose(int slot, int32_t anchor_token, int B, bool use_fast_q4,
                        int32_t* out_proposed, float* out_conf, float* out_draft_logits = nullptr) {
        dspark_append_and_propose(slot, 0, 0, anchor_token, B, use_fast_q4, out_proposed, out_conf, out_draft_logits);
    }

    // Move 37 Single-CB Batched Multi-Slot DSpark Append + Propose (1 <= n_reqs <= 8, B <= 5, M_tot <= 40!)
    // Reads ALL 3 MTP layers' dense weights STRICTLY ONCE + globally deduplicates MTP MoE experts across all slots!
    void dspark_append_and_propose_batch(int n_reqs, const int* slot_ids, const int* tap_row_offs,
                                         const int* append_rows, const int32_t* anchor_tokens,
                                         int B, bool use_fast_q4,
                                         int32_t* out_proposed_flat, float* out_conf_flat) {
        if (n_reqs <= 0 || n_reqs > MAX_SLOTS) return;
        if (n_reqs == 1) {
            dspark_append_and_propose(slot_ids[0], tap_row_offs[0], append_rows[0],
                                      anchor_tokens[0], B, use_fast_q4, out_proposed_flat, out_conf_flat, nullptr);
            return;
        }
        int M_tot = n_reqs * B;
        int starts[MAX_SLOTS], ctx_lens[MAX_SLOTS], app_offs[MAX_SLOTS], app_takes[MAX_SLOTS], app_starts[MAX_SLOTS];
        int total_app = 0;

        int32_t* tids = (int32_t*)tok_ids_buf.cpu_ptr;
        int32_t* pbuf = (int32_t*)dspark_prop_buf.cpu_ptr;
        for (int r = 0; r < n_reqs; ++r) {
            auto& sl = slots[slot_ids[r]];
            int ar = append_rows[r];
            int skip = (ar > SWA_WIN) ? (ar - SWA_WIN) : 0;
            int take = (ar > 0) ? (ar - skip) : 0;
            app_offs[r]   = total_app;
            app_takes[r]  = take;
            app_starts[r] = sl.dspark_offset + skip;
            if (take > 0) {
                std::memcpy((float*)step_cos_c.cpu_ptr + (size_t)total_app * 32,
                            cos_local_host.data() + (size_t)app_starts[r] * 32, (size_t)take * 32 * sizeof(float));
                std::memcpy((float*)step_sin_c.cpu_ptr + (size_t)total_app * 32,
                            sin_local_host.data() + (size_t)app_starts[r] * 32, (size_t)take * 32 * sizeof(float));
                total_app += take;
            }
            starts[r]   = sl.dspark_offset + ar;
            ctx_lens[r] = std::min(starts[r], SWA_WIN);

            tids[r * B] = anchor_tokens[r];
            for (int i = 1; i < B; ++i) tids[r * B + i] = DSPARK_NOISE_ID;
            pbuf[r * 16] = anchor_tokens[r];
            std::memcpy((float*)step_cos_l.cpu_ptr + (size_t)(r * B) * 32,
                        cos_local_host.data() + (size_t)starts[r] * 32, (size_t)B * 32 * sizeof(float));
            std::memcpy((float*)step_sin_l.cpu_ptr + (size_t)(r * B) * 32,
                        sin_local_host.data() + (size_t)starts[r] * 32, (size_t)B * 32 * sizeof(float));
        }

        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);

        // Step 1: Batched DSpark context append (1 shared read of mtp0_main_proj + 3x mtp.wkv across ALL slots!)
        if (total_app > 0) {
            for (int r = 0; r < n_reqs; ++r) {
                if (app_takes[r] <= 0) continue;
                int skip = append_rows[r] - app_takes[r];
                uint64_t src = dspark_tap_buf.gpu_addr + (size_t)(tap_row_offs[r] + skip) * 3u * H_DIM * 2u;
                uint64_t dst = dspark_tap_q.gpu_addr   + (size_t)app_offs[r] * 3u * H_DIM * 2u;
                enc_act_quant_fp8(src, dst, (uint32_t)app_takes[r] * 3u * H_DIM);
            }
            mm_enc_barrier(ctx);
            enc_mxfp8(dspark_tap_q.gpu_addr, W.mtp0_main_proj, dspark_main_x.gpu_addr, (uint32_t)total_app, H_DIM, 3u * H_DIM);
            mm_enc_barrier(ctx);
            {
                mm_enc_set_pipeline(ctx, p_rmsnorm);
                HCPreNormParams p{(uint32_t)total_app, H_DIM, NORM_EPS, 0u};
                mm_argtable_set_addr(at, 0, dspark_main_x.gpu_addr);
                mm_argtable_set_addr(at, 1, W.mtp0_main_norm.gpu_addr);
                mm_argtable_set_addr(at, 2, dspark_main_x.gpu_addr);
                mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (uint32_t)total_app, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            enc_act_quant_fp8(dspark_main_x.gpu_addr, dspark_main_xq.gpu_addr, (uint32_t)total_app * H_DIM);
            mm_enc_barrier(ctx);
            for (int s = 0; s < N_MTP_LAYERS; ++s) {
                enc_mxfp8(dspark_main_xq.gpu_addr, W.mtp[s].wkv, kvi_buf.gpu_addr, (uint32_t)total_app, HEAD_DIM, H_DIM);
                mm_enc_barrier(ctx);
                // Move 37 R10: Single-Dispatch Ragged 2D DSpark KV Append (replaces up to 64 serial dispatches/layer!)
                DSparkKVAppRaggedParams rp{};
                rp.n_reqs = (uint32_t)n_reqs;
                rp.norm_eps = NORM_EPS;
                uint32_t max_take = 0u;
                for (int r = 0; r < n_reqs; ++r) {
                    rp.m_off[r] = (uint32_t)app_offs[r];
                    rp.n_tok[r] = (uint32_t)app_takes[r];
                    rp.ring_base[r] = (uint32_t)(app_starts[r] & 127);
                    rp.kv_ring_addr[r] = slots[slot_ids[r]].dspark_kv[s].gpu_addr;
                    if ((uint32_t)app_takes[r] > max_take) max_take = (uint32_t)app_takes[r];
                }
                if (max_take > 0u) {
                    mm_enc_set_pipeline(ctx, p_dspark_kv_app_ragged_r10);
                    mm_argtable_set_addr(at, 0, kvi_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, W.mtp[s].kv_norm.gpu_addr);
                    mm_argtable_set_addr(at, 2, step_cos_c.gpu_addr);
                    mm_argtable_set_addr(at, 3, step_sin_c.gpu_addr);
                    mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &rp, sizeof(rp)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, max_take, (uint32_t)n_reqs, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx);
            }
            for (int r = 0; r < n_reqs; ++r) slots[slot_ids[r]].dspark_offset += append_rows[r];
        }

        // Step 2: Embed & run 3 MTP layers batched across ALL M_tot = n_reqs * B tokens!
        int h_cur = 0;
        {
            mm_enc_set_pipeline(ctx, p_embed_hc);
            EmbedHCParams p{(uint32_t)M_tot, H_DIM};
            mm_argtable_set_addr(at, 0, tok_ids_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, W.embed.gpu_addr);
            mm_argtable_set_addr(at, 2, h_buf[h_cur].gpu_addr);
            mm_argtable_set_addr(at, 3, pre_buf[h_cur].gpu_addr);
            mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H_DIM + 255u) / 256u, (uint32_t)M_tot, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }

        for (int s = 0; s < N_MTP_LAYERS; ++s) {
            const auto& blk = W.mtp[s];
            int h_next = 1 - h_cur;

            bool use_hc_nax_d = (M_tot >= 128) && !diag_no_hc_nax;
            if (use_hc_nax_d) {
                enc_hc_mixes_nax_fused(h_buf[h_cur].gpu_addr, blk.hc_attn_fn, blk.hc_attn_scale, blk.hc_attn_base,
                                       pre_buf[h_next].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr, (uint32_t)M_tot);
            } else {
                enc_hc_mixes_part(h_buf[h_cur].gpu_addr, blk.hc_attn_fn, (uint32_t)M_tot);
            }
            {
                mm_enc_set_pipeline(ctx, p_hc_pre_norm);
                HCPreNormParams p{(uint32_t)M_tot, H_DIM, NORM_EPS, 1u};
                mm_argtable_set_addr(at, 0, h_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 1, pre_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 2, blk.attn_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, x_norm_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, x_q_buf.gpu_addr);
                mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (uint32_t)M_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            if (!use_hc_nax_d) {
                enc_hc_mixes_finish(blk.hc_attn_scale, blk.hc_attn_base,
                                    pre_buf[h_next].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr, (uint32_t)M_tot);
            }
            enc_mxfp8_pair(x_q_buf.gpu_addr,
                           blk.wq_a, qa_buf.gpu_addr, Q_LORA_RANK,
                           blk.wkv,  kvi_buf.gpu_addr, HEAD_DIM,
                           (uint32_t)M_tot, H_DIM);
            mm_enc_barrier(ctx);
            {
                mm_enc_set_pipeline(ctx, p_rmsnorm);
                HCPreNormParams p{(uint32_t)M_tot, Q_LORA_RANK, NORM_EPS, 0u};
                mm_argtable_set_addr(at, 0, qa_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, blk.q_norm.gpu_addr);
                mm_argtable_set_addr(at, 2, qa_buf.gpu_addr);
                mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (uint32_t)M_tot, 1, 1, 256, 1, 1);
            }
            {
                mm_enc_set_pipeline(ctx, p_dspark_kv_app);
                DSparkKVAppendParams p{(uint32_t)M_tot, 0xFFFFFFFFu, NORM_EPS};
                mm_argtable_set_addr(at, 0, kvi_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, blk.kv_norm.gpu_addr);
                mm_argtable_set_addr(at, 2, step_cos_l.gpu_addr);
                mm_argtable_set_addr(at, 3, step_sin_l.gpu_addr);
                mm_argtable_set_addr(at, 4, dspark_draft_kv.gpu_addr);
                mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (uint32_t)M_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            enc_act_quant_fp8(qa_buf.gpu_addr, qr_q_buf.gpu_addr, (uint32_t)M_tot * Q_LORA_RANK);
            mm_enc_barrier(ctx);
            enc_mxfp8(qr_q_buf.gpu_addr, blk.wq_b, q_buf.gpu_addr, (uint32_t)M_tot, N_HEADS * HEAD_DIM, Q_LORA_RANK);
            mm_enc_barrier(ctx);
            {
                mm_enc_set_pipeline(ctx, p_rope_q);
                RopeQParams p{(uint32_t)M_tot, N_HEADS, HEAD_DIM, 0u};
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, step_cos_l.gpu_addr);
                mm_argtable_set_addr(at, 2, step_sin_l.gpu_addr);
                mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, N_HEADS * 2u, (uint32_t)M_tot, 1, 32, 1, 1);
                mm_enc_barrier(ctx);
            }

            // Move 37 R10: Single-Dispatch 3D Batched DSpark Attention (replaces up to 64 serial dispatches/layer!)
            {
                DSparkAttnRaggedParams ap{};
                ap.n_reqs = (uint32_t)n_reqs;
                ap.B = (uint32_t)B;
                ap.scale = 1.0f / std::sqrt((float)HEAD_DIM);
                for (int r = 0; r < n_reqs; ++r) {
                    ap.ctx_len[r] = (uint32_t)ctx_lens[r];
                    ap.ctx_offset[r] = (uint32_t)starts[r];
                    ap.ctx_ring_addr[r] = slots[slot_ids[r]].dspark_kv[s].gpu_addr;
                }
                mm_enc_set_pipeline(ctx, p_dspark_attn_ragged_r10);
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, dspark_draft_kv.gpu_addr);
                mm_argtable_set_addr(at, 2, blk.attn_sink.gpu_addr);
                mm_argtable_set_addr(at, 3, step_cos_l.gpu_addr);
                mm_argtable_set_addr(at, 4, step_sin_l.gpu_addr);
                mm_argtable_set_addr(at, 5, attn_out_q.gpu_addr);
                mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 16u, (uint32_t)B, (uint32_t)n_reqs, 128, 1, 1);
            }
            mm_enc_barrier(ctx);

            // 1-read wo_a -> wo_b -> hc_post (fused with FFN hc_mix for M_tot >= 128!)
            enc_woa_quant(attn_out_q.gpu_addr, blk.wo_a_mx, woa_out_q.gpu_addr, (uint32_t)M_tot);
            enc_mxfp8(woa_out_q.gpu_addr, blk.wo_b, wob_out.gpu_addr, (uint32_t)M_tot, H_DIM, O_TOTAL);
            mm_enc_barrier(ctx);
            if (use_hc_nax_d) {
                enc_hc_post_mix_r10(wob_out.gpu_addr, h_buf[h_cur].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr,
                                    h_buf[h_next].gpu_addr, blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base,
                                    pre_buf[h_cur].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr, (uint32_t)M_tot);
                mm_enc_barrier(ctx);
            } else {
                mm_enc_set_pipeline(ctx, p_hc_post);
                HCPostParams p{(uint32_t)M_tot, H_DIM};
                mm_argtable_set_addr(at, 0, wob_out.gpu_addr);
                mm_argtable_set_addr(at, 1, h_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 2, post_buf.gpu_addr);
                mm_argtable_set_addr(at, 3, comb_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, h_buf[h_next].gpu_addr);
                mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H_DIM + 255u) / 256u, (uint32_t)M_tot, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            h_cur = h_next;
            h_next = 1 - h_cur;

            // MoE FFN sublayer (128 experts, top-3, globally deduplicated across all M_tot!)
            if (!use_hc_nax_d) {
                enc_hc_mixes_part(h_buf[h_cur].gpu_addr, blk.hc_ffn_fn, (uint32_t)M_tot);
            }
            {
                mm_enc_set_pipeline(ctx, p_hc_pre_norm);
                HCPreNormParams p{(uint32_t)M_tot, H_DIM, NORM_EPS, 1u};
                mm_argtable_set_addr(at, 0, h_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 1, pre_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 2, blk.ffn_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, x_norm_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, x_q_buf.gpu_addr);
                mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (uint32_t)M_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            if (!use_hc_nax_d) {
                enc_hc_mixes_finish(blk.hc_ffn_scale, blk.hc_ffn_base,
                                    pre_buf[h_next].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr, (uint32_t)M_tot);
            }
            if (M_tot >= 48 && M_tot <= MAX_M_VERIFY) {
                enc_moe_gate(x_norm_buf.gpu_addr, blk.gate_w, blk.gate_bias, (uint32_t)M_tot, MTP_EXPERTS, MTP_TOP_K);
                if (M_tot <= 64) {
                    enc_mxfp8_pair(x_q_buf.gpu_addr,
                                   blk.shared_w1, shared_inter_buf.gpu_addr, MOE_INTER,
                                   blk.shared_w3, shared_up_buf.gpu_addr,    MOE_INTER,
                                   (uint32_t)M_tot, H_DIM);
                    mm_enc_barrier(ctx);
                    enc_moe_3way_wave_r10((uint32_t)M_tot, MTP_EXPERTS, MTP_TOP_K,
                                          blk.shared_w2, blk.experts_w1, blk.experts_w3, blk.experts_w2, true);
                } else {
                    mm_enc_set_pipeline(ctx, p_shared_w13_nax_r10_bm64);
                    SharedW13Bk128Params sp{(uint32_t)M_tot, MOE_INTER, H_DIM, SWIGLU_LIMIT};
                    mm_argtable_set_addr(at, 0, x_q_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, blk.shared_w1.w.gpu_addr);
                    mm_argtable_set_addr(at, 2, blk.shared_w1.s.gpu_addr);
                    mm_argtable_set_addr(at, 3, blk.shared_w3.w.gpu_addr);
                    mm_argtable_set_addr(at, 4, blk.shared_w3.s.gpu_addr);
                    mm_argtable_set_addr(at, 5, shared_inter_buf.gpu_addr);
                    mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &sp, sizeof(sp)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, MOE_INTER / 32u, ((uint32_t)M_tot + 63u) / 64u, 1, 128, 1, 1);
                    mm_enc_barrier(ctx);
                    enc_moe_3way_wave_r10((uint32_t)M_tot, MTP_EXPERTS, MTP_TOP_K,
                                          blk.shared_w2, blk.experts_w1, blk.experts_w3, blk.experts_w2, false);
                }
            } else {
                enc_moe_gate_scores_only(x_norm_buf.gpu_addr, blk.gate_w, blk.gate_bias, (uint32_t)M_tot, MTP_EXPERTS, MTP_TOP_K);
                enc_mxfp8_pair(x_q_buf.gpu_addr,
                               blk.shared_w1, shared_inter_buf.gpu_addr, MOE_INTER,
                               blk.shared_w3, shared_up_buf.gpu_addr,    MOE_INTER,
                               (uint32_t)M_tot, H_DIM);
                mm_enc_barrier(ctx);
                enc_moe_gate_topk_group((uint32_t)M_tot, MTP_EXPERTS, MTP_TOP_K);
                {
                    mm_enc_set_pipeline(ctx, p_swiglu_pre);
                    SwiGLUPrefillParams sp{(uint32_t)M_tot, MOE_INTER, 0u, SWIGLU_LIMIT};
                    mm_argtable_set_addr(at, 0, shared_inter_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, shared_up_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, topk_w_buf.gpu_addr);
                    mm_argtable_set_addr(at, 3, shared_inter_buf.gpu_addr);
                    mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &sp, sizeof(sp)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, ((uint32_t)M_tot * MOE_INTER + 255u) / 256u, 1, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx);
                uint32_t sw2_sk = 1u;
                enc_mxfp8_launch(shared_inter_buf.gpu_addr, blk.shared_w2, shared_out_buf.gpu_addr, (uint32_t)M_tot, H_DIM, MOE_INTER, 0, sw2_sk);
                {
                    mm_enc_set_pipeline(ctx, p_moe_w13_c);
                    MoEMxFP4Params p{(uint32_t)M_tot, MTP_TOP_K, MOE_INTER, H_DIM, SWIGLU_LIMIT};
                    mm_argtable_set_addr(at, 0, x_q_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, blk.experts_w1.w.gpu_addr);
                    mm_argtable_set_addr(at, 2, blk.experts_w1.s.gpu_addr);
                    mm_argtable_set_addr(at, 3, blk.experts_w3.w.gpu_addr);
                    mm_argtable_set_addr(at, 4, blk.experts_w3.s.gpu_addr);
                    mm_argtable_set_addr(at, 5, topk_w_buf.gpu_addr);
                    mm_argtable_set_addr(at, 6, n_uniq_buf.gpu_addr);
                    mm_argtable_set_addr(at, 7, uniq_exp_buf.gpu_addr);
                    mm_argtable_set_addr(at, 8, uniq_start_buf.gpu_addr);
                    mm_argtable_set_addr(at, 9, uniq_cnt_buf.gpu_addr);
                    mm_argtable_set_addr(at, 10, pair_tok_buf.gpu_addr);
                    mm_argtable_set_addr(at, 11, pair_slot_buf.gpu_addr);
                    mm_argtable_set_addr(at, 12, moe_inter_buf.gpu_addr);
                    mm_argtable_set_addr(at, 13, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, indirect_w13_buf.gpu_addr, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
                if (sw2_sk > 1u) {
                    enc_splitk_reduce(0, shared_out_buf.gpu_addr, (uint32_t)M_tot * H_DIM, sw2_sk, 0u);
                }
                {
                    mm_enc_set_pipeline(ctx, p_moe_w2_c);
                    MoEMxFP4Params p{(uint32_t)M_tot, MTP_TOP_K, H_DIM, MOE_INTER, 0.0f};
                    mm_argtable_set_addr(at, 0, moe_inter_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, blk.experts_w2.w.gpu_addr);
                    mm_argtable_set_addr(at, 2, blk.experts_w2.s.gpu_addr);
                    mm_argtable_set_addr(at, 3, n_uniq_buf.gpu_addr);
                    mm_argtable_set_addr(at, 4, uniq_exp_buf.gpu_addr);
                    mm_argtable_set_addr(at, 5, uniq_start_buf.gpu_addr);
                    mm_argtable_set_addr(at, 6, uniq_cnt_buf.gpu_addr);
                    mm_argtable_set_addr(at, 7, pair_tok_buf.gpu_addr);
                    mm_argtable_set_addr(at, 8, pair_slot_buf.gpu_addr);
                    mm_argtable_set_addr(at, 9, moe_routed_buf.gpu_addr);
                    mm_argtable_set_addr(at, 10, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, indirect_w2_buf.gpu_addr, 128, 1, 1);
                    mm_enc_barrier(ctx);
                }
            }
            {
                mm_enc_set_pipeline(ctx, p_moe_combine);
                MoECombineParams p{(uint32_t)M_tot, H_DIM, MTP_TOP_K};
                mm_argtable_set_addr(at, 0, moe_routed_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, shared_out_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, h_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 3, post_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, comb_buf.gpu_addr);
                mm_argtable_set_addr(at, 5, h_buf[h_next].gpu_addr);
                mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H_DIM + 255u) / 256u, (uint32_t)M_tot, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            h_cur = h_next;
        }

        // Step 3: Final norm + lm_head (1-read BF16 NAX for M_tot > 8 or fast Q4_G64!)
        {
            mm_enc_set_pipeline(ctx, p_hc_pre_only);
            HCPostParams p{(uint32_t)M_tot, H_DIM};
            mm_argtable_set_addr(at, 0, h_buf[h_cur].gpu_addr);
            mm_argtable_set_addr(at, 1, pre_buf[h_cur].gpu_addr);
            mm_argtable_set_addr(at, 2, dspark_h_final.gpu_addr);
            mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H_DIM + 255u) / 256u, (uint32_t)M_tot, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }
        {
            mm_enc_set_pipeline(ctx, p_rmsnorm);
            HCPreNormParams p{(uint32_t)M_tot, H_DIM, NORM_EPS, 0u};
            mm_argtable_set_addr(at, 0, dspark_h_final.gpu_addr);
            mm_argtable_set_addr(at, 1, W.mtp2_norm.gpu_addr);
            mm_argtable_set_addr(at, 2, dspark_h_norm.gpu_addr);
            mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (uint32_t)M_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }
        if (use_fast_q4 && M_tot <= 8) {
            mm_enc_set_pipeline(ctx, p_q4_gemv[M_tot - 1]);
            Q4GemvParams p{(uint32_t)M_tot, VOCAB_SIZE, H_DIM};
            mm_argtable_set_addr(at, 0, dspark_h_norm.gpu_addr);
            mm_argtable_set_addr(at, 1, W.lm_head_q4_w.gpu_addr);
            mm_argtable_set_addr(at, 2, W.lm_head_q4_s.gpu_addr);
            mm_argtable_set_addr(at, 3, W.lm_head_q4_b.gpu_addr);
            mm_argtable_set_addr(at, 4, logits_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (VOCAB_SIZE + 7u) / 8u, 1, 1, 128, 1, 1);
        } else if (use_fast_q4 && M_tot <= MAX_M_VERIFY) {
            // Move 37 R10: Zero-smX 4.35 KiB (4-TG/core) 4-SG BM=32 BN=32 BK=128 Explicit-NAX Q4_G64 lm_head
            // (-51.4% @ M=32, faster across M=9..256, 0.000000 BIT-EXACT!)
            mm_enc_set_pipeline(ctx, p_q4_nax_r10_4kb);
            Q4GemvParams p{(uint32_t)M_tot, VOCAB_SIZE, H_DIM};
            mm_argtable_set_addr(at, 0, dspark_h_norm.gpu_addr);
            mm_argtable_set_addr(at, 1, W.lm_head_q4_w.gpu_addr);
            mm_argtable_set_addr(at, 2, W.lm_head_q4_s.gpu_addr);
            mm_argtable_set_addr(at, 3, W.lm_head_q4_b.gpu_addr);
            mm_argtable_set_addr(at, 4, logits_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (VOCAB_SIZE + 31u) / 32u, ((uint32_t)M_tot + 31u) / 32u, 1, 128, 1, 1);
        } else {
            enc_bf16(dspark_h_norm.gpu_addr, W.lm_head.gpu_addr, logits_buf.gpu_addr, (uint32_t)M_tot, VOCAB_SIZE, H_DIM, 1u, 1.0f);
        }
        mm_enc_barrier(ctx);

        // Step 4: Batched SLC-resident Q8_0 Markov chain (1 read of 33 MB markov_head across ALL slots per step!)
        for (int step = 0; step < B; ++step) {
            MarkovBatchParams p{VOCAB_SIZE, (uint32_t)step, (uint32_t)B, (uint32_t)n_reqs};
            uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
            mm_enc_set_pipeline(ctx, p_mk_step_batch);
            mm_argtable_set_addr(at, 0, dspark_prop_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, W.markov_embed.gpu_addr);
            mm_argtable_set_addr(at, 2, W.markov_head_q8_w.gpu_addr);
            mm_argtable_set_addr(at, 3, W.markov_head_q8_s.gpu_addr);
            mm_argtable_set_addr(at, 4, logits_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, mk_part_max.gpu_addr);
            mm_argtable_set_addr(at, 6, mk_part_idx.gpu_addr);
            mm_argtable_set_addr(at, 7, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 512, (uint32_t)((n_reqs + 3) / 4), 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            mm_enc_set_pipeline(ctx, p_mk_argmax_batch);
            mm_argtable_set_addr(at, 0, mk_part_max.gpu_addr);
            mm_argtable_set_addr(at, 1, mk_part_idx.gpu_addr);
            mm_argtable_set_addr(at, 2, dspark_prop_buf.gpu_addr);
            mm_argtable_set_addr(at, 3, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (uint32_t)n_reqs, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }
        // Move 37 R10: Single-Dispatch 2D Batched ConfidenceHead (replaces up to 64 serial dispatches!)
        {
            ConfHeadBatchParams cp{(uint32_t)n_reqs, (uint32_t)B};
            mm_enc_set_pipeline(ctx, p_conf_head_batch_r10);
            mm_argtable_set_addr(at, 0, dspark_h_final.gpu_addr);
            mm_argtable_set_addr(at, 1, dspark_prop_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, W.markov_embed.gpu_addr);
            mm_argtable_set_addr(at, 3, W.confidence_proj.gpu_addr);
            mm_argtable_set_addr(at, 4, dspark_conf_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (uint32_t)B, (uint32_t)n_reqs, 1, 256, 1, 1);
        }

        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);

        for (int r = 0; r < n_reqs; ++r) {
            if (out_proposed_flat) std::memcpy(out_proposed_flat + r * 8, (const int32_t*)dspark_prop_buf.cpu_ptr + r * 16, (size_t)(B + 1) * sizeof(int32_t));
            if (out_conf_flat)     std::memcpy(out_conf_flat     + r * 8, (const float*)dspark_conf_buf.cpu_ptr   + r * 16, (size_t)B * sizeof(float));
        }
    }

    // ========================================================================
    // Move 37 Batched Multi-Request Verify / Short Prefill (`1 <= n_reqs <= 8`)!
    // Verify mode (`logits_last_only=false`): `M_tot <= 48`, returns logits/samples for all `M_tot` rows.
    // Short-prefill mode (`logits_last_only=true`): `M_tot <= 512`, returns logits/samples for the `n_reqs` last rows!
    // Reads ALL dense weights STRICTLY ONCE across all concurrent slots AND globally
    // deduplicates ALL routed MoE experts across all `M_tot` tokens in ONE command buffer!
    // ========================================================================
    bool forward_batched_verify(int n_reqs, const int* slot_ids, const int32_t* const* tok_ptrs, const int* lens,
                                bool capture_dspark, bool save_verify_stash, float* out_logits,
                                const float* row_inv_temps = nullptr, bool logits_last_only = false) {
        if (n_reqs <= 0 || n_reqs > MAX_SLOTS) return false;
        if (n_reqs == 1) {
            return forward_slot(slot_ids[0], tok_ptrs[0], lens[0], true, !logits_last_only, capture_dspark, save_verify_stash,
                                out_logits, false, 0, nullptr, 0, 0, row_inv_temps);
        }
        int M_tot = 0;
        int m_offs[MAX_SLOTS], starts[MAX_SLOTS];
        for (int r = 0; r < n_reqs; ++r) {
            ensure_slot_allocated(slot_ids[r]);
            m_offs[r] = M_tot;
            starts[r] = slots[slot_ids[r]].pos;
            M_tot += lens[r];
            if (starts[r] + lens[r] > slots[slot_ids[r]].max_seq) return false;
        }
        int max_m_tot = logits_last_only ? 3072 : MAX_M_VERIFY;
        if (M_tot <= 0 || M_tot > max_m_tot) return false;

        // 1. Per-slot rollback stash + Engram hashes & fast F_NOCACHE pool gather
        std::vector<int64_t> h_t0((size_t)M_tot * 24), h_t1((size_t)M_tot * 24);
        for (int r = 0; r < n_reqs; ++r) {
            auto& sl = slots[slot_ids[r]];
            int mr = lens[r];
            if (save_verify_stash) {
                sl.pos_before = starts[r];
                std::memcpy(sl.engram_hist_before, sl.engram_hist, sizeof(sl.engram_hist));
                sl.verify_toks.assign(tok_ptrs[r], tok_ptrs[r] + mr);
                sl.has_verify_stash = true;
            } else {
                sl.has_verify_stash = false;
            }
            if (engram.initialized) {
                int64_t new_hist[3];
                engram.compute_hashes(tok_ptrs[r], mr, sl.engram_hist,
                                      h_t0.data() + (size_t)m_offs[r] * 24,
                                      h_t1.data() + (size_t)m_offs[r] * 24, new_hist);
                std::memcpy(sl.engram_hist, new_hist, sizeof(new_hist));
            }
        }
        bool bv_eng0_async = false;
        bool bv_eng1_async = false;
        if (engram.initialized) {
            if (M_tot > 24 && !engram.gather_or_prefetch_async(0, h_t0.data(), M_tot * 24,
                                                               (uint8_t*)eng_raw_w[0].cpu_ptr, (uint8_t*)eng_raw_s[0].cpu_ptr)) {
                bv_eng0_async = true;
            } else {
                if (M_tot <= 24) {
                    engram.gather_sync(0, h_t0.data(), M_tot * 24,
                                       (uint8_t*)eng_raw_w[0].cpu_ptr, (uint8_t*)eng_raw_s[0].cpu_ptr);
                }
                if (!engram.gather_or_prefetch_async(1, h_t1.data(), M_tot * 24,
                                                     (uint8_t*)eng_raw_w[1].cpu_ptr, (uint8_t*)eng_raw_s[1].cpu_ptr)) {
                    bv_eng1_async = true;
                }
            }
        }

        // 2. Pack token IDs, positions, window ring slots, RoPE cos/sin, and r=2 compressor cos/sin!
        int32_t* tids = (int32_t*)tok_ids_buf.cpu_ptr;
        uint32_t* qp  = (uint32_t*)q_pos_buf.cpu_ptr;
        uint32_t* ws  = (uint32_t*)win_slot_buf.cpu_ptr;
        int n_comp_r2[MAX_SLOTS];
        for (int r = 0; r < n_reqs; ++r) {
            int mr = lens[r], off = m_offs[r], st = starts[r];
            int wcap = slots[slot_ids[r]].win_cap;
            std::memcpy(tids + off, tok_ptrs[r], (size_t)mr * sizeof(int32_t));
            for (int i = 0; i < mr; ++i) {
                qp[off + i] = (uint32_t)(st + i);
                ws[off + i] = (uint32_t)((st + i) % wcap);
            }
            std::memcpy((float*)step_cos_l.cpu_ptr + (size_t)off * 32, cos_local_host.data() + (size_t)st * 32, (size_t)mr * 32 * sizeof(float));
            std::memcpy((float*)step_sin_l.cpu_ptr + (size_t)off * 32, sin_local_host.data() + (size_t)st * 32, (size_t)mr * 32 * sizeof(float));
            std::memcpy((float*)step_cos_c.cpu_ptr + (size_t)off * 32, cos_comp_host.data()  + (size_t)st * 32, (size_t)mr * 32 * sizeof(float));
            std::memcpy((float*)step_sin_c.cpu_ptr + (size_t)off * 32, sin_comp_host.data()  + (size_t)st * 32, (size_t)mr * 32 * sizeof(float));

            n_comp_r2[r] = ((st % 2) + mr) / 2;
            int cs2 = st / 2;
            for (int o = 0; o < n_comp_r2[r]; ++o) {
                int p_abs = (cs2 + o) * 2;
                std::memcpy((float*)comp_cos_c.cpu_ptr + (size_t)(off + o) * 32, cos_comp_host.data() + (size_t)p_abs * 32, 32 * sizeof(float));
                std::memcpy((float*)comp_sin_c.cpu_ptr + (size_t)(off + o) * 32, sin_comp_host.data() + (size_t)p_abs * 32, 32 * sizeof(float));
            }
        }

        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);

        int h_cur = 0;
        {
            mm_enc_set_pipeline(ctx, p_embed_hc);
            EmbedHCParams p{(uint32_t)M_tot, H_DIM};
            mm_argtable_set_addr(at, 0, tok_ids_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, W.embed.gpu_addr);
            mm_argtable_set_addr(at, 2, h_buf[h_cur].gpu_addr);
            mm_argtable_set_addr(at, 3, pre_buf[h_cur].gpu_addr);
            mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H_DIM + 255u) / 256u, (uint32_t)M_tot, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }

        int cur_kv_src = -1;
        int cur_cand_len[MAX_SLOTS] = {};

        for (int l = 0; l < N_LAYERS; ++l) {
            if (l == 1 && bv_eng0_async) {
                mm_enc_end(ctx);
                uint64_t tkt = mm_cmd_submit_async(ctx);
                engram.wait_prefetch();
                if (!engram.gather_or_prefetch_async(1, h_t1.data(), M_tot * 24,
                                                     (uint8_t*)eng_raw_w[1].cpu_ptr, (uint8_t*)eng_raw_s[1].cpu_ptr)) {
                    bv_eng1_async = true;
                }
                mm_cmd_queue_wait_ticket(ctx, tkt); // Move 37 R9: GPU-side MTL4 waitForEvent (zero CPU stall, strict CB ordering!)
                mm_cmd_begin(ctx);
                mm_enc_begin(ctx);
                bv_eng0_async = false;
            }
            if (l == 14 && bv_eng1_async) {
                mm_enc_end(ctx);
                uint64_t tkt = mm_cmd_submit_async(ctx);
                engram.wait_prefetch();
                mm_cmd_queue_wait_ticket(ctx, tkt); // GPU-side MTL4 waitForEvent (zero CPU stall, strict CB ordering!)
                mm_cmd_begin(ctx);
                mm_enc_begin(ctx);
                bv_eng1_async = false;
            }
            const auto& blk = W.layers[l];

            // Optional Engram (batched across M_tot!)
            int eng_t = engram_table_idx(l);
            if (eng_t >= 0 && engram.initialized) {
                {
                    mm_enc_set_pipeline(ctx, p_eng_unpack);
                    EngramUnpackParams p{(uint32_t)M_tot};
                    mm_argtable_set_addr(at, 0, eng_raw_w[eng_t].gpu_addr);
                    mm_argtable_set_addr(at, 1, eng_raw_s[eng_t].gpu_addr);
                    mm_argtable_set_addr(at, 2, eng_in_q.gpu_addr);
                    mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, ((uint32_t)M_tot * 6144u + 255u) / 256u, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
                enc_mxfp8(eng_in_q.gpu_addr, blk.eng_wkv, eng_wkv_out.gpu_addr, (uint32_t)M_tot, 25600u, 6144u);
                mm_enc_barrier(ctx);
                {
                    mm_enc_set_pipeline(ctx, p_eng_gate);
                    EngramGateParams p{(uint32_t)M_tot, H_DIM, NORM_EPS};
                    mm_argtable_set_addr(at, 0, h_buf[h_cur].gpu_addr);
                    mm_argtable_set_addr(at, 1, eng_wkv_out.gpu_addr);
                    mm_argtable_set_addr(at, 2, blk.eng_q_weight.gpu_addr);
                    mm_argtable_set_addr(at, 3, blk.eng_k_weight.gpu_addr);
                    mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (uint32_t)M_tot, 4, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
            }

            if (capture_dspark && l >= 37 && l <= 39) {
                mm_enc_set_pipeline(ctx, p_capture_tap);
                CaptureTapParams p{(uint32_t)M_tot, H_DIM, (uint32_t)(l - 37)};
                mm_argtable_set_addr(at, 0, h_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 1, dspark_tap_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H_DIM + 255u) / 256u, (uint32_t)M_tot, 1, 256, 1, 1);
            }

            // --- ATTENTION SUBLAYER (dense weights shared across ALL M_tot tokens!) ---
            int h_next = 1 - h_cur;
            bool use_hc_nax_b = (M_tot >= 128) && !diag_no_hc_nax;
            if (use_hc_nax_b) {
                enc_hc_mixes_nax_fused(h_buf[h_cur].gpu_addr, blk.hc_attn_fn, blk.hc_attn_scale, blk.hc_attn_base,
                                       pre_buf[h_next].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr, (uint32_t)M_tot);
            } else {
                enc_hc_mixes_part(h_buf[h_cur].gpu_addr, blk.hc_attn_fn, (uint32_t)M_tot);
            }
            {
                mm_enc_set_pipeline(ctx, p_hc_pre_norm);
                HCPreNormParams p{(uint32_t)M_tot, H_DIM, NORM_EPS, 1u};
                mm_argtable_set_addr(at, 0, h_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 1, pre_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 2, blk.attn_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, x_norm_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, x_q_buf.gpu_addr);
                mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (uint32_t)M_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            if (!use_hc_nax_b) {
                enc_hc_mixes_finish(blk.hc_attn_scale, blk.hc_attn_base,
                                    pre_buf[h_next].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr, (uint32_t)M_tot);
            }
            enc_mxfp8_pair(x_q_buf.gpu_addr,
                           blk.wq_a, qa_buf.gpu_addr, Q_LORA_RANK,
                           blk.wkv,  kvi_buf.gpu_addr, HEAD_DIM,
                           (uint32_t)M_tot, H_DIM);
            mm_enc_barrier(ctx);

            int ratio = blk.compress_ratio;
            uint64_t cos_attn = (ratio > 0) ? step_cos_c.gpu_addr : step_cos_l.gpu_addr;
            uint64_t sin_attn = (ratio > 0) ? step_sin_c.gpu_addr : step_sin_l.gpu_addr;

            // Move 37 R10: Single-Dispatch Ragged 2D qkv_norm_rope_pack (replaces 40*n_reqs serial dispatches!)
            {
                QKVPrepRaggedParams qp{};
                qp.n_reqs = (uint32_t)n_reqs;
                qp.q_rank = Q_LORA_RANK;
                qp.head_dim = HEAD_DIM;
                qp.rope_dim = ROPE_DIM;
                qp.norm_eps = NORM_EPS;
                uint32_t max_mr = 0u;
                for (int r = 0; r < n_reqs; ++r) {
                    qp.m_off[r] = (uint32_t)m_offs[r];
                    qp.lens[r]  = (uint32_t)lens[r];
                    qp.win_cap[r] = (uint32_t)slots[slot_ids[r]].win_cap;
                    qp.kv_win_addr[r] = slots[slot_ids[r]].kv_win[l].gpu_addr;
                    if ((uint32_t)lens[r] > max_mr) max_mr = (uint32_t)lens[r];
                }
                mm_enc_set_pipeline(ctx, p_qkv_prep_ragged_r10);
                mm_argtable_set_addr(at, 0, qa_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, kvi_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, blk.q_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, blk.kv_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, cos_attn);
                mm_argtable_set_addr(at, 5, sin_attn);
                mm_argtable_set_addr(at, 6, qr_q_buf.gpu_addr);
                mm_argtable_set_addr(at, 7, win_slot_buf.gpu_addr);
                mm_argtable_set_addr(at, 8, mm_push_constants(ctx, &qp, sizeof(qp)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, max_mr, (uint32_t)n_reqs, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx);

            // Batched wq_b + RoPE across ALL M_tot!
            enc_mxfp8(qr_q_buf.gpu_addr, blk.wq_b, q_buf.gpu_addr, (uint32_t)M_tot, N_HEADS * HEAD_DIM, Q_LORA_RANK);
            mm_enc_barrier(ctx);
            {
                mm_enc_set_pipeline(ctx, p_rope_q);
                RopeQParams p{(uint32_t)M_tot, N_HEADS, HEAD_DIM, 0u};
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, cos_attn);
                mm_argtable_set_addr(at, 2, sin_attn);
                mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, N_HEADS * 2u, (uint32_t)M_tot, 1, 32, 1, 1);
            }

            // Optional Compressor (shared wkv/wgate projection across M_tot, per-slot pool + wk!)
            if (blk.has_compressor) {
                cur_kv_src = kv_src_idx(l);
                int r_comp = blk.compress_ratio;
                enc_bf16(x_norm_buf.gpu_addr, blk.comp_wkv.gpu_addr, comp_kv_f32.gpu_addr,
                         (uint32_t)M_tot, HEAD_DIM, H_DIM, 1u, 1.0f);
                if (r_comp > 1) {
                    enc_bf16(x_norm_buf.gpu_addr, blk.comp_wgate.gpu_addr, comp_g_f32.gpu_addr,
                             (uint32_t)M_tot, HEAD_DIM, H_DIM, 1u, 1.0f);
                }
                mm_enc_barrier(ctx);

                // Move 37 R8: Zero-Blit Batched Compressor Stash (replaces up to 128 serial blits with 1 dispatch!)
                if (r_comp > 1 && save_verify_stash) {
                    CompStashBatchedParams sp{};
                    sp.n_reqs = (uint32_t)n_reqs;
                    sp.dim = HEAD_DIM;
                    uint32_t max_rows = 1u;
                    for (int r = 0; r < n_reqs; ++r) {
                        auto& sl = slots[slot_ids[r]];
                        uint32_t hc = (uint32_t)(starts[r] % r_comp);
                        sp.m_off[r] = (uint32_t)m_offs[r];
                        sp.lens[r]  = (uint32_t)lens[r];
                        sp.has_carry[r] = hc;
                        sp.carry_kv_addr[r] = sl.comp_carry_kv[cur_kv_src].gpu_addr;
                        sp.carry_g_addr[r]  = sl.comp_carry_g[cur_kv_src].gpu_addr;
                        sp.dst_kv_addr[r]   = sl.verify_comp_kv[cur_kv_src].gpu_addr;
                        sp.dst_g_addr[r]    = sl.verify_comp_g[cur_kv_src].gpu_addr;
                        if (hc + (uint32_t)lens[r] > max_rows) max_rows = hc + (uint32_t)lens[r];
                    }
                    mm_enc_set_pipeline(ctx, p_comp_stash_batched_r8);
                    mm_argtable_set_addr(at, 0, comp_kv_f32.gpu_addr);
                    mm_argtable_set_addr(at, 1, comp_g_f32.gpu_addr);
                    mm_argtable_set_addr(at, 2, mm_push_constants(ctx, &sp, sizeof(sp)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, max_rows, (uint32_t)n_reqs, 1, 128, 1, 1);
                    mm_enc_barrier(ctx);
                }

                int r_nout[MAX_SLOTS] = {};
                bool any_nout = false;
                mm_enc_set_pipeline(ctx, p_comp_pool);
                for (int r = 0; r < n_reqs; ++r) {
                    auto& sl = slots[slot_ids[r]];
                    int mr = lens[r], off = m_offs[r], st = starts[r];
                    int has_carry = (r_comp > 1) ? (st % r_comp) : 0;
                    int n_out = (has_carry + mr) / r_comp;
                    int dst_off = st / r_comp;
                    r_nout[r] = n_out;
                    if (n_out <= 0) continue;
                    any_nout = true;
                    uint64_t c_cos = ((r_comp == 1) ? step_cos_c.gpu_addr : comp_cos_c.gpu_addr) + (size_t)off * 32u * 4u;
                    uint64_t c_sin = ((r_comp == 1) ? step_sin_c.gpu_addr : comp_sin_c.gpu_addr) + (size_t)off * 32u * 4u;
                    CompressorPoolParams p{(uint32_t)mr, (uint32_t)r_comp, (uint32_t)has_carry, (uint32_t)n_out, (uint32_t)dst_off, NORM_EPS};
                    mm_argtable_set_addr(at, 0, comp_kv_f32.gpu_addr + (size_t)off * HEAD_DIM * 4u);
                    mm_argtable_set_addr(at, 1, (r_comp > 1) ? (comp_g_f32.gpu_addr + (size_t)off * HEAD_DIM * 4u) : (comp_kv_f32.gpu_addr + (size_t)off * HEAD_DIM * 4u));
                    mm_argtable_set_addr(at, 2, (r_comp > 1) ? sl.comp_carry_kv[cur_kv_src].gpu_addr : comp_kv_f32.gpu_addr);
                    mm_argtable_set_addr(at, 3, (r_comp > 1) ? sl.comp_carry_g[cur_kv_src].gpu_addr  : comp_kv_f32.gpu_addr);
                    mm_argtable_set_addr(at, 4, blk.comp_norm.gpu_addr);
                    mm_argtable_set_addr(at, 5, c_cos);
                    mm_argtable_set_addr(at, 6, c_sin);
                    mm_argtable_set_addr(at, 7, comp_latent_buf.gpu_addr + (size_t)off * HEAD_DIM * 2u);
                    mm_argtable_set_addr(at, 8, sl.kv_comp[cur_kv_src].gpu_addr);
                    mm_argtable_set_addr(at, 9, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (uint32_t)n_out, 1, 1, 256, 1, 1);
                }
                if (any_nout) {
                    mm_enc_barrier(ctx);
                    for (int r = 0; r < n_reqs; ++r) {
                        if (r_nout[r] <= 0) continue;
                        int off = m_offs[r];
                        enc_bf16(comp_latent_buf.gpu_addr + (size_t)off * HEAD_DIM * 2u, blk.idx_wk.gpu_addr,
                                 idx_k_bf16.gpu_addr + (size_t)off * INDEX_DIM * 2u, (uint32_t)r_nout[r], INDEX_DIM, HEAD_DIM, 0u, 1.0f);
                    }
                    mm_enc_barrier(ctx);
                    mm_enc_set_pipeline(ctx, p_idx_k_pack);
                    for (int r = 0; r < n_reqs; ++r) {
                        if (r_nout[r] <= 0) continue;
                        auto& sl = slots[slot_ids[r]];
                        int off = m_offs[r], st = starts[r];
                        int dst_off = st / r_comp;
                        uint64_t c_cos = ((r_comp == 1) ? step_cos_c.gpu_addr : comp_cos_c.gpu_addr) + (size_t)off * 32u * 4u;
                        uint64_t c_sin = ((r_comp == 1) ? step_sin_c.gpu_addr : comp_sin_c.gpu_addr) + (size_t)off * 32u * 4u;
                        IdxKPackParams kp{(uint32_t)r_nout[r], (uint32_t)dst_off, NORM_EPS};
                        mm_argtable_set_addr(at, 0, idx_k_bf16.gpu_addr + (size_t)off * INDEX_DIM * 2u);
                        mm_argtable_set_addr(at, 1, blk.idx_k_norm.gpu_addr);
                        mm_argtable_set_addr(at, 2, c_cos);
                        mm_argtable_set_addr(at, 3, c_sin);
                        mm_argtable_set_addr(at, 4, sl.idx_k[cur_kv_src].gpu_addr);
                        mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &kp, sizeof(kp)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (uint32_t)r_nout[r], 1, 1, 128, 1, 1);
                    }
                }
                bool any_carry = false;
                if (r_comp > 1) {
                    CompCarryBatchedParams cp{};
                    cp.n_reqs = (uint32_t)n_reqs;
                    cp.dim = HEAD_DIM;
                    for (int r = 0; r < n_reqs; ++r) {
                        auto& sl = slots[slot_ids[r]];
                        int mr = lens[r], off = m_offs[r], st = starts[r];
                        if (((st + mr) % 2) == 1) {
                            any_carry = true;
                            cp.active[r] = 1u;
                            cp.src_row[r] = (uint32_t)(off + mr - 1);
                            cp.carry_kv_addr[r] = sl.comp_carry_kv[cur_kv_src].gpu_addr;
                            cp.carry_g_addr[r]  = sl.comp_carry_g[cur_kv_src].gpu_addr;
                        }
                    }
                    if (any_carry) {
                        mm_enc_set_pipeline(ctx, p_comp_carry_batched_r8);
                        mm_argtable_set_addr(at, 0, comp_kv_f32.gpu_addr);
                        mm_argtable_set_addr(at, 1, comp_g_f32.gpu_addr);
                        mm_argtable_set_addr(at, 2, mm_push_constants(ctx, &cp, sizeof(cp)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (uint32_t)n_reqs, 1, 1, 128, 1, 1);
                    }
                }
                if (any_nout || any_carry) mm_enc_barrier(ctx);
                for (int r = 0; r < n_reqs; ++r) {
                    slots[slot_ids[r]].comp_len[cur_kv_src] = (starts[r] + lens[r]) / r_comp;
                }
            }

            // Optional Indexer (shared idx_wq_b + weights_proj across M_tot, per-slot score + topk!)
            if (blk.has_indexer) {
                bool any_keys = false;
                for (int r = 0; r < n_reqs; ++r) if (slots[slot_ids[r]].comp_len[cur_kv_src] > 0) any_keys = true;
                if (any_keys) {
                    enc_mxfp8(qr_q_buf.gpu_addr, blk.idx_wq_b, idx_q_buf.gpu_addr,
                              (uint32_t)M_tot, INDEX_HEADS * INDEX_DIM, Q_LORA_RANK);
                    float w_scale = 1.0f / std::sqrt((float)INDEX_DIM * (float)INDEX_HEADS);
                    enc_bf16(x_norm_buf.gpu_addr, blk.idx_weights_proj.gpu_addr, idx_w_buf.gpu_addr,
                             (uint32_t)M_tot, INDEX_HEADS, H_DIM, 0u, w_scale);
                    mm_enc_barrier(ctx);
                    {
                        mm_enc_set_pipeline(ctx, p_rope_q);
                        RopeQParams p{(uint32_t)M_tot, INDEX_HEADS, INDEX_DIM, 1u};
                        mm_argtable_set_addr(at, 0, idx_q_buf.gpu_addr);
                        mm_argtable_set_addr(at, 1, step_cos_c.gpu_addr);
                        mm_argtable_set_addr(at, 2, step_sin_c.gpu_addr);
                        mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, INDEX_HEADS * (INDEX_DIM / 32u), (uint32_t)M_tot, 1, 32, 1, 1);
                        mm_enc_barrier(ctx);
                    }
                    size_t sc_stride = logits_last_only ? 16384u : (size_t)MAX_SEQ;
                    for (int r = 0; r < n_reqs; ++r) {
                        auto& sl = slots[slot_ids[r]];
                        int n_keys = sl.comp_len[cur_kv_src];
                        if (n_keys <= 0) continue;
                        int mr = lens[r], off = m_offs[r];
                        bool use_cands = (l > CAND_SRC_LAYER) && (cur_cand_len[r] > 0);
                        uint32_t m_cands = use_cands ? (uint32_t)cur_cand_len[r] : (uint32_t)n_keys;
                        IdxScoreParams sp{(uint32_t)mr, (uint32_t)n_keys, m_cands, (uint32_t)ratio, use_cands ? 1u : 0u};
                        mm_argtable_set_addr(at, 0, idx_q_buf.gpu_addr + (size_t)off * INDEX_HEADS * INDEX_DIM * 2u);
                        mm_argtable_set_addr(at, 1, sl.idx_k[cur_kv_src].gpu_addr);
                        mm_argtable_set_addr(at, 2, idx_w_buf.gpu_addr + (size_t)off * INDEX_HEADS * 2u);
                        mm_argtable_set_addr(at, 3, cand_rows_buf.gpu_addr + (size_t)off * 16384u * 4u);
                        mm_argtable_set_addr(at, 4, q_pos_buf.gpu_addr + (size_t)off * 4u);
                        mm_argtable_set_addr(at, 5, idx_scores_buf.gpu_addr + (size_t)off * sc_stride * 4u);
                        mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &sp, sizeof(sp)));
                        if (m_cands >= 32u) {
                            mm_enc_set_pipeline(ctx, p_idx_score_nax);
                            mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg(ctx, (m_cands + 63u) / 64u, (uint32_t)mr, 1, 128, 1, 1);
                        } else {
                            mm_enc_set_pipeline(ctx, p_idx_score);
                            mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg(ctx, (m_cands + 3u) / 4u, (uint32_t)mr, 1, 128, 1, 1);
                        }
                    }
                    mm_enc_barrier(ctx);
                    for (int r = 0; r < n_reqs; ++r) {
                        auto& sl = slots[slot_ids[r]];
                        int n_keys = sl.comp_len[cur_kv_src];
                        if (n_keys <= 0) continue;
                        int mr = lens[r], off = m_offs[r];
                        bool use_cands = (l > CAND_SRC_LAYER) && (cur_cand_len[r] > 0);
                        uint32_t m_cands = use_cands ? (uint32_t)cur_cand_len[r] : (uint32_t)n_keys;
                        bool emit_blks = (l == CAND_SRC_LAYER);
                        if (emit_blks) cur_cand_len[r] = std::min(CAND_TOPK_BLK * CAND_BLK_SIZE, ((n_keys + 7) / 8) * 8);
                        mm_enc_set_pipeline(ctx, p_idx_topk);
                        IdxTopKParams tp{(uint32_t)mr, m_cands, INDEX_TOPK, use_cands ? 1u : 0u, emit_blks ? 1u : 0u, (uint32_t)ratio};
                        mm_argtable_set_addr(at, 0, idx_scores_buf.gpu_addr + (size_t)off * sc_stride * 4u);
                        mm_argtable_set_addr(at, 1, cand_rows_buf.gpu_addr + (size_t)off * 16384u * 4u);
                        mm_argtable_set_addr(at, 2, q_pos_buf.gpu_addr + (size_t)off * 4u);
                        mm_argtable_set_addr(at, 3, ci_buf.gpu_addr + (size_t)off * INDEX_TOPK * 4u);
                        mm_argtable_set_addr(at, 4, cand_rows_buf.gpu_addr + (size_t)off * 16384u * 4u);
                        mm_argtable_set_addr(at, 5, cand_cnt_buf.gpu_addr + (size_t)off * 4u);
                        mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &tp, sizeof(tp)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (uint32_t)mr, 1, 1, 256, 1, 1);
                    }
                    mm_enc_barrier(ctx);
                } else {
                    mm_enc_barrier(ctx);
                }
            } else {
                mm_enc_barrier(ctx);
            }

            // Per-slot CSA2 Attention (R-invariant Split-K for verify tot_k>64, Direct for tot_k<=64 or batched short prefill!)
            uint32_t r_nsplits[MAX_SLOTS] = {};
            bool any_splitk = false;
            for (int r = 0; r < n_reqs; ++r) {
                auto& sl = slots[slot_ids[r]];
                int mr = lens[r], off = m_offs[r], st = starts[r];
                uint32_t w_slots = (uint32_t)std::min(st + mr, SWA_WIN);
                uint32_t c_len   = (ratio > 0 && cur_kv_src >= 0) ? (uint32_t)sl.comp_len[cur_kv_src] : 0u;
                uint32_t c_slots = (c_len > 0u) ? std::min(c_len, (uint32_t)INDEX_TOPK) : 0u;
                uint32_t tot_k   = w_slots + c_slots;
                if (tot_k <= 64u || logits_last_only || (off + mr) > MAX_M_VERIFY) {
                    mm_enc_set_pipeline(ctx, p_csa2_direct);
                    CSA2AttnParams p{(uint32_t)mr, w_slots, c_slots, (uint32_t)sl.win_cap, c_len, 1u, 0u, 1.0f / std::sqrt((float)HEAD_DIM)};
                    mm_argtable_set_addr(at, 0, q_buf.gpu_addr + (size_t)off * N_HEADS * HEAD_DIM * 2u);
                    mm_argtable_set_addr(at, 1, sl.kv_win[l].gpu_addr);
                    mm_argtable_set_addr(at, 2, (c_len > 0u) ? sl.kv_comp[cur_kv_src].gpu_addr : sl.kv_win[l].gpu_addr);
                    mm_argtable_set_addr(at, 3, q_pos_buf.gpu_addr + (size_t)off * 4u);
                    mm_argtable_set_addr(at, 4, ci_buf.gpu_addr + (size_t)off * INDEX_TOPK * 4u);
                    mm_argtable_set_addr(at, 5, blk.attn_sink.gpu_addr);
                    mm_argtable_set_addr(at, 6, cos_attn + (size_t)off * 32u * 4u);
                    mm_argtable_set_addr(at, 7, sin_attn + (size_t)off * 32u * 4u);
                    mm_argtable_set_addr(at, 8, attn_out_q.gpu_addr + (size_t)off * N_HEADS * HEAD_DIM * 2u);
                    mm_argtable_set_addr(at, 9, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 64u, (uint32_t)mr, 1, 32, 1, 1);
                } else {
                    uint32_t w_sk = (uint32_t)SWA_WIN;
                    uint32_t ns = std::min(10u, 2u + (c_slots + 63u) / 64u);
                    r_nsplits[r] = ns;
                    any_splitk = true;
                    uint64_t part_r = attn_partial_buf.gpu_addr + (size_t)off * N_HEADS * 10u * 514u * 4u;
                    mm_enc_set_pipeline(ctx, p_csa2_splitk);
                    CSA2AttnParams p{(uint32_t)mr, w_sk, c_slots, (uint32_t)sl.win_cap, c_len, ns, 0u, 1.0f / std::sqrt((float)HEAD_DIM)};
                    mm_argtable_set_addr(at, 0, q_buf.gpu_addr + (size_t)off * N_HEADS * HEAD_DIM * 2u);
                    mm_argtable_set_addr(at, 1, sl.kv_win[l].gpu_addr);
                    mm_argtable_set_addr(at, 2, (c_len > 0u) ? sl.kv_comp[cur_kv_src].gpu_addr : sl.kv_win[l].gpu_addr);
                    mm_argtable_set_addr(at, 3, q_pos_buf.gpu_addr + (size_t)off * 4u);
                    mm_argtable_set_addr(at, 4, ci_buf.gpu_addr + (size_t)off * INDEX_TOPK * 4u);
                    mm_argtable_set_addr(at, 5, part_r);
                    mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 16u, (uint32_t)mr, ns, 128, 1, 1);
                }
            }
            mm_enc_barrier(ctx);
            if (any_splitk) {
                mm_enc_set_pipeline(ctx, p_csa2_merge);
                for (int r = 0; r < n_reqs; ++r) {
                    if (r_nsplits[r] == 0u) continue;
                    int mr = lens[r], off = m_offs[r];
                    uint64_t part_r = attn_partial_buf.gpu_addr + (size_t)off * N_HEADS * 10u * 514u * 4u;
                    CSA2MergeParams mp{(uint32_t)mr, 0u, r_nsplits[r]};
                    mm_argtable_set_addr(at, 0, part_r);
                    mm_argtable_set_addr(at, 1, blk.attn_sink.gpu_addr);
                    mm_argtable_set_addr(at, 2, cos_attn + (size_t)off * 32u * 4u);
                    mm_argtable_set_addr(at, 3, sin_attn + (size_t)off * 32u * 4u);
                    mm_argtable_set_addr(at, 4, attn_out_q.gpu_addr + (size_t)off * N_HEADS * HEAD_DIM * 2u);
                    mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &mp, sizeof(mp)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 256u, (uint32_t)mr, 1, 128, 1, 1);
                }
                mm_enc_barrier(ctx);
            }

            // Batched wo_a -> wo_b -> hc_post (Move 37 R10: fused with FFN hc_mix when M_tot >= 128!)
            enc_woa_quant(attn_out_q.gpu_addr, blk.wo_a_mx, woa_out_q.gpu_addr, (uint32_t)M_tot);
            enc_mxfp8(woa_out_q.gpu_addr, blk.wo_b, wob_out.gpu_addr, (uint32_t)M_tot, H_DIM, O_TOTAL);
            mm_enc_barrier(ctx);
            bool fused_ffn_hc_b = (M_tot >= 128) && !diag_no_hc_nax;
            if (fused_ffn_hc_b) {
                enc_hc_post_mix_r10(wob_out.gpu_addr, h_buf[h_cur].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr,
                                    h_buf[h_next].gpu_addr, blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base,
                                    pre_buf[h_cur].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr, (uint32_t)M_tot);
                mm_enc_barrier(ctx);
            } else {
                mm_enc_set_pipeline(ctx, p_hc_post);
                HCPostParams p{(uint32_t)M_tot, H_DIM};
                mm_argtable_set_addr(at, 0, wob_out.gpu_addr);
                mm_argtable_set_addr(at, 1, h_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 2, post_buf.gpu_addr);
                mm_argtable_set_addr(at, 3, comb_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, h_buf[h_next].gpu_addr);
                mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H_DIM + 255u) / 256u, (uint32_t)M_tot, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            h_cur = h_next;
            h_next = 1 - h_cur;

            // --- MoE FFN SUBLAYER (Globally deduplicated across ALL M_tot tokens!) ---
            bool use_hc_nax_ffn_b = fused_ffn_hc_b;
            if (!fused_ffn_hc_b) {
                enc_hc_mixes_part(h_buf[h_cur].gpu_addr, blk.hc_ffn_fn, (uint32_t)M_tot);
            }
            {
                mm_enc_set_pipeline(ctx, p_hc_pre_norm);
                HCPreNormParams p{(uint32_t)M_tot, H_DIM, NORM_EPS, 1u};
                mm_argtable_set_addr(at, 0, h_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 1, pre_buf[h_cur].gpu_addr);
                mm_argtable_set_addr(at, 2, blk.ffn_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, x_norm_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, x_q_buf.gpu_addr);
                mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (uint32_t)M_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            if (!use_hc_nax_ffn_b) {
                enc_hc_mixes_finish(blk.hc_ffn_scale, blk.hc_ffn_base,
                                    pre_buf[h_next].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr, (uint32_t)M_tot);
            }
            if (M_tot <= MAX_M_VERIFY) {
                if (M_tot >= 48) {
                    // Move 37 R10: 3-Way Concurrent Wave MoE for M_tot=48..256 (ZERO moe_gather_hot; -8.0% @ M=128, unlocks c64!)
                    enc_moe_gate(x_norm_buf.gpu_addr, blk.gate_w, blk.gate_bias, (uint32_t)M_tot, N_EXPERTS, TOP_K);
                    if (M_tot <= 64) {
                        enc_mxfp8_pair(x_q_buf.gpu_addr,
                                       blk.shared_w1, shared_inter_buf.gpu_addr, MOE_INTER,
                                       blk.shared_w3, shared_up_buf.gpu_addr,    MOE_INTER,
                                       (uint32_t)M_tot, H_DIM);
                        mm_enc_barrier(ctx);
                        enc_moe_3way_wave_r10((uint32_t)M_tot, N_EXPERTS, TOP_K,
                                              blk.shared_w2, blk.experts_w1, blk.experts_w3, blk.experts_w2, true);
                    } else {
                        mm_enc_set_pipeline(ctx, p_shared_w13_nax_r10_bm64);
                        SharedW13Bk128Params sp{(uint32_t)M_tot, MOE_INTER, H_DIM, SWIGLU_LIMIT};
                        mm_argtable_set_addr(at, 0, x_q_buf.gpu_addr);
                        mm_argtable_set_addr(at, 1, blk.shared_w1.w.gpu_addr);
                        mm_argtable_set_addr(at, 2, blk.shared_w1.s.gpu_addr);
                        mm_argtable_set_addr(at, 3, blk.shared_w3.w.gpu_addr);
                        mm_argtable_set_addr(at, 4, blk.shared_w3.s.gpu_addr);
                        mm_argtable_set_addr(at, 5, shared_inter_buf.gpu_addr);
                        mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &sp, sizeof(sp)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, MOE_INTER / 32u, ((uint32_t)M_tot + 63u) / 64u, 1, 128, 1, 1);
                        mm_enc_barrier(ctx);
                        enc_moe_3way_wave_r10((uint32_t)M_tot, N_EXPERTS, TOP_K,
                                              blk.shared_w2, blk.experts_w1, blk.experts_w3, blk.experts_w2, false);
                    }
                } else {
                    enc_moe_gate_scores_only(x_norm_buf.gpu_addr, blk.gate_w, blk.gate_bias, (uint32_t)M_tot, N_EXPERTS, TOP_K);
                    enc_mxfp8_pair(x_q_buf.gpu_addr,
                                   blk.shared_w1, shared_inter_buf.gpu_addr, MOE_INTER,
                                   blk.shared_w3, shared_up_buf.gpu_addr,    MOE_INTER,
                                   (uint32_t)M_tot, H_DIM);
                    mm_enc_barrier(ctx);
                    enc_moe_gate_topk_group((uint32_t)M_tot, N_EXPERTS, TOP_K);
                    {
                        mm_enc_set_pipeline(ctx, p_swiglu_pre);
                        SwiGLUPrefillParams sp{(uint32_t)M_tot, MOE_INTER, 0u, SWIGLU_LIMIT};
                        mm_argtable_set_addr(at, 0, shared_inter_buf.gpu_addr);
                        mm_argtable_set_addr(at, 1, shared_up_buf.gpu_addr);
                        mm_argtable_set_addr(at, 2, topk_w_buf.gpu_addr);
                        mm_argtable_set_addr(at, 3, shared_inter_buf.gpu_addr);
                        mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &sp, sizeof(sp)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, ((uint32_t)M_tot * MOE_INTER + 255u) / 256u, 1, 1, 256, 1, 1);
                    }
                    mm_enc_barrier(ctx);
                    // Overlap shared_w2 with routed experts w13/w2 (saves 40 barriers!)
                    uint32_t sw2_sk = 1u;
                    enc_mxfp8_launch(shared_inter_buf.gpu_addr, blk.shared_w2, shared_out_buf.gpu_addr, (uint32_t)M_tot, H_DIM, MOE_INTER, 0, sw2_sk);
                    {
                        mm_enc_set_pipeline(ctx, p_moe_w13_c);
                        MoEMxFP4Params p{(uint32_t)M_tot, TOP_K, MOE_INTER, H_DIM, SWIGLU_LIMIT};
                        mm_argtable_set_addr(at, 0, x_q_buf.gpu_addr);
                        mm_argtable_set_addr(at, 1, blk.experts_w1.w.gpu_addr);
                        mm_argtable_set_addr(at, 2, blk.experts_w1.s.gpu_addr);
                        mm_argtable_set_addr(at, 3, blk.experts_w3.w.gpu_addr);
                        mm_argtable_set_addr(at, 4, blk.experts_w3.s.gpu_addr);
                        mm_argtable_set_addr(at, 5, topk_w_buf.gpu_addr);
                        mm_argtable_set_addr(at, 6, n_uniq_buf.gpu_addr);
                        mm_argtable_set_addr(at, 7, uniq_exp_buf.gpu_addr);
                        mm_argtable_set_addr(at, 8, uniq_start_buf.gpu_addr);
                        mm_argtable_set_addr(at, 9, uniq_cnt_buf.gpu_addr);
                        mm_argtable_set_addr(at, 10, pair_tok_buf.gpu_addr);
                        mm_argtable_set_addr(at, 11, pair_slot_buf.gpu_addr);
                        mm_argtable_set_addr(at, 12, moe_inter_buf.gpu_addr);
                        mm_argtable_set_addr(at, 13, mm_push_constants(ctx, &p, sizeof(p)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, indirect_w13_buf.gpu_addr, 256, 1, 1);
                        mm_enc_barrier(ctx);
                    }
                    if (sw2_sk > 1u) {
                        enc_splitk_reduce(0, shared_out_buf.gpu_addr, (uint32_t)M_tot * H_DIM, sw2_sk, 0u);
                    }
                    {
                        mm_enc_set_pipeline(ctx, p_moe_w2_c);
                        MoEMxFP4Params p{(uint32_t)M_tot, TOP_K, H_DIM, MOE_INTER, 0.0f};
                        mm_argtable_set_addr(at, 0, moe_inter_buf.gpu_addr);
                        mm_argtable_set_addr(at, 1, blk.experts_w2.w.gpu_addr);
                        mm_argtable_set_addr(at, 2, blk.experts_w2.s.gpu_addr);
                        mm_argtable_set_addr(at, 3, n_uniq_buf.gpu_addr);
                        mm_argtable_set_addr(at, 4, uniq_exp_buf.gpu_addr);
                        mm_argtable_set_addr(at, 5, uniq_start_buf.gpu_addr);
                        mm_argtable_set_addr(at, 6, uniq_cnt_buf.gpu_addr);
                        mm_argtable_set_addr(at, 7, pair_tok_buf.gpu_addr);
                        mm_argtable_set_addr(at, 8, pair_slot_buf.gpu_addr);
                        mm_argtable_set_addr(at, 9, moe_routed_buf.gpu_addr);
                        mm_argtable_set_addr(at, 10, mm_push_constants(ctx, &p, sizeof(p)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, indirect_w2_buf.gpu_addr, 128, 1, 1);
                        mm_enc_barrier(ctx);
                    }
                }
                {
                    mm_enc_set_pipeline(ctx, p_moe_combine);
                    MoECombineParams p{(uint32_t)M_tot, H_DIM, TOP_K};
                    mm_argtable_set_addr(at, 0, moe_routed_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, shared_out_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, h_buf[h_cur].gpu_addr);
                    mm_argtable_set_addr(at, 3, post_buf.gpu_addr);
                    mm_argtable_set_addr(at, 4, comb_buf.gpu_addr);
                    mm_argtable_set_addr(at, 5, h_buf[h_next].gpu_addr);
                    mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (H_DIM + 255u) / 256u, (uint32_t)M_tot, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
            } else {
                // Batched Short-Prefill Move 37 R7 8-Bucket MoE (M_tot > 64):
                enc_moe_gate(x_norm_buf.gpu_addr, blk.gate_w, blk.gate_bias, (uint32_t)M_tot, N_EXPERTS, TOP_K);
                {
                    mm_enc_set_pipeline(ctx, p_shared_w13_nax_bk128);
                    SharedW13Bk128Params sp{(uint32_t)M_tot, MOE_INTER, H_DIM, SWIGLU_LIMIT};
                    mm_argtable_set_addr(at, 0, x_q_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, blk.shared_w1.w.gpu_addr);
                    mm_argtable_set_addr(at, 2, blk.shared_w1.s.gpu_addr);
                    mm_argtable_set_addr(at, 3, blk.shared_w3.w.gpu_addr);
                    mm_argtable_set_addr(at, 4, blk.shared_w3.s.gpu_addr);
                    mm_argtable_set_addr(at, 5, shared_inter_buf.gpu_addr);
                    mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &sp, sizeof(sp)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, MOE_INTER / 32u, ((uint32_t)M_tot + 127u) / 128u, 1, 128, 1, 1);
                }
                mm_enc_barrier(ctx);
                uint32_t sw2_sk = 1u;
                enc_mxfp8_launch(shared_inter_buf.gpu_addr, blk.shared_w2, shared_out_buf.gpu_addr, (uint32_t)M_tot, H_DIM, MOE_INTER, 0, sw2_sk, false);
                {
                    mm_enc_set_pipeline(ctx, p_moe_build_bkt8);
                    MoEBucketBuildParams p{(uint32_t)M_tot, TOP_K, N_EXPERTS, MOE_INTER / 32u, H_DIM / 64u};
                    mm_argtable_set_addr(at, 0, topk_ids_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, uniq_exp_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, uniq_start_buf.gpu_addr);
                    mm_argtable_set_addr(at, 3, uniq_cnt_buf.gpu_addr);
                    mm_argtable_set_addr(at, 4, pair_tok_buf.gpu_addr);
                    mm_argtable_set_addr(at, 5, pair_slot_buf.gpu_addr);
                    mm_argtable_set_addr(at, 6, indirect_w13_buf.gpu_addr);
                    mm_argtable_set_addr(at, 7, indirect_w2_buf.gpu_addr);
                    mm_argtable_set_addr(at, 8, n_uniq_buf.gpu_addr);
                    mm_argtable_set_addr(at, 9, moe_inv_buf.gpu_addr);
                    mm_argtable_set_addr(at, 10, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
                {
                    mm_enc_set_pipeline(ctx, p_moe_scatter_r9);
                    MoEScatterR9Params sp{(uint32_t)M_tot, H_DIM, TOP_K};
                    mm_argtable_set_addr(at, 0, x_q_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, moe_inv_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_x_sorted_h.gpu_addr);
                    mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &sp, sizeof(sp)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (uint32_t)M_tot, 1u, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
                if (sw2_sk > 1u) enc_splitk_reduce(0, shared_out_buf.gpu_addr, (uint32_t)M_tot * H_DIM, sw2_sk, 0u);
                {
                    MoeW13Bk128Params p13{MOE_INTER, H_DIM, SWIGLU_LIMIT, 0u};
                    uint64_t p13_addr = mm_push_constants(ctx, &p13, sizeof(p13));
                    for (int bkt = 7; bkt >= 0; --bkt) {
                        mm_enc_set_pipeline(ctx, p_moe_w13_r7[bkt]);
                        mm_argtable_set_addr(at, 0, moe_x_sorted_h.gpu_addr);
                        mm_argtable_set_addr(at, 1, blk.experts_w1.w.gpu_addr);
                        mm_argtable_set_addr(at, 2, blk.experts_w1.s.gpu_addr);
                        mm_argtable_set_addr(at, 3, blk.experts_w3.w.gpu_addr);
                        mm_argtable_set_addr(at, 4, blk.experts_w3.s.gpu_addr);
                        mm_argtable_set_addr(at, 5, topk_w_buf.gpu_addr);
                        mm_argtable_set_addr(at, 6, uniq_exp_buf.gpu_addr   + (size_t)bkt * 512u * 4u);
                        mm_argtable_set_addr(at, 7, uniq_start_buf.gpu_addr + (size_t)bkt * 512u * 4u);
                        mm_argtable_set_addr(at, 8, uniq_cnt_buf.gpu_addr   + (size_t)bkt * 512u * 4u);
                        mm_argtable_set_addr(at, 9, pair_slot_buf.gpu_addr);
                        mm_argtable_set_addr(at, 10, moe_inter_buf.gpu_addr);
                        mm_argtable_set_addr(at, 11, n_uniq_buf.gpu_addr + (size_t)bkt * 4u);
                        mm_argtable_set_addr(at, 12, p13_addr);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, indirect_w13_buf.gpu_addr + (size_t)bkt * 16u, 128u, 1, 1);
                    }
                    mm_enc_barrier(ctx);
                }
                {
                    MoeW13Bk128Params p2{H_DIM, MOE_INTER, 0.0f, 0u};
                    uint64_t p2_addr = mm_push_constants(ctx, &p2, sizeof(p2));
                    for (int bkt = 7; bkt >= 0; --bkt) {
                        mm_enc_set_pipeline(ctx, p_moe_w2_r7[bkt]);
                        mm_argtable_set_addr(at, 0, moe_inter_buf.gpu_addr);
                        mm_argtable_set_addr(at, 1, blk.experts_w2.w.gpu_addr);
                        mm_argtable_set_addr(at, 2, blk.experts_w2.s.gpu_addr);
                        mm_argtable_set_addr(at, 3, uniq_exp_buf.gpu_addr   + (size_t)bkt * 512u * 4u);
                        mm_argtable_set_addr(at, 4, uniq_start_buf.gpu_addr + (size_t)bkt * 512u * 4u);
                        mm_argtable_set_addr(at, 5, uniq_cnt_buf.gpu_addr   + (size_t)bkt * 512u * 4u);
                        mm_argtable_set_addr(at, 6, moe_routed_buf.gpu_addr);
                        mm_argtable_set_addr(at, 7, n_uniq_buf.gpu_addr + (size_t)bkt * 4u);
                        mm_argtable_set_addr(at, 8, p2_addr);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, indirect_w2_buf.gpu_addr + (size_t)bkt * 16u, 128u, 1, 1);
                    }
                    mm_enc_barrier(ctx);
                }
                {
                    mm_enc_set_pipeline(ctx, p_moe_combine_sorted_r6);
                    MoECombineParams p{(uint32_t)M_tot, H_DIM, TOP_K};
                    mm_argtable_set_addr(at, 0, moe_routed_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, shared_out_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, h_buf[h_cur].gpu_addr);
                    mm_argtable_set_addr(at, 3, post_buf.gpu_addr);
                    mm_argtable_set_addr(at, 4, comb_buf.gpu_addr);
                    mm_argtable_set_addr(at, 5, moe_inv_buf.gpu_addr);
                    mm_argtable_set_addr(at, 6, h_buf[h_next].gpu_addr);
                    mm_argtable_set_addr(at, 7, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, H_DIM / 1024u, (uint32_t)M_tot, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
            }
            h_cur = h_next;
        }

        // Final norm + exact BF16 lm_head (all M_tot rows for verify, or n_reqs last rows for batched short prefill!)
        {
            mm_enc_set_pipeline(ctx, p_hc_pre_norm);
            HCPreNormParams p{(uint32_t)M_tot, H_DIM, NORM_EPS, 0u};
            mm_argtable_set_addr(at, 0, h_buf[h_cur].gpu_addr);
            mm_argtable_set_addr(at, 1, pre_buf[h_cur].gpu_addr);
            mm_argtable_set_addr(at, 2, W.final_norm.gpu_addr);
            mm_argtable_set_addr(at, 3, final_h_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, final_h_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (uint32_t)M_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }
        int n_logit_rows = logits_last_only ? n_reqs : M_tot;
        uint64_t lm_in_addr = final_h_buf.gpu_addr;
        if (logits_last_only) {
            size_t row_b = (size_t)H_DIM * 2u;
            for (int r = 0; r < n_reqs; ++r) {
                int last_row = m_offs[r] + lens[r] - 1;
                mm_enc_copy_buf(ctx, final_h_buf.buf, final_h_buf.offset + (size_t)last_row * row_b,
                                x_norm_buf.buf, x_norm_buf.offset + (size_t)r * row_b, row_b);
            }
            mm_enc_barrier(ctx);
            lm_in_addr = x_norm_buf.gpu_addr;
        }
        enc_bf16(lm_in_addr, W.lm_head.gpu_addr, logits_buf.gpu_addr, (uint32_t)n_logit_rows, VOCAB_SIZE, H_DIM, 1u, 1.0f);
        if (row_inv_temps) {
            enc_post_logits_sample(n_logit_rows, row_inv_temps);
        }

        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);

        for (int r = 0; r < n_reqs; ++r) slots[slot_ids[r]].pos = starts[r] + lens[r];
        if (out_logits) std::memcpy(out_logits, logits_buf.cpu_ptr, (size_t)n_logit_rows * VOCAB_SIZE * sizeof(float));
        return true;
    }

    // Prefix cache snapshot & restore (only copies active prefix bytes -> <1 ms!)
    PrefixSnapshot save_prefix(int slot) const {
        const auto& sl = slots[slot];
        PrefixSnapshot snap;
        snap.pos = sl.pos;
        std::memcpy(snap.comp_len, sl.comp_len, sizeof(sl.comp_len));
        std::memcpy(snap.engram_hist, sl.engram_hist, sizeof(sl.engram_hist));
        snap.dspark_offset = sl.dspark_offset;

        int win_n = std::min(sl.pos, SWA_WIN);
        snap.kv_win_data.resize((size_t)N_LAYERS * win_n * 528u);
        for (int l = 0; l < N_LAYERS; ++l) {
            const uint8_t* src = (const uint8_t*)sl.kv_win[l].cpu_ptr;
            uint8_t* dst = snap.kv_win_data.data() + (size_t)l * win_n * 528u;
            for (int i = 0; i < win_n; ++i) {
                int p_abs = sl.pos - win_n + i;
                int ring_slot = p_abs % sl.win_cap;
                std::memcpy(dst + (size_t)i * 528u, src + (size_t)ring_slot * 528u, 528u);
            }
        }
        for (int k = 0; k < KV_SRC_COUNT; ++k) {
            size_t cl = (size_t)sl.comp_len[k];
            snap.kv_comp_data[k].resize(cl * 288u);
            snap.idx_k_data[k].resize(cl * 68u);
            if (cl > 0) {
                std::memcpy(snap.kv_comp_data[k].data(), sl.kv_comp[k].cpu_ptr, cl * 288u);
                std::memcpy(snap.idx_k_data[k].data(),   sl.idx_k[k].cpu_ptr,   cl * 68u);
            }
        }
        for (int k = 0; k < 3; ++k) {
            snap.carry_kv[k].resize(HEAD_DIM);
            snap.carry_g[k].resize(HEAD_DIM);
            std::memcpy(snap.carry_kv[k].data(), sl.comp_carry_kv[k].cpu_ptr, HEAD_DIM * sizeof(float));
            std::memcpy(snap.carry_g[k].data(),  sl.comp_carry_g[k].cpu_ptr,  HEAD_DIM * sizeof(float));
        }
        snap.dspark_kv_data.resize(N_MTP_LAYERS * 128u * 512u * 2u);
        for (int m = 0; m < N_MTP_LAYERS; ++m) {
            std::memcpy(snap.dspark_kv_data.data() + (size_t)m * 128u * 512u * 2u,
                        sl.dspark_kv[m].cpu_ptr, 128u * 512u * 2u);
        }
        return snap;
    }

    void restore_prefix(int slot, const PrefixSnapshot& snap) {
        auto& sl = slots[slot];
        sl.pos = snap.pos;
        std::memcpy(sl.comp_len, snap.comp_len, sizeof(sl.comp_len));
        std::memcpy(sl.engram_hist, snap.engram_hist, sizeof(sl.engram_hist));
        sl.dspark_offset = snap.dspark_offset;
        sl.has_verify_stash = false;

        int win_n = std::min(sl.pos, SWA_WIN);
        for (int l = 0; l < N_LAYERS; ++l) {
            uint8_t* dst = (uint8_t*)sl.kv_win[l].cpu_ptr;
            const uint8_t* src = snap.kv_win_data.data() + (size_t)l * win_n * 528u;
            for (int i = 0; i < win_n; ++i) {
                int p_abs = sl.pos - win_n + i;
                int ring_slot = p_abs % sl.win_cap;
                std::memcpy(dst + (size_t)ring_slot * 528u, src + (size_t)i * 528u, 528u);
            }
        }
        for (int k = 0; k < KV_SRC_COUNT; ++k) {
            size_t cl = (size_t)sl.comp_len[k];
            if (cl > 0) {
                std::memcpy(sl.kv_comp[k].cpu_ptr, snap.kv_comp_data[k].data(), cl * 288u);
                std::memcpy(sl.idx_k[k].cpu_ptr,   snap.idx_k_data[k].data(),   cl * 68u);
            }
        }
        for (int k = 0; k < 3; ++k) {
            std::memcpy(sl.comp_carry_kv[k].cpu_ptr, snap.carry_kv[k].data(), HEAD_DIM * sizeof(float));
            std::memcpy(sl.comp_carry_g[k].cpu_ptr,  snap.carry_g[k].data(),  HEAD_DIM * sizeof(float));
        }
        for (int m = 0; m < N_MTP_LAYERS; ++m) {
            std::memcpy(sl.dspark_kv[m].cpu_ptr,
                        snap.dspark_kv_data.data() + (size_t)m * 128u * 512u * 2u,
                        128u * 512u * 2u);
        }
    }

    // ========================================================================
    // Lazy GPU-Resident Prefix Pool (`prefix_arena`, ~0.4 ms Metal 4 DMA blit!)
    // Supports saving at any even `target_pos <= sl.pos` directly from ring KV!
    // ========================================================================
    void ensure_prefix_slot_allocated(int pidx) {
        auto& ps = prefix_pool[pidx];
        if (ps.allocated) return;
        if (!prefix_arena) {
            prefix_arena = std::make_unique<ergo::MetalArena>(ctx, 512ull << 20, 1024ull << 20, false, false);
        }
        auto& pa = *prefix_arena;
        ps.kv_win_packed = pa.alloc((size_t)N_LAYERS * SWA_WIN * 528u);
        for (int k = 0; k < KV_SRC_COUNT; ++k) {
            int r = COMPRESS_RATIOS[KV_SRC_LAYERS[k]];
            size_t cap = (size_t)(MAX_SEQ / r);
            ps.kv_comp[k] = pa.alloc(cap * 288u);
            ps.idx_k[k]   = pa.alloc(cap * 68u);
        }
        for (int k = 0; k < 3; ++k) {
            ps.carry_kv[k] = pa.alloc(HEAD_DIM * sizeof(float));
            ps.carry_g[k]  = pa.alloc(HEAD_DIM * sizeof(float));
        }
        ps.dspark_kv = pa.alloc((size_t)N_MTP_LAYERS * 128u * 512u * 2u);
        mm_residency_commit(ctx);
        ps.allocated = true;
    }

    int save_prefix_gpu_at(int slot, int target_pos, const int32_t* last3_toks, bool encoder_only = false) {
        auto& sl = slots[slot];
        if (target_pos <= 0 || target_pos > sl.pos) return -1;
        // Require encoder_only snapshots to be even-aligned (so r=2 carry is empty!) and within sl.win_cap of sl.pos
        if (encoder_only && ((target_pos & 1) != 0 || (sl.pos - target_pos) > (sl.win_cap - SWA_WIN))) return -1;
        int pidx = -1;
        for (int i = 0; i < MAX_PREFIX_SLOTS; ++i) {
            if (!prefix_pool[i].in_use) { pidx = i; break; }
        }
        if (pidx < 0) return -1;
        ensure_prefix_slot_allocated(pidx);
        auto& ps = prefix_pool[pidx];
        ps.in_use = true;
        ps.encoder_only = encoder_only;
        ps.pos = target_pos;
        for (int k = 0; k < KV_SRC_COUNT; ++k) {
            int r = COMPRESS_RATIOS[KV_SRC_LAYERS[k]];
            ps.comp_len[k] = target_pos / r;
        }
        if (last3_toks && engram.initialized) {
            int vlen = (int)engram.token_map.size();
            for (int i = 0; i < 3; ++i) {
                int32_t tid = last3_toks[i];
                ps.engram_hist[i] = (tid < 0) ? -1 : ((tid < vlen) ? (int64_t)engram.token_map[tid] : engram.pad_id);
            }
        } else {
            std::memcpy(ps.engram_hist, sl.engram_hist, sizeof(ps.engram_hist));
        }
        ps.dspark_offset = encoder_only ? target_pos : sl.dspark_offset;

        int win_n = std::min(target_pos, SWA_WIN);
        int win_start_abs = target_pos - win_n;
        int ring_start = win_start_abs % sl.win_cap;
        int first_chunk = std::min(win_n, sl.win_cap - ring_start);
        int second_chunk = win_n - first_chunk;
        int n_save_layers = encoder_only ? (CED_MID + 1) : N_LAYERS;

        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        for (int l = 0; l < n_save_layers; ++l) {
            size_t dst_layer_off = ps.kv_win_packed.offset + (size_t)l * SWA_WIN * 528u;
            mm_enc_copy_buf(ctx, sl.kv_win[l].buf, sl.kv_win[l].offset + (size_t)ring_start * 528u,
                            ps.kv_win_packed.buf, dst_layer_off, (size_t)first_chunk * 528u);
            if (second_chunk > 0) {
                mm_enc_copy_buf(ctx, sl.kv_win[l].buf, sl.kv_win[l].offset,
                                ps.kv_win_packed.buf, dst_layer_off + (size_t)first_chunk * 528u,
                                (size_t)second_chunk * 528u);
            }
        }
        for (int k = 0; k < KV_SRC_COUNT; ++k) {
            size_t cl = (size_t)ps.comp_len[k];
            if (cl > 0) {
                mm_enc_copy_buf(ctx, sl.kv_comp[k].buf, sl.kv_comp[k].offset,
                                ps.kv_comp[k].buf, ps.kv_comp[k].offset, cl * 288u);
                mm_enc_copy_buf(ctx, sl.idx_k[k].buf, sl.idx_k[k].offset,
                                ps.idx_k[k].buf, ps.idx_k[k].offset, cl * 68u);
            }
        }
        if (!encoder_only && target_pos == sl.pos) {
            for (int k = 0; k < 3; ++k) {
                mm_enc_copy_buf(ctx, sl.comp_carry_kv[k].buf, sl.comp_carry_kv[k].offset,
                                ps.carry_kv[k].buf, ps.carry_kv[k].offset, HEAD_DIM * sizeof(float));
                mm_enc_copy_buf(ctx, sl.comp_carry_g[k].buf, sl.comp_carry_g[k].offset,
                                ps.carry_g[k].buf, ps.carry_g[k].offset, HEAD_DIM * sizeof(float));
            }
        }
        if (!encoder_only) {
            for (int m = 0; m < N_MTP_LAYERS; ++m) {
                mm_enc_copy_buf(ctx, sl.dspark_kv[m].buf, sl.dspark_kv[m].offset,
                                ps.dspark_kv.buf, ps.dspark_kv.offset + (size_t)m * 128u * 512u * 2u,
                                128u * 512u * 2u);
            }
        }
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
        return pidx;
    }

    bool restore_prefix_gpu(int slot, int pidx) {
        if (pidx < 0 || pidx >= MAX_PREFIX_SLOTS || !prefix_pool[pidx].in_use) return false;
        ensure_slot_allocated(slot);
        const auto& ps = prefix_pool[pidx];
        auto& sl = slots[slot];
        if (ps.pos > sl.max_seq) return false;
        sl.pos = ps.pos;
        std::memcpy(sl.comp_len, ps.comp_len, sizeof(sl.comp_len));
        std::memcpy(sl.engram_hist, ps.engram_hist, sizeof(sl.engram_hist));
        sl.dspark_offset = ps.dspark_offset;
        sl.has_verify_stash = false;

        int win_n = std::min(ps.pos, SWA_WIN);
        int win_start_abs = ps.pos - win_n;
        int ring_start = win_start_abs % sl.win_cap;
        int first_chunk = std::min(win_n, sl.win_cap - ring_start);
        int second_chunk = win_n - first_chunk;
        int n_rest_layers = ps.encoder_only ? (CED_MID + 1) : N_LAYERS;

        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        for (int l = 0; l < n_rest_layers; ++l) {
            size_t src_layer_off = ps.kv_win_packed.offset + (size_t)l * SWA_WIN * 528u;
            mm_enc_copy_buf(ctx, ps.kv_win_packed.buf, src_layer_off,
                            sl.kv_win[l].buf, sl.kv_win[l].offset + (size_t)ring_start * 528u,
                            (size_t)first_chunk * 528u);
            if (second_chunk > 0) {
                mm_enc_copy_buf(ctx, ps.kv_win_packed.buf, src_layer_off + (size_t)first_chunk * 528u,
                                sl.kv_win[l].buf, sl.kv_win[l].offset,
                                (size_t)second_chunk * 528u);
            }
        }
        for (int k = 0; k < KV_SRC_COUNT; ++k) {
            size_t cl = (size_t)ps.comp_len[k];
            if (cl > 0) {
                mm_enc_copy_buf(ctx, ps.kv_comp[k].buf, ps.kv_comp[k].offset,
                                sl.kv_comp[k].buf, sl.kv_comp[k].offset, cl * 288u);
                mm_enc_copy_buf(ctx, ps.idx_k[k].buf, ps.idx_k[k].offset,
                                sl.idx_k[k].buf, sl.idx_k[k].offset, cl * 68u);
            }
        }
        if (!ps.encoder_only && (ps.pos % 2) == 1) {
            for (int k = 0; k < 3; ++k) {
                mm_enc_copy_buf(ctx, ps.carry_kv[k].buf, ps.carry_kv[k].offset,
                                sl.comp_carry_kv[k].buf, sl.comp_carry_kv[k].offset, HEAD_DIM * sizeof(float));
                mm_enc_copy_buf(ctx, ps.carry_g[k].buf, ps.carry_g[k].offset,
                                sl.comp_carry_g[k].buf, sl.comp_carry_g[k].offset, HEAD_DIM * sizeof(float));
            }
        }
        if (!ps.encoder_only) {
            for (int m = 0; m < N_MTP_LAYERS; ++m) {
                mm_enc_copy_buf(ctx, ps.dspark_kv.buf, ps.dspark_kv.offset + (size_t)m * 128u * 512u * 2u,
                                sl.dspark_kv[m].buf, sl.dspark_kv[m].offset, 128u * 512u * 2u);
            }
        }
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
        return true;
    }

    void free_prefix_gpu(int pidx) {
        if (pidx >= 0 && pidx < MAX_PREFIX_SLOTS) {
            prefix_pool[pidx].in_use = false;
        }
    }

    // Move 37 R8: Zero-Copy Live-Slot Exact Sub-Prefix Truncation (0 GPU blits, 0-ULP exact!)
    // Reuses a live slot's existing kv_win ring buffer + kv_comp + idx_k directly at any even target_pos
    // within (sl.win_cap - SWA_WIN) of sl.pos!
    bool truncate_slot_for_reuse(int slot, int target_pos, const int32_t* last3_toks, bool encoder_only) {
        if (slot < 0 || slot >= MAX_SLOTS || !slots[slot].allocated) return false;
        auto& sl = slots[slot];
        if (target_pos <= 0 || target_pos > sl.pos || (target_pos & 1) != 0) return false;
        if ((sl.pos - target_pos) > (sl.win_cap - SWA_WIN)) return false;
        sl.pos = target_pos;
        for (int k = 0; k < KV_SRC_COUNT; ++k) {
            int r = COMPRESS_RATIOS[KV_SRC_LAYERS[k]];
            sl.comp_len[k] = target_pos / r;
        }
        if (last3_toks && engram.initialized) {
            int vlen = (int)engram.token_map.size();
            for (int i = 0; i < 3; ++i) {
                int32_t tid = last3_toks[i];
                sl.engram_hist[i] = (tid < 0) ? -1 : ((tid < vlen) ? (int64_t)engram.token_map[tid] : engram.pad_id);
            }
        }
        sl.dspark_offset = target_pos;
        sl.has_verify_stash = false;
        return true;
    }
};

} // namespace ds41
