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
struct BF16NaxParams     { uint32_t M, N, K, out_f32; float scale; };

static constexpr int MAX_SLOTS    = 8;
static constexpr int MAX_SEQ      = 32768;
static constexpr int MAX_M        = 4096;  // prefill chunk size (avg 64 tok/expert -> 100% full BM=64 tiles + 1-chunk 4K!)
static constexpr int WIN_CAP      = 4224;  // >= MAX_M + 128!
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

class Engine {
public:
    MMContext* ctx = nullptr;
    std::unique_ptr<ergo::MetalArena> weight_arena;
    std::unique_ptr<ergo::MetalArena> runtime_arena;
    ModelWeights W;
    EngramEngine engram;
    SlotKV slots[MAX_SLOTS];

    // Precomputed YaRN RoPE tables on GPU [MAX_SEQ, 32] F32
    ergo::Slice cos_local_gpu, sin_local_gpu;
    ergo::Slice cos_comp_gpu,  sin_comp_gpu;
    // Host mirrors for fast gather into step cos/sin buffers
    std::vector<float> cos_local_host, sin_local_host;
    std::vector<float> cos_comp_host,  sin_comp_host;

    // Shared scratch buffers (sized for MAX_M = 512)
    ergo::Slice tok_ids_buf;      // [MAX_M] I32
    ergo::Slice q_pos_buf;        // [MAX_M] U32
    ergo::Slice win_slot_buf;     // [MAX_M] U32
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
    ergo::Slice mk_part_max;      // [512] F32
    ergo::Slice mk_part_idx;      // [512] I32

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
    MMPipeline *p_moe_w13_c = nullptr, *p_moe_w2_c = nullptr, *p_moe_combine = nullptr;
    MMPipeline *p_dspark_kv_app = nullptr, *p_dspark_attn = nullptr;
    MMPipeline *p_q4_gemv[8] = {}, *p_mk_step = nullptr, *p_mk_argmax = nullptr, *p_conf_head = nullptr;
    MMPipeline *p_mxfp8_nax = nullptr, *p_mxfp8_nax_32 = nullptr, *p_woa_nax = nullptr, *p_woa_nax_32 = nullptr, *p_swiglu_pre = nullptr;
    MMPipeline *p_moe_build_blk = nullptr, *p_moe_gather_h = nullptr, *p_swiglu_sorted_h = nullptr;
    MMPipeline *p_moe_sg_nax_32 = nullptr, *p_moe_sg_nax_64 = nullptr, *p_moe_sg_nax_128 = nullptr, *p_bf16_nax = nullptr;

    MMArgTable* at = nullptr;
    bool debug_norms = false;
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
            dp(p_bf16_gemv[b]); dp(p_q4_gemv[b]);
        }
        dp(p_qkv_prep); dp(p_rope_q); dp(p_comp_pool); dp(p_idx_k_pack);
        dp(p_idx_score); dp(p_idx_topk); dp(p_csa2_splitk); dp(p_csa2_pre_nax); dp(p_csa2_merge);
        dp(p_moe_gate_sc); dp(p_moe_gate_tk); dp(p_moe_gate_tk_grp); dp(p_moe_group); dp(p_moe_w13_c); dp(p_moe_w2_c); dp(p_moe_combine);
        dp(p_dspark_kv_app); dp(p_dspark_attn); dp(p_mk_step); dp(p_mk_argmax); dp(p_conf_head);
        dp(p_mxfp8_nax); dp(p_mxfp8_nax_32); dp(p_woa_nax); dp(p_woa_nax_32); dp(p_swiglu_pre); dp(p_moe_build_blk);
        dp(p_moe_gather_h); dp(p_swiglu_sorted_h); dp(p_moe_sg_nax_32); dp(p_moe_sg_nax_64); dp(p_moe_sg_nax_128); dp(p_bf16_nax);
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

        // Single 16 GiB-slab pinned weight arena (~286 GiB << 480 GiB maxWS -> 0 bank switching!)
        weight_arena = std::make_unique<ergo::MetalArena>(ctx, 16ull << 30, 290ull << 30, false, false);
        if (!W.load(model_dir, *weight_arena)) return false;

        // Open mmap Engram tables (L1 & L14, 189 GiB on disk, zero-copy mmap!)
        if (!engram.open_tables(model_dir)) return false;

        // Runtime arena (KV caches for 8 slots + MAX_M=4096 scratch buffers ~4.5 GiB total)
        runtime_arena = std::make_unique<ergo::MetalArena>(ctx, 6ull << 30, 6ull << 30, false, false);
        auto& ra = *runtime_arena;

        // Precompute exact YaRN RoPE tables
        build_rope_tables(MAX_SEQ, 10000.0,  0,     1.0,  32.0, 1.0, cos_local_host, sin_local_host);
        build_rope_tables(MAX_SEQ, 160000.0, 65536, 16.0, 32.0, 1.0, cos_comp_host,  sin_comp_host);

        size_t rope_bytes = (size_t)MAX_SEQ * 32 * sizeof(float);
        cos_local_gpu = ra.alloc(rope_bytes); sin_local_gpu = ra.alloc(rope_bytes);
        cos_comp_gpu  = ra.alloc(rope_bytes); sin_comp_gpu  = ra.alloc(rope_bytes);
        std::memcpy(cos_local_gpu.cpu_ptr, cos_local_host.data(), rope_bytes);
        std::memcpy(sin_local_gpu.cpu_ptr, sin_local_host.data(), rope_bytes);
        std::memcpy(cos_comp_gpu.cpu_ptr,  cos_comp_host.data(),  rope_bytes);
        std::memcpy(sin_comp_gpu.cpu_ptr,  sin_comp_host.data(),  rope_bytes);

        // Allocate per-slot KV caches
        for (int s = 0; s < MAX_SLOTS; ++s) {
            auto& sl = slots[s];
            for (int l = 0; l < N_LAYERS; ++l) {
                sl.kv_win[l] = ra.alloc((size_t)WIN_CAP * 528u);
            }
            for (int k = 0; k < KV_SRC_COUNT; ++k) {
                int r = COMPRESS_RATIOS[KV_SRC_LAYERS[k]];
                size_t cap = (size_t)(MAX_SEQ / r);
                sl.kv_comp[k] = ra.alloc(cap * 288u);
                sl.idx_k[k]   = ra.alloc(cap * 68u);
            }
            for (int k = 0; k < 3; ++k) {
                sl.comp_carry_kv[k]  = ra.alloc(512u * 4u);
                sl.comp_carry_g[k]   = ra.alloc(512u * 4u);
                sl.verify_comp_kv[k] = ra.alloc(8u * 512u * 4u);
                sl.verify_comp_g[k]  = ra.alloc(8u * 512u * 4u);
            }
            for (int m = 0; m < N_MTP_LAYERS; ++m) {
                sl.dspark_kv[m] = ra.alloc(128u * 512u * 2u);
            }
        }

        // Allocate scratch buffers
        tok_ids_buf   = ra.alloc(MAX_M * 4u);
        q_pos_buf     = ra.alloc(MAX_M * 4u);
        win_slot_buf  = ra.alloc(MAX_M * 4u);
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
        logits_buf    = ra.alloc(24ull * VOCAB_SIZE * 4u);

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
        attn_partial_buf = ra.alloc((size_t)CSA2_BATCH * N_HEADS * 10u * 514u * 4u);
        attn_out_q    = ra.alloc((size_t)MAX_M * N_HEADS * HEAD_DIM * 2u);
        woa_out       = ra.alloc((size_t)MAX_M * O_TOTAL * 2u);
        woa_out_q     = ra.alloc((size_t)MAX_M * O_TOTAL * 2u);
        wob_out       = ra.alloc((size_t)MAX_M * H_DIM * 2u);

        comp_kv_f32   = ra.alloc((size_t)MAX_M * HEAD_DIM * 4u);
        comp_g_f32    = ra.alloc((size_t)MAX_M * HEAD_DIM * 4u);
        comp_latent_buf = ra.alloc((size_t)MAX_M * HEAD_DIM * 2u);
        idx_k_bf16    = ra.alloc((size_t)MAX_M * INDEX_DIM * 2u);
        idx_q_buf     = ra.alloc((size_t)MAX_M * INDEX_HEADS * INDEX_DIM * 2u);
        idx_w_buf     = ra.alloc((size_t)MAX_M * INDEX_HEADS * 2u);
        idx_scores_buf= ra.alloc((size_t)MAX_M * 16384u * 4u);
        ci_buf        = ra.alloc((size_t)MAX_M * INDEX_TOPK * 4u);
        cand_rows_buf = ra.alloc((size_t)MAX_M * 16384u * 4u);
        cand_cnt_buf  = ra.alloc((size_t)MAX_M * 4u);

        topk_ids_buf  = ra.alloc((size_t)MAX_M * TOP_K * 4u);
        topk_w_buf    = ra.alloc((size_t)MAX_M * TOP_K * 4u);
        shared_inter_buf = ra.alloc((size_t)MAX_M * MOE_INTER * 2u);
        shared_up_buf = ra.alloc((size_t)MAX_M * MOE_INTER * 2u);
        shared_out_buf= ra.alloc((size_t)MAX_M * H_DIM * 2u);
        moe_x_sorted_h= ra.alloc((size_t)MAX_M * TOP_K * H_DIM * 2u);
        moe_gate_buf  = ra.alloc((size_t)MAX_M * TOP_K * MOE_INTER * 2u);
        moe_up_buf    = ra.alloc((size_t)MAX_M * TOP_K * MOE_INTER * 2u);
        moe_inter_buf = ra.alloc((size_t)MAX_M * TOP_K * MOE_INTER * 2u);
        moe_routed_buf= ra.alloc((size_t)MAX_M * TOP_K * H_DIM * 2u);

        n_uniq_buf    = ra.alloc(16u);
        uniq_exp_buf  = ra.alloc(2048u * 4u);
        uniq_start_buf= ra.alloc(2048u * 4u);
        uniq_cnt_buf  = ra.alloc(2048u * 4u);
        pair_tok_buf  = ra.alloc((size_t)MAX_M * TOP_K * 4u);
        pair_slot_buf = ra.alloc((size_t)MAX_M * TOP_K * 4u);
        indirect_w13_buf = ra.alloc(16u);
        indirect_w2_buf  = ra.alloc(16u);

        dspark_main_x  = ra.alloc((size_t)MAX_M * H_DIM * 2u);
        dspark_main_xq = ra.alloc((size_t)MAX_M * H_DIM * 2u);
        dspark_draft_kv= ra.alloc(24u * HEAD_DIM * 2u);
        dspark_h_final = ra.alloc(24u * H_DIM * 2u);
        dspark_h_norm  = ra.alloc(24u * H_DIM * 2u);
        dspark_prop_buf= ra.alloc(64u * 4u);
        dspark_conf_buf= ra.alloc(64u * 4u);
        mk_part_max    = ra.alloc(512u * 4u);
        mk_part_idx    = ra.alloc(512u * 4u);

        // Commit ALL buffers into Metal 4 residency set!
        if (mm_residency_commit(ctx) != 0) {
            fprintf(stderr, "[engine] mm_residency_commit failed!\n");
            return false;
        }

        // Create pipelines
        at = mm_argtable_create(ctx, 16);
        auto mk = [&](const char* name) -> MMPipeline* {
            MMPipeline* p = mm_pipeline_create(ctx, name);
            if (!p) fprintf(stderr, "[engine] FAILED to create pipeline: %s\n", name);
            return p;
        };
        p_embed_hc      = mk("ds41_embed_hc");
        p_hc_mixes_part = mk("ds41_hc_mixes_part");
        p_hc_mixes_fin  = mk("ds41_hc_mixes_finish");
        p_hc_pre_norm   = mk("ds41_hc_pre_norm_quant");
        p_rmsnorm       = mk("ds41_rmsnorm");
        p_capture_tap   = mk("ds41_capture_dspark_tap");
        p_act_quant_fp8 = mk("ds41_act_quant_fp8");
        p_hc_post       = mk("ds41_hc_post");
        p_hc_pre_only   = mk("ds41_hc_pre_only");
        p_eng_unpack    = mk("ds41_engram_unpack_quant");
        p_eng_gate      = mk("ds41_engram_gate_add");
        for (int b = 0; b < 8; ++b) {
            char nb[64];
            snprintf(nb, sizeof(nb), "ds41_mxfp8_gemv_b%d", b + 1);                p_mxfp8_gemv[b] = mk(nb);
            snprintf(nb, sizeof(nb), "ds41_woa_mxfp8_gemv_quant_b%d", b + 1);      p_woa_gemv[b]   = mk(nb);
            snprintf(nb, sizeof(nb), "ds41_shared_w13_swiglu_quant_b%d", b + 1);   p_shared_w13[b] = mk(nb);
            snprintf(nb, sizeof(nb), "ds41_bf16_gemv_b%d", b + 1);                 p_bf16_gemv[b]  = mk(nb);
            snprintf(nb, sizeof(nb), "ds41_q4_g64_gemv_b%d", b + 1);               p_q4_gemv[b]    = mk(nb);
        }
        p_qkv_prep      = mk("ds41_qkv_norm_rope_pack");
        p_rope_q        = mk("ds41_rope_q");
        p_comp_pool     = mk("ds41_compressor_pool_pack");
        p_idx_k_pack    = mk("ds41_indexer_k_norm_rope_pack");
        p_idx_score     = mk("ds41_indexer_score");
        p_idx_topk      = mk("ds41_indexer_topk");
        p_csa2_splitk   = mk("ds41_csa2_splitk");
        p_csa2_pre_nax  = mk("ds41_csa2_prefill_nax");
        p_csa2_merge    = mk("ds41_csa2_merge_invrope_quant");
        p_moe_gate_sc   = mk("ds41_moe_gate_scores");
        p_moe_gate_tk   = mk("ds41_moe_gate_topk");
        p_moe_gate_tk_grp = mk("ds41_moe_gate_topk_group");
        p_moe_group     = mk("ds41_moe_group_routes");
        p_moe_w13_c     = mk("ds41_moe_w13_coalesced");
        p_moe_w2_c      = mk("ds41_moe_w2_coalesced");
        p_moe_combine   = mk("ds41_moe_combine_hc_post");
        p_dspark_kv_app = mk("ds41_dspark_kv_append");
        p_dspark_attn   = mk("ds41_dspark_attn");
        p_mk_step       = mk("ds41_markov_q8_step");
        p_mk_argmax     = mk("ds41_markov_argmax_final");
        p_conf_head     = mk("ds41_confidence_head");
        p_mxfp8_nax     = mk("ds41_mxfp8_gemm_nax");
        p_mxfp8_nax_32  = mk("ds41_mxfp8_gemm_nax_bm32");
        p_woa_nax       = mk("ds41_woa_mxfp8_gemm_nax");
        p_woa_nax_32    = mk("ds41_woa_mxfp8_gemm_nax_bm32");
        p_swiglu_pre    = mk("ds41_swiglu_quant_prefill");
        p_moe_build_blk   = mk("ds41_moe_build_prefill_blocks");
        p_moe_gather_h    = mk("ds41_moe_gather_x_half");
        p_swiglu_sorted_h = mk("ds41_swiglu_quant_sorted_h");
        p_moe_sg_nax_32   = mk("ds41_moe_mxfp4_sg_nax_bm32");
        p_moe_sg_nax_64   = mk("ds41_moe_mxfp4_sg_nax_bm64");
        p_moe_sg_nax_128  = mk("ds41_moe_mxfp4_sg_nax_bm128");
        p_bf16_nax        = mk("ds41_bf16_gemm_nax");

        printf("[engine] DeepSeek-V4.1-Flash-1214 Metal 4.1 + NAX Engine READY!\n");
        return p_embed_hc && p_bf16_nax && p_moe_sg_nax_32 && p_moe_sg_nax_64 && p_moe_sg_nax_128 && p_csa2_pre_nax;
    }

    void reset_slot(int slot) {
        auto& sl = slots[slot];
        sl.pos = 0;
        for (int k = 0; k < KV_SRC_COUNT; ++k) sl.comp_len[k] = 0;
        sl.engram_hist[0] = sl.engram_hist[1] = sl.engram_hist[2] = -1;
        sl.has_verify_stash = false;
        sl.dspark_offset = 0;
    }

    // Dispatch helper: MXFP8 projection (zero-spill templated GEMV for M <= 8, BM32 NAX for 9..32, BM128 NAX for M > 32!)
    void enc_mxfp8(uint64_t x_addr, const MxProj& proj, uint64_t y_addr, uint32_t M, uint32_t N, uint32_t K) {
        if (M <= 8u || N < 64u || (K % 64u != 0u)) {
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
        } else if (M <= 32u) {
            mm_enc_set_pipeline(ctx, p_mxfp8_nax_32);
            NaxGemmParams p{M, N, K};
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, proj.w.gpu_addr);
            mm_argtable_set_addr(at, 2, proj.s.gpu_addr);
            mm_argtable_set_addr(at, 3, y_addr);
            mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (N + 31u) / 32u, (M + 31u) / 32u, 1, 128, 1, 1);
        } else {
            mm_enc_set_pipeline(ctx, p_mxfp8_nax);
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

    // Dispatch helper: BF16 projection (zero-spill templated GEMV for M <= 8 or small N, NAX GEMM for M > 8!)
    void enc_bf16(uint64_t x_addr, uint64_t w_addr, uint64_t y_addr, uint32_t M, uint32_t N, uint32_t K,
                  uint32_t out_f32, float scale = 1.0f) {
        if (M <= 8u || N < 64u || (K % 64u != 0u)) {
            for (uint32_t m0 = 0; m0 < M; m0 += 8u) {
                uint32_t B = std::min(8u, M - m0);
                mm_enc_set_pipeline(ctx, p_bf16_gemv[B - 1u]);
                BF16GemvParams p{B, N, K, m0, out_f32, scale};
                mm_argtable_set_addr(at, 0, x_addr);
                mm_argtable_set_addr(at, 1, w_addr);
                mm_argtable_set_addr(at, 2, y_addr);
                mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (N + 7u) / 8u, 1, 1, 128, 1, 1);
            }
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
        mm_enc_set_pipeline(ctx, p_hc_mixes_part);
        mm_argtable_set_addr(at, 0, h_addr);
        mm_argtable_set_addr(at, 1, fn.gpu_addr);
        mm_argtable_set_addr(at, 2, hc_part_buf.gpu_addr);
        mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &p, sizeof(p)));
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, 64u, M, 1, 256, 1, 1);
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

    void enc_hc_mixes(uint64_t h_addr, const ergo::Slice& fn, const ergo::Slice& scale, const ergo::Slice& base,
                      uint64_t out_pre, uint64_t out_post, uint64_t out_comb, uint32_t M) {
        enc_hc_mixes_part(h_addr, fn, M);
        mm_enc_barrier(ctx);
        enc_hc_mixes_finish(scale, base, out_pre, out_post, out_comb, M);
    }

    void enc_moe_gate_scores_only(uint64_t x_addr, const ergo::Slice& gate_w, const ergo::Slice& gate_bias,
                                  uint32_t M, uint32_t n_experts, uint32_t topk) {
        MoEGateParams p{M, H_DIM, n_experts, topk, ROUTE_SCALE};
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

    void enc_moe_gate(uint64_t x_addr, const ergo::Slice& gate_w, const ergo::Slice& gate_bias,
                      uint32_t M, uint32_t n_experts, uint32_t topk) {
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
                      int ced_tail = 0) {
        if (M <= 0 || M > MAX_M) return false;
        const int M_orig = M;
        auto& sl = slots[slot];
        int start = sl.pos;
        if (start + M > MAX_SEQ) {
            fprintf(stderr, "[engine] sequence overflow: %d + %d > %d\n", start, M, MAX_SEQ);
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

        // 1. Compute Engram hashes on CPU (~5 us) and gather both Engram tables (L1 & L14)!
        //    (For M <= 8, table gather via MADV_WILLNEED takes ~0.05 ms; for M > 8, 16-thread pread!)
        auto t_fwd0 = std::chrono::steady_clock::now();
        double ms_eng0 = 0.0, ms_eng1 = 0.0;
        std::vector<int64_t> h_t0((size_t)M * 24), h_t1((size_t)M * 24);
        std::vector<int64_t> next_h_t0;
        int64_t new_hist[3];
        if (engram.initialized) {
            engram.compute_hashes(tokens, M, sl.engram_hist, h_t0.data(), h_t1.data(), new_hist);
            std::memcpy(sl.engram_hist, new_hist, sizeof(new_hist));
            auto te0 = std::chrono::steady_clock::now();
            if (has_prefetched_t0) {
                engram.wait_prefetch();
                std::swap(eng_raw_w[0], eng_raw_w[2]);
                std::swap(eng_raw_s[0], eng_raw_s[2]);
                has_prefetched_t0 = false;
            } else {
                engram.tables[0].gather_rows(h_t0.data(), M * 24,
                                             (uint8_t*)eng_raw_w[0].cpu_ptr, (uint8_t*)eng_raw_s[0].cpu_ptr);
            }
            ms_eng0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
            engram.prefetch_async(1, h_t1.data(), M * 24,
                                  (uint8_t*)eng_raw_w[1].cpu_ptr, (uint8_t*)eng_raw_s[1].cpu_ptr);
            if (next_chunk_tokens && next_chunk_M > 0) {
                next_h_t0.resize((size_t)next_chunk_M * 24);
                std::vector<int64_t> dummy_t1((size_t)next_chunk_M * 24);
                int64_t dummy_hist[3];
                engram.compute_hashes(next_chunk_tokens, next_chunk_M, new_hist, next_h_t0.data(), dummy_t1.data(), dummy_hist);
            }
        }

        // 2. Populate step token IDs, positions, window ring slots, and RoPE cos/sin tables!
        std::memcpy(tok_ids_buf.cpu_ptr, tokens, (size_t)M * sizeof(int32_t));
        uint32_t* qp = (uint32_t*)q_pos_buf.cpu_ptr;
        uint32_t* ws = (uint32_t*)win_slot_buf.cpu_ptr;
        for (int i = 0; i < M; ++i) {
            qp[i] = (uint32_t)(start + i);
            ws[i] = (uint32_t)((start + i) % WIN_CAP);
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
            engram.wait_prefetch();
        }

        auto submit_cb = [&]() {
            mm_enc_end(ctx);
            mm_cmd_submit_and_wait(ctx, nullptr);
        };

        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);

        // Step A: Embed + mHC init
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

        int cur_kv_src = -1;
        int cur_cand_len = 0;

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
                mm_enc_barrier(ctx);
                decoder_win_floor = start + tok_off;
                M = ced_tail;
            }
            // If M > 16 and we're entering L14, finish CB1 so GPU runs L0..L13 in parallel with Table 1 pread!
            if (l == 14 && engram.initialized && M > 16) {
                mm_enc_end(ctx);
                uint64_t tkt = mm_cmd_submit_async(ctx);
                auto te1 = std::chrono::steady_clock::now();
                engram.wait_prefetch();
                ms_eng1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te1).count();
                // Immediately start prefetching NEXT chunk's Table 0 while GPU finishes L0..L13 + L14..end!
                if (!next_h_t0.empty()) {
                    engram.prefetch_async(0, next_h_t0.data(), (int)next_h_t0.size(),
                                          (uint8_t*)eng_raw_w[2].cpu_ptr, (uint8_t*)eng_raw_s[2].cpu_ptr);
                    has_prefetched_t0 = true;
                }
                mm_cmd_wait_ticket(ctx, tkt);
                mm_cmd_begin(ctx);
                mm_enc_begin(ctx);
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
                    mm_enc_set_pipeline(ctx, p_eng_gate);
                    EngramGateParams p{(uint32_t)M, H_DIM, NORM_EPS};
                    mm_argtable_set_addr(at, 0, h_buf[h_cur].gpu_addr);
                    mm_argtable_set_addr(at, 1, eng_wkv_out.gpu_addr);
                    mm_argtable_set_addr(at, 2, blk.eng_q_weight.gpu_addr);
                    mm_argtable_set_addr(at, 3, blk.eng_k_weight.gpu_addr);
                    mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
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
            // 1. Overlapped hc_mixes_part + hc_pre_norm_quant (both read h_buf[h_cur], disjoint writes -> saves 1 barrier!)
            enc_hc_mixes_part(h_buf[h_cur].gpu_addr, blk.hc_attn_fn, (uint32_t)M);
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

            // 2. hc_mixes_finish overlapped with wq_a & wkv (all disjoint!)
            enc_hc_mixes_finish(blk.hc_attn_scale, blk.hc_attn_base,
                                pre_buf[h_next].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr, (uint32_t)M);
            enc_mxfp8(x_q_buf.gpu_addr, blk.wq_a, qa_buf.gpu_addr,  (uint32_t)M, Q_LORA_RANK, H_DIM);
            enc_mxfp8(x_q_buf.gpu_addr, blk.wkv,  kvi_buf.gpu_addr, (uint32_t)M, HEAD_DIM, H_DIM);
            mm_enc_barrier(ctx);

            int ratio = blk.compress_ratio;
            uint64_t cos_attn = (ratio > 0) ? step_cos_c.gpu_addr : step_cos_l.gpu_addr;
            uint64_t sin_attn = (ratio > 0) ? step_sin_c.gpu_addr : step_sin_l.gpu_addr;

            // 4. q_norm + kv_norm + RoPE + pack_fp8 into kv_win[l]
            {
                mm_enc_set_pipeline(ctx, p_qkv_prep);
                QKVPrepParams p{(uint32_t)M, Q_LORA_RANK, HEAD_DIM, ROPE_DIM, WIN_CAP, (uint32_t)start, NORM_EPS};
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
                    {
                        mm_enc_set_pipeline(ctx, p_idx_score);
                        IdxScoreParams p{(uint32_t)M, (uint32_t)n_keys, m_cands, (uint32_t)ratio, use_cands ? 1u : 0u};
                        mm_argtable_set_addr(at, 0, idx_q_buf.gpu_addr);
                        mm_argtable_set_addr(at, 1, sl.idx_k[cur_kv_src].gpu_addr);
                        mm_argtable_set_addr(at, 2, idx_w_buf.gpu_addr);
                        mm_argtable_set_addr(at, 3, cand_rows_buf.gpu_addr);
                        mm_argtable_set_addr(at, 4, q_pos_buf.gpu_addr);
                        mm_argtable_set_addr(at, 5, idx_scores_buf.gpu_addr);
                        mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &p, sizeof(p)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (m_cands + 3u) / 4u, (uint32_t)M, 1, 128, 1, 1);
                        mm_enc_barrier(ctx);
                    }
                    bool emit_blks = (l == CAND_SRC_LAYER);
                    if (emit_blks) {
                        cur_cand_len = std::min(CAND_TOPK_BLK * CAND_BLK_SIZE, ((n_keys + 7) / 8) * 8);
                    }
                    {
                        mm_enc_set_pipeline(ctx, p_idx_topk);
                        IdxTopKParams p{(uint32_t)M, m_cands, INDEX_TOPK, use_cands ? 1u : 0u, emit_blks ? 1u : 0u, (uint32_t)ratio};
                        mm_argtable_set_addr(at, 0, idx_scores_buf.gpu_addr);
                        mm_argtable_set_addr(at, 1, cand_rows_buf.gpu_addr);
                        mm_argtable_set_addr(at, 2, q_pos_buf.gpu_addr);
                        mm_argtable_set_addr(at, 3, ci_buf.gpu_addr);
                        mm_argtable_set_addr(at, 4, cand_rows_buf.gpu_addr);
                        mm_argtable_set_addr(at, 5, cand_cnt_buf.gpu_addr);
                        mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &p, sizeof(p)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (uint32_t)M, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx);
                    }
                }
            } else {
                mm_enc_barrier(ctx); // barrier after rope_q
            }

            // 7. CSA2 Sparse Attention: Shared-KV NAX for M > 24 (64x less KV decode!), Split-K for M <= 24!
            uint32_t w_slots = (uint32_t)std::min(start + M, SWA_WIN);
            uint32_t c_len   = (ratio > 0 && cur_kv_src >= 0) ? (uint32_t)sl.comp_len[cur_kv_src] : 0u;
            uint32_t c_slots = (c_len > 0u) ? std::min(c_len, (uint32_t)INDEX_TOPK) : 0u;
            uint32_t n_splits = std::max(1u, (w_slots + c_slots + 63u) / 64u);
            uint32_t w_floor = (l > CED_MID) ? (uint32_t)decoder_win_floor : 0u;
            if (M <= 24) {
                mm_enc_set_pipeline(ctx, p_csa2_splitk);
                CSA2AttnParams p{(uint32_t)M, w_slots, c_slots, WIN_CAP, c_len, n_splits, w_floor, 1.0f / std::sqrt((float)HEAD_DIM)};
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
            } else {
                uint32_t n_splits_nax = std::max(1u, (w_slots + c_slots + 255u) / 256u);
                for (uint32_t m0 = 0; m0 < (uint32_t)M; m0 += CSA2_BATCH) {
                    uint32_t mb = std::min((uint32_t)CSA2_BATCH, (uint32_t)M - m0);
                    mm_enc_set_pipeline(ctx, p_csa2_pre_nax);
                    CSA2NaxParams p{mb, m0, w_slots, c_slots, WIN_CAP, c_len, n_splits_nax, w_floor, 1.0f / std::sqrt((float)HEAD_DIM)};
                    mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, sl.kv_win[l].gpu_addr);
                    mm_argtable_set_addr(at, 2, (c_len > 0u) ? sl.kv_comp[cur_kv_src].gpu_addr : sl.kv_win[l].gpu_addr);
                    mm_argtable_set_addr(at, 3, q_pos_buf.gpu_addr);
                    mm_argtable_set_addr(at, 4, ci_buf.gpu_addr);
                    mm_argtable_set_addr(at, 5, attn_partial_buf.gpu_addr);
                    mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, mb, n_splits_nax, 1, 128, 1, 1);
                    mm_enc_barrier(ctx);

                    mm_enc_set_pipeline(ctx, p_csa2_merge);
                    CSA2MergeParams mp{mb, m0, n_splits_nax};
                    mm_argtable_set_addr(at, 0, attn_partial_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, blk.attn_sink.gpu_addr);
                    mm_argtable_set_addr(at, 2, cos_attn);
                    mm_argtable_set_addr(at, 3, sin_attn);
                    mm_argtable_set_addr(at, 4, attn_out_q.gpu_addr);
                    mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &mp, sizeof(mp)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 256u, mb, 1, 128, 1, 1);
                    mm_enc_barrier(ctx);
                }
            }

            // 8. Grouped wo_a (lossless MXFP8, fused act_quant on M<=24!) -> wo_b (MXFP8)
            if (M <= 24) {
                for (uint32_t m0 = 0; m0 < (uint32_t)M; m0 += 8u) {
                    uint32_t B = std::min(8u, (uint32_t)M - m0);
                    mm_enc_set_pipeline(ctx, p_woa_gemv[B - 1u]);
                    MxFP8GemvParams p{B, O_TOTAL, O_GROUP_IN, m0, (uint32_t)M};
                    mm_argtable_set_addr(at, 0, attn_out_q.gpu_addr);
                    mm_argtable_set_addr(at, 1, blk.wo_a_mx.w.gpu_addr);
                    mm_argtable_set_addr(at, 2, blk.wo_a_mx.s.gpu_addr);
                    mm_argtable_set_addr(at, 3, woa_out_q.gpu_addr);
                    mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, O_TOTAL / 32u, 1, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx);
            } else {
                mm_enc_set_pipeline(ctx, p_woa_nax);
                NaxGemmParams p{(uint32_t)M, O_LORA_RANK, O_GROUP_IN};
                mm_argtable_set_addr(at, 0, attn_out_q.gpu_addr);
                mm_argtable_set_addr(at, 1, blk.wo_a_mx.w.gpu_addr);
                mm_argtable_set_addr(at, 2, blk.wo_a_mx.s.gpu_addr);
                mm_argtable_set_addr(at, 3, woa_out.gpu_addr);
                mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, O_LORA_RANK / 64u, ((uint32_t)M + 127u) / 128u, O_GROUPS, 128, 1, 1);
                mm_enc_barrier(ctx);
                enc_act_quant_fp8(woa_out.gpu_addr, woa_out_q.gpu_addr, (uint32_t)M * O_TOTAL);
                mm_enc_barrier(ctx);
            }
            enc_mxfp8(woa_out_q.gpu_addr, blk.wo_b, wob_out.gpu_addr, (uint32_t)M, H_DIM, O_TOTAL);
            mm_enc_barrier(ctx);

            // 9. hc_post (attn) -> h_buf[h_next]
            {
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
            if (debug_norms && l == 1) {
                submit_cb();
                auto norm_bf16 = [](const void* ptr, int n) {
                    const uint16_t* p = (const uint16_t*)ptr;
                    double s = 0; for (int i = 0; i < n; ++i) { float v = ModelWeights::bf16_to_f32(p[i]); s += (double)v*v; }
                    return std::sqrt(s);
                };
                printf("  [DEBUG L1] qa=%.5f kvi=%.5f qr_q=%.5f q=%.5f attn_out_q=%.5f woa=%.5f wob=%.5f\n",
                       norm_bf16((uint16_t*)qa_buf.cpu_ptr + (M - 1) * Q_LORA_RANK, Q_LORA_RANK),
                       norm_bf16((uint16_t*)kvi_buf.cpu_ptr + (M - 1) * HEAD_DIM, HEAD_DIM),
                       norm_bf16((uint16_t*)qr_q_buf.cpu_ptr + (M - 1) * Q_LORA_RANK, Q_LORA_RANK),
                       norm_bf16((uint16_t*)q_buf.cpu_ptr + (M - 1) * N_HEADS * HEAD_DIM, N_HEADS * HEAD_DIM),
                       norm_bf16((uint16_t*)attn_out_q.cpu_ptr + (M - 1) * N_HEADS * HEAD_DIM, N_HEADS * HEAD_DIM),
                       norm_bf16((uint16_t*)woa_out.cpu_ptr + (M - 1) * O_TOTAL, O_TOTAL),
                       norm_bf16((uint16_t*)wob_out.cpu_ptr + (M - 1) * H_DIM, H_DIM));
                mm_cmd_begin(ctx);
                mm_enc_begin(ctx);
            }
            h_cur = h_next;
            h_next = 1 - h_cur;

            // --- MoE FFN SUBLAYER ---
            // 10. Overlapped hc_mixes_part + hc_pre_norm_quant (saves 1 barrier!)
            enc_hc_mixes_part(h_buf[h_cur].gpu_addr, blk.hc_ffn_fn, (uint32_t)M);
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

            // 12. Overlapped hc_mixes_finish + MoE Gate + Shared Expert (eliminates 80 barriers on M <= 24!)
            enc_hc_mixes_finish(blk.hc_ffn_scale, blk.hc_ffn_base,
                                pre_buf[h_next].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr, (uint32_t)M);

            if (M <= 24) {
                // Launch moe_gate_scores AND high-occupancy 576-TG shared_w1/shared_w3 (950 GB/s!) IN PARALLEL!
                enc_moe_gate_scores_only(x_norm_buf.gpu_addr, blk.gate_w, blk.gate_bias, (uint32_t)M, N_EXPERTS, TOP_K);
                enc_mxfp8(x_q_buf.gpu_addr, blk.shared_w1, shared_inter_buf.gpu_addr, (uint32_t)M, MOE_INTER, H_DIM);
                enc_mxfp8(x_q_buf.gpu_addr, blk.shared_w3, shared_up_buf.gpu_addr,    (uint32_t)M, MOE_INTER, H_DIM);
                mm_enc_barrier(ctx);

                // Launch fused moe_gate_topk_group AND SwiGLU+quant IN PARALLEL before 1 barrier!
                enc_moe_gate_topk_group((uint32_t)M, N_EXPERTS, TOP_K);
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

                // Launch shared_w2 IN PARALLEL with routed experts w13 (disjoint reads & writes -> saves 40 barriers!)
                enc_mxfp8(shared_inter_buf.gpu_addr, blk.shared_w2, shared_out_buf.gpu_addr, (uint32_t)M, H_DIM, MOE_INTER);

                // Coalesced Indirect MXFP4 Routed Experts (each unique expert read ONCE, ZERO empty TGs!)
                {
                    mm_enc_set_pipeline(ctx, p_moe_w13_c);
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
                {
                    mm_enc_set_pipeline(ctx, p_moe_w2_c);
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
                enc_moe_gate(x_norm_buf.gpu_addr, blk.gate_w, blk.gate_bias, (uint32_t)M, N_EXPERTS, TOP_K);
                // Prefill NAX path (M > 16): Shared Expert NAX + Indirect Sorted-Expert MXFP4 NAX!
                enc_mxfp8(x_q_buf.gpu_addr, blk.shared_w1, shared_inter_buf.gpu_addr, (uint32_t)M, MOE_INTER, H_DIM);
                enc_mxfp8(x_q_buf.gpu_addr, blk.shared_w3, shared_up_buf.gpu_addr,    (uint32_t)M, MOE_INTER, H_DIM);
                mm_enc_barrier(ctx);
                {
                    mm_enc_set_pipeline(ctx, p_swiglu_pre);
                    SwiGLUPrefillParams p{(uint32_t)M, MOE_INTER, 0u, SWIGLU_LIMIT};
                    mm_argtable_set_addr(at, 0, shared_inter_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, shared_up_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, topk_w_buf.gpu_addr);
                    mm_argtable_set_addr(at, 3, shared_inter_buf.gpu_addr);
                    mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, ((uint32_t)M * MOE_INTER + 255u) / 256u, 1, 1, 256, 1, 1);
                }
                uint32_t bm_use = (M >= 1024) ? 64u : 32u;
                MMPipeline* p_sg_nax = (bm_use == 64u) ? p_moe_sg_nax_64 : p_moe_sg_nax_32;
                uint32_t n_tiles_w13_half = MOE_INTER / 64u; // 36
                uint32_t n_tiles_w2       = H_DIM / 64u;     // 80
                {
                    mm_enc_set_pipeline(ctx, p_moe_build_blk);
                    MoEBuildBlocksParams p{(uint32_t)M, TOP_K, N_EXPERTS, n_tiles_w13_half * 2u, n_tiles_w2, bm_use};
                    mm_argtable_set_addr(at, 0, topk_ids_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, topk_w_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, uniq_exp_buf.gpu_addr);
                    mm_argtable_set_addr(at, 3, uniq_start_buf.gpu_addr);
                    mm_argtable_set_addr(at, 4, uniq_cnt_buf.gpu_addr);
                    mm_argtable_set_addr(at, 5, pair_tok_buf.gpu_addr);
                    mm_argtable_set_addr(at, 6, pair_slot_buf.gpu_addr);
                    mm_argtable_set_addr(at, 7, indirect_w13_buf.gpu_addr);
                    mm_argtable_set_addr(at, 8, indirect_w2_buf.gpu_addr);
                    mm_argtable_set_addr(at, 9, n_uniq_buf.gpu_addr);
                    mm_argtable_set_addr(at, 10, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
                // Gather x_q -> moe_x_sorted_h (half!) IN PARALLEL with shared_w2!
                enc_mxfp8(shared_inter_buf.gpu_addr, blk.shared_w2, shared_out_buf.gpu_addr, (uint32_t)M, H_DIM, MOE_INTER);
                {
                    mm_enc_set_pipeline(ctx, p_moe_gather_h);
                    MoEGatherParams gp{(uint32_t)(M * TOP_K), H_DIM};
                    mm_argtable_set_addr(at, 0, x_q_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, pair_tok_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_x_sorted_h.gpu_addr);
                    mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &gp, sizeof(gp)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (H_DIM / 4u + 31u) / 32u, ((uint32_t)(M * TOP_K) + 3u) / 4u, 1, 32, 4, 1);
                    mm_enc_barrier(ctx);
                }
                // Zero-Barrier Independent-SG NAX combined [W1, W3] -> contiguous sorted moe_gate_buf & moe_up_buf!
                {
                    mm_enc_set_pipeline(ctx, p_sg_nax);
                    MoESgNaxParams p{MOE_INTER, H_DIM, 1u, n_tiles_w13_half, 0u};
                    mm_argtable_set_addr(at, 0, moe_x_sorted_h.gpu_addr);
                    mm_argtable_set_addr(at, 1, blk.experts_w1.w.gpu_addr);
                    mm_argtable_set_addr(at, 2, blk.experts_w1.s.gpu_addr);
                    mm_argtable_set_addr(at, 3, blk.experts_w3.w.gpu_addr);
                    mm_argtable_set_addr(at, 4, blk.experts_w3.s.gpu_addr);
                    mm_argtable_set_addr(at, 5, uniq_exp_buf.gpu_addr);
                    mm_argtable_set_addr(at, 6, uniq_start_buf.gpu_addr);
                    mm_argtable_set_addr(at, 7, uniq_cnt_buf.gpu_addr);
                    mm_argtable_set_addr(at, 8, pair_slot_buf.gpu_addr);
                    mm_argtable_set_addr(at, 9, moe_gate_buf.gpu_addr);
                    mm_argtable_set_addr(at, 10, moe_up_buf.gpu_addr);
                    mm_argtable_set_addr(at, 11, n_uniq_buf.gpu_addr);
                    mm_argtable_set_addr(at, 12, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, indirect_w13_buf.gpu_addr, 128, 1, 1);
                    mm_enc_barrier(ctx);
                }
                // Fused SwiGLU + route_weight + act_quant_fp8 in SORTED order -> half moe_inter_buf!
                {
                    mm_enc_set_pipeline(ctx, p_swiglu_sorted_h);
                    SwiGLUSortedParams p{(uint32_t)(M * TOP_K), MOE_INTER, SWIGLU_LIMIT};
                    mm_argtable_set_addr(at, 0, moe_gate_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, moe_up_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, topk_w_buf.gpu_addr);
                    mm_argtable_set_addr(at, 3, pair_slot_buf.gpu_addr);
                    mm_argtable_set_addr(at, 4, moe_inter_buf.gpu_addr);
                    mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, ((uint32_t)(M * TOP_K) * MOE_INTER + 255u) / 256u, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
                // Zero-Barrier Independent-SG NAX W2 (reads sorted half moe_inter_buf directly, scatters via pair_slot_buf!)
                {
                    mm_enc_set_pipeline(ctx, p_sg_nax);
                    MoESgNaxParams p{H_DIM, MOE_INTER, 0u, 0u, 1u};
                    mm_argtable_set_addr(at, 0, moe_inter_buf.gpu_addr);
                    mm_argtable_set_addr(at, 1, blk.experts_w2.w.gpu_addr);
                    mm_argtable_set_addr(at, 2, blk.experts_w2.s.gpu_addr);
                    mm_argtable_set_addr(at, 3, blk.experts_w2.w.gpu_addr);
                    mm_argtable_set_addr(at, 4, blk.experts_w2.s.gpu_addr);
                    mm_argtable_set_addr(at, 5, uniq_exp_buf.gpu_addr);
                    mm_argtable_set_addr(at, 6, uniq_start_buf.gpu_addr);
                    mm_argtable_set_addr(at, 7, uniq_cnt_buf.gpu_addr);
                    mm_argtable_set_addr(at, 8, pair_slot_buf.gpu_addr);
                    mm_argtable_set_addr(at, 9, moe_routed_buf.gpu_addr);
                    mm_argtable_set_addr(at, 10, moe_routed_buf.gpu_addr);
                    mm_argtable_set_addr(at, 11, n_uniq_buf.gpu_addr);
                    mm_argtable_set_addr(at, 12, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, indirect_w2_buf.gpu_addr, 128, 1, 1);
                    mm_enc_barrier(ctx);
                }
            }

            // 13. Combine routed + shared + hc_post -> h_buf[h_next]
            {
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
            if (debug_norms && l == 1) {
                submit_cb();
                auto norm_bf16 = [](const void* ptr, int n) {
                    const uint16_t* p = (const uint16_t*)ptr;
                    double s = 0; for (int i = 0; i < n; ++i) { float v = ModelWeights::bf16_to_f32(p[i]); s += (double)v*v; }
                    return std::sqrt(s);
                };
                printf("  [DEBUG L1] qa=%.5f kvi=%.5f qr_q=%.5f q=%.5f attn_out_q=%.5f woa=%.5f wob=%.5f\n",
                       norm_bf16((uint16_t*)qa_buf.cpu_ptr + (M - 1) * Q_LORA_RANK, Q_LORA_RANK),
                       norm_bf16((uint16_t*)kvi_buf.cpu_ptr + (M - 1) * HEAD_DIM, HEAD_DIM),
                       norm_bf16((uint16_t*)qr_q_buf.cpu_ptr + (M - 1) * Q_LORA_RANK, Q_LORA_RANK),
                       norm_bf16((uint16_t*)q_buf.cpu_ptr + (M - 1) * N_HEADS * HEAD_DIM, N_HEADS * HEAD_DIM),
                       norm_bf16((uint16_t*)attn_out_q.cpu_ptr + (M - 1) * N_HEADS * HEAD_DIM, N_HEADS * HEAD_DIM),
                       norm_bf16((uint16_t*)woa_out.cpu_ptr + (M - 1) * O_TOTAL, O_TOTAL),
                       norm_bf16((uint16_t*)wob_out.cpu_ptr + (M - 1) * H_DIM, H_DIM));
                mm_cmd_begin(ctx);
                mm_enc_begin(ctx);
            }
            h_cur = h_next;
            if (debug_norms && (l == 0 || l == 1 || l == 2 || l == 3 || l == 8 || l == 14 || l == 19 || l == 20 || l == 24 || l == 39)) {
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
        }

        submit_cb();
        sl.pos = start + M_orig;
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

    // High-throughput CED chunked prefill (2048-tok chunks, skips L21..39 on cache-only chunks -> 1.8x faster!)
    bool prefill_slot(int slot, const int32_t* tokens, int total_len,
                      bool capture_dspark, float* out_logits, bool use_ced = true) {
        if (total_len <= 0) return false;
        int off = 0;
        bool had_ced_skip = false;
        int dec_floor = 0;
        while (off < total_len) {
            int rem = total_len - off;
            int chunk = std::min(rem, MAX_M);
            // If using CED and a final tail would be < 256 tokens, leave >= 256 tokens for the final chunk
            // so L21..39 and DSpark both have a full 128-token local sliding window!
            if (use_ced && rem > MAX_M && (rem - chunk) < 256) {
                chunk = rem - 256;
            }
            bool is_last = (off + chunk >= total_len);
            bool skip_dec = use_ced && !is_last && ((total_len - (off + chunk)) >= SWA_WIN);
            if (skip_dec) {
                had_ced_skip = true;
            } else if (had_ced_skip) {
                dec_floor = slots[slot].pos;
                had_ced_skip = false;
            }
            // Compute next chunk bounds for overlapped Table 0 Engram prefetch!
            int next_off = off + chunk;
            int next_rem = total_len - next_off;
            int next_chunk = (next_rem > 0) ? std::min(next_rem, MAX_M) : 0;
            if (use_ced && next_rem > MAX_M && (next_rem - next_chunk) < 256) {
                next_chunk = next_rem - 256;
            }
            int tail_use = (use_ced && is_last && chunk >= 2 * SWA_WIN) ? SWA_WIN : 0;
            if (!forward_slot(slot, tokens + off, chunk, is_last, false,
                              is_last && capture_dspark, false,
                              is_last ? out_logits : nullptr,
                              skip_dec, dec_floor,
                              (next_chunk > 0) ? (tokens + next_off) : nullptr, next_chunk,
                              tail_use)) {
                return false;
            }
            if (is_last && capture_dspark) {
                if (tail_use > 0) {
                    slots[slot].dspark_offset += (chunk - tail_use);
                    dspark_append_context(slot, tail_use);
                } else {
                    dspark_append_context(slot, chunk);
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
            {
                mm_enc_set_pipeline(ctx, p_shared_w13[B - 1]);
                SharedW13Params p{(uint32_t)B, MOE_INTER, H_DIM, 0u, SWIGLU_LIMIT};
                mm_argtable_set_addr(at, 0, x_q_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, blk.shared_w1.w.gpu_addr);
                mm_argtable_set_addr(at, 2, blk.shared_w1.s.gpu_addr);
                mm_argtable_set_addr(at, 3, blk.shared_w3.w.gpu_addr);
                mm_argtable_set_addr(at, 4, blk.shared_w3.s.gpu_addr);
                mm_argtable_set_addr(at, 5, shared_inter_buf.gpu_addr);
                mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, MOE_INTER / 32u, 1, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx);
            enc_moe_gate_topk_group((uint32_t)B, MTP_EXPERTS, MTP_TOP_K);
            enc_mxfp8(shared_inter_buf.gpu_addr, blk.shared_w2, shared_out_buf.gpu_addr, (uint32_t)B, H_DIM, MOE_INTER);
            mm_enc_barrier(ctx);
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

    // Move 37 Single-CB Batched Multi-Slot DSpark Append + Propose (1 <= n_reqs <= 4, B <= 5, M_tot <= 20!)
    // Reads ALL 3 MTP layers' dense weights STRICTLY ONCE + globally deduplicates MTP MoE experts across all slots!
    void dspark_append_and_propose_batch(int n_reqs, const int* slot_ids, const int* tap_row_offs,
                                         const int* append_rows, const int32_t* anchor_tokens,
                                         int B, bool use_fast_q4,
                                         int32_t* out_proposed_flat, float* out_conf_flat) {
        if (n_reqs <= 0 || n_reqs > 4) return;
        if (n_reqs == 1) {
            dspark_append_and_propose(slot_ids[0], tap_row_offs[0], append_rows[0],
                                      anchor_tokens[0], B, use_fast_q4, out_proposed_flat, out_conf_flat, nullptr);
            return;
        }
        int M_tot = n_reqs * B;
        int starts[4], ctx_lens[4], app_offs[4], app_takes[4], app_starts[4];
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
                mm_enc_set_pipeline(ctx, p_dspark_kv_app);
                for (int r = 0; r < n_reqs; ++r) {
                    if (app_takes[r] <= 0) continue;
                    DSparkKVAppendParams p{(uint32_t)app_takes[r], (uint32_t)(app_starts[r] & 127), NORM_EPS};
                    mm_argtable_set_addr(at, 0, kvi_buf.gpu_addr + (size_t)app_offs[r] * HEAD_DIM * 2u);
                    mm_argtable_set_addr(at, 1, W.mtp[s].kv_norm.gpu_addr);
                    mm_argtable_set_addr(at, 2, step_cos_c.gpu_addr + (size_t)app_offs[r] * 32u * 4u);
                    mm_argtable_set_addr(at, 3, step_sin_c.gpu_addr + (size_t)app_offs[r] * 32u * 4u);
                    mm_argtable_set_addr(at, 4, slots[slot_ids[r]].dspark_kv[s].gpu_addr);
                    mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (uint32_t)app_takes[r], 1, 1, 256, 1, 1);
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

            enc_hc_mixes_part(h_buf[h_cur].gpu_addr, blk.hc_attn_fn, (uint32_t)M_tot);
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
            enc_hc_mixes_finish(blk.hc_attn_scale, blk.hc_attn_base,
                                pre_buf[h_next].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr, (uint32_t)M_tot);
            enc_mxfp8(x_q_buf.gpu_addr, blk.wq_a, qa_buf.gpu_addr,  (uint32_t)M_tot, Q_LORA_RANK, H_DIM);
            enc_mxfp8(x_q_buf.gpu_addr, blk.wkv,  kvi_buf.gpu_addr, (uint32_t)M_tot, HEAD_DIM, H_DIM);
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

            // Per-slot DSpark attention in parallel!
            mm_enc_set_pipeline(ctx, p_dspark_attn);
            for (int r = 0; r < n_reqs; ++r) {
                int off = r * B;
                DSparkAttnParams p{(uint32_t)B, (uint32_t)ctx_lens[r], (uint32_t)starts[r], 1.0f / std::sqrt((float)HEAD_DIM)};
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr + (size_t)off * N_HEADS * HEAD_DIM * 2u);
                mm_argtable_set_addr(at, 1, slots[slot_ids[r]].dspark_kv[s].gpu_addr);
                mm_argtable_set_addr(at, 2, dspark_draft_kv.gpu_addr + (size_t)off * HEAD_DIM * 2u);
                mm_argtable_set_addr(at, 3, blk.attn_sink.gpu_addr);
                mm_argtable_set_addr(at, 4, step_cos_l.gpu_addr + (size_t)off * 32u * 4u);
                mm_argtable_set_addr(at, 5, step_sin_l.gpu_addr + (size_t)off * 32u * 4u);
                mm_argtable_set_addr(at, 6, attn_out_q.gpu_addr + (size_t)off * N_HEADS * HEAD_DIM * 2u);
                mm_argtable_set_addr(at, 7, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 16u, (uint32_t)B, 1, 128, 1, 1);
            }
            mm_enc_barrier(ctx);

            // 1-read wo_a (BM32/BN32 NAX for M_tot > 8!) -> wo_b -> hc_post
            if (M_tot <= 8) {
                mm_enc_set_pipeline(ctx, p_woa_gemv[M_tot - 1]);
                MxFP8GemvParams p{(uint32_t)M_tot, O_TOTAL, O_GROUP_IN, 0u, (uint32_t)M_tot};
                mm_argtable_set_addr(at, 0, attn_out_q.gpu_addr);
                mm_argtable_set_addr(at, 1, blk.wo_a_mx.w.gpu_addr);
                mm_argtable_set_addr(at, 2, blk.wo_a_mx.s.gpu_addr);
                mm_argtable_set_addr(at, 3, woa_out_q.gpu_addr);
                mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, O_TOTAL / 32u, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            } else {
                mm_enc_set_pipeline(ctx, p_woa_nax_32);
                NaxGemmParams p{(uint32_t)M_tot, O_LORA_RANK, O_GROUP_IN};
                mm_argtable_set_addr(at, 0, attn_out_q.gpu_addr);
                mm_argtable_set_addr(at, 1, blk.wo_a_mx.w.gpu_addr);
                mm_argtable_set_addr(at, 2, blk.wo_a_mx.s.gpu_addr);
                mm_argtable_set_addr(at, 3, woa_out.gpu_addr);
                mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, O_LORA_RANK / 32u, ((uint32_t)M_tot + 31u) / 32u, O_GROUPS, 128, 1, 1);
                mm_enc_barrier(ctx);
                enc_act_quant_fp8(woa_out.gpu_addr, woa_out_q.gpu_addr, (uint32_t)M_tot * O_TOTAL);
                mm_enc_barrier(ctx);
            }
            enc_mxfp8(woa_out_q.gpu_addr, blk.wo_b, wob_out.gpu_addr, (uint32_t)M_tot, H_DIM, O_TOTAL);
            mm_enc_barrier(ctx);
            {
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
            enc_hc_mixes_part(h_buf[h_cur].gpu_addr, blk.hc_ffn_fn, (uint32_t)M_tot);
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
            enc_hc_mixes_finish(blk.hc_ffn_scale, blk.hc_ffn_base,
                                pre_buf[h_next].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr, (uint32_t)M_tot);
            enc_moe_gate_scores_only(x_norm_buf.gpu_addr, blk.gate_w, blk.gate_bias, (uint32_t)M_tot, MTP_EXPERTS, MTP_TOP_K);
            enc_mxfp8(x_q_buf.gpu_addr, blk.shared_w1, shared_inter_buf.gpu_addr, (uint32_t)M_tot, MOE_INTER, H_DIM);
            enc_mxfp8(x_q_buf.gpu_addr, blk.shared_w3, shared_up_buf.gpu_addr,    (uint32_t)M_tot, MOE_INTER, H_DIM);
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
            enc_mxfp8(shared_inter_buf.gpu_addr, blk.shared_w2, shared_out_buf.gpu_addr, (uint32_t)M_tot, H_DIM, MOE_INTER);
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
        if (use_fast_q4) {
            for (int m0 = 0; m0 < M_tot; m0 += 8) {
                int bc = std::min(8, M_tot - m0);
                mm_enc_set_pipeline(ctx, p_q4_gemv[bc - 1]);
                Q4GemvParams p{(uint32_t)bc, VOCAB_SIZE, H_DIM};
                mm_argtable_set_addr(at, 0, dspark_h_norm.gpu_addr + (size_t)m0 * H_DIM * 2u);
                mm_argtable_set_addr(at, 1, W.lm_head_q4_w.gpu_addr);
                mm_argtable_set_addr(at, 2, W.lm_head_q4_s.gpu_addr);
                mm_argtable_set_addr(at, 3, W.lm_head_q4_b.gpu_addr);
                mm_argtable_set_addr(at, 4, logits_buf.gpu_addr + (size_t)m0 * VOCAB_SIZE * 4u);
                mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (VOCAB_SIZE + 7u) / 8u, 1, 1, 128, 1, 1);
            }
        } else {
            enc_bf16(dspark_h_norm.gpu_addr, W.lm_head.gpu_addr, logits_buf.gpu_addr, (uint32_t)M_tot, VOCAB_SIZE, H_DIM, 1u, 1.0f);
        }
        mm_enc_barrier(ctx);

        // Step 4: SLC-resident Q8_0 Markov chain + ConfidenceHead for each slot inside the SAME CB!
        for (int r = 0; r < n_reqs; ++r) {
            uint64_t prop_addr = dspark_prop_buf.gpu_addr + (size_t)(r * 16) * 4u;
            uint64_t lg_addr   = logits_buf.gpu_addr + (size_t)(r * B) * VOCAB_SIZE * 4u;
            for (int step = 0; step < B; ++step) {
                MarkovQ8Params p{VOCAB_SIZE, (uint32_t)step};
                uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
                mm_enc_set_pipeline(ctx, p_mk_step);
                mm_argtable_set_addr(at, 0, prop_addr);
                mm_argtable_set_addr(at, 1, W.markov_embed.gpu_addr);
                mm_argtable_set_addr(at, 2, W.markov_head_q8_w.gpu_addr);
                mm_argtable_set_addr(at, 3, W.markov_head_q8_s.gpu_addr);
                mm_argtable_set_addr(at, 4, lg_addr);
                mm_argtable_set_addr(at, 5, mk_part_max.gpu_addr);
                mm_argtable_set_addr(at, 6, mk_part_idx.gpu_addr);
                mm_argtable_set_addr(at, 7, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 512, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_mk_argmax);
                mm_argtable_set_addr(at, 0, mk_part_max.gpu_addr);
                mm_argtable_set_addr(at, 1, mk_part_idx.gpu_addr);
                mm_argtable_set_addr(at, 2, prop_addr);
                mm_argtable_set_addr(at, 3, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            mm_enc_set_pipeline(ctx, p_conf_head);
            mm_argtable_set_addr(at, 0, dspark_h_final.gpu_addr + (size_t)(r * B) * H_DIM * 2u);
            mm_argtable_set_addr(at, 1, prop_addr);
            mm_argtable_set_addr(at, 2, W.markov_embed.gpu_addr);
            mm_argtable_set_addr(at, 3, W.confidence_proj.gpu_addr);
            mm_argtable_set_addr(at, 4, dspark_conf_buf.gpu_addr + (size_t)(r * 16) * 4u);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (uint32_t)B, 1, 1, 256, 1, 1);
        }

        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);

        for (int r = 0; r < n_reqs; ++r) {
            if (out_proposed_flat) std::memcpy(out_proposed_flat + r * 8, (const int32_t*)dspark_prop_buf.cpu_ptr + r * 16, (size_t)(B + 1) * sizeof(int32_t));
            if (out_conf_flat)     std::memcpy(out_conf_flat     + r * 8, (const float*)dspark_conf_buf.cpu_ptr   + r * 16, (size_t)B * sizeof(float));
        }
    }

    // ========================================================================
    // Move 37 Batched Multi-Request Verify / Decode (`1 <= n_reqs <= 4`, `sum(lens) <= 24`)!
    // Reads ALL dense weights STRICTLY ONCE across all concurrent slots AND globally
    // deduplicates ALL routed MoE experts across all `M_tot` tokens in ONE command buffer!
    // ========================================================================
    bool forward_batched_verify(int n_reqs, const int* slot_ids, const int32_t* const* tok_ptrs, const int* lens,
                                bool capture_dspark, bool save_verify_stash, float* out_logits) {
        if (n_reqs <= 0 || n_reqs > 4) return false;
        if (n_reqs == 1) {
            return forward_slot(slot_ids[0], tok_ptrs[0], lens[0], true, true, capture_dspark, save_verify_stash, out_logits);
        }
        int M_tot = 0;
        int m_offs[4], starts[4];
        for (int r = 0; r < n_reqs; ++r) {
            m_offs[r] = M_tot;
            starts[r] = slots[slot_ids[r]].pos;
            M_tot += lens[r];
            if (starts[r] + lens[r] > MAX_SEQ) return false;
        }
        if (M_tot <= 0 || M_tot > 24) return false;

        // 1. Per-slot rollback stash + Engram hashes & async prefetch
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
        if (engram.initialized) {
            engram.tables[0].gather_rows(h_t0.data(), M_tot * 24,
                                         (uint8_t*)eng_raw_w[0].cpu_ptr, (uint8_t*)eng_raw_s[0].cpu_ptr);
            engram.tables[1].gather_rows(h_t1.data(), M_tot * 24,
                                         (uint8_t*)eng_raw_w[1].cpu_ptr, (uint8_t*)eng_raw_s[1].cpu_ptr);
        }

        // 2. Pack token IDs, positions, window ring slots, RoPE cos/sin, and r=2 compressor cos/sin!
        int32_t* tids = (int32_t*)tok_ids_buf.cpu_ptr;
        uint32_t* qp  = (uint32_t*)q_pos_buf.cpu_ptr;
        uint32_t* ws  = (uint32_t*)win_slot_buf.cpu_ptr;
        int n_comp_r2[4];
        for (int r = 0; r < n_reqs; ++r) {
            int mr = lens[r], off = m_offs[r], st = starts[r];
            std::memcpy(tids + off, tok_ptrs[r], (size_t)mr * sizeof(int32_t));
            for (int i = 0; i < mr; ++i) {
                qp[off + i] = (uint32_t)(st + i);
                ws[off + i] = (uint32_t)((st + i) % WIN_CAP);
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
        int cur_cand_len[4] = {0, 0, 0, 0};

        for (int l = 0; l < N_LAYERS; ++l) {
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
            enc_hc_mixes_part(h_buf[h_cur].gpu_addr, blk.hc_attn_fn, (uint32_t)M_tot);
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
            enc_hc_mixes_finish(blk.hc_attn_scale, blk.hc_attn_base,
                                pre_buf[h_next].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr, (uint32_t)M_tot);
            enc_mxfp8(x_q_buf.gpu_addr, blk.wq_a, qa_buf.gpu_addr,  (uint32_t)M_tot, Q_LORA_RANK, H_DIM);
            enc_mxfp8(x_q_buf.gpu_addr, blk.wkv,  kvi_buf.gpu_addr, (uint32_t)M_tot, HEAD_DIM, H_DIM);
            mm_enc_barrier(ctx);

            int ratio = blk.compress_ratio;
            uint64_t cos_attn = (ratio > 0) ? step_cos_c.gpu_addr : step_cos_l.gpu_addr;
            uint64_t sin_attn = (ratio > 0) ? step_sin_c.gpu_addr : step_sin_l.gpu_addr;

            // Per-slot qkv_norm_rope_pack (all slots in parallel!)
            mm_enc_set_pipeline(ctx, p_qkv_prep);
            for (int r = 0; r < n_reqs; ++r) {
                int mr = lens[r], off = m_offs[r];
                QKVPrepParams p{(uint32_t)mr, Q_LORA_RANK, HEAD_DIM, ROPE_DIM, WIN_CAP, (uint32_t)starts[r], NORM_EPS};
                mm_argtable_set_addr(at, 0, qa_buf.gpu_addr  + (size_t)off * Q_LORA_RANK * 2u);
                mm_argtable_set_addr(at, 1, kvi_buf.gpu_addr + (size_t)off * HEAD_DIM * 2u);
                mm_argtable_set_addr(at, 2, blk.q_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, blk.kv_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, cos_attn + (size_t)off * 32u * 4u);
                mm_argtable_set_addr(at, 5, sin_attn + (size_t)off * 32u * 4u);
                mm_argtable_set_addr(at, 6, qr_q_buf.gpu_addr + (size_t)off * Q_LORA_RANK * 2u);
                mm_argtable_set_addr(at, 7, slots[slot_ids[r]].kv_win[l].gpu_addr);
                mm_argtable_set_addr(at, 8, win_slot_buf.gpu_addr + (size_t)off * 4u);
                mm_argtable_set_addr(at, 9, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (uint32_t)mr, 1, 1, 256, 1, 1);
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

                for (int r = 0; r < n_reqs; ++r) {
                    auto& sl = slots[slot_ids[r]];
                    int mr = lens[r], off = m_offs[r], st = starts[r];
                    int has_carry = (r_comp > 1) ? (st % r_comp) : 0;
                    int n_out = (has_carry + mr) / r_comp;
                    int dst_off = st / r_comp;

                    if (r_comp > 1 && save_verify_stash) {
                        size_t row_b = HEAD_DIM * sizeof(float);
                        if (has_carry) {
                            mm_enc_copy_buf(ctx, sl.comp_carry_kv[cur_kv_src].buf, sl.comp_carry_kv[cur_kv_src].offset,
                                            sl.verify_comp_kv[cur_kv_src].buf, sl.verify_comp_kv[cur_kv_src].offset, row_b);
                            mm_enc_copy_buf(ctx, sl.comp_carry_g[cur_kv_src].buf, sl.comp_carry_g[cur_kv_src].offset,
                                            sl.verify_comp_g[cur_kv_src].buf, sl.verify_comp_g[cur_kv_src].offset, row_b);
                        }
                        mm_enc_copy_buf(ctx, comp_kv_f32.buf, comp_kv_f32.offset + (size_t)off * row_b,
                                        sl.verify_comp_kv[cur_kv_src].buf, sl.verify_comp_kv[cur_kv_src].offset + (size_t)has_carry * row_b,
                                        (size_t)mr * row_b);
                        mm_enc_copy_buf(ctx, comp_g_f32.buf, comp_g_f32.offset + (size_t)off * row_b,
                                        sl.verify_comp_g[cur_kv_src].buf, sl.verify_comp_g[cur_kv_src].offset + (size_t)has_carry * row_b,
                                        (size_t)mr * row_b);
                        mm_enc_barrier(ctx);
                    }
                    uint64_t c_cos = ((r_comp == 1) ? step_cos_c.gpu_addr : comp_cos_c.gpu_addr) + (size_t)off * 32u * 4u;
                    uint64_t c_sin = ((r_comp == 1) ? step_sin_c.gpu_addr : comp_sin_c.gpu_addr) + (size_t)off * 32u * 4u;
                    if (n_out > 0) {
                        mm_enc_set_pipeline(ctx, p_comp_pool);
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
                        mm_enc_barrier(ctx);

                        enc_bf16(comp_latent_buf.gpu_addr + (size_t)off * HEAD_DIM * 2u, blk.idx_wk.gpu_addr,
                                 idx_k_bf16.gpu_addr + (size_t)off * INDEX_DIM * 2u, (uint32_t)n_out, INDEX_DIM, HEAD_DIM, 0u, 1.0f);
                        mm_enc_barrier(ctx);

                        mm_enc_set_pipeline(ctx, p_idx_k_pack);
                        IdxKPackParams kp{(uint32_t)n_out, (uint32_t)dst_off, NORM_EPS};
                        mm_argtable_set_addr(at, 0, idx_k_bf16.gpu_addr + (size_t)off * INDEX_DIM * 2u);
                        mm_argtable_set_addr(at, 1, blk.idx_k_norm.gpu_addr);
                        mm_argtable_set_addr(at, 2, c_cos);
                        mm_argtable_set_addr(at, 3, c_sin);
                        mm_argtable_set_addr(at, 4, sl.idx_k[cur_kv_src].gpu_addr);
                        mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &kp, sizeof(kp)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (uint32_t)n_out, 1, 1, 128, 1, 1);
                        mm_enc_barrier(ctx);
                    }
                    if (r_comp > 1 && ((st + mr) % 2) == 1) {
                        size_t row_b = HEAD_DIM * sizeof(float);
                        mm_enc_copy_buf(ctx, comp_kv_f32.buf, comp_kv_f32.offset + (size_t)(off + mr - 1) * row_b,
                                        sl.comp_carry_kv[cur_kv_src].buf, sl.comp_carry_kv[cur_kv_src].offset, row_b);
                        mm_enc_copy_buf(ctx, comp_g_f32.buf, comp_g_f32.offset + (size_t)(off + mr - 1) * row_b,
                                        sl.comp_carry_g[cur_kv_src].buf, sl.comp_carry_g[cur_kv_src].offset, row_b);
                        mm_enc_barrier(ctx);
                    }
                    sl.comp_len[cur_kv_src] = (st + mr) / r_comp;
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
                    for (int r = 0; r < n_reqs; ++r) {
                        auto& sl = slots[slot_ids[r]];
                        int n_keys = sl.comp_len[cur_kv_src];
                        if (n_keys <= 0) continue;
                        int mr = lens[r], off = m_offs[r];
                        bool use_cands = (l > CAND_SRC_LAYER) && (cur_cand_len[r] > 0);
                        uint32_t m_cands = use_cands ? (uint32_t)cur_cand_len[r] : (uint32_t)n_keys;
                        mm_enc_set_pipeline(ctx, p_idx_score);
                        IdxScoreParams sp{(uint32_t)mr, (uint32_t)n_keys, m_cands, (uint32_t)ratio, use_cands ? 1u : 0u};
                        mm_argtable_set_addr(at, 0, idx_q_buf.gpu_addr + (size_t)off * INDEX_HEADS * INDEX_DIM * 2u);
                        mm_argtable_set_addr(at, 1, sl.idx_k[cur_kv_src].gpu_addr);
                        mm_argtable_set_addr(at, 2, idx_w_buf.gpu_addr + (size_t)off * INDEX_HEADS * 2u);
                        mm_argtable_set_addr(at, 3, cand_rows_buf.gpu_addr + (size_t)off * 16384u * 4u);
                        mm_argtable_set_addr(at, 4, q_pos_buf.gpu_addr + (size_t)off * 4u);
                        mm_argtable_set_addr(at, 5, idx_scores_buf.gpu_addr + (size_t)off * 16384u * 4u);
                        mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &sp, sizeof(sp)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (m_cands + 3u) / 4u, (uint32_t)mr, 1, 128, 1, 1);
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
                        mm_argtable_set_addr(at, 0, idx_scores_buf.gpu_addr + (size_t)off * 16384u * 4u);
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

            // Per-slot CSA2 Sparse Attention (all slots launched in parallel!)
            uint32_t nsp_arr[4];
            for (int r = 0; r < n_reqs; ++r) {
                auto& sl = slots[slot_ids[r]];
                int mr = lens[r], off = m_offs[r], st = starts[r];
                uint32_t w_slots = (uint32_t)std::min(st + mr, SWA_WIN);
                uint32_t c_len   = (ratio > 0 && cur_kv_src >= 0) ? (uint32_t)sl.comp_len[cur_kv_src] : 0u;
                uint32_t c_slots = (c_len > 0u) ? std::min(c_len, (uint32_t)INDEX_TOPK) : 0u;
                uint32_t n_splits = std::max(1u, (w_slots + c_slots + 63u) / 64u);
                nsp_arr[r] = n_splits;
                mm_enc_set_pipeline(ctx, p_csa2_splitk);
                CSA2AttnParams p{(uint32_t)mr, w_slots, c_slots, WIN_CAP, c_len, n_splits, 0u, 1.0f / std::sqrt((float)HEAD_DIM)};
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr + (size_t)off * N_HEADS * HEAD_DIM * 2u);
                mm_argtable_set_addr(at, 1, sl.kv_win[l].gpu_addr);
                mm_argtable_set_addr(at, 2, (c_len > 0u) ? sl.kv_comp[cur_kv_src].gpu_addr : sl.kv_win[l].gpu_addr);
                mm_argtable_set_addr(at, 3, q_pos_buf.gpu_addr + (size_t)off * 4u);
                mm_argtable_set_addr(at, 4, ci_buf.gpu_addr + (size_t)off * INDEX_TOPK * 4u);
                mm_argtable_set_addr(at, 5, attn_partial_buf.gpu_addr + (size_t)off * N_HEADS * 10u * 514u * 4u);
                mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 16u, (uint32_t)mr, n_splits, 128, 1, 1);
            }
            mm_enc_barrier(ctx);
            for (int r = 0; r < n_reqs; ++r) {
                int mr = lens[r], off = m_offs[r];
                mm_enc_set_pipeline(ctx, p_csa2_merge);
                CSA2MergeParams mp{(uint32_t)mr, 0u, nsp_arr[r]};
                mm_argtable_set_addr(at, 0, attn_partial_buf.gpu_addr + (size_t)off * N_HEADS * 10u * 514u * 4u);
                mm_argtable_set_addr(at, 1, blk.attn_sink.gpu_addr);
                mm_argtable_set_addr(at, 2, cos_attn + (size_t)off * 32u * 4u);
                mm_argtable_set_addr(at, 3, sin_attn + (size_t)off * 32u * 4u);
                mm_argtable_set_addr(at, 4, attn_out_q.gpu_addr + (size_t)off * N_HEADS * HEAD_DIM * 2u);
                mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &mp, sizeof(mp)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 256u, (uint32_t)mr, 1, 128, 1, 1);
            }
            mm_enc_barrier(ctx);

            // Batched wo_a (1-read fused GEMV for M_tot <= 8, 1-read BM32 NAX for M_tot > 8!) -> wo_b -> hc_post
            if (M_tot <= 8) {
                mm_enc_set_pipeline(ctx, p_woa_gemv[M_tot - 1]);
                MxFP8GemvParams p{(uint32_t)M_tot, O_TOTAL, O_GROUP_IN, 0u, (uint32_t)M_tot};
                mm_argtable_set_addr(at, 0, attn_out_q.gpu_addr);
                mm_argtable_set_addr(at, 1, blk.wo_a_mx.w.gpu_addr);
                mm_argtable_set_addr(at, 2, blk.wo_a_mx.s.gpu_addr);
                mm_argtable_set_addr(at, 3, woa_out_q.gpu_addr);
                mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, O_TOTAL / 32u, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            } else {
                mm_enc_set_pipeline(ctx, p_woa_nax_32);
                NaxGemmParams p{(uint32_t)M_tot, O_LORA_RANK, O_GROUP_IN};
                mm_argtable_set_addr(at, 0, attn_out_q.gpu_addr);
                mm_argtable_set_addr(at, 1, blk.wo_a_mx.w.gpu_addr);
                mm_argtable_set_addr(at, 2, blk.wo_a_mx.s.gpu_addr);
                mm_argtable_set_addr(at, 3, woa_out.gpu_addr);
                mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, O_LORA_RANK / 32u, ((uint32_t)M_tot + 31u) / 32u, O_GROUPS, 128, 1, 1);
                mm_enc_barrier(ctx);
                enc_act_quant_fp8(woa_out.gpu_addr, woa_out_q.gpu_addr, (uint32_t)M_tot * O_TOTAL);
                mm_enc_barrier(ctx);
            }
            enc_mxfp8(woa_out_q.gpu_addr, blk.wo_b, wob_out.gpu_addr, (uint32_t)M_tot, H_DIM, O_TOTAL);
            mm_enc_barrier(ctx);
            {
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
            enc_hc_mixes_part(h_buf[h_cur].gpu_addr, blk.hc_ffn_fn, (uint32_t)M_tot);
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
            enc_hc_mixes_finish(blk.hc_ffn_scale, blk.hc_ffn_base,
                                pre_buf[h_next].gpu_addr, post_buf.gpu_addr, comb_buf.gpu_addr, (uint32_t)M_tot);
            enc_moe_gate_scores_only(x_norm_buf.gpu_addr, blk.gate_w, blk.gate_bias, (uint32_t)M_tot, N_EXPERTS, TOP_K);
            if (M_tot <= 8) {
                mm_enc_set_pipeline(ctx, p_shared_w13[M_tot - 1]);
                SharedW13Params p{(uint32_t)M_tot, MOE_INTER, H_DIM, 0u, SWIGLU_LIMIT};
                mm_argtable_set_addr(at, 0, x_q_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, blk.shared_w1.w.gpu_addr);
                mm_argtable_set_addr(at, 2, blk.shared_w1.s.gpu_addr);
                mm_argtable_set_addr(at, 3, blk.shared_w3.w.gpu_addr);
                mm_argtable_set_addr(at, 4, blk.shared_w3.s.gpu_addr);
                mm_argtable_set_addr(at, 5, shared_inter_buf.gpu_addr);
                mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &p, sizeof(p)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, MOE_INTER / 32u, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
                enc_moe_gate_topk_group((uint32_t)M_tot, N_EXPERTS, TOP_K);
                enc_mxfp8(shared_inter_buf.gpu_addr, blk.shared_w2, shared_out_buf.gpu_addr, (uint32_t)M_tot, H_DIM, MOE_INTER);
                mm_enc_barrier(ctx);
            } else {
                // 1-read BM32 NAX for shared_w1 & shared_w3 overlapped with gate scores!
                enc_mxfp8(x_q_buf.gpu_addr, blk.shared_w1, shared_inter_buf.gpu_addr, (uint32_t)M_tot, MOE_INTER, H_DIM);
                enc_mxfp8(x_q_buf.gpu_addr, blk.shared_w3, shared_up_buf.gpu_addr,    (uint32_t)M_tot, MOE_INTER, H_DIM);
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
                enc_mxfp8(shared_inter_buf.gpu_addr, blk.shared_w2, shared_out_buf.gpu_addr, (uint32_t)M_tot, H_DIM, MOE_INTER);
                mm_enc_barrier(ctx);
            }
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
            h_cur = h_next;
        }

        // Final norm + exact BF16 lm_head for ALL M_tot rows (1 shared read of 1.32 GB lm_head!)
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
        enc_bf16(final_h_buf.gpu_addr, W.lm_head.gpu_addr, logits_buf.gpu_addr, (uint32_t)M_tot, VOCAB_SIZE, H_DIM, 1u, 1.0f);

        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);

        for (int r = 0; r < n_reqs; ++r) slots[slot_ids[r]].pos = starts[r] + lens[r];
        if (out_logits) std::memcpy(out_logits, logits_buf.cpu_ptr, (size_t)M_tot * VOCAB_SIZE * sizeof(float));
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
                int ring_slot = p_abs % WIN_CAP;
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
                int ring_slot = p_abs % WIN_CAP;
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
};

} // namespace ds41
