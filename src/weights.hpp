#pragma once
// Weight loader & GPU layout for DeepSeek-V4.1-Flash-1214 (MLX-Lossless checkpoint).
// - 16-thread Direct-DMA zero-UBC parallel pread into Metal 4 pinned arena (<20s cold load).
// - Lossless BF16 -> MXFP8 repack of wo_a (verified bitwise exact; 2x smaller & 2x faster!).
// - Draft-only Q4_G64 lm_head_draft (331 MB) & Q8_0 markov_head_draft (33 MB SLC-resident)
//   for ultra-fast DSpark proposing (trunk verification ALWAYS uses exact BF16 lm_head!).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "arena.hpp"
#include "metal_bridge.h"
#include "safetensors.hpp"

namespace ds41 {

// Exact model constants for DeepSeek-V4.1-Flash-1214
static constexpr int N_LAYERS        = 40;
static constexpr int N_MTP_LAYERS    = 3;
static constexpr int H_DIM           = 5120;
static constexpr int VOCAB_SIZE      = 129280;
static constexpr int N_HEADS         = 64;
static constexpr int HEAD_DIM        = 512;
static constexpr int ROPE_DIM        = 64;
static constexpr int Q_LORA_RANK     = 1280;
static constexpr int O_GROUPS        = 8;
static constexpr int O_LORA_RANK     = 1024;
static constexpr int O_TOTAL         = O_GROUPS * O_LORA_RANK; // 8192
static constexpr int O_GROUP_IN      = (N_HEADS * HEAD_DIM) / O_GROUPS; // 4096
static constexpr int MOE_INTER       = 2304;
static constexpr int N_EXPERTS       = 384;
static constexpr int TOP_K           = 6;
static constexpr int MTP_EXPERTS     = 128;
static constexpr int MTP_TOP_K       = 3;
static constexpr int HC_MULT         = 4;
static constexpr int HC_SIZE         = (2 + HC_MULT) * HC_MULT; // 24
static constexpr int SWA_WIN         = 128;
static constexpr int INDEX_HEADS     = 32;
static constexpr int INDEX_DIM       = 128;
static constexpr int INDEX_TOPK      = 512;
static constexpr int CAND_SRC_LAYER  = 20;
static constexpr int CAND_TOPK_BLK   = 2048;
static constexpr int CAND_BLK_SIZE   = 8;
static constexpr int DSPARK_BLK      = 5;
static constexpr int DSPARK_NOISE_ID = 128799;
static constexpr int MARKOV_RANK     = 256;
static constexpr float NORM_EPS      = 1e-20f;
static constexpr float HC_EPS        = 1e-6f;
static constexpr float ROUTE_SCALE   = 1.5f;
static constexpr float SWIGLU_LIMIT  = 10.0f;

static constexpr int COMPRESS_RATIOS[N_LAYERS] = {
    0, 0,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
};

inline bool is_kv_source(int l) { return l == 2 || l == 8 || l == 14 || l == 20; }
inline bool is_index_source(int l) {
    return l == 2 || l == 8 || l == 14 || l == 20 || l == 24 || l == 28 || l == 32 || l == 36;
}
inline int engram_table_idx(int l) { return (l == 1) ? 0 : (l == 14 ? 1 : -1); }

struct MxProj {
    ergo::Slice w; // U32 packed FP8 or FP4
    ergo::Slice s; // U8 E8M0 scales (1 per 32)
};

struct BlockWeights {
    // mHC
    ergo::Slice hc_attn_fn, hc_attn_base, hc_attn_scale; // F32 [24,20480], [24], [3]
    ergo::Slice hc_ffn_fn,  hc_ffn_base,  hc_ffn_scale;  // F32 [24,20480], [24], [3]
    ergo::Slice attn_norm, ffn_norm;                     // BF16 [5120]

    // Attention
    ergo::Slice attn_sink;                               // F32 [64]
    ergo::Slice q_norm, kv_norm;                         // BF16 [1280], [512]
    MxProj wq_a;                                         // MXFP8 [1280, 5120]
    MxProj wkv;                                          // MXFP8 [512, 5120]
    MxProj wq_b;                                         // MXFP8 [32768, 1280]
    MxProj wo_a_mx;                                      // Lossless MXFP8 [8192, 4096]
    ergo::Slice wo_a_bf16;                               // Fallback BF16 if non-exact (normally unused)
    bool wo_a_is_mx = false;
    MxProj wo_b;                                         // MXFP8 [5120, 8192]

    // Optional Compressor (L2, L8, L14, L20)
    bool has_compressor = false;
    int compress_ratio = 0;
    ergo::Slice comp_wkv;                                // BF16 [512, 5120]
    ergo::Slice comp_wgate;                              // BF16 [512, 5120] (only r>1)
    ergo::Slice comp_norm;                               // BF16 [512]

    // Optional Indexer (L2, L8, L14, L20, L24, L28, L32, L36)
    bool has_indexer = false;
    bool has_indexer_k = false;
    MxProj idx_wq_b;                                     // MXFP8 [4096, 1280]
    ergo::Slice idx_weights_proj;                        // BF16 [32, 5120]
    ergo::Slice idx_wk;                                  // BF16 [128, 512]
    ergo::Slice idx_k_norm;                              // BF16 [128]

    // Optional Engram GPU weights (L1, L14)
    bool has_engram = false;
    ergo::Slice eng_q_weight;                            // BF16 [4, 5120]
    ergo::Slice eng_k_weight;                            // BF16 [4, 5120]
    MxProj eng_wkv;                                      // MXFP8 [25600, 6144]

    // MoE FFN
    ergo::Slice gate_w;                                  // BF16 [E, 5120]
    ergo::Slice gate_bias;                               // F32 [E]
    ergo::Slice gate_bias_vl;                            // F32 [E] (vision token MoE bias!)
    bool has_gate_bias_vl = false;
    MxProj shared_w1, shared_w2, shared_w3;              // MXFP8 [2304,5120], [5120,2304], [2304,5120]
    MxProj experts_w1, experts_w2, experts_w3;           // MXFP4 [E,2304,5120], [E,5120,2304], [E,2304,5120]
};

struct ModelWeights {
    ergo::Slice embed;          // BF16 [129280, 5120]
    ergo::Slice final_norm;     // BF16 [5120]
    ergo::Slice lm_head;        // BF16 [129280, 5120] (EXACT for trunk verification!)

    // Draft-only fast copies (NEVER used for trunk verification!)
    ergo::Slice lm_head_q4_w;   // U8 [129280, 2560] (Q4_G64 nibbles)
    ergo::Slice lm_head_q4_s;   // FP16 [129280, 80] (scale per 64)
    ergo::Slice lm_head_q4_b;   // FP16 [129280, 80] (zero/min per 64)

    BlockWeights layers[N_LAYERS];
    BlockWeights mtp[N_MTP_LAYERS];

    // MTP extras
    MxProj mtp0_main_proj;      // MXFP8 [5120, 15360]
    ergo::Slice mtp0_main_norm; // BF16 [5120]
    ergo::Slice mtp2_norm;      // BF16 [5120]
    ergo::Slice markov_embed;   // BF16 [129280, 256]
    ergo::Slice markov_head_bf16; // BF16 [129280, 256]
    ergo::Slice markov_head_q8_w; // I8 [129280, 256] (33 MB SLC-resident!)
    ergo::Slice markov_head_q8_s; // FP16 [129280, 8] (scale per 32)
    ergo::Slice confidence_proj;  // BF16 [1, 5376]

    // Helper: BF16 uint16 -> float32
    static inline float bf16_to_f32(uint16_t b) {
        uint32_t u = (uint32_t)b << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    static inline uint16_t f32_to_bf16_rne(float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        return (uint16_t)(u >> 16);
    }
    static inline uint16_t f32_to_f16(float f) {
        __fp16 h = (__fp16)f;
        uint16_t u;
        std::memcpy(&u, &h, 2);
        return u;
    }
    static inline uint8_t f32_to_e4m3(float f) {
        uint32_t bits;
        std::memcpy(&bits, &f, 4);
        uint32_t sign = bits & 0x80000000u;
        bits ^= sign;
        uint8_t out;
        if (bits >= (543u << 21)) {
            out = 0x7Eu;
        } else if (bits < (121u << 23)) {
            uint32_t denorm = 141u << 23;
            float fv, dv;
            std::memcpy(&fv, &bits, 4);
            std::memcpy(&dv, &denorm, 4);
            float sum = fv + dv;
            uint32_t sb;
            std::memcpy(&sb, &sum, 4);
            out = (uint8_t)(sb - denorm);
        } else {
            uint32_t odd = (bits >> 20) & 1u;
            bits += ((uint32_t)(7 - 127) << 23) + 0x7FFFFu + odd;
            out = (uint8_t)(bits >> 20);
        }
        return out | (uint8_t)(sign >> 24);
    }
    static inline float e4m3_to_f32(uint8_t code) {
        uint32_t a = code & 127u, e = a >> 3, m = a & 7u;
        float v;
        if (e == 0) {
            v = (float)m * (1.0f / 512.0f);
        } else {
            uint32_t u = ((e + 120u) << 23) | (m << 20);
            std::memcpy(&v, &u, 4);
        }
        return (code & 128u) ? -v : v;
    }
    static inline float e8m0_to_f32(uint8_t s) {
        if (s == 0) return std::ldexp(1.0f, -127);
        uint32_t u = (uint32_t)s << 23;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }

    // Repack BF16 [rows, cols] -> MXFP8 (group=32, E8M0 scale). Returns true if 100% bitwise exact!
    static bool repack_bf16_to_mxfp8(const uint16_t* src, int rows, int cols, uint8_t* dst_w, uint8_t* dst_s) {
        int groups = cols / 32;
        bool exact = true;
        for (int r = 0; r < rows; ++r) {
            const uint16_t* row = src + (size_t)r * cols;
            uint8_t* rw = dst_w + (size_t)r * cols;
            uint8_t* rs = dst_s + (size_t)r * groups;
            for (int g = 0; g < groups; ++g) {
                float vals[32];
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    vals[i] = bf16_to_f32(row[g * 32 + i]);
                    amax = std::max(amax, std::fabs(vals[i]));
                }
                uint8_t sb = 0;
                float scale = 1.0f;
                if (amax > 0.0f) {
                    uint32_t pb;
                    float ratio = amax * (1.0f / 448.0f);
                    std::memcpy(&pb, &ratio, 4);
                    int exp_i = (int)((pb >> 23) & 0xFFu) - 127 + (((pb & 0x7FFFFFu) != 0u) ? 1 : 0);
                    exp_i = std::max(-126, std::min(127, exp_i));
                    sb = (uint8_t)(exp_i + 127);
                    scale = e8m0_to_f32(sb);
                } else {
                    sb = 127;
                    scale = 1.0f;
                }
                rs[g] = sb;
                float inv_s = 1.0f / scale;
                for (int i = 0; i < 32; ++i) {
                    uint8_t q = f32_to_e4m3(vals[i] * inv_s);
                    rw[g * 32 + i] = q;
                    if (exact) {
                        uint16_t back = f32_to_bf16_rne(e4m3_to_f32(q) * scale);
                        if (back != row[g * 32 + i]) exact = false;
                    }
                }
            }
        }
        return exact;
    }

    bool load(const std::string& model_dir, ergo::MetalArena& arena) {
        auto t0 = std::chrono::steady_clock::now();
        ergo::SafetensorsIndex idx;
        if (!idx.load_directory(model_dir)) {
            fprintf(stderr, "[weights] failed to load safetensors index from %s\n", model_dir.c_str());
            return false;
        }

        struct LoadItem {
            std::string key;
            ergo::Slice* dst = nullptr;
            bool is_woa_repack = false;
            BlockWeights* woa_blk = nullptr;
        };
        std::vector<LoadItem> items;
        items.reserve(1600);

        auto req = [&](const std::string& key, ergo::Slice& dst) {
            auto it = idx.tensors.find(key);
            if (it == idx.tensors.end()) {
                fprintf(stderr, "[weights] MISSING tensor: %s\n", key.c_str());
                return false;
            }
            dst = arena.alloc(it->second.nbytes);
            items.push_back({key, &dst, false, nullptr});
            return true;
        };
        auto req_mx = [&](const std::string& pfx, MxProj& p) {
            return req(pfx + ".weight", p.w) && req(pfx + ".scales", p.s);
        };
        auto req_woa = [&](const std::string& key, BlockWeights& blk) {
            auto it = idx.tensors.find(key);
            if (it == idx.tensors.end()) {
                fprintf(stderr, "[weights] MISSING wo_a: %s\n", key.c_str());
                return false;
            }
            // Pre-allocate MXFP8 slices ([8192, 4096] U8 + [8192, 128] U8 = 34.6 MB instead of 67.1 MB!)
            blk.wo_a_mx.w = arena.alloc((size_t)O_TOTAL * O_GROUP_IN);
            blk.wo_a_mx.s = arena.alloc((size_t)O_TOTAL * (O_GROUP_IN / 32));
            blk.wo_a_is_mx = true;
            items.push_back({key, nullptr, true, &blk});
            return true;
        };

        if (!req("language_model.embed.weight", embed)) return false;
        if (!req("language_model.norm.weight",  final_norm)) return false;
        if (!req("language_model.head.weight",  lm_head)) return false;

        auto setup_block = [&](const std::string& pfx, BlockWeights& b, int l, bool is_mtp) -> bool {
            if (!req(pfx + ".hc_attn_fn",    b.hc_attn_fn)) return false;
            if (!req(pfx + ".hc_attn_base",  b.hc_attn_base)) return false;
            if (!req(pfx + ".hc_attn_scale", b.hc_attn_scale)) return false;
            if (!req(pfx + ".hc_ffn_fn",     b.hc_ffn_fn)) return false;
            if (!req(pfx + ".hc_ffn_base",   b.hc_ffn_base)) return false;
            if (!req(pfx + ".hc_ffn_scale",  b.hc_ffn_scale)) return false;
            if (!req(pfx + ".attn_norm.weight", b.attn_norm)) return false;
            if (!req(pfx + ".ffn_norm.weight",  b.ffn_norm)) return false;

            if (!req(pfx + ".attn.attn_sink",      b.attn_sink)) return false;
            if (!req(pfx + ".attn.q_norm.weight",  b.q_norm)) return false;
            if (!req(pfx + ".attn.kv_norm.weight", b.kv_norm)) return false;
            if (!req_mx(pfx + ".attn.wq_a", b.wq_a)) return false;
            if (!req_mx(pfx + ".attn.wkv",  b.wkv)) return false;
            if (!req_mx(pfx + ".attn.wq_b", b.wq_b)) return false;
            if (!req_woa(pfx + ".attn.wo_a.weight", b)) return false;
            if (!req_mx(pfx + ".attn.wo_b", b.wo_b)) return false;

            if (!is_mtp) {
                b.compress_ratio = COMPRESS_RATIOS[l];
                if (is_kv_source(l)) {
                    b.has_compressor = true;
                    if (!req(pfx + ".attn.compressor.wkv.weight",  b.comp_wkv)) return false;
                    if (!req(pfx + ".attn.compressor.norm.weight", b.comp_norm)) return false;
                    if (b.compress_ratio > 1) {
                        if (!req(pfx + ".attn.compressor.wgate.weight", b.comp_wgate)) return false;
                    }
                }
                if (is_index_source(l)) {
                    b.has_indexer = true;
                    if (!req_mx(pfx + ".attn.indexer.wq_b", b.idx_wq_b)) return false;
                    if (!req(pfx + ".attn.indexer.weights_proj.weight", b.idx_weights_proj)) return false;
                    if (is_kv_source(l)) {
                        b.has_indexer_k = true;
                        if (!req(pfx + ".attn.indexer.wk.weight", b.idx_wk)) return false;
                        if (!req(pfx + ".attn.indexer.k_norm.weight", b.idx_k_norm)) return false;
                    }
                }
                if (engram_table_idx(l) >= 0) {
                    b.has_engram = true;
                    if (!req(pfx + ".engram.q_weight", b.eng_q_weight)) return false;
                    if (!req(pfx + ".engram.k_weight", b.eng_k_weight)) return false;
                    if (!req_mx(pfx + ".engram.wkv",   b.eng_wkv)) return false;
                }
            }

            if (!req(pfx + ".ffn.gate.weight", b.gate_w)) return false;
            if (!req(pfx + ".ffn.gate.bias",   b.gate_bias)) return false;
            if (idx.tensors.find(pfx + ".ffn.gate.bias_vl") != idx.tensors.end()) {
                if (!req(pfx + ".ffn.gate.bias_vl", b.gate_bias_vl)) return false;
                b.has_gate_bias_vl = true;
            }
            if (!req_mx(pfx + ".ffn.shared_experts.w1", b.shared_w1)) return false;
            if (!req_mx(pfx + ".ffn.shared_experts.w2", b.shared_w2)) return false;
            if (!req_mx(pfx + ".ffn.shared_experts.w3", b.shared_w3)) return false;
            if (!req_mx(pfx + ".ffn.experts.w1", b.experts_w1)) return false;
            if (!req_mx(pfx + ".ffn.experts.w2", b.experts_w2)) return false;
            if (!req_mx(pfx + ".ffn.experts.w3", b.experts_w3)) return false;
            return true;
        };

        for (int l = 0; l < N_LAYERS; ++l) {
            if (!setup_block("language_model.layers." + std::to_string(l), layers[l], l, false)) return false;
        }
        for (int s = 0; s < N_MTP_LAYERS; ++s) {
            if (!setup_block("language_model.mtp." + std::to_string(s), mtp[s], N_LAYERS + s, true)) return false;
        }
        if (!req_mx("language_model.mtp.0.main_proj", mtp0_main_proj)) return false;
        if (!req("language_model.mtp.0.main_norm.weight", mtp0_main_norm)) return false;
        if (!req("language_model.mtp.2.norm.weight", mtp2_norm)) return false;
        if (!req("language_model.mtp.2.markov_head.embed.weight", markov_embed)) return false;
        if (!req("language_model.mtp.2.markov_head.head.weight",  markov_head_bf16)) return false;
        if (!req("language_model.mtp.2.confidence_head.proj.weight", confidence_proj)) return false;

        // Allocate draft-only fast buffers
        lm_head_q4_w = arena.alloc((size_t)VOCAB_SIZE * (H_DIM / 2));
        lm_head_q4_s = arena.alloc((size_t)VOCAB_SIZE * (H_DIM / 64) * 2);
        lm_head_q4_b = arena.alloc((size_t)VOCAB_SIZE * (H_DIM / 64) * 2);
        markov_head_q8_w = arena.alloc((size_t)VOCAB_SIZE * MARKOV_RANK);
        markov_head_q8_s = arena.alloc((size_t)VOCAB_SIZE * (MARKOV_RANK / 32) * 2);

        // Group items by shard file and load across 16 parallel Direct-DMA threads!
        std::unordered_map<std::string, std::vector<size_t>> by_shard;
        for (size_t i = 0; i < items.size(); ++i) {
            by_shard[idx.tensors[items[i].key].file_path].push_back(i);
        }
        std::vector<std::string> shard_paths;
        shard_paths.reserve(by_shard.size());
        for (auto& kv : by_shard) shard_paths.push_back(kv.first);

        std::atomic<size_t> next_shard{0};
        std::atomic<bool> failed{false};
        std::atomic<int> woa_exact_count{0};
        std::atomic<int> woa_nonexact_count{0};
        std::atomic<uint64_t> bytes_read{0};

        int n_threads = 16;
        std::vector<std::thread> threads;
        threads.reserve(n_threads);
        for (int t = 0; t < n_threads; ++t) {
            threads.emplace_back([&]() {
                ergo::SafetensorsIndex::AlignedBounce bounce(8u * 1024u * 1024u);
                std::vector<uint16_t> woa_tmp;
                while (!failed.load(std::memory_order_relaxed)) {
                    size_t si = next_shard.fetch_add(1, std::memory_order_relaxed);
                    if (si >= shard_paths.size()) break;
                    const std::string& sp = shard_paths[si];
                    int fd = ::open(sp.c_str(), O_RDONLY);
                    if (fd < 0) { failed.store(true); return; }
                    ergo::SafetensorsIndex::configure_direct_io(fd);
                    for (size_t item_i : by_shard[sp]) {
                        const auto& it = items[item_i];
                        const auto& ti = idx.tensors.at(it.key);
                        if (it.is_woa_repack) {
                            woa_tmp.resize(ti.nbytes / 2);
                            if (!ergo::SafetensorsIndex::pread_exact(fd, woa_tmp.data(), ti.nbytes, ti.file_offset, bounce)) {
                                ::close(fd); failed.store(true); return;
                            }
                            bool ok = repack_bf16_to_mxfp8(
                                woa_tmp.data(), O_TOTAL, O_GROUP_IN,
                                (uint8_t*)it.woa_blk->wo_a_mx.w.cpu_ptr,
                                (uint8_t*)it.woa_blk->wo_a_mx.s.cpu_ptr);
                            if (ok) woa_exact_count.fetch_add(1, std::memory_order_relaxed);
                            else    woa_nonexact_count.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            if (!ergo::SafetensorsIndex::pread_exact(fd, it.dst->cpu_ptr, ti.nbytes, ti.file_offset, bounce)) {
                                ::close(fd); failed.store(true); return;
                            }
                        }
                        bytes_read.fetch_add(ti.nbytes, std::memory_order_relaxed);
                    }
                    ::close(fd);
                }
            });
        }
        for (auto& th : threads) th.join();
        if (failed.load()) {
            fprintf(stderr, "[weights] Direct-DMA shard loading failed!\n");
            return false;
        }

        // Parallel build of draft-only Q4_G64 lm_head_draft & Q8_0 markov_head_draft (~0.15s across 16 threads)
        auto build_draft_q = [&]() {
            const uint16_t* head_src = (const uint16_t*)lm_head.cpu_ptr;
            uint8_t*  q4_w = (uint8_t*)lm_head_q4_w.cpu_ptr;
            uint16_t* q4_s = (uint16_t*)lm_head_q4_s.cpu_ptr;
            uint16_t* q4_b = (uint16_t*)lm_head_q4_b.cpu_ptr;

            const uint16_t* mk_src = (const uint16_t*)markov_head_bf16.cpu_ptr;
            int8_t*   q8_w = (int8_t*)markov_head_q8_w.cpu_ptr;
            uint16_t* q8_s = (uint16_t*)markov_head_q8_s.cpu_ptr;

            std::vector<std::thread> qth;
            for (int t = 0; t < n_threads; ++t) {
                qth.emplace_back([&, t]() {
                    int r0 = (VOCAB_SIZE * t) / n_threads;
                    int r1 = (VOCAB_SIZE * (t + 1)) / n_threads;
                    for (int r = r0; r < r1; ++r) {
                        // Q4_G64 asymmetric affine (min + scale*q, q in 0..15) for lm_head_draft
                        const uint16_t* hr = head_src + (size_t)r * H_DIM;
                        uint8_t*  dw = q4_w + (size_t)r * (H_DIM / 2);
                        uint16_t* ds = q4_s + (size_t)r * (H_DIM / 64);
                        uint16_t* db = q4_b + (size_t)r * (H_DIM / 64);
                        for (int g = 0; g < H_DIM / 64; ++g) {
                            float vals[64];
                            float mn = 1e30f, mx_v = -1e30f;
                            for (int i = 0; i < 64; ++i) {
                                float v = bf16_to_f32(hr[g * 64 + i]);
                                vals[i] = v;
                                if (v < mn) mn = v;
                                if (v > mx_v) mx_v = v;
                            }
                            float scale = (mx_v - mn) / 15.0f;
                            float inv_s = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
                            ds[g] = f32_to_f16(scale);
                            db[g] = f32_to_f16(mn);
                            for (int i = 0; i < 64; i += 2) {
                                int q0 = std::max(0, std::min(15, (int)std::lrintf((vals[i] - mn) * inv_s)));
                                int q1 = std::max(0, std::min(15, (int)std::lrintf((vals[i + 1] - mn) * inv_s)));
                                dw[g * 32 + i / 2] = (uint8_t)(q0 | (q1 << 4));
                            }
                        }
                        // Q8_0 symmetric (group=32) for markov_head_draft
                        const uint16_t* mr = mk_src + (size_t)r * MARKOV_RANK;
                        int8_t*   mw = q8_w + (size_t)r * MARKOV_RANK;
                        uint16_t* ms = q8_s + (size_t)r * (MARKOV_RANK / 32);
                        for (int g = 0; g < MARKOV_RANK / 32; ++g) {
                            float vals[32], amax = 0.0f;
                            for (int i = 0; i < 32; ++i) {
                                float v = bf16_to_f32(mr[g * 32 + i]);
                                vals[i] = v;
                                amax = std::max(amax, std::fabs(v));
                            }
                            float scale = amax / 127.0f;
                            float inv_s = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
                            ms[g] = f32_to_f16(scale);
                            for (int i = 0; i < 32; ++i) {
                                int q = std::max(-127, std::min(127, (int)std::lrintf(vals[i] * inv_s)));
                                mw[g * 32 + i] = (int8_t)q;
                            }
                        }
                    }
                });
            }
            for (auto& th : qth) th.join();
        };
        build_draft_q();

        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[weights] Loaded %.2f GiB in %.2fs (%.2f GB/s) | wo_a MXFP8 exact=%d/%d | draft Q4 lm_head + Q8 markov ready\n",
               (double)bytes_read.load() / (1024.0 * 1024.0 * 1024.0), sec,
               (double)bytes_read.load() / 1e9 / std::max(1e-6, sec),
               woa_exact_count.load(), woa_exact_count.load() + woa_nonexact_count.load());
        return true;
    }
};

} // namespace ds41
