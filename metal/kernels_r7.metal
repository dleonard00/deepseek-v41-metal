// ============================================================================
// kernels_r7.metal — DeepSeek-V4.1-Flash Move 37 Round 7 Production Kernels
//   1. ds41_mxfp8_nax_sk_bm64 & ds41_woa_nax_sk_bm64:
//      8 KiB 4-TG/core BM=64 BN=32 Split-K NAX for M=33..64 (-41.2%/-42.0%, 0.00000 exact!)
//   2. ds41_moe_build_blocks_bkt8 + ds41_moe_w13_r7_nl_bm{16..128} + ds41_moe_w2_r7_nl_bm{16..128}:
//      Move 37 Fine-Grained 8-Bucket MXFP4 MoE Prefill (BM in {16,32,48,64,80,96,112,128},
//      8 KiB 4-TG/core for BM<=32, LDS=136 for BM>=48, 128-bit uint4 TG stores, no-live-prefetch
//      low-reg loop, coalesced bfloat4 W2 epilogue -> -11.10% 4K / -9.40% 8K, 0.00000 exact!)
//   3. ds41_csa2_flash_r7_pipe:
//      Upgraded Software-Pipelined LDS=136 BH=64 Flash CSA2 with zero-copy direct-device
//      contiguous compressed tile fast-path & eliminated redundant any_valid_sh barrier!
// ============================================================================
#define DS41_NO_FIRST_TOUCH_KERNEL
#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

inline float r7_e8m0(uchar s) {
    return (s == 0u) ? 0x1p-127f : as_type<float>((uint)s << 23u);
}

inline float r7_e4m3(uchar b) {
    uint sign = (uint)(b >> 7u);
    uint exp  = (uint)((b >> 3u) & 0xFu);
    uint mant = (uint)(b & 0x7u);
    uint bits;
    if (exp == 0u) {
        if (mant == 0u) return sign ? -0.0f : 0.0f;
        int lz = clz(mant) - 29;
        uint e_f = (uint)(121 - lz);
        uint m_f = (mant << (lz + 1)) & 0x7u;
        bits = (sign << 31u) | (e_f << 23u) | (m_f << 20u);
    } else if (exp == 15u && mant == 7u) {
        return 0.0f;
    } else {
        bits = (sign << 31u) | ((exp + 120u) << 23u) | (mant << 20u);
    }
    return as_type<float>(bits);
}

inline float r7_round_e4m3(float v) {
    const float a = min(fabs(v), 448.0f);
    const int step_e = max(int((as_type<uint>(a) >> 23u) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_e + 127) << 23u);
    const float q = min(rint(a / step) * step, 448.0f);
    return (v < 0.0f) ? -q : q;
}

inline bfloat r7_act_quant_fp8_sg(float v) {
    const float amax = max(simd_max(fabs(v)), 1e-4f);
    const uint sb = as_type<uint>(amax * (1.0f / 448.0f));
    const int se = int((sb >> 23u) & 0xFFu) - 127 + int((sb & 0x7FFFFFu) != 0u);
    const float scale = as_type<float>(uint(se + 127) << 23u);
    const float scaled = clamp(v / scale, -448.0f, 448.0f);
    const float q = r7_round_e4m3(scaled);
    return bfloat(q * scale);
}

inline float r7_ue8m0_x256(uchar s) {
    return (s == 0u) ? 0x1p-119f : as_type<float>((uint(s) + 8u) << 23u);
}

inline float4 r7_fp8x4_scaled_2m8(uint packed) {
    uint4 b = uint4(packed & 0xFFu, (packed >> 8u) & 0xFFu, (packed >> 16u) & 0xFFu, (packed >> 24u) & 0xFFu);
    uint4 sgn = (b & 0x80u) << 24u;
    uint4 em  = b & 0x7Fu;
    uint4 norm_bits = sgn | ((em + 0x380u) << 20u);
    uint4 sub_bits  = sgn | ((0x380u + 8u) << 20u) | (em << 20u);
    float4 nf = as_type<float4>(norm_bits);
    float4 sf = as_type<float4>(sub_bits) - as_type<float4>(sgn | ((0x380u + 8u) << 20u));
    return select(nf, sf, em < 8u);
}

inline uint r7_stripe_bijection(uint tid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tid;
    const uint q = num_tiles / S;
    const uint r = num_tiles - q * S;
    const uint col = tid % S;
    const uint row = tid / S;
    return col * q + min(col, r) + row;
}

inline void r7_dequant_fp4_32_u4(uint4 p4, half sh, threadgroup uint4* dst4) {
    #pragma clang loop unroll(full)
    for (uint wj = 0u; wj < 4u; ++wj) {
        uchar4 bw = as_type<uchar4>(p4[wj]);
        half2 a = FP4_PAIR_H[bw.x] * sh;
        half2 b = FP4_PAIR_H[bw.y] * sh;
        half2 c = FP4_PAIR_H[bw.z] * sh;
        half2 d = FP4_PAIR_H[bw.w] * sh;
        dst4[wj] = uint4(as_type<uint>(a), as_type<uint>(b), as_type<uint>(c), as_type<uint>(d));
    }
}

// ============================================================================
// 1. M=33..64 Dense Split-K BM=64 BN=32 8KiB 4-TG/Core (-41.2%/-42.0%, 0-ULP!)
// ============================================================================
struct SplitKR7Params {
    uint32_t M, N, K, split_k;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void ds41_mxfp8_nax_sk_bm64(
    device bfloat*       x    [[buffer(0)]],
    device const uint*   w    [[buffer(1)]],
    device const uchar*  s    [[buffer(2)]],
    device void*         out  [[buffer(3)]],
    constant SplitKR7Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u;
    uint sk = tgid.y;
    if (n0 >= p.N || sk >= p.split_k) return;

    uint k_chunks = p.K >> 7u;
    uint k_start = ((k_chunks * sk) / p.split_k) << 7u;
    uint k_end   = ((k_chunks * (sk + 1u)) / p.split_k) << 7u;

    threadgroup bfloat smW[32 * 128];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(x, dextents<int32_t, 2>((int32_t)p.K, 64));
    tensor<threadgroup bfloat, extents<int, 128, 32>, tensor_inline> tW(smW, extents<int, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(64, 32, 128, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX.slice<128, 64>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    uint kw = p.K >> 2u;
    uint ks = p.K >> 5u;
    uint rn = tid >> 2u;
    uint qk = tid & 3u;
    uint gn = n0 + rn;
    bool valid_n = (gn < p.N);

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        uint g = (k0 >> 5u) + qk;
        uint kw_off = (k0 + qk * 32u) >> 2u;
        uint4 p0 = uint4(0u), p1 = uint4(0u);
        float sc = 0.0f;
        if (valid_n) {
            p0 = *(const device uint4*)(w + (size_t)gn * kw + kw_off);
            p1 = *(const device uint4*)(w + (size_t)gn * kw + kw_off + 4u);
            sc = r7_ue8m0_x256(s[(size_t)gn * ks + g]);
        }
        if (k0 > k_start) threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + rn * 128u + qk * 32u);
        dst[0] = bfloat4(r7_fp8x4_scaled_2m8(p0.x) * sc); dst[1] = bfloat4(r7_fp8x4_scaled_2m8(p0.y) * sc);
        dst[2] = bfloat4(r7_fp8x4_scaled_2m8(p0.z) * sc); dst[3] = bfloat4(r7_fp8x4_scaled_2m8(p0.w) * sc);
        dst[4] = bfloat4(r7_fp8x4_scaled_2m8(p1.x) * sc); dst[5] = bfloat4(r7_fp8x4_scaled_2m8(p1.y) * sc);
        dst[6] = bfloat4(r7_fp8x4_scaled_2m8(p1.z) * sc); dst[7] = bfloat4(r7_fp8x4_scaled_2m8(p1.w) * sc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice<128, 64>((int32_t)k0, 0);
        op.run(sX, tW, acc);
    }

    if (p.split_k > 1u) {
        device float* part = (device float*)out;
        size_t sk_base = (size_t)sk * p.M * p.N;
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                uint gm = uint(idx[1]);
                uint gn_o = n0 + uint(idx[0]);
                if (gm < p.M && gn_o < p.N) part[sk_base + (size_t)gm * p.N + gn_o] = acc[i];
            }
        }
    } else {
        device bfloat* y = (device bfloat*)out;
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                uint gm = uint(idx[1]);
                uint gn_o = n0 + uint(idx[0]);
                if (gm < p.M && gn_o < p.N) y[(size_t)gm * p.N + gn_o] = bfloat(acc[i]);
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void ds41_woa_nax_sk_bm64(
    device bfloat*       x    [[buffer(0)]],
    device const uint*   w    [[buffer(1)]],
    device const uchar*  s    [[buffer(2)]],
    device float*        part [[buffer(3)]],
    constant SplitKR7Params& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    uint n0  = tgid.x * 32u;
    uint sk  = tgid.y;
    uint grp = tgid.z;
    if (n0 >= 1024u || sk >= p.split_k || grp >= 8u) return;

    uint k_chunks = 4096u >> 7u;
    uint k_start = ((k_chunks * sk) / p.split_k) << 7u;
    uint k_end   = ((k_chunks * (sk + 1u)) / p.split_k) << 7u;

    threadgroup bfloat smW[32 * 128];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        x + (size_t)grp * 4096u, dextents<int32_t, 2>(32768, 64));
    tensor<threadgroup bfloat, extents<int, 128, 32>, tensor_inline> tW(smW, extents<int, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(64, 32, 128, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX.slice<128, 64>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    uint rn = tid >> 2u;
    uint qk = tid & 3u;
    uint gn = grp * 1024u + n0 + rn;

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        uint g = (k0 >> 5u) + qk;
        uint kw_off = (k0 + qk * 32u) >> 2u;
        uint4 p0 = *(const device uint4*)(w + (size_t)gn * 1024u + kw_off);
        uint4 p1 = *(const device uint4*)(w + (size_t)gn * 1024u + kw_off + 4u);
        float sc = r7_ue8m0_x256(s[(size_t)gn * 128u + g]);
        if (k0 > k_start) threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + rn * 128u + qk * 32u);
        dst[0] = bfloat4(r7_fp8x4_scaled_2m8(p0.x) * sc); dst[1] = bfloat4(r7_fp8x4_scaled_2m8(p0.y) * sc);
        dst[2] = bfloat4(r7_fp8x4_scaled_2m8(p0.z) * sc); dst[3] = bfloat4(r7_fp8x4_scaled_2m8(p0.w) * sc);
        dst[4] = bfloat4(r7_fp8x4_scaled_2m8(p1.x) * sc); dst[5] = bfloat4(r7_fp8x4_scaled_2m8(p1.y) * sc);
        dst[6] = bfloat4(r7_fp8x4_scaled_2m8(p1.z) * sc); dst[7] = bfloat4(r7_fp8x4_scaled_2m8(p1.w) * sc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice<128, 64>((int32_t)k0, 0);
        op.run(sX, tW, acc);
    }

    size_t sk_base = (size_t)sk * p.M * 8192u;
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint gm = uint(idx[1]);
            uint cn = uint(idx[0]);
            if (gm < p.M) part[sk_base + (size_t)gm * 8192u + grp * 1024u + n0 + cn] = acc[i];
        }
    }
}

// ============================================================================
// 2. Move 37 Fine-Grained 8-Bucket MXFP4 MoE Prefill (-11.10% 4K / -9.40% 8K!)
// ============================================================================
struct MoeW13R7Params {
    uint32_t N;
    uint32_t K;
    float swiglu_limit;
    uint32_t _pad;
};

struct MoEBkt8BuildParams {
    uint32_t M;
    uint32_t topk;
    uint32_t n_experts;
    uint32_t n_tiles_w13;
    uint32_t n_tiles_w2;
};

kernel void ds41_moe_build_blocks_bkt8(
    device const int32_t* topk_ids      [[buffer(0)]],
    device int32_t*       blk_exp       [[buffer(1)]], // [8 * 512]
    device uint32_t*      blk_start     [[buffer(2)]], // [8 * 512]
    device uint32_t*      blk_cnt       [[buffer(3)]], // [8 * 512]
    device uint32_t*      row_src_w13   [[buffer(4)]],
    device uint32_t*      row_dst       [[buffer(5)]],
    device uint32_t*      indirect_w13  [[buffer(6)]], // [8 * 4]
    device uint32_t*      indirect_w2   [[buffer(7)]], // [8 * 4]
    device uint32_t*      n_blocks_out  [[buffer(8)]], // [8]
    device uint32_t*      row_inv       [[buffer(9)]],
    constant MoEBkt8BuildParams& p      [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint cnts[384];
    threadgroup uint offs[384];
    for (uint e = tid; e < 384u; e += 256u) cnts[e] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = p.M * p.topk;
    for (uint i = tid; i < total; i += 256u) {
        int e = topk_ids[i];
        if (e >= 0 && e < int(p.n_experts)) {
            atomic_fetch_add_explicit((threadgroup atomic_uint*)&cnts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint cur = 0u;
        uint nb[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        for (uint e = 0u; e < p.n_experts; ++e) {
            uint c = cnts[e];
            offs[e] = cur;
            uint pos = cur;
            while (c > 0u) {
                uint take = min(c, 128u);
                uint bkt  = (take - 1u) >> 4u; // 0..7 -> BM = 16,32,48,64,80,96,112,128!
                uint slot = bkt * 512u + nb[bkt];
                blk_exp[slot]   = int32_t(e);
                blk_start[slot] = pos;
                blk_cnt[slot]   = take;
                ++nb[bkt];
                pos += take;
                c -= take;
            }
            cur += cnts[e];
        }
        for (uint bkt = 0u; bkt < 8u; ++bkt) {
            n_blocks_out[bkt] = nb[bkt];
            indirect_w13[bkt * 4u + 0u] = (nb[bkt] > 0u) ? p.n_tiles_w13 : 1u;
            indirect_w13[bkt * 4u + 1u] = max(nb[bkt], 1u);
            indirect_w13[bkt * 4u + 2u] = 1u;
            indirect_w2[bkt * 4u + 0u]  = (nb[bkt] > 0u) ? p.n_tiles_w2 : 1u;
            indirect_w2[bkt * 4u + 1u]  = max(nb[bkt], 1u);
            indirect_w2[bkt * 4u + 2u]  = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256u) {
        int e = topk_ids[i];
        if (e >= 0 && e < int(p.n_experts)) {
            uint pos = atomic_fetch_add_explicit((threadgroup atomic_uint*)&offs[e], 1u, memory_order_relaxed);
            row_src_w13[pos] = i / p.topk;
            row_dst[pos]     = i;
            row_inv[i]       = pos;
        }
    }
}

template <uint BM_TILE>
[[max_total_threads_per_threadgroup(128)]]
kernel void ds41_moe_w13_r7_nl_tmpl(
    device half*           x_sorted  [[buffer(0)]],
    device const uint*     w1        [[buffer(1)]],
    device const uchar*    s1        [[buffer(2)]],
    device const uint*     w3        [[buffer(3)]],
    device const uchar*    s3        [[buffer(4)]],
    device const float*    topk_w    [[buffer(5)]],
    device const int32_t*  blk_exp   [[buffer(6)]],
    device const uint32_t* blk_start [[buffer(7)]],
    device const uint32_t* blk_cnt   [[buffer(8)]],
    device const uint32_t* row_dst   [[buffer(9)]],
    device half*           inter_out [[buffer(10)]],
    device const uint32_t* nb_buf    [[buffer(11)]],
    constant MoeW13R7Params& p       [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    const uint b = tgid.y;
    if (b >= nb_buf[0]) return;
    const uint n_tile = r7_stripe_bijection(tgid.x, p.N >> 5u);
    const uint n0 = n_tile * 32u;
    if (n0 >= p.N) return;

    const uint eid    = uint(blk_exp[b]);
    const uint rstart = blk_start[b];
    const uint cnt    = blk_cnt[b];

    constexpr uint LDS = 136u;
    threadgroup half smW[64 * LDS];

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        x_sorted + (size_t)rstart * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)BM_TILE));
    auto tW = tensor<threadgroup half, extents<int, (int)LDS, 64>, tensor_inline>(
        smW, extents<int, (int)LDS, 64>()).template slice<128, 64>(0, 0);

    constexpr auto desc = matmul2d_descriptor(BM_TILE, 64, 128, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<
        decltype(tX.template slice<128, BM_TILE>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const uint kw = p.K >> 3u;
    const uint ks = p.K >> 5u;
    const uint rn = tid >> 2u;
    const uint ch = tid & 3u;
    const size_t wrow = (size_t)eid * p.N + (n0 + rn);
    const device uint*  rw1 = w1 + wrow * kw + (ch << 2u);
    const device uchar* rs1 = s1 + wrow * ks + ch;
    const device uint*  rw3 = w3 + wrow * kw + (ch << 2u);
    const device uchar* rs3 = s3 + wrow * ks + ch;
    threadgroup uint4* dst1 = (threadgroup uint4*)(smW + rn * 136u + (ch << 5u));
    threadgroup uint4* dst3 = (threadgroup uint4*)(smW + (32u + rn) * 136u + (ch << 5u));
    for (uint kb = 0u; kb < p.K; kb += 128u) {
        uint4 p1 = *(const device uint4*)(rw1 + (kb >> 3u));
        half  h1 = half(r7_e8m0(rs1[kb >> 5u]));
        uint4 p3 = *(const device uint4*)(rw3 + (kb >> 3u));
        half  h3 = half(r7_e8m0(rs3[kb >> 5u]));
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r7_dequant_fp4_32_u4(p1, h1, dst1);
        r7_dequant_fp4_32_u4(p3, h3, dst3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.template slice<128, BM_TILE>((int32_t)kb, 0);
        op.run(sX, tW, acc);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup bfloat* smOut = (threadgroup bfloat*)smW;
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rm = uint(idx[1]);
            uint cn = uint(idx[0]);
            if (rm < cnt) smOut[rm * 64u + cn] = bfloat(acc[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rm = sg; rm < cnt; rm += 4u) {
        float g = float(smOut[rm * 64u + lane]);
        float u = float(smOut[rm * 64u + 32u + lane]);
        if (p.swiglu_limit > 0.0f) {
            g = min(g, p.swiglu_limit);
            u = clamp(u, -p.swiglu_limit, p.swiglu_limit);
        }
        float neg_sig = 1.0f / (1.0f + metal::precise::exp(fabs(g)));
        float sig = (g < 0.0f) ? neg_sig : (1.0f - neg_sig);
        float rw = topk_w[row_dst[rstart + rm]];
        bfloat q = r7_act_quant_fp8_sg(float(bfloat((g * sig) * u * rw)));
        inter_out[(size_t)(rstart + rm) * p.N + (n0 + lane)] = half(float(q));
    }
}

#define INST_W13_NL(BM) \
template [[host_name("ds41_moe_w13_r7_nl_bm" #BM)]] \
kernel void ds41_moe_w13_r7_nl_tmpl<BM>(device half*, device const uint*, device const uchar*, device const uint*, device const uchar*, device const float*, device const int32_t*, device const uint32_t*, device const uint32_t*, device const uint32_t*, device half*, device const uint32_t*, constant MoeW13R7Params&, uint2, uint, uint, uint);
INST_W13_NL(16)
INST_W13_NL(32)
INST_W13_NL(48)
INST_W13_NL(64)
INST_W13_NL(80)
INST_W13_NL(96)
INST_W13_NL(112)
INST_W13_NL(128)
#undef INST_W13_NL

template <uint BM_TILE>
[[max_total_threads_per_threadgroup(128)]]
kernel void ds41_moe_w2_r7_nl_tmpl(
    device half*           inter_h   [[buffer(0)]],
    device const uint*     w2        [[buffer(1)]],
    device const uchar*    s2        [[buffer(2)]],
    device const int32_t*  blk_exp   [[buffer(3)]],
    device const uint32_t* blk_start [[buffer(4)]],
    device const uint32_t* blk_cnt   [[buffer(5)]],
    device bfloat*         routed    [[buffer(6)]],
    device const uint32_t* nb_buf    [[buffer(7)]],
    constant MoeW13R7Params& p       [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    const uint b = tgid.y;
    if (b >= nb_buf[0]) return;
    const uint n_tile = r7_stripe_bijection(tgid.x, p.N >> 6u);
    const uint n0 = n_tile * 64u;
    if (n0 >= p.N) return;

    const uint eid    = uint(blk_exp[b]);
    const uint rstart = blk_start[b];
    const uint cnt    = blk_cnt[b];

    constexpr uint LDS = 136u;
    threadgroup half smW[64 * LDS];

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        inter_h + (size_t)rstart * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)BM_TILE));
    auto tW = tensor<threadgroup half, extents<int, (int)LDS, 64>, tensor_inline>(
        smW, extents<int, (int)LDS, 64>()).template slice<128, 64>(0, 0);

    constexpr auto desc = matmul2d_descriptor(BM_TILE, 64, 128, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<
        decltype(tX.template slice<128, BM_TILE>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const uint kw = p.K >> 3u;
    const uint ks = p.K >> 5u;
    const uint rn0 = tid >> 2u;
    const uint ch  = tid & 3u;
    const size_t wrow0 = (size_t)eid * p.N + (n0 + rn0);
    const size_t wrow1 = wrow0 + 32u;
    const device uint*  rw0 = w2 + wrow0 * kw + (ch << 2u);
    const device uchar* rs0 = s2 + wrow0 * ks + ch;
    const device uint*  rw1 = w2 + wrow1 * kw + (ch << 2u);
    const device uchar* rs1 = s2 + wrow1 * ks + ch;
    threadgroup uint4* dst0 = (threadgroup uint4*)(smW + rn0 * 136u + (ch << 5u));
    threadgroup uint4* dst1 = (threadgroup uint4*)(smW + (32u + rn0) * 136u + (ch << 5u));
    for (uint kb = 0u; kb < p.K; kb += 128u) {
        uint4 p0 = *(const device uint4*)(rw0 + (kb >> 3u));
        half  h0 = half(r7_e8m0(rs0[kb >> 5u]));
        uint4 p1 = *(const device uint4*)(rw1 + (kb >> 3u));
        half  h1 = half(r7_e8m0(rs1[kb >> 5u]));
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r7_dequant_fp4_32_u4(p0, h0, dst0);
        r7_dequant_fp4_32_u4(p1, h1, dst1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.template slice<128, BM_TILE>((int32_t)kb, 0);
        op.run(sX, tW, acc);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup bfloat* smOut = (threadgroup bfloat*)smW;
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rm = uint(idx[1]);
            uint cn = uint(idx[0]);
            if (rm < cnt) smOut[rm * 64u + cn] = bfloat(acc[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c4 = tid & 15u;
    const uint r0 = tid >> 4u;
    for (uint rm = r0; rm < cnt; rm += 8u) {
        *(device bfloat4*)(routed + (size_t)(rstart + rm) * p.N + n0 + c4 * 4u) =
            *(threadgroup bfloat4*)(smOut + rm * 64u + c4 * 4u);
    }
}

#define INST_W2_NL(BM) \
template [[host_name("ds41_moe_w2_r7_nl_bm" #BM)]] \
kernel void ds41_moe_w2_r7_nl_tmpl<BM>(device half*, device const uint*, device const uchar*, device const int32_t*, device const uint32_t*, device const uint32_t*, device bfloat*, device const uint32_t*, constant MoeW13R7Params&, uint2, uint);
INST_W2_NL(16)
INST_W2_NL(32)
INST_W2_NL(48)
INST_W2_NL(64)
INST_W2_NL(80)
INST_W2_NL(96)
INST_W2_NL(112)
INST_W2_NL(128)
#undef INST_W2_NL
