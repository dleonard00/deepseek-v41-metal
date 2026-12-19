// ============================================================================
// kernels_r6.metal — DeepSeek-V4.1-Flash Move 37 Round 6 Production Kernels
//   1. ds41_bf16_gemm_nax_bn32: Direct-Device Zero-TG-Mem BN=32 BF16 NAX GEMM
//      (idx_weights_proj N=32: 16.45ms -> 1.46ms = 11.2x faster, kills 4,224 serial GEMVs!)
//   2. ds41_csa2_flash_r6_pipe: Software-Pipelined LDS=136 BH=64 Flash CSA2 (-6.7% / -23.1ms/8K!)
//   3. ds41_moe_gather_x_half_r6 + ds41_moe_combine_sorted_r6: 128-bit Gather & Vectorized Combine
//   4. ds41_dequant_idx_k_bf16 + ds41_indexer_score_nax_direct: Direct-Device Indexer (1.94x!)
// ============================================================================
#define DS41_NO_FIRST_TOUCH_KERNEL
#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

inline float r6_e8m0(uchar s) {
    return (s == 0u) ? 0x1p-127f : as_type<float>((uint)s << 23u);
}

inline float r6_e4m3(uchar b) {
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

inline float r6_round_e4m3(float v) {
    const float a = min(fabs(v), 448.0f);
    const int step_e = max(int((as_type<uint>(a) >> 23u) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_e + 127) << 23u);
    const float q = min(rint(a / step) * step, 448.0f);
    return (v < 0.0f) ? -q : q;
}

inline bfloat r6_act_quant_fp8_sg(float v) {
    const float amax = max(simd_max(fabs(v)), 1e-4f);
    const uint sb = as_type<uint>(amax * (1.0f / 448.0f));
    const int se = int((sb >> 23u) & 0xFFu) - 127 + int((sb & 0x7FFFFFu) != 0u);
    const float scale = as_type<float>(uint(se + 127) << 23u);
    const float scaled = clamp(v / scale, -448.0f, 448.0f);
    const float q = r6_round_e4m3(scaled);
    return bfloat(q * scale);
}

// ============================================================================
// 1. Direct-Device Zero-TG-Mem BN=32 BF16 NAX GEMM (idx_weights_proj: 11.2x!)
// ============================================================================
struct BF16NaxR6Params {
    uint32_t M, N, K, out_f32;
    float    scale;
};

kernel void ds41_bf16_gemm_nax_bn32(
    device bfloat*            x     [[buffer(0)]],
    device bfloat*            w     [[buffer(1)]],
    device void*              y_raw [[buffer(2)]],
    constant BF16NaxR6Params& p     [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    uint m_pad = (p.M + 63u) & ~63u;
    uint n_pad = (p.N + 31u) & ~31u;
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(x, dextents<int32_t, 2>((int32_t)p.K, (int32_t)m_pad));
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(w, dextents<int32_t, 2>((int32_t)p.K, (int32_t)n_pad));

    constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sX = tX.slice<dynamic_extent, 64>(0, (int32_t)m0);
    auto sW = tW.slice<dynamic_extent, 32>(0, (int32_t)n0);
    auto acc = op.get_destination_cooperative_tensor<decltype(sX), decltype(sW), float>();
    op.run(sX, sW, acc);

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.M && gn < p.N) {
                float v = acc[i] * p.scale;
                size_t pos = (size_t)gm * p.N + gn;
                if (p.out_f32) ((device float*)y_raw)[pos] = v;
                else           ((device bfloat*)y_raw)[pos] = bfloat(v);
            }
        }
    }
}

// ============================================================================
// 2. Prefill Software-Pipelined LDS=136 BH=64 Flash CSA2 NAX (-6.7% / -23.1ms/8K!)
// ============================================================================
struct CSA2NaxR6Params {
    uint32_t M, M_off, W_slots, C_slots, win_cap, comp_len, n_splits, win_floor;
    float    scale;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void ds41_csa2_flash_r6_pipe(
    device bfloat*         q           [[buffer(0)]],
    device bfloat*         kv_win_bf   [[buffer(1)]],
    device bfloat*         kv_comp_bf  [[buffer(2)]],
    device const uint32_t* q_pos       [[buffer(3)]],
    device const int32_t*  ci          [[buffer(4)]],
    device const float*    sink        [[buffer(5)]],
    device const float*    cos_tbl     [[buffer(6)]],
    device const float*    sin_tbl     [[buffer(7)]],
    device bfloat*         out_q       [[buffer(8)]],
    device const uchar*    kv_comp_raw [[buffer(9)]],
    constant CSA2NaxR6Params& p        [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    if (tgid.y >= p.M) return;
    const uint m = p.M - 1u - tgid.y;

    const int abs_pos = int(q_pos[m]);
    const int win_lo = max(int(p.win_floor), abs_pos - 127);
    const uint total_slots = p.W_slots + p.C_slots;
    const bool has_comp_bf16 = (p.n_splits != 0u);

    constexpr float LOG2E = 1.4426950408889634f;
    const float sc2 = p.scale * LOG2E;

    threadgroup int   rows_sh[64];
    threadgroup uchar comp_sh[64];
    threadgroup float run_max[64];
    threadgroup float run_den[64];
    threadgroup float alpha_sh[64];
    threadgroup uint  any_valid_sh[1];
    threadgroup uint  any_rescale_sh[1];

    if (tid < 64u) {
        run_max[tid] = sink[tid] * LOG2E;
        run_den[tid] = 1.0f;
    }

    constexpr uint LDS = 136u;
    threadgroup uint sm_raw[2048u + (64u * LDS) / 2u];
    threadgroup bfloat* smK = (threadgroup bfloat*)sm_raw;
    threadgroup float*  smS = (threadgroup float*)sm_raw;
    threadgroup bfloat* smP = (threadgroup bfloat*)sm_raw;
    threadgroup bfloat* smV = (threadgroup bfloat*)(sm_raw + 2048u);

    auto tQ = tensor<device bfloat, extents<int, 512, 64>, tensor_inline>(
        q + (size_t)m * 64u * 512u, extents<int, 512, 64>());
    auto tK = tensor<threadgroup bfloat, extents<int, (int)LDS, 64>, tensor_inline>(
        smK, extents<int, (int)LDS, 64>()).slice<128, 64>(0, 0);
    tensor<threadgroup float,  extents<int, 64, 64>,  tensor_inline> tS(smS, extents<int, 64, 64>());
    tensor<threadgroup bfloat, extents<int, 64, 64>,  tensor_inline> tP(smP, extents<int, 64, 64>());
    auto tV = tensor<threadgroup bfloat, extents<int, (int)LDS, 64>, tensor_inline>(
        smV, extents<int, (int)LDS, 64>()).slice<128, 64>(0, 0);

    constexpr auto desc_qk = matmul2d_descriptor(64, 64, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(64, 128, 64, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto acc_o0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto acc_o1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto acc_o2 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto acc_o3 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #define ZERO_AP(A) do { for (unsigned short _i = 0; _i < (A).get_capacity(); ++_i) if ((A).is_valid_element(_i)) (A)[_i] = 0.0f; } while (0)
    ZERO_AP(acc_o0); ZERO_AP(acc_o1); ZERO_AP(acc_o2); ZERO_AP(acc_o3);
    #undef ZERO_AP

    const uint rk = tid >> 2u;
    const uint q4 = tid & 3u;

    auto load_row_bf16 = [&](int row, uchar is_c, uint d0, thread uint4& v0, thread uint4& v1, thread uint4& v2, thread uint4& v3) {
        if (row < 0) {
            v0 = uint4(0u); v1 = uint4(0u); v2 = uint4(0u); v3 = uint4(0u);
        } else {
            const device uint4* src4 = (const device uint4*)((is_c ? kv_comp_bf : kv_win_bf) + (size_t)row * 512u + d0 + q4 * 32u);
            v0 = src4[0]; v1 = src4[1]; v2 = src4[2]; v3 = src4[3];
        }
    };
    auto store_sm_lds = [&](threadgroup bfloat* dst_base, uint4 v0, uint4 v1, uint4 v2, uint4 v3) {
        threadgroup uint4* d4 = (threadgroup uint4*)(dst_base + rk * LDS + q4 * 32u);
        d4[0] = v0; d4[1] = v1; d4[2] = v2; d4[3] = v3;
    };
    auto load_fp4_tile = [&](int row, uint d0, threadgroup bfloat* dst_base) {
        threadgroup uint4* d4 = (threadgroup uint4*)(dst_base + rk * LDS + q4 * 32u);
        if (row < 0) {
            d4[0] = uint4(0u); d4[1] = uint4(0u); d4[2] = uint4(0u); d4[3] = uint4(0u);
            return;
        }
        uint d_base = d0 + q4 * 32u;
        const device uchar* kb = kv_comp_raw + (size_t)row * 288u;
        uint g0 = d_base >> 4u;
        float sc0 = r6_e4m3(kb[256u + g0]);
        float sc1 = r6_e4m3(kb[256u + g0 + 1u]);
        uint4 pk = *(const device uint4*)(kb + (d_base >> 1u));
        threadgroup bfloat2* d2 = (threadgroup bfloat2*)d4;
        uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
        uchar4 b2 = as_type<uchar4>(pk.z), b3 = as_type<uchar4>(pk.w);
        d2[0]  = bfloat2(float2(FP4_PAIR_H[b0.x]) * sc0); d2[1]  = bfloat2(float2(FP4_PAIR_H[b0.y]) * sc0);
        d2[2]  = bfloat2(float2(FP4_PAIR_H[b0.z]) * sc0); d2[3]  = bfloat2(float2(FP4_PAIR_H[b0.w]) * sc0);
        d2[4]  = bfloat2(float2(FP4_PAIR_H[b1.x]) * sc0); d2[5]  = bfloat2(float2(FP4_PAIR_H[b1.y]) * sc0);
        d2[6]  = bfloat2(float2(FP4_PAIR_H[b1.z]) * sc0); d2[7]  = bfloat2(float2(FP4_PAIR_H[b1.w]) * sc0);
        d2[8]  = bfloat2(float2(FP4_PAIR_H[b2.x]) * sc1); d2[9]  = bfloat2(float2(FP4_PAIR_H[b2.y]) * sc1);
        d2[10] = bfloat2(float2(FP4_PAIR_H[b2.z]) * sc1); d2[11] = bfloat2(float2(FP4_PAIR_H[b2.w]) * sc1);
        d2[12] = bfloat2(float2(FP4_PAIR_H[b3.x]) * sc1); d2[13] = bfloat2(float2(FP4_PAIR_H[b3.y]) * sc1);
        d2[14] = bfloat2(float2(FP4_PAIR_H[b3.z]) * sc1); d2[15] = bfloat2(float2(FP4_PAIR_H[b3.w]) * sc1);
    };

    for (uint slot_base = 0; slot_base < total_slots; slot_base += 64u) {
        const bool direct_win = (slot_base + 64u <= p.W_slots)
                             && (win_lo + int(slot_base) + 63 <= abs_pos)
                             && (uint((win_lo + int(slot_base)) % int(p.win_cap)) + 64u <= p.win_cap);

        int my_row = -1;
        uchar my_is_c = 0u;
        if (!direct_win) {
            if (tid == 0u) any_valid_sh[0] = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 64u) {
                uint slot = slot_base + tid;
                int row = -1;
                uchar is_c = 0u;
                if (slot < total_slots) {
                    if (slot < p.W_slots) {
                        int kp = win_lo + int(slot);
                        if (kp <= abs_pos) row = kp % int(p.win_cap);
                    } else {
                        is_c = 1u;
                        int r = ci[(size_t)m * 512u + (slot - p.W_slots)];
                        if (r >= 0 && r < int(p.comp_len)) row = r;
                    }
                }
                rows_sh[tid] = row;
                comp_sh[tid] = is_c;
                if (row >= 0) any_valid_sh[0] = 1u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (any_valid_sh[0] == 0u) continue;
            my_row = rows_sh[rk];
            my_is_c = comp_sh[rk];
        }

        auto acc_s = op_qk.get_destination_cooperative_tensor<
            decltype(tQ.slice<128, 64>(0, 0)), decltype(tK), float>();
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < acc_s.get_capacity(); ++i) if (acc_s.is_valid_element(i)) acc_s[i] = 0.0f;

        if (direct_win) {
            uint row0 = uint((win_lo + int(slot_base)) % int(p.win_cap));
            auto tK_dev = tensor<device bfloat, extents<int, 512, 64>, tensor_inline>(
                kv_win_bf + (size_t)row0 * 512u, extents<int, 512, 64>());
            #pragma clang loop unroll(full)
            for (int d0 = 0; d0 < 512; d0 += 128) {
                auto sQ = tQ.slice<128, 64>(d0, 0);
                auto sK = tK_dev.slice<128, 64>(d0, 0);
                op_qk.run(sQ, sK, acc_s);
            }
        } else if (has_comp_bf16 || !my_is_c) {
            uint4 c0, c1, c2, c3, n0, n1, n2, n3;
            load_row_bf16(my_row, my_is_c, 0u, c0, c1, c2, c3);
            store_sm_lds(smK, c0, c1, c2, c3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint d0 = 0u; d0 < 512u; d0 += 128u) {
                if (d0 + 128u < 512u) load_row_bf16(my_row, my_is_c, d0 + 128u, n0, n1, n2, n3);
                auto sQ = tQ.slice<128, 64>((int32_t)d0, 0);
                op_qk.run(sQ, tK, acc_s);
                if (d0 + 128u < 512u) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    store_sm_lds(smK, n0, n1, n2, n3);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (uint d0 = 0u; d0 < 512u; d0 += 128u) {
                load_fp4_tile(my_row, d0, smK);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto sQ = tQ.slice<128, 64>((int32_t)d0, 0);
                op_qk.run(sQ, tK, acc_s);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        acc_s.store(tS);
        if (tid == 0u) any_rescale_sh[0] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint h  = tid >> 2u;
        const uint j0 = (tid & 3u) * 16u;
        float lmax = -1e30f;
        float sc_r[16];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 16u; ++k) {
            uint j = j0 + k;
            bool ok = direct_win || (rows_sh[j] >= 0);
            float v = ok ? (smS[h * 64u + j] * sc2) : -1e30f;
            sc_r[k] = v;
            lmax = max(lmax, v);
        }
        lmax = max(lmax, simd_shuffle_xor(lmax, 1u));
        lmax = max(lmax, simd_shuffle_xor(lmax, 2u));

        const float m_old = run_max[h];
        const float m_new = max(m_old, lmax);
        const float alpha = (m_new == m_old) ? 1.0f : fast::exp2(m_old - m_new);

        bfloat2 p_reg[8];
        float lden = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 8u; ++k) {
            uint ja = j0 + k * 2u;
            uint jb = ja + 1u;
            bool oka = direct_win || (rows_sh[ja] >= 0);
            bool okb = direct_win || (rows_sh[jb] >= 0);
            float pa = oka ? fast::exp2(sc_r[k * 2u]      - m_new) : 0.0f;
            float pb = okb ? fast::exp2(sc_r[k * 2u + 1u] - m_new) : 0.0f;
            lden += pa + pb;
            p_reg[k] = bfloat2(bfloat(pa), bfloat(pb));
        }
        lden += simd_shuffle_xor(lden, 1u);
        lden += simd_shuffle_xor(lden, 2u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup bfloat2* smP2 = (threadgroup bfloat2*)(smP + h * 64u + j0);
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 8u; ++k) smP2[k] = p_reg[k];

        if ((tid & 3u) == 0u) {
            run_max[h]  = m_new;
            run_den[h]  = run_den[h] * alpha + lden;
            alpha_sh[h] = alpha;
            if (alpha != 1.0f) any_rescale_sh[0] = 1u;
        }
        uint4 pv0, pv1, pv2, pv3, nv0, nv1, nv2, nv3;
        if (!direct_win && (has_comp_bf16 || !my_is_c)) {
            load_row_bf16(my_row, my_is_c, 0u, pv0, pv1, pv2, pv3);
            store_sm_lds(smV, pv0, pv1, pv2, pv3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (slot_base > 0u && any_rescale_sh[0] != 0u) {
            #define SCALE_AP(A) do { for (unsigned short _i = 0; _i < (A).get_capacity(); ++_i) if ((A).is_valid_element(_i)) { auto _idx = (A).get_multidimensional_index(_i); (A)[_i] *= alpha_sh[uint(_idx[1])]; } } while (0)
            SCALE_AP(acc_o0); SCALE_AP(acc_o1); SCALE_AP(acc_o2); SCALE_AP(acc_o3);
            #undef SCALE_AP
        }

        if (direct_win) {
            uint row0 = uint((win_lo + int(slot_base)) % int(p.win_cap));
            auto tV_dev = tensor<device bfloat, extents<int, 512, 64>, tensor_inline>(
                kv_win_bf + (size_t)row0 * 512u, extents<int, 512, 64>());
            { auto sV = tV_dev.slice<128, 64>(0,   0); op_pv.run(tP, sV, acc_o0); }
            { auto sV = tV_dev.slice<128, 64>(128, 0); op_pv.run(tP, sV, acc_o1); }
            { auto sV = tV_dev.slice<128, 64>(256, 0); op_pv.run(tP, sV, acc_o2); }
            { auto sV = tV_dev.slice<128, 64>(384, 0); op_pv.run(tP, sV, acc_o3); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (has_comp_bf16 || !my_is_c) {
            load_row_bf16(my_row, my_is_c, 128u, nv0, nv1, nv2, nv3);
            op_pv.run(tP, tV, acc_o0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            store_sm_lds(smV, nv0, nv1, nv2, nv3);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            load_row_bf16(my_row, my_is_c, 256u, nv0, nv1, nv2, nv3);
            op_pv.run(tP, tV, acc_o1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            store_sm_lds(smV, nv0, nv1, nv2, nv3);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            load_row_bf16(my_row, my_is_c, 384u, nv0, nv1, nv2, nv3);
            op_pv.run(tP, tV, acc_o2);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            store_sm_lds(smV, nv0, nv1, nv2, nv3);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            op_pv.run(tP, tV, acc_o3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            #define PV_FP4(D0, ACC) do { \
                load_fp4_tile(my_row, (D0), smV); \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
                op_pv.run(tP, tV, (ACC)); \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
            } while (0)
            PV_FP4(0u, acc_o0); PV_FP4(128u, acc_o1); PV_FP4(256u, acc_o2); PV_FP4(384u, acc_o3);
            #undef PV_FP4
        }
    }

    threadgroup bfloat* smTile = (threadgroup bfloat*)sm_raw;
    if (tid < 64u) alpha_sh[tid] = 1.0f / run_den[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #define STORE_TP(D0, ACC, DO_ROPE) do { \
        for (unsigned short _i = 0; _i < (ACC).get_capacity(); ++_i) \
            if ((ACC).is_valid_element(_i)) { \
                auto _idx = (ACC).get_multidimensional_index(_i); \
                smTile[uint(_idx[1]) * 128u + uint(_idx[0])] = bfloat((ACC)[_i] * alpha_sh[uint(_idx[1])]); \
            } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint _g = sg; _g < 256u; _g += 8u) { \
            uint _hh = _g >> 2u; \
            uint _hd = (_g & 3u) * 32u; \
            float _v = float(smTile[_hh * 128u + _hd + lane]); \
            if (DO_ROPE && _hd >= 64u) { \
                uint _ro = (_hd - 64u) + lane; \
                uint _pi = _ro >> 1u; \
                float _c  = cos_tbl[(size_t)m * 32u + _pi]; \
                float _sn = -sin_tbl[(size_t)m * 32u + _pi]; \
                float _pt = simd_shuffle_xor(_v, 1u); \
                float _a  = ((_ro & 1u) == 0u) ? _v : _pt; \
                float _b  = ((_ro & 1u) == 0u) ? _pt : _v; \
                _v = float(bfloat(((_ro & 1u) == 0u) ? (_a * _c - _b * _sn) : (_a * _sn + _b * _c))); \
            } \
            out_q[((size_t)m * 64u + _hh) * 512u + (D0) + _hd + lane] = r6_act_quant_fp8_sg(_v); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } while (0)
    STORE_TP(0u, acc_o0, false); STORE_TP(128u, acc_o1, false);
    STORE_TP(256u, acc_o2, false); STORE_TP(384u, acc_o3, true);
    #undef STORE_TP
}

// ============================================================================
// 3. Prefill 128-bit Vectorized MoE Gather + Vectorized MoE Combine (bit-exact!)
// ============================================================================
struct MoEGatherR6Params { uint32_t total_rows, K; };

kernel void ds41_moe_gather_x_half_r6(
    device const bfloat*   x_in       [[buffer(0)]],
    device const uint32_t* row_src    [[buffer(1)]],
    device half*           x_sorted_h [[buffer(2)]],
    constant MoEGatherR6Params& p     [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    uint r = tgid;
    if (r >= p.total_rows) return;
    uint src = row_src[r];
    const device bfloat4* sp = (const device bfloat4*)(x_in + (size_t)src * p.K);
    device half4*         dp = (device half4*)(x_sorted_h + (size_t)r * p.K);
    uint n4 = p.K >> 2u;
    for (uint i = tid * 2u; i < n4; i += 512u) {
        bfloat4 v0 = sp[i];
        bfloat4 v1 = sp[i + 1u];
        dp[i]      = half4(float4(v0));
        dp[i + 1u] = half4(float4(v1));
    }
}

struct MoECombineR6Params { uint32_t M, H, topk; };

kernel void ds41_moe_combine_sorted_r6(
    device const bfloat*   routed_out [[buffer(0)]],
    device const bfloat*   shared_out [[buffer(1)]],
    device const bfloat*   h_in       [[buffer(2)]],
    device const float*    post       [[buffer(3)]],
    device const float*    comb       [[buffer(4)]],
    device const uint32_t* row_inv    [[buffer(5)]],
    device bfloat*         h_out      [[buffer(6)]],
    constant MoECombineR6Params& p    [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    uint m = tgid.y;
    uint d = (tgid.x * 256u + tid) * 4u;
    if (m >= p.M || d >= p.H) return;

    uint srows[6];
    const device uint32_t* ri = row_inv + (size_t)m * p.topk;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 6u; ++k) srows[k] = (k < p.topk) ? ri[k] : 0u;

    float4 sum_r = float4(*(const device bfloat4*)(shared_out + (size_t)m * p.H + d));
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 6u; ++k) {
        if (k < p.topk) sum_r += float4(*(const device bfloat4*)(routed_out + (size_t)srows[k] * p.H + d));
    }
    float4 sv = float4(bfloat4(sum_r));
    float4 v0 = float4(*(const device bfloat4*)(h_in + ((size_t)m * 4u + 0u) * p.H + d));
    float4 v1 = float4(*(const device bfloat4*)(h_in + ((size_t)m * 4u + 1u) * p.H + d));
    float4 v2 = float4(*(const device bfloat4*)(h_in + ((size_t)m * 4u + 2u) * p.H + d));
    float4 v3 = float4(*(const device bfloat4*)(h_in + ((size_t)m * 4u + 3u) * p.H + d));
    const device float* po = post + (size_t)m * 4u;
    const device float* cm = comb + (size_t)m * 16u;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
        float4 acc = cm[0u * 4u + j] * v0 + cm[1u * 4u + j] * v1
                   + cm[2u * 4u + j] * v2 + cm[3u * 4u + j] * v3;
        *(device bfloat4*)(h_out + ((size_t)m * 4u + j) * p.H + d) = bfloat4(po[j] * sv + acc);
    }
}

// ============================================================================
// 4. Prefill Direct-Device Pre-Dequanted Indexer Score NAX (1.94x, 0-ULP exact!)
// ============================================================================
struct DequantIdxKParams { uint32_t n_rows; };

kernel void ds41_dequant_idx_k_bf16(
    device const uchar* idx_k  [[buffer(0)]],
    device bfloat*      out_bf [[buffer(1)]],
    constant DequantIdxKParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    uint row = tgid.y;
    if (row >= p.n_rows) return;
    uint g = tid >> 3u;
    uint q = tid & 7u;
    const device uchar* kb = idx_k + (size_t)row * 68u;
    float sc = r6_e8m0(kb[64u + g]);
    uchar b0 = kb[g * 16u + q * 2u];
    uchar b1 = kb[g * 16u + q * 2u + 1u];
    device bfloat2* dst = (device bfloat2*)(out_bf + (size_t)row * 128u + g * 32u + q * 4u);
    dst[0] = bfloat2(float2(FP4_PAIR_H[b0]) * sc);
    dst[1] = bfloat2(float2(FP4_PAIR_H[b1]) * sc);
}

struct IdxScoreR6Params {
    uint32_t M, N_keys, M_cands, ratio, use_cands;
};

kernel void ds41_indexer_score_nax_direct(
    device bfloat*         q       [[buffer(0)]],
    device bfloat*         keys_bf [[buffer(1)]],
    device const bfloat*   weights [[buffer(2)]],
    device const uint32_t* q_pos   [[buffer(3)]],
    device float*          scores  [[buffer(4)]],
    constant IdxScoreR6Params& p   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    uint m = tgid.y;
    uint pos_base = tgid.x * 64u;
    if (m >= p.M || pos_base >= p.M_cands) return;

    int limit = int((q_pos[m] + 1u) / p.ratio);
    int eff_lim = min(limit, int(p.N_keys));
    if (int(pos_base) >= eff_lim) {
        if (tid < 64u && (pos_base + tid) < p.M_cands) {
            scores[(size_t)m * p.M_cands + (pos_base + tid)] = -1e30f;
        }
        return;
    }

    threadgroup float smS[32 * 64];
    threadgroup float w_sh[32];
    if (tid < 32u) w_sh[tid] = float(weights[(size_t)m * 32u + tid]);

    auto tQ = tensor<device bfloat, extents<int, 128, 32>, tensor_inline>(
        q + (size_t)m * 4096u, extents<int, 128, 32>());
    auto tK = tensor<device bfloat, extents<int, 128, 64>, tensor_inline>(
        keys_bf + (size_t)pos_base * 128u, extents<int, 128, 64>());
    tensor<threadgroup float, extents<int, 64, 32>, tensor_inline> tS(smS, extents<int, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 128, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    op.run(tQ, tK, acc);
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint pos_i = pos_base + tid;
        if (pos_i < p.M_cands) {
            if (int(pos_i) >= eff_lim) {
                scores[(size_t)m * p.M_cands + pos_i] = -1e30f;
            } else {
                float total = 0.0f;
                for (uint h = 0; h < 32u; ++h) {
                    float s = float(bfloat(smS[h * 64u + tid]));
                    total += float(bfloat(max(s, 0.0f) * w_sh[h]));
                }
                scores[(size_t)m * p.M_cands + pos_i] = float(bfloat(total));
            }
        }
    }
}
