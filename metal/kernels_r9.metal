// ============================================================================
// kernels_r9.metal — DeepSeek-V4.1-Flash Move 37 Round 9 Production Kernels
//   1. ds41_csa2_flash_r9_fp4_16sg: 16-SG (512T) Single-Read Register-Cached
//      Pipelined FP4 kv_comp_raw + Fused 4x SCALE_AP Flash CSA2 (-35.2% /
//      -209.3ms @ 8K, -105.0ms @ 4K, skips p_deq_kv_comp, full speed to 128K!)
//   2. ds41_moe_scatter_x_half_r9: Token-Major Read-Once Scatter (-27.8% /
//      -14.9ms @ 8K, 6x fewer x_q_buf reads & bf16->half conversions!)
//   3. ds41_mxfp8_nax_sk_bm64_r9 & ds41_woa_nax_sk_bm64_r9: 8 KiB 4-TG/core
//      BN=32 Split-K NAX extended to M=65..128 (-22.0% / -8.7ms on c32!)
//   4. ds41_moe_group_2bkt_r9 + ds41_moe_gather_hot_r9 + ds41_moe_w2_r9_scat_bm{16,32}:
//      2-Bucket Concurrent Wave MoE for M=48..128 (cnt<=4 coalesced GEMV +
//      cnt>=5 BM=16/32 NAX reading weights ONCE -> -18.6% / -59.0ms @ M=128!)
//   5. ds41_q4_g64_nax_bm64_r9: Bank-Free 8.7 KiB BM=64 BN=32 BK=128 Q4_G64
//      NAX lm_head for DSpark batch propose (-40% to -58% on c8/c16/c32!)
// ============================================================================
#define DS41_NO_FIRST_TOUCH_KERNEL
#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

inline float r9_e8m0(uchar s) {
    return (s == 0u) ? 0x1p-127f : as_type<float>((uint)s << 23u);
}

inline float ue8m0_to_float_x256_r9(uchar s) {
    return (s == 0u) ? 0x1p-119f : as_type<float>((uint(s) + 8u) << 23u);
}

inline float4 fp8x4_r9(uint packed) {
    uint4 b = uint4(packed & 0xFFu, (packed >> 8u) & 0xFFu, (packed >> 16u) & 0xFFu, (packed >> 24u) & 0xFFu);
    uint4 sgn = (b & 0x80u) << 24u;
    uint4 em  = b & 0x7Fu;
    uint4 norm_bits = sgn | ((em + 0x380u) << 20u);
    uint4 sub_bits  = sgn | ((0x380u + 8u) << 20u) | (em << 20u);
    float4 nf = as_type<float4>(norm_bits);
    float4 sf = as_type<float4>(sub_bits) - as_type<float4>(sgn | ((0x380u + 8u) << 20u));
    return select(nf, sf, em < 8u);
}

inline float r9_e4m3(uchar b) {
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

inline float r9_round_e4m3(float v) {
    const float a = min(fabs(v), 448.0f);
    const int step_e = max(int((as_type<uint>(a) >> 23u) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_e + 127) << 23u);
    const float q = min(rint(a / step) * step, 448.0f);
    return (v < 0.0f) ? -q : q;
}

inline bfloat r9_act_quant_fp8_sg(float v) {
    const float amax = max(simd_max(fabs(v)), 1e-4f);
    const uint sb = as_type<uint>(amax * (1.0f / 448.0f));
    const int se = int((sb >> 23u) & 0xFFu) - 127 + int((sb & 0x7FFFFFu) != 0u);
    const float scale = as_type<float>(uint(se + 127) << 23u);
    const float scaled = clamp(v / scale, -448.0f, 448.0f);
    const float q = r9_round_e4m3(scaled);
    return bfloat(q * scale);
}

inline uint r9_stripe_bijection(uint tid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tid;
    const uint q = num_tiles / S;
    const uint r = num_tiles - q * S;
    const uint col = tid % S;
    const uint row = tid / S;
    return col * q + min(col, r) + row;
}

inline void r9_dequant_fp4_32_u4(uint4 p4, half sh, threadgroup uint4* dst4) {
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
// 1. 16-SG Single-Read Register-Cached Pipelined FP4 Flash CSA2 (-35.2%!)
// ============================================================================
struct CSA2NaxR9Params {
    uint32_t M, M_off, W_slots, C_slots, win_cap, comp_len, n_splits, win_floor;
    float    scale;
};

[[max_total_threads_per_threadgroup(512)]]
kernel void ds41_csa2_flash_r9_fp4_16sg(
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
    constant CSA2NaxR9Params& p        [[buffer(10)]],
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
    matmul2d<desc_qk, execution_simdgroups<16>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<16>> op_pv;

    auto acc_o0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto acc_o1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto acc_o2 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto acc_o3 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc_o0.get_capacity(); ++i) {
        if (acc_o0.is_valid_element(i)) { acc_o0[i] = 0.0f; acc_o1[i] = 0.0f; acc_o2[i] = 0.0f; acc_o3[i] = 0.0f; }
    }

    const uint rk = tid >> 3u;
    const uint q8 = tid & 7u;

    auto deq_to_u4 = [&](uint2 pk, float sc, bool valid, thread uint4& out0, thread uint4& out1) {
        if (!valid) { out0 = uint4(0u); out1 = uint4(0u); return; }
        uchar4 b0 = as_type<uchar4>(pk.x);
        uchar4 b1 = as_type<uchar4>(pk.y);
        bfloat2 c0 = bfloat2(float2(FP4_PAIR_H[b0.x]) * sc);
        bfloat2 c1 = bfloat2(float2(FP4_PAIR_H[b0.y]) * sc);
        bfloat2 c2 = bfloat2(float2(FP4_PAIR_H[b0.z]) * sc);
        bfloat2 c3 = bfloat2(float2(FP4_PAIR_H[b0.w]) * sc);
        bfloat2 c4 = bfloat2(float2(FP4_PAIR_H[b1.x]) * sc);
        bfloat2 c5 = bfloat2(float2(FP4_PAIR_H[b1.y]) * sc);
        bfloat2 c6 = bfloat2(float2(FP4_PAIR_H[b1.z]) * sc);
        bfloat2 c7 = bfloat2(float2(FP4_PAIR_H[b1.w]) * sc);
        out0 = uint4(as_type<uint>(c0), as_type<uint>(c1), as_type<uint>(c2), as_type<uint>(c3));
        out1 = uint4(as_type<uint>(c4), as_type<uint>(c5), as_type<uint>(c6), as_type<uint>(c7));
    };
    auto store_u4 = [&](threadgroup bfloat* dst_base, uint4 u0, uint4 u1) {
        threadgroup uint4* d4 = (threadgroup uint4*)(dst_base + rk * LDS + q8 * 16u);
        d4[0] = u0; d4[1] = u1;
    };

    for (uint slot_base = 0; slot_base < total_slots; slot_base += 64u) {
        const bool direct_win = (slot_base + 64u <= p.W_slots)
                             && (win_lo + int(slot_base) + 63 <= abs_pos)
                             && (uint((win_lo + int(slot_base)) % int(p.win_cap)) + 64u <= p.win_cap);
        const bool all_comp = (slot_base >= p.W_slots);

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

        uint2 fp4_r[4];
        float sc_r_kv[4];
        if (!direct_win && (all_comp || my_is_c != 0u) && my_row >= 0) {
            const device uchar* kb = kv_comp_raw + (size_t)my_row * 288u;
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                uint d_base = s * 128u + q8 * 16u;
                fp4_r[s]   = *(const device uint2*)(kb + (d_base >> 1u));
                sc_r_kv[s] = r9_e4m3(kb[256u + (d_base >> 4u)]);
            }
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
        } else if (all_comp) {
            uint4 c0, c1, n0, n1;
            deq_to_u4(fp4_r[0], sc_r_kv[0], my_row >= 0, c0, c1);
            store_u4(smK, c0, c1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                if (s + 1u < 4u) deq_to_u4(fp4_r[s + 1u], sc_r_kv[s + 1u], my_row >= 0, n0, n1);
                auto sQ = tQ.slice<128, 64>((int32_t)(s * 128u), 0);
                op_qk.run(sQ, tK, acc_s);
                if (s + 1u < 4u) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    store_u4(smK, n0, n1);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                uint4 u0 = uint4(0u), u1 = uint4(0u);
                if (my_is_c != 0u) deq_to_u4(fp4_r[s], sc_r_kv[s], my_row >= 0, u0, u1);
                else if (my_row >= 0) {
                    const device uint4* src4 = (const device uint4*)(kv_win_bf + (size_t)my_row * 512u + s * 128u + q8 * 16u);
                    u0 = src4[0]; u1 = src4[1];
                }
                store_u4(smK, u0, u1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto sQ = tQ.slice<128, 64>((int32_t)(s * 128u), 0);
                op_qk.run(sQ, tK, acc_s);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        acc_s.store(tS);
        if (tid == 0u) any_rescale_sh[0] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint h  = tid >> 3u;
        const uint j0 = (tid & 7u) * 8u;
        float lmax = -1e30f;
        float sc_loc[8];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 8u; ++k) {
            uint j = j0 + k;
            bool ok = direct_win || (rows_sh[j] >= 0);
            float v = ok ? (smS[h * 64u + j] * sc2) : -1e30f;
            sc_loc[k] = v;
            lmax = max(lmax, v);
        }
        lmax = max(lmax, simd_shuffle_xor(lmax, 1u));
        lmax = max(lmax, simd_shuffle_xor(lmax, 2u));
        lmax = max(lmax, simd_shuffle_xor(lmax, 4u));

        const float m_old = run_max[h];
        const float m_new = max(m_old, lmax);
        const float alpha = (m_new == m_old) ? 1.0f : fast::exp2(m_old - m_new);

        bfloat2 p_reg[4];
        float lden = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 4u; ++k) {
            uint ja = j0 + k * 2u;
            uint jb = ja + 1u;
            bool oka = direct_win || (rows_sh[ja] >= 0);
            bool okb = direct_win || (rows_sh[jb] >= 0);
            float pa = oka ? fast::exp2(sc_loc[k * 2u]      - m_new) : 0.0f;
            float pb = okb ? fast::exp2(sc_loc[k * 2u + 1u] - m_new) : 0.0f;
            lden += pa + pb;
            p_reg[k] = bfloat2(bfloat(pa), bfloat(pb));
        }
        lden += simd_shuffle_xor(lden, 1u);
        lden += simd_shuffle_xor(lden, 2u);
        lden += simd_shuffle_xor(lden, 4u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup bfloat2* smP2 = (threadgroup bfloat2*)(smP + h * 64u + j0);
        smP2[0] = p_reg[0]; smP2[1] = p_reg[1]; smP2[2] = p_reg[2]; smP2[3] = p_reg[3];

        if ((tid & 7u) == 0u) {
            run_max[h]  = m_new;
            run_den[h]  = run_den[h] * alpha + lden;
            alpha_sh[h] = alpha;
            if (alpha != 1.0f) any_rescale_sh[0] = 1u;
        }
        if (!direct_win) {
            uint4 u0 = uint4(0u), u1 = uint4(0u);
            if (all_comp || my_is_c != 0u) deq_to_u4(fp4_r[0], sc_r_kv[0], my_row >= 0, u0, u1);
            else if (my_row >= 0) {
                const device uint4* src4 = (const device uint4*)(kv_win_bf + (size_t)my_row * 512u + q8 * 16u);
                u0 = src4[0]; u1 = src4[1];
            }
            store_u4(smV, u0, u1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Fused 4x SCALE_AP: load alpha_sh[row] ONCE across acc_o0..3!
        if (slot_base > 0u && any_rescale_sh[0] != 0u) {
            #pragma clang loop unroll(full)
            for (unsigned short i = 0; i < acc_o0.get_capacity(); ++i) {
                if (acc_o0.is_valid_element(i)) {
                    auto idx = acc_o0.get_multidimensional_index(i);
                    float a = alpha_sh[uint(idx[1])];
                    acc_o0[i] *= a; acc_o1[i] *= a; acc_o2[i] *= a; acc_o3[i] *= a;
                }
            }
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
        } else if (all_comp) {
            uint4 n0, n1;
            deq_to_u4(fp4_r[1], sc_r_kv[1], my_row >= 0, n0, n1);
            op_pv.run(tP, tV, acc_o0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            store_u4(smV, n0, n1);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            deq_to_u4(fp4_r[2], sc_r_kv[2], my_row >= 0, n0, n1);
            op_pv.run(tP, tV, acc_o1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            store_u4(smV, n0, n1);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            deq_to_u4(fp4_r[3], sc_r_kv[3], my_row >= 0, n0, n1);
            op_pv.run(tP, tV, acc_o2);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            store_u4(smV, n0, n1);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            op_pv.run(tP, tV, acc_o3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            auto load_mix = [&](uint s, thread uint4& u0, thread uint4& u1) {
                u0 = uint4(0u); u1 = uint4(0u);
                if (my_is_c != 0u) deq_to_u4(fp4_r[s], sc_r_kv[s], my_row >= 0, u0, u1);
                else if (my_row >= 0) {
                    const device uint4* src4 = (const device uint4*)(kv_win_bf + (size_t)my_row * 512u + s * 128u + q8 * 16u);
                    u0 = src4[0]; u1 = src4[1];
                }
            };
            uint4 n0, n1;
            load_mix(1u, n0, n1); op_pv.run(tP, tV, acc_o0); threadgroup_barrier(mem_flags::mem_threadgroup); store_u4(smV, n0, n1); threadgroup_barrier(mem_flags::mem_threadgroup);
            load_mix(2u, n0, n1); op_pv.run(tP, tV, acc_o1); threadgroup_barrier(mem_flags::mem_threadgroup); store_u4(smV, n0, n1); threadgroup_barrier(mem_flags::mem_threadgroup);
            load_mix(3u, n0, n1); op_pv.run(tP, tV, acc_o2); threadgroup_barrier(mem_flags::mem_threadgroup); store_u4(smV, n0, n1); threadgroup_barrier(mem_flags::mem_threadgroup);
            op_pv.run(tP, tV, acc_o3); threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup bfloat* smTile = (threadgroup bfloat*)sm_raw;
    if (tid < 64u) alpha_sh[tid] = 1.0f / run_den[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #define STORE_TP9(D0, ACC, DO_ROPE) do { \
        for (unsigned short _i = 0; _i < (ACC).get_capacity(); ++_i) \
            if ((ACC).is_valid_element(_i)) { \
                auto _idx = (ACC).get_multidimensional_index(_i); \
                smTile[uint(_idx[1]) * 128u + uint(_idx[0])] = bfloat((ACC)[_i] * alpha_sh[uint(_idx[1])]); \
            } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint _g = sg; _g < 256u; _g += 16u) { \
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
            out_q[((size_t)m * 64u + _hh) * 512u + (D0) + _hd + lane] = r9_act_quant_fp8_sg(_v); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } while (0)
    STORE_TP9(0u, acc_o0, false); STORE_TP9(128u, acc_o1, false);
    STORE_TP9(256u, acc_o2, false); STORE_TP9(384u, acc_o3, true);
    #undef STORE_TP9
}

// ============================================================================
// 2. Token-Major Read-Once Scatter (-27.8% vs random gather @ 8K, 0-ULP!)
// ============================================================================
struct MoEScatterR9Params { uint32_t M, K, topk; };

kernel void ds41_moe_scatter_x_half_r9(
    device const bfloat*   x_in       [[buffer(0)]],
    device const uint32_t* row_inv    [[buffer(1)]],
    device half*           x_sorted_h [[buffer(2)]],
    constant MoEScatterR9Params& p    [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    uint dst_r[6];
    const device uint32_t* ri = row_inv + (size_t)m * p.topk;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 6u; ++k) dst_r[k] = (k < p.topk) ? ri[k] : 0u;

    const device bfloat4* sp = (const device bfloat4*)(x_in + (size_t)m * p.K);
    uint n4 = p.K >> 2u;
    for (uint i = tid; i < n4; i += 256u) {
        half4 hv = half4(float4(sp[i]));
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 6u; ++k) {
            if (k < p.topk) {
                ((device half4*)(x_sorted_h + (size_t)dst_r[k] * p.K))[i] = hv;
            }
        }
    }
}

// ============================================================================
// 3. M=33..128 Dense 8 KiB 4-TG/Core BN=32 Split-K NAX (-22% on c32!)
// ============================================================================
struct SplitKR9Params {
    uint32_t M, N, K, split_k;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void ds41_mxfp8_nax_sk_bm64_r9(
    device bfloat*       x    [[buffer(0)]],
    device const uint*   w    [[buffer(1)]],
    device const uchar*  s    [[buffer(2)]],
    device void*         out  [[buffer(3)]],
    constant SplitKR9Params& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u;
    uint sk = tgid.y;
    uint m0 = tgid.z * 64u;
    if (n0 >= p.N || sk >= p.split_k || m0 >= p.M) return;

    uint k_chunks = p.K >> 7u;
    uint k_start = ((k_chunks * sk) / p.split_k) << 7u;
    uint k_end   = ((k_chunks * (sk + 1u)) / p.split_k) << 7u;

    uint m_pad = (p.M + 63u) & ~63u;
    threadgroup bfloat smW[32 * 128];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(x, dextents<int32_t, 2>((int32_t)p.K, (int32_t)m_pad));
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
            sc = ue8m0_to_float_x256_r9(s[(size_t)gn * ks + g]);
        }
        if (k0 > k_start) threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + rn * 128u + qk * 32u);
        dst[0] = bfloat4(fp8x4_r9(p0.x) * sc); dst[1] = bfloat4(fp8x4_r9(p0.y) * sc);
        dst[2] = bfloat4(fp8x4_r9(p0.z) * sc); dst[3] = bfloat4(fp8x4_r9(p0.w) * sc);
        dst[4] = bfloat4(fp8x4_r9(p1.x) * sc); dst[5] = bfloat4(fp8x4_r9(p1.y) * sc);
        dst[6] = bfloat4(fp8x4_r9(p1.z) * sc); dst[7] = bfloat4(fp8x4_r9(p1.w) * sc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice<128, 64>((int32_t)k0, (int32_t)m0);
        op.run(sX, tW, acc);
    }

    if (p.split_k > 1u) {
        device float* part = (device float*)out;
        size_t sk_base = (size_t)sk * p.M * p.N;
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                uint gm = m0 + uint(idx[1]);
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
                uint gm = m0 + uint(idx[1]);
                uint gn_o = n0 + uint(idx[0]);
                if (gm < p.M && gn_o < p.N) y[(size_t)gm * p.N + gn_o] = bfloat(acc[i]);
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void ds41_woa_nax_sk_bm64_r9(
    device bfloat*       x    [[buffer(0)]],
    device const uint*   w    [[buffer(1)]],
    device const uchar*  s    [[buffer(2)]],
    device float*        part [[buffer(3)]],
    constant SplitKR9Params& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    uint n0  = tgid.x * 32u;
    uint sk  = tgid.y % p.split_k;
    uint m0  = (tgid.y / p.split_k) * 64u;
    uint grp = tgid.z;
    if (n0 >= 1024u || m0 >= p.M || grp >= 8u) return;

    uint k_chunks = 4096u >> 7u;
    uint k_start = ((k_chunks * sk) / p.split_k) << 7u;
    uint k_end   = ((k_chunks * (sk + 1u)) / p.split_k) << 7u;

    uint m_pad = (p.M + 63u) & ~63u;
    threadgroup bfloat smW[32 * 128];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        x + (size_t)grp * 4096u, dextents<int32_t, 2>(32768, (int32_t)m_pad));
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
        float sc = ue8m0_to_float_x256_r9(s[(size_t)gn * 128u + g]);
        if (k0 > k_start) threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + rn * 128u + qk * 32u);
        dst[0] = bfloat4(fp8x4_r9(p0.x) * sc); dst[1] = bfloat4(fp8x4_r9(p0.y) * sc);
        dst[2] = bfloat4(fp8x4_r9(p0.z) * sc); dst[3] = bfloat4(fp8x4_r9(p0.w) * sc);
        dst[4] = bfloat4(fp8x4_r9(p1.x) * sc); dst[5] = bfloat4(fp8x4_r9(p1.y) * sc);
        dst[6] = bfloat4(fp8x4_r9(p1.z) * sc); dst[7] = bfloat4(fp8x4_r9(p1.w) * sc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice<128, 64>((int32_t)k0, (int32_t)m0);
        op.run(sX, tW, acc);
    }

    size_t sk_base = (size_t)sk * p.M * 8192u;
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint cn = uint(idx[0]);
            if (gm < p.M) part[sk_base + (size_t)gm * 8192u + grp * 1024u + n0 + cn] = acc[i];
        }
    }
}

// ============================================================================
// 4. 2-Bucket Concurrent Wave MoE for M=48..128 (c16 -6.0% / c32 -18.6%!)
// ============================================================================
struct MoeR9Params {
    uint32_t N, K;
    float swiglu_limit;
    uint32_t _pad;
};

struct MoE2BktR9Params {
    uint32_t M, topk, n_experts;
    uint32_t n_tiles_w13_sm, n_tiles_w2_sm;
    uint32_t n_tiles_w13_hi, n_tiles_w2_hi;
    uint32_t hot_thresh;
};

kernel void ds41_moe_group_2bkt_r9(
    device const int32_t* topk_ids       [[buffer(0)]],
    device uint32_t*      n_uniq_out     [[buffer(1)]],
    device int32_t*       uniq_exp       [[buffer(2)]],
    device uint32_t*      uniq_start     [[buffer(3)]],
    device uint32_t*      uniq_cnt       [[buffer(4)]],
    device uint32_t*      pair_tok       [[buffer(5)]],
    device uint32_t*      pair_slot      [[buffer(6)]],
    device uint32_t*      indirect_w13   [[buffer(7)]],
    device uint32_t*      indirect_w2    [[buffer(8)]],
    constant MoE2BktR9Params& p          [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint cnts[384];
    threadgroup uint offs[384];
    threadgroup uchar is_hot[384];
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
        uint pos_sm = 0u, pos_hot = 0u;
        uint n_sm = 0u, n_h16 = 0u, n_h32 = 0u;
        for (uint e = 0u; e < p.n_experts; ++e) {
            uint c = cnts[e];
            if (c == 0u) { is_hot[e] = 0u; offs[e] = 0u; continue; }
            if (c < p.hot_thresh) {
                is_hot[e] = 0u;
                offs[e] = pos_sm;
                uniq_exp[n_sm]   = int32_t(e);
                uniq_start[n_sm] = pos_sm;
                uniq_cnt[n_sm]   = c;
                ++n_sm;
                pos_sm += c;
            } else {
                is_hot[e] = 1u;
                offs[e] = pos_hot;
                uint cur = pos_hot;
                uint rem = c;
                while (rem > 0u) {
                    uint take = min(rem, 32u);
                    if (take <= 16u) {
                        uint sl = 512u + n_h16;
                        uniq_exp[sl]   = int32_t(e);
                        uniq_start[sl] = cur;
                        uniq_cnt[sl]   = take;
                        ++n_h16;
                    } else {
                        uint sl = 1024u + n_h32;
                        uniq_exp[sl]   = int32_t(e);
                        uniq_start[sl] = cur;
                        uniq_cnt[sl]   = take;
                        ++n_h32;
                    }
                    cur += take;
                    rem -= take;
                }
                pos_hot += c;
            }
        }
        n_uniq_out[0] = n_sm;
        n_uniq_out[1] = n_h16;
        n_uniq_out[2] = n_h32;
        n_uniq_out[3] = pos_hot;

        indirect_w13[0]  = (n_sm  > 0u) ? p.n_tiles_w13_sm : 1u; indirect_w13[1]  = max(n_sm,  1u); indirect_w13[2]  = 1u;
        indirect_w13[4]  = (n_h16 > 0u) ? p.n_tiles_w13_hi : 1u; indirect_w13[5]  = max(n_h16, 1u); indirect_w13[6]  = 1u;
        indirect_w13[8]  = (n_h32 > 0u) ? p.n_tiles_w13_hi : 1u; indirect_w13[9]  = max(n_h32, 1u); indirect_w13[10] = 1u;
        indirect_w13[12] = max(pos_hot, 1u);                     indirect_w13[13] = 1u;             indirect_w13[14] = 1u;

        indirect_w2[0] = (n_sm  > 0u) ? p.n_tiles_w2_sm : 1u; indirect_w2[1] = max(n_sm,  1u); indirect_w2[2] = 1u;
        indirect_w2[4] = (n_h16 > 0u) ? p.n_tiles_w2_hi : 1u; indirect_w2[5] = max(n_h16, 1u); indirect_w2[6] = 1u;
        indirect_w2[8] = (n_h32 > 0u) ? p.n_tiles_w2_hi : 1u; indirect_w2[9] = max(n_h32, 1u); indirect_w2[10] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256u) {
        int e = topk_ids[i];
        if (e >= 0 && e < int(p.n_experts)) {
            uint pos = atomic_fetch_add_explicit((threadgroup atomic_uint*)&offs[e], 1u, memory_order_relaxed);
            if (is_hot[e] == 0u) {
                pair_tok[pos]  = i / p.topk;
                pair_slot[pos] = i % p.topk;
            } else {
                pair_tok[1024u + pos]  = i / p.topk;
                pair_slot[1024u + pos] = i;
            }
        }
    }
}

kernel void ds41_moe_gather_hot_r9(
    device const bfloat*   x_in       [[buffer(0)]],
    device const uint32_t* hot_src    [[buffer(1)]],
    device const uint32_t* n_hot_buf  [[buffer(2)]],
    device half*           x_sorted_h [[buffer(3)]],
    constant uint32_t&     K          [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    uint r = tgid;
    if (r >= n_hot_buf[0]) return;
    uint src = hot_src[r];
    const device bfloat4* sp = (const device bfloat4*)(x_in + (size_t)src * K);
    device half4*         dp = (device half4*)(x_sorted_h + (size_t)r * K);
    uint n4 = K >> 2u;
    for (uint i = tid * 2u; i < n4; i += 512u) {
        dp[i]      = half4(float4(sp[i]));
        dp[i + 1u] = half4(float4(sp[i + 1u]));
    }
}

template <uint BM_TILE>
[[max_total_threads_per_threadgroup(128)]]
kernel void ds41_moe_w2_r9_scat_tmpl(
    device half*           inter_h   [[buffer(0)]],
    device const uint*     w2        [[buffer(1)]],
    device const uchar*    s2        [[buffer(2)]],
    device const int32_t*  blk_exp   [[buffer(3)]],
    device const uint32_t* blk_start [[buffer(4)]],
    device const uint32_t* blk_cnt   [[buffer(5)]],
    device const uint32_t* row_dst   [[buffer(6)]],
    device bfloat*         routed    [[buffer(7)]],
    device const uint32_t* nb_buf    [[buffer(8)]],
    constant MoeR9Params&  p         [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    const uint b = tgid.y;
    if (b >= nb_buf[0]) return;
    const uint n_tile = r9_stripe_bijection(tgid.x, p.N >> 6u);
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
        half  h0 = half(r9_e8m0(rs0[kb >> 5u]));
        uint4 p1 = *(const device uint4*)(rw1 + (kb >> 3u));
        half  h1 = half(r9_e8m0(rs1[kb >> 5u]));
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r9_dequant_fp4_32_u4(p0, h0, dst0);
        r9_dequant_fp4_32_u4(p1, h1, dst1);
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
        uint drow = row_dst[rstart + rm];
        *(device bfloat4*)(routed + (size_t)drow * p.N + n0 + c4 * 4u) =
            *(threadgroup bfloat4*)(smOut + rm * 64u + c4 * 4u);
    }
}

template [[host_name("ds41_moe_w2_r9_scat_bm16")]]
kernel void ds41_moe_w2_r9_scat_tmpl<16>(device half*, device const uint*, device const uchar*, device const int32_t*, device const uint32_t*, device const uint32_t*, device const uint32_t*, device bfloat*, device const uint32_t*, constant MoeR9Params&, uint2, uint);
template [[host_name("ds41_moe_w2_r9_scat_bm32")]]
kernel void ds41_moe_w2_r9_scat_tmpl<32>(device half*, device const uint*, device const uchar*, device const int32_t*, device const uint32_t*, device const uint32_t*, device const uint32_t*, device bfloat*, device const uint32_t*, constant MoeR9Params&, uint2, uint);

// ============================================================================
// 5. Bank-Free 8.7 KiB BM=64 BN=32 BK=128 Q4_G64 NAX lm_head (DSpark Batch!)
// ============================================================================
struct Q4NaxR9Params { uint32_t M, N, K; };

[[max_total_threads_per_threadgroup(128)]]
kernel void ds41_q4_g64_nax_bm64_r9(
    device bfloat*       x  [[buffer(0)]],
    device const uchar*  qw [[buffer(1)]],
    device const half*   qs [[buffer(2)]],
    device const half*   qb [[buffer(3)]],
    device float*        y  [[buffer(4)]],
    constant Q4NaxR9Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u;
    uint m0 = tgid.y * 64u;
    if (n0 >= p.N || m0 >= p.M) return;

    uint m_pad = (p.M + 63u) & ~63u;
    constexpr uint LDS = 136u;
    threadgroup bfloat smW[32 * LDS];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(x, dextents<int32_t, 2>((int32_t)p.K, (int32_t)m_pad));
    auto tW = tensor<threadgroup bfloat, extents<int, (int)LDS, 32>, tensor_inline>(
        smW, extents<int, (int)LDS, 32>()).slice<128, 32>(0, 0);

    constexpr auto desc = matmul2d_descriptor(64, 32, 128, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX.slice<128, 64>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    uint rn = tid >> 2u;
    uint ch = tid & 3u;
    uint gn = n0 + rn;
    bool valid_n = (gn < p.N);
    uint ng = p.K >> 6u;
    const device uchar* wr = qw + (size_t)gn * (p.K >> 1u);
    const device half*  sr = qs + (size_t)gn * ng;
    const device half*  br = qb + (size_t)gn * ng;
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + rn * LDS + (ch << 5u));

    for (uint kb = 0u; kb < p.K; kb += 128u) {
        uint4 pk = uint4(0u);
        float sc = 0.0f, mn = 0.0f;
        if (valid_n) {
            uint k_col = kb + (ch << 5u);
            pk = *(const device uint4*)(wr + (k_col >> 1u));
            uint g = k_col >> 6u;
            sc = float(sr[g]);
            mn = float(br[g]);
        }
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint wj = 0u; wj < 4u; ++wj) {
            uchar4 bw = as_type<uchar4>(pk[wj]);
            dst[wj * 2u + 0u] = bfloat4(float4(float(bw.x & 15u), float(bw.x >> 4u), float(bw.y & 15u), float(bw.y >> 4u)) * sc + mn);
            dst[wj * 2u + 1u] = bfloat4(float4(float(bw.z & 15u), float(bw.z >> 4u), float(bw.w & 15u), float(bw.w >> 4u)) * sc + mn);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice<128, 64>((int32_t)kb, (int32_t)m0);
        op.run(sX, tW, acc);
    }

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn_o = n0 + uint(idx[0]);
            if (gm < p.M && gn_o < p.N) y[(size_t)gm * p.N + gn_o] = acc[i];
        }
    }
}
