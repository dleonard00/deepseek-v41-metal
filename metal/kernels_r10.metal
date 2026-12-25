// ============================================================================
// kernels_r10.metal — DeepSeek-V4.1-Flash Move 37 Round 10 Production Kernels
//   1. ds41_hc_post_mix_nax_r10:
//      6.0 KiB (4 TGs/core) Single-Pass NAX mHC Expand+Mix (-16.4% mHC & -40 barriers/chunk!)
//   2. ds41_mxfp8_nax_r10_m64_n64_bk64, ds41_woa_nax_r10_m64_n64_bk64,
//      ds41_shared_w13_nax_r10_m64_bk64:
//      9.000 KiB (3 TGs/core) Zero-smOut 4-SG BM=64 BN=64 BK=64 Explicit-NAX
//      MXFP8 Dense GEMMs with In-Register 4-Lane Exact act_quant_fp8_g32!
//      (Wins wq_a+wkv -13.4% @ 4K & unlocks M=129..256 c64 batched verify!)
//   3. 3-Way Concurrent Wave MoE for M=48..256 (c16/c32/c64, ZERO moe_gather_hot!):
//      - ds41_moe_group_3way_r10 (cnt<=4 GEMV | 5..16 BM16 NAX | >=17 BM64 NAX)
//      - ds41_moe_w13_hot16_r10 & ds41_moe_w2_hot16_r10 (8.6 KiB 3-TG Zero-smA Split-K!)
//      - ds41_moe_w13_hot64_r10 & ds41_moe_w2_hot64_r10 (9.0 KiB 3-TG Direct-Gather!)
//   4. ds41_q4_g64_nax_r10_4kb:
//      Zero-smX 4.35 KiB (4 TGs/core) 4-SG BM=64 BN=32 BK=64 Explicit-NAX Q4 DSpark lm_head!
//   5. Single-Dispatch Batched Ragged 3D Kernels (c2..c64, kills 3,000+ dispatches/step!):
//      - ds41_dspark_kv_append_ragged_r10, ds41_dspark_attn_ragged_r10,
//        ds41_conf_head_batch_r10, ds41_qkv_prep_ragged_r10, ds41_csa2_direct_ragged_r10
// ============================================================================
#define DS41_NO_FIRST_TOUCH_KERNEL
#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

inline short2 r10_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm);
}

inline uint r10_stripe_bijection(uint tid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tid;
    const uint q = num_tiles / S;
    const uint r = num_tiles - q * S;
    const uint col = tid % S;
    const uint row = tid / S;
    return col * q + min(col, r) + row;
}

inline float r10_e8m0(uchar s) {
    return (s == 0u) ? 0x1p-127f : as_type<float>((uint)s << 23u);
}

inline float r10_e4m3(uchar b) {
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

inline float r10_round_e4m3(float v) {
    const float a = min(fabs(v), 448.0f);
    const int step_e = max(int((as_type<uint>(a) >> 23u) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_e + 127) << 23u);
    const float q = min(rint(a / step) * step, 448.0f);
    return (v < 0.0f) ? -q : q;
}

inline bfloat r10_act_quant_fp8_sg(float v) {
    const float amax = max(simd_max(fabs(v)), 1e-4f);
    const uint sb = as_type<uint>(amax * (1.0f / 448.0f));
    const int se = int((sb >> 23u) & 0xFFu) - 127 + int((sb & 0x7FFFFFu) != 0u);
    const float scale = as_type<float>(uint(se + 127) << 23u);
    const float scaled = clamp(v / scale, -448.0f, 448.0f);
    const float q = r10_round_e4m3(scaled);
    return bfloat(q * scale);
}

inline float r10_act_quant_fp8_val(float v, float scale, float inv_scale) {
    const float scaled = clamp(v * inv_scale, -448.0f, 448.0f);
    return r10_round_e4m3(scaled) * scale;
}

// Exact 32-col act_quant_fp8_g32 across the 4 lanes (lane, lane^1, lane^8, lane^9) holding one NAX row!
inline void r10_quant_fp8_row_4lane(float4 v0, float4 v1, thread bfloat4& q0, thread bfloat4& q1) {
    float4 a0 = fabs(v0), a1 = fabs(v1);
    float am = max(max(max(a0.x, a0.y), max(a0.z, a0.w)),
                   max(max(a1.x, a1.y), max(a1.z, a1.w)));
    am = max(am, simd_shuffle_xor(am, 1u));
    am = max(am, simd_shuffle_xor(am, 8u));
    am = max(am, 1e-4f);
    const uint sb = as_type<uint>(am * (1.0f / 448.0f));
    const int se = int((sb >> 23u) & 0xFFu) - 127 + int((sb & 0x7FFFFFu) != 0u);
    const float scale = as_type<float>(uint(se + 127) << 23u);
    const float inv_scale = 1.0f / scale;
    q0 = bfloat4(
        bfloat(r10_act_quant_fp8_val(v0.x, scale, inv_scale)),
        bfloat(r10_act_quant_fp8_val(v0.y, scale, inv_scale)),
        bfloat(r10_act_quant_fp8_val(v0.z, scale, inv_scale)),
        bfloat(r10_act_quant_fp8_val(v0.w, scale, inv_scale))
    );
    q1 = bfloat4(
        bfloat(r10_act_quant_fp8_val(v1.x, scale, inv_scale)),
        bfloat(r10_act_quant_fp8_val(v1.y, scale, inv_scale)),
        bfloat(r10_act_quant_fp8_val(v1.z, scale, inv_scale)),
        bfloat(r10_act_quant_fp8_val(v1.w, scale, inv_scale))
    );
}

inline void r10_dequant_fp4_32_h(uint4 p4, half sh, threadgroup uint4* dst4) {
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

inline half4 r10_unpack_q4_lo4_h(uint w) {
    ushort4 u = ushort4(w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu);
    return as_type<half4>(u | ushort4(0x6400u)) - half4(1024.0h);
}
inline half4 r10_unpack_q4_hi4_h(uint w) {
    ushort4 u = ushort4((w >> 16) & 0xFu, (w >> 20) & 0xFu, (w >> 24) & 0xFu, (w >> 28) & 0xFu);
    return as_type<half4>(u | ushort4(0x6400u)) - half4(1024.0h);
}

template <typename T>
inline void r10_load_a_dev(thread T& pa, device const bfloat* r0, device const bfloat* r1) {
    const bfloat4 a0 = *(device const bfloat4*)(r0);
    const bfloat4 a1 = *(device const bfloat4*)(r1);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j]     = a0[j];
        pa[4 + j] = a1[j];
    }
}

template <typename T>
inline void r10_load_a_dev_h(thread T& pa, device const half* r0, device const half* r1) {
    const half4 a0 = *(device const half4*)(r0);
    const half4 a1 = *(device const half4*)(r1);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j]     = a0[j];
        pa[4 + j] = a1[j];
    }
}

template <typename T>
inline void r10_load_b_tg_off(thread T& pb, threadgroup const bfloat* Ws, int stride, int row_off, int koff, short2 home) {
    const int k0 = koff + home.x;
    const bfloat4 b0 = *(threadgroup const bfloat4*)(Ws + (row_off + home.y)      * stride + k0);
    const bfloat4 b1 = *(threadgroup const bfloat4*)(Ws + (row_off + home.y + 8)  * stride + k0);
    const bfloat4 b2 = *(threadgroup const bfloat4*)(Ws + (row_off + home.y + 16) * stride + k0);
    const bfloat4 b3 = *(threadgroup const bfloat4*)(Ws + (row_off + home.y + 24) * stride + k0);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pb[0 + j]  = b0[j];
        pb[4 + j]  = b1[j];
        pb[8 + j]  = b2[j];
        pb[12 + j] = b3[j];
    }
}

template <typename T>
inline void r10_load_b_tg_off_h(thread T& pb, threadgroup const half* Ws, int stride, int row_off, int koff, short2 home) {
    const int k0 = koff + home.x;
    const half4 b0 = *(threadgroup const half4*)(Ws + (row_off + home.y)      * stride + k0);
    const half4 b1 = *(threadgroup const half4*)(Ws + (row_off + home.y + 8)  * stride + k0);
    const half4 b2 = *(threadgroup const half4*)(Ws + (row_off + home.y + 16) * stride + k0);
    const half4 b3 = *(threadgroup const half4*)(Ws + (row_off + home.y + 24) * stride + k0);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pb[0 + j]  = b0[j];
        pb[4 + j]  = b1[j];
        pb[8 + j]  = b2[j];
        pb[12 + j] = b3[j];
    }
}

// ============================================================================
// 1. 6.0 KiB Single-Pass NAX mHC Expand+Mix (-16.4% mHC & -40 barriers/chunk!)
// ============================================================================
struct HCPostMixR10Params {
    uint32_t M;
    uint32_t H;
    float norm_eps;
    float hc_eps;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void ds41_hc_post_mix_nax_r10(
    device const bfloat* sub       [[buffer(0)]],
    device const bfloat* h_in      [[buffer(1)]],
    device const float*  post_in   [[buffer(2)]],
    device const float*  comb_in   [[buffer(3)]],
    device bfloat*       h_out     [[buffer(4)]],
    device const float*  next_fn   [[buffer(5)]],
    device const float*  next_sc   [[buffer(6)]],
    device const float*  next_base [[buffer(7)]],
    device float*        out_pre   [[buffer(8)]],
    device float*        out_post  [[buffer(9)]],
    device float*        out_comb  [[buffer(10)]],
    constant HCPostMixR10Params& p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint m0 = tgid * 16u;
    if (m0 >= p.M) return;
    const uint m_cnt = min(16u, p.M - m0);
    const uint H  = p.H;
    const uint H4 = H >> 2u;
    const uint K  = H * 4u;

    const uint b_l = tid >> 3u;
    const uint c4  = tid & 7u;
    const uint my_m = m0 + b_l;
    const bool m_ok = (b_l < m_cnt);

    float pf0 = 0.0f, pf1 = 0.0f, pf2 = 0.0f, pf3 = 0.0f;
    float c00=0,c01=0,c02=0,c03=0, c10=0,c11=0,c12=0,c13=0,
          c20=0,c21=0,c22=0,c23=0, c30=0,c31=0,c32=0,c33=0;
    if (m_ok) {
        device const float* pfp = post_in + (size_t)my_m * 4u;
        device const float* cfp = comb_in + (size_t)my_m * 16u;
        pf0 = pfp[0]; pf1 = pfp[1]; pf2 = pfp[2]; pf3 = pfp[3];
        c00 = cfp[0];  c01 = cfp[1];  c02 = cfp[2];  c03 = cfp[3];
        c10 = cfp[4];  c11 = cfp[5];  c12 = cfp[6];  c13 = cfp[7];
        c20 = cfp[8];  c21 = cfp[9];  c22 = cfp[10]; c23 = cfp[11];
        c30 = cfp[12]; c31 = cfp[13]; c32 = cfp[14]; c33 = cfp[15];
    }

    threadgroup float smBuf[4 * 16 * 24]; // 6,144 B
    threadgroup float smSS[16];           // 64 B
    threadgroup bfloat* smX = (threadgroup bfloat*)smBuf;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa  = mma_op.get_left_input_cooperative_tensor<bfloat, half, float>();
    auto hi  = mma_op.get_right_input_cooperative_tensor<bfloat, half, float>();
    auto lo  = mma_op.get_right_input_cooperative_tensor<bfloat, half, float>();
    auto acc_hi = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(hi)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) acc_hi[i] = 0.0f;
    auto acc_lo = acc_hi;

    const short2 home = r10_frag_home(lane);
    const size_t fn_sg_off = (size_t)sg * H + (size_t)home.x;
    device const float* fn0 = next_fn + (size_t)(home.y + 0)  * K + fn_sg_off;
    device const float* fn1 = next_fn + (size_t)(home.y + 8)  * K + fn_sg_off;
    device const float* fn2 = next_fn + (size_t)(home.y + 16) * K + fn_sg_off;

    device const bfloat4* sub_base = ((device const bfloat4*)sub)   + (size_t)my_m * H4;
    device const bfloat4* hin_base = ((device const bfloat4*)h_in)  + (size_t)my_m * 4u * H4;
    device bfloat4*       hou_base = ((device bfloat4*)h_out)       + (size_t)my_m * 4u * H4;

    float acc_ss = 0.0f;
    const uint sm_off = b_l * 36u + c4 * 4u;
    const uint n_steps = H >> 5u;

    for (uint step = 0u; step < n_steps; ++step) {
        const uint h4 = step * 8u + c4;
        if (step > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m_ok) {
            const float4 sv = float4(sub_base[h4]);
            const float4 v0 = float4(hin_base[0u * H4 + h4]);
            const float4 v1 = float4(hin_base[1u * H4 + h4]);
            const float4 v2 = float4(hin_base[2u * H4 + h4]);
            const float4 v3 = float4(hin_base[3u * H4 + h4]);

            const bfloat4 y0 = bfloat4(fma(v3, c30, fma(v2, c20, fma(v1, c10, fma(v0, c00, sv * pf0)))));
            const bfloat4 y1 = bfloat4(fma(v3, c31, fma(v2, c21, fma(v1, c11, fma(v0, c01, sv * pf1)))));
            const bfloat4 y2 = bfloat4(fma(v3, c32, fma(v2, c22, fma(v1, c12, fma(v0, c02, sv * pf2)))));
            const bfloat4 y3 = bfloat4(fma(v3, c33, fma(v2, c23, fma(v1, c13, fma(v0, c03, sv * pf3)))));

            hou_base[0u * H4 + h4] = y0;
            hou_base[1u * H4 + h4] = y1;
            hou_base[2u * H4 + h4] = y2;
            hou_base[3u * H4 + h4] = y3;

            const float4 fy0 = float4(y0), fy1 = float4(y1), fy2 = float4(y2), fy3 = float4(y3);
            acc_ss += dot(fy0, fy0) + dot(fy1, fy1) + dot(fy2, fy2) + dot(fy3, fy3);

            *(threadgroup bfloat4*)(smX + 0u * 576u + sm_off) = y0;
            *(threadgroup bfloat4*)(smX + 1u * 576u + sm_off) = y1;
            *(threadgroup bfloat4*)(smX + 2u * 576u + sm_off) = y2;
            *(threadgroup bfloat4*)(smX + 3u * 576u + sm_off) = y3;
        } else {
            const bfloat4 z4 = bfloat4(bfloat(0.0f));
            *(threadgroup bfloat4*)(smX + 0u * 576u + sm_off) = z4;
            *(threadgroup bfloat4*)(smX + 1u * 576u + sm_off) = z4;
            *(threadgroup bfloat4*)(smX + 2u * 576u + sm_off) = z4;
            *(threadgroup bfloat4*)(smX + 3u * 576u + sm_off) = z4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_col = step * 32u;
        const threadgroup bfloat* sm_sg = smX + sg * 576u;
        #pragma clang loop unroll(full)
        for (int kk = 0; kk < 32; kk += 16) {
            const bfloat4 a0 = *(const threadgroup bfloat4*)(sm_sg + (home.y + 0) * 36 + kk + home.x);
            const bfloat4 a1 = *(const threadgroup bfloat4*)(sm_sg + (home.y + 8) * 36 + kk + home.x);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                pa[j]     = a0[j];
                pa[4 + j] = a1[j];
            }
            const float4 f0 = (*(device const float4*)(fn0 + k_col + kk)) * 32.0f;
            const float4 f1 = (*(device const float4*)(fn1 + k_col + kk)) * 32.0f;
            const float4 f2 = (*(device const float4*)(fn2 + k_col + kk)) * 32.0f;
            const half4 t0 = half4(f0), r0 = half4((f0 - float4(t0)) * 32.0f);
            const half4 t1 = half4(f1), r1 = half4((f1 - float4(t1)) * 32.0f);
            const half4 t2 = half4(f2), r2 = half4((f2 - float4(t2)) * 32.0f);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                hi[0 + j]  = t0[j]; lo[0 + j]  = r0[j];
                hi[4 + j]  = t1[j]; lo[4 + j]  = r1[j];
                hi[8 + j]  = t2[j]; lo[8 + j]  = r2[j];
                hi[12 + j] = 0.0h;  lo[12 + j] = 0.0h;
            }
            mma_op.run(pa, lo, acc_lo);
            mma_op.run(pa, hi, acc_hi);
        }
    }

    acc_ss += simd_shuffle_xor(acc_ss, 1u);
    acc_ss += simd_shuffle_xor(acc_ss, 2u);
    acc_ss += simd_shuffle_xor(acc_ss, 4u);
    if (c4 == 0u) smSS[b_l] = acc_ss;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* smOut = smBuf + sg * 384u;
    const uint col0 = (uint)home.x;
    const uint col1 = col0 + 16u;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const uint rr = (uint)(home.y + i * 8);
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            smOut[rr * 24u + col0 + (uint)j] = acc_hi[i * 4 + j] + acc_lo[i * 4 + j] * (1.0f / 32.0f);
            if (col1 + (uint)j < 24u) {
                smOut[rr * 24u + col1 + (uint)j] = acc_hi[8 + i * 4 + j] + acc_lo[8 + i * 4 + j] * (1.0f / 32.0f);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sc0 = next_sc[0], sc1 = next_sc[1], sc2 = next_sc[2];
    for (uint bt = sg; bt < m_cnt; bt += 4u) {
        const uint m = m0 + bt;
        float sum_v = 0.0f;
        if (lane < 24u) {
            const uint idx = bt * 24u + lane;
            sum_v = (smBuf[0u * 384u + idx] + smBuf[1u * 384u + idx]
                   + smBuf[2u * 384u + idx] + smBuf[3u * 384u + idx]) * (1.0f / 32.0f);
        }
        const float rms = rsqrt(smSS[bt] / float(K) + p.norm_eps);
        const float m_pre  = simd_shuffle(sum_v, lane);
        const float m_post = simd_shuffle(sum_v, lane + 4u);
        const float m_comb = simd_shuffle(sum_v, lane + 8u);
        if (lane < 4u) {
            out_pre[(size_t)m * 4u + lane]  = sigmoid_f32(m_pre * rms * sc0 + next_base[lane]) + p.hc_eps;
            out_post[(size_t)m * 4u + lane] = 2.0f * sigmoid_f32(m_post * rms * sc1 + next_base[lane + 4u]);
        }
        float val = (lane < 16u) ? (m_comb * rms * sc2 + next_base[8u + lane]) : 0.0f;
        const uint r  = lane >> 2u;
        const uint cc = lane & 3u;
        float rmax = val;
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
        float ex = (lane < 16u) ? metal::precise::exp(val - rmax) : 0.0f;
        float rsum = ex;
        rsum += simd_shuffle_xor(rsum, 1u);
        rsum += simd_shuffle_xor(rsum, 2u);
        val = (lane < 16u) ? (ex / rsum + p.hc_eps) : 0.0f;
        for (int it = 0; it < 20; ++it) {
            if (it > 0) {
                float rs = simd_shuffle(val, r * 4u + 0u)
                         + simd_shuffle(val, r * 4u + 1u)
                         + simd_shuffle(val, r * 4u + 2u)
                         + simd_shuffle(val, r * 4u + 3u) + p.hc_eps;
                val /= rs;
            }
            float cs = simd_shuffle(val, 0u * 4u + cc)
                     + simd_shuffle(val, 1u * 4u + cc)
                     + simd_shuffle(val, 2u * 4u + cc)
                     + simd_shuffle(val, 3u * 4u + cc) + p.hc_eps;
            val /= cs;
        }
        if (lane < 16u) out_comb[(size_t)m * 16u + lane] = val;
    }
}

// ============================================================================
// 2. 9.000 KiB (3 TGs/Core) Zero-smOut 4-SG BM=64 BN=64 BK=64 Explicit-NAX
//    MXFP8 Dense GEMMs (standard, grouped wo_a + quant, shared_w13 + quant!)
// ============================================================================
struct NaxGemmR10Params { uint32_t M, N, K; };
struct SharedW13R10Params { uint32_t M, N, K; float swiglu_limit; };

[[max_total_threads_per_threadgroup(128)]]
kernel void ds41_mxfp8_nax_r10_m64_n64_bk64(
    device const bfloat* x [[buffer(0)]],
    device const uint*   w [[buffer(1)]],
    device const uchar*  s [[buffer(2)]],
    device bfloat*       y [[buffer(3)]],
    constant NaxGemmR10Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ng   [[threadgroups_per_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint n0 = r10_stripe_bijection(tgid.x, ng.x) * 64u;
    const uint m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint tm = sg * 16u;
    const int live = clamp(int(p.M) - int(m0 + tm), 0, 16);
    const short2 home = r10_frag_home(lane);

    const uint r0 = m0 + tm + uint(min((int)home.y, max(live - 1, 0)));
    const uint r1 = m0 + tm + uint(min((int)home.y + 8, max(live - 1, 0)));
    device const bfloat* ar0 = x + (size_t)r0 * p.K + (uint)home.x;
    device const bfloat* ar1 = x + (size_t)r1 * p.K + (uint)home.x;

    threadgroup bfloat Ws[64 * 72];

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0[i] = 0.0f; c1[i] = 0.0f; }

    const uint kw = p.K >> 2u;
    const uint ks = p.K >> 5u;
    const uint n_blk = p.K >> 6u;
    const uint rl = tid >> 1u;
    const uint hc = tid & 1u;
    const uint rw = n0 + rl;
    const bool ok_w = (rw < p.N);
    device const uint*  w_row = w + (size_t)rw * kw + (hc << 3u);
    device const uchar* s_row = s + (size_t)rw * ks + hc;
    threadgroup bfloat4* ws_dst = (threadgroup bfloat4*)(Ws + rl * 72u + (hc << 5u));

    uint4 v0 = uint4(0u), v1 = uint4(0u);
    float sc = 0.0f;
    if (ok_w) {
        v0 = *(device const uint4*)(w_row);
        v1 = *(device const uint4*)(w_row + 4u);
        sc = ue8m0_to_float_x256(s_row[0]);
    }

    for (uint b = 0u; b < n_blk; ++b) {
        if (ok_w) {
            ws_dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(v0.x) * sc);
            ws_dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(v0.y) * sc);
            ws_dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(v0.z) * sc);
            ws_dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(v0.w) * sc);
            ws_dst[4] = bfloat4(fp8x4_e4m3_scaled_2m8(v1.x) * sc);
            ws_dst[5] = bfloat4(fp8x4_e4m3_scaled_2m8(v1.y) * sc);
            ws_dst[6] = bfloat4(fp8x4_e4m3_scaled_2m8(v1.z) * sc);
            ws_dst[7] = bfloat4(fp8x4_e4m3_scaled_2m8(v1.w) * sc);
        } else {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) ws_dst[j] = bfloat4(bfloat(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint bn = b + 1u;
        if (bn < n_blk && ok_w) {
            const uint wo = bn << 4u;
            v0 = *(device const uint4*)(w_row + wo);
            v1 = *(device const uint4*)(w_row + wo + 4u);
            sc = ue8m0_to_float_x256(s_row[bn << 1u]);
        }

        if (live > 0) {
            const uint kb0 = b << 6u;
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 64; kk += 16) {
                r10_load_a_dev(pa, ar0 + kb0 + (uint)kk, ar1 + kb0 + (uint)kk);
                r10_load_b_tg_off(pb, Ws, 72, 0, kk, home);
                mma_op.run(pa, pb, c0);
                r10_load_b_tg_off(pb, Ws, 72, 32, kk, home);
                mma_op.run(pa, pb, c1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live > 0) {
        const uint col00 = n0 + (uint)home.x;
        const uint col01 = col00 + 16u;
        const uint col10 = n0 + 32u + (uint)home.x;
        const uint col11 = col10 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = (int)home.y + i * 8;
            if (rr < live) {
                const size_t ro = (size_t)(m0 + tm + (uint)rr) * p.N;
                if (col00 + 4u <= p.N) *(device bfloat4*)(y + ro + col00) = bfloat4(bfloat(c0[i*4+0]), bfloat(c0[i*4+1]), bfloat(c0[i*4+2]), bfloat(c0[i*4+3]));
                if (col01 + 4u <= p.N) *(device bfloat4*)(y + ro + col01) = bfloat4(bfloat(c0[8+i*4+0]), bfloat(c0[8+i*4+1]), bfloat(c0[8+i*4+2]), bfloat(c0[8+i*4+3]));
                if (col10 + 4u <= p.N) *(device bfloat4*)(y + ro + col10) = bfloat4(bfloat(c1[i*4+0]), bfloat(c1[i*4+1]), bfloat(c1[i*4+2]), bfloat(c1[i*4+3]));
                if (col11 + 4u <= p.N) *(device bfloat4*)(y + ro + col11) = bfloat4(bfloat(c1[8+i*4+0]), bfloat(c1[8+i*4+1]), bfloat(c1[8+i*4+2]), bfloat(c1[8+i*4+3]));
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void ds41_woa_nax_r10_m64_n64_bk64(
    device const bfloat* x   [[buffer(0)]],
    device const uint*   w   [[buffer(1)]],
    device const uchar*  s   [[buffer(2)]],
    device bfloat*       y_q [[buffer(3)]],
    constant NaxGemmR10Params& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint n0  = tgid.x * 64u;
    const uint m0  = tgid.y * 64u;
    const uint grp = tgid.z;
    if (m0 >= p.M || n0 >= 1024u || grp >= 8u) return;

    const uint tm = sg * 16u;
    const int live = clamp(int(p.M) - int(m0 + tm), 0, 16);
    const short2 home = r10_frag_home(lane);

    const uint r0 = m0 + tm + uint(min((int)home.y, max(live - 1, 0)));
    const uint r1 = m0 + tm + uint(min((int)home.y + 8, max(live - 1, 0)));
    device const bfloat* ar0 = x + (size_t)r0 * 32768u + (size_t)grp * 4096u + (uint)home.x;
    device const bfloat* ar1 = x + (size_t)r1 * 32768u + (size_t)grp * 4096u + (uint)home.x;

    threadgroup bfloat Ws[64 * 72];

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0[i] = 0.0f; c1[i] = 0.0f; }

    const uint rl = tid >> 1u;
    const uint hc = tid & 1u;
    const uint gn = grp * 1024u + n0 + rl;
    device const uint*  w_row = w + (size_t)gn * 1024u + (hc << 3u);
    device const uchar* s_row = s + (size_t)gn * 128u + hc;
    threadgroup bfloat4* ws_dst = (threadgroup bfloat4*)(Ws + rl * 72u + (hc << 5u));

    uint4 v0 = *(device const uint4*)(w_row);
    uint4 v1 = *(device const uint4*)(w_row + 4u);
    float sc = ue8m0_to_float_x256(s_row[0]);

    for (uint b = 0u; b < 64u; ++b) {
        ws_dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(v0.x) * sc);
        ws_dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(v0.y) * sc);
        ws_dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(v0.z) * sc);
        ws_dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(v0.w) * sc);
        ws_dst[4] = bfloat4(fp8x4_e4m3_scaled_2m8(v1.x) * sc);
        ws_dst[5] = bfloat4(fp8x4_e4m3_scaled_2m8(v1.y) * sc);
        ws_dst[6] = bfloat4(fp8x4_e4m3_scaled_2m8(v1.z) * sc);
        ws_dst[7] = bfloat4(fp8x4_e4m3_scaled_2m8(v1.w) * sc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint bn = b + 1u;
        if (bn < 64u) {
            const uint wo = bn << 4u;
            v0 = *(device const uint4*)(w_row + wo);
            v1 = *(device const uint4*)(w_row + wo + 4u);
            sc = ue8m0_to_float_x256(s_row[bn << 1u]);
        }

        if (live > 0) {
            const uint kb0 = b << 6u;
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 64; kk += 16) {
                r10_load_a_dev(pa, ar0 + kb0 + (uint)kk, ar1 + kb0 + (uint)kk);
                r10_load_b_tg_off(pb, Ws, 72, 0, kk, home);
                mma_op.run(pa, pb, c0);
                r10_load_b_tg_off(pb, Ws, 72, 32, kk, home);
                mma_op.run(pa, pb, c1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live > 0) {
        const uint col00 = grp * 1024u + n0 + (uint)home.x;
        const uint col01 = col00 + 16u;
        const uint col10 = grp * 1024u + n0 + 32u + (uint)home.x;
        const uint col11 = col10 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = (int)home.y + i * 8;
            float4 a0 = float4(bfloat4(bfloat(c0[i*4+0]), bfloat(c0[i*4+1]), bfloat(c0[i*4+2]), bfloat(c0[i*4+3])));
            float4 a1 = float4(bfloat4(bfloat(c0[8+i*4+0]), bfloat(c0[8+i*4+1]), bfloat(c0[8+i*4+2]), bfloat(c0[8+i*4+3])));
            bfloat4 q0, q1;
            r10_quant_fp8_row_4lane(a0, a1, q0, q1);
            float4 b0 = float4(bfloat4(bfloat(c1[i*4+0]), bfloat(c1[i*4+1]), bfloat(c1[i*4+2]), bfloat(c1[i*4+3])));
            float4 b1 = float4(bfloat4(bfloat(c1[8+i*4+0]), bfloat(c1[8+i*4+1]), bfloat(c1[8+i*4+2]), bfloat(c1[8+i*4+3])));
            bfloat4 q2, q3;
            r10_quant_fp8_row_4lane(b0, b1, q2, q3);
            if (rr < live) {
                const size_t ro = (size_t)(m0 + tm + (uint)rr) * 8192u;
                *(device bfloat4*)(y_q + ro + col00) = q0;
                *(device bfloat4*)(y_q + ro + col01) = q1;
                *(device bfloat4*)(y_q + ro + col10) = q2;
                *(device bfloat4*)(y_q + ro + col11) = q3;
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void ds41_shared_w13_nax_r10_m64_bk64(
    device const bfloat* x     [[buffer(0)]],
    device const uint*   w1    [[buffer(1)]],
    device const uchar*  s1    [[buffer(2)]],
    device const uint*   w3    [[buffer(3)]],
    device const uchar*  s3    [[buffer(4)]],
    device bfloat*       out_q [[buffer(5)]],
    constant SharedW13R10Params& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ng   [[threadgroups_per_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint n0 = r10_stripe_bijection(tgid.x, ng.x) * 32u;
    const uint m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint tm = sg * 16u;
    const int live = clamp(int(p.M) - int(m0 + tm), 0, 16);
    const short2 home = r10_frag_home(lane);

    const uint r0 = m0 + tm + uint(min((int)home.y, max(live - 1, 0)));
    const uint r1 = m0 + tm + uint(min((int)home.y + 8, max(live - 1, 0)));
    device const bfloat* ar0 = x + (size_t)r0 * p.K + (uint)home.x;
    device const bfloat* ar1 = x + (size_t)r1 * p.K + (uint)home.x;

    threadgroup bfloat Ws[64 * 72];

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cg = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto cu = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { cg[i] = 0.0f; cu[i] = 0.0f; }

    const uint kw = p.K >> 2u;
    const uint ks = p.K >> 5u;
    const uint n_blk = p.K >> 6u;
    const uint rn = tid >> 2u;
    const uint hc = (tid >> 1u) & 1u;
    const uint is3 = tid & 1u;
    const uint gn = n0 + rn;
    device const uint*  w_row = (is3 ? w3 : w1) + (size_t)gn * kw + (hc << 3u);
    device const uchar* s_row = (is3 ? s3 : s1) + (size_t)gn * ks + hc;
    threadgroup bfloat4* ws_dst = (threadgroup bfloat4*)(Ws + (is3 * 32u + rn) * 72u + (hc << 5u));

    uint4 v0 = *(device const uint4*)(w_row);
    uint4 v1 = *(device const uint4*)(w_row + 4u);
    float sc = ue8m0_to_float_x256(s_row[0]);

    for (uint b = 0u; b < n_blk; ++b) {
        ws_dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(v0.x) * sc);
        ws_dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(v0.y) * sc);
        ws_dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(v0.z) * sc);
        ws_dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(v0.w) * sc);
        ws_dst[4] = bfloat4(fp8x4_e4m3_scaled_2m8(v1.x) * sc);
        ws_dst[5] = bfloat4(fp8x4_e4m3_scaled_2m8(v1.y) * sc);
        ws_dst[6] = bfloat4(fp8x4_e4m3_scaled_2m8(v1.z) * sc);
        ws_dst[7] = bfloat4(fp8x4_e4m3_scaled_2m8(v1.w) * sc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint bn = b + 1u;
        if (bn < n_blk) {
            const uint wo = bn << 4u;
            v0 = *(device const uint4*)(w_row + wo);
            v1 = *(device const uint4*)(w_row + wo + 4u);
            sc = ue8m0_to_float_x256(s_row[bn << 1u]);
        }

        if (live > 0) {
            const uint kb0 = b << 6u;
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 64; kk += 16) {
                r10_load_a_dev(pa, ar0 + kb0 + (uint)kk, ar1 + kb0 + (uint)kk);
                r10_load_b_tg_off(pb, Ws, 72, 0, kk, home);
                mma_op.run(pa, pb, cg);
                r10_load_b_tg_off(pb, Ws, 72, 32, kk, home);
                mma_op.run(pa, pb, cu);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live > 0) {
        auto swiglu_bf = [&](float g, float u) -> float {
            g = float(bfloat(g));
            u = float(bfloat(u));
            if (p.swiglu_limit > 0.0f) {
                g = min(g, p.swiglu_limit);
                u = clamp(u, -p.swiglu_limit, p.swiglu_limit);
            }
            float neg_sig = 1.0f / (1.0f + metal::precise::exp(fabs(g)));
            float sig = (g < 0.0f) ? neg_sig : (1.0f - neg_sig);
            return float(bfloat((g * sig) * u));
        };
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = (int)home.y + i * 8;
            float4 s0 = float4(swiglu_bf(cg[i*4+0], cu[i*4+0]), swiglu_bf(cg[i*4+1], cu[i*4+1]),
                               swiglu_bf(cg[i*4+2], cu[i*4+2]), swiglu_bf(cg[i*4+3], cu[i*4+3]));
            float4 s1 = float4(swiglu_bf(cg[8+i*4+0], cu[8+i*4+0]), swiglu_bf(cg[8+i*4+1], cu[8+i*4+1]),
                               swiglu_bf(cg[8+i*4+2], cu[8+i*4+2]), swiglu_bf(cg[8+i*4+3], cu[8+i*4+3]));
            bfloat4 q0, q1;
            r10_quant_fp8_row_4lane(s0, s1, q0, q1);
            if (rr < live) {
                const size_t ro = (size_t)(m0 + tm + (uint)rr) * p.N;
                *(device bfloat4*)(out_q + ro + col0) = q0;
                *(device bfloat4*)(out_q + ro + col1) = q1;
            }
        }
    }
}

// ============================================================================
// 3. 3-Way Concurrent Wave MoE for M=48..256 (c16/c32/c64, ZERO moe_gather_hot!)
//    - Bucket 0 (cnt <= 4):      coalesced GEMV (p_moe_w13_c / p_moe_w2_c)
//    - Bucket 1 (5 <= cnt <= 16): 8.6 KiB 3-TG Zero-smA Split-K Direct-Gather BM16 NAX!
//    - Bucket 2 (cnt >= 17):      9.0 KiB 3-TG Direct-Gather BM64 NAX!
//    Uses 2048 offset for hot pair arrays (safe for M_tot <= 256, 256*6 = 1536 < 2048!)
// ============================================================================
struct MoE3WayR10Params {
    uint32_t M, topk, n_experts;
    uint32_t n_tiles_w13_sm, n_tiles_w2_sm;
    uint32_t n_tiles_w13_hi, n_tiles_w2_hi;
    uint32_t hot_thresh; // 5
};

struct MoEHotR10Params {
    uint32_t N, K;
    float swiglu_limit;
    uint32_t _pad;
};

kernel void ds41_moe_group_3way_r10(
    device const int32_t* topk_ids     [[buffer(0)]],
    device uint32_t*      n_uniq_out   [[buffer(1)]], // [0]=n_sm, [1]=n_h16, [2]=n_h64, [3]=n_hot_rows
    device int32_t*       uniq_exp     [[buffer(2)]], // [0..511]=sm, [512..1023]=h16, [1024..1535]=h64
    device uint32_t*      uniq_start   [[buffer(3)]],
    device uint32_t*      uniq_cnt     [[buffer(4)]],
    device uint32_t*      pair_tok     [[buffer(5)]], // [0..2047]=sm, [2048..4095]=hot
    device uint32_t*      pair_slot    [[buffer(6)]], // [0..2047]=sm(0..topk-1), [2048..4095]=hot(orig flat idx)
    device uint32_t*      indirect_w13 [[buffer(7)]], // [0]=sm, [4]=h16, [8]=h64
    device uint32_t*      indirect_w2  [[buffer(8)]], // [0]=sm, [4]=h16, [8]=h64
    constant MoE3WayR10Params& p       [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint cnts[384];
    threadgroup uint offs[384];
    threadgroup uchar is_hot[384];
    for (uint e = tid; e < 384u; e += 256u) { cnts[e] = 0u; is_hot[e] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total = p.M * p.topk;
    for (uint i = tid; i < total; i += 256u) {
        int e = topk_ids[i];
        if (e >= 0 && e < int(p.n_experts)) {
            atomic_fetch_add_explicit((threadgroup atomic_uint*)&cnts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint n_sm = 0u, n_h16 = 0u, n_h64 = 0u;
        uint pos_sm = 0u, pos_hot = 0u;
        for (uint e = 0u; e < p.n_experts; ++e) {
            uint c = cnts[e];
            if (c == 0u) continue;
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
                if (c <= 16u) {
                    uint sl = 512u + n_h16;
                    uniq_exp[sl]   = int32_t(e);
                    uniq_start[sl] = cur;
                    uniq_cnt[sl]   = c;
                    ++n_h16;
                } else {
                    while (rem > 0u) {
                        uint take = min(rem, 64u);
                        uint sl = 1024u + n_h64;
                        uniq_exp[sl]   = int32_t(e);
                        uniq_start[sl] = cur;
                        uniq_cnt[sl]   = take;
                        ++n_h64;
                        cur += take;
                        rem -= take;
                    }
                }
                pos_hot += c;
            }
        }
        n_uniq_out[0] = n_sm;
        n_uniq_out[1] = n_h16;
        n_uniq_out[2] = n_h64;
        n_uniq_out[3] = pos_hot;

        indirect_w13[0] = (n_sm  > 0u) ? p.n_tiles_w13_sm : 1u; indirect_w13[1] = max(n_sm,  1u); indirect_w13[2] = 1u;
        indirect_w13[4] = (n_h16 > 0u) ? p.n_tiles_w13_hi : 1u; indirect_w13[5] = max(n_h16, 1u); indirect_w13[6] = 1u;
        indirect_w13[8] = (n_h64 > 0u) ? p.n_tiles_w13_hi : 1u; indirect_w13[9] = max(n_h64, 1u); indirect_w13[10]= 1u;

        indirect_w2[0] = (n_sm  > 0u) ? p.n_tiles_w2_sm : 1u; indirect_w2[1] = max(n_sm,  1u); indirect_w2[2] = 1u;
        indirect_w2[4] = (n_h16 > 0u) ? p.n_tiles_w2_hi : 1u; indirect_w2[5] = max(n_h16, 1u); indirect_w2[6] = 1u;
        indirect_w2[8] = (n_h64 > 0u) ? p.n_tiles_w2_hi : 1u; indirect_w2[9] = max(n_h64, 1u); indirect_w2[10]= 1u;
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
                pair_tok[2048u + pos]  = i / p.topk;
                pair_slot[2048u + pos] = i;
            }
        }
    }
}

// 8.625 KiB (3 TGs/Core!) Zero-smA Split-K Direct-Gather 4-SG BM=16 MXFP4 MoE W13!
// sg 0,2 -> W1 (kk 0,16 / 32,48); sg 1,3 -> W3 (kk 0,16 / 32,48) -> reduces in sm.f!
[[max_total_threads_per_threadgroup(128)]]
kernel void ds41_moe_w13_hot16_r10(
    device const bfloat*   x_unsorted [[buffer(0)]],
    device const uint*     w1         [[buffer(1)]],
    device const uchar*    s1         [[buffer(2)]],
    device const uint*     w3         [[buffer(3)]],
    device const uchar*    s3         [[buffer(4)]],
    device const float*    topk_w     [[buffer(5)]],
    device const int32_t*  blk_exp    [[buffer(6)]],
    device const uint32_t* blk_start  [[buffer(7)]],
    device const uint32_t* blk_cnt    [[buffer(8)]],
    device const uint32_t* row_src    [[buffer(9)]],
    device const uint32_t* row_dst    [[buffer(10)]],
    device half*           inter_out  [[buffer(11)]],
    device const uint32_t* nb_buf     [[buffer(12)]],
    constant MoEHotR10Params& p       [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint b = tgid.y;
    if (b >= nb_buf[0]) return;
    const uint n0 = r10_stripe_bijection(tgid.x, p.N >> 5u) * 32u;
    if (n0 >= p.N) return;

    const uint eid    = uint(blk_exp[b]);
    const uint rstart = blk_start[b];
    const uint cnt    = blk_cnt[b];

    union HotSm16 {
        half  h[64 * 68]; // 8,704 B
        float f[2048];    // 8,192 B (4 * 16 * 32 floats)
    };
    threadgroup HotSm16 sm;
    threadgroup uint  sm_tok[16];
    threadgroup float sm_rw[16]; // 8,704 + 128 = 8,832 B = 8.625 KiB -> 3 TGs/core!

    if (tid < 16u) {
        if (tid < cnt) {
            sm_tok[tid] = row_src[rstart + tid];
            sm_rw[tid]  = topk_w[row_dst[rstart + tid]];
        } else {
            sm_tok[tid] = 0u;
            sm_rw[tid]  = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short2 home = r10_frag_home(lane);
    const uint t0 = sm_tok[min((uint)home.y,     cnt - 1u)];
    const uint t1 = sm_tok[min((uint)home.y + 8u, cnt - 1u)];
    device const bfloat* xr0 = x_unsorted + (size_t)t0 * p.K + (uint)home.x;
    device const bfloat* xr1 = x_unsorted + (size_t)t1 * p.K + (uint)home.x;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, half, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, half, float>();
    auto acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) acc[i] = 0.0f;

    const int sg_k  = int((sg >> 1u) * 32u); // sg 0,1 -> kk 0,16; sg 2,3 -> kk 32,48
    const int sg_gu = int((sg & 1u) * 32u);  // sg 0,2 -> W1; sg 1,3 -> W3

    const uint kw = p.K >> 3u;
    const uint ks = p.K >> 5u;
    const uint n_blk = p.K >> 6u;
    const uint rn  = tid >> 2u;
    const uint hc  = (tid >> 1u) & 1u;
    const uint is3 = tid & 1u;
    const size_t wrow = (size_t)eid * p.N + (n0 + rn);
    device const uint*  w_row = (is3 ? w3 : w1) + wrow * kw + (hc << 2u);
    device const uchar* s_row = (is3 ? s3 : s1) + wrow * ks + hc;
    threadgroup uint4* ws_dst = (threadgroup uint4*)(sm.h + (is3 * 32u + rn) * 68u + (hc << 5u));

    uint4 p4 = *(device const uint4*)(w_row);
    half  sh = half(r10_e8m0(s_row[0]));

    for (uint bi = 0u; bi < n_blk; ++bi) {
        r10_dequant_fp4_32_h(p4, sh, ws_dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint bn = bi + 1u;
        if (bn < n_blk) {
            p4 = *(device const uint4*)(w_row + (bn << 3u));
            sh = half(r10_e8m0(s_row[bn << 1u]));
        }

        const uint kb0 = (bi << 6u) + (uint)sg_k;
        r10_load_a_dev(pa, xr0 + kb0, xr1 + kb0);
        r10_load_b_tg_off_h(pb, sm.h, 68, sg_gu, sg_k, home);
        mma_op.run(pa, pb, acc);
        r10_load_a_dev(pa, xr0 + kb0 + 16u, xr1 + kb0 + 16u);
        r10_load_b_tg_off_h(pb, sm.h, 68, sg_gu, sg_k + 16, home);
        mma_op.run(pa, pb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store 4 SGs' 16x32 partials into sm.f (4 * 512 * 4 = 8,192 B <= 8,704 B!)
    threadgroup float* myOut = sm.f + sg * 512u;
    const uint col0 = (uint)home.x;
    const uint col1 = col0 + 16u;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const uint rr = (uint)home.y + (uint)(i * 8);
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            myOut[rr * 32u + col0 + (uint)j] = acc[i * 4 + j];
            myOut[rr * 32u + col1 + (uint)j] = acc[8 + i * 4 + j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rm = sg; rm < cnt; rm += 4u) {
        float g = float(bfloat(sm.f[0u * 512u + rm * 32u + lane] + sm.f[2u * 512u + rm * 32u + lane]));
        float u = float(bfloat(sm.f[1u * 512u + rm * 32u + lane] + sm.f[3u * 512u + rm * 32u + lane]));
        if (p.swiglu_limit > 0.0f) {
            g = min(g, p.swiglu_limit);
            u = clamp(u, -p.swiglu_limit, p.swiglu_limit);
        }
        float neg_sig = 1.0f / (1.0f + metal::precise::exp(fabs(g)));
        float sig = (g < 0.0f) ? neg_sig : (1.0f - neg_sig);
        float rw = sm_rw[rm];
        bfloat q = r10_act_quant_fp8_sg(float(bfloat((g * sig) * u * rw)));
        inter_out[(size_t)(rstart + rm) * p.N + (n0 + lane)] = half(float(q));
    }
}

// 8.625 KiB (3 TGs/Core!) Zero-smA Split-K Direct-Scatter 4-SG BM=16 MXFP4 MoE W2!
[[max_total_threads_per_threadgroup(128)]]
kernel void ds41_moe_w2_hot16_r10(
    device const half*     inter_h   [[buffer(0)]],
    device const uint*     w2        [[buffer(1)]],
    device const uchar*    s2        [[buffer(2)]],
    device const int32_t*  blk_exp   [[buffer(3)]],
    device const uint32_t* blk_start [[buffer(4)]],
    device const uint32_t* blk_cnt   [[buffer(5)]],
    device const uint32_t* row_dst   [[buffer(6)]],
    device bfloat*         routed    [[buffer(7)]],
    device const uint32_t* nb_buf    [[buffer(8)]],
    constant MoEHotR10Params& p      [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint b = tgid.y;
    if (b >= nb_buf[0]) return;
    const uint n0 = r10_stripe_bijection(tgid.x, p.N >> 6u) * 64u;
    if (n0 >= p.N) return;

    const uint eid    = uint(blk_exp[b]);
    const uint rstart = blk_start[b];
    const uint cnt    = blk_cnt[b];

    union HotSm16 {
        half  h[64 * 68]; // 8,704 B
        float f[2048];    // 8,192 B (2 * 16 * 64 floats)
    };
    threadgroup HotSm16 sm;
    threadgroup uint sm_dst[16];
    if (tid < 16u) sm_dst[tid] = (tid < cnt) ? row_dst[rstart + tid] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short2 home = r10_frag_home(lane);
    const uint r0 = rstart + min((uint)home.y,     cnt - 1u);
    const uint r1 = rstart + min((uint)home.y + 8u, cnt - 1u);
    device const half* ar0 = inter_h + (size_t)r0 * p.K + (uint)home.x;
    device const half* ar1 = inter_h + (size_t)r1 * p.K + (uint)home.x;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<half, half, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<half, half, float>();
    auto acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) acc[i] = 0.0f;

    const int sg_k = int((sg >> 1u) * 32u); // sg 0,1 -> kk 0,16; sg 2,3 -> kk 32,48
    const int sg_n = int((sg & 1u) * 32u);  // sg 0,2 -> cols 0..31; sg 1,3 -> cols 32..63

    const uint kw = p.K >> 3u;
    const uint ks = p.K >> 5u;
    const uint n_blk = p.K >> 6u;
    const uint rl = tid >> 1u;
    const uint hc = tid & 1u;
    const size_t wrow = (size_t)eid * p.N + (n0 + rl);
    device const uint*  w_row = w2 + wrow * kw + (hc << 2u);
    device const uchar* s_row = s2 + wrow * ks + hc;
    threadgroup uint4* ws_dst = (threadgroup uint4*)(sm.h + rl * 68u + (hc << 5u));

    uint4 p4 = *(device const uint4*)(w_row);
    half  sh = half(r10_e8m0(s_row[0]));

    for (uint bi = 0u; bi < n_blk; ++bi) {
        r10_dequant_fp4_32_h(p4, sh, ws_dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint bn = bi + 1u;
        if (bn < n_blk) {
            p4 = *(device const uint4*)(w_row + (bn << 3u));
            sh = half(r10_e8m0(s_row[bn << 1u]));
        }

        const uint kb0 = (bi << 6u) + (uint)sg_k;
        r10_load_a_dev_h(pa, ar0 + kb0, ar1 + kb0);
        r10_load_b_tg_off_h(pb, sm.h, 68, sg_n, sg_k, home);
        mma_op.run(pa, pb, acc);
        r10_load_a_dev_h(pa, ar0 + kb0 + 16u, ar1 + kb0 + 16u);
        r10_load_b_tg_off_h(pb, sm.h, 68, sg_n, sg_k + 16, home);
        mma_op.run(pa, pb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reduce sg0+sg2 (cols 0..31) and sg1+sg3 (cols 32..63) in sm.f (2048 floats = 8 KiB)
    threadgroup float* myOut = sm.f + sg * 512u;
    const uint col0 = (uint)home.x;
    const uint col1 = col0 + 16u;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const uint rr = (uint)home.y + (uint)(i * 8);
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            myOut[rr * 32u + col0 + (uint)j] = acc[i * 4 + j];
            myOut[rr * 32u + col1 + (uint)j] = acc[8 + i * 4 + j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced bfloat4 direct scatter to routed[row_dst[rm], n0..n0+63]!
    const uint c4 = tid & 15u; // 0..15 -> 4 cols each = 64 cols
    const uint r_i = tid >> 4u; // 0..7
    const uint half_n = c4 >> 3u; // 0 or 1
    const uint sub_c  = (c4 & 7u) * 4u;
    for (uint rm = r_i; rm < cnt; rm += 8u) {
        uint drow = sm_dst[rm];
        const uint b0 = half_n * 512u + rm * 32u + sub_c;
        const uint b1 = (half_n + 2u) * 512u + rm * 32u + sub_c;
        bfloat4 v = bfloat4(
            bfloat(sm.f[b0 + 0u] + sm.f[b1 + 0u]),
            bfloat(sm.f[b0 + 1u] + sm.f[b1 + 1u]),
            bfloat(sm.f[b0 + 2u] + sm.f[b1 + 2u]),
            bfloat(sm.f[b0 + 3u] + sm.f[b1 + 3u])
        );
        *(device bfloat4*)(routed + (size_t)drow * p.N + n0 + c4 * 4u) = v;
    }
}

// 9.000 KiB (3 TGs/Core!) Direct-Gather 4-SG BM=64 MXFP4 MoE W13 (for cnt >= 17 in 3-Way Wave!)
[[max_total_threads_per_threadgroup(128)]]
kernel void ds41_moe_w13_hot64_r10(
    device const bfloat*   x_unsorted [[buffer(0)]],
    device const uint*     w1         [[buffer(1)]],
    device const uchar*    s1         [[buffer(2)]],
    device const uint*     w3         [[buffer(3)]],
    device const uchar*    s3         [[buffer(4)]],
    device const float*    topk_w     [[buffer(5)]],
    device const int32_t*  blk_exp    [[buffer(6)]],
    device const uint32_t* blk_start  [[buffer(7)]],
    device const uint32_t* blk_cnt    [[buffer(8)]],
    device const uint32_t* row_src    [[buffer(9)]],
    device const uint32_t* row_dst    [[buffer(10)]],
    device half*           inter_out  [[buffer(11)]],
    device const uint32_t* nb_buf     [[buffer(12)]],
    constant MoEHotR10Params& p       [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint b = tgid.y;
    if (b >= nb_buf[0]) return;
    const uint n0 = r10_stripe_bijection(tgid.x, p.N >> 5u) * 32u;
    if (n0 >= p.N) return;

    const uint eid    = uint(blk_exp[b]);
    const uint rstart = blk_start[b];
    const uint cnt    = blk_cnt[b];

    threadgroup half  Ws[64 * 68];
    threadgroup uint  sm_tok[64];
    threadgroup float sm_rw[64];

    if (tid < 64u) {
        if (tid < cnt) {
            sm_tok[tid] = row_src[rstart + tid];
            sm_rw[tid]  = topk_w[row_dst[rstart + tid]];
        } else {
            sm_tok[tid] = 0u;
            sm_rw[tid]  = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tm = sg * 16u;
    const int live = clamp(int(cnt) - int(tm), 0, 16);
    const short2 home = r10_frag_home(lane);
    const uint t0 = sm_tok[tm + uint(min((int)home.y,     max(live - 1, 0)))];
    const uint t1 = sm_tok[tm + uint(min((int)home.y + 8, max(live - 1, 0)))];
    device const bfloat* xr0 = x_unsorted + (size_t)t0 * p.K + (uint)home.x;
    device const bfloat* xr1 = x_unsorted + (size_t)t1 * p.K + (uint)home.x;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, half, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, half, float>();
    auto cg = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto cu = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { cg[i] = 0.0f; cu[i] = 0.0f; }

    const uint kw = p.K >> 3u;
    const uint ks = p.K >> 5u;
    const uint n_blk = p.K >> 6u;
    const uint rn  = tid >> 2u;
    const uint hc  = (tid >> 1u) & 1u;
    const uint is3 = tid & 1u;
    const size_t wrow = (size_t)eid * p.N + (n0 + rn);
    device const uint*  w_row = (is3 ? w3 : w1) + wrow * kw + (hc << 2u);
    device const uchar* s_row = (is3 ? s3 : s1) + wrow * ks + hc;
    threadgroup uint4* ws_dst = (threadgroup uint4*)(Ws + (is3 * 32u + rn) * 68u + (hc << 5u));

    uint4 p4 = *(device const uint4*)(w_row);
    half  sh = half(r10_e8m0(s_row[0]));

    for (uint bi = 0u; bi < n_blk; ++bi) {
        r10_dequant_fp4_32_h(p4, sh, ws_dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint bn = bi + 1u;
        if (bn < n_blk) {
            p4 = *(device const uint4*)(w_row + (bn << 3u));
            sh = half(r10_e8m0(s_row[bn << 1u]));
        }

        if (live > 0) {
            const uint kb0 = bi << 6u;
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 64; kk += 16) {
                r10_load_a_dev(pa, xr0 + kb0 + (uint)kk, xr1 + kb0 + (uint)kk);
                r10_load_b_tg_off_h(pb, Ws, 68, 0, kk, home);
                mma_op.run(pa, pb, cg);
                r10_load_b_tg_off_h(pb, Ws, 68, 32, kk, home);
                mma_op.run(pa, pb, cu);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live > 0) {
        auto swiglu_w = [&](float g, float u, float rw) -> float {
            g = float(bfloat(g));
            u = float(bfloat(u));
            if (p.swiglu_limit > 0.0f) {
                g = min(g, p.swiglu_limit);
                u = clamp(u, -p.swiglu_limit, p.swiglu_limit);
            }
            float neg_sig = 1.0f / (1.0f + metal::precise::exp(fabs(g)));
            float sig = (g < 0.0f) ? neg_sig : (1.0f - neg_sig);
            return float(bfloat((g * sig) * u * rw));
        };
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = (int)home.y + i * 8;
            const float rw = sm_rw[tm + uint(min(rr, max(live - 1, 0)))];
            float4 s0 = float4(swiglu_w(cg[i*4+0], cu[i*4+0], rw), swiglu_w(cg[i*4+1], cu[i*4+1], rw),
                               swiglu_w(cg[i*4+2], cu[i*4+2], rw), swiglu_w(cg[i*4+3], cu[i*4+3], rw));
            float4 s1 = float4(swiglu_w(cg[8+i*4+0], cu[8+i*4+0], rw), swiglu_w(cg[8+i*4+1], cu[8+i*4+1], rw),
                               swiglu_w(cg[8+i*4+2], cu[8+i*4+2], rw), swiglu_w(cg[8+i*4+3], cu[8+i*4+3], rw));
            bfloat4 q0, q1;
            r10_quant_fp8_row_4lane(s0, s1, q0, q1);
            if (rr < live) {
                const size_t ro = (size_t)(rstart + tm + (uint)rr) * p.N;
                *(device half4*)(inter_out + ro + col0) = half4(float4(q0));
                *(device half4*)(inter_out + ro + col1) = half4(float4(q1));
            }
        }
    }
}

// 8.750 KiB (3 TGs/Core!) Direct-Scatter 4-SG BM=64 MXFP4 MoE W2 (for cnt >= 17 in 3-Way Wave!)
[[max_total_threads_per_threadgroup(128)]]
kernel void ds41_moe_w2_hot64_r10(
    device const half*     inter_h   [[buffer(0)]],
    device const uint*     w2        [[buffer(1)]],
    device const uchar*    s2        [[buffer(2)]],
    device const int32_t*  blk_exp   [[buffer(3)]],
    device const uint32_t* blk_start [[buffer(4)]],
    device const uint32_t* blk_cnt   [[buffer(5)]],
    device const uint32_t* row_dst   [[buffer(6)]],
    device bfloat*         routed    [[buffer(7)]],
    device const uint32_t* nb_buf    [[buffer(8)]],
    constant MoEHotR10Params& p      [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint b = tgid.y;
    if (b >= nb_buf[0]) return;
    const uint n0 = r10_stripe_bijection(tgid.x, p.N >> 6u) * 64u;
    if (n0 >= p.N) return;

    const uint eid    = uint(blk_exp[b]);
    const uint rstart = blk_start[b];
    const uint cnt    = blk_cnt[b];

    threadgroup half Ws[64 * 68];
    threadgroup uint sm_dst[64];
    if (tid < 64u) sm_dst[tid] = (tid < cnt) ? row_dst[rstart + tid] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tm = sg * 16u;
    const int live = clamp(int(cnt) - int(tm), 0, 16);
    const short2 home = r10_frag_home(lane);
    const uint r0 = rstart + tm + uint(min((int)home.y,     max(live - 1, 0)));
    const uint r1 = rstart + tm + uint(min((int)home.y + 8, max(live - 1, 0)));
    device const half* ar0 = inter_h + (size_t)r0 * p.K + (uint)home.x;
    device const half* ar1 = inter_h + (size_t)r1 * p.K + (uint)home.x;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<half, half, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<half, half, float>();
    auto c0 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0[i] = 0.0f; c1[i] = 0.0f; }

    const uint kw = p.K >> 3u;
    const uint ks = p.K >> 5u;
    const uint n_blk = p.K >> 6u;
    const uint rl = tid >> 1u;
    const uint hc = tid & 1u;
    const size_t wrow = (size_t)eid * p.N + (n0 + rl);
    device const uint*  w_row = w2 + wrow * kw + (hc << 2u);
    device const uchar* s_row = s2 + wrow * ks + hc;
    threadgroup uint4* ws_dst = (threadgroup uint4*)(Ws + rl * 68u + (hc << 5u));

    uint4 p4 = *(device const uint4*)(w_row);
    half  sh = half(r10_e8m0(s_row[0]));

    for (uint bi = 0u; bi < n_blk; ++bi) {
        r10_dequant_fp4_32_h(p4, sh, ws_dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint bn = bi + 1u;
        if (bn < n_blk) {
            p4 = *(device const uint4*)(w_row + (bn << 3u));
            sh = half(r10_e8m0(s_row[bn << 1u]));
        }

        if (live > 0) {
            const uint kb0 = bi << 6u;
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 64; kk += 16) {
                r10_load_a_dev_h(pa, ar0 + kb0 + (uint)kk, ar1 + kb0 + (uint)kk);
                r10_load_b_tg_off_h(pb, Ws, 68, 0, kk, home);
                mma_op.run(pa, pb, c0);
                r10_load_b_tg_off_h(pb, Ws, 68, 32, kk, home);
                mma_op.run(pa, pb, c1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live > 0) {
        const uint col00 = n0 + (uint)home.x;
        const uint col01 = col00 + 16u;
        const uint col10 = n0 + 32u + (uint)home.x;
        const uint col11 = col10 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = (int)home.y + i * 8;
            if (rr < live) {
                const uint drow = sm_dst[tm + (uint)rr];
                const size_t ro = (size_t)drow * p.N;
                *(device bfloat4*)(routed + ro + col00) = bfloat4(bfloat(c0[i*4+0]), bfloat(c0[i*4+1]), bfloat(c0[i*4+2]), bfloat(c0[i*4+3]));
                *(device bfloat4*)(routed + ro + col01) = bfloat4(bfloat(c0[8+i*4+0]), bfloat(c0[8+i*4+1]), bfloat(c0[8+i*4+2]), bfloat(c0[8+i*4+3]));
                *(device bfloat4*)(routed + ro + col10) = bfloat4(bfloat(c1[i*4+0]), bfloat(c1[i*4+1]), bfloat(c1[i*4+2]), bfloat(c1[i*4+3]));
                *(device bfloat4*)(routed + ro + col11) = bfloat4(bfloat(c1[8+i*4+0]), bfloat(c1[8+i*4+1]), bfloat(c1[8+i*4+2]), bfloat(c1[8+i*4+3]));
            }
        }
    }
}

// ============================================================================
// 4. Zero-smX 4.35 KiB (4 TGs/Core!) 4-SG BM=64 BN=32 BK=64 Explicit-NAX Q4
//    DSpark lm_head (reads 331 MB Q4 lm_head ONCE per 64 rows at 4 TGs/core!)
// ============================================================================
struct Q4NaxR10Params { uint32_t M, N, K; };

[[max_total_threads_per_threadgroup(128)]]
kernel void ds41_q4_g64_nax_r10_4kb(
    device const bfloat* x  [[buffer(0)]],
    device const uchar*  qw [[buffer(1)]],
    device const half*   qs [[buffer(2)]],
    device const half*   qb [[buffer(3)]],
    device float*        y  [[buffer(4)]],
    constant Q4NaxR10Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ng   [[threadgroups_per_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint n0 = r10_stripe_bijection(tgid.x, ng.x) * 32u;
    const uint m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint tm = sg * 16u;
    const int live = clamp(int(p.M) - int(m0 + tm), 0, 16);
    const short2 home = r10_frag_home(lane);

    const uint r0 = m0 + tm + uint(min((int)home.y,     max(live - 1, 0)));
    const uint r1 = m0 + tm + uint(min((int)home.y + 8, max(live - 1, 0)));
    device const bfloat* ar0 = x + (size_t)r0 * p.K + (uint)home.x;
    device const bfloat* ar1 = x + (size_t)r1 * p.K + (uint)home.x;

    // 32 rows x 68 padded bfloats = 4,352 B -> 4 TGs/core!
    threadgroup bfloat Ws[32 * 68];

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) acc[i] = 0.0f;

    const uint n_grp = p.K >> 6u;
    const uint row_b = p.K >> 1u;
    const uint rl  = tid >> 2u; // 0..31
    const uint chk = tid & 3u;  // 0..3 -> 16 cols (8 bytes = uint2)
    const uint gr  = min(n0 + rl, p.N - 1u);
    device const uchar* w_row = qw + (size_t)gr * row_b + chk * 8u;
    device const half*  s_row = qs + (size_t)gr * n_grp;
    device const half*  b_row = qb + (size_t)gr * n_grp;
    threadgroup bfloat* ws_dst = Ws + rl * 68u + chk * 16u;

    uint2 raw = *(device const uint2*)(w_row);
    float sc = float(s_row[0]);
    float bi = float(b_row[0]);

    for (uint g = 0u; g < n_grp; ++g) {
        *(threadgroup bfloat4*)(ws_dst + 0u)  = bfloat4(float4(r10_unpack_q4_lo4_h(raw.x)) * sc + bi);
        *(threadgroup bfloat4*)(ws_dst + 4u)  = bfloat4(float4(r10_unpack_q4_hi4_h(raw.x)) * sc + bi);
        *(threadgroup bfloat4*)(ws_dst + 8u)  = bfloat4(float4(r10_unpack_q4_lo4_h(raw.y)) * sc + bi);
        *(threadgroup bfloat4*)(ws_dst + 12u) = bfloat4(float4(r10_unpack_q4_hi4_h(raw.y)) * sc + bi);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint gn = g + 1u;
        if (gn < n_grp) {
            raw = *(device const uint2*)(w_row + (size_t)gn * 32u);
            sc = float(s_row[gn]);
            bi = float(b_row[gn]);
        }

        if (live > 0) {
            const uint kb = g << 6u;
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 64; kk += 16) {
                r10_load_a_dev(pa, ar0 + kb + (uint)kk, ar1 + kb + (uint)kk);
                r10_load_b_tg_off(pb, Ws, 68, 0, kk, home);
                mma_op.run(pa, pb, acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = (int)home.y + i * 8;
            if (rr < live) {
                const size_t ro = (size_t)(m0 + tm + (uint)rr) * p.N;
                if (col0 + 4u <= p.N) *(device float4*)(y + ro + col0) = float4(acc[i*4+0], acc[i*4+1], acc[i*4+2], acc[i*4+3]);
                if (col1 + 4u <= p.N) *(device float4*)(y + ro + col1) = float4(acc[8+i*4+0], acc[8+i*4+1], acc[8+i*4+2], acc[8+i*4+3]);
            }
        }
    }
}

// ============================================================================
// 5. Single-Dispatch Batched Ragged 3D Kernels for c2..c64!
// ============================================================================
struct DSparkKVAppRaggedParams {
    uint32_t n_reqs;
    float    norm_eps;
    uint32_t m_off[64];
    uint32_t n_tok[64];
    uint32_t ring_base[64];
    uint64_t kv_ring_addr[64];
};

// Grid: (max_n_tok, n_reqs, 1), TG: (256, 1, 1)
kernel void ds41_dspark_kv_append_ragged_r10(
    device const bfloat* kvi       [[buffer(0)]],
    device const bfloat* kv_norm_w [[buffer(1)]],
    device const float*  cos_tbl   [[buffer(2)]],
    device const float*  sin_tbl   [[buffer(3)]],
    constant DSparkKVAppRaggedParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    const uint r = tgid.y;
    const uint m_loc = tgid.x;
    if (r >= p.n_reqs || m_loc >= p.n_tok[r]) return;
    const uint m = p.m_off[r] + m_loc;

    const device bfloat* kin = kvi + (size_t)m * 512u;
    const uint d0 = sg * 32u + lane;
    const uint d1 = 256u + d0;
    float kv0 = float(kin[d0]);
    float kv1 = float(kin[d1]);
    float sq = simd_sum(kv0 * kv0 + kv1 * kv1);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s / 512.0f + p.norm_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = red[0];

    float v0 = float(bfloat((kv0 * inv) * float(kv_norm_w[d0])));
    float v1 = float(bfloat((kv1 * inv) * float(kv_norm_w[d1])));
    if (d1 >= 448u) {
        uint ro = d1 - 448u;
        uint pi = ro >> 1u;
        float c = cos_tbl[(size_t)m * 32u + pi];
        float sn = sin_tbl[(size_t)m * 32u + pi];
        float partner = simd_shuffle_xor(v1, 1u);
        float a = ((ro & 1u) == 0u) ? v1 : partner;
        float b = ((ro & 1u) == 0u) ? partner : v1;
        float rot = ((ro & 1u) == 0u) ? (a * c - b * sn) : (a * sn + b * c);
        v1 = float(bfloat(rot));
    }

    uint slot = (p.ring_base[r] + m_loc) & 127u;
    device bfloat* dst = (device bfloat*)(p.kv_ring_addr[r]) + (size_t)slot * 512u;
    dst[d0] = r10_act_quant_fp8_sg(v0);
    dst[d1] = r10_act_quant_fp8_sg(v1);
}

struct DSparkAttnRaggedParams {
    uint32_t n_reqs, B;
    float    scale;
    uint32_t _pad;
    uint32_t ctx_len[64];
    uint32_t ctx_offset[64];
    uint64_t ctx_ring_addr[64];
};

// Grid: (16, B, n_reqs), TG: (128 = 4 SGs)
kernel void ds41_dspark_attn_ragged_r10(
    device const bfloat* q        [[buffer(0)]],
    device const bfloat* draft_kv [[buffer(1)]],
    device const float*  sink     [[buffer(2)]],
    device const float*  cos_tbl  [[buffer(3)]],
    device const float*  sin_tbl  [[buffer(4)]],
    device bfloat*       out_q    [[buffer(5)]],
    constant DSparkAttnRaggedParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    const uint r    = tgid.z;
    const uint head = tgid.x * 4u + sg;
    const uint m    = tgid.y;
    if (r >= p.n_reqs || head >= 64u || m >= p.B) return;

    const uint gm = r * p.B + m;
    const uint first = lane * 16u;
    const device bfloat* qptr = q + ((size_t)gm * 64u + head) * 512u + first;
    float qv[16], acc[16];
    #pragma clang loop unroll(full)
    for (uint v = 0; v < 16u; ++v) { qv[v] = float(qptr[v]); acc[v] = 0.0f; }

    float rmax = sink[head];
    float den = 1.0f;
    const uint clen = p.ctx_len[r];
    const uint coff = p.ctx_offset[r];
    const uint start_slot = (coff - clen) & 127u;
    const uint total = clen + p.B;
    const device bfloat* ctx_ring = (const device bfloat*)(p.ctx_ring_addr[r]);
    const device bfloat* d_kv_r   = draft_kv + (size_t)(r * p.B) * 512u;

    for (uint j = 0; j < total; ++j) {
        const device bfloat* kp = (j < clen)
            ? (ctx_ring + (size_t)((start_slot + j) & 127u) * 512u + first)
            : (d_kv_r   + (size_t)(j - clen) * 512u + first);
        float kv[16];
        float dotp = 0.0f;
        #pragma clang loop unroll(full)
        for (uint v = 0; v < 16u; ++v) {
            kv[v] = float(kp[v]);
            dotp = fma(qv[v], kv[v], dotp);
        }
        float sc = simd_sum(dotp) * p.scale;
        float nmax = max(rmax, sc);
        float corr = metal::precise::exp(rmax - nmax);
        float prob = metal::precise::exp(sc - nmax);
        den = den * corr + prob;
        #pragma clang loop unroll(full)
        for (uint v = 0; v < 16u; ++v) acc[v] = acc[v] * corr + prob * kv[v];
        rmax = nmax;
    }

    float inv_den = 1.0f / den;
    float ov[16];
    #pragma clang loop unroll(full)
    for (uint v = 0; v < 16u; ++v) ov[v] = float(bfloat(acc[v] * inv_den));

    // Exact adjacent-pair inverse RoPE on dims 448..511 (lanes 28..31) — bit-exact with ds41_dspark_attn!
    if (first >= 448u) {
        const device float* cs = cos_tbl + (size_t)gm * 32u;
        const device float* sn = sin_tbl + (size_t)gm * 32u;
        #pragma clang loop unroll(full)
        for (uint v = 0; v < 16u; v += 2u) {
            uint pi = (first + v - 448u) >> 1u;
            float c = cs[pi];
            float s = -sn[pi];
            float a = ov[v], b = ov[v + 1u];
            ov[v]      = float(bfloat(a * c - b * s));
            ov[v + 1u] = float(bfloat(a * s + b * c));
        }
    }

    // Exact act_quant_fp8_g32 across groups of 32 (2 lanes per group: lane^1!)
    float am = 1e-4f;
    #pragma clang loop unroll(full)
    for (uint v = 0; v < 16u; ++v) am = max(am, fabs(ov[v]));
    am = max(am, simd_shuffle_xor(am, 1u));
    const uint sb = as_type<uint>(am * (1.0f / 448.0f));
    const int se = int((sb >> 23u) & 0xFFu) - 127 + int((sb & 0x7FFFFFu) != 0u);
    const float sc_q = as_type<float>(uint(se + 127) << 23u);
    device bfloat* op = out_q + ((size_t)gm * 64u + head) * 512u + first;
    #pragma clang loop unroll(full)
    for (uint v = 0; v < 16u; ++v) {
        float scaled = clamp(ov[v] / sc_q, -448.0f, 448.0f);
        op[v] = bfloat(r10_round_e4m3(scaled) * sc_q);
    }
}

struct ConfHeadBatchParams { uint32_t n_reqs, B; };

// Grid: (B, n_reqs, 1), TG: (256, 1, 1) — replaces n_reqs serial p_conf_head dispatches!
kernel void ds41_conf_head_batch_r10(
    device const bfloat*  h_final   [[buffer(0)]], // [n_reqs * B, 5120]
    device const int32_t* prop_toks [[buffer(1)]], // [n_reqs, 16]
    device const bfloat*  mk_embed  [[buffer(2)]], // [129280, 256]
    device const bfloat*  conf_w    [[buffer(3)]], // [5376]
    device float*         conf_out  [[buffer(4)]], // [n_reqs, 16]
    constant ConfHeadBatchParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    const uint step = tgid.x;
    const uint r    = tgid.y;
    if (r >= p.n_reqs || step >= p.B) return;

    const device bfloat* hp = h_final + (size_t)(r * p.B + step) * 5120u;
    float sum = 0.0f;
    for (uint i = tid; i < 5120u; i += 256u) {
        sum = fma(float(hp[i]), float(conf_w[i]), sum);
    }
    int tok = prop_toks[r * 16u + step + 1u];
    const device bfloat* ep = mk_embed + (size_t)tok * 256u;
    sum = fma(float(ep[tid]), float(conf_w[5120u + tid]), sum);

    float s = simd_sum(sum);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) conf_out[r * 16u + step] = tot;
    }
}

struct QKVPrepRaggedParams {
    uint32_t n_reqs, q_rank, head_dim, rope_dim;
    float    norm_eps;
    uint32_t _pad;
    uint32_t m_off[64];
    uint32_t lens[64];
    uint32_t win_cap[64];
    uint64_t kv_win_addr[64];
};

// Grid: (max_mr, n_reqs, 1), TG: (256, 1, 1) — replaces 40 * n_reqs serial p_qkv_prep dispatches!
kernel void ds41_qkv_prep_ragged_r10(
    device const bfloat*   qa      [[buffer(0)]],
    device const bfloat*   kvi     [[buffer(1)]],
    device const bfloat*   q_nw    [[buffer(2)]],
    device const bfloat*   kv_nw   [[buffer(3)]],
    device const float*    cos_tbl [[buffer(4)]],
    device const float*    sin_tbl [[buffer(5)]],
    device bfloat*         qr_q    [[buffer(6)]],
    device const uint32_t* win_sl  [[buffer(7)]],
    constant QKVPrepRaggedParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    const uint r = tgid.y;
    const uint ml = tgid.x;
    if (r >= p.n_reqs || ml >= p.lens[r]) return;
    const uint m = p.m_off[r] + ml;
    const uint tid = sg * 32u + lane;

    threadgroup float red[8];
    // 1. q_norm (1280) + act_quant_fp8_g32
    const device bfloat* qin = qa + (size_t)m * 1280u;
    float qsq = 0.0f;
    for (uint i = tid; i < 1280u; i += 256u) { float v = float(qin[i]); qsq += v * v; }
    qsq = simd_sum(qsq);
    if (lane == 0u) red[sg] = qsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s / 1280.0f + p.norm_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float q_inv = red[0];
    device bfloat* qdst = qr_q + (size_t)m * 1280u;
    for (uint g = sg; g < 40u; g += 8u) {
        uint idx = g * 32u + lane;
        float v = float(bfloat((float(qin[idx]) * q_inv) * float(q_nw[idx])));
        qdst[idx] = r10_act_quant_fp8_sg(v);
    }

    // 2. kv_norm (512) + RoPE (448..511) + pack FP8_G32_E8M0 into kv_win[slot] (528 B)!
    const device bfloat* kin = kvi + (size_t)m * 512u;
    const uint d0 = sg * 32u + lane;
    const uint d1 = 256u + d0;
    float kv0 = float(kin[d0]);
    float kv1 = float(kin[d1]);
    float ksq = simd_sum(kv0 * kv0 + kv1 * kv1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg] = ksq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s / 512.0f + p.norm_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float k_inv = red[0];

    float v0 = float(bfloat((kv0 * k_inv) * float(kv_nw[d0])));
    float v1 = float(bfloat((kv1 * k_inv) * float(kv_nw[d1])));
    if (d1 >= 448u) {
        uint ro = d1 - 448u;
        uint pi = ro >> 1u;
        float c = cos_tbl[(size_t)m * 32u + pi];
        float sn = sin_tbl[(size_t)m * 32u + pi];
        float partner = simd_shuffle_xor(v1, 1u);
        float a = ((ro & 1u) == 0u) ? v1 : partner;
        float b = ((ro & 1u) == 0u) ? partner : v1;
        float rot = ((ro & 1u) == 0u) ? (a * c - b * sn) : (a * sn + b * c);
        v1 = float(bfloat(rot));
    }

    auto pack_e4m3_byte = [](float q) -> uchar {
        const uint b = as_type<uint>(q);
        const uchar s = uchar((b >> 31u) << 7u);
        const uint e = (b >> 23u) & 255u;
        if (e <= 120u) return uchar(s | uchar(int(rint(fabs(q) * 512.0f))));
        return uchar(s | uchar(((e - 120u) << 3u) | ((b >> 20u) & 7u)));
    };

    const uint wslot = win_sl[m];
    device uchar* krow = (device uchar*)(p.kv_win_addr[r]) + (size_t)wslot * 528u;
    {
        float am = max(simd_max(fabs(v0)), 1e-4f);
        uint sb = as_type<uint>(am * (1.0f / 448.0f));
        int se = int((sb >> 23u) & 0xFFu) - 127 + int((sb & 0x7FFFFFu) != 0u);
        float sc = as_type<float>(uint(se + 127) << 23u);
        float q = r10_round_e4m3(clamp(v0 / sc, -448.0f, 448.0f));
        krow[d0] = pack_e4m3_byte(q);
        if (lane == 0u) krow[512u + sg] = uchar(clamp(se + 127, 0, 254));
    }
    {
        float am = max(simd_max(fabs(v1)), 1e-4f);
        uint sb = as_type<uint>(am * (1.0f / 448.0f));
        int se = int((sb >> 23u) & 0xFFu) - 127 + int((sb & 0x7FFFFFu) != 0u);
        float sc = as_type<float>(uint(se + 127) << 23u);
        float q = r10_round_e4m3(clamp(v1 / sc, -448.0f, 448.0f));
        krow[d1] = pack_e4m3_byte(q);
        if (lane == 0u) krow[512u + 8u + sg] = uchar(clamp(se + 127, 0, 254));
    }
}

// ============================================================================
// 6. Multimodal Vision (VL) Prefill-Only Kernels (ZERO impact on text/decode!)
//   - ds41_scatter_mm_hc: scatter BF16 vision embeddings into all 4 mHC streams
//   - ds41_engram_gate_add_vl: skip Engram residual add where image_mask[m] != 0
//   - ds41_moe_gate_scores_vl: select gate_bias_vl on image tokens (M <= 32)
//   - ds41_moe_gate_topk_from_raw_vl: select gate_bias_vl on image tokens (M > 8)
// ============================================================================
struct ScatterMMHCParams {
    uint32_t K_mm;
    uint32_t H;
    uint32_t M;
    uint32_t _pad;
};

// Grid: ((H + 255) / 256, K_mm, 1), TG: (256, 1, 1)
kernel void ds41_scatter_mm_hc(
    device const bfloat*  mm_embeds [[buffer(0)]], // [K_mm, H]
    device const int32_t* mm_pos    [[buffer(1)]], // [K_mm] indices in 0..M-1
    device bfloat*        h_out     [[buffer(2)]], // [M, 4, H]
    constant ScatterMMHCParams& p   [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint k = gid.y;
    if (k >= p.K_mm || d >= p.H) return;
    int pos = mm_pos[k];
    if (pos < 0 || uint(pos) >= p.M) return;
    bfloat v = mm_embeds[(size_t)k * p.H + d];
    for (uint s = 0u; s < 4u; ++s) {
        h_out[((size_t)uint(pos) * 4u + s) * p.H + d] = v;
    }
}

struct EngramGateVLParams {
    uint32_t M;
    uint32_t H;
    float norm_eps;
};

// Grid: (M, 4, 1), TG: (256, 1, 1)
kernel void ds41_engram_gate_add_vl(
    device bfloat*        h_io       [[buffer(0)]], // [M, 4, H] in/out
    device const bfloat*  wkv_out    [[buffer(1)]], // [M, 5 * H]
    device const bfloat*  q_w        [[buffer(2)]], // [4, H]
    device const bfloat*  k_w        [[buffer(3)]], // [4, H]
    device const uchar*   image_mask [[buffer(4)]], // [M] 1=image (skip!), 0=text
    constant EngramGateVLParams& p   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.x;
    uint s = tgid.y;
    if (m >= p.M || s >= 4u) return;
    if (image_mask[m] != 0u) return; // exact engram_mask = ~image_mask (gate = 0 -> h untouched!)

    device bfloat* hs = h_io + ((size_t)m * 4u + s) * p.H;
    const device bfloat* ks = wkv_out + (size_t)m * (5u * p.H) + (size_t)s * p.H;
    const device bfloat* vs = wkv_out + (size_t)m * (5u * p.H) + 4u * p.H;
    const device bfloat* qw = q_w + (size_t)s * p.H;
    const device bfloat* kw = k_w + (size_t)s * p.H;

    float sqx = 0.0f, sqk = 0.0f, dotp = 0.0f;
    for (uint d = sg * 32u + lane; d < p.H; d += 256u) {
        float x = float(hs[d]);
        float k = float(ks[d]);
        float w = float(qw[d]) * float(kw[d]);
        sqx  += x * x;
        sqk  += k * k;
        dotp += x * w * k;
    }
    sqx  = simd_sum(sqx);
    sqk  = simd_sum(sqk);
    dotp = simd_sum(dotp);
    threadgroup float rx[8], rk[8], rd[8];
    if (lane == 0u) { rx[sg] = sqx; rk[sg] = sqk; rd[sg] = dotp; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tx = simd_sum((lane < 8u) ? rx[lane] : 0.0f);
        float tk = simd_sum((lane < 8u) ? rk[lane] : 0.0f);
        float td = simd_sum((lane < 8u) ? rd[lane] : 0.0f);
        if (lane == 0u) {
            float inv = rsqrt(tx / float(p.H) + p.norm_eps) * rsqrt(tk / float(p.H) + p.norm_eps);
            float dval = td * inv * rsqrt(float(p.H));
            float g;
            if (dval == 0.0f) {
                g = sigmoid_f32(0.001f);
            } else {
                float mag = sqrt(max(fabs(dval), 1e-6f));
                g = sigmoid_f32((dval < 0.0f) ? -mag : mag);
            }
            rx[0] = g;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gate = rx[0];
    for (uint d = sg * 32u + lane; d < p.H; d += 256u) {
        hs[d] = bfloat(float(hs[d]) + gate * float(vs[d]));
    }
}

struct MoEGateVLParams {
    uint32_t M;
    uint32_t H;
    uint32_t n_experts;
    uint32_t topk;
    float route_scale;
};

// Grid: (n_experts / 8, M, 1), TG: (256, 1, 1)
kernel void ds41_moe_gate_scores_vl(
    device const bfloat*  x            [[buffer(0)]],
    device const bfloat*  gate_w       [[buffer(1)]],
    device const float*   gate_bias    [[buffer(2)]],
    device const float*   gate_bias_vl [[buffer(3)]],
    device const uchar*   image_mask   [[buffer(4)]],
    device float*         scores_out   [[buffer(5)]],
    device float*         biased_out   [[buffer(6)]],
    constant MoEGateVLParams& p        [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    uint e = tgid.x * 8u + sg;
    if (m >= p.M || e >= p.n_experts) return;
    const device bfloat* xr = x + (size_t)m * p.H;
    const device bfloat* we = gate_w + (size_t)e * p.H;
    float dotp = 0.0f;
    for (uint k = lane * 8u; k < p.H; k += 256u) {
        const device bfloat4* xp = (const device bfloat4*)(xr + k);
        const device bfloat4* wp = (const device bfloat4*)(we + k);
        dotp += dot(float4(xp[0]), float4(wp[0])) + dot(float4(xp[1]), float4(wp[1]));
    }
    float raw = simd_sum(dotp);
    if (lane == 0u) {
        float sp = (raw > 20.0f) ? raw : metal::precise::log(1.0f + metal::precise::exp(raw));
        float sc = sqrt(max(sp, 0.0f));
        float b = (image_mask[m] != 0u) ? gate_bias_vl[e] : gate_bias[e];
        scores_out[(size_t)m * p.n_experts + e] = sc;
        biased_out[(size_t)m * p.n_experts + e] = sc + b;
    }
}

// Grid: (M, 1, 1), TG: (32, 1, 1)
kernel void ds41_moe_gate_topk_from_raw_vl(
    device const float* raw_in       [[buffer(0)]],
    device const float* gate_bias    [[buffer(1)]],
    device const float* gate_bias_vl [[buffer(2)]],
    device const uchar* image_mask   [[buffer(3)]],
    device int32_t*     topk_ids     [[buffer(4)]],
    device float*       topk_w       [[buffer(5)]],
    constant MoEGateVLParams& p      [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    const device float* raw = raw_in + (size_t)m * p.n_experts;
    const device float* bias_ptr = (image_mask[m] != 0u) ? gate_bias_vl : gate_bias;

    float local_s[12];
    float local_b[12];
    int   local_e[12];
    uint n_per = p.n_experts / 32u;
    for (uint i = 0; i < n_per; ++i) {
        uint e = lane + i * 32u;
        float r = raw[e];
        float sp = (r > 20.0f) ? r : metal::precise::log(1.0f + metal::precise::exp(r));
        float sc = sqrt(max(sp, 0.0f));
        local_s[i] = sc;
        local_b[i] = sc + bias_ptr[e];
        local_e[i] = int(e);
    }

    int chosen[8];
    float cval[8];
    float wsum = 0.0f;
    for (uint k = 0; k < p.topk; ++k) {
        float best_b = -1e30f;
        float best_s = 0.0f;
        int   best_e = 0;
        for (uint i = 0; i < n_per; ++i) {
            if (local_b[i] > best_b) { best_b = local_b[i]; best_s = local_s[i]; best_e = local_e[i]; }
        }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ob = simd_shuffle_xor(best_b, off);
            float os = simd_shuffle_xor(best_s, off);
            int   oe = simd_shuffle_xor(best_e, off);
            if (ob > best_b || (ob == best_b && oe < best_e)) { best_b = ob; best_s = os; best_e = oe; }
        }
        chosen[k] = best_e;
        cval[k]   = best_s;
        wsum     += best_s;
        for (uint i = 0; i < n_per; ++i) {
            if (local_e[i] == best_e) local_b[i] = -1e30f;
        }
    }
    if (lane < p.topk) {
        float inv = p.route_scale / (wsum + 1e-20f);
        topk_ids[(size_t)m * p.topk + lane] = chosen[lane];
        topk_w[(size_t)m * p.topk + lane]   = cval[lane] * inv;
    }
}
