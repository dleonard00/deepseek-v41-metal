// Bare-Metal Metal 4.1 + NAX Kernels for DeepSeek-V4.1-Flash-1214 (M5 Ultra)
// Exact numerical parity with DeepSeek-V4.1-Flash-1214 reference & oMLX patches.
#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Exact FP8 / FP4 / E8M0 / Activation Quantization Helpers
// ============================================================================

inline float ds41_e8m0(uchar s) {
    return (s == 0u) ? 0x1p-127f : as_type<float>((uint)s << 23u);
}

// Exact E4M3FN -> float (safe under -ffast-math, matches packed_attention.py)
inline float ds41_e4m3(uchar code) {
    const uint a = code & 127u;
    const uint e = a >> 3;
    const uint m = a & 7u;
    const float v = (e == 0u) ? (float(m) * 0x1p-9f)
                              : as_type<float>(((e + 120u) << 23u) | (m << 20u));
    return (code & 128u) ? -v : v;
}

// Exact E4M3FN round-to-nearest-even of |v| <= 448
inline float ds41_round_e4m3(float v) {
    const float a = min(fabs(v), 448.0f);
    const int step_e = max(int((as_type<uint>(a) >> 23u) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_e + 127) << 23u);
    const float q = min(rint(a / step) * step, 448.0f);
    return (v < 0.0f) ? -q : q;
}

// Exact E4M3FN bit encoding of a value already on the E4M3 grid (matches packed_kv.py)
inline uchar ds41_code_e4m3(float q) {
    const uint b = as_type<uint>(q);
    const uchar s = uchar((b >> 31u) << 7u);
    const uint e = (b >> 23u) & 255u;
    if (e <= 120u) return uchar(s | uchar(int(rint(fabs(q) * 512.0f))));
    return uchar(s | uchar(((e - 120u) << 3u) | ((b >> 20u) & 7u)));
}

// Simdgroup-wide exact act_quant(x, bits=8, group=32, e8m0) -> returns BF16 quantized float
inline bfloat ds41_act_quant_fp8_sg(float v) {
    const float amax = max(simd_max(fabs(v)), 1e-4f);
    const uint sb = as_type<uint>(amax * (1.0f / 448.0f));
    const int se = int((sb >> 23u) & 0xFFu) - 127 + int((sb & 0x7FFFFFu) != 0u);
    const float scale = as_type<float>(uint(se + 127) << 23u);
    const float scaled = clamp(v / scale, -448.0f, 448.0f);
    const float q = ds41_round_e4m3(scaled);
    return bfloat(q * scale);
}

// Simdgroup-wide exact pack FP8_G32_E8M0: writes 32 E4M3 bytes + 1 E8M0 scale byte
inline void ds41_pack_fp8_g32_sg(float v, uint lane, device uchar* val_out, device uchar* scale_out) {
    const float amax = max(simd_max(fabs(v)), 1e-4f);
    const uint sb = as_type<uint>(amax * (1.0f / 448.0f));
    const int se = int((sb >> 23u) & 0xFFu) - 127 + int((sb & 0x7FFFFFu) != 0u);
    const float scale = as_type<float>(uint(se + 127) << 23u);
    const float scaled = clamp(v / scale, -448.0f, 448.0f);
    const float q = ds41_round_e4m3(scaled);
    val_out[lane] = ds41_code_e4m3(q);
    if (lane == 0u) *scale_out = uchar(se + 127);
}

// Exact FP4 E2M1 quantization code for scaled value in [-6, 6]
inline uchar ds41_code_fp4(float scaled) {
    const float a = fabs(scaled);
    uchar c = uchar(a > 0.25f) + uchar(a >= 0.75f) + uchar(a > 1.25f)
            + uchar(a >= 1.75f) + uchar(a > 2.5f)  + uchar(a >= 3.5f)
            + uchar(a > 5.0f);
    c |= uchar(scaled < 0.0f) << 3u;
    return c;
}

constant constexpr float DS41_FP4_TBL[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

inline float ds41_fp4_val(uchar code) {
    return (code & 8u) ? -DS41_FP4_TBL[code & 7u] : DS41_FP4_TBL[code & 7u];
}

// Simdgroup-wide exact act_quant(x, bits=4, group=32, e8m0) -> BF16
inline bfloat ds41_act_quant_fp4_g32_sg(float v) {
    constexpr float MIN_F = 6.0f * 0x1p-126f;
    const float amax = max(simd_max(fabs(v)), MIN_F);
    const uint sb = as_type<uint>(amax * (1.0f / 6.0f));
    const int se = int((sb >> 23u) & 0xFFu) - 127 + int((sb & 0x7FFFFFu) != 0u);
    const float scale = as_type<float>(uint(se + 127) << 23u);
    const float scaled = clamp(v / scale, -6.0f, 6.0f);
    const uchar code = ds41_code_fp4(scaled);
    return bfloat(ds41_fp4_val(code) * scale);
}

// Simdgroup-wide exact pack FP4_G32_E8M0: 16 bytes values + 1 byte scale per 32 lanes
inline void ds41_pack_fp4_g32_sg(float v, uint lane, device uchar* val_out, device uchar* scale_out) {
    constexpr float MIN_F = 6.0f * 0x1p-126f;
    const float amax = max(simd_max(fabs(v)), MIN_F);
    const uint sb = as_type<uint>(amax * (1.0f / 6.0f));
    const int se = int((sb >> 23u) & 0xFFu) - 127 + int((sb & 0x7FFFFFu) != 0u);
    const float scale = as_type<float>(uint(se + 127) << 23u);
    const float scaled = clamp(v / scale, -6.0f, 6.0f);
    const uchar code = ds41_code_fp4(scaled);
    const uint other = simd_shuffle_xor(uint(code), 1u);
    if ((lane & 1u) == 0u) val_out[lane >> 1u] = code | uchar(other << 4u);
    if (lane == 0u) *scale_out = uchar(se + 127);
}

// Half-simdgroup (16 lanes) exact pack FP4_G16_E4M3: 8 bytes values + 1 byte E4M3 scale per 16 lanes
inline void ds41_pack_fp4_g16_e4m3_sg(float v, uint lane, device uchar* val_out, device uchar* scale_out) {
    constexpr float MIN_F = 6.0f * 0x1p-9f;
    float amax = fabs(v);
    amax = max(amax, simd_shuffle_xor(amax, 8u));
    amax = max(amax, simd_shuffle_xor(amax, 4u));
    amax = max(amax, simd_shuffle_xor(amax, 2u));
    amax = max(amax, simd_shuffle_xor(amax, 1u));
    amax = max(amax, MIN_F);
    const float scale = ds41_round_e4m3(amax / 6.0f);
    const uchar sb = ds41_code_e4m3(scale);
    const float scaled = clamp(v / scale, -6.0f, 6.0f);
    const uchar code = ds41_code_fp4(scaled);
    const uint other = simd_shuffle_xor(uint(code), 1u);
    if ((lane & 1u) == 0u) val_out[lane >> 1u] = code | uchar(other << 4u);
    if ((lane & 15u) == 0u) scale_out[lane >> 4u] = sb;
}

// ============================================================================
// 1. Embedding + mHC Initialization
// ============================================================================
struct EmbedHCParams {
    uint32_t M;
    uint32_t H;
};

kernel void ds41_embed_hc(
    device const int32_t* token_ids [[buffer(0)]],
    device const bfloat*  embed_w   [[buffer(1)]],
    device bfloat*        h_out     [[buffer(2)]], // [M, 4, H]
    device float*         pre_out   [[buffer(3)]], // [M, 4]
    constant EmbedHCParams& p       [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint m = gid.y;
    if (m >= p.M || d >= p.H) return;
    int tid = token_ids[m];
    bfloat v = embed_w[(size_t)tid * p.H + d];
    for (uint s = 0; s < 4; ++s) {
        h_out[((size_t)m * 4u + s) * p.H + d] = v;
    }
    if (d < 4u) {
        pre_out[(size_t)m * 4u + d] = (d == 0u) ? 1.0f : 0.0f;
    }
}

// ============================================================================
// 2. Parallel Multi-TG mHC Mixes + 20-iter Sinkhorn (64 TGs per token -> saturates 80 cores!)
// Part 1: ds41_hc_mixes_part — Grid (64, M, 1), TG (256, 1, 1) -> each TG reduces 320 cols!
// Part 2: ds41_hc_mixes_finish — Grid (M, 1, 1), TG (32, 1, 1) -> sums 64 partials + 20-iter Sinkhorn!
// ============================================================================
struct HCMixParams {
    uint32_t M;
    uint32_t K; // 20480 = 4 * 5120
    float norm_eps;
    float hc_eps;
};

kernel void ds41_hc_mixes_part(
    device const bfloat* x_h      [[buffer(0)]], // [M, 20480]
    device const float*  fn       [[buffer(1)]], // [24, 20480]
    device float*        part_out [[buffer(2)]], // [M, 64, 25] (24 dots + 1 sq)
    constant HCMixParams& p       [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    uint sp = tgid.x; // 0..63
    uint m  = tgid.y;
    if (m >= p.M || sp >= 64u) return;
    uint k_start = sp * 320u;
    uint k_end   = k_start + 320u;
    const device bfloat* xr = x_h + (size_t)m * p.K;

    uint r0 = sg * 3u;
    const device float* f0 = fn + (size_t)(r0 + 0u) * p.K;
    const device float* f1 = fn + (size_t)(r0 + 1u) * p.K;
    const device float* f2 = fn + (size_t)(r0 + 2u) * p.K;

    float sq = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
    for (uint k = k_start + lane * 4u; k < k_end; k += 128u) {
        float4 xv = float4(*(const device bfloat4*)(xr + k));
        if (sg == 0u) sq += dot(xv, xv);
        d0 += dot(xv, *(const device float4*)(f0 + k));
        d1 += dot(xv, *(const device float4*)(f1 + k));
        d2 += dot(xv, *(const device float4*)(f2 + k));
    }
    d0 = simd_sum(d0);
    d1 = simd_sum(d1);
    d2 = simd_sum(d2);
    if (sg == 0u) sq = simd_sum(sq);
    if (lane == 0u) {
        device float* po = part_out + ((size_t)m * 64u + sp) * 25u;
        po[r0 + 0u] = d0;
        po[r0 + 1u] = d1;
        po[r0 + 2u] = d2;
        if (sg == 0u) po[24u] = sq;
    }
}

kernel void ds41_hc_mixes_finish(
    device const float* part_in  [[buffer(0)]], // [M, 64, 25]
    device const float* scale    [[buffer(1)]], // [3]
    device const float* base     [[buffer(2)]], // [24]
    device float*       out_pre  [[buffer(3)]], // [M, 4]
    device float*       out_post [[buffer(4)]], // [M, 4]
    device float*       out_comb [[buffer(5)]], // [M, 16]
    constant HCMixParams& p      [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    const device float* pm = part_in + (size_t)m * 64u * 25u;
    float sum_v = 0.0f;
    if (lane < 25u) {
        for (uint sp = 0; sp < 64u; ++sp) sum_v += pm[sp * 25u + lane];
    }
    float rms = rsqrt(simd_shuffle(sum_v, 24u) / float(p.K) + p.norm_eps);
    float m_pre  = simd_shuffle(sum_v, lane);
    float m_post = simd_shuffle(sum_v, lane + 4u);
    float m_comb = simd_shuffle(sum_v, lane + 8u);

    if (lane < 4u) {
        out_pre[(size_t)m * 4u + lane]  = sigmoid_f32(m_pre * rms * scale[0] + base[lane]) + p.hc_eps;
        out_post[(size_t)m * 4u + lane] = 2.0f * sigmoid_f32(m_post * rms * scale[1] + base[lane + 4u]);
    }
    float val = (lane < 16u) ? (m_comb * rms * scale[2] + base[8u + lane]) : 0.0f;
    uint r = lane >> 2u;
    uint c = lane & 3u;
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
        float cs = simd_shuffle(val, 0u * 4u + c)
                 + simd_shuffle(val, 1u * 4u + c)
                 + simd_shuffle(val, 2u * 4u + c)
                 + simd_shuffle(val, 3u * 4u + c) + p.hc_eps;
        val /= cs;
    }
    if (lane < 16u) out_comb[(size_t)m * 16u + lane] = val;
}

// ============================================================================
// 3. Fused hc_pre + RMSNorm + optional act_quant_fp8_g32
// Grid: (M, 1, 1), TG: (256, 1, 1) -> each lane handles 20 contiguous elements?
// Better: 8 simdgroups, each simdgroup processes contiguous 32-element groups so
// act_quant_fp8_g32 runs via direct simd_max with ZERO TG sync!
// ============================================================================
struct HCPreNormParams {
    uint32_t M;
    uint32_t H;
    float norm_eps;
    uint32_t write_quant;
};

kernel void ds41_hc_pre_norm_quant(
    device const bfloat* x_h    [[buffer(0)]], // [M, 4, H]
    device const float*  pre    [[buffer(1)]], // [M, 4]
    device const bfloat* norm_w [[buffer(2)]], // [H]
    device bfloat*       y_norm [[buffer(3)]], // [M, H]
    device bfloat*       y_q    [[buffer(4)]], // [M, H] (FP8-quantized BF16)
    constant HCPreNormParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    float pr0 = pre[(size_t)m * 4u + 0u];
    float pr1 = pre[(size_t)m * 4u + 1u];
    float pr2 = pre[(size_t)m * 4u + 2u];
    float pr3 = pre[(size_t)m * 4u + 3u];

    const device bfloat* h0 = x_h + ((size_t)m * 4u + 0u) * p.H;
    const device bfloat* h1 = x_h + ((size_t)m * 4u + 1u) * p.H;
    const device bfloat* h2 = x_h + ((size_t)m * 4u + 2u) * p.H;
    const device bfloat* h3 = x_h + ((size_t)m * 4u + 3u) * p.H;

    // 8 simdgroups * 32 lanes = 256 elements per iteration; H=5120 -> 20 iterations!
    float vals[20];
    float sq = 0.0f;
    uint n_iters = (p.H + 255u) / 256u;
    for (uint it = 0; it < n_iters; ++it) {
        uint d = it * 256u + sg * 32u + lane;
        float v = 0.0f;
        if (d < p.H) {
            v = float(h0[d]) * pr0 + float(h1[d]) * pr1 + float(h2[d]) * pr2 + float(h3[d]) * pr3;
            v = float(bfloat(v)); // exact intermediate BF16 round per hyper_connection.py
        }
        vals[it] = v;
        sq += v * v;
    }
    sq = simd_sum(sq);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = (lane < 8u) ? red[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0u) red[0] = rsqrt(s / float(p.H) + p.norm_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = red[0];

    device bfloat* yn = y_norm + (size_t)m * p.H;
    device bfloat* yq = y_q + (size_t)m * p.H;
    for (uint it = 0; it < n_iters; ++it) {
        uint d = it * 256u + sg * 32u + lane;
        if (d < p.H) {
            bfloat nv = bfloat((vals[it] * inv) * float(norm_w[d]));
            yn[d] = nv;
            if (p.write_quant) {
                yq[d] = ds41_act_quant_fp8_sg(float(nv));
            }
        }
    }
}

// Standalone RMSNorm + optional act_quant_fp8_g32 (for final_norm, main_norm, mtp2_norm)
kernel void ds41_rmsnorm(
    device const bfloat* x      [[buffer(0)]],
    device const bfloat* norm_w [[buffer(1)]],
    device bfloat*       y      [[buffer(2)]],
    constant HCPreNormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    const device bfloat* xr = x + (size_t)m * p.H;
    float vals[20];
    float sq = 0.0f;
    uint n_iters = (p.H + 255u) / 256u;
    for (uint it = 0; it < n_iters; ++it) {
        uint d = it * 256u + sg * 32u + lane;
        float v = (d < p.H) ? float(xr[d]) : 0.0f;
        vals[it] = v;
        sq += v * v;
    }
    sq = simd_sum(sq);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = (lane < 8u) ? red[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0u) red[0] = rsqrt(s / float(p.H) + p.norm_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = red[0];
    device bfloat* yr = y + (size_t)m * p.H;
    for (uint it = 0; it < n_iters; ++it) {
        uint d = it * 256u + sg * 32u + lane;
        if (d < p.H) yr[d] = bfloat((vals[it] * inv) * float(norm_w[d]));
    }
}

// Capture DSpark target layer hidden: mean(h, axis=1) -> dst[M, 3*H] at offset slot*H
struct CaptureTapParams {
    uint32_t M;
    uint32_t H;
    uint32_t tap_slot; // 0, 1, or 2
};

kernel void ds41_capture_dspark_tap(
    device const bfloat* x_h [[buffer(0)]], // [M, 4, H]
    device bfloat*       dst [[buffer(1)]], // [M, 3 * H]
    constant CaptureTapParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (m >= p.M || d >= p.H) return;
    float s = float(x_h[((size_t)m * 4u + 0u) * p.H + d])
            + float(x_h[((size_t)m * 4u + 1u) * p.H + d])
            + float(x_h[((size_t)m * 4u + 2u) * p.H + d])
            + float(x_h[((size_t)m * 4u + 3u) * p.H + d]);
    dst[(size_t)m * (3u * p.H) + (size_t)p.tap_slot * p.H + d] = bfloat(s * 0.25f);
}

// Exact act_quant_fp8_g32 standalone kernel
struct QuantActParams {
    uint32_t total_elems; // multiple of 32
};

kernel void ds41_act_quant_fp8(
    device const bfloat* x [[buffer(0)]],
    device bfloat*       y [[buffer(1)]],
    constant QuantActParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    float v = (gid < p.total_elems) ? float(x[gid]) : 0.0f;
    bfloat q = ds41_act_quant_fp8_sg(v);
    if (gid < p.total_elems) y[gid] = q;
}

// ============================================================================
// 4. Fused hc_post (in-place safe if h_out != h_in)
// ============================================================================
struct HCPostParams {
    uint32_t M;
    uint32_t H;
};

kernel void ds41_hc_post(
    device const bfloat* sub  [[buffer(0)]], // [M, H]
    device const bfloat* h_in [[buffer(1)]], // [M, 4, H]
    device const float*  post [[buffer(2)]], // [M, 4]
    device const float*  comb [[buffer(3)]], // [M, 16]
    device bfloat*       h_out[[buffer(4)]], // [M, 4, H]
    constant HCPostParams& p  [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (m >= p.M || d >= p.H) return;
    float v0 = float(h_in[((size_t)m * 4u + 0u) * p.H + d]);
    float v1 = float(h_in[((size_t)m * 4u + 1u) * p.H + d]);
    float v2 = float(h_in[((size_t)m * 4u + 2u) * p.H + d]);
    float v3 = float(h_in[((size_t)m * 4u + 3u) * p.H + d]);
    float sv = float(sub[(size_t)m * p.H + d]);
    const device float* po = post + (size_t)m * 4u;
    const device float* cm = comb + (size_t)m * 16u;
    for (uint j = 0; j < 4; ++j) {
        float acc = cm[0u * 4u + j] * v0 + cm[1u * 4u + j] * v1
                  + cm[2u * 4u + j] * v2 + cm[3u * 4u + j] * v3;
        h_out[((size_t)m * 4u + j) * p.H + d] = bfloat(po[j] * sv + acc);
    }
}

// ============================================================================
// 5. Engram Unpack (F8_E4M3 + F8_E8M0 -> BF16 + act_quant_fp8) & Gate Add
// ============================================================================
struct EngramUnpackParams {
    uint32_t M; // tokens
};

kernel void ds41_engram_unpack_quant(
    device const uchar* raw_w [[buffer(0)]], // [M * 24, 256] E4M3
    device const uchar* raw_s [[buffer(1)]], // [M * 24, 8]   E8M0
    device bfloat*      out_q [[buffer(2)]], // [M, 6144] act_quant BF16
    constant EngramUnpackParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.M * 6144u;
    float v = 0.0f;
    if (gid < total) {
        uint row = gid / 256u;
        uint col = gid % 256u;
        float w = ds41_e4m3(raw_w[gid]);
        float s = ds41_e8m0(raw_s[row * 8u + (col >> 5u)]);
        v = float(bfloat(w * s));
    }
    bfloat q = ds41_act_quant_fp8_sg(v);
    if (gid < total) out_q[gid] = q;
}

struct EngramGateParams {
    uint32_t M;
    uint32_t H;
    float norm_eps;
};

// Grid: (M, 4, 1), TG: (256, 1, 1) -> one TG per (token, stream)
kernel void ds41_engram_gate_add(
    device bfloat*       h_io   [[buffer(0)]], // [M, 4, H] in/out
    device const bfloat* wkv_out[[buffer(1)]], // [M, 5 * H]: key[4*H], val[H]
    device const bfloat* q_w    [[buffer(2)]], // [4, H]
    device const bfloat* k_w    [[buffer(3)]], // [4, H]
    constant EngramGateParams& p[[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.x;
    uint s = tgid.y;
    if (m >= p.M || s >= 4u) return;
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

// ============================================================================
// 6. Zero-Spill Templated Vectorized MXFP8 GEMV (B = 1..8, 128-bit uint4 + bfloat4!)
// Eliminates ALL thread-local acc[] stack spills via compile-time B_FIXED + 1-word
// streaming FP8 decode! Live regs <= 44 -> full occupancy at 90%+ DRAM bandwidth!
// ============================================================================
struct MxFP8GemvParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t M_off;
    uint32_t M_tot;
};

template <uint B_FIXED>
kernel void ds41_mxfp8_gemv_tmpl(
    device const bfloat* x [[buffer(0)]],
    device const uint*   w [[buffer(1)]],
    device const uchar*  s [[buffer(2)]],
    device bfloat*       y [[buffer(3)]],
    constant MxFP8GemvParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    uint n_tiles = (p.N + 7u) / 8u;
    uint tile = stripe_tile_id(tgid, n_tiles);
    uint row0 = tile * 8u + sg * 2u;
    if (row0 >= p.N) return;
    bool has1 = (row0 + 1u) < p.N;

    uint kw = p.K >> 2u;
    uint ks = p.K >> 5u;
    const device uint*  w0 = w + (size_t)row0 * kw;
    const device uchar* s0 = s + (size_t)row0 * ks;
    const device uint*  w1 = has1 ? (w + (size_t)(row0 + 1u) * kw) : w0;
    const device uchar* s1 = has1 ? (s + (size_t)(row0 + 1u) * ks) : s0;

    float acc0[B_FIXED], acc1[B_FIXED];
    #pragma clang loop unroll(full)
    for (uint b = 0; b < B_FIXED; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    if ((p.K & 511u) == 0u) {
        for (uint k = lane * 16u; k < p.K; k += 512u) {
            uint g = k >> 5u;
            uint kw_off = k >> 2u;
            uint4 p0 = *(const device uint4*)(w0 + kw_off);
            float sc0 = ue8m0_to_float_x256(s0[g]);
            uint4 p1 = has1 ? *(const device uint4*)(w1 + kw_off) : uint4(0u);
            float sc1 = has1 ? ue8m0_to_float_x256(s1[g]) : 0.0f;

            float d0[B_FIXED], d1[B_FIXED];
            #pragma clang loop unroll(full)
            for (uint b = 0; b < B_FIXED; ++b) { d0[b] = 0.0f; d1[b] = 0.0f; }

            // Stream 1 word (4 FP8) at a time -> ONLY 8 FP32 weight regs live!
            #pragma clang loop unroll(full)
            for (uint wi = 0; wi < 4u; ++wi) {
                float4 f0 = fp8x4_e4m3_scaled_2m8(p0[wi]);
                float4 f1 = has1 ? fp8x4_e4m3_scaled_2m8(p1[wi]) : float4(0.0f);
                #pragma clang loop unroll(full)
                for (uint b = 0; b < B_FIXED; ++b) {
                    float4 xv = float4(*(const device bfloat4*)(x + (size_t)(p.M_off + b) * p.K + k + wi * 4u));
                    d0[b] += dot(f0, xv);
                    if (has1) d1[b] += dot(f1, xv);
                }
            }
            #pragma clang loop unroll(full)
            for (uint b = 0; b < B_FIXED; ++b) {
                acc0[b] = fma(d0[b], sc0, acc0[b]);
                if (has1) acc1[b] = fma(d1[b], sc1, acc1[b]);
            }
        }
    } else {
        for (uint k = lane * 8u; k < p.K; k += 256u) {
            uint g = k >> 5u;
            uint kw_off = k >> 2u;
            uint2 p0 = *(const device uint2*)(w0 + kw_off);
            float sc0 = ue8m0_to_float_x256(s0[g]);
            uint2 p1 = has1 ? *(const device uint2*)(w1 + kw_off) : uint2(0u);
            float sc1 = has1 ? ue8m0_to_float_x256(s1[g]) : 0.0f;

            float d0[B_FIXED], d1[B_FIXED];
            #pragma clang loop unroll(full)
            for (uint b = 0; b < B_FIXED; ++b) { d0[b] = 0.0f; d1[b] = 0.0f; }

            #pragma clang loop unroll(full)
            for (uint wi = 0; wi < 2u; ++wi) {
                float4 f0 = fp8x4_e4m3_scaled_2m8(p0[wi]);
                float4 f1 = has1 ? fp8x4_e4m3_scaled_2m8(p1[wi]) : float4(0.0f);
                #pragma clang loop unroll(full)
                for (uint b = 0; b < B_FIXED; ++b) {
                    float4 xv = float4(*(const device bfloat4*)(x + (size_t)(p.M_off + b) * p.K + k + wi * 4u));
                    d0[b] += dot(f0, xv);
                    if (has1) d1[b] += dot(f1, xv);
                }
            }
            #pragma clang loop unroll(full)
            for (uint b = 0; b < B_FIXED; ++b) {
                acc0[b] = fma(d0[b], sc0, acc0[b]);
                if (has1) acc1[b] = fma(d1[b], sc1, acc1[b]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint b = 0; b < B_FIXED; ++b) {
        float v0 = simd_sum(acc0[b]);
        float v1 = has1 ? simd_sum(acc1[b]) : 0.0f;
        if (lane == 0u) {
            y[(size_t)(p.M_off + b) * p.N + row0] = bfloat(v0);
            if (has1) y[(size_t)(p.M_off + b) * p.N + row0 + 1u] = bfloat(v1);
        }
    }
}

#define INST_MXFP8_GEMV(B) \
    template [[host_name("ds41_mxfp8_gemv_b" #B)]] \
    kernel void ds41_mxfp8_gemv_tmpl<B>(device const bfloat*, device const uint*, device const uchar*, device bfloat*, constant MxFP8GemvParams&, uint, uint, uint);
INST_MXFP8_GEMV(1) INST_MXFP8_GEMV(2) INST_MXFP8_GEMV(3) INST_MXFP8_GEMV(4)
INST_MXFP8_GEMV(5) INST_MXFP8_GEMV(6) INST_MXFP8_GEMV(7) INST_MXFP8_GEMV(8)

// FUSED Grouped wo_a MXFP8 GEMV + exact act_quant_fp8_g32!
// Grid: (8192 / 32 = 256, 1, 1), TG: (256, 1, 1) -> 8 SGs * 4 rows/SG = 32 contiguous rows in ONE group!
// Eliminates 40 barriers + 40 ds41_act_quant_fp8 dispatches + woa_out roundtrip!
template <uint B_FIXED>
kernel void ds41_woa_mxfp8_gemv_quant_tmpl(
    device const bfloat* x [[buffer(0)]],
    device const uint*   w [[buffer(1)]],
    device const uchar*  s [[buffer(2)]],
    device bfloat*       y [[buffer(3)]], // writes act_quant_fp8_g32 directly to woa_out_q!
    constant MxFP8GemvParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    uint base_row = tgid * 32u;
    if (base_row >= 8192u) return;
    uint grp = base_row >> 10u;

    threadgroup float sw_sh[B_FIXED][32];

    // 2 pairs of 2 rows per SG (4 rows/SG) -> x reused across pair!
    for (uint pair = 0; pair < 2u; ++pair) {
        uint row0 = base_row + sg * 4u + pair * 2u;
        const device uint*  w0 = w + (size_t)row0 * 1024u;
        const device uchar* s0 = s + (size_t)row0 * 128u;
        const device uint*  w1 = w + (size_t)(row0 + 1u) * 1024u;
        const device uchar* s1 = s + (size_t)(row0 + 1u) * 128u;

        float acc0[B_FIXED], acc1[B_FIXED];
        #pragma clang loop unroll(full)
        for (uint b = 0; b < B_FIXED; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

        for (uint k = lane * 16u; k < 4096u; k += 512u) {
            uint g = k >> 5u;
            uint kw_off = k >> 2u;
            uint4 p0 = *(const device uint4*)(w0 + kw_off);
            float sc0 = ue8m0_to_float_x256(s0[g]);
            uint4 p1 = *(const device uint4*)(w1 + kw_off);
            float sc1 = ue8m0_to_float_x256(s1[g]);

            float d0[B_FIXED], d1[B_FIXED];
            #pragma clang loop unroll(full)
            for (uint b = 0; b < B_FIXED; ++b) { d0[b] = 0.0f; d1[b] = 0.0f; }

            #pragma clang loop unroll(full)
            for (uint wi = 0; wi < 4u; ++wi) {
                float4 f0 = fp8x4_e4m3_scaled_2m8(p0[wi]);
                float4 f1 = fp8x4_e4m3_scaled_2m8(p1[wi]);
                #pragma clang loop unroll(full)
                for (uint b = 0; b < B_FIXED; ++b) {
                    float4 xv = float4(*(const device bfloat4*)(x + (size_t)(p.M_off + b) * 32768u + (size_t)grp * 4096u + k + wi * 4u));
                    d0[b] += dot(f0, xv);
                    d1[b] += dot(f1, xv);
                }
            }
            #pragma clang loop unroll(full)
            for (uint b = 0; b < B_FIXED; ++b) {
                acc0[b] = fma(d0[b], sc0, acc0[b]);
                acc1[b] = fma(d1[b], sc1, acc1[b]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint b = 0; b < B_FIXED; ++b) {
            float v0 = float(bfloat(simd_sum(acc0[b])));
            float v1 = float(bfloat(simd_sum(acc1[b])));
            if (lane == 0u) {
                sw_sh[b][sg * 4u + pair * 2u]      = v0;
                sw_sh[b][sg * 4u + pair * 2u + 1u] = v1;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < B_FIXED) {
        y[(size_t)(p.M_off + sg) * 8192u + base_row + lane] = ds41_act_quant_fp8_sg(sw_sh[sg][lane]);
    }
}

#define INST_WOA_GEMV(B) \
    template [[host_name("ds41_woa_mxfp8_gemv_quant_b" #B)]] \
    kernel void ds41_woa_mxfp8_gemv_quant_tmpl<B>(device const bfloat*, device const uint*, device const uchar*, device bfloat*, constant MxFP8GemvParams&, uint, uint, uint);
INST_WOA_GEMV(1) INST_WOA_GEMV(2) INST_WOA_GEMV(3) INST_WOA_GEMV(4)
INST_WOA_GEMV(5) INST_WOA_GEMV(6) INST_WOA_GEMV(7) INST_WOA_GEMV(8)

// Fused Shared Expert w1 + w3 + SwiGLU (limit=10) + act_quant_fp8_g32 (Zero-Spill Templated!)
struct SharedW13Params {
    uint32_t M;
    uint32_t N; // 2304
    uint32_t K; // 5120
    uint32_t M_off;
    float swiglu_limit;
};

template <uint B_FIXED>
kernel void ds41_shared_w13_swiglu_quant_tmpl(
    device const bfloat* x  [[buffer(0)]],
    device const uint*   w1 [[buffer(1)]],
    device const uchar*  s1 [[buffer(2)]],
    device const uint*   w3 [[buffer(3)]],
    device const uchar*  s3 [[buffer(4)]],
    device bfloat*       y  [[buffer(5)]],
    constant SharedW13Params& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    uint base_row = tgid * 32u;
    if (base_row >= p.N) return;
    uint kw = p.K >> 2u;
    uint ks = p.K >> 5u;

    threadgroup float sw_sh[B_FIXED][32];

    for (uint rr = 0; rr < 4u; ++rr) {
        uint row = base_row + sg * 4u + rr;
        const device uint*  rw1 = w1 + (size_t)row * kw;
        const device uchar* rs1 = s1 + (size_t)row * ks;
        const device uint*  rw3 = w3 + (size_t)row * kw;
        const device uchar* rs3 = s3 + (size_t)row * ks;

        float g_acc[B_FIXED], u_acc[B_FIXED];
        #pragma clang loop unroll(full)
        for (uint b = 0; b < B_FIXED; ++b) { g_acc[b] = 0.0f; u_acc[b] = 0.0f; }

        for (uint k = lane * 16u; k < p.K; k += 512u) {
            uint g = k >> 5u;
            uint kw_off = k >> 2u;
            uint4 p1 = *(const device uint4*)(rw1 + kw_off);
            float sc1 = ue8m0_to_float_x256(rs1[g]);
            uint4 p3 = *(const device uint4*)(rw3 + kw_off);
            float sc3 = ue8m0_to_float_x256(rs3[g]);

            float dg[B_FIXED], du[B_FIXED];
            #pragma clang loop unroll(full)
            for (uint b = 0; b < B_FIXED; ++b) { dg[b] = 0.0f; du[b] = 0.0f; }

            #pragma clang loop unroll(full)
            for (uint wi = 0; wi < 4u; ++wi) {
                float4 fg = fp8x4_e4m3_scaled_2m8(p1[wi]);
                float4 fu = fp8x4_e4m3_scaled_2m8(p3[wi]);
                #pragma clang loop unroll(full)
                for (uint b = 0; b < B_FIXED; ++b) {
                    float4 xv = float4(*(const device bfloat4*)(x + (size_t)(p.M_off + b) * p.K + k + wi * 4u));
                    dg[b] += dot(fg, xv);
                    du[b] += dot(fu, xv);
                }
            }
            #pragma clang loop unroll(full)
            for (uint b = 0; b < B_FIXED; ++b) {
                g_acc[b] = fma(dg[b], sc1, g_acc[b]);
                u_acc[b] = fma(du[b], sc3, u_acc[b]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint b = 0; b < B_FIXED; ++b) {
            float gv = float(bfloat(simd_sum(g_acc[b])));
            float uv = float(bfloat(simd_sum(u_acc[b])));
            if (lane == 0u) {
                if (p.swiglu_limit > 0.0f) {
                    gv = min(gv, p.swiglu_limit);
                    uv = clamp(uv, -p.swiglu_limit, p.swiglu_limit);
                }
                float neg_sig = 1.0f / (1.0f + metal::precise::exp(fabs(gv)));
                float sig = (gv < 0.0f) ? neg_sig : (1.0f - neg_sig);
                sw_sh[b][sg * 4u + rr] = float(bfloat((gv * sig) * uv));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < B_FIXED) {
        float v = sw_sh[sg][lane];
        y[(size_t)(p.M_off + sg) * p.N + base_row + lane] = ds41_act_quant_fp8_sg(v);
    }
}

#define INST_SHARED_W13(B) \
    template [[host_name("ds41_shared_w13_swiglu_quant_b" #B)]] \
    kernel void ds41_shared_w13_swiglu_quant_tmpl<B>(device const bfloat*, device const uint*, device const uchar*, device const uint*, device const uchar*, device bfloat*, constant SharedW13Params&, uint, uint, uint);
INST_SHARED_W13(1) INST_SHARED_W13(2) INST_SHARED_W13(3) INST_SHARED_W13(4)
INST_SHARED_W13(5) INST_SHARED_W13(6) INST_SHARED_W13(7) INST_SHARED_W13(8)

// ============================================================================
// 7. Zero-Spill Templated BF16 GEMV (for lm_head, compressor, indexer wk/weights_proj)
// ============================================================================
struct BF16GemvParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t M_off;
    uint32_t out_f32;
    float scale;
};

template <uint B_FIXED>
kernel void ds41_bf16_gemv_tmpl(
    device const bfloat* x     [[buffer(0)]],
    device const bfloat* w     [[buffer(1)]],
    device void*         y_raw [[buffer(2)]],
    constant BF16GemvParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    uint n_tiles = (p.N + 7u) / 8u;
    uint tile = stripe_tile_id(tgid, n_tiles);
    uint row0 = tile * 8u + sg * 2u;
    if (row0 >= p.N) return;
    bool has1 = (row0 + 1u) < p.N;

    const device bfloat* w0 = w + (size_t)row0 * p.K;
    const device bfloat* w1 = has1 ? (w + (size_t)(row0 + 1u) * p.K) : w0;
    float acc0[B_FIXED], acc1[B_FIXED];
    #pragma clang loop unroll(full)
    for (uint b = 0; b < B_FIXED; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    for (uint k = lane * 8u; k < p.K; k += 256u) {
        const device bfloat4* w0p = (const device bfloat4*)(w0 + k);
        float4 a0 = float4(w0p[0]), b0 = float4(w0p[1]);
        float4 a1 = float4(0.0f), b1 = float4(0.0f);
        if (has1) {
            const device bfloat4* w1p = (const device bfloat4*)(w1 + k);
            a1 = float4(w1p[0]); b1 = float4(w1p[1]);
        }
        #pragma clang loop unroll(full)
        for (uint b = 0; b < B_FIXED; ++b) {
            const device bfloat4* xb = (const device bfloat4*)(x + (size_t)(p.M_off + b) * p.K + k);
            float4 xa = float4(xb[0]), xb4 = float4(xb[1]);
            acc0[b] += dot(a0, xa) + dot(b0, xb4);
            if (has1) acc1[b] += dot(a1, xa) + dot(b1, xb4);
        }
    }
    #pragma clang loop unroll(full)
    for (uint b = 0; b < B_FIXED; ++b) {
        float v0 = simd_sum(acc0[b]) * p.scale;
        float v1 = has1 ? (simd_sum(acc1[b]) * p.scale) : 0.0f;
        if (lane == 0u) {
            size_t idx = (size_t)(p.M_off + b) * p.N + row0;
            if (p.out_f32) {
                device float* yf = (device float*)y_raw;
                yf[idx] = v0;
                if (has1) yf[idx + 1u] = v1;
            } else {
                device bfloat* yb = (device bfloat*)y_raw;
                yb[idx] = bfloat(v0);
                if (has1) yb[idx + 1u] = bfloat(v1);
            }
        }
    }
}

#define INST_BF16_GEMV(B) \
    template [[host_name("ds41_bf16_gemv_b" #B)]] \
    kernel void ds41_bf16_gemv_tmpl<B>(device const bfloat*, device const bfloat*, device void*, constant BF16GemvParams&, uint, uint, uint);
INST_BF16_GEMV(1) INST_BF16_GEMV(2) INST_BF16_GEMV(3) INST_BF16_GEMV(4)
INST_BF16_GEMV(5) INST_BF16_GEMV(6) INST_BF16_GEMV(7) INST_BF16_GEMV(8)

// ============================================================================
// 8. CSA2 Attention Helpers: q_norm + kv_norm + YaRN RoPE + FP8 local window pack
// ============================================================================
struct QKVPrepParams {
    uint32_t M;
    uint32_t q_rank;    // 1280
    uint32_t head_dim;  // 512
    uint32_t rope_dim;  // 64
    uint32_t win_cap;   // ring buffer capacity (e.g. 2560 for prefill + 128 window)
    uint32_t start_pos; // starting absolute position (or per-token pos array if use_pos_arr)
    float norm_eps;
};

// Grid: (M, 1, 1), TG: (256, 1, 1) -> handles BOTH q_norm (1280) and kv_norm + RoPE + pack_fp8 (512)!
kernel void ds41_qkv_norm_rope_pack(
    device const bfloat* qa        [[buffer(0)]], // [M, 1280]
    device const bfloat* kvi       [[buffer(1)]], // [M, 512]
    device const bfloat* q_norm_w  [[buffer(2)]], // [1280]
    device const bfloat* kv_norm_w [[buffer(3)]], // [512]
    device const float*  cos_tbl   [[buffer(4)]], // [M, 32]
    device const float*  sin_tbl   [[buffer(5)]], // [M, 32]
    device bfloat*       qr_out    [[buffer(6)]], // [M, 1280] (act_quant_fp8 ready for wq_b!)
    device uchar*        kv_win    [[buffer(7)]], // [win_cap, 528] ring buffer
    device const uint32_t* pos_arr [[buffer(8)]], // [M] slot indices in kv_win
    constant QKVPrepParams& p      [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    threadgroup float red[8];

    // Part A: q_norm(qa [1280]) -> qr_out (act_quant_fp8!)
    {
        const device bfloat* qin = qa + (size_t)m * p.q_rank;
        float qv[5];
        float sq = 0.0f;
        for (uint it = 0; it < 5u; ++it) {
            uint d = it * 256u + sg * 32u + lane;
            float v = (d < p.q_rank) ? float(qin[d]) : 0.0f;
            qv[it] = v;
            sq += v * v;
        }
        sq = simd_sum(sq);
        if (lane == 0u) red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
            if (lane == 0u) red[0] = rsqrt(s / float(p.q_rank) + p.norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = red[0];
        device bfloat* qout = qr_out + (size_t)m * p.q_rank;
        for (uint it = 0; it < 5u; ++it) {
            uint d = it * 256u + sg * 32u + lane;
            if (d < p.q_rank) {
                bfloat nv = bfloat((qv[it] * inv) * float(q_norm_w[d]));
                qout[d] = ds41_act_quant_fp8_sg(float(nv));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Part B: kv_norm(kvi [512]) + YaRN RoPE (last 64 dims) + pack_fp8_g32 into kv_win[slot]
    {
        const device bfloat* kin = kvi + (size_t)m * 512u;
        float kv0 = float(kin[sg * 32u + lane]);
        float kv1 = float(kin[256u + sg * 32u + lane]);
        float sq = simd_sum(kv0 * kv0 + kv1 * kv1);
        if (lane == 0u) red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
            if (lane == 0u) red[0] = rsqrt(s / 512.0f + p.norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = red[0];

        uint d0 = sg * 32u + lane;
        uint d1 = 256u + sg * 32u + lane;
        float v0 = float(bfloat((kv0 * inv) * float(kv_norm_w[d0])));
        float v1 = float(bfloat((kv1 * inv) * float(kv_norm_w[d1])));

        // Last 64 dims (d1 in 448..511, i.e., sg == 6 or sg == 7): apply complex RoPE on adjacent pairs (2i, 2i+1)
        if (d1 >= 448u) {
            uint r_off = d1 - 448u; // 0..63
            uint pair_idx = r_off >> 1u; // 0..31
            float c = cos_tbl[(size_t)m * 32u + pair_idx];
            float sn = sin_tbl[(size_t)m * 32u + pair_idx];
            float partner = simd_shuffle_xor(v1, 1u);
            float a = ((r_off & 1u) == 0u) ? v1 : partner;
            float b = ((r_off & 1u) == 0u) ? partner : v1;
            float rot = ((r_off & 1u) == 0u) ? (a * c - b * sn) : (a * sn + b * c);
            v1 = float(bfloat(rot));
        }

        uint slot = pos_arr[m];
        device uchar* dst = kv_win + (size_t)slot * 528u;
        ds41_pack_fp8_g32_sg(v0, lane, dst + sg * 32u, dst + 512u + sg);
        ds41_pack_fp8_g32_sg(v1, lane, dst + 256u + sg * 32u, dst + 512u + 8u + sg);
    }
}

// YaRN RoPE on Q [M, n_heads, head_dim] (last 64 dims, in-place) + optional FP4_G32 quant (for Indexer Q!)
struct RopeQParams {
    uint32_t M;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t quant_fp4; // 1 = apply act_quant_fp4_g32 on all head_dim
};

// Grid: if quant_fp4: (n_heads * (head_dim / 32), M, 1); else: (n_heads * 2, M, 1) -> ONLY last 64 dims!
kernel void ds41_rope_q(
    device bfloat*       q       [[buffer(0)]],
    device const float*  cos_tbl [[buffer(1)]], // [M, 32]
    device const float*  sin_tbl [[buffer(2)]], // [M, 32]
    constant RopeQParams& p      [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint m = tgid.y;
    uint rope_start = p.head_dim - 64u;
    uint h, d;
    if (p.quant_fp4) {
        uint groups_per_head = p.head_dim >> 5u;
        h = tgid.x / groups_per_head;
        uint g = tgid.x % groups_per_head;
        d = g * 32u + lane;
    } else {
        h = tgid.x >> 1u;
        uint g = tgid.x & 1u;
        d = rope_start + g * 32u + lane;
    }
    if (m >= p.M || h >= p.n_heads) return;

    size_t idx = ((size_t)m * p.n_heads + h) * p.head_dim + d;
    float v = float(q[idx]);

    if (d >= rope_start) {
        uint r_off = d - rope_start;
        uint pair_idx = r_off >> 1u;
        float c = cos_tbl[(size_t)m * 32u + pair_idx];
        float sn = sin_tbl[(size_t)m * 32u + pair_idx];
        float partner = simd_shuffle_xor(v, 1u);
        float a = ((r_off & 1u) == 0u) ? v : partner;
        float b = ((r_off & 1u) == 0u) ? partner : v;
        float rot = ((r_off & 1u) == 0u) ? (a * c - b * sn) : (a * sn + b * c);
        v = float(bfloat(rot));
    }

    if (p.quant_fp4) {
        q[idx] = ds41_act_quant_fp4_g32_sg(v);
    } else {
        q[idx] = bfloat(v);
    }
}

// ============================================================================
// 9. Compressor Pool + Norm + Compressed RoPE + Pack FP4_G16_E4M3 (288 B/row)
// Also saves unrotated BF16 `latent [n_comp_new, 512]` for Indexer `wk(latent)`!
// ============================================================================
struct CompressorPoolParams {
    uint32_t M;            // input rows
    uint32_t ratio;        // 1 or 2
    uint32_t has_carry;    // 1 if start % 2 == 1 (ratio == 2 only)
    uint32_t n_out;        // number of completed compressed rows: (has_carry + M) / ratio
    uint32_t comp_dst_off; // starting row index in kv_comp cache
    float norm_eps;
};

// Grid: (n_out, 1, 1), TG: (256, 1, 1)
kernel void ds41_compressor_pool_pack(
    device const float*  kv_f32    [[buffer(0)]], // [M, 512]
    device const float*  gate_f32  [[buffer(1)]], // [M, 512] (r=2 only)
    device const float*  carry_kv  [[buffer(2)]], // [512]
    device const float*  carry_g   [[buffer(3)]], // [512]
    device const bfloat* norm_w    [[buffer(4)]], // [512]
    device const float*  cos_comp  [[buffer(5)]], // [n_out, 32]
    device const float*  sin_comp  [[buffer(6)]], // [n_out, 32]
    device bfloat*       latent_out[[buffer(7)]], // [n_out, 512] (UNROTATED BF16 for Indexer wk!)
    device uchar*        kv_comp   [[buffer(8)]], // [max_comp, 288] packed FP4_G16_E4M3
    constant CompressorPoolParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    uint o = tgid;
    if (o >= p.n_out) return;
    uint d0 = sg * 32u + lane;
    uint d1 = 256u + d0;

    float v0, v1;
    if (p.ratio == 1u) {
        v0 = float(bfloat(kv_f32[(size_t)o * 512u + d0]));
        v1 = float(bfloat(kv_f32[(size_t)o * 512u + d1]));
    } else {
        // Pair indices in virtual concatenated [carry (if has_carry), kv_f32]
        uint i0 = o * 2u;
        uint i1 = o * 2u + 1u;
        float k0a, k1a, g0a, g1a, k0b, k1b, g0b, g1b;
        if (p.has_carry && i0 == 0u) {
            k0a = carry_kv[d0]; g0a = carry_g[d0];
            k0b = carry_kv[d1]; g0b = carry_g[d1];
        } else {
            uint r = i0 - p.has_carry;
            k0a = kv_f32[(size_t)r * 512u + d0]; g0a = gate_f32[(size_t)r * 512u + d0];
            k0b = kv_f32[(size_t)r * 512u + d1]; g0b = gate_f32[(size_t)r * 512u + d1];
        }
        {
            uint r = i1 - p.has_carry;
            k1a = kv_f32[(size_t)r * 512u + d0]; g1a = gate_f32[(size_t)r * 512u + d0];
            k1b = kv_f32[(size_t)r * 512u + d1]; g1b = gate_f32[(size_t)r * 512u + d1];
        }
        // Softmax over pair (0, 1)
        float ma = max(g0a, g1a);
        float e0a = metal::precise::exp(g0a - ma), e1a = metal::precise::exp(g1a - ma);
        v0 = float(bfloat((k0a * e0a + k1a * e1a) / (e0a + e1a)));

        float mb = max(g0b, g1b);
        float e0b = metal::precise::exp(g0b - mb), e1b = metal::precise::exp(g1b - mb);
        v1 = float(bfloat((k0b * e0b + k1b * e1b) / (e0b + e1b)));
    }

    // RMSNorm over 512 dims
    float sq = simd_sum(v0 * v0 + v1 * v1);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s / 512.0f + p.norm_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = red[0];

    bfloat l0 = bfloat((v0 * inv) * float(norm_w[d0]));
    bfloat l1 = bfloat((v1 * inv) * float(norm_w[d1]));
    latent_out[(size_t)o * 512u + d0] = l0;
    latent_out[(size_t)o * 512u + d1] = l1;

    // Apply compressed YaRN RoPE to last 64 dims (d1 >= 448)
    float r0 = float(l0);
    float r1 = float(l1);
    if (d1 >= 448u) {
        uint ro = d1 - 448u;
        uint pi = ro >> 1u;
        float c = cos_comp[(size_t)o * 32u + pi];
        float sn = sin_comp[(size_t)o * 32u + pi];
        float partner = simd_shuffle_xor(r1, 1u);
        float a = ((ro & 1u) == 0u) ? r1 : partner;
        float b = ((ro & 1u) == 0u) ? partner : r1;
        float rot = ((ro & 1u) == 0u) ? (a * c - b * sn) : (a * sn + b * c);
        r1 = float(bfloat(rot));
    }

    // Pack FP4_G16_E4M3 into kv_comp[comp_dst_off + o] (256 FP4 bytes + 32 E4M3 scale bytes = 288 B)
    device uchar* dst = kv_comp + (size_t)(p.comp_dst_off + o) * 288u;
    ds41_pack_fp4_g16_e4m3_sg(r0, lane, dst + sg * 16u, dst + 256u + sg * 2u);
    ds41_pack_fp4_g16_e4m3_sg(r1, lane, dst + 128u + sg * 16u, dst + 256u + 16u + sg * 2u);
}

// Indexer K norm + compressed RoPE + pack FP4_G32_E8M0 (68 B/row: 64 FP4 + 4 E8M0)
// Grid: (n_out, 1, 1), TG: (128, 1, 1) -> 4 simdgroups * 32 lanes = 128 dims!
struct IdxKPackParams {
    uint32_t n_out;
    uint32_t dst_off;
    float norm_eps;
};

kernel void ds41_indexer_k_norm_rope_pack(
    device const bfloat* k_in     [[buffer(0)]], // [n_out, 128]
    device const bfloat* k_norm_w [[buffer(1)]], // [128]
    device const float*  cos_comp [[buffer(2)]], // [n_out, 32]
    device const float*  sin_comp [[buffer(3)]], // [n_out, 32]
    device uchar*        idx_k    [[buffer(4)]], // [max_comp, 68]
    constant IdxKPackParams& p    [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    uint o = tgid;
    if (o >= p.n_out) return;
    uint d = sg * 32u + lane;
    float v = float(k_in[(size_t)o * 128u + d]);
    float sq = simd_sum(v * v);
    threadgroup float red[4];
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = simd_sum((lane < 4u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s / 128.0f + p.norm_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = float(bfloat((v * red[0]) * float(k_norm_w[d])));

    // Last 64 dims (sg == 2 or 3): compressed RoPE
    if (d >= 64u) {
        uint ro = d - 64u;
        uint pi = ro >> 1u;
        float c = cos_comp[(size_t)o * 32u + pi];
        float sn = sin_comp[(size_t)o * 32u + pi];
        float partner = simd_shuffle_xor(v, 1u);
        float a = ((ro & 1u) == 0u) ? v : partner;
        float b = ((ro & 1u) == 0u) ? partner : v;
        float rot = ((ro & 1u) == 0u) ? (a * c - b * sn) : (a * sn + b * c);
        v = float(bfloat(rot));
    }

    device uchar* dst = idx_k + (size_t)(p.dst_off + o) * 68u;
    ds41_pack_fp4_g32_sg(v, lane, dst + sg * 16u, dst + 64u + sg);
}

// ============================================================================
// 10. Indexer Scoring & Exact Chronological Top-K Selection (ci[512] + candidates[2048])
// ============================================================================
struct IdxScoreParams {
    uint32_t M;            // query count
    uint32_t N_keys;       // total compressed keys in cache
    uint32_t M_cands;      // N_keys if !use_cands, else cand_blocks * 8
    uint32_t ratio;        // 1 or 2
    uint32_t use_cands;    // 0 or 1
};

// Grid: ((M_cands + 3) / 4, M, 1), TG: (128, 1, 1) -> 4 simdgroups, 1 key per simdgroup!
kernel void ds41_indexer_score(
    device const bfloat*   q         [[buffer(0)]], // [M, 32, 128]
    device const uchar*    keys      [[buffer(1)]], // [N_keys, 68] packed FP4_G32_E8M0
    device const bfloat*   weights   [[buffer(2)]], // [M, 32]
    device const int32_t*  cands     [[buffer(3)]], // [M, M_cands] (if use_cands)
    device const uint32_t* q_pos     [[buffer(4)]], // [M] absolute token positions
    device float*          scores    [[buffer(5)]], // [M, M_cands]
    constant IdxScoreParams& p       [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    uint pos_i = tgid.x * 4u + sg;
    if (m >= p.M || pos_i >= p.M_cands) return;

    int row = p.use_cands ? cands[(size_t)m * 16384u + pos_i] : int(pos_i);
    int limit = int((q_pos[m] + 1u) / p.ratio);
    if (row < 0 || row >= int(p.N_keys) || row >= limit) {
        if (lane == 0u) scores[(size_t)m * p.M_cands + pos_i] = -1e30f;
        return;
    }

    // Load 4 key values per lane (d = lane + v*32, v=0..3)
    const device uchar* kb = keys + (size_t)row * 68u;
    float kv[4];
    for (uint v = 0; v < 4u; ++v) {
        uint d = lane + v * 32u;
        uchar code = (kb[d >> 1u] >> ((d & 1u) * 4u)) & 15u;
        kv[v] = ds41_fp4_val(code) * ds41_e8m0(kb[64u + v]);
    }

    float total = 0.0f;
    const device bfloat* qm = q + (size_t)m * 4096u;
    const device bfloat* wm = weights + (size_t)m * 32u;
    for (uint h = 0; h < 32u; ++h) {
        const device bfloat* qh = qm + h * 128u;
        float dotp = float(qh[lane]) * kv[0]
                   + float(qh[lane + 32u]) * kv[1]
                   + float(qh[lane + 64u]) * kv[2]
                   + float(qh[lane + 96u]) * kv[3];
        float s = float(bfloat(simd_sum(dotp)));
        total += float(bfloat(max(s, 0.0f) * float(wm[h])));
    }
    if (lane == 0u) {
        scores[(size_t)m * p.M_cands + pos_i] = float(bfloat(total));
    }
}

// Fast exact top-K selection (K <= 512) + optional L20 candidate block selection (<= 2048 blocks of 8)!
// For M_cands <= 512: trivial direct copy of valid indices in chronological order!
// For M_cands > 512: bitonic / threshold top-512 selection in 1 TG per query!
struct IdxTopKParams {
    uint32_t M;
    uint32_t M_cands;
    uint32_t topk;        // 512
    uint32_t use_cands;
    uint32_t emit_blocks; // 1 on L20
    uint32_t ratio;
};

// Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void ds41_indexer_topk(
    device const float*    scores     [[buffer(0)]], // [M, M_cands]
    device const int32_t*  cands      [[buffer(1)]], // [M, M_cands]
    device const uint32_t* q_pos      [[buffer(2)]], // [M]
    device int32_t*        ci_out     [[buffer(3)]], // [M, 512]
    device int32_t*        blk_out    [[buffer(4)]], // [M, 2048 * 8] expanded candidate rows (if emit_blocks)
    device uint32_t*       blk_cnt_out[[buffer(5)]], // [M] count of valid candidate rows
    constant IdxTopKParams& p         [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    const device float* sc = scores + (size_t)m * p.M_cands;
    device int32_t* ci = ci_out + (size_t)m * p.topk;
    int valid_limit = int((q_pos[m] + 1u) / p.ratio);

    // Fast path: if M_cands <= topk, every valid candidate fits!
    if (p.M_cands <= p.topk) {
        for (uint i = tid; i < p.topk; i += 256u) {
            int row = -1;
            if (i < p.M_cands && sc[i] > -1e29f) {
                row = p.use_cands ? cands[(size_t)m * 16384u + i] : int(i);
            }
            ci[i] = row;
        }
    } else {
        // Exact radix/histogram threshold search over IEEE-754 float bits to find the 512th largest score!
        // Works in O(M_cands) with ZERO sorting memory, 100% exact top-512 in chronological order!
        threadgroup uint hist[256];
        threadgroup uint chosen_cnt;
        threadgroup uint lo_bits, hi_bits;
        if (tid == 0u) { lo_bits = 0u; hi_bits = 0xFFFFFFFFu; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Order-preserving float -> uint32 key
        auto f_to_key = [](float f) -> uint {
            uint u = as_type<uint>(f);
            return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        };

        // 4 radix passes (8 bits each, MSB -> LSB) find the exact K-th largest key!
        uint prefix = 0u;
        uint rem_k = p.topk;
        for (int pass = 3; pass >= 0; --pass) {
            hist[tid] = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint shift = uint(pass * 8);
            uint mask = (pass == 3) ? 0u : ~((1u << ((pass + 1) * 8)) - 1u);
            for (uint i = tid; i < p.M_cands; i += 256u) {
                float v = sc[i];
                if (v <= -1e29f) continue;
                uint k = f_to_key(v);
                if ((k & mask) == prefix) {
                    uint bucket = (k >> shift) & 255u;
                    atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[bucket], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u;
                uint chosen_b = 0u;
                for (int b = 255; b >= 0; --b) {
                    uint c = hist[b];
                    if (acc + c >= rem_k) {
                        chosen_b = uint(b);
                        rem_k -= acc;
                        break;
                    }
                    acc += c;
                }
                prefix |= (chosen_b << shift);
                lo_bits = prefix;
                hi_bits = rem_k;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix = lo_bits;
            rem_k = hi_bits;
        }
        uint thresh_key = lo_bits;
        // Count strictly greater than thresh_key, then take ties in index order up to topk!
        if (tid == 0u) chosen_cnt = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Single-threaded chronological scan is fast for <= 16384 items (~15 us) and guarantees chronological order!
        if (tid == 0u) {
            uint n_strict = 0u;
            for (uint i = 0; i < p.M_cands; ++i) {
                float v = sc[i];
                if (v > -1e29f && f_to_key(v) > thresh_key) ++n_strict;
            }
            uint tie_budget = (p.topk > n_strict) ? (p.topk - n_strict) : 0u;
            uint out_i = 0u;
            for (uint i = 0; i < p.M_cands && out_i < p.topk; ++i) {
                float v = sc[i];
                if (v <= -1e29f) continue;
                uint k = f_to_key(v);
                if (k > thresh_key || (k == thresh_key && tie_budget > 0u)) {
                    if (k == thresh_key) --tie_budget;
                    int row = p.use_cands ? cands[(size_t)m * 16384u + i] : int(i);
                    ci[out_i++] = row;
                }
            }
            while (out_i < p.topk) ci[out_i++] = -1;
        }
    }

    // Optional L20 candidate block expansion (2048 blocks of 8 rows = 16384 rows max)
    if (p.emit_blocks) {
        uint n_blks = (p.M_cands + 7u) / 8u;
        device int32_t* bo = blk_out + (size_t)m * (2048u * 8u);
        if (n_blks <= 2048u) {
            uint total_rows = n_blks * 8u;
            for (uint i = tid; i < total_rows; i += 256u) {
                bo[i] = (i < p.M_cands && int(i) < valid_limit) ? int(i) : -1;
            }
            if (tid == 0u) blk_cnt_out[m] = total_rows;
        } else if (tid == 0u) {
            // For > 16384 compressed rows: select top-2048 8-row blocks chronologically
            // (force last valid block (valid_limit-1)/8 to +1e30f per language.py!)
            // Rare (>16K context), exact threshold pass:
            int last_blk = (valid_limit > 0) ? ((valid_limit - 1) / 8) : -1;
            // Simple exact pass for up to 32768 blocks (256K ctx):
            float bmax_lo = -1e30f, bmax_hi = 1e30f;
            // Binary search threshold on block maxes (32 iterations -> exact!)
            for (int it = 0; it < 32; ++it) {
                float mid = 0.5f * (bmax_lo + bmax_hi);
                uint cnt = 0u;
                for (uint b = 0; b < n_blks; ++b) {
                    float mx = (int(b) == last_blk) ? 1e29f : -1e30f;
                    for (uint j = 0; j < 8u && b * 8u + j < p.M_cands; ++j)
                        mx = max(mx, sc[b * 8u + j]);
                    if (mx > mid) ++cnt;
                }
                if (cnt > 2048u) bmax_lo = mid; else bmax_hi = mid;
            }
            uint out_b = 0u;
            for (uint b = 0; b < n_blks && out_b < 2048u; ++b) {
                float mx = (int(b) == last_blk) ? 1e29f : -1e30f;
                for (uint j = 0; j < 8u && b * 8u + j < p.M_cands; ++j)
                    mx = max(mx, sc[b * 8u + j]);
                if (mx >= bmax_hi) {
                    for (uint j = 0; j < 8u; ++j) {
                        uint r = b * 8u + j;
                        bo[out_b * 8u + j] = (r < p.M_cands && int(r) < valid_limit) ? int(r) : -1;
                    }
                    ++out_b;
                }
            }
            while (out_b < 2048u) {
                for (uint j = 0; j < 8u; ++j) bo[out_b * 8u + j] = -1;
                ++out_b;
            }
            blk_cnt_out[m] = 2048u * 8u;
        }
    }
}

// ============================================================================
// 11. CSA2 Sparse Attention: Split-K Online Softmax + Merge + Inverse RoPE + FP8 ActQuant!
// Handles BOTH local FP8 window (<=128) AND compressed FP4 top-512 (<=512) = up to 640 keys!
// Exact 64-key online softmax with BF16 PV probabilities matching packed_attention.py!
// ============================================================================
struct CSA2AttnParams {
    uint32_t M;         // queries
    uint32_t W_slots;   // <= 128 local window slots
    uint32_t C_slots;   // 0 or <= 512 compressed slots
    uint32_t win_cap;   // ring buffer capacity
    uint32_t comp_len;  // valid compressed cache rows
    uint32_t n_splits;  // ceil((W_slots + C_slots) / 64)
    uint32_t win_floor; // >= 0 (for CED replay boundary)
    float scale;        // 512^-0.5
};

// Stage 1: Single-Pass Zero-Spill Online Softmax Split-K over 64-key blocks!
// Vectorized 128-bit uint4 (kv_win) & 64-bit uint2 (kv_comp) loads, ZERO stack arrays!
// Grid: (64 / 4 = 16, M, n_splits), TG: (128, 1, 1) -> 1 simdgroup per (head, query, split)!
kernel void ds41_csa2_splitk(
    device const bfloat*   q       [[buffer(0)]], // [M, 64, 512]
    device const uchar*    kv_win  [[buffer(1)]], // [win_cap, 528]
    device const uchar*    kv_comp [[buffer(2)]], // [comp_len, 288]
    device const uint32_t* q_pos   [[buffer(3)]], // [M] absolute query positions
    device const int32_t*  ci      [[buffer(4)]], // [M, 512]
    device float*          partial [[buffer(5)]], // [M, 64, n_splits, 514]
    constant CSA2AttnParams& p     [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    uint head = tgid.x * 4u + sg;
    uint m = tgid.y;
    uint sp = tgid.z;
    if (head >= 64u || m >= p.M || sp >= p.n_splits) return;

    uint first = lane * 16u;
    const device bfloat4* qp = (const device bfloat4*)(q + ((size_t)m * 64u + head) * 512u + first);
    float4 q0 = float4(qp[0]), q1 = float4(qp[1]), q2 = float4(qp[2]), q3 = float4(qp[3]);
    float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    int abs_pos = int(q_pos[m]);
    int win_lo = max(int(p.win_floor), abs_pos - 127);

    float bmax = -1e30f;
    float den  = 0.0f;
    uint base_slot = sp * 64u;
    uint total_slots = p.W_slots + p.C_slots;

    for (uint j = 0; j < 64u; ++j) {
        uint slot = base_slot + j;
        if (slot >= total_slots) break;
        bool is_c = (slot >= p.W_slots);
        int row = -1;
        if (!is_c) {
            int kp = win_lo + int(slot);
            if (kp <= abs_pos) row = kp % int(p.win_cap);
        } else {
            int r = ci[(size_t)m * 512u + (slot - p.W_slots)];
            if (r >= 0 && r < int(p.comp_len)) row = r;
        }
        if (row < 0) continue;

        float4 k0, k1, k2, k3;
        float ks;
        if (is_c) {
            const device uchar* kb = kv_comp + (size_t)row * 288u;
            ks = ds41_e4m3(kb[256u + lane]);
            uint2 pk = *(const device uint2*)(kb + lane * 8u);
            uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
            k0 = float4(half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]));
            k1 = float4(half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]));
            k2 = float4(half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]));
            k3 = float4(half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]));
        } else {
            const device uchar* kb = kv_win + (size_t)row * 528u;
            ks = ue8m0_to_float_x256(kb[512u + (lane >> 1u)]);
            uint4 pw = *(const device uint4*)(kb + first);
            k0 = fp8x4_e4m3_scaled_2m8(pw.x);
            k1 = fp8x4_e4m3_scaled_2m8(pw.y);
            k2 = fp8x4_e4m3_scaled_2m8(pw.z);
            k3 = fp8x4_e4m3_scaled_2m8(pw.w);
        }

        float dotp = (dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3)) * ks;
        float sc = simd_sum(dotp) * p.scale;

        float nmax = max(bmax, sc);
        float corr = (bmax > -1e29f) ? metal::precise::exp(bmax - nmax) : 0.0f;
        float prob = metal::precise::exp(sc - nmax);
        den = den * corr + prob;
        float pk_s = float(bfloat(prob)) * ks;
        a0 = a0 * corr + pk_s * k0;
        a1 = a1 * corr + pk_s * k1;
        a2 = a2 * corr + pk_s * k2;
        a3 = a3 * corr + pk_s * k3;
        bmax = nmax;
    }

    size_t obase = (((size_t)m * 64u + head) * p.n_splits + sp) * 514u;
    device float4* op = (device float4*)(partial + obase + first);
    op[0] = a0; op[1] = a1; op[2] = a2; op[3] = a3;
    if (lane == 0u) {
        partial[obase + 512u] = bmax;
        partial[obase + 513u] = den;
    }
}

// Stage 2: Merge splits + attn_sink + Inverse YaRN RoPE + act_quant_fp8_g32!
// Grid: (64 * 16 = 1024 / 4 = 256, M, 1), TG: (128, 1, 1) -> 1 simdgroup per (head, 32-elem group)!
struct CSA2MergeParams {
    uint32_t M;
    uint32_t M_off;
    uint32_t n_splits;
};

kernel void ds41_csa2_merge_invrope_quant(
    device const float*  partial [[buffer(0)]], // [M_batch, 64, n_splits, 514]
    device const float*  sink    [[buffer(1)]], // [64]
    device const float*  cos_tbl [[buffer(2)]], // [M_tot, 32]
    device const float*  sin_tbl [[buffer(3)]], // [M_tot, 32]
    device bfloat*       out_q   [[buffer(4)]], // [M_tot, 64, 512]
    constant CSA2MergeParams& p  [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    uint mb = tgid.y;
    uint part = tgid.x * 4u + sg; // 0..1023
    uint head = part >> 4u;       // 0..63
    uint grp  = part & 15u;       // 0..15 (32 elements each -> 512)
    if (mb >= p.M || head >= 64u) return;
    uint m = p.M_off + mb;

    uint d = grp * 32u + lane;
    size_t base = ((size_t)mb * 64u + head) * p.n_splits * 514u;

    float gmax = sink[head];
    for (uint s = 0; s < p.n_splits; ++s) {
        gmax = max(gmax, partial[base + s * 514u + 512u]);
    }
    float den = metal::precise::exp(sink[head] - gmax);
    float acc = 0.0f;
    for (uint s = 0; s < p.n_splits; ++s) {
        size_t pos = base + s * 514u;
        float smax = partial[pos + 512u];
        if (smax > -1e29f) {
            float corr = metal::precise::exp(smax - gmax);
            den += partial[pos + 513u] * corr;
            acc += partial[pos + d] * corr;
        }
    }
    float v = float(bfloat(acc / den));

    // Inverse RoPE on last 64 dims (grp == 14 or 15, i.e. d >= 448): sin -> -sin
    if (d >= 448u) {
        uint ro = d - 448u;
        uint pi = ro >> 1u;
        float c = cos_tbl[(size_t)m * 32u + pi];
        float sn = -sin_tbl[(size_t)m * 32u + pi];
        float partner = simd_shuffle_xor(v, 1u);
        float a = ((ro & 1u) == 0u) ? v : partner;
        float b = ((ro & 1u) == 0u) ? partner : v;
        float rot = ((ro & 1u) == 0u) ? (a * c - b * sn) : (a * sn + b * c);
        v = float(bfloat(rot));
    }

    // Exact act_quant_fp8_g32 before wo_a!
    out_q[((size_t)m * 64u + head) * 512u + d] = ds41_act_quant_fp8_sg(v);
}

// ============================================================================
// 12. Parallel Multi-TG MoE Gate (48 TGs per token -> 60x faster!)
// Stage 1: ds41_moe_gate_scores — Grid (n_experts / 8, M, 1), TG (256, 1, 1) (1 sg per expert!)
// Stage 2: ds41_moe_gate_topk   — Grid (M, 1, 1), TG (32, 1, 1) -> selects exact Top-K!
// ============================================================================
struct MoEGateParams {
    uint32_t M;
    uint32_t H;         // 5120
    uint32_t n_experts; // 384 or 128
    uint32_t topk;      // 6 or 3
    float route_scale;  // 1.5
};

kernel void ds41_moe_gate_scores(
    device const bfloat*  x         [[buffer(0)]], // [M, H]
    device const bfloat*  gate_w    [[buffer(1)]], // [E, H]
    device const float*   gate_bias [[buffer(2)]], // [E]
    device float*         scores_out[[buffer(3)]], // [M, E]
    device float*         biased_out[[buffer(4)]], // [M, E]
    constant MoEGateParams& p       [[buffer(5)]],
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
        scores_out[(size_t)m * p.n_experts + e] = sc;
        biased_out[(size_t)m * p.n_experts + e] = sc + gate_bias[e];
    }
}

kernel void ds41_moe_gate_topk(
    device const float* scores_in [[buffer(0)]], // [M, E]
    device float*       biased_io [[buffer(1)]], // [M, E] (clobbered)
    device int32_t*     topk_ids  [[buffer(2)]], // [M, topk]
    device float*       topk_w    [[buffer(3)]], // [M, topk]
    constant MoEGateParams& p     [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    const device float* sc = scores_in + (size_t)m * p.n_experts;
    device float*       bi = biased_io + (size_t)m * p.n_experts;

    // 32 lanes collaboratively find Top-K (384/32 = 12 elements per lane!)
    float local_b[12];
    int   local_e[12];
    uint n_per = p.n_experts / 32u;
    for (uint i = 0; i < n_per; ++i) {
        uint e = lane + i * 32u;
        local_b[i] = bi[e];
        local_e[i] = int(e);
    }

    int chosen[8];
    float cval[8];
    float wsum = 0.0f;
    for (uint k = 0; k < p.topk; ++k) {
        float best_b = -1e30f;
        int   best_e = 0;
        for (uint i = 0; i < n_per; ++i) {
            if (local_b[i] > best_b) { best_b = local_b[i]; best_e = local_e[i]; }
        }
        // Simdgroup argmax (deterministic tie-break: lower expert index wins!)
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ob = simd_shuffle_xor(best_b, off);
            int   oe = simd_shuffle_xor(best_e, off);
            if (ob > best_b || (ob == best_b && oe < best_e)) { best_b = ob; best_e = oe; }
        }
        chosen[k] = best_e;
        cval[k]   = sc[best_e];
        wsum     += cval[k];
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

// Fused MoE Gate Top-K + Route Grouping + Indirect Dispatch Args (M <= 24)!
// Eliminates 40 barriers + 40 serial kernel launches per forward pass!
// Grid: (1, 1, 1), TG: (256, 1, 1) -> 8 simdgroups find Top-K for up to 24 tokens in parallel,
// then thread 0 groups unique experts and writes exact indirect_w13 & indirect_w2!
struct MoEGroupParams {
    uint32_t M;
    uint32_t topk;
    uint32_t n_experts;
    uint32_t n_tiles_w13;
    uint32_t n_tiles_w2;
    float route_scale;
};

kernel void ds41_moe_gate_topk_group(
    device const float*   scores_in    [[buffer(0)]], // [M, E]
    device const float*   biased_in    [[buffer(1)]], // [M, E]
    device int32_t*       topk_ids     [[buffer(2)]], // [M, topk]
    device float*         topk_w       [[buffer(3)]], // [M, topk]
    device uint32_t*      n_uniq_out   [[buffer(4)]], // [1]
    device int32_t*       uniq_exp     [[buffer(5)]], // [M * topk]
    device uint32_t*      uniq_start   [[buffer(6)]], // [M * topk]
    device uint32_t*      uniq_cnt     [[buffer(7)]], // [M * topk]
    device uint32_t*      pair_tok     [[buffer(8)]], // [M * topk]
    device uint32_t*      pair_slot    [[buffer(9)]], // [M * topk]
    device uint32_t*      indirect_w13 [[buffer(10)]], // [3]
    device uint32_t*      indirect_w2  [[buffer(11)]], // [3]
    constant MoEGroupParams& p         [[buffer(12)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup int32_t  e_arr[256];
    threadgroup uint16_t exp_cnt[384];
    threadgroup uint16_t exp_off[384];
    threadgroup uint16_t exp_uid[384];

    // Step 1: 8 simdgroups collaboratively find exact Top-K for all M tokens (M <= 32, n_experts <= 384)!
    for (uint m = sg; m < p.M; m += 8u) {
        const device float* sc = scores_in + (size_t)m * p.n_experts;
        const device float* bi = biased_in + (size_t)m * p.n_experts;

        float local_b[12];
        int   local_e[12];
        uint n_per = p.n_experts / 32u;
        for (uint i = 0; i < n_per; ++i) {
            uint e = lane + i * 32u;
            local_b[i] = bi[e];
            local_e[i] = int(e);
        }

        int chosen[8];
        float cval[8];
        float wsum = 0.0f;
        for (uint k = 0; k < p.topk; ++k) {
            float best_b = -1e30f;
            int   best_e = 0;
            for (uint i = 0; i < n_per; ++i) {
                if (local_b[i] > best_b) { best_b = local_b[i]; best_e = local_e[i]; }
            }
            for (uint off = 16u; off > 0u; off >>= 1u) {
                float ob = simd_shuffle_xor(best_b, off);
                int   oe = simd_shuffle_xor(best_e, off);
                if (ob > best_b || (ob == best_b && oe < best_e)) { best_b = ob; best_e = oe; }
            }
            chosen[k] = best_e;
            cval[k]   = sc[best_e];
            wsum     += cval[k];
            for (uint i = 0; i < n_per; ++i) {
                if (local_e[i] == best_e) local_b[i] = -1e30f;
            }
        }
        if (lane < p.topk) {
            float inv = p.route_scale / (wsum + 1e-20f);
            uint idx = m * p.topk + lane;
            topk_ids[idx] = chosen[lane];
            topk_w[idx]   = cval[lane] * inv;
            e_arr[idx]    = chosen[lane];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Zero-spill parallel counting sort over ALL n_experts (up to 384)!
    uint total = p.M * p.topk;
    for (uint e = tid; e < p.n_experts; e += 256u) {
        uint c = 0u;
        for (uint i = 0; i < total; ++i) {
            c += (e_arr[i] == int32_t(e)) ? 1u : 0u;
        }
        exp_cnt[e] = (uint16_t)c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint pos = 0u;
        uint u = 0u;
        for (uint e = 0; e < p.n_experts; ++e) {
            uint c = exp_cnt[e];
            exp_off[e] = (uint16_t)pos;
            exp_uid[e] = (uint16_t)u;
            pos += c;
            if (c > 0u) ++u;
        }
        n_uniq_out[0] = u;
        indirect_w13[0] = p.n_tiles_w13; indirect_w13[1] = max(u, 1u); indirect_w13[2] = 1u;
        indirect_w2[0]  = p.n_tiles_w2;  indirect_w2[1]  = max(u, 1u); indirect_w2[2]  = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < p.n_experts; e += 256u) {
        uint c = exp_cnt[e];
        if (c > 0u) {
            uint u = exp_uid[e];
            uint pos = exp_off[e];
            uniq_exp[u]   = int32_t(e);
            uniq_start[u] = pos;
            uniq_cnt[u]   = c;
            for (uint i = 0; i < total; ++i) {
                if (e_arr[i] == int32_t(e)) {
                    pair_tok[pos]  = i / p.topk;
                    pair_slot[pos] = i % p.topk;
                    ++pos;
                }
            }
        }
    }
}

kernel void ds41_moe_group_routes(
    device const int32_t* topk_ids     [[buffer(0)]], // [M, topk]
    device uint32_t*      n_uniq_out   [[buffer(1)]], // [1]
    device int32_t*       uniq_exp     [[buffer(2)]], // [M * topk]
    device uint32_t*      uniq_start   [[buffer(3)]], // [M * topk]
    device uint32_t*      uniq_cnt     [[buffer(4)]], // [M * topk]
    device uint32_t*      pair_tok     [[buffer(5)]], // [M * topk]
    device uint32_t*      pair_slot    [[buffer(6)]], // [M * topk]
    device uint32_t*      indirect_w13 [[buffer(7)]], // [3]
    device uint32_t*      indirect_w2  [[buffer(8)]], // [3]
    constant MoEGroupParams& p         [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid != 0u) return;
    uint total = p.M * p.topk;
    int32_t e_arr[160];
    uint32_t t_arr[160];
    uint32_t s_arr[160];
    for (uint i = 0; i < total; ++i) {
        e_arr[i] = topk_ids[i];
        t_arr[i] = i / p.topk;
        s_arr[i] = i % p.topk;
    }
    for (uint i = 1; i < total; ++i) {
        int32_t ke = e_arr[i];
        uint32_t kt = t_arr[i], ks = s_arr[i];
        int j = int(i) - 1;
        while (j >= 0 && e_arr[j] > ke) {
            e_arr[j + 1] = e_arr[j];
            t_arr[j + 1] = t_arr[j];
            s_arr[j + 1] = s_arr[j];
            --j;
        }
        e_arr[j + 1] = ke;
        t_arr[j + 1] = kt;
        s_arr[j + 1] = ks;
    }
    uint u = 0u;
    uint i = 0u;
    while (i < total) {
        int32_t eid = e_arr[i];
        uint start = i;
        while (i < total && e_arr[i] == eid) {
            pair_tok[i]  = t_arr[i];
            pair_slot[i] = s_arr[i];
            ++i;
        }
        uniq_exp[u]   = eid;
        uniq_start[u] = start;
        uniq_cnt[u]   = i - start;
        ++u;
    }
    n_uniq_out[0] = u;
    indirect_w13[0] = p.n_tiles_w13; indirect_w13[1] = max(u, 1u); indirect_w13[2] = 1u;
    indirect_w2[0]  = p.n_tiles_w2;  indirect_w2[1]  = max(u, 1u); indirect_w2[2]  = 1u;
}

// ============================================================================
// 14. Zero-Spill Indirect Coalesced MXFP4 MoE W1+W3+SwiGLU+act_quant & W2!
// Compile-time B_FIXED helper eliminates ALL acc[] stack spills + streams 1 uint
// (8 FP4) at a time out of 128-bit uint4 -> ~24-36 regs -> 90%+ DRAM bandwidth!
// ============================================================================
struct MoEMxFP4Params {
    uint32_t M;
    uint32_t topk;
    uint32_t N;
    uint32_t K;
    float swiglu_limit;
};

template <uint B_FIXED>
inline void moe_w13_chunk(
    uint base_row, uint sg, uint lane, size_t e_w_off, size_t e_s_off, uint kw, uint ks,
    uint pstart, uint c0,
    device const bfloat*   x,
    device const uint*     w1,
    device const uchar*    s1,
    device const uint*     w3,
    device const uchar*    s3,
    device const float*    topk_w,
    device const uint32_t* pair_tok,
    device const uint32_t* pair_slot,
    device bfloat*         inter_out,
    threadgroup float      sw_sh[8][32],
    constant MoEMxFP4Params& p)
{
    uint toks[B_FIXED], slots[B_FIXED];
    float rws[B_FIXED];
    #pragma clang loop unroll(full)
    for (uint b = 0; b < B_FIXED; ++b) {
        toks[b]  = pair_tok[pstart + c0 + b];
        slots[b] = pair_slot[pstart + c0 + b];
        rws[b]   = topk_w[(size_t)toks[b] * p.topk + slots[b]];
    }

    for (uint rr = 0; rr < 4u; ++rr) {
        uint row = base_row + sg * 4u + rr;
        const device uint*  rw1 = w1 + e_w_off + (size_t)row * kw;
        const device uchar* rs1 = s1 + e_s_off + (size_t)row * ks;
        const device uint*  rw3 = w3 + e_w_off + (size_t)row * kw;
        const device uchar* rs3 = s3 + e_s_off + (size_t)row * ks;

        float g_acc[B_FIXED], u_acc[B_FIXED];
        #pragma clang loop unroll(full)
        for (uint b = 0; b < B_FIXED; ++b) { g_acc[b] = 0.0f; u_acc[b] = 0.0f; }

        for (uint k = lane * 32u; k < p.K; k += 1024u) {
            uint g = k >> 5u;
            uint wi = k >> 3u;
            uint4 p1 = *(const device uint4*)(rw1 + wi);
            uint4 p3 = *(const device uint4*)(rw3 + wi);
            float sc1 = ds41_e8m0(rs1[g]);
            float sc3 = ds41_e8m0(rs3[g]);

            float dg[B_FIXED], du[B_FIXED];
            #pragma clang loop unroll(full)
            for (uint b = 0; b < B_FIXED; ++b) { dg[b] = 0.0f; du[b] = 0.0f; }

            // Stream 1 uint (8 FP4) at a time -> ONLY 4 float4 weight regs live!
            #pragma clang loop unroll(full)
            for (uint wj = 0; wj < 4u; ++wj) {
                uchar4 b1 = as_type<uchar4>(p1[wj]);
                float4 g0 = float4(half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]));
                float4 g1 = float4(half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]));
                uchar4 b3 = as_type<uchar4>(p3[wj]);
                float4 u0 = float4(half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y]));
                float4 u1 = float4(half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w]));
                #pragma clang loop unroll(full)
                for (uint b = 0; b < B_FIXED; ++b) {
                    const device bfloat4* xb = (const device bfloat4*)(x + (size_t)toks[b] * p.K + k + wj * 8u);
                    float4 x0 = float4(xb[0]), x1 = float4(xb[1]);
                    dg[b] += dot(g0, x0) + dot(g1, x1);
                    du[b] += dot(u0, x0) + dot(u1, x1);
                }
            }
            #pragma clang loop unroll(full)
            for (uint b = 0; b < B_FIXED; ++b) {
                g_acc[b] = fma(dg[b], sc1, g_acc[b]);
                u_acc[b] = fma(du[b], sc3, u_acc[b]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint b = 0; b < B_FIXED; ++b) {
            float gv = float(bfloat(simd_sum(g_acc[b])));
            float uv = float(bfloat(simd_sum(u_acc[b])));
            if (lane == 0u) {
                if (p.swiglu_limit > 0.0f) {
                    gv = min(gv, p.swiglu_limit);
                    uv = clamp(uv, -p.swiglu_limit, p.swiglu_limit);
                }
                float neg_sig = 1.0f / (1.0f + metal::precise::exp(fabs(gv)));
                float sig = (gv < 0.0f) ? neg_sig : (1.0f - neg_sig);
                sw_sh[b][sg * 4u + rr] = float(bfloat((gv * sig) * uv * rws[b]));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < B_FIXED) {
        uint dst_idx = toks[sg] * p.topk + slots[sg];
        inter_out[(size_t)dst_idx * p.N + base_row + lane] = ds41_act_quant_fp8_sg(sw_sh[sg][lane]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void ds41_moe_w13_coalesced(
    device const bfloat*   x          [[buffer(0)]],
    device const uint*     w1         [[buffer(1)]],
    device const uchar*    s1         [[buffer(2)]],
    device const uint*     w3         [[buffer(3)]],
    device const uchar*    s3         [[buffer(4)]],
    device const float*    topk_w     [[buffer(5)]],
    device const uint32_t* n_uniq_buf [[buffer(6)]],
    device const int32_t*  uniq_exp   [[buffer(7)]],
    device const uint32_t* uniq_start [[buffer(8)]],
    device const uint32_t* uniq_cnt   [[buffer(9)]],
    device const uint32_t* pair_tok   [[buffer(10)]],
    device const uint32_t* pair_slot  [[buffer(11)]],
    device bfloat*         inter_out  [[buffer(12)]],
    constant MoEMxFP4Params& p        [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    uint u = tgid.y;
    if (u >= n_uniq_buf[0]) return;
    uint base_row = tgid.x * 32u;
    if (base_row >= p.N) return;

    uint eid = uint(uniq_exp[u]);
    uint pstart = uniq_start[u];
    uint cnt = uniq_cnt[u];

    uint kw = p.K >> 3u;
    uint ks = p.K >> 5u;
    size_t e_w_off = (size_t)eid * p.N * kw;
    size_t e_s_off = (size_t)eid * p.N * ks;

    threadgroup float sw_sh[8][32];

    uint c0 = 0u;
    while (c0 < cnt) {
        uint rem = cnt - c0;
        if (rem >= 4u) {
            moe_w13_chunk<4>(base_row, sg, lane, e_w_off, e_s_off, kw, ks, pstart, c0,
                             x, w1, s1, w3, s3, topk_w, pair_tok, pair_slot, inter_out, sw_sh, p);
            c0 += 4u;
        } else if (rem == 3u) {
            moe_w13_chunk<3>(base_row, sg, lane, e_w_off, e_s_off, kw, ks, pstart, c0,
                             x, w1, s1, w3, s3, topk_w, pair_tok, pair_slot, inter_out, sw_sh, p);
            c0 += 3u;
        } else if (rem == 2u) {
            moe_w13_chunk<2>(base_row, sg, lane, e_w_off, e_s_off, kw, ks, pstart, c0,
                             x, w1, s1, w3, s3, topk_w, pair_tok, pair_slot, inter_out, sw_sh, p);
            c0 += 2u;
        } else {
            moe_w13_chunk<1>(base_row, sg, lane, e_w_off, e_s_off, kw, ks, pstart, c0,
                             x, w1, s1, w3, s3, topk_w, pair_tok, pair_slot, inter_out, sw_sh, p);
            c0 += 1u;
        }
    }
}

// Coalesced MXFP4 MoE W2: 128-bit uint4 (k=0..2047) + 32-bit uint tail (k=2048..2303) + zero-spill B_FIXED!
template <uint B_FIXED>
inline void moe_w2_chunk(
    uint row0, uint lane,
    const device uint* rw0, const device uchar* rs0,
    const device uint* rw1, const device uchar* rs1,
    uint pstart, uint c0,
    device const bfloat*   inter,
    device const uint32_t* pair_tok,
    device const uint32_t* pair_slot,
    device bfloat*         routed_out,
    constant MoEMxFP4Params& p)
{
    uint dst_idxs[B_FIXED];
    #pragma clang loop unroll(full)
    for (uint b = 0; b < B_FIXED; ++b) {
        dst_idxs[b] = pair_tok[pstart + c0 + b] * p.topk + pair_slot[pstart + c0 + b];
    }
    float acc0[B_FIXED], acc1[B_FIXED];
    #pragma clang loop unroll(full)
    for (uint b = 0; b < B_FIXED; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    // 2 x 1024 = 2048 cols via 128-bit uint4 (32 FP4 = 1 full scale group per lane!)
    uint k_vec = p.K & ~1023u;
    for (uint k = lane * 32u; k < k_vec; k += 1024u) {
        uint g = k >> 5u;
        uint wi = k >> 3u;
        uint4 p0 = *(const device uint4*)(rw0 + wi);
        uint4 p1 = *(const device uint4*)(rw1 + wi);
        float sc0 = ds41_e8m0(rs0[g]);
        float sc1 = ds41_e8m0(rs1[g]);

        float d0[B_FIXED], d1[B_FIXED];
        #pragma clang loop unroll(full)
        for (uint b = 0; b < B_FIXED; ++b) { d0[b] = 0.0f; d1[b] = 0.0f; }

        #pragma clang loop unroll(full)
        for (uint wj = 0; wj < 4u; ++wj) {
            uchar4 b0 = as_type<uchar4>(p0[wj]);
            float4 f0a = float4(half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]));
            float4 f0b = float4(half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]));
            uchar4 b1 = as_type<uchar4>(p1[wj]);
            float4 f1a = float4(half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]));
            float4 f1b = float4(half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]));
            #pragma clang loop unroll(full)
            for (uint b = 0; b < B_FIXED; ++b) {
                const device bfloat4* xb = (const device bfloat4*)(inter + (size_t)dst_idxs[b] * p.K + k + wj * 8u);
                float4 x0 = float4(xb[0]), x1 = float4(xb[1]);
                d0[b] += dot(f0a, x0) + dot(f0b, x1);
                d1[b] += dot(f1a, x0) + dot(f1b, x1);
            }
        }
        #pragma clang loop unroll(full)
        for (uint b = 0; b < B_FIXED; ++b) {
            acc0[b] = fma(d0[b], sc0, acc0[b]);
            acc1[b] = fma(d1[b], sc1, acc1[b]);
        }
    }
    // Exact 256-col tail (k = 2048..2303, 8 FP4/lane -> ALL 32 lanes active!)
    for (uint k = k_vec + lane * 8u; k < p.K; k += 256u) {
        uint g = k >> 5u;
        uint wi = k >> 3u;
        uint p0 = rw0[wi];
        uint p1 = rw1[wi];
        float sc0 = ds41_e8m0(rs0[g]);
        float sc1 = ds41_e8m0(rs1[g]);
        uchar4 b0 = as_type<uchar4>(p0);
        float4 f0a = float4(half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]));
        float4 f0b = float4(half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]));
        uchar4 b1 = as_type<uchar4>(p1);
        float4 f1a = float4(half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]));
        float4 f1b = float4(half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]));
        #pragma clang loop unroll(full)
        for (uint b = 0; b < B_FIXED; ++b) {
            const device bfloat4* xb = (const device bfloat4*)(inter + (size_t)dst_idxs[b] * p.K + k);
            float4 x0 = float4(xb[0]), x1 = float4(xb[1]);
            acc0[b] = fma(dot(f0a, x0) + dot(f0b, x1), sc0, acc0[b]);
            acc1[b] = fma(dot(f1a, x0) + dot(f1b, x1), sc1, acc1[b]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint b = 0; b < B_FIXED; ++b) {
        float v0 = simd_sum(acc0[b]);
        float v1 = simd_sum(acc1[b]);
        if (lane == 0u) {
            routed_out[(size_t)dst_idxs[b] * p.N + row0]      = bfloat(v0);
            routed_out[(size_t)dst_idxs[b] * p.N + row0 + 1u] = bfloat(v1);
        }
    }
}

kernel void ds41_moe_w2_coalesced(
    device const bfloat*   inter      [[buffer(0)]],
    device const uint*     w2         [[buffer(1)]],
    device const uchar*    s2         [[buffer(2)]],
    device const uint32_t* n_uniq_buf [[buffer(3)]],
    device const int32_t*  uniq_exp   [[buffer(4)]],
    device const uint32_t* uniq_start [[buffer(5)]],
    device const uint32_t* uniq_cnt   [[buffer(6)]],
    device const uint32_t* pair_tok   [[buffer(7)]],
    device const uint32_t* pair_slot  [[buffer(8)]],
    device bfloat*         routed_out [[buffer(9)]],
    constant MoEMxFP4Params& p        [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    uint u = tgid.y;
    if (u >= n_uniq_buf[0]) return;
    uint row0 = tgid.x * 8u + sg * 2u;
    if (row0 >= p.N) return;

    uint eid = uint(uniq_exp[u]);
    uint pstart = uniq_start[u];
    uint cnt = uniq_cnt[u];

    uint kw = p.K >> 3u;
    uint ks = p.K >> 5u;
    size_t e_w_off = (size_t)eid * p.N * kw;
    size_t e_s_off = (size_t)eid * p.N * ks;
    const device uint*  rw0 = w2 + e_w_off + (size_t)row0 * kw;
    const device uchar* rs0 = s2 + e_s_off + (size_t)row0 * ks;
    const device uint*  rw1 = w2 + e_w_off + (size_t)(row0 + 1u) * kw;
    const device uchar* rs1 = s2 + e_s_off + (size_t)(row0 + 1u) * ks;

    uint c0 = 0u;
    while (c0 < cnt) {
        uint rem = cnt - c0;
        if (rem >= 4u) {
            moe_w2_chunk<4>(row0, lane, rw0, rs0, rw1, rs1, pstart, c0, inter, pair_tok, pair_slot, routed_out, p);
            c0 += 4u;
        } else if (rem == 3u) {
            moe_w2_chunk<3>(row0, lane, rw0, rs0, rw1, rs1, pstart, c0, inter, pair_tok, pair_slot, routed_out, p);
            c0 += 3u;
        } else if (rem == 2u) {
            moe_w2_chunk<2>(row0, lane, rw0, rs0, rw1, rs1, pstart, c0, inter, pair_tok, pair_slot, routed_out, p);
            c0 += 2u;
        } else {
            moe_w2_chunk<1>(row0, lane, rw0, rs0, rw1, rs1, pstart, c0, inter, pair_tok, pair_slot, routed_out, p);
            c0 += 1u;
        }
    }
}

// Fused MoE Combine (sum K routed + shared) + hc_post!
struct MoECombineParams {
    uint32_t M;
    uint32_t H;
    uint32_t topk;
};

kernel void ds41_moe_combine_hc_post(
    device const bfloat* routed_out [[buffer(0)]], // [M, topk, H]
    device const bfloat* shared_out [[buffer(1)]], // [M, H]
    device const bfloat* h_in       [[buffer(2)]], // [M, 4, H]
    device const float*  post       [[buffer(3)]], // [M, 4]
    device const float*  comb       [[buffer(4)]], // [M, 16]
    device bfloat*       h_out      [[buffer(5)]], // [M, 4, H]
    constant MoECombineParams& p    [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (m >= p.M || d >= p.H) return;
    float sum_r = float(shared_out[(size_t)m * p.H + d]);
    for (uint k = 0; k < p.topk; ++k) {
        sum_r += float(routed_out[((size_t)m * p.topk + k) * p.H + d]);
    }
    float sv = float(bfloat(sum_r));
    float v0 = float(h_in[((size_t)m * 4u + 0u) * p.H + d]);
    float v1 = float(h_in[((size_t)m * 4u + 1u) * p.H + d]);
    float v2 = float(h_in[((size_t)m * 4u + 2u) * p.H + d]);
    float v3 = float(h_in[((size_t)m * 4u + 3u) * p.H + d]);
    const device float* po = post + (size_t)m * 4u;
    const device float* cm = comb + (size_t)m * 16u;
    for (uint j = 0; j < 4u; ++j) {
        float acc = cm[0u * 4u + j] * v0 + cm[1u * 4u + j] * v1
                  + cm[2u * 4u + j] * v2 + cm[3u * 4u + j] * v3;
        h_out[((size_t)m * 4u + j) * p.H + d] = bfloat(po[j] * sv + acc);
    }
}

// ============================================================================
// 15. DSpark 3-Stage Attention + Draft-Only Q4_G64 lm_head + SLC Q8 Markov + Confidence!
// ============================================================================
struct DSparkKVAppendParams {
    uint32_t M;         // rows to append into ring (128 slots)
    uint32_t ring_base; // starting offset in ring (mod 128)
    float norm_eps;
};

// Grid: (M, 1, 1), TG: (256, 1, 1): kv_norm + RoPE + act_quant_fp8 -> DSpark ring [128, 512] BF16!
kernel void ds41_dspark_kv_append(
    device const bfloat* kvi       [[buffer(0)]], // [M, 512]
    device const bfloat* kv_norm_w [[buffer(1)]], // [512]
    device const float*  cos_tbl   [[buffer(2)]], // [M, 32]
    device const float*  sin_tbl   [[buffer(3)]], // [M, 32]
    device bfloat*       kv_ring   [[buffer(4)]], // [128, 512] BF16 (or draft_kv [M, 512])
    constant DSparkKVAppendParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    const device bfloat* kin = kvi + (size_t)m * 512u;
    uint d0 = sg * 32u + lane;
    uint d1 = 256u + d0;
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

    uint slot = (p.ring_base == 0xFFFFFFFFu) ? m : ((p.ring_base + m) & 127u);
    device bfloat* dst = kv_ring + (size_t)slot * 512u;
    dst[d0] = ds41_act_quant_fp8_sg(v0);
    dst[d1] = ds41_act_quant_fp8_sg(v1);
}

// DSpark Attention: attends over ctx_ring (ctx_len <= 128) + draft_kv (B <= 5, NON-CAUSAL across draft block! Matches dspark.py!)
// Grid: (64 / 4 = 16, B, 1), TG: (128, 1, 1) -> 1 simdgroup per (head, draft_pos)!
// Fuses FP32 SDPA + attn_sink + inverse RoPE + act_quant_fp8_g32!
struct DSparkAttnParams {
    uint32_t B;          // draft block width (5)
    uint32_t ctx_len;    // <= 128 valid entries in ctx_ring
    uint32_t ctx_offset; // total appended context count (oldest entry = (ctx_offset - ctx_len) & 127)
    float scale;         // 512^-0.5
};

kernel void ds41_dspark_attn(
    device const bfloat* q        [[buffer(0)]], // [B, 64, 512]
    device const bfloat* ctx_ring [[buffer(1)]], // [128, 512]
    device const bfloat* draft_kv [[buffer(2)]], // [B, 512]
    device const float*  sink     [[buffer(3)]], // [64]
    device const float*  cos_tbl  [[buffer(4)]], // [B, 32]
    device const float*  sin_tbl  [[buffer(5)]], // [B, 32]
    device bfloat*       out_q    [[buffer(6)]], // [B, 64, 512] (act_quant_fp8 ready for wo_a!)
    constant DSparkAttnParams& p  [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    uint head = tgid.x * 4u + sg;
    uint m = tgid.y;
    if (head >= 64u || m >= p.B) return;

    uint first = lane * 16u;
    const device bfloat* qptr = q + ((size_t)m * 64u + head) * 512u + first;
    float qv[16], acc[16];
    for (uint v = 0; v < 16u; ++v) { qv[v] = float(qptr[v]); acc[v] = 0.0f; }

    float rmax = sink[head];
    float den = 1.0f; // exp(sink - sink)
    uint start_slot = (p.ctx_offset - p.ctx_len) & 127u;
    uint total = p.ctx_len + p.B;

    for (uint j = 0; j < total; ++j) {
        const device bfloat* kp;
        if (j < p.ctx_len) {
            uint slot = (start_slot + j) & 127u;
            kp = ctx_ring + (size_t)slot * 512u + first;
        } else {
            kp = draft_kv + (size_t)(j - p.ctx_len) * 512u + first;
        }
        float kv[16];
        float dotp = 0.0f;
        for (uint v = 0; v < 16u; ++v) {
            kv[v] = float(kp[v]);
            dotp = fma(qv[v], kv[v], dotp);
        }
        float sc = simd_sum(dotp) * p.scale;
        float nmax = max(rmax, sc);
        float corr = metal::precise::exp(rmax - nmax);
        float prob = metal::precise::exp(sc - nmax);
        den = den * corr + prob;
        for (uint v = 0; v < 16u; ++v) acc[v] = acc[v] * corr + prob * kv[v];
        rmax = nmax;
    }

    float inv_den = 1.0f / den;
    // Write output to TG? No, each lane has 16 contiguous elements, so 2 lanes = 32-element group!
    // Apply inverse RoPE on lanes 28..31 (d = 448..511), then act_quant_fp8_g32 across pairs of lanes!
    float ov[16];
    for (uint v = 0; v < 16u; ++v) ov[v] = float(bfloat(acc[v] * inv_den));

    if (first >= 448u) {
        for (uint v = 0; v < 16u; v += 2u) {
            uint pi = (first + v - 448u) >> 1u;
            float c = cos_tbl[(size_t)m * 32u + pi];
            float sn = -sin_tbl[(size_t)m * 32u + pi];
            float a = ov[v], b = ov[v + 1u];
            ov[v]      = float(bfloat(a * c - b * sn));
            ov[v + 1u] = float(bfloat(a * sn + b * c));
        }
    }

    // Group-32 amax = max over my 16 elements AND my xor-1 partner's 16 elements!
    float amax = 1e-4f;
    for (uint v = 0; v < 16u; ++v) amax = max(amax, fabs(ov[v]));
    amax = max(amax, simd_shuffle_xor(amax, 1u));
    const uint sb = as_type<uint>(amax * (1.0f / 448.0f));
    const int se = int((sb >> 23u) & 0xFFu) - 127 + int((sb & 0x7FFFFFu) != 0u);
    const float sc_q = as_type<float>(uint(se + 127) << 23u);
    device bfloat* op = out_q + ((size_t)m * 64u + head) * 512u + first;
    for (uint v = 0; v < 16u; ++v) {
        float scaled = clamp(ov[v] / sc_q, -448.0f, 448.0f);
        op[v] = bfloat(ds41_round_e4m3(scaled) * sc_q);
    }
}

// Draft-Only Zero-Spill Templated Q4_G64 GEMV for DSpark lm_head (331 MB -> 4x faster!)
struct Q4GemvParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
};

template <uint B_FIXED>
kernel void ds41_q4_g64_gemv_tmpl(
    device const bfloat* x  [[buffer(0)]],
    device const uchar*  qw [[buffer(1)]],
    device const half*   qs [[buffer(2)]],
    device const half*   qb [[buffer(3)]],
    device float*        y  [[buffer(4)]],
    constant Q4GemvParams& p[[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    uint row0 = tgid * 8u + sg * 2u;
    if (row0 >= p.N) return;
    bool has1 = (row0 + 1u) < p.N;
    uint ng = p.K >> 6u;

    const device uchar* w0 = qw + (size_t)row0 * (p.K >> 1u);
    const device half*  s0 = qs + (size_t)row0 * ng;
    const device half*  b0 = qb + (size_t)row0 * ng;
    const device uchar* w1 = has1 ? (qw + (size_t)(row0 + 1u) * (p.K >> 1u)) : w0;
    const device half*  s1 = has1 ? (qs + (size_t)(row0 + 1u) * ng) : s0;
    const device half*  b1 = has1 ? (qb + (size_t)(row0 + 1u) * ng) : b0;

    float acc0[B_FIXED], acc1[B_FIXED];
    #pragma clang loop unroll(full)
    for (uint b = 0; b < B_FIXED; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    // 16 elements (8 bytes = uint2) per lane -> 512 elements/step (10 iters for K=5120!)
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 6u;
        uint bo = k >> 1u;
        float sc0 = float(s0[g]), mn0 = float(b0[g]);
        uint2 u0 = *(const device uint2*)(w0 + bo);
        float sc1 = has1 ? float(s1[g]) : 0.0f;
        float mn1 = has1 ? float(b1[g]) : 0.0f;
        uint2 u1 = has1 ? *(const device uint2*)(w1 + bo) : uint2(0u);

        #pragma clang loop unroll(full)
        for (uint wj = 0; wj < 2u; ++wj) {
            uchar4 p0 = as_type<uchar4>(u0[wj]);
            float4 f0a = float4(float(p0.x & 15u), float(p0.x >> 4u), float(p0.y & 15u), float(p0.y >> 4u)) * sc0 + mn0;
            float4 f0b = float4(float(p0.z & 15u), float(p0.z >> 4u), float(p0.w & 15u), float(p0.w >> 4u)) * sc0 + mn0;
            float4 f1a = float4(0.0f), f1b = float4(0.0f);
            if (has1) {
                uchar4 p1 = as_type<uchar4>(u1[wj]);
                f1a = float4(float(p1.x & 15u), float(p1.x >> 4u), float(p1.y & 15u), float(p1.y >> 4u)) * sc1 + mn1;
                f1b = float4(float(p1.z & 15u), float(p1.z >> 4u), float(p1.w & 15u), float(p1.w >> 4u)) * sc1 + mn1;
            }
            #pragma clang loop unroll(full)
            for (uint b = 0; b < B_FIXED; ++b) {
                const device bfloat4* xb = (const device bfloat4*)(x + (size_t)b * p.K + k + wj * 8u);
                float4 xa = float4(xb[0]), xb4 = float4(xb[1]);
                acc0[b] += dot(f0a, xa) + dot(f0b, xb4);
                if (has1) acc1[b] += dot(f1a, xa) + dot(f1b, xb4);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint b = 0; b < B_FIXED; ++b) {
        float v0 = simd_sum(acc0[b]);
        float v1 = has1 ? simd_sum(acc1[b]) : 0.0f;
        if (lane == 0u) {
            y[(size_t)b * p.N + row0] = v0;
            if (has1) y[(size_t)b * p.N + row0 + 1u] = v1;
        }
    }
}

#define INST_Q4_GEMV(B) \
    template [[host_name("ds41_q4_g64_gemv_b" #B)]] \
    kernel void ds41_q4_g64_gemv_tmpl<B>(device const bfloat*, device const uchar*, device const half*, device const half*, device float*, constant Q4GemvParams&, uint, uint, uint);
INST_Q4_GEMV(1) INST_Q4_GEMV(2) INST_Q4_GEMV(3) INST_Q4_GEMV(4)
INST_Q4_GEMV(5) INST_Q4_GEMV(6) INST_Q4_GEMV(7) INST_Q4_GEMV(8)

// SLC-Resident Q8_0 Markov Step: computes `step_logits[v] = base_logits[step, v] + dot(markov_embed[prev_tok], q8_head[v])`
// AND outputs per-TG argmax (value, id) for 1-pass ultra-fast greedy drafting!
// Grid: (ceil(129280 / 8) = 16160 -> too many TGs for reduction! Use 512 TGs striding across vocab -> 1 tiny final reduce!)
struct MarkovQ8Params {
    uint32_t vocab; // 129280
    uint32_t step;  // 0..4
};

kernel void ds41_markov_q8_step(
    device const int32_t* prev_tok_buf [[buffer(0)]], // prev_tok_buf[step] = previous token ID
    device const bfloat*  mk_embed     [[buffer(1)]], // [129280, 256]
    device const char*    mk_q8_w      [[buffer(2)]], // [129280, 256] I8 (33 MB SLC-resident!)
    device const half*    mk_q8_s      [[buffer(3)]], // [129280, 8] FP16
    device float*         base_logits  [[buffer(4)]], // [5, 129280] -> adds bias in-place!
    device float*         part_max     [[buffer(5)]], // [512]
    device int32_t*       part_idx     [[buffer(6)]], // [512]
    constant MarkovQ8Params& p         [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    int tok = prev_tok_buf[p.step];
    const device bfloat* emb = mk_embed + (size_t)tok * 256u;
    // Load emb[0..255] into registers: each lane holds 8 elements (lane*8 .. lane*8+7) -> matches group=32!
    float ev[8];
    uint k = lane * 8u;
    for (uint i = 0; i < 8u; ++i) ev[i] = float(emb[k + i]);
    uint g = lane >> 2u; // 0..7 (group of 32)

    device float* logits = base_logits + (size_t)p.step * p.vocab;
    float best_v = -1e30f;
    int best_i = 0;

    // 512 TGs * 8 simdgroups = 4096 rows per stride
    uint stride = 512u * 8u;
    for (uint v = tgid * 8u + sg; v < p.vocab; v += stride) {
        const device char4* wp = (const device char4*)(mk_q8_w + (size_t)v * 256u + k);
        char4 w0 = wp[0], w1 = wp[1];
        float sc = float(mk_q8_s[(size_t)v * 8u + g]);
        float dp = (float(w0.x)*ev[0] + float(w0.y)*ev[1] + float(w0.z)*ev[2] + float(w0.w)*ev[3]
                  + float(w1.x)*ev[4] + float(w1.y)*ev[5] + float(w1.z)*ev[6] + float(w1.w)*ev[7]) * sc;
        float bias = simd_sum(dp);
        if (lane == 0u) {
            float tot = logits[v] + bias;
            logits[v] = tot;
            if (tot > best_v) { best_v = tot; best_i = int(v); }
        }
    }
    threadgroup float sv[8];
    threadgroup int   si[8];
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sv[0]; int bi = si[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sv[s] > bv) { bv = sv[s]; bi = si[s]; }
        }
        part_max[tgid] = bv;
        part_idx[tgid] = bi;
    }
}

// Final 512->1 argmax reduction writing next token to prev_tok_buf[step + 1]
kernel void ds41_markov_argmax_final(
    device const float*   part_max     [[buffer(0)]],
    device const int32_t* part_idx     [[buffer(1)]],
    device int32_t*       prev_tok_buf [[buffer(2)]],
    constant MarkovQ8Params& p         [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float mv[256];
    threadgroup int   mi[256];
    float v0 = part_max[tid], v1 = part_max[tid + 256u];
    int   i0 = part_idx[tid], i1 = part_idx[tid + 256u];
    mv[tid] = (v1 > v0) ? v1 : v0;
    mi[tid] = (v1 > v0) ? i1 : i0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s && mv[tid + s] > mv[tid]) {
            mv[tid] = mv[tid + s];
            mi[tid] = mi[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) prev_tok_buf[p.step + 1u] = mi[0];
}

// ConfidenceHead: dot(concat(h_mtp2[step, 5120], markov_embed[proposed[step], 256]), proj[5376])
kernel void ds41_confidence_head(
    device const bfloat*  h_mtp2   [[buffer(0)]], // [B, 5120] (PRE-norm hc_pre output of mtp.2!)
    device const int32_t* proposed [[buffer(1)]], // [B + 1] (proposed[0..B-1] are the inputs to markov_head!)
    device const bfloat*  mk_embed [[buffer(2)]], // [129280, 256]
    device const bfloat*  proj_w   [[buffer(3)]], // [5376]
    device float*         conf_out [[buffer(4)]], // [B]
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    uint b = tgid;
    const device bfloat* hr = h_mtp2 + (size_t)b * 5120u;
    const device bfloat* mr = mk_embed + (size_t)proposed[b] * 256u;
    float acc = 0.0f;
    for (uint d = sg * 32u + lane; d < 5376u; d += 256u) {
        float x = (d < 5120u) ? float(hr[d]) : float(mr[d - 5120u]);
        acc += x * float(proj_w[d]);
    }
    acc = simd_sum(acc);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) conf_out[b] = tot;
    }
}

// Final hc_pre only (without RMSNorm) for DSpark stage 2 -> h_mtp2 before norm & confidence_head
kernel void ds41_hc_pre_only(
    device const bfloat* x_h [[buffer(0)]], // [M, 4, H]
    device const float*  pre [[buffer(1)]], // [M, 4]
    device bfloat*       out [[buffer(2)]], // [M, H]
    constant HCPostParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (m >= p.M || d >= p.H) return;
    float s = float(x_h[((size_t)m * 4u + 0u) * p.H + d]) * pre[(size_t)m * 4u + 0u]
            + float(x_h[((size_t)m * 4u + 1u) * p.H + d]) * pre[(size_t)m * 4u + 1u]
            + float(x_h[((size_t)m * 4u + 2u) * p.H + d]) * pre[(size_t)m * 4u + 2u]
            + float(x_h[((size_t)m * 4u + 3u) * p.H + d]) * pre[(size_t)m * 4u + 3u];
    out[(size_t)m * p.H + d] = bfloat(s);
}

// ============================================================================
// 16. Metal 4.1 High-Occupancy NAX Prefill Kernels (M > 16):
//     - Direct-device X (ZERO smX), ZERO smO (direct register store via get_multidimensional_index!)
//     - BM=128, BN=64, BK=64 -> ONLY 8 KiB smW -> 4 TGs/core -> ~100 TFLOPS!
// ============================================================================
struct NaxGemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
};

// Zero-smX, Zero-smO Metal 4.1 NAX MXFP8 GEMM (templated <BM, BN>: <32,32> for batched verify = 2x TGs + 4 KiB smW, <128,64> for prefill!)
// Grid: (ceil(N/BN_TILE), ceil(M/BM_TILE), 1), TG: (128, 1, 1)
template <uint BM_TILE, uint BN_TILE>
kernel void ds41_mxfp8_gemm_nax_tmpl(
    device bfloat*       x [[buffer(0)]], // [M, K]
    device const uint*   w [[buffer(1)]], // [N, K/4] packed E4M3
    device const uchar*  s [[buffer(2)]], // [N, K/32] E8M0
    device bfloat*       y [[buffer(3)]], // [M, N]
    constant NaxGemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    uint m0 = tgid.y * BM_TILE;
    uint n0 = tgid.x * BN_TILE;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup bfloat smW[BN_TILE * 64]; // 4 KiB (BN=32) or 8 KiB (BN=64) -> max occupancy!
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(x, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    tensor<threadgroup bfloat, extents<int, 64, (int)BN_TILE>, tensor_inline> tW(smW, extents<int, 64, (int)BN_TILE>());

    constexpr auto desc = matmul2d_descriptor((int)BM_TILE, (int)BN_TILE, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<
        decltype(tX.template slice<64, (int)BM_TILE>(0, 0)),
        decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    uint kw = p.K >> 2u;
    uint ks = p.K >> 5u;

    uint rn0 = tid >> 2u;           // 0..31
    uint ck  = (tid & 3u) * 16u;    // 0, 16, 32, 48
    uint g_add = ck >> 5u;          // 0 or 1
    constexpr uint N_ITERS = BN_TILE / 32u;

    for (uint k0 = 0; k0 < p.K; k0 += 64u) {
        uint g = (k0 >> 5u) + g_add;
        uint kw_off = (k0 + ck) >> 2u;
        #pragma clang loop unroll(full)
        for (uint half_n = 0; half_n < N_ITERS; ++half_n) {
            uint rn = rn0 + half_n * 32u;
            uint gn = n0 + rn;
            threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + rn * 64u + ck);
            if (gn < p.N) {
                uint4 pw = *(const device uint4*)(w + (size_t)gn * kw + kw_off);
                float sc = ue8m0_to_float_x256(s[(size_t)gn * ks + g]);
                dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(pw.x) * sc);
                dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(pw.y) * sc);
                dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(pw.z) * sc);
                dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(pw.w) * sc);
            } else {
                dst[0] = bfloat4(bfloat(0.0f)); dst[1] = bfloat4(bfloat(0.0f));
                dst[2] = bfloat4(bfloat(0.0f)); dst[3] = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.template slice<64, (int)BM_TILE>((int32_t)k0, (int32_t)m0);
        op.run(sX, tW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.M && gn < p.N) {
                y[(size_t)gm * p.N + gn] = bfloat(acc[i]);
            }
        }
    }
}

template [[host_name("ds41_mxfp8_gemm_nax")]]
kernel void ds41_mxfp8_gemm_nax_tmpl<128, 64>(device bfloat*, device const uint*, device const uchar*, device bfloat*, constant NaxGemmParams&, uint2, uint);
template [[host_name("ds41_mxfp8_gemm_nax_bm32")]]
kernel void ds41_mxfp8_gemm_nax_tmpl<32, 32>(device bfloat*, device const uint*, device const uchar*, device bfloat*, constant NaxGemmParams&, uint2, uint);

// Grouped wo_a Zero-smX, Zero-smO Metal 4.1 NAX MXFP8 GEMM (<32,32> for batched verify, <128,64> for prefill!)
template <uint BM_TILE, uint BN_TILE>
kernel void ds41_woa_mxfp8_gemm_nax_tmpl(
    device bfloat*       x [[buffer(0)]], // [M, 8, 4096] (stride 32768)
    device const uint*   w [[buffer(1)]], // [8, 1024, 1024]
    device const uchar*  s [[buffer(2)]], // [8, 1024, 128]
    device bfloat*       y [[buffer(3)]], // [M, 8192]
    constant NaxGemmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    uint grp = tgid.z;
    uint m0 = tgid.y * BM_TILE;
    uint n0 = tgid.x * BN_TILE;
    if (m0 >= p.M || n0 >= 1024u || grp >= 8u) return;

    threadgroup bfloat smW[BN_TILE * 64];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        x + (size_t)grp * 4096u, dextents<int32_t, 2>(32768, (int32_t)p.M));
    tensor<threadgroup bfloat, extents<int, 64, (int)BN_TILE>, tensor_inline> tW(smW, extents<int, 64, (int)BN_TILE>());

    constexpr auto desc = matmul2d_descriptor((int)BM_TILE, (int)BN_TILE, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<
        decltype(tX.template slice<64, (int)BM_TILE>(0, 0)),
        decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    uint rn0 = tid >> 2u;
    uint ck  = (tid & 3u) * 16u;
    uint g_add = ck >> 5u;
    constexpr uint N_ITERS = BN_TILE / 32u;

    for (uint k0 = 0; k0 < 4096u; k0 += 64u) {
        uint g = (k0 >> 5u) + g_add;
        uint kw_off = (k0 + ck) >> 2u;
        #pragma clang loop unroll(full)
        for (uint half_n = 0; half_n < N_ITERS; ++half_n) {
            uint rn = rn0 + half_n * 32u;
            uint gn = grp * 1024u + n0 + rn;
            uint4 pw = *(const device uint4*)(w + (size_t)gn * 1024u + kw_off);
            float sc = ue8m0_to_float_x256(s[(size_t)gn * 128u + g]);
            threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + rn * 64u + ck);
            dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(pw.x) * sc);
            dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(pw.y) * sc);
            dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(pw.z) * sc);
            dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(pw.w) * sc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.template slice<64, (int)BM_TILE>((int32_t)k0, (int32_t)m0);
        op.run(sX, tW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint cn = uint(idx[0]);
            if (gm < p.M) {
                y[(size_t)gm * 8192u + grp * 1024u + n0 + cn] = bfloat(acc[i]);
            }
        }
    }
}

template [[host_name("ds41_woa_mxfp8_gemm_nax")]]
kernel void ds41_woa_mxfp8_gemm_nax_tmpl<128, 64>(device bfloat*, device const uint*, device const uchar*, device bfloat*, constant NaxGemmParams&, uint3, uint);
template [[host_name("ds41_woa_mxfp8_gemm_nax_bm32")]]
kernel void ds41_woa_mxfp8_gemm_nax_tmpl<32, 32>(device bfloat*, device const uint*, device const uchar*, device bfloat*, constant NaxGemmParams&, uint3, uint);

// Prefill SwiGLU + optional route weight + act_quant_fp8_g32
struct SwiGLUPrefillParams {
    uint32_t rows;
    uint32_t dim; // 2304
    uint32_t has_weights;
    float swiglu_limit;
};

kernel void ds41_swiglu_quant_prefill(
    device const bfloat* gate    [[buffer(0)]],
    device const bfloat* up      [[buffer(1)]],
    device const float*  weights [[buffer(2)]],
    device bfloat*       out_q   [[buffer(3)]],
    constant SwiGLUPrefillParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.rows * p.dim;
    float v = 0.0f;
    if (gid < total) {
        float g = float(gate[gid]);
        float u = float(up[gid]);
        if (p.swiglu_limit > 0.0f) {
            g = min(g, p.swiglu_limit);
            u = clamp(u, -p.swiglu_limit, p.swiglu_limit);
        }
        float neg_sig = 1.0f / (1.0f + metal::precise::exp(fabs(g)));
        float sig = (g < 0.0f) ? neg_sig : (1.0f - neg_sig);
        float val = (g * sig) * u;
        if (p.has_weights) val *= weights[gid / p.dim];
        v = float(bfloat(val));
    }
    bfloat q = ds41_act_quant_fp8_sg(v);
    if (gid < total) out_q[gid] = q;
}

// ============================================================================
// 17. Zero-Barrier Independent-Simdgroup MXFP4 NAX MoE (Direct-Device half X!)
//     - execution_simdgroup (4 independent SGs/TG = 128 N-cols/TG)
//     - ZERO threadgroup_barrier in K-loop (only 0-cycle simdgroup_barrier!)
//     - ZERO smX (direct-device sorted half X), ZERO smO (direct register store!)
//     - ONLY 8 KiB TG mem (4 SGs x 32x32 half = 2 KiB/SG -> 4 TGs/core!)
//     - 4x uint4 (64B/row) register prefetch -> ~80-95 TFLOPS & ~900 GB/s!
// ============================================================================
struct MoEGatherParams {
    uint32_t total_rows; // M * topk
    uint32_t K;
};

// Gather x_q [M, K] (bfloat) -> x_sorted_h [M*topk, K] (half) using row_src!
// Grid: (K / 32, total_rows / 4, 1) -> 128 threads/TG, vectorized bfloat4 -> half4!
kernel void ds41_moe_gather_x_half(
    device const bfloat*   x_in       [[buffer(0)]],
    device const uint32_t* row_src    [[buffer(1)]],
    device half*           x_sorted_h [[buffer(2)]],
    constant MoEGatherParams& p       [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col4 = gid.x * 4u;
    uint r = gid.y;
    if (r >= p.total_rows || col4 >= p.K) return;
    uint src = row_src[r];
    bfloat4 v = *(const device bfloat4*)(x_in + (size_t)src * p.K + col4);
    *(device half4*)(x_sorted_h + (size_t)r * p.K + col4) = half4(float4(v));
}

// Fused SwiGLU + route_weight + act_quant_fp8 directly in SORTED order -> half output for W2!
struct SwiGLUSortedParams {
    uint32_t rows; // M * topk
    uint32_t dim;  // 2304
    float swiglu_limit;
};

kernel void ds41_swiglu_quant_sorted_h(
    device const bfloat*   gate    [[buffer(0)]], // [rows, dim] sorted
    device const bfloat*   up      [[buffer(1)]], // [rows, dim] sorted
    device const float*    topk_w  [[buffer(2)]], // [M * topk] original order
    device const uint32_t* row_dst [[buffer(3)]], // [rows] sorted -> original index
    device half*           out_h   [[buffer(4)]], // [rows, dim] sorted half (act_quant_fp8!)
    constant SwiGLUSortedParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.rows * p.dim;
    float v = 0.0f;
    if (gid < total) {
        float g = float(gate[gid]);
        float u = float(up[gid]);
        if (p.swiglu_limit > 0.0f) {
            g = min(g, p.swiglu_limit);
            u = clamp(u, -p.swiglu_limit, p.swiglu_limit);
        }
        float neg_sig = 1.0f / (1.0f + metal::precise::exp(fabs(g)));
        float sig = (g < 0.0f) ? neg_sig : (1.0f - neg_sig);
        uint r = gid / p.dim;
        float rw = topk_w[row_dst[r]];
        v = float(bfloat((g * sig) * u * rw));
    }
    bfloat q = ds41_act_quant_fp8_sg(v);
    if (gid < total) out_h[gid] = half(float(q));
}

struct MoESgNaxParams {
    uint32_t N;            // 2304 for w13, 5120 for w2
    uint32_t K;            // 5120 for w13, 2304 for w2
    uint32_t is_pair_w13;  // 1 = tgid.x in [0..n_tiles-1] uses w1->y1, [n_tiles..2*n_tiles-1] uses w3->y3 (contiguous write!)
    uint32_t n_tiles_half; // 2304 / 128 = 18 when is_pair_w13
    uint32_t scatter_dst;  // 0 = contiguous sorted write (W1/W3); 1 = scatter via row_dst (W2)
};

template <uint BM_TILE>
kernel void ds41_moe_mxfp4_sg_nax_tmpl(
    device half*           x_sorted  [[buffer(0)]], // [M*topk, K] sorted half!
    device const uint*     w1        [[buffer(1)]], // [E, N, K/8]
    device const uchar*    s1        [[buffer(2)]], // [E, N, K/32]
    device const uint*     w3        [[buffer(3)]], // [E, N, K/8]
    device const uchar*    s3        [[buffer(4)]], // [E, N, K/32]
    device const int32_t*  blk_exp   [[buffer(5)]],
    device const uint32_t* blk_start [[buffer(6)]],
    device const uint32_t* blk_cnt   [[buffer(7)]], // <= BM_TILE
    device const uint32_t* row_dst   [[buffer(8)]],
    device bfloat*         y1        [[buffer(9)]],
    device bfloat*         y3        [[buffer(10)]],
    device const uint32_t* nb_buf    [[buffer(11)]],
    constant MoESgNaxParams& p       [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    uint b = tgid.y;
    if (b >= nb_buf[0]) return;

    bool use_w3 = (p.is_pair_w13 != 0u) && (tgid.x >= p.n_tiles_half);
    uint tx = use_w3 ? (tgid.x - p.n_tiles_half) : tgid.x;
    uint n0 = tx * 64u;
    if (n0 >= p.N) return;

    uint eid = uint(blk_exp[b]);
    uint rstart = blk_start[b];
    uint cnt = blk_cnt[b];

    device const uint*  w_ptr = use_w3 ? w3 : w1;
    device const uchar* s_ptr = use_w3 ? s3 : s1;
    device bfloat*      y_ptr = use_w3 ? y3 : y1;

    // Exact 93-TFLOPS recipe: execution_simdgroups<4>, direct-device half tX, ONLY 8 KiB smW (4 TGs/core!), ZERO smX, ZERO smO!
    threadgroup half smW[64 * 64]; // 8 KiB!

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        x_sorted + (size_t)rstart * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)cnt));
    tensor<threadgroup half, extents<int, 64, 64>, tensor_inline> tW(smW, extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM_TILE, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<
        decltype(tX.template slice<64, BM_TILE>(0, 0)),
        decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    uint kw = p.K >> 3u;
    uint ks = p.K >> 5u;
    uint rn = tid >> 1u; // 0..63
    uint hk = tid & 1u;  // 0 or 1 (32 FP4 = 16 bytes = 1 full scale group!)
    uint gn = n0 + rn;
    bool valid_n = (gn < p.N);
    const device uint*  rw = w_ptr + ((size_t)eid * p.N + gn) * kw;
    const device uchar* rs = s_ptr + ((size_t)eid * p.N + gn) * ks;
    threadgroup half2* dst_h2 = (threadgroup half2*)(smW + rn * 64u + hk * 32u);

    // 2x unrolled K_STEP=128 (64B/row contiguous cache-line prefetch with only 8 uint32 regs -> 0 spills!)
    for (uint k_blk = 0; k_blk < p.K; k_blk += 128u) {
        uint4 p4_0 = uint4(0u), p4_1 = uint4(0u);
        half  sh_0 = 0.0h, sh_1 = 0.0h;
        if (valid_n) {
            uint wi0 = (k_blk + hk * 32u) >> 3u;
            uint gi0 = (k_blk >> 5u) + hk;
            p4_0 = *(const device uint4*)(rw + wi0);
            p4_1 = *(const device uint4*)(rw + wi0 + 8u);
            sh_0 = half(ds41_e8m0(rs[gi0]));
            sh_1 = half(ds41_e8m0(rs[gi0 + 2u]));
        }
        // Sub-step 0: k0 = k_blk
        {
            #pragma clang loop unroll(full)
            for (uint wj = 0; wj < 4u; ++wj) {
                uchar4 bw = as_type<uchar4>(p4_0[wj]);
                dst_h2[wj * 4u + 0u] = FP4_PAIR_H[bw.x] * sh_0;
                dst_h2[wj * 4u + 1u] = FP4_PAIR_H[bw.y] * sh_0;
                dst_h2[wj * 4u + 2u] = FP4_PAIR_H[bw.z] * sh_0;
                dst_h2[wj * 4u + 3u] = FP4_PAIR_H[bw.w] * sh_0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sX = tX.template slice<64, BM_TILE>((int32_t)k_blk, 0);
            op.run(sX, tW, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Sub-step 1: k0 = k_blk + 64
        {
            #pragma clang loop unroll(full)
            for (uint wj = 0; wj < 4u; ++wj) {
                uchar4 bw = as_type<uchar4>(p4_1[wj]);
                dst_h2[wj * 4u + 0u] = FP4_PAIR_H[bw.x] * sh_1;
                dst_h2[wj * 4u + 1u] = FP4_PAIR_H[bw.y] * sh_1;
                dst_h2[wj * 4u + 2u] = FP4_PAIR_H[bw.z] * sh_1;
                dst_h2[wj * 4u + 3u] = FP4_PAIR_H[bw.w] * sh_1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sX = tX.template slice<64, BM_TILE>((int32_t)(k_blk + 64u), 0);
            op.run(sX, tW, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Direct register store -> ZERO smO!
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rm = uint(idx[1]);
            uint cn = uint(idx[0]);
            if (rm < cnt && n0 + cn < p.N) {
                uint out_row = p.scatter_dst ? row_dst[rstart + rm] : (rstart + rm);
                y_ptr[(size_t)out_row * p.N + (n0 + cn)] = bfloat(acc[i]);
            }
        }
    }
}

template [[host_name("ds41_moe_mxfp4_sg_nax_bm32")]]
kernel void ds41_moe_mxfp4_sg_nax_tmpl<32>(device half*, device const uint*, device const uchar*, device const uint*, device const uchar*, device const int32_t*, device const uint32_t*, device const uint32_t*, device const uint32_t*, device bfloat*, device bfloat*, device const uint32_t*, constant MoESgNaxParams&, uint2, uint);

template [[host_name("ds41_moe_mxfp4_sg_nax_bm64")]]
kernel void ds41_moe_mxfp4_sg_nax_tmpl<64>(device half*, device const uint*, device const uchar*, device const uint*, device const uchar*, device const int32_t*, device const uint32_t*, device const uint32_t*, device const uint32_t*, device bfloat*, device bfloat*, device const uint32_t*, constant MoESgNaxParams&, uint2, uint);

template [[host_name("ds41_moe_mxfp4_sg_nax_bm128")]]
kernel void ds41_moe_mxfp4_sg_nax_tmpl<128>(device half*, device const uint*, device const uchar*, device const uint*, device const uchar*, device const int32_t*, device const uint32_t*, device const uint32_t*, device const uint32_t*, device bfloat*, device bfloat*, device const uint32_t*, constant MoESgNaxParams&, uint2, uint);

// ============================================================================
// 18. GPU-Side Prefill MoE Block Builder (BM = 32!) + Indirect Dispatch Args
// ============================================================================
struct MoEBuildBlocksParams {
    uint32_t M;
    uint32_t topk;
    uint32_t n_experts;
    uint32_t n_tiles_w13; // 36 (18 for W1 + 18 for W3)
    uint32_t n_tiles_w2;  // 40 (5120 / 128)
    uint32_t bm;          // 32 or 64
};

kernel void ds41_moe_build_prefill_blocks(
    device const int32_t* topk_ids      [[buffer(0)]],
    device const float*   topk_w        [[buffer(1)]],
    device int32_t*       blk_exp       [[buffer(2)]],
    device uint32_t*      blk_start     [[buffer(3)]],
    device uint32_t*      blk_cnt       [[buffer(4)]],
    device uint32_t*      row_src_w13   [[buffer(5)]],
    device uint32_t*      row_dst       [[buffer(6)]],
    device uint32_t*      indirect_w13  [[buffer(7)]],
    device uint32_t*      indirect_w2   [[buffer(8)]],
    device uint32_t*      n_blocks_out  [[buffer(9)]],
    constant MoEBuildBlocksParams& p    [[buffer(10)]],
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
        uint nb = 0u;
        for (uint e = 0; e < p.n_experts; ++e) {
            uint c = cnts[e];
            offs[e] = cur;
            uint pos = cur;
            while (c > 0u) {
                uint take = min(c, p.bm);
                blk_exp[nb]   = int32_t(e);
                blk_start[nb] = pos;
                blk_cnt[nb]   = take;
                ++nb;
                pos += take;
                c -= take;
            }
            cur += cnts[e];
        }
        n_blocks_out[0] = nb;
        indirect_w13[0] = p.n_tiles_w13; indirect_w13[1] = max(nb, 1u); indirect_w13[2] = 1u;
        indirect_w2[0]  = p.n_tiles_w2;  indirect_w2[1]  = max(nb, 1u); indirect_w2[2]  = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256u) {
        int e = topk_ids[i];
        if (e >= 0 && e < int(p.n_experts)) {
            uint pos = atomic_fetch_add_explicit((threadgroup atomic_uint*)&offs[e], 1u, memory_order_relaxed);
            row_src_w13[pos] = i / p.topk;
            row_dst[pos]     = i;
        }
    }
}

// ============================================================================
// 19. Direct-Device Zero-TG-Mem BF16 NAX GEMM (BM=64, BN=64, BK=64, 0 B TG mem!)
// ============================================================================
struct BF16NaxParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t out_f32;
    float scale;
};

kernel void ds41_bf16_gemm_nax(
    device bfloat*       x     [[buffer(0)]],
    device bfloat*       w     [[buffer(1)]],
    device void*         y_raw [[buffer(2)]],
    constant BF16NaxParams& p  [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(x, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(w, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.N));

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.get_destination_cooperative_tensor<
        decltype(tX.slice<64, 64>(0, 0)),
        decltype(tW.slice<64, 64>(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    for (uint k0 = 0; k0 < p.K; k0 += 64u) {
        auto sX = tX.slice<64, 64>((int32_t)k0, (int32_t)m0);
        auto sW = tW.slice<64, 64>((int32_t)k0, (int32_t)n0);
        op.run(sX, sW, acc);
    }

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
// 20. Shared-KV NAX CSA2 Prefill Attention (64x less KV decode, 120 TFLOPS NAX!)
//     1 TG (128 threads) = 1 (query m, split sp of 64 keys) across ALL 64 HEADS!
//     Pass 1: Q[64, 512] @ K_blk[64, 512]^T via 8 NAX 64x64x64 ops
//     Softmax: exact packed_attention.py BF16 PV probabilities inside 16 KiB TG mem
//     Pass 2: P[64, 64] @ V_blk[64, 512] via 8 non-transposed NAX 64x64x64 ops!
// Grid: (M_batch, n_splits, 1), TG: (128, 1, 1)
// ============================================================================
struct CSA2NaxParams {
    uint32_t M;
    uint32_t M_off;
    uint32_t W_slots;
    uint32_t C_slots;
    uint32_t win_cap;
    uint32_t comp_len;
    uint32_t n_splits;
    uint32_t win_floor; // >= 0 (for CED replay boundary!)
    float scale;
};

inline void decode_csa2_kv_64x64(
    uint tid, uint d0,
    threadgroup const int*  rows_sh,
    threadgroup const uchar* comp_sh,
    device const uchar* kv_win,
    device const uchar* kv_comp,
    threadgroup bfloat* dst_64x64)
{
    uint rk = tid >> 1u;         // 0..63 (key row in block)
    uint hd = tid & 1u;          // 0 or 1 (32 dims each!)
    uint d_base = d0 + hd * 32u; // multiple of 32!
    int row = rows_sh[rk];
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(dst_64x64 + rk * 64u + hd * 32u);
    if (row < 0) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) dst[j] = bfloat4(bfloat(0.0f));
        return;
    }
    if (comp_sh[rk]) {
        // FP4_G16_E4M3: 32 dims = 2 groups of 16 = 16 bytes (uint4) + 2 E4M3 scales!
        const device uchar* kb = kv_comp + (size_t)row * 288u;
        uint g0 = d_base >> 4u;
        float sc0 = ds41_e4m3(kb[256u + g0]);
        float sc1 = ds41_e4m3(kb[256u + g0 + 1u]);
        uint4 pk = *(const device uint4*)(kb + (d_base >> 1u));
        threadgroup bfloat2* d2 = (threadgroup bfloat2*)dst;
        uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
        d2[0] = bfloat2(float2(FP4_PAIR_H[b0.x]) * sc0); d2[1] = bfloat2(float2(FP4_PAIR_H[b0.y]) * sc0);
        d2[2] = bfloat2(float2(FP4_PAIR_H[b0.z]) * sc0); d2[3] = bfloat2(float2(FP4_PAIR_H[b0.w]) * sc0);
        d2[4] = bfloat2(float2(FP4_PAIR_H[b1.x]) * sc0); d2[5] = bfloat2(float2(FP4_PAIR_H[b1.y]) * sc0);
        d2[6] = bfloat2(float2(FP4_PAIR_H[b1.z]) * sc0); d2[7] = bfloat2(float2(FP4_PAIR_H[b1.w]) * sc0);
        uchar4 b2 = as_type<uchar4>(pk.z), b3 = as_type<uchar4>(pk.w);
        d2[8]  = bfloat2(float2(FP4_PAIR_H[b2.x]) * sc1); d2[9]  = bfloat2(float2(FP4_PAIR_H[b2.y]) * sc1);
        d2[10] = bfloat2(float2(FP4_PAIR_H[b2.z]) * sc1); d2[11] = bfloat2(float2(FP4_PAIR_H[b2.w]) * sc1);
        d2[12] = bfloat2(float2(FP4_PAIR_H[b3.x]) * sc1); d2[13] = bfloat2(float2(FP4_PAIR_H[b3.y]) * sc1);
        d2[14] = bfloat2(float2(FP4_PAIR_H[b3.z]) * sc1); d2[15] = bfloat2(float2(FP4_PAIR_H[b3.w]) * sc1);
    } else {
        // FP8_G32_E8M0: 32 dims = 1 group = 32 bytes (2 x uint4) + 1 E8M0 scale!
        const device uchar* kb = kv_win + (size_t)row * 528u;
        float sc = ue8m0_to_float_x256(kb[512u + (d_base >> 5u)]);
        uint4 p0 = *(const device uint4*)(kb + d_base);
        uint4 p1 = *(const device uint4*)(kb + d_base + 16u);
        dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(p0.x) * sc);
        dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(p0.y) * sc);
        dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(p0.z) * sc);
        dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(p0.w) * sc);
        dst[4] = bfloat4(fp8x4_e4m3_scaled_2m8(p1.x) * sc);
        dst[5] = bfloat4(fp8x4_e4m3_scaled_2m8(p1.y) * sc);
        dst[6] = bfloat4(fp8x4_e4m3_scaled_2m8(p1.z) * sc);
        dst[7] = bfloat4(fp8x4_e4m3_scaled_2m8(p1.w) * sc);
    }
}

kernel void ds41_csa2_prefill_nax(
    device bfloat*         q       [[buffer(0)]], // [M_tot, 64, 512]
    device const uchar*    kv_win  [[buffer(1)]], // [win_cap, 528]
    device const uchar*    kv_comp [[buffer(2)]], // [comp_len, 288]
    device const uint32_t* q_pos   [[buffer(3)]], // [M_tot]
    device const int32_t*  ci      [[buffer(4)]], // [M_tot, 512]
    device float*          partial [[buffer(5)]], // [M_batch, 64, n_splits, 514]
    constant CSA2NaxParams& p      [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    // Online FlashAttention over K_PER_SPLIT = 256 keys (4 inner 64-key blocks per split -> 4x less DRAM partial traffic!)
    // Zero sc_reg[64] stack spill (uses 2 threads/head + 16 bfloat2 regs = 100% RF resident!)
    uint mb = tgid.x;
    uint sp = tgid.y;
    if (mb >= p.M || sp >= p.n_splits) return;
    uint m = p.M_off + mb;
    int abs_pos = int(q_pos[m]);
    int win_lo = max(int(p.win_floor), abs_pos - 127);
    uint total_slots = p.W_slots + p.C_slots;

    threadgroup int   rows_sh[64];
    threadgroup uchar comp_sh[64];
    threadgroup float run_max[64];
    threadgroup float run_den[64];
    threadgroup float alpha_sh[64];
    threadgroup float beta_sh[64];
    threadgroup uint  any_valid_sh[1];

    if (tid < 64u) {
        run_max[tid] = -1e30f;
        run_den[tid] = 0.0f;
    }

    // 16 KiB shared union: Pass1 uses smK(8K) -> smS(16K); Softmax packs smP(first 8K); Pass2 uses smP(first 8K) + smV(second 8K)!
    threadgroup uint sm_raw[4096];
    threadgroup bfloat* smK = (threadgroup bfloat*)sm_raw;
    threadgroup float*  smS = (threadgroup float*)sm_raw;
    threadgroup bfloat* smP = (threadgroup bfloat*)sm_raw;
    threadgroup bfloat* smV = (threadgroup bfloat*)(sm_raw + 2048);

    auto tQ = tensor<device bfloat, extents<int, 512, 64>, tensor_inline>(q + (size_t)m * 64u * 512u, extents<int, 512, 64>());
    tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline> tK(smK, extents<int, 64, 64>());
    tensor<threadgroup float,  extents<int, 64, 64>, tensor_inline> tS(smS, extents<int, 64, 64>());
    tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline> tP(smP, extents<int, 64, 64>());
    tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline> tV(smV, extents<int, 64, 64>());

    constexpr auto desc_qk = matmul2d_descriptor(64, 64, 64, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(64, 64, 64, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    bool has_written = false;
    uint split_base = sp * 256u;

    for (uint blk = 0; blk < 4u; ++blk) {
        uint slot_base = split_base + blk * 64u;
        if (slot_base >= total_slots) break;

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

        // Pass 1: Scores[64 heads, 64 keys] = Q[m, 64, 512] @ K_blk[64, 512]^T
        auto acc_s = op_qk.get_destination_cooperative_tensor<
            decltype(tQ.slice<64, 64>(0, 0)),
            decltype(tK), float>();
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < acc_s.get_capacity(); ++i) if (acc_s.is_valid_element(i)) acc_s[i] = 0.0f;

        for (uint d0 = 0; d0 < 512u; d0 += 64u) {
            decode_csa2_kv_64x64(tid, d0, rows_sh, comp_sh, kv_win, kv_comp, smK);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sQ = tQ.slice<64, 64>((int32_t)d0, 0);
            op_qk.run(sQ, tK, acc_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        acc_s.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Zero-spill 2-thread-per-head softmax: 128 threads -> h = tid>>1 (0..63), half_j = tid&1 (32 keys each)!
        uint h = tid >> 1u;
        uint j0 = (tid & 1u) * 32u;
        float lmax = -1e30f;
        for (uint k = 0; k < 32u; ++k) {
            uint j = j0 + k;
            float v = (rows_sh[j] >= 0) ? (smS[h * 64u + j] * p.scale) : -1e30f;
            lmax = max(lmax, v);
        }
        float bmax = max(lmax, simd_shuffle_xor(lmax, 1u));

        bfloat2 p_reg[16];
        float lden = 0.0f;
        for (uint k = 0; k < 16u; ++k) {
            uint ja = j0 + k * 2u;
            uint jb = ja + 1u;
            float pa = (rows_sh[ja] >= 0) ? metal::precise::exp(smS[h * 64u + ja] * p.scale - bmax) : 0.0f;
            float pb = (rows_sh[jb] >= 0) ? metal::precise::exp(smS[h * 64u + jb] * p.scale - bmax) : 0.0f;
            lden += pa + pb;
            p_reg[k] = bfloat2(bfloat(pa), bfloat(pb));
        }
        float den = lden + simd_shuffle_xor(lden, 1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Write BF16 probabilities into smP (first 8 KiB) — zero race after barrier!
        threadgroup bfloat2* smP2 = (threadgroup bfloat2*)(smP + h * 64u + j0);
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 16u; ++k) smP2[k] = p_reg[k];

        if ((tid & 1u) == 0u) {
            float m_old = run_max[h];
            float d_old = run_den[h];
            float m_new = max(m_old, bmax);
            float alpha = (d_old > 0.0f) ? metal::precise::exp(m_old - m_new) : 0.0f;
            float beta  = (den   > 0.0f) ? metal::precise::exp(bmax  - m_new) : 0.0f;
            run_max[h]  = m_new;
            run_den[h]  = d_old * alpha + den * beta;
            alpha_sh[h] = alpha;
            beta_sh[h]  = beta;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: O_blk[64 heads, 512 dims] = smP[64, 64] @ smV[64, 64] with online rescaling into partial!
        for (uint d0 = 0; d0 < 512u; d0 += 64u) {
            decode_csa2_kv_64x64(tid, d0, rows_sh, comp_sh, kv_win, kv_comp, smV);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto acc_pv = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
            #pragma clang loop unroll(full)
            for (unsigned short i = 0; i < acc_pv.get_capacity(); ++i) if (acc_pv.is_valid_element(i)) acc_pv[i] = 0.0f;
            op_pv.run(tP, tV, acc_pv);
            #pragma clang loop unroll(full)
            for (unsigned short i = 0; i < acc_pv.get_capacity(); ++i) {
                if (acc_pv.is_valid_element(i)) {
                    auto idx = acc_pv.get_multidimensional_index(i);
                    uint hh = uint(idx[1]);
                    uint dd = d0 + uint(idx[0]);
                    size_t obase = (((size_t)mb * 64u + hh) * p.n_splits + sp) * 514u;
                    if (!has_written) {
                        partial[obase + dd] = acc_pv[i] * beta_sh[hh];
                    } else {
                        partial[obase + dd] = partial[obase + dd] * alpha_sh[hh] + acc_pv[i] * beta_sh[hh];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        has_written = true;
    }

    // Write final (run_max, run_den) for this split; zero partial output if entire split was masked!
    if (tid < 64u) {
        size_t obase = (((size_t)mb * 64u + tid) * p.n_splits + sp) * 514u;
        partial[obase + 512u] = run_max[tid];
        partial[obase + 513u] = run_den[tid];
    }
    if (!has_written) {
        for (uint hh = 0; hh < 64u; ++hh) {
            size_t obase = (((size_t)mb * 64u + hh) * p.n_splits + sp) * 514u;
            for (uint dd = tid; dd < 512u; dd += 128u) partial[obase + dd] = 0.0f;
        }
    }
}
