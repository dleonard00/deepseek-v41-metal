#ifndef INKLING2_COMMON_METAL
#define INKLING2_COMMON_METAL
#include <metal_stdlib>
using namespace metal;

// Exact FP4 E2M1 pair LUT (256-entry packed byte -> half2(lo_nibble, hi_nibble), 1 KiB in L0 constant cache).
#define FP4_PAIR_ROW(H) \
    half2( 0.0h, H), half2( 0.5h, H), half2( 1.0h, H), half2( 1.5h, H), \
    half2( 2.0h, H), half2( 3.0h, H), half2( 4.0h, H), half2( 6.0h, H), \
    half2(-0.0h, H), half2(-0.5h, H), half2(-1.0h, H), half2(-1.5h, H), \
    half2(-2.0h, H), half2(-3.0h, H), half2(-4.0h, H), half2(-6.0h, H)

constant constexpr half2 FP4_PAIR_H[256] = {
    FP4_PAIR_ROW( 0.0h), FP4_PAIR_ROW( 0.5h), FP4_PAIR_ROW( 1.0h), FP4_PAIR_ROW( 1.5h),
    FP4_PAIR_ROW( 2.0h), FP4_PAIR_ROW( 3.0h), FP4_PAIR_ROW( 4.0h), FP4_PAIR_ROW( 6.0h),
    FP4_PAIR_ROW(-0.0h), FP4_PAIR_ROW(-0.5h), FP4_PAIR_ROW(-1.0h), FP4_PAIR_ROW(-1.5h),
    FP4_PAIR_ROW(-2.0h), FP4_PAIR_ROW(-3.0h), FP4_PAIR_ROW(-4.0h), FP4_PAIR_ROW(-6.0h)
};

// Exact FP8 E4M3FN -> IEEE FP16 decode (all 254 finite E4M3 values are normal FP16 in [2^-9, 448], zero FTZ!)
inline half fp8_e4m3_to_half(uchar b) {
    ushort s = (ushort)(b & 0x80u) << 8;
    ushort mag = (ushort)(b & 0x7Fu);
    ushort e = mag >> 3;
    ushort m = mag & 0x7u;
    half normal = as_type<half>((ushort)(s | ((e + 8u) << 10) | (m << 7)));
    half sub = as_type<half>((ushort)(s | as_type<ushort>((half)m * half(1.0f / 512.0f))));
    return (e == 0u) ? sub : normal;
}

inline float fp8_e4m3_to_float(uchar b) {
    return (float)fp8_e4m3_to_half(b);
}

// Fast 4-byte E4M3FN -> float4 decode using FP16 bit-shift (exact for all non-NaN E4M3 bytes;
// divides by 256.0f, caller multiplies by scale * 256.0f!).
// Wait: subnormals (e==0) in E4M3FN have value m * 2^-9, whereas ((e<<7)|(m<<7)) as FP16 with e=0 is subnormal m * 2^-17 = (m * 2^-9) * 2^-8!
// YES! Both normals AND subnormals in E4M3FN shift cleanly into FP16 scaled by EXACTLY 2^-8!!
// Proof:
//   E4M3 normal (e>=1): (-1)^s * 2^(e-7) * (1 + m/8). Shift (e<<10)|(m<<7) -> FP16 exp=e -> 2^(e-15)*(1+m/8) = E4M3 * 2^-8!
//   E4M3 subnormal (e=0): (-1)^s * 2^-6 * (m/8) = m * 2^-9. Shift m<<7 -> FP16 exp=0, mant=m*128 -> (m*128/1024)*2^-14 = m*2^-17 = E4M3 * 2^-8!
//   Therefore: (float)as_type<half>(((b & 0x7F) << 7) | ((b & 0x80) << 8)) == E4M3(b) * 2^-8 EXACTLY for ALL 254 finite E4M3 codes!!
inline float4 fp8x4_e4m3_scaled_2m8(uint word) {
    uint even = word & 0x00FF00FFu;
    uint odd  = (word >> 8) & 0x00FF00FFu;
    half2 h02 = as_type<half2>(((even << 7u) & 0x3F803F80u) | ((even << 8u) & 0x80008000u));
    half2 h13 = as_type<half2>(((odd  << 7u) & 0x3F803F80u) | ((odd  << 8u) & 0x80008000u));
    return float4((float)h02.x, (float)h13.x, (float)h02.y, (float)h13.y);
}

inline half4 fp8x4_e4m3_h4_scaled_2m8(uint word) {
    uint even = word & 0x00FF00FFu;
    uint odd  = (word >> 8) & 0x00FF00FFu;
    half2 h02 = as_type<half2>(((even << 7u) & 0x3F803F80u) | ((even << 8u) & 0x80008000u));
    half2 h13 = as_type<half2>(((odd  << 7u) & 0x3F803F80u) | ((odd  << 8u) & 0x80008000u));
    return half4(h02.x, h13.x, h02.y, h13.y);
}

// UE8M0 scale * 2^8 (to cancel the 2^-8 from fp8x4_e4m3_scaled_2m8).
// UE8M0 value = 2^(s - 127). Multiplying by 2^8 gives 2^(s + 8 - 127) = as_type<float>((s + 8) << 23)!
// Valid for s in [0, 246] (all real model scales are ~110..135). Edge clamp for s >= 247.
inline float ue8m0_to_float_x256(uchar s) {
    uint su = (uint)s;
    if (su <= 246u) return as_type<float>((su + 8u) << 23u);
    return as_type<float>(min(su, 254u) << 23u) * 256.0f;
}

inline float nvfp4_dot8_f4_pair(uint p32, float4 x0, float4 x1) {
    uchar4 b = as_type<uchar4>(p32);
    float4 w0 = float4(half4(FP4_PAIR_H[b.x], FP4_PAIR_H[b.y]));
    float4 w1 = float4(half4(FP4_PAIR_H[b.z], FP4_PAIR_H[b.w]));
    return dot(w0, x0) + dot(w1, x1);
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + metal::precise::exp(-x));
}

inline float softcap_f32(float v, float cap) {
    float x = clamp(v / cap, -20.0f, 20.0f);
    return metal::precise::tanh(x) * cap;
}

inline uint stripe_tile_id(uint tgid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tgid;
    uint q = num_tiles / S;
    uint r = num_tiles - q * S;
    uint col = tgid % S;
    uint row = tgid / S;
    return col * q + min(col, r) + row;
}

// UltraFusion dual-die first-touch kernel (incremental start_page guard — never re-zeros loaded weights!)
struct FirstTouchParams {
    uint64_t num_u64;
    uint32_t start_page;
    uint32_t num_pages;
};

#ifndef DS41_NO_FIRST_TOUCH_KERNEL
kernel void gpu_first_touch_pages(
    device uint64_t* slab          [[buffer(0)]],
    constant FirstTouchParams& p   [[buffer(1)]],
    uint tid                       [[thread_position_in_grid]]
) {
    if (tid >= p.num_pages) return;
    uint64_t idx = (uint64_t)(p.start_page + tid) * 2048ull; // 16 KiB / 8 B = 2048 u64
    if (idx < p.num_u64) slab[idx] = 0ull;
}
#endif

#endif
