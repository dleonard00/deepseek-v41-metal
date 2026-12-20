// ============================================================================
// kernels_r8.metal — DeepSeek-V4.1-Flash Move 37 Round 8 Production Kernels
//   Zero-Blit Multi-Slot Compressor Stash & Carry Kernels (c2..c32):
//   Replaces up to 384 serial mm_enc_copy_buf blits/step with 2 compute
//   dispatches reading/writing per-slot carry & verify stash buffers directly!
// ============================================================================
#define DS41_NO_FIRST_TOUCH_KERNEL
#include "common.metal"

using namespace metal;

struct CompStashBatchedParams {
    uint32_t n_reqs;
    uint32_t dim; // 512
    uint32_t m_off[64];
    uint32_t lens[64];
    uint32_t has_carry[64];
    uint64_t carry_kv_addr[64];
    uint64_t carry_g_addr[64];
    uint64_t dst_kv_addr[64];
    uint64_t dst_g_addr[64];
};

[[max_total_threads_per_threadgroup(128)]]
kernel void ds41_comp_stash_batched_r8(
    device const float* comp_kv_f32 [[buffer(0)]],
    device const float* comp_g_f32  [[buffer(1)]],
    constant CompStashBatchedParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    const uint r = tgid.y;
    if (r >= p.n_reqs) return;
    const uint hc = p.has_carry[r];
    const uint mr = p.lens[r];
    const uint row = tgid.x;
    if (row >= hc + mr) return;

    device float4* d_kv = (device float4*)(p.dst_kv_addr[r] + (uint64_t)row * p.dim * 4ull);
    device float4* d_g  = (device float4*)(p.dst_g_addr[r]  + (uint64_t)row * p.dim * 4ull);
    if (hc != 0u && row == 0u) {
        const device float4* s_kv = (const device float4*)(p.carry_kv_addr[r]);
        const device float4* s_g  = (const device float4*)(p.carry_g_addr[r]);
        d_kv[tid] = s_kv[tid];
        d_g[tid]  = s_g[tid];
    } else {
        const uint src_row = p.m_off[r] + (row - hc);
        const device float4* s_kv = (const device float4*)(comp_kv_f32 + (size_t)src_row * p.dim);
        const device float4* s_g  = (const device float4*)(comp_g_f32  + (size_t)src_row * p.dim);
        d_kv[tid] = s_kv[tid];
        d_g[tid]  = s_g[tid];
    }
}

struct CompCarryBatchedParams {
    uint32_t n_reqs;
    uint32_t dim; // 512
    uint32_t src_row[64];
    uint32_t active[64];
    uint64_t carry_kv_addr[64];
    uint64_t carry_g_addr[64];
};

[[max_total_threads_per_threadgroup(128)]]
kernel void ds41_comp_carry_batched_r8(
    device const float* comp_kv_f32 [[buffer(0)]],
    device const float* comp_g_f32  [[buffer(1)]],
    constant CompCarryBatchedParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    const uint r = tgid;
    if (r >= p.n_reqs || p.active[r] == 0u) return;
    const uint sr = p.src_row[r];
    const device float4* s_kv = (const device float4*)(comp_kv_f32 + (size_t)sr * p.dim);
    const device float4* s_g  = (const device float4*)(comp_g_f32  + (size_t)sr * p.dim);
    device float4* d_kv = (device float4*)(p.carry_kv_addr[r]);
    device float4* d_g  = (device float4*)(p.carry_g_addr[r]);
    d_kv[tid] = s_kv[tid];
    d_g[tid]  = s_g[tid];
}
