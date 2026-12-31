// src/core/head2_bf16.cu - Certified Two-Plane Lossless 12.25 bpw BF16 Output Head implementation.
// Inspired by NimbleChonk core/kernels/gpu/head2.{h,cpp} (BSD-3-Clause, hamb1y / Straull).
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya

#include "maya/head2_bf16.cuh"
#include "maya/cuda_l2_hint.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace maya::head2 {

namespace {

inline size_t round16(size_t x) { return (x + 15u) & ~size_t(15); }

inline float bf16_u16_to_f32_host(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

__device__ __forceinline__ float bf16_u16_to_f32_dev(uint16_t b) {
    return __uint_as_float((uint32_t) b << 16);
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

template <bool X_IS_BF16>
__device__ __forceinline__ float load_x_val(const void* x_ptr, int col) {
    if constexpr (X_IS_BF16) {
        return bf16_u16_to_f32_dev(__ldg(static_cast<const uint16_t*>(x_ptr) + col));
    } else {
        return __ldg(static_cast<const float*>(x_ptr) + col);
    }
}

// Vectorized coalesced load of 16 contiguous elements of x starting at col0 (col0 % 16 == 0).
template <bool X_IS_BF16>
__device__ __forceinline__ void load_x16(const void* x_ptr, int col0, float xv[16]) {
    if constexpr (X_IS_BF16) {
        const uint4* xp = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(x_ptr) + col0);
        const uint4 v0 = __ldg(xp + 0);
        const uint4 v1 = __ldg(xp + 1);
        xv[0]  = bf16_u16_to_f32_dev((uint16_t) (v0.x & 0xFFFFu));
        xv[1]  = bf16_u16_to_f32_dev((uint16_t) (v0.x >> 16));
        xv[2]  = bf16_u16_to_f32_dev((uint16_t) (v0.y & 0xFFFFu));
        xv[3]  = bf16_u16_to_f32_dev((uint16_t) (v0.y >> 16));
        xv[4]  = bf16_u16_to_f32_dev((uint16_t) (v0.z & 0xFFFFu));
        xv[5]  = bf16_u16_to_f32_dev((uint16_t) (v0.z >> 16));
        xv[6]  = bf16_u16_to_f32_dev((uint16_t) (v0.w & 0xFFFFu));
        xv[7]  = bf16_u16_to_f32_dev((uint16_t) (v0.w >> 16));
        xv[8]  = bf16_u16_to_f32_dev((uint16_t) (v1.x & 0xFFFFu));
        xv[9]  = bf16_u16_to_f32_dev((uint16_t) (v1.x >> 16));
        xv[10] = bf16_u16_to_f32_dev((uint16_t) (v1.y & 0xFFFFu));
        xv[11] = bf16_u16_to_f32_dev((uint16_t) (v1.y >> 16));
        xv[12] = bf16_u16_to_f32_dev((uint16_t) (v1.z & 0xFFFFu));
        xv[13] = bf16_u16_to_f32_dev((uint16_t) (v1.z >> 16));
        xv[14] = bf16_u16_to_f32_dev((uint16_t) (v1.w & 0xFFFFu));
        xv[15] = bf16_u16_to_f32_dev((uint16_t) (v1.w >> 16));
    } else {
        const float4* xp = reinterpret_cast<const float4*>(static_cast<const float*>(x_ptr) + col0);
        const float4 v0 = __ldg(xp + 0);
        const float4 v1 = __ldg(xp + 1);
        const float4 v2 = __ldg(xp + 2);
        const float4 v3 = __ldg(xp + 3);
        xv[0]  = v0.x; xv[1]  = v0.y; xv[2]  = v0.z; xv[3]  = v0.w;
        xv[4]  = v1.x; xv[5]  = v1.y; xv[6]  = v1.z; xv[7]  = v1.w;
        xv[8]  = v2.x; xv[9]  = v2.y; xv[10] = v2.z; xv[11] = v2.w;
        xv[12] = v3.x; xv[13] = v3.y; xv[14] = v3.z; xv[15] = v3.w;
    }
}

// Branchless register-only 4-byte chunk accumulate for Plane H + Plane L exact dot.
__device__ __forceinline__ float exact_dot4_u32(uint32_t h4, uint32_t l2, uint32_t E,
                                                float x0, float x1, float x2, float x3, float acc) {
    {
        const uint32_t h = h4 & 0xFFu;
        const uint32_t d = h & 0x0Fu;
        const uint32_t bits = (d != 15u) ? (((h & 0x80u) << 8) | ((E - d) << 7) | (h & 0x70u) | (l2 & 0x0Fu)) : 0u;
        acc = fmaf(bf16_u16_to_f32_dev((uint16_t) bits), x0, acc);
    }
    {
        const uint32_t h = (h4 >> 8) & 0xFFu;
        const uint32_t d = h & 0x0Fu;
        const uint32_t bits = (d != 15u) ? (((h & 0x80u) << 8) | ((E - d) << 7) | (h & 0x70u) | ((l2 >> 4) & 0x0Fu)) : 0u;
        acc = fmaf(bf16_u16_to_f32_dev((uint16_t) bits), x1, acc);
    }
    {
        const uint32_t h = (h4 >> 16) & 0xFFu;
        const uint32_t d = h & 0x0Fu;
        const uint32_t bits = (d != 15u) ? (((h & 0x80u) << 8) | ((E - d) << 7) | (h & 0x70u) | ((l2 >> 8) & 0x0Fu)) : 0u;
        acc = fmaf(bf16_u16_to_f32_dev((uint16_t) bits), x2, acc);
    }
    {
        const uint32_t h = (h4 >> 24) & 0xFFu;
        const uint32_t d = h & 0x0Fu;
        const uint32_t bits = (d != 15u) ? (((h & 0x80u) << 8) | ((E - d) << 7) | (h & 0x70u) | ((l2 >> 12) & 0x0Fu)) : 0u;
        acc = fmaf(bf16_u16_to_f32_dev((uint16_t) bits), x3, acc);
    }
    return acc;
}

// Branchless register-only 4-byte chunk accumulate for Plane H coarse upper bound (a_acc + l_acc).
__device__ __forceinline__ void coarse_dot4_u32(uint32_t h4, uint32_t E,
                                                float x0, float x1, float x2, float x3,
                                                float ax0, float ax1, float ax2, float ax3,
                                                float& a_acc, float& l_acc) {
    {
        const uint32_t h = h4 & 0xFFu;
        const uint32_t d = h & 0x0Fu;
        const uint32_t ok = (d != 15u);
        const uint32_t e = E - d;
        const uint32_t bits = ok ? (((h & 0x80u) << 8) | (e << 7) | (h & 0x70u) | 0x08u) : 0u;
        const float eta = ok ? __uint_as_float((e - 4u) << 23) : 0.0f;
        a_acc = fmaf(bf16_u16_to_f32_dev((uint16_t) bits), x0, a_acc);
        l_acc = fmaf(eta, ax0, l_acc);
    }
    {
        const uint32_t h = (h4 >> 8) & 0xFFu;
        const uint32_t d = h & 0x0Fu;
        const uint32_t ok = (d != 15u);
        const uint32_t e = E - d;
        const uint32_t bits = ok ? (((h & 0x80u) << 8) | (e << 7) | (h & 0x70u) | 0x08u) : 0u;
        const float eta = ok ? __uint_as_float((e - 4u) << 23) : 0.0f;
        a_acc = fmaf(bf16_u16_to_f32_dev((uint16_t) bits), x1, a_acc);
        l_acc = fmaf(eta, ax1, l_acc);
    }
    {
        const uint32_t h = (h4 >> 16) & 0xFFu;
        const uint32_t d = h & 0x0Fu;
        const uint32_t ok = (d != 15u);
        const uint32_t e = E - d;
        const uint32_t bits = ok ? (((h & 0x80u) << 8) | (e << 7) | (h & 0x70u) | 0x08u) : 0u;
        const float eta = ok ? __uint_as_float((e - 4u) << 23) : 0.0f;
        a_acc = fmaf(bf16_u16_to_f32_dev((uint16_t) bits), x2, a_acc);
        l_acc = fmaf(eta, ax2, l_acc);
    }
    {
        const uint32_t h = (h4 >> 24) & 0xFFu;
        const uint32_t d = h & 0x0Fu;
        const uint32_t ok = (d != 15u);
        const uint32_t e = E - d;
        const uint32_t bits = ok ? (((h & 0x80u) << 8) | (e << 7) | (h & 0x70u) | 0x08u) : 0u;
        const float eta = ok ? __uint_as_float((e - 4u) << 23) : 0.0f;
        a_acc = fmaf(bf16_u16_to_f32_dev((uint16_t) bits), x3, a_acc);
        l_acc = fmaf(eta, ax3, l_acc);
    }
}

// Compute exact dot product for ONE row using 100% coalesced 512B/warp Plane H + 256B/warp Plane L + CSR exceptions.
template <bool X_IS_BF16>
__device__ __forceinline__ float exact_row_dot_warp(
    const uint8_t* __restrict__ H,
    const uint8_t* __restrict__ L,
    const uint32_t* __restrict__ rowptr,
    const uint32_t* __restrict__ ent,
    const void* __restrict__ x_row,
    int row, int cols, size_t hb, size_t lb, int lane, uint64_t l2pol) {

    const int n_chunks16 = cols >> 4;  // 2 contiguous 16-element chunks per 32-element block
    const uint8_t* h_row = H + (size_t) row * hb;
    const uint8_t* h_exp = h_row + cols;
    const uint8_t* l_row = L + (size_t) row * lb;
    const uint4* h_u4 = reinterpret_cast<const uint4*>(h_row);
    const uint2* l_u2 = reinterpret_cast<const uint2*>(l_row);

    float acc = 0.0f;
    for (int ch = lane; ch < n_chunks16; ch += 32) {
        const uint32_t E = (uint32_t) maya::cuda_hint::ld_evict_first_u8(h_exp + (ch >> 1), l2pol);
        const uint4 hv = maya::cuda_hint::ld_evict_first_u4(h_u4 + ch, l2pol);
        const uint2 lv = maya::cuda_hint::ld_evict_first_u2(l_u2 + ch, l2pol);
        float xv[16];
        load_x16<X_IS_BF16>(x_row, ch << 4, xv);
        acc = exact_dot4_u32(hv.x, lv.x & 0xFFFFu, E, xv[0],  xv[1],  xv[2],  xv[3],  acc);
        acc = exact_dot4_u32(hv.y, lv.x >> 16,     E, xv[4],  xv[5],  xv[6],  xv[7],  acc);
        acc = exact_dot4_u32(hv.z, lv.y & 0xFFFFu, E, xv[8],  xv[9],  xv[10], xv[11], acc);
        acc = exact_dot4_u32(hv.w, lv.y >> 16,     E, xv[12], xv[13], xv[14], xv[15], acc);
    }
    const uint32_t e0 = rowptr[row];
    const uint32_t e1 = rowptr[row + 1];
    for (uint32_t k = e0 + (uint32_t) lane; k < e1; k += 32u) {
        const uint32_t entry = ent[k];
        const int col = (int) (entry >> 16);
        const uint16_t bits = (uint16_t) (entry & 0xFFFFu);
        acc = fmaf(bf16_u16_to_f32_dev(bits), load_x_val<X_IS_BF16>(x_row, col), acc);
    }
    return warp_sum(acc);
}

// Exact full pass kernel: 4 warps/block, 2 rows/warp = 8 rows/block (amortizes x loads 2x, 100% coalesced H+L!).
template <bool X_IS_BF16>
__global__ void __launch_bounds__(128, 4) k_head2_full(
    const uint8_t* __restrict__ H,
    const uint8_t* __restrict__ L,
    const uint32_t* __restrict__ rowptr,
    const uint32_t* __restrict__ ent,
    const void* __restrict__ x_all,
    float* __restrict__ out_logits,
    int rows, int cols, size_t hb, size_t lb, int out_stride, int M) {

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = ((int) blockIdx.x * 4 + wid) * 2;
    const int m = (int) blockIdx.y;
    if (r0 >= rows || m >= M) return;

    const bool has1 = (r0 + 1 < rows);
    const uint64_t l2pol = maya::cuda_hint::l2_evict_first_policy();
    const size_t x_elem_bytes = X_IS_BF16 ? 2u : 4u;
    const void* x_row = static_cast<const uint8_t*>(x_all) + (size_t) m * (size_t) cols * x_elem_bytes;

    const int n_chunks16 = cols >> 4;
    const uint8_t* h0 = H + (size_t) r0 * hb;
    const uint8_t* e0p = h0 + cols;
    const uint8_t* l0 = L + (size_t) r0 * lb;
    const uint8_t* h1 = has1 ? (h0 + hb) : h0;
    const uint8_t* e1p = has1 ? (h1 + cols) : e0p;
    const uint8_t* l1 = has1 ? (l0 + lb) : l0;

    const uint4* h0_u4 = reinterpret_cast<const uint4*>(h0);
    const uint2* l0_u2 = reinterpret_cast<const uint2*>(l0);
    const uint4* h1_u4 = reinterpret_cast<const uint4*>(h1);
    const uint2* l1_u2 = reinterpret_cast<const uint2*>(l1);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int ch = lane; ch < n_chunks16; ch += 32) {
        float xv[16];
        load_x16<X_IS_BF16>(x_row, ch << 4, xv);
        {
            const uint32_t E = (uint32_t) maya::cuda_hint::ld_evict_first_u8(e0p + (ch >> 1), l2pol);
            const uint4 hv = maya::cuda_hint::ld_evict_first_u4(h0_u4 + ch, l2pol);
            const uint2 lv = maya::cuda_hint::ld_evict_first_u2(l0_u2 + ch, l2pol);
            acc0 = exact_dot4_u32(hv.x, lv.x & 0xFFFFu, E, xv[0],  xv[1],  xv[2],  xv[3],  acc0);
            acc0 = exact_dot4_u32(hv.y, lv.x >> 16,     E, xv[4],  xv[5],  xv[6],  xv[7],  acc0);
            acc0 = exact_dot4_u32(hv.z, lv.y & 0xFFFFu, E, xv[8],  xv[9],  xv[10], xv[11], acc0);
            acc0 = exact_dot4_u32(hv.w, lv.y >> 16,     E, xv[12], xv[13], xv[14], xv[15], acc0);
        }
        if (has1) {
            const uint32_t E = (uint32_t) maya::cuda_hint::ld_evict_first_u8(e1p + (ch >> 1), l2pol);
            const uint4 hv = maya::cuda_hint::ld_evict_first_u4(h1_u4 + ch, l2pol);
            const uint2 lv = maya::cuda_hint::ld_evict_first_u2(l1_u2 + ch, l2pol);
            acc1 = exact_dot4_u32(hv.x, lv.x & 0xFFFFu, E, xv[0],  xv[1],  xv[2],  xv[3],  acc1);
            acc1 = exact_dot4_u32(hv.y, lv.x >> 16,     E, xv[4],  xv[5],  xv[6],  xv[7],  acc1);
            acc1 = exact_dot4_u32(hv.z, lv.y & 0xFFFFu, E, xv[8],  xv[9],  xv[10], xv[11], acc1);
            acc1 = exact_dot4_u32(hv.w, lv.y >> 16,     E, xv[12], xv[13], xv[14], xv[15], acc1);
        }
    }
    const uint32_t ex0 = rowptr[r0], ex1 = rowptr[r0 + 1];
    for (uint32_t k = ex0 + (uint32_t) lane; k < ex1; k += 32u) {
        const uint32_t entry = ent[k];
        acc0 = fmaf(bf16_u16_to_f32_dev((uint16_t) (entry & 0xFFFFu)), load_x_val<X_IS_BF16>(x_row, (int) (entry >> 16)), acc0);
    }
    if (has1) {
        const uint32_t fx0 = rowptr[r0 + 1], fx1 = rowptr[r0 + 2];
        for (uint32_t k = fx0 + (uint32_t) lane; k < fx1; k += 32u) {
            const uint32_t entry = ent[k];
            acc1 = fmaf(bf16_u16_to_f32_dev((uint16_t) (entry & 0xFFFFu)), load_x_val<X_IS_BF16>(x_row, (int) (entry >> 16)), acc1);
        }
    }
    const float s0 = warp_sum(acc0);
    const float s1 = has1 ? warp_sum(acc1) : 0.0f;
    if (lane == 0) {
        out_logits[(size_t) m * (size_t) out_stride + (size_t) r0] = s0;
        if (has1) out_logits[(size_t) m * (size_t) out_stride + (size_t) (r0 + 1)] = s1;
    }
}

// Decode 4 Plane-H + Plane-L weights into FP32 registers (plain __device__ helper for MSVC/NVCC portability).
__device__ __forceinline__ void decode_hl4_u32(uint32_t h4, uint32_t l2, uint32_t E, float* dst) {
    {
        const uint32_t h = h4 & 0xFFu, d = h & 0x0Fu;
        const uint32_t bits = (d != 15u) ? (((h & 0x80u) << 8) | ((E - d) << 7) | (h & 0x70u) | (l2 & 0x0Fu)) : 0u;
        dst[0] = bf16_u16_to_f32_dev((uint16_t) bits);
    }
    {
        const uint32_t h = (h4 >> 8) & 0xFFu, d = h & 0x0Fu;
        const uint32_t bits = (d != 15u) ? (((h & 0x80u) << 8) | ((E - d) << 7) | (h & 0x70u) | ((l2 >> 4) & 0x0Fu)) : 0u;
        dst[1] = bf16_u16_to_f32_dev((uint16_t) bits);
    }
    {
        const uint32_t h = (h4 >> 16) & 0xFFu, d = h & 0x0Fu;
        const uint32_t bits = (d != 15u) ? (((h & 0x80u) << 8) | ((E - d) << 7) | (h & 0x70u) | ((l2 >> 8) & 0x0Fu)) : 0u;
        dst[2] = bf16_u16_to_f32_dev((uint16_t) bits);
    }
    {
        const uint32_t h = (h4 >> 24) & 0xFFu, d = h & 0x0Fu;
        const uint32_t bits = (d != 15u) ? (((h & 0x80u) << 8) | ((E - d) << 7) | (h & 0x70u) | ((l2 >> 12) & 0x0Fu)) : 0u;
        dst[3] = bf16_u16_to_f32_dev((uint16_t) bits);
    }
}

// Batched exact full pass kernel for 2 <= M <= 16 (DFlash2 / DSpark / Suffix verify):
// Reads Plane H + Plane L + CSR ONCE per row and dots against all M activation vectors!
template <bool X_IS_BF16, int MAX_M>
__global__ void __launch_bounds__(128, 4) k_head2_full_batched(
    const uint8_t* __restrict__ H,
    const uint8_t* __restrict__ L,
    const uint32_t* __restrict__ rowptr,
    const uint32_t* __restrict__ ent,
    const void* __restrict__ x_all,
    float* __restrict__ out_logits,
    int rows, int cols, size_t hb, size_t lb, int out_stride, int M) {

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (int) blockIdx.x * 4 + wid;
    if (row >= rows) return;

    const uint64_t l2pol = maya::cuda_hint::l2_evict_first_policy();
    const int n_chunks16 = cols >> 4;
    const uint8_t* h_row = H + (size_t) row * hb;
    const uint8_t* h_exp = h_row + cols;
    const uint8_t* l_row = L + (size_t) row * lb;
    const uint4* h_u4 = reinterpret_cast<const uint4*>(h_row);
    const uint2* l_u2 = reinterpret_cast<const uint2*>(l_row);
    const size_t x_row_bytes = (size_t) cols * (X_IS_BF16 ? 2u : 4u);

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int ch = lane; ch < n_chunks16; ch += 32) {
        const uint32_t E = (uint32_t) maya::cuda_hint::ld_evict_first_u8(h_exp + (ch >> 1), l2pol);
        const uint4 hv = maya::cuda_hint::ld_evict_first_u4(h_u4 + ch, l2pol);
        const uint2 lv = maya::cuda_hint::ld_evict_first_u2(l_u2 + ch, l2pol);
        // Decode 16 weights ONCE into registers, reuse across all M tokens
        float wf[16];
        decode_hl4_u32(hv.x, lv.x & 0xFFFFu, E, wf + 0);
        decode_hl4_u32(hv.y, lv.x >> 16,     E, wf + 4);
        decode_hl4_u32(hv.z, lv.y & 0xFFFFu, E, wf + 8);
        decode_hl4_u32(hv.w, lv.y >> 16,     E, wf + 12);

        const int col0 = ch << 4;
        for (int m = 0; m < M; ++m) {
            const void* xr = static_cast<const uint8_t*>(x_all) + (size_t) m * x_row_bytes;
            float xv[16];
            load_x16<X_IS_BF16>(xr, col0, xv);
            float a = acc[m];
#pragma unroll
            for (int i = 0; i < 16; ++i) a = fmaf(wf[i], xv[i], a);
            acc[m] = a;
        }
    }
    const uint32_t e0 = rowptr[row];
    const uint32_t e1 = rowptr[row + 1];
    for (uint32_t k = e0 + (uint32_t) lane; k < e1; k += 32u) {
        const uint32_t entry = ent[k];
        const int col = (int) (entry >> 16);
        const float w = bf16_u16_to_f32_dev((uint16_t) (entry & 0xFFFFu));
        for (int m = 0; m < M; ++m) {
            const void* xr = static_cast<const uint8_t*>(x_all) + (size_t) m * x_row_bytes;
            acc[m] = fmaf(w, load_x_val<X_IS_BF16>(xr, col), acc[m]);
        }
    }
    for (int m = 0; m < M; ++m) {
        const float s = warp_sum(acc[m]);
        if (lane == 0) out_logits[(size_t) m * (size_t) out_stride + (size_t) row] = s;
    }
}

// Pass 1 (Coarse UB): reads ONLY Plane H (8.25 bpw, 100% coalesced 512B/warp L2::evict_first, 2 rows/warp reusing x!),
// computes rigorous upper bound U[row] >= exact_r, and tracks per-block argmax U in d_part[blockIdx.x].
template <bool X_IS_BF16>
__global__ void __launch_bounds__(128, 4) k_head2_coarse_ub(
    const uint8_t* __restrict__ H,
    const uint32_t* __restrict__ rowptr,
    const uint32_t* __restrict__ ent,
    const void* __restrict__ x_row,
    float* __restrict__ U_out,
    uint64_t* __restrict__ part_out,
    int rows, int cols, size_t hb) {

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = ((int) blockIdx.x * 4 + wid) * 2;

    __shared__ uint64_t s_best[4];
    uint64_t my_key = 0ull;

    if (r0 < rows) {
        const bool has1 = (r0 + 1 < rows);
        const uint64_t l2pol = maya::cuda_hint::l2_evict_first_policy();
        const int n_chunks16 = cols >> 4;
        const uint8_t* h0 = H + (size_t) r0 * hb;
        const uint8_t* e0p = h0 + cols;
        const uint8_t* h1 = has1 ? (h0 + hb) : h0;
        const uint8_t* e1p = has1 ? (h1 + cols) : e0p;
        const uint4* h0_u4 = reinterpret_cast<const uint4*>(h0);
        const uint4* h1_u4 = reinterpret_cast<const uint4*>(h1);

        float a0 = 0.0f, l0 = 0.0f, x0 = 0.0f;
        float a1 = 0.0f, l1 = 0.0f, x1 = 0.0f;

        for (int ch = lane; ch < n_chunks16; ch += 32) {
            float xv[16], axv[16];
            load_x16<X_IS_BF16>(x_row, ch << 4, xv);
#pragma unroll
            for (int i = 0; i < 16; ++i) axv[i] = fabsf(xv[i]);
            {
                const uint32_t E = (uint32_t) maya::cuda_hint::ld_evict_first_u8(e0p + (ch >> 1), l2pol);
                const uint4 hv = maya::cuda_hint::ld_evict_first_u4(h0_u4 + ch, l2pol);
                coarse_dot4_u32(hv.x, E, xv[0],  xv[1],  xv[2],  xv[3],  axv[0],  axv[1],  axv[2],  axv[3],  a0, l0);
                coarse_dot4_u32(hv.y, E, xv[4],  xv[5],  xv[6],  xv[7],  axv[4],  axv[5],  axv[6],  axv[7],  a0, l0);
                coarse_dot4_u32(hv.z, E, xv[8],  xv[9],  xv[10], xv[11], axv[8],  axv[9],  axv[10], axv[11], a0, l0);
                coarse_dot4_u32(hv.w, E, xv[12], xv[13], xv[14], xv[15], axv[12], axv[13], axv[14], axv[15], a0, l0);
            }
            if (has1) {
                const uint32_t E = (uint32_t) maya::cuda_hint::ld_evict_first_u8(e1p + (ch >> 1), l2pol);
                const uint4 hv = maya::cuda_hint::ld_evict_first_u4(h1_u4 + ch, l2pol);
                coarse_dot4_u32(hv.x, E, xv[0],  xv[1],  xv[2],  xv[3],  axv[0],  axv[1],  axv[2],  axv[3],  a1, l1);
                coarse_dot4_u32(hv.y, E, xv[4],  xv[5],  xv[6],  xv[7],  axv[4],  axv[5],  axv[6],  axv[7],  a1, l1);
                coarse_dot4_u32(hv.z, E, xv[8],  xv[9],  xv[10], xv[11], axv[8],  axv[9],  axv[10], axv[11], a1, l1);
                coarse_dot4_u32(hv.w, E, xv[12], xv[13], xv[14], xv[15], axv[12], axv[13], axv[14], axv[15], a1, l1);
            }
        }
        const uint32_t ex0 = rowptr[r0], ex1 = rowptr[r0 + 1];
        for (uint32_t k = ex0 + (uint32_t) lane; k < ex1; k += 32u) {
            const uint32_t entry = ent[k];
            const float w = bf16_u16_to_f32_dev((uint16_t) (entry & 0xFFFFu));
            const float xv = load_x_val<X_IS_BF16>(x_row, (int) (entry >> 16));
            a0 = fmaf(w, xv, a0);
            x0 = fmaf(fabsf(w), fabsf(xv), x0);
        }
        if (has1) {
            const uint32_t fx0 = rowptr[r0 + 1], fx1 = rowptr[r0 + 2];
            for (uint32_t k = fx0 + (uint32_t) lane; k < fx1; k += 32u) {
                const uint32_t entry = ent[k];
                const float w = bf16_u16_to_f32_dev((uint16_t) (entry & 0xFFFFu));
                const float xv = load_x_val<X_IS_BF16>(x_row, (int) (entry >> 16));
                a1 = fmaf(w, xv, a1);
                x1 = fmaf(fabsf(w), fabsf(xv), x1);
            }
        }
        const float ra0 = warp_sum(a0), rl0 = warp_sum(l0), rx0 = warp_sum(x0);
        const float ra1 = has1 ? warp_sum(a1) : 0.0f;
        const float rl1 = has1 ? warp_sum(l1) : 0.0f;
        const float rx1 = has1 ? warp_sum(x1) : 0.0f;
        if (lane == 0) {
            float B0 = __fmaf_ru(rl0, 1.0005f, __fmaf_ru(rx0, 1e-4f, 1e-4f));
            float U0 = __fadd_ru(ra0, B0);
            if (!isfinite(U0)) U0 = 1e38f;
            U_out[r0] = U0;
            my_key = ((uint64_t) float_to_ordered_u32(U0) << 32) | (uint64_t) (~(uint32_t) r0);
            if (has1) {
                float B1 = __fmaf_ru(rl1, 1.0005f, __fmaf_ru(rx1, 1e-4f, 1e-4f));
                float U1 = __fadd_ru(ra1, B1);
                if (!isfinite(U1)) U1 = 1e38f;
                U_out[r0 + 1] = U1;
                uint64_t k1 = ((uint64_t) float_to_ordered_u32(U1) << 32) | (uint64_t) (~(uint32_t) (r0 + 1));
                if (k1 > my_key) my_key = k1;
            }
        }
    }
    if (lane == 0) s_best[wid] = my_key;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint64_t b = s_best[0];
        if (s_best[1] > b) b = s_best[1];
        if (s_best[2] > b) b = s_best[2];
        if (s_best[3] > b) b = s_best[3];
        part_out[blockIdx.x] = b;
    }
}

// Pass 2: reduce d_part -> star_row, compute exact e* for star_row, and reset candidate counter.
template <bool X_IS_BF16>
__global__ void k_head2_star_exact(
    const uint8_t* __restrict__ H,
    const uint8_t* __restrict__ L,
    const uint32_t* __restrict__ rowptr,
    const uint32_t* __restrict__ ent,
    const void* __restrict__ x_row,
    const uint64_t* __restrict__ part,
    uint32_t* __restrict__ meta,
    int n_part, int cols, size_t hb, size_t lb) {

    const int lane = threadIdx.x & 31;
    uint64_t best = 0ull;
    for (int i = lane; i < n_part; i += 32) {
        uint64_t v = part[i];
        if (v > best) best = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        uint64_t o = __shfl_xor_sync(0xFFFFFFFFu, best, off);
        if (o > best) best = o;
    }
    const int star_row = (int) (~(uint32_t) (best & 0xFFFFFFFFull));
    const uint64_t l2pol = maya::cuda_hint::l2_evict_first_policy();
    const float e_star = exact_row_dot_warp<X_IS_BF16>(H, L, rowptr, ent, x_row, star_row, cols, hb, lb, lane, l2pol);
    if (lane == 0) {
        meta[0] = (uint32_t) star_row;
        meta[1] = __float_as_uint(e_star);
        meta[2] = 0u;  // cand_count
        meta[3] = isfinite(e_star) ? 0u : 1u;
    }
}

// Pass 3: filter rows where U[r] >= e* - eps into cand_ids.
__global__ void k_head2_filter(
    const float* __restrict__ U,
    uint32_t* __restrict__ meta,
    uint32_t* __restrict__ cand_ids,
    int rows, int cap_cands) {

    if (meta[3] != 0u) return;
    const float e_star = __uint_as_float(meta[1]);
    const float thresh = e_star - 1e-4f * (1.0f + fabsf(e_star));
    const int row = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    if (U[row] >= thresh) {
        const uint32_t idx = atomicAdd(&meta[2], 1u);
        if ((int) idx < cap_cands) {
            cand_ids[idx] = (uint32_t) row;
        } else {
            atomicMax(&meta[3], 2u);  // overflow -> fallback
        }
    }
}

// Pass 4: exact H+L+CSR rescore ONLY the collected candidate rows (1 warp per candidate!).
template <bool X_IS_BF16>
__global__ void k_head2_rescore_argmax(
    const uint8_t* __restrict__ H,
    const uint8_t* __restrict__ L,
    const uint32_t* __restrict__ rowptr,
    const uint32_t* __restrict__ ent,
    const void* __restrict__ x_row,
    const uint32_t* __restrict__ cand_ids,
    float* __restrict__ cand_vals,
    uint32_t* __restrict__ meta,
    int cols, size_t hb, size_t lb, int cap_cands) {

    if (meta[3] != 0u) return;
    const int n_cand = min((int) meta[2], cap_cands);
    const int wid = ((int) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= n_cand) return;
    const int row = (int) cand_ids[wid];
    const uint64_t l2pol = maya::cuda_hint::l2_evict_first_policy();
    const float s = exact_row_dot_warp<X_IS_BF16>(H, L, rowptr, ent, x_row, row, cols, hb, lb, lane, l2pol);
    if (lane == 0) cand_vals[wid] = s;
}

// Pass 5: pick exact argmax among rescored candidates (or run full fallback if status != 0).
template <bool X_IS_BF16>
__global__ void k_head2_finalize_argmax(
    const uint8_t* __restrict__ H,
    const uint8_t* __restrict__ L,
    const uint32_t* __restrict__ rowptr,
    const uint32_t* __restrict__ ent,
    const void* __restrict__ x_row,
    const uint32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_vals,
    const uint32_t* __restrict__ meta,
    int32_t* __restrict__ out_id,
    float* __restrict__ out_val,
    int rows, int cols, size_t hb, size_t lb, int cap_cands) {

    const int lane = threadIdx.x & 31;
    if (meta[3] == 0u && meta[2] > 0u) {
        const int n_cand = min((int) meta[2], cap_cands);
        float best_v = -1e38f;
        int best_r = (int) meta[0];
        for (int i = lane; i < n_cand; i += 32) {
            const float v = cand_vals[i];
            const int r = (int) cand_ids[i];
            if (v > best_v || (v == best_v && r < best_r)) {
                best_v = v;
                best_r = r;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int orow = __shfl_xor_sync(0xFFFFFFFFu, best_r, off);
            if (ov > best_v || (ov == best_v && orow < best_r)) {
                best_v = ov;
                best_r = orow;
            }
        }
        if (lane == 0) {
            if (out_id) *out_id = best_r;
            if (out_val) *out_val = best_v;
        }
        return;
    }
    // Safe fallback if overflow/NaN: exact full scan across all rows
    const uint64_t l2pol = maya::cuda_hint::l2_evict_first_policy();
    float best_v = -1e38f;
    int best_r = 0;
    for (int r = 0; r < rows; ++r) {
        const float v = exact_row_dot_warp<X_IS_BF16>(H, L, rowptr, ent, x_row, r, cols, hb, lb, lane, l2pol);
        if (lane == 0 && (v > best_v || (v == best_v && r < best_r))) {
            best_v = v;
            best_r = r;
        }
    }
    if (lane == 0) {
        if (out_id) *out_id = best_r;
        if (out_val) *out_val = best_v;
    }
}

}  // namespace

bool pack_bf16_host(const uint16_t* bf16_weights, int rows, int cols, Head2HostPack& out, std::string* err) {
    if (!bf16_weights || rows <= 0 || cols <= 0 || (cols % 32) != 0 || cols > 32768) {
        if (err) *err = "head2: invalid dimensions (cols must be positive multiple of 32 <= 32768)";
        return false;
    }
    const int n_blk = cols >> 5;
    out.rows = rows;
    out.cols = cols;
    out.hb = round16((size_t) cols + (size_t) n_blk);
    out.lb = round16((size_t) (cols >> 1));
    out.H.assign((size_t) rows * out.hb, 0u);
    out.L.assign((size_t) rows * out.lb, 0u);
    out.rowptr.assign((size_t) rows + 1, 0u);
    out.ent.clear();
    out.max_exc = 0;

    for (int r = 0; r < rows; ++r) {
        const uint16_t* src = bf16_weights + (size_t) r * (size_t) cols;
        uint8_t* h_row = out.H.data() + (size_t) r * out.hb;
        uint8_t* h_exp = h_row + cols;
        uint8_t* l_row = out.L.data() + (size_t) r * out.lb;
        out.rowptr[(size_t) r] = (uint32_t) out.ent.size();
        int row_exc = 0;

        for (int blk = 0; blk < n_blk; ++blk) {
            const int c0 = blk << 5;
            uint32_t E = 0;
            for (int i = 0; i < 32; ++i) {
                const uint16_t b = src[c0 + i];
                const uint32_t e = (b >> 7) & 0xFFu;
                if (e == 0xFFu) {
                    if (err) *err = "head2: non-finite BF16 weight detected";
                    return false;
                }
                if ((b & 0x7FFFu) != 0 && e > E) E = e;
            }
            h_exp[blk] = (uint8_t) E;
            for (int i = 0; i < 32; ++i) {
                const uint16_t b = src[c0 + i];
                if ((b & 0x7FFFu) == 0) {
                    h_row[c0 + i] = 0x0Fu;  // exact zero: sentinel without CSR entry
                    continue;
                }
                const uint32_t sgn = (b >> 15) & 1u;
                const uint32_t e = (b >> 7) & 0xFFu;
                const uint32_t m = b & 0x7Fu;
                if (e >= 5u && E >= e && (E - e) <= 14u) {
                    const uint32_t delta = E - e;
                    h_row[c0 + i] = (uint8_t) ((sgn << 7) | (m & 0x70u) | delta);
                    const int bi = (c0 + i) >> 1;
                    if ((i & 1) == 0) l_row[bi] = (uint8_t) ((l_row[bi] & 0xF0u) | (m & 0x0Fu));
                    else l_row[bi] = (uint8_t) ((l_row[bi] & 0x0Fu) | ((m & 0x0Fu) << 4));
                } else {
                    h_row[c0 + i] = 0x0Fu;
                    out.ent.push_back(((uint32_t) (c0 + i) << 16) | (uint32_t) b);
                    ++row_exc;
                }
            }
        }
        if (row_exc > out.max_exc) out.max_exc = row_exc;
    }
    out.rowptr[(size_t) rows] = (uint32_t) out.ent.size();
    out.n_exc = out.ent.size();
    return true;
}

void unpack_bf16_host(const Head2HostPack& pack, uint16_t* out_bf16) {
    const int n_blk = pack.cols >> 5;
    std::memset(out_bf16, 0, (size_t) pack.rows * (size_t) pack.cols * sizeof(uint16_t));
    for (int r = 0; r < pack.rows; ++r) {
        const uint8_t* h_row = pack.H.data() + (size_t) r * pack.hb;
        const uint8_t* h_exp = h_row + pack.cols;
        const uint8_t* l_row = pack.L.data() + (size_t) r * pack.lb;
        uint16_t* dst = out_bf16 + (size_t) r * (size_t) pack.cols;
        for (int blk = 0; blk < n_blk; ++blk) {
            const uint32_t E = h_exp[blk];
            const int c0 = blk << 5;
            for (int i = 0; i < 32; ++i) {
                const uint8_t h = h_row[c0 + i];
                const uint32_t d = h & 0x0Fu;
                if (d == 15u) continue;
                const uint8_t lbyte = l_row[(c0 + i) >> 1];
                const uint32_t m_lo = (i & 1) ? ((uint32_t) lbyte >> 4) : ((uint32_t) lbyte & 0x0Fu);
                dst[c0 + i] = (uint16_t) ((((uint32_t) (h & 0x80u)) << 8) | ((E - d) << 7) | ((uint32_t) (h & 0x70u)) | m_lo);
            }
        }
        for (uint32_t k = pack.rowptr[(size_t) r]; k < pack.rowptr[(size_t) r + 1]; ++k) {
            const uint32_t entry = pack.ent[k];
            dst[entry >> 16] = (uint16_t) (entry & 0xFFFFu);
        }
    }
}

static float cpu_exact_row(const Head2HostPack& pack, int r, const float* x) {
    const int n_blk = pack.cols >> 5;
    const uint8_t* h_row = pack.H.data() + (size_t) r * pack.hb;
    const uint8_t* h_exp = h_row + pack.cols;
    const uint8_t* l_row = pack.L.data() + (size_t) r * pack.lb;
    double acc = 0.0;
    for (int blk = 0; blk < n_blk; ++blk) {
        const uint32_t E = h_exp[blk];
        const int c0 = blk << 5;
        for (int i = 0; i < 32; ++i) {
            const uint8_t h = h_row[c0 + i];
            const uint32_t d = h & 0x0Fu;
            if (d == 15u) continue;
            const uint8_t lbyte = l_row[(c0 + i) >> 1];
            const uint32_t m_lo = (i & 1) ? ((uint32_t) lbyte >> 4) : ((uint32_t) lbyte & 0x0Fu);
            const uint16_t bits = (uint16_t) ((((uint32_t) (h & 0x80u)) << 8) | ((E - d) << 7) | ((uint32_t) (h & 0x70u)) | m_lo);
            acc += (double) bf16_u16_to_f32_host(bits) * (double) x[c0 + i];
        }
    }
    for (uint32_t k = pack.rowptr[(size_t) r]; k < pack.rowptr[(size_t) r + 1]; ++k) {
        const uint32_t entry = pack.ent[k];
        acc += (double) bf16_u16_to_f32_host((uint16_t) (entry & 0xFFFFu)) * (double) x[entry >> 16];
    }
    return (float) acc;
}

void cpu_full_dot_f32(const Head2HostPack& pack, const float* x, float* out_logits) {
    for (int r = 0; r < pack.rows; ++r) out_logits[r] = cpu_exact_row(pack, r, x);
}

bool cpu_select_argmax(const Head2HostPack& pack, const float* x, int& out_row, float& out_val, int* out_rescored) {
    const int n_blk = pack.cols >> 5;
    std::vector<float> U((size_t) pack.rows);
    int star = 0;
    float star_u = -1e38f;
    for (int r = 0; r < pack.rows; ++r) {
        const uint8_t* h_row = pack.H.data() + (size_t) r * pack.hb;
        const uint8_t* h_exp = h_row + pack.cols;
        double a = 0.0, l = 0.0, xe = 0.0;
        for (int blk = 0; blk < n_blk; ++blk) {
            const uint32_t E = h_exp[blk];
            const int c0 = blk << 5;
            for (int i = 0; i < 32; ++i) {
                const uint8_t h = h_row[c0 + i];
                const uint32_t d = h & 0x0Fu;
                if (d == 15u) continue;
                const uint32_t e = E - d;
                const uint16_t bits = (uint16_t) ((((uint32_t) (h & 0x80u)) << 8) | (e << 7) | ((uint32_t) (h & 0x70u)) | 0x08u);
                const uint32_t eta_u = (e - 4u) << 23;
                float eta = 0.0f;
                std::memcpy(&eta, &eta_u, sizeof(eta));
                const double xv = (double) x[c0 + i];
                a += (double) bf16_u16_to_f32_host(bits) * xv;
                l += (double) eta * std::fabs(xv);
            }
        }
        for (uint32_t k = pack.rowptr[(size_t) r]; k < pack.rowptr[(size_t) r + 1]; ++k) {
            const uint32_t entry = pack.ent[k];
            const double w = (double) bf16_u16_to_f32_host((uint16_t) (entry & 0xFFFFu));
            const double xv = (double) x[entry >> 16];
            a += w * xv;
            xe += std::fabs(w * xv);
        }
        const float u = (float) (a + l * 1.0005 + xe * 1e-4 + 1e-4);
        U[(size_t) r] = u;
        if (u > star_u) {
            star_u = u;
            star = r;
        }
    }
    const float e_star = cpu_exact_row(pack, star, x);
    const float thresh = e_star - 1e-4f * (1.0f + std::fabs(e_star));
    int best_r = star;
    float best_v = e_star;
    int rescored = 0;
    for (int r = 0; r < pack.rows; ++r) {
        if (U[(size_t) r] >= thresh) {
            ++rescored;
            const float v = (r == star) ? e_star : cpu_exact_row(pack, r, x);
            if (v > best_v || (v == best_v && r < best_r)) {
                best_v = v;
                best_r = r;
            }
        }
    }
    out_row = best_r;
    out_val = best_v;
    if (out_rescored) *out_rescored = rescored;
    return true;
}

bool upload_device(const Head2HostPack& pack, int dev_id, Head2DeviceMat& dst, std::string* err) {
    release_device(dst);
    if (cudaSetDevice(dev_id) != cudaSuccess) {
        if (err) *err = "head2: cudaSetDevice failed";
        return false;
    }
    dst.dev_id = dev_id;
    dst.rows = pack.rows;
    dst.cols = pack.cols;
    dst.hb = pack.hb;
    dst.lb = pack.lb;
    dst.n_exc = pack.n_exc;
    dst.max_exc = pack.max_exc;
    dst.n_part = (pack.rows + 7) / 8;
    dst.cap_cands = 4096;

    const size_t h_bytes = pack.H.size();
    const size_t l_bytes = pack.L.size();
    const size_t rp_bytes = pack.rowptr.size() * sizeof(uint32_t);
    const size_t ent_bytes = std::max<size_t>(16u, pack.ent.size() * sizeof(uint32_t));
    const size_t u_bytes = (size_t) pack.rows * sizeof(float);
    const size_t part_bytes = (size_t) dst.n_part * sizeof(uint64_t);
    const size_t cand_bytes = (size_t) dst.cap_cands * sizeof(uint32_t);

    auto ok = [&](cudaError_t e) { return e == cudaSuccess; };
    bool good = ok(cudaMalloc(&dst.d_H, h_bytes)) && ok(cudaMalloc(&dst.d_L, l_bytes)) &&
                ok(cudaMalloc(&dst.d_rowptr, rp_bytes)) && ok(cudaMalloc(&dst.d_ent, ent_bytes)) &&
                ok(cudaMalloc(&dst.d_U, u_bytes)) && ok(cudaMalloc(&dst.d_part, part_bytes)) &&
                ok(cudaMalloc(&dst.d_cand_ids, cand_bytes)) && ok(cudaMalloc(&dst.d_cand_vals, cand_bytes)) &&
                ok(cudaMalloc(&dst.d_meta, 8 * sizeof(uint32_t)));
    if (good) {
        good = ok(cudaMemcpy(dst.d_H, pack.H.data(), h_bytes, cudaMemcpyHostToDevice)) &&
               ok(cudaMemcpy(dst.d_L, pack.L.data(), l_bytes, cudaMemcpyHostToDevice)) &&
               ok(cudaMemcpy(dst.d_rowptr, pack.rowptr.data(), rp_bytes, cudaMemcpyHostToDevice)) &&
               (pack.ent.empty() || ok(cudaMemcpy(dst.d_ent, pack.ent.data(), pack.ent.size() * sizeof(uint32_t), cudaMemcpyHostToDevice)));
    }
    if (!good) {
        release_device(dst);
        if (err) *err = "head2: CUDA allocation or upload failed";
        return false;
    }
    dst.vram_bytes = h_bytes + l_bytes + rp_bytes + ent_bytes + u_bytes + part_bytes + 2 * cand_bytes + 32;
    return true;
}

bool upload_bf16_device(const uint16_t* host_bf16, int rows, int cols, int dev_id, Head2DeviceMat& dst,
                        std::string* err) {
    Head2HostPack pack;
    if (!pack_bf16_host(host_bf16, rows, cols, pack, err)) return false;
    return upload_device(pack, dev_id, dst, err);
}

void release_device(Head2DeviceMat& mat) {
    if (mat.dev_id >= 0) cudaSetDevice(mat.dev_id);
    auto dfree = [](auto*& p) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
    };
    dfree(mat.d_H);
    dfree(mat.d_L);
    dfree(mat.d_rowptr);
    dfree(mat.d_ent);
    dfree(mat.d_U);
    dfree(mat.d_part);
    dfree(mat.d_cand_ids);
    dfree(mat.d_cand_vals);
    dfree(mat.d_meta);
    mat.rows = mat.cols = mat.n_part = 0;
    mat.vram_bytes = 0;
    mat.dev_id = -1;
}

void launch_full_f32(const Head2DeviceMat& mat, const float* d_x, float* d_logits, int M, int limit_rows,
                     cudaStream_t stream) {
    if (!mat.valid() || M <= 0) return;
    const int n = (limit_rows > 0 && limit_rows < mat.rows) ? limit_rows : mat.rows;
    if (M >= 2 && M <= 4) {
        k_head2_full_batched<false, 4><<<(unsigned) ((n + 3) / 4), 128, 0, stream>>>(
            mat.d_H, mat.d_L, mat.d_rowptr, mat.d_ent, d_x, d_logits, n, mat.cols, mat.hb, mat.lb, mat.rows, M);
        return;
    }
    if (M >= 5 && M <= 8) {
        k_head2_full_batched<false, 8><<<(unsigned) ((n + 3) / 4), 128, 0, stream>>>(
            mat.d_H, mat.d_L, mat.d_rowptr, mat.d_ent, d_x, d_logits, n, mat.cols, mat.hb, mat.lb, mat.rows, M);
        return;
    }
    if (M >= 9 && M <= 16) {
        k_head2_full_batched<false, 16><<<(unsigned) ((n + 3) / 4), 128, 0, stream>>>(
            mat.d_H, mat.d_L, mat.d_rowptr, mat.d_ent, d_x, d_logits, n, mat.cols, mat.hb, mat.lb, mat.rows, M);
        return;
    }
    dim3 grid((unsigned) ((n + 7) / 8), (unsigned) M);
    k_head2_full<false><<<grid, 128, 0, stream>>>(
        mat.d_H, mat.d_L, mat.d_rowptr, mat.d_ent, d_x, d_logits, n, mat.cols, mat.hb, mat.lb, mat.rows, M);
}

void launch_full_bf16(const Head2DeviceMat& mat, const uint16_t* d_x_bf16, float* d_logits, int M, int limit_rows,
                      cudaStream_t stream) {
    if (!mat.valid() || M <= 0) return;
    const int n = (limit_rows > 0 && limit_rows < mat.rows) ? limit_rows : mat.rows;
    if (M >= 2 && M <= 4) {
        k_head2_full_batched<true, 4><<<(unsigned) ((n + 3) / 4), 128, 0, stream>>>(
            mat.d_H, mat.d_L, mat.d_rowptr, mat.d_ent, d_x_bf16, d_logits, n, mat.cols, mat.hb, mat.lb, mat.rows, M);
        return;
    }
    if (M >= 5 && M <= 8) {
        k_head2_full_batched<true, 8><<<(unsigned) ((n + 3) / 4), 128, 0, stream>>>(
            mat.d_H, mat.d_L, mat.d_rowptr, mat.d_ent, d_x_bf16, d_logits, n, mat.cols, mat.hb, mat.lb, mat.rows, M);
        return;
    }
    if (M >= 9 && M <= 16) {
        k_head2_full_batched<true, 16><<<(unsigned) ((n + 3) / 4), 128, 0, stream>>>(
            mat.d_H, mat.d_L, mat.d_rowptr, mat.d_ent, d_x_bf16, d_logits, n, mat.cols, mat.hb, mat.lb, mat.rows, M);
        return;
    }
    dim3 grid((unsigned) ((n + 7) / 8), (unsigned) M);
    k_head2_full<true><<<grid, 128, 0, stream>>>(
        mat.d_H, mat.d_L, mat.d_rowptr, mat.d_ent, d_x_bf16, d_logits, n, mat.cols, mat.hb, mat.lb, mat.rows, M);
}

void launch_certified_argmax_f32(const Head2DeviceMat& mat, const float* d_x, int32_t* d_out_id, float* d_out_val,
                                 cudaStream_t stream) {
    if (!mat.valid()) return;
    k_head2_coarse_ub<false><<<mat.n_part, 128, 0, stream>>>(
        mat.d_H, mat.d_rowptr, mat.d_ent, d_x, mat.d_U, mat.d_part, mat.rows, mat.cols, mat.hb);
    k_head2_star_exact<false><<<1, 32, 0, stream>>>(
        mat.d_H, mat.d_L, mat.d_rowptr, mat.d_ent, d_x, mat.d_part, mat.d_meta, mat.n_part, mat.cols, mat.hb, mat.lb);
    k_head2_filter<<<(mat.rows + 255) / 256, 256, 0, stream>>>(
        mat.d_U, mat.d_meta, mat.d_cand_ids, mat.rows, mat.cap_cands);
    k_head2_rescore_argmax<false><<<(mat.cap_cands + 3) / 4, 128, 0, stream>>>(
        mat.d_H, mat.d_L, mat.d_rowptr, mat.d_ent, d_x, mat.d_cand_ids, mat.d_cand_vals, mat.d_meta,
        mat.cols, mat.hb, mat.lb, mat.cap_cands);
    k_head2_finalize_argmax<false><<<1, 32, 0, stream>>>(
        mat.d_H, mat.d_L, mat.d_rowptr, mat.d_ent, d_x, mat.d_cand_ids, mat.d_cand_vals, mat.d_meta,
        d_out_id, d_out_val, mat.rows, mat.cols, mat.hb, mat.lb, mat.cap_cands);
}

void launch_certified_argmax_bf16(const Head2DeviceMat& mat, const uint16_t* d_x_bf16, int32_t* d_out_id,
                                  float* d_out_val, cudaStream_t stream) {
    if (!mat.valid()) return;
    k_head2_coarse_ub<true><<<mat.n_part, 128, 0, stream>>>(
        mat.d_H, mat.d_rowptr, mat.d_ent, d_x_bf16, mat.d_U, mat.d_part, mat.rows, mat.cols, mat.hb);
    k_head2_star_exact<true><<<1, 32, 0, stream>>>(
        mat.d_H, mat.d_L, mat.d_rowptr, mat.d_ent, d_x_bf16, mat.d_part, mat.d_meta, mat.n_part, mat.cols, mat.hb, mat.lb);
    k_head2_filter<<<(mat.rows + 255) / 256, 256, 0, stream>>>(
        mat.d_U, mat.d_meta, mat.d_cand_ids, mat.rows, mat.cap_cands);
    k_head2_rescore_argmax<true><<<(mat.cap_cands + 3) / 4, 128, 0, stream>>>(
        mat.d_H, mat.d_L, mat.d_rowptr, mat.d_ent, d_x_bf16, mat.d_cand_ids, mat.d_cand_vals, mat.d_meta,
        mat.cols, mat.hb, mat.lb, mat.cap_cands);
    k_head2_finalize_argmax<true><<<1, 32, 0, stream>>>(
        mat.d_H, mat.d_L, mat.d_rowptr, mat.d_ent, d_x_bf16, mat.d_cand_ids, mat.d_cand_vals, mat.d_meta,
        d_out_id, d_out_val, mat.rows, mat.cols, mat.hb, mat.lb, mat.cap_cands);
}

}  // namespace maya::head2
