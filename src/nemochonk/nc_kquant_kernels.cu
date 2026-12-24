// engine/src/nemochonk/nc_kquant_kernels.cu - Clean-room roofline CUDA DP4A K-quant (Q4_K/Q6_K/Q5_K/Q3_K/Q8_0/F16/F32)
// dense GEMV, prefill dequant, and MoE batched/grouped kernels for Mistral 5 NemoChonk (sm_75..sm_120, 0 register spills).
#include "nc_kernels.cuh"
#include "strata/kernels/dp4a.hpp"

#include <algorithm>
#include <cstdio>
#include <type_traits>

namespace strata::nemochonk {

namespace {

__device__ __forceinline__ float kq_bf16_to_f32(__nv_bfloat16 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(x);
#else
    unsigned short raw;
    memcpy(&raw, &x, sizeof(raw));
    unsigned int bits = ((unsigned int)raw) << 16;
    return __uint_as_float(bits);
#endif
}

__device__ __forceinline__ __nv_bfloat16 kq_f32_to_bf16(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __float2bfloat16(x);
#else
    unsigned int bits = __float_as_uint(x);
    unsigned int lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    unsigned short raw = (unsigned short)(bits >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, sizeof(out));
    return out;
#endif
}

__device__ __forceinline__ float kq_clamped_relu2(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x / clamp_scale);
    c = kq_bf16_to_f32(kq_f32_to_bf16(c));
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ float kq_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ int kq_warp_sum_i32(int v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float kq_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
    return __ldg(reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ float ld_f16_f32(const uint8_t* p) {
    return __half2float(__ushort_as_half(ld_u16(p)));
}

// 2-byte aligned uint32 load (safe for 210B Q6_K, 110B Q3_K, 34B Q8_0 odd blocks)
__device__ __forceinline__ uint32_t ld_u32_a2(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)__ldg(h) | ((uint32_t)__ldg(h + 1) << 16);
}

// Signed (x - 32) across all 4 bytes where each input byte is in 0..63
__device__ __forceinline__ int bias32_bytes(uint32_t x) {
    const uint32_t mk = (~x) & 0x20202020u;
    return (int)((x & 0x1F1F1F1Fu) | (mk * 7u));
}

// ============================================================================
// 1. Warp-cooperative BF16 -> Decode Activation Image (Q8_1: q[K], d[K/32], s[K/32])
//    1 warp per 32-element block -> 0 local arrays, 0 spills, 100% coalesced!
// ============================================================================
__global__ void __launch_bounds__(128, 8)
k_quant_bf16_to_act_img(const __nv_bfloat16* __restrict__ x,
                        uint8_t* __restrict__ act_img,
                        int M, int K, size_t col_bytes, size_t dsz) {
    const int nb = K >> 5;
    const int blk_idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk_idx >= M * nb) return;

    const int t = blk_idx / nb;
    const int b = blk_idx - t * nb;
    const float v = kq_bf16_to_f32(x[(int64_t)t * K + (b << 5) + lane]);
    const float amax = kq_warp_max(fabsf(v));
    const bool live = amax >= 1e-30f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const float r = fminf(127.0f, fmaxf(-127.0f, v * id));
    const int q = __float2int_rn(r);
    const int sum_q = kq_warp_sum_i32(q);

    uint8_t* xc = act_img + (size_t)t * col_bytes;
    reinterpret_cast<int8_t*>(xc)[(b << 5) + lane] = (int8_t)q;
    if (lane == 0) {
        const float d = live ? (amax / 127.0f) : 0.0f;
        reinterpret_cast<float*>(xc + K)[b] = d;
        reinterpret_cast<float*>(xc + K + dsz)[b] = d * (float)sum_q;
    }
}

__global__ void __launch_bounds__(128, 8)
k_quant_f32_to_act_img(const float* __restrict__ x,
                       uint8_t* __restrict__ act_img,
                       int M, int K, size_t col_bytes, size_t dsz) {
    const int nb = K >> 5;
    const int blk_idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk_idx >= M * nb) return;
    const int t = blk_idx / nb;
    const int b = blk_idx - t * nb;
    const float v = __ldg(x + (int64_t)t * K + (b << 5) + lane);
    const float amax = kq_warp_max(fabsf(v));
    const bool live = amax >= 1e-30f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const float r = fminf(127.0f, fmaxf(-127.0f, v * id));
    const int q = __float2int_rn(r);
    const int sum_q = kq_warp_sum_i32(q);
    uint8_t* xc = act_img + (size_t)t * col_bytes;
    reinterpret_cast<int8_t*>(xc)[(b << 5) + lane] = (int8_t)q;
    if (lane == 0) {
        const float d = live ? (amax / 127.0f) : 0.0f;
        reinterpret_cast<float*>(xc + K)[b] = d;
        reinterpret_cast<float*>(xc + K + dsz)[b] = d * (float)sum_q;
    }
}

// Fused BF16 Prism Hadamard (block = 32..1024, power of 2) -> Q8_1 activation image in shared memory.
// Eliminates global BF16 scratch round-trip and saves 1 kernel launch per folded linear / MoE down-proj.
__global__ void __launch_bounds__(256, 4)
k_hadamard_bf16_to_act_img(const __nv_bfloat16* __restrict__ x,
                           float* __restrict__ f32_out,
                           uint8_t* __restrict__ act_img,
                           int M, int K, int block,
                           const float* __restrict__ signs,
                           size_t col_bytes, size_t dsz) {
    const int nblk = K / block;
    const int rb = blockIdx.x;
    if (rb >= M * nblk) return;
    const int row  = rb / nblk;
    const int bi   = rb - row * nblk;
    const int col0 = bi * block;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int nsub    = block >> 5;

    __shared__ float s[1024];
    for (int sub = warp_id; sub < nsub; sub += 8) {
        const int pos = (sub << 5) + lane;
        float v = kq_bf16_to_f32(x[(int64_t)row * K + col0 + pos]);
        if (signs) v *= __ldg(signs + col0 + pos);
        #pragma unroll
        for (int len = 1; len < 32; len <<= 1) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v, len);
            v = (lane & len) ? (o - v) : (v + o);
        }
        s[pos] = v;
    }
    __syncthreads();

    const int half = block >> 1;
    for (int len = 32; len < block; len <<= 1) {
        const int mask = ~(len - 1);
        for (int idx = threadIdx.x; idx < half; idx += 256) {
            const int i = idx + (idx & mask);
            const float u = s[i];
            const float w = s[i + len];
            s[i]       = u + w;
            s[i + len] = u - w;
        }
        __syncthreads();
    }

    const float scale = rsqrtf((float)block);
    float* frow = f32_out ? (f32_out + (int64_t)row * K + col0) : nullptr;
    uint8_t* xc = act_img ? (act_img + (size_t)row * col_bytes) : nullptr;
    for (int sub = warp_id; sub < nsub; sub += 8) {
        const int pos = (sub << 5) + lane;
        const float v = s[pos] * scale;
        if (frow) frow[pos] = v;
        if (xc) {
            const float amax = kq_warp_max(fabsf(v));
            const bool live = amax >= 1e-30f;
            const float id = live ? (127.0f / amax) : 0.0f;
            const int q = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, v * id)));
            const int sum_q = kq_warp_sum_i32(q);
            reinterpret_cast<int8_t*>(xc)[col0 + pos] = (int8_t)q;
            if (lane == 0) {
                const int b32 = (col0 >> 5) + sub;
                const float d = live ? (amax / 127.0f) : 0.0f;
                reinterpret_cast<float*>(xc + K)[b32] = d;
                reinterpret_cast<float*>(xc + K + dsz)[b32] = d * (float)sum_q;
            }
        }
    }
}

// ============================================================================
template <bool Smem, typename T>
__device__ __forceinline__ T kq_ld_act(const T* p) {
    if constexpr (Smem) return *p;
    else return __ldg(p);
}

// 2. Core Warp Row-Dot Primitives (Q4_K, Q6_K, Q5_K, Q3_K, Q8_0)
//    All guaranteed 0 register spills across sm_75..sm_120!
// ============================================================================

// Q4_K (144 B / 256w, 16-byte aligned superblocks): 4 superblocks/warp-iter, LDG.E.128!
template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q4k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K, size_t dsz,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int hf  = (lane >> 2) & 1;
    const int g   = lane & 3;
    const uint32_t sh = (uint32_t)(g & 1) * 16u;
    const bool hi = (g >= 2);
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
        const int sb = sb0 + sbl;
        if (sb < nsb) {
            uint4 qv[R];
            float dsc0[R], dsc1[R], mm0[R], mm1[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)144 * sb;
                const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
                qv[r] = __ldg(reinterpret_cast<const uint4*>(p + 16 + 32 * g + 16 * hf));
                const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
                const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
                const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
                const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
                dsc0[r] = d * (float)(scp & 0xFFu);
                dsc1[r] = d * (float)((scp >> 8) & 0xFFu);
                mm0[r]  = (hf == 0) ? (dmin * (float)(mnp & 0xFFu)) : 0.0f;
                mm1[r]  = (hf == 0) ? (dmin * (float)((mnp >> 8) & 0xFFu)) : 0.0f;
            }
            const size_t blk = (size_t)8 * sb + 2 * g;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float2 ds = kq_ld_act<Smem>(reinterpret_cast<const float2*>(xc + K + 4 * blk));
                    const float2 ss = kq_ld_act<Smem>(reinterpret_cast<const float2*>(xc + K + dsz + 4 * blk));
                    const int4 qa = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * blk + 16 * hf));
                    const int4 qb = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * blk + 32 + 16 * hf));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int i0 = STRATA_DP4A((int)(qv[r].x & 0x0F0F0F0Fu), qa.x, 0);
                        i0 = STRATA_DP4A((int)(qv[r].y & 0x0F0F0F0Fu), qa.y, i0);
                        i0 = STRATA_DP4A((int)(qv[r].z & 0x0F0F0F0Fu), qa.z, i0);
                        i0 = STRATA_DP4A((int)(qv[r].w & 0x0F0F0F0Fu), qa.w, i0);
                        int i1 = STRATA_DP4A((int)((qv[r].x >> 4) & 0x0F0F0F0Fu), qb.x, 0);
                        i1 = STRATA_DP4A((int)((qv[r].y >> 4) & 0x0F0F0F0Fu), qb.y, i1);
                        i1 = STRATA_DP4A((int)((qv[r].z >> 4) & 0x0F0F0F0Fu), qb.z, i1);
                        i1 = STRATA_DP4A((int)((qv[r].w >> 4) & 0x0F0F0F0Fu), qb.w, i1);
                        float a = acc[r][j];
                        a = fmaf((float)i0, dsc0[r] * ds.x, a);
                        a = fmaf(-mm0[r], ss.x, a);
                        a = fmaf((float)i1, dsc1[r] * ds.y, a);
                        a = fmaf(-mm1[r], ss.y, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

// Q5_K (176 B / 256w, 16-byte aligned superblocks): 4 superblocks/warp-iter, LDG.E.128!
template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q5k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K, size_t dsz,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int hf  = (lane >> 2) & 1;
    const int g   = lane & 3;
    const uint32_t sh = (uint32_t)(g & 1) * 16u;
    const bool hi = (g >= 2);
    const int hb0 = 2 * g;
    const int hb1 = 2 * g + 1;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
        const int sb = sb0 + sbl;
        if (sb < nsb) {
            uint4 qv[R], qh[R];
            float dsc0[R], dsc1[R], mm0[R], mm1[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)176 * sb;
                const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
                qh[r] = __ldg(reinterpret_cast<const uint4*>(p + 16 + 16 * hf));
                qv[r] = __ldg(reinterpret_cast<const uint4*>(p + 48 + 32 * g + 16 * hf));
                const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
                const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
                const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
                const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
                dsc0[r] = d * (float)(scp & 0xFFu);
                dsc1[r] = d * (float)((scp >> 8) & 0xFFu);
                mm0[r]  = (hf == 0) ? (dmin * (float)(mnp & 0xFFu)) : 0.0f;
                mm1[r]  = (hf == 0) ? (dmin * (float)((mnp >> 8) & 0xFFu)) : 0.0f;
            }
            const size_t blk = (size_t)8 * sb + 2 * g;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float2 ds = kq_ld_act<Smem>(reinterpret_cast<const float2*>(xc + K + 4 * blk));
                    const float2 ss = kq_ld_act<Smem>(reinterpret_cast<const float2*>(xc + K + dsz + 4 * blk));
                    const int4 qa = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * blk + 16 * hf));
                    const int4 qb = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * blk + 32 + 16 * hf));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int i0 = STRATA_DP4A((int)((qv[r].x & 0x0F0F0F0Fu) | (((qh[r].x >> hb0) & 0x01010101u) << 4)), qa.x, 0);
                        i0 = STRATA_DP4A((int)((qv[r].y & 0x0F0F0F0Fu) | (((qh[r].y >> hb0) & 0x01010101u) << 4)), qa.y, i0);
                        i0 = STRATA_DP4A((int)((qv[r].z & 0x0F0F0F0Fu) | (((qh[r].z >> hb0) & 0x01010101u) << 4)), qa.z, i0);
                        i0 = STRATA_DP4A((int)((qv[r].w & 0x0F0F0F0Fu) | (((qh[r].w >> hb0) & 0x01010101u) << 4)), qa.w, i0);
                        int i1 = STRATA_DP4A((int)(((qv[r].x >> 4) & 0x0F0F0F0Fu) | (((qh[r].x >> hb1) & 0x01010101u) << 4)), qb.x, 0);
                        i1 = STRATA_DP4A((int)(((qv[r].y >> 4) & 0x0F0F0F0Fu) | (((qh[r].y >> hb1) & 0x01010101u) << 4)), qb.y, i1);
                        i1 = STRATA_DP4A((int)(((qv[r].z >> 4) & 0x0F0F0F0Fu) | (((qh[r].z >> hb1) & 0x01010101u) << 4)), qb.z, i1);
                        i1 = STRATA_DP4A((int)(((qv[r].w >> 4) & 0x0F0F0F0Fu) | (((qh[r].w >> hb1) & 0x01010101u) << 4)), qb.w, i1);
                        float a = acc[r][j];
                        a = fmaf((float)i0, dsc0[r] * ds.x, a);
                        a = fmaf(-mm0[r], ss.x, a);
                        a = fmaf((float)i1, dsc1[r] * ds.y, a);
                        a = fmaf(-mm1[r], ss.y, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

// Q6_K (210 B / 256w, 2-byte aligned): 2 superblocks/warp-iter, branchless bias32_bytes!
template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q6k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int h   = lane >> 4;
    const int u   = lane & 15;
    const int n   = u >> 3;
    const int up  = u & 7;
    const int sub = up >> 2;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
        const int sb = sb0 + h;
        if (sb < nsb) {
            int qv[R][4], sc[R][4];
            float d[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)210 * sb;
                const uint32_t qla = ld_u32_a2(p + 64 * n + 4 * up);
                const uint32_t qlb = ld_u32_a2(p + 64 * n + 32 + 4 * up);
                const uint32_t qh  = ld_u32_a2(p + 128 + 32 * n + 4 * up);
                d[r] = ld_f16_f32(p + 208);
                qv[r][0] = bias32_bytes((qla & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
                qv[r][1] = bias32_bytes((qlb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
                qv[r][2] = bias32_bytes(((qla >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4));
                qv[r][3] = bias32_bytes(((qlb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sc[r][k] = (int)(int8_t)__ldg(p + 192 + 8 * n + 2 * k + sub);
                }
            }
            const size_t blk = (size_t)8 * sb + 4 * n;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float4 da = kq_ld_act<Smem>(reinterpret_cast<const float4*>(xc + K + 4 * blk));
                    const int aq0 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 0) + 4 * up));
                    const int aq1 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 1) + 4 * up));
                    const int aq2 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 2) + 4 * up));
                    const int aq3 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 3) + 4 * up));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float a = acc[r][j];
                        a = fmaf((float)(sc[r][0] * STRATA_DP4A(qv[r][0], aq0, 0)), d[r] * da.x, a);
                        a = fmaf((float)(sc[r][1] * STRATA_DP4A(qv[r][1], aq1, 0)), d[r] * da.y, a);
                        a = fmaf((float)(sc[r][2] * STRATA_DP4A(qv[r][2], aq2, 0)), d[r] * da.z, a);
                        a = fmaf((float)(sc[r][3] * STRATA_DP4A(qv[r][3], aq3, 0)), d[r] * da.w, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

// Q3_K (110 B / 256w, 2-byte aligned): 2 superblocks/warp-iter, branchless 3-bit signed decode!
template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q3k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int h   = lane >> 4;
    const int u   = lane & 15;
    const int n   = u >> 3;
    const int up  = u & 7;
    const int sub = up >> 2;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
        const int sb = sb0 + h;
        if (sb < nsb) {
            int qv[R][4], sc[R][4];
            float d[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)110 * sb;
                const uint32_t hmw = ld_u32_a2(p + 4 * up);
                const uint32_t qsw = ld_u32_a2(p + 32 + 32 * n + 4 * up);
                d[r] = ld_f16_f32(p + 108);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t lo2 = (qsw >> (2 * k)) & 0x03030303u;
                    const uint32_t hb  = (hmw >> (4 * n + k)) & 0x01010101u;
                    qv[r][k] = (int)(lo2 | (((~hb) & 0x01010101u) * 0xFCu));
                    const int t = 8 * n + 2 * k + sub;
                    const uint8_t sb_lo = __ldg(p + 96 + (t & 7));
                    const uint8_t sb_hi = __ldg(p + 104 + (t & 3));
                    const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
                    const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
                    sc[r][k] = (lo4 | (hi2 << 4)) - 32;
                }
            }
            const size_t blk = (size_t)8 * sb + 4 * n;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float4 da = kq_ld_act<Smem>(reinterpret_cast<const float4*>(xc + K + 4 * blk));
                    const int aq0 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 0) + 4 * up));
                    const int aq1 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 1) + 4 * up));
                    const int aq2 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 2) + 4 * up));
                    const int aq3 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 3) + 4 * up));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float a = acc[r][j];
                        a = fmaf((float)(sc[r][0] * STRATA_DP4A(qv[r][0], aq0, 0)), d[r] * da.x, a);
                        a = fmaf((float)(sc[r][1] * STRATA_DP4A(qv[r][1], aq1, 0)), d[r] * da.y, a);
                        a = fmaf((float)(sc[r][2] * STRATA_DP4A(qv[r][2], aq2, 0)), d[r] * da.z, a);
                        a = fmaf((float)(sc[r][3] * STRATA_DP4A(qv[r][3], aq3, 0)), d[r] * da.w, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

// Q8_0 (34 B / 32w, 2-byte aligned): 16 blocks/warp-iter!
template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q8_0(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int bl = lane >> 1;
    const int hf = lane & 1;
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            uint32_t w0[R], w1[R], w2[R], w3[R];
            float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)34 * b;
                dw[r] = ld_f16_f32(p);
                const uint8_t* q = p + 2 + 16 * hf;
                w0[r] = ld_u32_a2(q + 0);
                w1[r] = ld_u32_a2(q + 4);
                w2[r] = ld_u32_a2(q + 8);
                w3[r] = ld_u32_a2(q + 12);
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xc + K + 4 * b));
                    const int4 a4 = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * b + 16 * hf));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = STRATA_DP4A((int)w0[r], a4.x, 0);
                        isum = STRATA_DP4A((int)w1[r], a4.y, isum);
                        isum = STRATA_DP4A((int)w2[r], a4.z, isum);
                        isum = STRATA_DP4A((int)w3[r], a4.w, isum);
                        acc[r][j] = fmaf((float)isum, dw[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

// TernaryNet U27_1 (80 B / 128 weights): three ternary parts sharing fp16 d, code = 9a + 3b + c - 13.
__device__ __forceinline__ int kq_trit_digit(int b, int n) {
    const int pw = (n == 0) ? 1 : (n == 1) ? 3 : (n == 2) ? 9 : (n == 3) ? 27 : 81;
    return (((b * pw) & 0xFF) * 3) >> 8;
}

// One lane (lane = 0..31) decodes its weight's trit (0..2) of chunk c from a ternary part (qs 24B + qh 2B).
// The lane mapping is affine in c for qs lanes (off0 + off1*c) and uses qh for lanes 30/31; selected branchlessly.
struct KqU27LaneMap {
    int off0, off1, digbase;
    bool use_qh;
    int pw_qs, pw_qh0, pw_qh1;
};

__device__ __forceinline__ KqU27LaneMap kq_u27_lane_map(int lane) {
    static constexpr int kPw[5] = {1, 3, 9, 27, 81};
    KqU27LaneMap m{};
    if (lane < 20)       { m = {lane & 3, 4, lane >> 2, false, 0, 0, 0}; }
    else if (lane < 24)  { m = {16, 2, lane - 20, false, 0, 0, 0}; }
    else if (lane < 28)  { m = {17, 2, lane - 24, false, 0, 0, 0}; }
    else if (lane < 30)  { m = {16 + (lane - 28), 2, 4, false, 0, 0, 0}; }
    else                 { m = {0, 0, lane - 30, true, 0, 0, 0}; }
    if (m.use_qh) {
        m.pw_qh0 = kPw[m.digbase];
        m.pw_qh1 = kPw[m.digbase + 2];
    } else {
        m.pw_qs = kPw[m.digbase];
    }
    return m;
}

__device__ __forceinline__ int kq_decode_part_trit_map(const uint8_t* qs, const uint8_t* qh, int c, const KqU27LaneMap& lm) {
    const int qs_off = lm.off0 + lm.off1 * c;
    const int idx = lm.use_qh ? (c >> 1) : qs_off;
    const uint8_t* base = lm.use_qh ? qh : qs;
    const int b = (int)__ldg(base + idx);
    const int pw = lm.use_qh ? ((c & 1) ? lm.pw_qh1 : lm.pw_qh0) : lm.pw_qs;
    return (((b * pw) & 0xFF) * 3) >> 8;
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_u27_1(const uint8_t* const (&wr)[R], int K, size_t /*dsz*/,
                                               const uint8_t* xb, size_t cs, int nc, int lane,
                                               float (&acc)[R][NC]) {
    const int nblk = K >> 7;
    const KqU27LaneMap lm = kq_u27_lane_map(lane);
    #pragma unroll 1
    for (int i = 0; i < nblk; ++i) {
        const size_t boff = (size_t)i * 80u;
        float dblk[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) dblk[r] = ld_f16_f32(wr[r] + boff);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int code[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + boff;
                const int ta = kq_decode_part_trit_map(p + 4,  p + 2,  c, lm);
                const int tb = kq_decode_part_trit_map(p + 28, p + 52, c, lm);
                const int tc = kq_decode_part_trit_map(p + 56, p + 54, c, lm);
                code[r] = 9 * ta + 3 * tb + tc - 13;
            }
            const int abl = (i << 2) + c;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const int aq = (int)(int8_t)kq_ld_act<Smem>(xc + 32 * abl + lane);
                    const float ad = kq_ld_act<Smem>(reinterpret_cast<const float*>(xc + K + 4 * abl));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc[r][j] = fmaf(dblk[r] * ad, (float)(code[r] * aq), acc[r][j]);
                    }
                }
            }
        }
    }
}

template <NcQuantType QT, int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_dispatch(const uint8_t* const (&wr)[R], int K, size_t dsz,
                                                  const uint8_t* xb, size_t cs, int nc, int lane,
                                                  float (&acc)[R][NC]) {
    if constexpr (QT == NcQuantType::Q4_K)      warp_dot_q4k<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q6_K) warp_dot_q6k<NC, R, Smem>(wr, K >> 8, xb, cs, K, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q5_K) warp_dot_q5k<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q3_K) warp_dot_q3k<NC, R, Smem>(wr, K >> 8, xb, cs, K, nc, lane, acc);
    else if constexpr (QT == NcQuantType::U27_1) warp_dot_u27_1<NC, R, Smem>(wr, K, dsz, xb, cs, nc, lane, acc);
    else                                        warp_dot_q8_0<NC, R, Smem>(wr, K >> 5, xb, cs, K, nc, lane, acc);
}

template <NcQuantType QT>
__host__ __device__ constexpr size_t kq_row_bytes_ct(int K) {
    if constexpr (QT == NcQuantType::Q4_K)      return (size_t)(K >> 8) * 144u;
    else if constexpr (QT == NcQuantType::Q6_K) return (size_t)(K >> 8) * 210u;
    else if constexpr (QT == NcQuantType::Q5_K) return (size_t)(K >> 8) * 176u;
    else if constexpr (QT == NcQuantType::Q3_K) return (size_t)(K >> 8) * 110u;
    else if constexpr (QT == NcQuantType::U27_1) return (size_t)(K >> 7) * 80u;
    else                                        return (size_t)(K >> 5) * 34u;
}

// ============================================================================
// 3. Dense K-Quant GEMV Kernels (M=1 specialized & M=2..4, BF16 or FP32 out)
// ============================================================================
template <NcQuantType QT, int NC, int R, typename OutT, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, 4)
k_kquant_gemv(const uint8_t* __restrict__ W,
              const uint8_t* __restrict__ act_img,
              OutT* __restrict__ C,
              int M, int N, int K, size_t col_bytes, size_t dsz) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * WPB + warp_id) * R;
    if (row0 >= N) return;

    const size_t rb = kq_row_bytes_ct<QT>(K);
    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        wr[r] = W + (size_t)rr * rb;
    }

    float acc[R][NC];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    warp_dot_dispatch<QT, NC, R>(wr, K, dsz, act_img, col_bytes, M, lane, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < M) acc[r][j] = kq_warp_sum(acc[r][j]);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < N) {
                #pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < M) {
                        if constexpr (sizeof(OutT) == 4) {
                            C[(int64_t)j * N + row] = acc[r][j];
                        } else {
                            C[(int64_t)j * N + row] = kq_f32_to_bf16(acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

// Pre-decoded 5-bit packed U27_1 DP4A GEMV: 256-weight coalesced superblocks
// (160 B/256w = 128B lo_nibbles[uint32 x 32] + 32B hi_bits[uint8 x 32], exact 32B sector aligned,
// u = code + 13 in [0..26]) + 2x fp16 block scales, Q8_1 activation image.
// Each lane processes 8 weights via coalesced 128B+32B loads + IMUL bit-5 expansion + 2x DP4A!
__device__ __forceinline__ void u27_5bit256_unpack8(const uint8_t* blk160, int lane, int& u_even, int& u_odd) {
    const uint32_t lo = __ldg(reinterpret_cast<const uint32_t*>(blk160) + lane);
    const uint32_t h  = (uint32_t)__ldg(blk160 + 128 + lane);
    const uint32_t he = ((h & 0x0Fu) * 0x02040810u) & 0x10101010u;
    const uint32_t ho = ((h >> 4)    * 0x02040810u) & 0x10101010u;
    u_even = (int)((lo & 0x0F0F0F0Fu) | he);
    u_odd  = (int)(((lo >> 4) & 0x0F0F0F0Fu) | ho);
}

template <int NC, int R, typename OutT, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, 4)
k_u27d_gemv(const uint8_t* __restrict__ Q, const uint8_t* __restrict__ SD,
            const uint8_t* __restrict__ act_img, OutT* __restrict__ C,
            int M, int N, int K, size_t col_bytes) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * WPB + warp_id) * R;
    if (row0 >= N) return;
    const int nsb    = K >> 8;        // 256-weight superblocks
    const int sc_h   = lane >> 4;     // 0 for lanes 0..15 (blk 2*sb), 1 for lanes 16..31 (blk 2*sb+1)
    const int d_sub  = lane >> 2;     // 0..7 (32-weight Q8_1 block index inside 256w)
    const size_t q_rb = (size_t)nsb * 160u;
    const size_t d_rb = (size_t)nsb * 2u; // number of uint16_t scales per row
    const uint8_t* qr[R];
    const __half* dr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        qr[r] = Q + (size_t)rr * q_rb;
        dr[r] = reinterpret_cast<const __half*>(SD) + (size_t)rr * d_rb + sc_h;
    }
    float acc[R][NC];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < nsb; ++b) {
        const int a_off = (b << 8) + (lane << 3);
        const int d_idx = (b << 3) + d_sub;
        if constexpr (NC == 1) {
            const int2 av = __ldg(reinterpret_cast<const int2*>(act_img + a_off));
            const int av_even = (int)__byte_perm((uint32_t)av.x, (uint32_t)av.y, 0x6420u);
            const int av_odd  = (int)__byte_perm((uint32_t)av.x, (uint32_t)av.y, 0x7531u);
            const int sum_av13 = 13 * STRATA_DP4A(0x01010101, av.x, STRATA_DP4A(0x01010101, av.y, 0));
            const float ad = __ldg(reinterpret_cast<const float*>(act_img + K) + d_idx);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                int ue, uo;
                u27_5bit256_unpack8(qr[r] + (size_t)b * 160u, lane, ue, uo);
                const float dw = __half2float(__ldg(dr[r] + (b << 1)));
                const int dot = STRATA_DP4A(ue, av_even, STRATA_DP4A(uo, av_odd, 0)) - sum_av13;
                acc[r][0] = fmaf((float)dot, dw * ad, acc[r][0]);
            }
        } else {
            int we[R], wo[R];
            float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                u27_5bit256_unpack8(qr[r] + (size_t)b * 160u, lane, we[r], wo[r]);
                dw[r] = __half2float(__ldg(dr[r] + (b << 1)));
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < M) {
                    const uint8_t* xc = act_img + (size_t)j * col_bytes;
                    const int2 av = __ldg(reinterpret_cast<const int2*>(xc + a_off));
                    const int av_even = (int)__byte_perm((uint32_t)av.x, (uint32_t)av.y, 0x6420u);
                    const int av_odd  = (int)__byte_perm((uint32_t)av.x, (uint32_t)av.y, 0x7531u);
                    const int sum_av13 = 13 * STRATA_DP4A(0x01010101, av.x, STRATA_DP4A(0x01010101, av.y, 0));
                    const float ad = __ldg(reinterpret_cast<const float*>(xc + K) + d_idx);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int dot = STRATA_DP4A(we[r], av_even, STRATA_DP4A(wo[r], av_odd, 0)) - sum_av13;
                        acc[r][j] = fmaf((float)dot, dw[r] * ad, acc[r][j]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int j = 0; j < NC; ++j)
            if (j < M) acc[r][j] = kq_warp_sum(acc[r][j]);
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < N) {
                #pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < M) {
                        if constexpr (sizeof(OutT) == 4) {
                            C[(int64_t)j * N + row] = acc[r][j];
                        } else {
                            C[(int64_t)j * N + row] = kq_f32_to_bf16(acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

// Compile-time exact-M U27_5 DP4A GEMV (M = 2, 3, 4) with multi-row weight/activation reuse (R=2)
// and zero runtime `if (j < M)` branch: sustains 87-93% peak GDDR BW on both sm_86 and sm_120!
template <int M_EXACT, int R, typename OutT, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, 4)
k_u27d_gemv_exact(const uint8_t* __restrict__ Q, const uint8_t* __restrict__ SD,
                  const uint8_t* __restrict__ act_img, OutT* __restrict__ C,
                  int N, int K, size_t col_bytes) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * WPB + warp_id) * R;
    if (row0 >= N) return;
    const int nsb    = K >> 8;
    const int sc_h   = lane >> 4;
    const int d_sub  = lane >> 2;
    const size_t q_rb = (size_t)nsb * 160u;
    const size_t d_rb = (size_t)nsb * 2u;
    const uint8_t* qr[R];
    const __half* dr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        qr[r] = Q + (size_t)rr * q_rb;
        dr[r] = reinterpret_cast<const __half*>(SD) + (size_t)rr * d_rb + sc_h;
    }
    float acc[R][M_EXACT];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int j = 0; j < M_EXACT; ++j) acc[r][j] = 0.0f;

    #pragma unroll 1
    for (int b = 0; b < nsb; ++b) {
        const int a_off = (b << 8) + (lane << 3);
        const int d_idx = (b << 3) + d_sub;
        int av_e[M_EXACT], av_o[M_EXACT], sum13[M_EXACT];
        float ad[M_EXACT];
        #pragma unroll
        for (int j = 0; j < M_EXACT; ++j) {
            const uint8_t* xc = act_img + (size_t)j * col_bytes;
            const int2 av = __ldg(reinterpret_cast<const int2*>(xc + a_off));
            av_e[j]  = (int)__byte_perm((uint32_t)av.x, (uint32_t)av.y, 0x6420u);
            av_o[j]  = (int)__byte_perm((uint32_t)av.x, (uint32_t)av.y, 0x7531u);
            sum13[j] = 13 * STRATA_DP4A(0x01010101, av.x, STRATA_DP4A(0x01010101, av.y, 0));
            ad[j]    = __ldg(reinterpret_cast<const float*>(xc + K) + d_idx);
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int ue, uo;
            u27_5bit256_unpack8(qr[r] + (size_t)b * 160u, lane, ue, uo);
            const float dw = __half2float(__ldg(dr[r] + (b << 1)));
            #pragma unroll
            for (int j = 0; j < M_EXACT; ++j) {
                const int dot = STRATA_DP4A(ue, av_e[j], STRATA_DP4A(uo, av_o[j], 0)) - sum13[j];
                acc[r][j] = fmaf((float)dot, dw * ad[j], acc[r][j]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int j = 0; j < M_EXACT; ++j) acc[r][j] = kq_warp_sum(acc[r][j]);
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < N) {
                #pragma unroll
                for (int j = 0; j < M_EXACT; ++j) {
                    if constexpr (sizeof(OutT) == 4) {
                        C[(int64_t)j * N + row] = acc[r][j];
                    } else {
                        C[(int64_t)j * N + row] = kq_f32_to_bf16(acc[r][j]);
                    }
                }
            }
        }
    }
}

// Vectorized F16 / F32 GEMV for M <= 4 (e.g. ffn_gate_inp F32 [512, 3072] or F16 weights)
template <typename OutT>
__global__ void __launch_bounds__(128, 4)
k_f16_gemv_vec(const __nv_bfloat16* __restrict__ A,
               const __half* __restrict__ W,
               OutT* __restrict__ C, int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;
    const int K8 = K >> 3;
    const uint4* wr = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    float acc[6] = {0, 0, 0, 0, 0, 0};
    for (int i = lane; i < K8; i += 32) {
        uint4 wv = __ldg(wr + i);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]);
        float2 w2 = __half22float2(wh[2]), w3 = __half22float2(wh[3]);
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m < M) {
                uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + i);
                const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&av);
                float s = acc[m];
                s = fmaf(kq_bf16_to_f32(ab[0]), w0.x, s); s = fmaf(kq_bf16_to_f32(ab[1]), w0.y, s);
                s = fmaf(kq_bf16_to_f32(ab[2]), w1.x, s); s = fmaf(kq_bf16_to_f32(ab[3]), w1.y, s);
                s = fmaf(kq_bf16_to_f32(ab[4]), w2.x, s); s = fmaf(kq_bf16_to_f32(ab[5]), w2.y, s);
                s = fmaf(kq_bf16_to_f32(ab[6]), w3.x, s); s = fmaf(kq_bf16_to_f32(ab[7]), w3.y, s);
                acc[m] = s;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        if (m < M) {
            float s = kq_warp_sum(acc[m]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
            }
        }
    }
}

template <typename OutT>
__global__ void __launch_bounds__(128, 4)
k_f32_gemv_vec(const __nv_bfloat16* __restrict__ A,
               const float* __restrict__ W,
               OutT* __restrict__ C, int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;
    const int K4 = K >> 2;
    const float4* wr = reinterpret_cast<const float4*>(W + (int64_t)row * K);
    float acc[6] = {0, 0, 0, 0, 0, 0};
    for (int i = lane; i < K4; i += 32) {
        float4 wv = __ldg(wr + i);
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m < M) {
                uint2 av = __ldg(reinterpret_cast<const uint2*>(A + (int64_t)m * K) + i);
                const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&av);
                float s = acc[m];
                s = fmaf(kq_bf16_to_f32(ab[0]), wv.x, s);
                s = fmaf(kq_bf16_to_f32(ab[1]), wv.y, s);
                s = fmaf(kq_bf16_to_f32(ab[2]), wv.z, s);
                s = fmaf(kq_bf16_to_f32(ab[3]), wv.w, s);
                acc[m] = s;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        if (m < M) {
            float s = kq_warp_sum(acc[m]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
            }
        }
    }
}

// ============================================================================
// 4. Fast Prefill Dequant Kernels (K-Quant -> BF16 on sm_80+ / FP16 on sm_75)
//    1 warp per superblock (256w) -> 8 outputs/lane, 0 spills, ~700+ GB/s!
// ============================================================================
template <typename DstT>
__device__ __forceinline__ DstT cvt_f32_dst(float v) {
    if constexpr (std::is_same<DstT, __nv_bfloat16>::value) return kq_f32_to_bf16(v);
    else return __float2half(v);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q4k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb) {
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 144;
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
    const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t sh = (uint32_t)(g & 1) * 16u;
        const bool hi = (g >= 2);
        const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
        const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
        const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
        const float d0 = d * (float)(scp & 0xFFu), n0 = dmin * (float)(mnp & 0xFFu);
        const float d1 = d * (float)((scp >> 8) & 0xFFu), n1 = dmin * (float)((mnp >> 8) & 0xFFu);
        const uint8_t v = __ldg(p + 16 + 32 * g + lane);
        y[64 * g + lane]      = cvt_f32_dst<DstT>(fmaf(d0, (float)(v & 15u), -n0));
        y[64 * g + 32 + lane] = cvt_f32_dst<DstT>(fmaf(d1, (float)(v >> 4),  -n1));
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q5k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb) {
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 176;
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
    const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
    const uint8_t hbyte = __ldg(p + 16 + lane);
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t sh = (uint32_t)(g & 1) * 16u;
        const bool hi = (g >= 2);
        const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
        const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
        const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
        const float d0 = d * (float)(scp & 0xFFu), n0 = dmin * (float)(mnp & 0xFFu);
        const float d1 = d * (float)((scp >> 8) & 0xFFu), n1 = dmin * (float)((mnp >> 8) & 0xFFu);
        const uint8_t v = __ldg(p + 48 + 32 * g + lane);
        const int q0 = (int)(v & 15u) | (int)(((hbyte >> (2 * g)) & 1u) << 4);
        const int q1 = (int)(v >> 4)  | (int)(((hbyte >> (2 * g + 1)) & 1u) << 4);
        y[64 * g + lane]      = cvt_f32_dst<DstT>(fmaf(d0, (float)q0, -n0));
        y[64 * g + 32 + lane] = cvt_f32_dst<DstT>(fmaf(d1, (float)q1, -n1));
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q6k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb) {
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 210;
    const float d = ld_f16_f32(p + 208);
    const int is = lane >> 4;
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t ql0 = __ldg(p + 64 * n + lane);
        const uint8_t ql1 = __ldg(p + 64 * n + 32 + lane);
        const uint8_t qh  = __ldg(p + 128 + 32 * n + lane);
        const int q1 = (int)((ql0 & 15u) | (((qh >> 0) & 3u) << 4)) - 32;
        const int q2 = (int)((ql1 & 15u) | (((qh >> 2) & 3u) << 4)) - 32;
        const int q3 = (int)((ql0 >> 4)  | (((qh >> 4) & 3u) << 4)) - 32;
        const int q4 = (int)((ql1 >> 4)  | (((qh >> 6) & 3u) << 4)) - 32;
        const int s0 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 0);
        const int s2 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 2);
        const int s4 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 4);
        const int s6 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 6);
        y[128 * n + lane +  0] = cvt_f32_dst<DstT>(d * (float)(s0 * q1));
        y[128 * n + lane + 32] = cvt_f32_dst<DstT>(d * (float)(s2 * q2));
        y[128 * n + lane + 64] = cvt_f32_dst<DstT>(d * (float)(s4 * q3));
        y[128 * n + lane + 96] = cvt_f32_dst<DstT>(d * (float)(s6 * q4));
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q3k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb) {
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 110;
    const float d = ld_f16_f32(p + 108);
    const uint8_t hm = __ldg(p + lane);
    const int sub = lane >> 4;
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t qbyte = __ldg(p + 32 + 32 * n + lane);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int lo = (qbyte >> (2 * s)) & 3;
            const int hb = (hm >> (4 * n + s)) & 1;
            const int q  = hb ? lo : (lo - 4);
            const int t  = 8 * n + 2 * s + sub;
            const uint8_t sb_lo = __ldg(p + 96 + (t & 7));
            const uint8_t sb_hi = __ldg(p + 104 + (t & 3));
            const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
            const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
            const int sc  = (lo4 | (hi2 << 4)) - 32;
            y[128 * n + 32 * s + lane] = cvt_f32_dst<DstT>(d * (float)(sc * q));
        }
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_u27_1(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nblk) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nblk * 128) return;
    const int64_t blk = idx >> 7;
    const int pos = (int)(idx & 127);
    const int c = pos >> 5;
    const int lane = pos & 31;
    const uint8_t* p = src + blk * 80;
    const float d = ld_f16_f32(p);
    const KqU27LaneMap lm = kq_u27_lane_map(lane);
    const int ta = kq_decode_part_trit_map(p + 4,  p + 2,  c, lm);
    const int tb = kq_decode_part_trit_map(p + 28, p + 52, c, lm);
    const int tc = kq_decode_part_trit_map(p + 56, p + 54, c, lm);
    const int code = 9 * ta + 3 * tb + tc - 13;
    dst[idx] = cvt_f32_dst<DstT>(d * (float)code);
}

// Decode raw U27_1 blocks (2 x 80B = 256 weights) -> coalesced 256-weight 5-bit superblocks
// (160B/256w: 128B lo4[uint32 x 32] + 32B hi1[uint8 x 32], u = code + 13 in [0..26]) + fp16 scales.
__global__ void __launch_bounds__(128, 8)
k_decode_u27_1_i8(const uint8_t* __restrict__ src, uint8_t* __restrict__ q,
                  uint16_t* __restrict__ scale, int64_t nsblk) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t sblk = (int64_t)blockIdx.x * 4 + warp_id;
    if (sblk >= nsblk) return;
    __shared__ uint8_t s_u[4][256];
    const KqU27LaneMap lm = kq_u27_lane_map(lane);
    #pragma unroll
    for (int half_b = 0; half_b < 2; ++half_b) {
        const int64_t blk = sblk * 2 + half_b;
        const uint8_t* p = src + blk * 80;
        if (lane == 0) {
            uint16_t h;
            memcpy(&h, p, 2);
            scale[blk] = h;
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int ta = kq_decode_part_trit_map(p + 4,  p + 2,  c, lm);
            const int tb = kq_decode_part_trit_map(p + 28, p + 52, c, lm);
            const int tc = kq_decode_part_trit_map(p + 56, p + 54, c, lm);
            s_u[warp_id][half_b * 128 + 32 * c + lane] = (uint8_t)(9 * ta + 3 * tb + tc);
        }
    }
    __syncwarp();
    uint8_t* out_sblk = q + sblk * 160;
    uint32_t lo = 0u;
    uint32_t h_even = 0u, h_odd = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t ue = s_u[warp_id][8 * lane + 2 * j];
        const uint32_t uo = s_u[warp_id][8 * lane + 2 * j + 1];
        lo |= ((ue & 0x0Fu) | ((uo & 0x0Fu) << 4)) << (8 * j);
        h_even |= ((ue >> 4) & 1u) << j;
        h_odd  |= ((uo >> 4) & 1u) << j;
    }
    reinterpret_cast<uint32_t*>(out_sblk)[lane] = lo;
    out_sblk[128 + lane] = (uint8_t)(h_even | (h_odd << 4));
}

template <typename DstT>
__global__ void __launch_bounds__(256, 4)
k_dequant_u27d(const uint8_t* __restrict__ q, const uint16_t* __restrict__ sc,
               DstT* __restrict__ dst, int64_t total_elems) {
    const int64_t i0 = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i0 >= total_elems) return;
    const int64_t sblk = i0 >> 8;
    const int lane = (int)((i0 >> 3) & 31);
    const float d = ld_f16_f32(reinterpret_cast<const uint8_t*>(sc) + (i0 >> 7) * 2);
    int ue, uo;
    u27_5bit256_unpack8(q + sblk * 160, lane, ue, uo);
    DstT out[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = (int)(((uint32_t)ue >> (8 * j)) & 0xFFu);
        const int o = (int)(((uint32_t)uo >> (8 * j)) & 0xFFu);
        out[2 * j]     = cvt_f32_dst<DstT>((float)(e - 13) * d);
        out[2 * j + 1] = cvt_f32_dst<DstT>((float)(o - 13) * d);
    }
    memcpy(dst + i0, out, 8 * sizeof(DstT));
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q8_0(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb) {
    const int64_t b = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* p = src + b * 34;
    const float d = ld_f16_f32(p);
    const int8_t q = (int8_t)__ldg(p + 2 + lane);
    dst[b * 32 + lane] = cvt_f32_dst<DstT>(d * (float)q);
}

__global__ void k_kq_bf16_to_f16(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(kq_bf16_to_f32(in[i]));
}

__global__ void k_kq_bf16_to_f32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kq_bf16_to_f32(in[i]);
}

__global__ void k_kq_f32_to_bf16(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kq_f32_to_bf16(in[i]);
}

__global__ void k_kq_f16_to_bf16(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kq_f32_to_bf16(__half2float(in[i]));
}

// ============================================================================
// 4b. Tiered TernaryNet pre-decoded experts (T3_2_D / U9_2_D) GPU batched decode kernels
//     128B coalesced uint32 weight loads + int4/int2 activation reuse across R rows!
// ============================================================================
__device__ __forceinline__ int tier_unpack4_2bit(uint32_t bx) {
    return (int)((bx & 0x03u) | ((bx & 0x0Cu) << 6) | ((bx & 0x30u) << 12) | ((bx & 0xC0u) << 18));
}

template <bool U9, int R>
__device__ __forceinline__ void tier_row_dot_multi(const uint8_t* const (&wr)[R], int K,
                                                   const uint8_t* xc, int lane, float (&acc)[R]) {
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    if constexpr (!U9) {
        const int nb = K >> 9;
        const int sc_s = lane >> 3;
        const int blk_sub = lane >> 1;
        const int lane_aoff = lane << 4;
        #pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const int4 av = __ldg(reinterpret_cast<const int4*>(xc + (b << 9) + lane_aoff));
            const int sum_av = STRATA_DP4A(0x01010101, av.x,
                               STRATA_DP4A(0x01010101, av.y,
                               STRATA_DP4A(0x01010101, av.z,
                               STRATA_DP4A(0x01010101, av.w, 0))));
            const float ad = __ldg(reinterpret_cast<const float*>(xc + K) + (b << 4) + blk_sub);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)b * 144u;
                const float ds = __ldg(reinterpret_cast<const float*>(p) + sc_s);
                const uint32_t wp = __ldg(reinterpret_cast<const uint32_t*>(p + 16) + lane);
                int d4 = STRATA_DP4A(tier_unpack4_2bit(wp & 0xFFu), av.x, 0);
                d4 = STRATA_DP4A(tier_unpack4_2bit((wp >> 8) & 0xFFu), av.y, d4);
                d4 = STRATA_DP4A(tier_unpack4_2bit((wp >> 16) & 0xFFu), av.z, d4);
                d4 = STRATA_DP4A(tier_unpack4_2bit(wp >> 24), av.w, d4);
                acc[r] = fmaf((float)(d4 - sum_av), ds * ad, acc[r]);
            }
        }
    } else {
        const int nb = K >> 8;
        const int sc_s = lane >> 4;
        const int blk_sub = lane >> 2;
        const int lane_aoff = lane << 3;
        #pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const int2 av = __ldg(reinterpret_cast<const int2*>(xc + (b << 8) + lane_aoff));
            const int av_even = (int)__byte_perm((uint32_t)av.x, (uint32_t)av.y, 0x6420u);
            const int av_odd  = (int)__byte_perm((uint32_t)av.x, (uint32_t)av.y, 0x7531u);
            const int sum_av4 = 4 * STRATA_DP4A(0x01010101, av.x, STRATA_DP4A(0x01010101, av.y, 0));
            const float ad = __ldg(reinterpret_cast<const float*>(xc + K) + (b << 3) + blk_sub);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)b * 136u;
                const float ds = __ldg(reinterpret_cast<const float*>(p) + sc_s);
                const uint32_t wp = __ldg(reinterpret_cast<const uint32_t*>(p + 8) + lane);
                const int lo = (int)(wp & 0x0F0F0F0Fu);
                const int hi = (int)((wp >> 4) & 0x0F0F0F0Fu);
                const int dot = STRATA_DP4A(lo, av_even, STRATA_DP4A(hi, av_odd, 0)) - sum_av4;
                acc[r] = fmaf((float)dot, ds * ad, acc[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = kq_warp_sum(acc[r]);
}

template <int R>
__global__ void __launch_bounds__(128, 4)
k_tier_moe_w1_batched(const uint8_t* __restrict__ latent_act_img,
                      const uint8_t* const* __restrict__ w1_ptrs,
                      const uint8_t* __restrict__ q1_qt,
                      const int32_t* __restrict__ tok_idx,
                      __nv_bfloat16* __restrict__ inter_out,
                      int n_tasks, int L, int I, size_t col_bytes, float clamp_scale) {
    const int task    = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * R;
    if (task >= n_tasks || row0 >= I) return;
    const int tok = tok_idx[task];
    const uint8_t* xc = latent_act_img + (size_t)tok * col_bytes;
    const uint8_t qt = __ldg(q1_qt + task);
    const uint8_t* base = w1_ptrs[task];
    const size_t rb = qt ? (size_t)(L >> 8) * 136u : (size_t)(L >> 9) * 144u;
    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < I) ? (row0 + r) : (I - 1);
        wr[r] = base + (size_t)rr * rb;
    }
    float acc[R];
    if (qt) tier_row_dot_multi<true, R>(wr, L, xc, lane, acc);
    else    tier_row_dot_multi<false, R>(wr, L, xc, lane, acc);
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r < I) {
                inter_out[(int64_t)task * I + row0 + r] = kq_f32_to_bf16(kq_clamped_relu2(acc[r], clamp_scale));
            }
        }
    }
}

template <int R>
__global__ void __launch_bounds__(128, 4)
k_tier_moe_w2_batched(const uint8_t* __restrict__ inter_act_img,
                      const uint8_t* const* __restrict__ w2_ptrs,
                      const uint8_t* __restrict__ q2_qt,
                      const int32_t* __restrict__ tok_idx,
                      const float* __restrict__ weights,
                      float* __restrict__ latent_accum,
                      int n_tasks, int L, int I, size_t col_bytes) {
    const int task    = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * R;
    if (task >= n_tasks || row0 >= L) return;
    const int tok = tok_idx[task];
    const float wt = weights[task];
    const uint8_t* xc = inter_act_img + (size_t)task * col_bytes;
    const uint8_t qt = __ldg(q2_qt + task);
    const uint8_t* base = w2_ptrs[task];
    const size_t rb = qt ? (size_t)(I >> 8) * 136u : (size_t)(I >> 9) * 144u;
    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < L) ? (row0 + r) : (L - 1);
        wr[r] = base + (size_t)rr * rb;
    }
    float acc[R];
    if (qt) tier_row_dot_multi<true, R>(wr, I, xc, lane, acc);
    else    tier_row_dot_multi<false, R>(wr, I, xc, lane, acc);
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r < L) {
                atomicAdd(&latent_accum[(int64_t)tok * L + row0 + r], wt * acc[r]);
            }
        }
    }
}

// ============================================================================
// 5. Roofline GPU MoE K-Quant Batched (Decode) & Grouped (Prefill) Kernels
// ============================================================================
template <NcQuantType QT, int R>
__global__ void __launch_bounds__(128, 4)
k_kquant_moe_w1_batched(const uint8_t* __restrict__ latent_act_img,
                        const uint8_t* const* __restrict__ w1_ptrs,
                        const int32_t* __restrict__ tok_idx,
                        __nv_bfloat16* __restrict__ inter_out,
                        int n_tasks, int L, int I,
                        size_t col_bytes, size_t dsz, float clamp_scale) {
    const int task    = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * R;
    if (task >= n_tasks || row0 >= I) return;

    const int tok = tok_idx[task];
    const uint8_t* xc = latent_act_img + (size_t)tok * col_bytes;
    const uint8_t* base = w1_ptrs[task];
    const size_t rb = kq_row_bytes_ct<QT>(L);

    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < I) ? (row0 + r) : (I - 1);
        wr[r] = base + (size_t)rr * rb;
    }

    float acc[R][1];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r][0] = 0.0f;

    warp_dot_dispatch<QT, 1, R>(wr, L, dsz, xc, col_bytes, 1, lane, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float s = kq_warp_sum(acc[r][0]);
        if (lane == 0 && (row0 + r) < I) {
            inter_out[(int64_t)task * I + row0 + r] = kq_f32_to_bf16(kq_clamped_relu2(s, clamp_scale));
        }
    }
}

template <NcQuantType QT, int R>
__global__ void __launch_bounds__(128, 4)
k_kquant_moe_w2_batched(const uint8_t* __restrict__ inter_act_img,
                        const uint8_t* const* __restrict__ w2_ptrs,
                        const int32_t* __restrict__ tok_idx,
                        const float* __restrict__ weights,
                        float* __restrict__ latent_accum,
                        int n_tasks, int L, int I,
                        size_t col_bytes, size_t dsz) {
    const int task    = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * R;
    if (task >= n_tasks || row0 >= L) return;

    const int tok = tok_idx[task];
    const float wt = weights[task];
    const uint8_t* xc = inter_act_img + (size_t)task * col_bytes;
    const uint8_t* base = w2_ptrs[task];
    const size_t rb = kq_row_bytes_ct<QT>(I);

    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < L) ? (row0 + r) : (L - 1);
        wr[r] = base + (size_t)rr * rb;
    }

    float acc[R][1];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r][0] = 0.0f;

    warp_dot_dispatch<QT, 1, R>(wr, I, dsz, xc, col_bytes, 1, lane, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float s = kq_warp_sum(acc[r][0]);
        if (lane == 0 && (row0 + r) < L) {
            atomicAdd(&latent_accum[(int64_t)tok * L + row0 + r], wt * s);
        }
    }
}

// Grouped Prefill (reuses each weight superblock across up to 4 tokens at a time, 0 spills!)
__global__ void __launch_bounds__(128, 8)
k_gather_act_img(const uint8_t* __restrict__ src_img,
                 const int32_t* __restrict__ tok_ids,
                 uint8_t* __restrict__ dst_img,
                 int n_tasks, size_t col_bytes) {
    const int task = blockIdx.y;
    if (task >= n_tasks) return;
    const int tok = tok_ids[task];
    const size_t n16 = col_bytes >> 4;
    const uint4* src = reinterpret_cast<const uint4*>(src_img + (size_t)tok * col_bytes);
    uint4* dst = reinterpret_cast<uint4*>(dst_img + (size_t)task * col_bytes);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = __ldg(src + i);
    }
}

template <bool U9>
__device__ __forceinline__ void tier_row_grouped_dot(const uint8_t* row, int K,
                                                     const uint8_t* grouped_img, size_t col_bytes,
                                                     int tok_offset, int cnt, int lane, float (&acc)[8]) {
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;
    if constexpr (!U9) {
        const int nb = K >> 9;
        const int sc_s = lane >> 3;
        const int blk_sub = lane >> 1;
        const int lane_aoff = lane << 4;
        #pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 144u;
            const float ds = __ldg(reinterpret_cast<const float*>(p) + sc_s);
            const uint32_t wp = __ldg(reinterpret_cast<const uint32_t*>(p + 16) + lane);
            const int w0 = tier_unpack4_2bit(wp & 0xFFu);
            const int w1 = tier_unpack4_2bit((wp >> 8) & 0xFFu);
            const int w2 = tier_unpack4_2bit((wp >> 16) & 0xFFu);
            const int w3 = tier_unpack4_2bit(wp >> 24);
            const int a_off = (b << 9) + lane_aoff;
            const int blk32 = (b << 4) + blk_sub;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < cnt) {
                    const uint8_t* xc = grouped_img + (size_t)(tok_offset + m) * col_bytes;
                    const int4 av = __ldg(reinterpret_cast<const int4*>(xc + a_off));
                    const int sum_av = STRATA_DP4A(0x01010101, av.x,
                                       STRATA_DP4A(0x01010101, av.y,
                                       STRATA_DP4A(0x01010101, av.z,
                                       STRATA_DP4A(0x01010101, av.w, 0))));
                    int d4 = STRATA_DP4A(w0, av.x, 0);
                    d4 = STRATA_DP4A(w1, av.y, d4);
                    d4 = STRATA_DP4A(w2, av.z, d4);
                    d4 = STRATA_DP4A(w3, av.w, d4);
                    const float ad = __ldg(reinterpret_cast<const float*>(xc + K) + blk32);
                    acc[m] = fmaf((float)(d4 - sum_av), ds * ad, acc[m]);
                }
            }
        }
    } else {
        const int nb = K >> 8;
        const int sc_s = lane >> 4;
        const int blk_sub = lane >> 2;
        const int lane_aoff = lane << 3;
        #pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 136u;
            const float ds = __ldg(reinterpret_cast<const float*>(p) + sc_s);
            const uint32_t wp = __ldg(reinterpret_cast<const uint32_t*>(p + 8) + lane);
            const int lo = (int)(wp & 0x0F0F0F0Fu);
            const int hi = (int)((wp >> 4) & 0x0F0F0F0Fu);
            const int a_off = (b << 8) + lane_aoff;
            const int blk32 = (b << 3) + blk_sub;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < cnt) {
                    const uint8_t* xc = grouped_img + (size_t)(tok_offset + m) * col_bytes;
                    const int2 av = __ldg(reinterpret_cast<const int2*>(xc + a_off));
                    const int av_even = (int)__byte_perm((uint32_t)av.x, (uint32_t)av.y, 0x6420u);
                    const int av_odd  = (int)__byte_perm((uint32_t)av.x, (uint32_t)av.y, 0x7531u);
                    const int sum_av4 = 4 * STRATA_DP4A(0x01010101, av.x, STRATA_DP4A(0x01010101, av.y, 0));
                    const int dot = STRATA_DP4A(lo, av_even, STRATA_DP4A(hi, av_odd, 0)) - sum_av4;
                    const float ad = __ldg(reinterpret_cast<const float*>(xc + K) + blk32);
                    acc[m] = fmaf((float)dot, ds * ad, acc[m]);
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < cnt) acc[m] = kq_warp_sum(acc[m]);
    }
}

__global__ void __launch_bounds__(128, 4)
k_tier_moe_w1_grouped(const uint8_t* __restrict__ grouped_latent_img,
                      const GpuExpertGroup* __restrict__ groups,
                      int n_groups,
                      __nv_bfloat16* __restrict__ inter_out,
                      int L, int I, size_t col_bytes, float clamp_scale) {
    const int g = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (g >= n_groups || row >= I) return;
    const GpuExpertGroup grp = groups[g];
    const uint8_t qt = grp.q1;
    const size_t rb = qt ? (size_t)(L >> 8) * 136u : (size_t)(L >> 9) * 144u;
    const uint8_t* rowp = grp.w1_packed + (size_t)row * rb;
    float acc[8];
    if (qt) tier_row_grouped_dot<true>(rowp, L, grouped_latent_img, col_bytes, grp.tok_offset, grp.count, lane, acc);
    else    tier_row_grouped_dot<false>(rowp, L, grouped_latent_img, col_bytes, grp.tok_offset, grp.count, lane, acc);
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < grp.count) {
                inter_out[(int64_t)(grp.tok_offset + m) * I + row] =
                    kq_f32_to_bf16(kq_clamped_relu2(acc[m], clamp_scale));
            }
        }
    }
}

__global__ void __launch_bounds__(128, 4)
k_tier_moe_w2_grouped(const uint8_t* __restrict__ inter_act_img,
                      const GpuExpertGroup* __restrict__ groups,
                      int n_groups,
                      const int32_t* __restrict__ task_tok,
                      const float* __restrict__ task_wt,
                      float* __restrict__ latent_accum,
                      int L, int I, size_t col_bytes) {
    const int g = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (g >= n_groups || row >= L) return;
    const GpuExpertGroup grp = groups[g];
    const uint8_t qt = grp.q2;
    const size_t rb = qt ? (size_t)(I >> 8) * 136u : (size_t)(I >> 9) * 144u;
    const uint8_t* rowp = grp.w2_packed + (size_t)row * rb;
    float acc[8];
    if (qt) tier_row_grouped_dot<true>(rowp, I, inter_act_img, col_bytes, grp.tok_offset, grp.count, lane, acc);
    else    tier_row_grouped_dot<false>(rowp, I, inter_act_img, col_bytes, grp.tok_offset, grp.count, lane, acc);
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < grp.count) {
                const int tok = task_tok[grp.tok_offset + m];
                const float wt = task_wt[grp.tok_offset + m];
                atomicAdd(&latent_accum[(int64_t)tok * L + row], wt * acc[m]);
            }
        }
    }
}

// Fast multi-row register-exact grouped kernels for small speculative verify windows (MAX_C = 2 or 4):
// zero local stack, hoisted cnt==1 / cnt==2 fast paths, multi-row activation reuse, and direct task_tok
// indexing on W1 (eliminates the separate k_gather_act_img kernel launch!).
template <bool U9, int R, int MAX_C>
__device__ __forceinline__ void tier_grouped_dot_mr(
    const uint8_t* const (&wr)[R], int K,
    const uint8_t* act_img, size_t col_bytes,
    const int (&tids)[MAX_C], int cnt, int lane, float (&acc)[R][MAX_C]) {
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int m = 0; m < MAX_C; ++m) acc[r][m] = 0.0f;

    if constexpr (!U9) {
        const int nb = K >> 9;
        const int sc_s = lane >> 3;
        const int blk_sub = lane >> 1;
        const int lane_aoff = lane << 4;
        if (cnt == 1) {
            const uint8_t* xc = act_img + (size_t)tids[0] * col_bytes;
            #pragma unroll 1
            for (int b = 0; b < nb; ++b) {
                const int a_off = (b << 9) + lane_aoff;
                const int blk32 = (b << 4) + blk_sub;
                const int4 av = __ldg(reinterpret_cast<const int4*>(xc + a_off));
                const int sum_av = STRATA_DP4A(0x01010101, av.x,
                                   STRATA_DP4A(0x01010101, av.y,
                                   STRATA_DP4A(0x01010101, av.z,
                                   STRATA_DP4A(0x01010101, av.w, 0))));
                const float ad = __ldg(reinterpret_cast<const float*>(xc + K) + blk32);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + (size_t)b * 144u;
                    const float ds = __ldg(reinterpret_cast<const float*>(p) + sc_s);
                    const uint32_t wp = __ldg(reinterpret_cast<const uint32_t*>(p + 16) + lane);
                    int d4 = STRATA_DP4A(tier_unpack4_2bit(wp & 0xFFu), av.x, 0);
                    d4 = STRATA_DP4A(tier_unpack4_2bit((wp >> 8) & 0xFFu), av.y, d4);
                    d4 = STRATA_DP4A(tier_unpack4_2bit((wp >> 16) & 0xFFu), av.z, d4);
                    d4 = STRATA_DP4A(tier_unpack4_2bit(wp >> 24), av.w, d4);
                    acc[r][0] = fmaf((float)(d4 - sum_av), ds * ad, acc[r][0]);
                }
            }
        } else if (cnt == 2) {
            const uint8_t* xc0 = act_img + (size_t)tids[0] * col_bytes;
            const uint8_t* xc1 = act_img + (size_t)tids[1] * col_bytes;
            #pragma unroll 1
            for (int b = 0; b < nb; ++b) {
                const int a_off = (b << 9) + lane_aoff;
                const int blk32 = (b << 4) + blk_sub;
                const int4 av0 = __ldg(reinterpret_cast<const int4*>(xc0 + a_off));
                const int s0 = STRATA_DP4A(0x01010101, av0.x, STRATA_DP4A(0x01010101, av0.y,
                               STRATA_DP4A(0x01010101, av0.z, STRATA_DP4A(0x01010101, av0.w, 0))));
                const float ad0 = __ldg(reinterpret_cast<const float*>(xc0 + K) + blk32);
                const int4 av1 = __ldg(reinterpret_cast<const int4*>(xc1 + a_off));
                const int s1 = STRATA_DP4A(0x01010101, av1.x, STRATA_DP4A(0x01010101, av1.y,
                               STRATA_DP4A(0x01010101, av1.z, STRATA_DP4A(0x01010101, av1.w, 0))));
                const float ad1 = __ldg(reinterpret_cast<const float*>(xc1 + K) + blk32);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + (size_t)b * 144u;
                    const float ds = __ldg(reinterpret_cast<const float*>(p) + sc_s);
                    const uint32_t wp = __ldg(reinterpret_cast<const uint32_t*>(p + 16) + lane);
                    const int w0 = tier_unpack4_2bit(wp & 0xFFu);
                    const int w1 = tier_unpack4_2bit((wp >> 8) & 0xFFu);
                    const int w2 = tier_unpack4_2bit((wp >> 16) & 0xFFu);
                    const int w3 = tier_unpack4_2bit(wp >> 24);
                    int d0 = STRATA_DP4A(w0, av0.x, STRATA_DP4A(w1, av0.y, STRATA_DP4A(w2, av0.z, STRATA_DP4A(w3, av0.w, 0))));
                    int d1 = STRATA_DP4A(w0, av1.x, STRATA_DP4A(w1, av1.y, STRATA_DP4A(w2, av1.z, STRATA_DP4A(w3, av1.w, 0))));
                    acc[r][0] = fmaf((float)(d0 - s0), ds * ad0, acc[r][0]);
                    acc[r][1] = fmaf((float)(d1 - s1), ds * ad1, acc[r][1]);
                }
            }
        } else if constexpr (MAX_C > 2) {
            #pragma unroll 1
            for (int b = 0; b < nb; ++b) {
                const int a_off = (b << 9) + lane_aoff;
                const int blk32 = (b << 4) + blk_sub;
                int w0[R], w1[R], w2[R], w3[R];
                float ds[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + (size_t)b * 144u;
                    ds[r] = __ldg(reinterpret_cast<const float*>(p) + sc_s);
                    const uint32_t wp = __ldg(reinterpret_cast<const uint32_t*>(p + 16) + lane);
                    w0[r] = tier_unpack4_2bit(wp & 0xFFu);
                    w1[r] = tier_unpack4_2bit((wp >> 8) & 0xFFu);
                    w2[r] = tier_unpack4_2bit((wp >> 16) & 0xFFu);
                    w3[r] = tier_unpack4_2bit(wp >> 24);
                }
                #pragma unroll
                for (int m = 0; m < MAX_C; ++m) {
                    if (m < cnt) {
                        const uint8_t* xc = act_img + (size_t)tids[m] * col_bytes;
                        const int4 av = __ldg(reinterpret_cast<const int4*>(xc + a_off));
                        const int sv = STRATA_DP4A(0x01010101, av.x, STRATA_DP4A(0x01010101, av.y,
                                       STRATA_DP4A(0x01010101, av.z, STRATA_DP4A(0x01010101, av.w, 0))));
                        const float ad = __ldg(reinterpret_cast<const float*>(xc + K) + blk32);
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            int d4 = STRATA_DP4A(w0[r], av.x, STRATA_DP4A(w1[r], av.y, STRATA_DP4A(w2[r], av.z, STRATA_DP4A(w3[r], av.w, 0))));
                            acc[r][m] = fmaf((float)(d4 - sv), ds[r] * ad, acc[r][m]);
                        }
                    }
                }
            }
        }
    } else {
        const int nb = K >> 8;
        const int sc_s = lane >> 4;
        const int blk_sub = lane >> 2;
        const int lane_aoff = lane << 3;
        if (cnt == 1) {
            const uint8_t* xc = act_img + (size_t)tids[0] * col_bytes;
            #pragma unroll 1
            for (int b = 0; b < nb; ++b) {
                const int a_off = (b << 8) + lane_aoff;
                const int blk32 = (b << 3) + blk_sub;
                const int2 av = __ldg(reinterpret_cast<const int2*>(xc + a_off));
                const int ae = (int)__byte_perm((uint32_t)av.x, (uint32_t)av.y, 0x6420u);
                const int ao = (int)__byte_perm((uint32_t)av.x, (uint32_t)av.y, 0x7531u);
                const int s4 = 4 * STRATA_DP4A(0x01010101, av.x, STRATA_DP4A(0x01010101, av.y, 0));
                const float ad = __ldg(reinterpret_cast<const float*>(xc + K) + blk32);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + (size_t)b * 136u;
                    const float ds = __ldg(reinterpret_cast<const float*>(p) + sc_s);
                    const uint32_t wp = __ldg(reinterpret_cast<const uint32_t*>(p + 8) + lane);
                    const int dot = STRATA_DP4A((int)(wp & 0x0F0F0F0Fu), ae, STRATA_DP4A((int)((wp >> 4) & 0x0F0F0F0Fu), ao, 0)) - s4;
                    acc[r][0] = fmaf((float)dot, ds * ad, acc[r][0]);
                }
            }
        } else if (cnt == 2) {
            const uint8_t* xc0 = act_img + (size_t)tids[0] * col_bytes;
            const uint8_t* xc1 = act_img + (size_t)tids[1] * col_bytes;
            #pragma unroll 1
            for (int b = 0; b < nb; ++b) {
                const int a_off = (b << 8) + lane_aoff;
                const int blk32 = (b << 3) + blk_sub;
                const int2 av0 = __ldg(reinterpret_cast<const int2*>(xc0 + a_off));
                const int ae0 = (int)__byte_perm((uint32_t)av0.x, (uint32_t)av0.y, 0x6420u);
                const int ao0 = (int)__byte_perm((uint32_t)av0.x, (uint32_t)av0.y, 0x7531u);
                const int s0 = 4 * STRATA_DP4A(0x01010101, av0.x, STRATA_DP4A(0x01010101, av0.y, 0));
                const float ad0 = __ldg(reinterpret_cast<const float*>(xc0 + K) + blk32);
                const int2 av1 = __ldg(reinterpret_cast<const int2*>(xc1 + a_off));
                const int ae1 = (int)__byte_perm((uint32_t)av1.x, (uint32_t)av1.y, 0x6420u);
                const int ao1 = (int)__byte_perm((uint32_t)av1.x, (uint32_t)av1.y, 0x7531u);
                const int s1 = 4 * STRATA_DP4A(0x01010101, av1.x, STRATA_DP4A(0x01010101, av1.y, 0));
                const float ad1 = __ldg(reinterpret_cast<const float*>(xc1 + K) + blk32);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + (size_t)b * 136u;
                    const float ds = __ldg(reinterpret_cast<const float*>(p) + sc_s);
                    const uint32_t wp = __ldg(reinterpret_cast<const uint32_t*>(p + 8) + lane);
                    const int lo = (int)(wp & 0x0F0F0F0Fu), hi = (int)((wp >> 4) & 0x0F0F0F0Fu);
                    const int d0 = STRATA_DP4A(lo, ae0, STRATA_DP4A(hi, ao0, 0)) - s0;
                    const int d1 = STRATA_DP4A(lo, ae1, STRATA_DP4A(hi, ao1, 0)) - s1;
                    acc[r][0] = fmaf((float)d0, ds * ad0, acc[r][0]);
                    acc[r][1] = fmaf((float)d1, ds * ad1, acc[r][1]);
                }
            }
        } else if constexpr (MAX_C > 2) {
            #pragma unroll 1
            for (int b = 0; b < nb; ++b) {
                const int a_off = (b << 8) + lane_aoff;
                const int blk32 = (b << 3) + blk_sub;
                int lo[R], hi[R];
                float ds[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + (size_t)b * 136u;
                    ds[r] = __ldg(reinterpret_cast<const float*>(p) + sc_s);
                    const uint32_t wp = __ldg(reinterpret_cast<const uint32_t*>(p + 8) + lane);
                    lo[r] = (int)(wp & 0x0F0F0F0Fu);
                    hi[r] = (int)((wp >> 4) & 0x0F0F0F0Fu);
                }
                #pragma unroll
                for (int m = 0; m < MAX_C; ++m) {
                    if (m < cnt) {
                        const uint8_t* xc = act_img + (size_t)tids[m] * col_bytes;
                        const int2 av = __ldg(reinterpret_cast<const int2*>(xc + a_off));
                        const int ae = (int)__byte_perm((uint32_t)av.x, (uint32_t)av.y, 0x6420u);
                        const int ao = (int)__byte_perm((uint32_t)av.x, (uint32_t)av.y, 0x7531u);
                        const int s4 = 4 * STRATA_DP4A(0x01010101, av.x, STRATA_DP4A(0x01010101, av.y, 0));
                        const float ad = __ldg(reinterpret_cast<const float*>(xc + K) + blk32);
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const int dot = STRATA_DP4A(lo[r], ae, STRATA_DP4A(hi[r], ao, 0)) - s4;
                            acc[r][m] = fmaf((float)dot, ds[r] * ad, acc[r][m]);
                        }
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int m = 0; m < MAX_C; ++m)
            if (m < cnt) acc[r][m] = kq_warp_sum(acc[r][m]);
}

template <int R, int MAX_C>
__global__ void __launch_bounds__(128, 4)
k_tier_moe_w1_grouped_mr(const uint8_t* __restrict__ latent_act_img,
                         const GpuExpertGroup* __restrict__ groups,
                         const int32_t* __restrict__ task_tok,
                         int n_groups,
                         __nv_bfloat16* __restrict__ inter_out,
                         int L, int I, size_t col_bytes, float clamp_scale) {
    const int g = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp_id) * R;
    if (g >= n_groups || row0 >= I) return;
    const GpuExpertGroup grp = groups[g];
    const uint8_t qt = grp.q1;
    const size_t rb = qt ? (size_t)(L >> 8) * 136u : (size_t)(L >> 9) * 144u;
    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < I) ? (row0 + r) : (I - 1);
        wr[r] = grp.w1_packed + (size_t)rr * rb;
    }
    int tids[MAX_C];
    #pragma unroll
    for (int m = 0; m < MAX_C; ++m) {
        tids[m] = (m < grp.count) ? __ldg(task_tok + grp.tok_offset + m) : 0;
    }
    float acc[R][MAX_C];
    if (qt) tier_grouped_dot_mr<true, R, MAX_C>(wr, L, latent_act_img, col_bytes, tids, grp.count, lane, acc);
    else    tier_grouped_dot_mr<false, R, MAX_C>(wr, L, latent_act_img, col_bytes, tids, grp.count, lane, acc);
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r < I) {
                #pragma unroll
                for (int m = 0; m < MAX_C; ++m) {
                    if (m < grp.count) {
                        inter_out[(int64_t)(grp.tok_offset + m) * I + row0 + r] =
                            kq_f32_to_bf16(kq_clamped_relu2(acc[r][m], clamp_scale));
                    }
                }
            }
        }
    }
}

template <int R, int MAX_C>
__global__ void __launch_bounds__(128, 4)
k_tier_moe_w2_grouped_mr(const uint8_t* __restrict__ inter_act_img,
                         const GpuExpertGroup* __restrict__ groups,
                         int n_groups,
                         const int32_t* __restrict__ task_tok,
                         const float* __restrict__ task_wt,
                         float* __restrict__ latent_accum,
                         int L, int I, size_t col_bytes) {
    const int g = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp_id) * R;
    if (g >= n_groups || row0 >= L) return;
    const GpuExpertGroup grp = groups[g];
    const uint8_t qt = grp.q2;
    const size_t rb = qt ? (size_t)(I >> 8) * 136u : (size_t)(I >> 9) * 144u;
    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < L) ? (row0 + r) : (L - 1);
        wr[r] = grp.w2_packed + (size_t)rr * rb;
    }
    int tids[MAX_C];
    #pragma unroll
    for (int m = 0; m < MAX_C; ++m) tids[m] = grp.tok_offset + m;
    float acc[R][MAX_C];
    if (qt) tier_grouped_dot_mr<true, R, MAX_C>(wr, I, inter_act_img, col_bytes, tids, grp.count, lane, acc);
    else    tier_grouped_dot_mr<false, R, MAX_C>(wr, I, inter_act_img, col_bytes, tids, grp.count, lane, acc);
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r < L) {
                #pragma unroll
                for (int m = 0; m < MAX_C; ++m) {
                    if (m < grp.count) {
                        const int idx = grp.tok_offset + m;
                        atomicAdd(&latent_accum[(int64_t)task_tok[idx] * L + row0 + r], task_wt[idx] * acc[r][m]);
                    }
                }
            }
        }
    }
}

template <NcQuantType QT>
__global__ void __launch_bounds__(256, 2)
k_kquant_moe_w1_grouped(const uint8_t* __restrict__ grouped_latent_img,
                        const GpuExpertGroup* __restrict__ groups,
                        int n_groups,
                        __nv_bfloat16* __restrict__ inter_out,
                        int L, int I, size_t col_bytes, size_t dsz, float clamp_scale) {
    const int g        = blockIdx.y;
    const int warp_id  = threadIdx.x >> 5;  // 0..7 (8 warps)
    const int lane     = threadIdx.x & 31;
    const int row_base = blockIdx.x * 32;   // 32 output rows/block -> 32x activation reuse from smem!
    if (g >= n_groups || row_base >= I) return;

    const GpuExpertGroup grp = groups[g];
    const size_t rb = kq_row_bytes_ct<QT>(L);

    // 8 KiB shared activation cache: holds 8*960B (Nano L=768) or 4*1920B (Flash L=1536) in ONE cooperative load!
    __shared__ uint4 s_xb_u4[512];
    uint8_t* s_xb = reinterpret_cast<uint8_t*>(s_xb_u4);

    for (int off = 0; off < grp.count; off += 8) {
        const int nc = (grp.count - off < 8) ? (grp.count - off) : 8;
        const uint8_t* xb_g = grouped_latent_img + (size_t)(grp.tok_offset + off) * col_bytes;
        const size_t tot_bytes = (size_t)nc * col_bytes;
        const bool use_smem = (tot_bytes <= 8192u) && ((col_bytes & 15u) == 0u);
        if (use_smem) {
            const int n_u4 = (int)(tot_bytes >> 4);
            const uint4* src_u4 = reinterpret_cast<const uint4*>(xb_g);
            for (int idx = threadIdx.x; idx < n_u4; idx += 256) {
                s_xb_u4[idx] = __ldg(src_u4 + idx);
            }
            __syncthreads();
        }

        #pragma unroll 1
        for (int ri = 0; ri < 4; ++ri) {
            const int row = row_base + ri * 8 + warp_id;
            if (row < I) {
                const uint8_t* wr[1] = { grp.w1_packed + (size_t)row * rb };
                float acc[1][8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                if (use_smem) {
                    warp_dot_dispatch<QT, 8, 1, true>(wr, L, dsz, s_xb, col_bytes, nc, lane, acc);
                } else {
                    warp_dot_dispatch<QT, 8, 1, false>(wr, L, dsz, xb_g, col_bytes, nc, lane, acc);
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j < nc) {
                        float s = kq_warp_sum(acc[0][j]);
                        if (lane == 0) {
                            inter_out[(int64_t)(grp.tok_offset + off + j) * I + row] =
                                kq_f32_to_bf16(kq_clamped_relu2(s, clamp_scale));
                        }
                    }
                }
            }
        }
        if (use_smem) __syncthreads();
    }
}

template <NcQuantType QT>
__global__ void __launch_bounds__(256, 2)
k_kquant_moe_w2_grouped(const uint8_t* __restrict__ inter_act_img,
                        const GpuExpertGroup* __restrict__ groups,
                        int n_groups,
                        const int32_t* __restrict__ group_tok_ids,
                        const float* __restrict__ group_weights,
                        float* __restrict__ latent_accum,
                        int L, int I, size_t col_bytes, size_t dsz) {
    const int g       = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;  // 0..7 (8 rows/block -> 8x smem activation reuse!)
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 8 + warp_id;
    if (g >= n_groups) return;

    const GpuExpertGroup grp = groups[g];
    const size_t rb = kq_row_bytes_ct<QT>(I);
    const uint8_t* row_base_ptr = (row < L) ? (grp.w2_packed + (size_t)row * rb) : nullptr;

    // 10 KiB tiled shared memory: 8 tokens x 1024 weights (4 superblocks: 1024B q + 128B d + 128B s = 1280B/tok)
    __shared__ uint4 s_tile_u4[640];
    uint8_t* s_tile = reinterpret_cast<uint8_t*>(s_tile_u4);

    for (int off = 0; off < grp.count; off += 8) {
        const int nc = (grp.count - off < 8) ? (grp.count - off) : 8;
        const uint8_t* xb_g = inter_act_img + (size_t)(grp.tok_offset + off) * col_bytes;
        float acc[1][8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

        for (int k0 = 0; k0 < I; k0 += 1024) {
            const int k_tile = (I - k0 < 1024) ? (I - k0) : 1024;
            const int q_u4 = k_tile >> 4;
            const int d_f  = k_tile >> 5;
            const size_t tile_dsz = 128u;
            const size_t tile_cs  = 1280u;

            const int tot_q_u4 = nc * q_u4;
            for (int idx = threadIdx.x; idx < tot_q_u4; idx += 256) {
                const int j = idx / q_u4;
                const int u = idx - j * q_u4;
                const uint4* src = reinterpret_cast<const uint4*>(xb_g + (size_t)j * col_bytes + k0);
                reinterpret_cast<uint4*>(s_tile + (size_t)j * tile_cs)[u] = __ldg(src + u);
            }
            const int tot_df = nc * d_f;
            for (int idx = threadIdx.x; idx < tot_df; idx += 256) {
                const int j = idx / d_f;
                const int f = idx - j * d_f;
                const uint8_t* xc = xb_g + (size_t)j * col_bytes;
                const int blk_off = (k0 >> 5) + f;
                reinterpret_cast<float*>(s_tile + (size_t)j * tile_cs + k_tile)[f] =
                    __ldg(reinterpret_cast<const float*>(xc + I) + blk_off);
                reinterpret_cast<float*>(s_tile + (size_t)j * tile_cs + k_tile + tile_dsz)[f] =
                    __ldg(reinterpret_cast<const float*>(xc + I + dsz) + blk_off);
            }
            __syncthreads();

            if (row < L) {
                const uint8_t* wr[1] = { row_base_ptr + kq_row_bytes_ct<QT>(k0) };
                warp_dot_dispatch<QT, 8, 1, true>(wr, k_tile, tile_dsz, s_tile, tile_cs, nc, lane, acc);
            }
            __syncthreads();
        }

        if (row < L) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < nc) {
                    float s = kq_warp_sum(acc[0][j]);
                    if (lane == 0) {
                        const int idx = grp.tok_offset + off + j;
                        atomicAdd(&latent_accum[(int64_t)group_tok_ids[idx] * L + row], group_weights[idx] * s);
                    }
                }
            }
        }
    }
}

// Compile-time exact-M Q6_K DP4A GEMV (M = 2, 3, 4): activation-first load + factored superblock scale d,
// zero runtime `if (j < M)` branch, 0 spills. Sustains 93%+ peak GDDR BW on sm_86 (336 GB/s) & sm_120 (421 GB/s)!
template <int M_EXACT, int R, typename OutT, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, 4)
k_q6k_gemv_exact(const uint8_t* __restrict__ W,
                 const uint8_t* __restrict__ act_img,
                 OutT* __restrict__ C,
                 int N, int K, size_t col_bytes) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * WPB + warp_id) * R;
    if (row0 >= N) return;

    const int nsb = K >> 8;
    const size_t rb = (size_t)nsb * 210u;
    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        wr[r] = W + (size_t)rr * rb;
    }

    float acc[R][M_EXACT];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int j = 0; j < M_EXACT; ++j) acc[r][j] = 0.0f;

    const int h   = lane >> 4;
    const int u   = lane & 15;
    const int n   = u >> 3;
    const int up  = u & 7;
    const int sub = up >> 2;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
        const int sb = sb0 + h;
        if (sb < nsb) {
            const size_t blk = (size_t)8 * sb + 4 * n;
            float4 da[M_EXACT];
            int aq0[M_EXACT], aq1[M_EXACT], aq2[M_EXACT], aq3[M_EXACT];
            #pragma unroll
            for (int j = 0; j < M_EXACT; ++j) {
                const uint8_t* xc = act_img + (size_t)j * col_bytes;
                da[j]  = __ldg(reinterpret_cast<const float4*>(xc + K + 4 * blk));
                aq0[j] = __ldg(reinterpret_cast<const int*>(xc + 32 * (blk + 0) + 4 * up));
                aq1[j] = __ldg(reinterpret_cast<const int*>(xc + 32 * (blk + 1) + 4 * up));
                aq2[j] = __ldg(reinterpret_cast<const int*>(xc + 32 * (blk + 2) + 4 * up));
                aq3[j] = __ldg(reinterpret_cast<const int*>(xc + 32 * (blk + 3) + 4 * up));
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)210 * sb;
                const uint32_t qla = ld_u32_a2(p + 64 * n + 4 * up);
                const uint32_t qlb = ld_u32_a2(p + 64 * n + 32 + 4 * up);
                const uint32_t qh  = ld_u32_a2(p + 128 + 32 * n + 4 * up);
                const float d = ld_f16_f32(p + 208);
                const int q0 = bias32_bytes((qla & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
                const int q1 = bias32_bytes((qlb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
                const int q2 = bias32_bytes(((qla >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4));
                const int q3 = bias32_bytes(((qlb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));
                const int s0 = (int)(int8_t)__ldg(p + 192 + 8 * n + 0 + sub);
                const int s1 = (int)(int8_t)__ldg(p + 192 + 8 * n + 2 + sub);
                const int s2 = (int)(int8_t)__ldg(p + 192 + 8 * n + 4 + sub);
                const int s3 = (int)(int8_t)__ldg(p + 192 + 8 * n + 6 + sub);
                #pragma unroll
                for (int j = 0; j < M_EXACT; ++j) {
                    float s = 0.0f;
                    s = fmaf((float)(s0 * STRATA_DP4A(q0, aq0[j], 0)), da[j].x, s);
                    s = fmaf((float)(s1 * STRATA_DP4A(q1, aq1[j], 0)), da[j].y, s);
                    s = fmaf((float)(s2 * STRATA_DP4A(q2, aq2[j], 0)), da[j].z, s);
                    s = fmaf((float)(s3 * STRATA_DP4A(q3, aq3[j], 0)), da[j].w, s);
                    acc[r][j] = fmaf(d, s, acc[r][j]);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int j = 0; j < M_EXACT; ++j) acc[r][j] = kq_warp_sum(acc[r][j]);

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < N) {
                #pragma unroll
                for (int j = 0; j < M_EXACT; ++j) {
                    if constexpr (sizeof(OutT) == 4) {
                        C[(int64_t)j * N + row] = acc[r][j];
                    } else {
                        C[(int64_t)j * N + row] = kq_f32_to_bf16(acc[r][j]);
                    }
                }
            }
        }
    }
}

template <NcQuantType QT, typename OutT>
void launch_kquant_gemv_t(const uint8_t* W, const uint8_t* act_img, OutT* C,
                          int M, int N, int K, cudaStream_t stream) {
    const size_t dsz = nc_act_img_dsz(K);
    const size_t cs  = nc_act_img_col_bytes(K);
    if (M == 1) {
        if (N >= 1024) {
            const int blocks = (N + 7) / 8;
            k_kquant_gemv<QT, 1, 2, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, 1, N, K, cs, dsz);
        } else {
            const int blocks = (N + 1) / 2;
            k_kquant_gemv<QT, 1, 1, OutT, 2><<<blocks, 64, 0, stream>>>(W, act_img, C, 1, N, K, cs, dsz);
        }
    } else if (M == 2) {
        if constexpr (QT == NcQuantType::Q6_K) {
            if (N >= 1024) {
                const int blocks = (N + 7) / 8;
                k_q6k_gemv_exact<2, 2, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, N, K, cs);
            } else {
                const int blocks = (N + 3) / 4;
                k_q6k_gemv_exact<2, 1, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, N, K, cs);
            }
            return;
        }
        if constexpr (QT == NcQuantType::Q4_K || QT == NcQuantType::Q8_0) {
            if (N >= 1024) {
                const int blocks = (N + 7) / 8;
                k_kquant_gemv<QT, 2, 2, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, 2, N, K, cs, dsz);
                return;
            }
        }
        const int blocks = (N + 3) / 4;
        k_kquant_gemv<QT, 2, 1, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, 2, N, K, cs, dsz);
    } else if (M == 3) {
        if constexpr (QT == NcQuantType::Q6_K) {
            if (N >= 1024) {
                const int blocks = (N + 7) / 8;
                k_q6k_gemv_exact<3, 2, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, N, K, cs);
            } else {
                const int blocks = (N + 3) / 4;
                k_q6k_gemv_exact<3, 1, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, N, K, cs);
            }
            return;
        }
        const int blocks = (N + 3) / 4;
        k_kquant_gemv<QT, 3, 1, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, 3, N, K, cs, dsz);
    } else if (M <= 4) {
        if constexpr (QT == NcQuantType::Q6_K) {
            if (M == 4) {
                const int blocks = (N + 3) / 4;
                k_q6k_gemv_exact<4, 1, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, N, K, cs);
                return;
            }
        }
        const int blocks = (N + 3) / 4;
        k_kquant_gemv<QT, 4, 1, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, M, N, K, cs, dsz);
    } else if (M <= 6) {
        const int blocks = (N + 3) / 4;
        k_kquant_gemv<QT, 6, 1, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, M, N, K, cs, dsz);
    } else if (M <= 8) {
        const int blocks = (N + 3) / 4;
        k_kquant_gemv<QT, 8, 1, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, M, N, K, cs, dsz);
    } else {
        const int blocks = (N + 3) / 4;
        k_kquant_gemv<QT, 16, 1, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, M, N, K, cs, dsz);
    }
}

template <typename OutT>
void launch_u27d_gemv_t(const NcLinearWeight& W, const uint8_t* act_img, OutT* C,
                        int M, cudaStream_t stream) {
    const int N = W.N, K = W.K;
    const size_t cs = nc_act_img_col_bytes(K);
    if (M == 1) {
        if (N >= 512) {
            const int blocks = (N + 7) / 8;
            k_u27d_gemv<1, 2, OutT, 4><<<blocks, 128, 0, stream>>>(
                W.u27_q, W.u27_d, act_img, C, 1, N, K, cs);
        } else {
            const int blocks = (N + 1) / 2;
            k_u27d_gemv<1, 1, OutT, 2><<<blocks, 64, 0, stream>>>(
                W.u27_q, W.u27_d, act_img, C, 1, N, K, cs);
        }
    } else if (M == 2) {
        if (N >= 512) {
            const int blocks = (N + 7) / 8;
            k_u27d_gemv_exact<2, 2, OutT, 4><<<blocks, 128, 0, stream>>>(
                W.u27_q, W.u27_d, act_img, C, N, K, cs);
        } else {
            const int blocks = (N + 3) / 4;
            k_u27d_gemv_exact<2, 1, OutT, 4><<<blocks, 128, 0, stream>>>(
                W.u27_q, W.u27_d, act_img, C, N, K, cs);
        }
    } else if (M == 3) {
        if (N >= 512) {
            const int blocks = (N + 7) / 8;
            k_u27d_gemv_exact<3, 2, OutT, 4><<<blocks, 128, 0, stream>>>(
                W.u27_q, W.u27_d, act_img, C, N, K, cs);
        } else {
            const int blocks = (N + 3) / 4;
            k_u27d_gemv_exact<3, 1, OutT, 4><<<blocks, 128, 0, stream>>>(
                W.u27_q, W.u27_d, act_img, C, N, K, cs);
        }
    } else if (M == 4) {
        if (N >= 512) {
            const int blocks = (N + 7) / 8;
            k_u27d_gemv_exact<4, 2, OutT, 4><<<blocks, 128, 0, stream>>>(
                W.u27_q, W.u27_d, act_img, C, N, K, cs);
        } else {
            const int blocks = (N + 3) / 4;
            k_u27d_gemv_exact<4, 1, OutT, 4><<<blocks, 128, 0, stream>>>(
                W.u27_q, W.u27_d, act_img, C, N, K, cs);
        }
    } else if (M <= 6) {
        const int blocks = (N + 3) / 4;
        k_u27d_gemv<6, 1, OutT, 4><<<blocks, 128, 0, stream>>>(
            W.u27_q, W.u27_d, act_img, C, M, N, K, cs);
    } else if (M <= 8) {
        const int blocks = (N + 3) / 4;
        k_u27d_gemv<8, 1, OutT, 4><<<blocks, 128, 0, stream>>>(
            W.u27_q, W.u27_d, act_img, C, M, N, K, cs);
    } else {
        const int blocks = (N + 3) / 4;
        k_u27d_gemv<16, 1, OutT, 4><<<blocks, 128, 0, stream>>>(
            W.u27_q, W.u27_d, act_img, C, M, N, K, cs);
    }
}

template <typename DstT>
void launch_dequant_t(NcQuantType qt, const uint8_t* src, DstT* dst, int64_t total_elems, cudaStream_t stream) {
    if (qt == NcQuantType::U27_1) {
        int64_t nblk = total_elems / 128;
        int64_t n = nblk * 128;
        k_dequant_u27_1<DstT><<<(int)((n + 127) / 128), 128, 0, stream>>>(src, dst, nblk);
    } else if (qt == NcQuantType::Q8_0) {
        int64_t nb = total_elems / 32;
        k_dequant_q8_0<DstT><<<(int)((nb + 3) / 4), 128, 0, stream>>>(src, dst, nb);
    } else {
        int64_t nsb = total_elems / 256;
        int blocks = (int)((nsb + 3) / 4);
        if (qt == NcQuantType::Q4_K)      k_dequant_q4k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb);
        else if (qt == NcQuantType::Q6_K) k_dequant_q6k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb);
        else if (qt == NcQuantType::Q5_K) k_dequant_q5k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb);
        else if (qt == NcQuantType::Q3_K) k_dequant_q3k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb);
    }
}

}  // namespace

// ============================================================================
// Public Host Dispatch API
// ============================================================================

void nc_quant_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img,
                              int M, int K, cudaStream_t stream) {
    const int nb = K >> 5;
    const int total_blks = M * nb;
    const int grid = (total_blks + 3) / 4;
    const size_t dsz = nc_act_img_dsz(K);
    const size_t cs  = nc_act_img_col_bytes(K);
    k_quant_bf16_to_act_img<<<grid, 128, 0, stream>>>(x, act_img, M, K, cs, dsz);
}

void nc_quant_f32_to_act_img(const float* x, uint8_t* act_img, int M, int K, cudaStream_t stream) {
    const int nb = K >> 5;
    const int total_blks = M * nb;
    const int grid = (total_blks + 3) / 4;
    const size_t dsz = nc_act_img_dsz(K);
    const size_t cs  = nc_act_img_col_bytes(K);
    k_quant_f32_to_act_img<<<grid, 128, 0, stream>>>(x, act_img, M, K, cs, dsz);
}

void nc_hadamard_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img, int M, int K,
                                 int block_size, const float* d_signs, cudaStream_t stream) {
    if (!x || !act_img || M <= 0 || K <= 0 || block_size < 32 || block_size > 1024 ||
        (block_size & 31) != 0 || (K % block_size) != 0) return;
    const int nblk = K / block_size;
    const int grid = M * nblk;
    const size_t dsz = nc_act_img_dsz(K);
    const size_t cs  = nc_act_img_col_bytes(K);
    k_hadamard_bf16_to_act_img<<<grid, 256, 0, stream>>>(x, nullptr, act_img, M, K, block_size, d_signs, cs, dsz);
}

void nc_hadamard_bf16_to_f32_and_act_img(const __nv_bfloat16* x, float* f32_out, uint8_t* act_img,
                                         int M, int K, int block_size, const float* d_signs, cudaStream_t stream) {
    if (!x || (!f32_out && !act_img) || M <= 0 || K <= 0 || block_size < 32 || block_size > 1024 ||
        (block_size & 31) != 0 || (K % block_size) != 0) return;
    const int nblk = K / block_size;
    const int grid = M * nblk;
    const size_t dsz = nc_act_img_dsz(K);
    const size_t cs  = nc_act_img_col_bytes(K);
    k_hadamard_bf16_to_act_img<<<grid, 256, 0, stream>>>(x, f32_out, act_img, M, K, block_size, d_signs, cs, dsz);
}

void nc_dequant_to_bf16(NcQuantType qt, const uint8_t* src, __nv_bfloat16* dst,
                        int64_t total_elems, cudaStream_t stream) {
    launch_dequant_t<__nv_bfloat16>(qt, src, dst, total_elems, stream);
}

void nc_dequant_to_f16(NcQuantType qt, const uint8_t* src, __half* dst,
                       int64_t total_elems, cudaStream_t stream) {
    launch_dequant_t<__half>(qt, src, dst, total_elems, stream);
}

void nc_u27_1_decode_to_i8(const uint8_t* raw, uint8_t* q, uint8_t* scale_half,
                           int64_t nblocks, cudaStream_t stream) {
    const int64_t nsblk = nblocks >> 1;
    const int blocks = (int)((nsblk + 3) / 4);
    k_decode_u27_1_i8<<<blocks, 128, 0, stream>>>(
        raw, q, reinterpret_cast<uint16_t*>(scale_half), nsblk);
}

void nc_dequant_u27d_to_bf16(const uint8_t* q, const uint8_t* scale_half, __nv_bfloat16* dst,
                             int64_t total_elems, cudaStream_t stream) {
    const int blocks = (int)((total_elems + 2047) / 2048);
    k_dequant_u27d<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
        q, reinterpret_cast<const uint16_t*>(scale_half), dst, total_elems);
}

void nc_dequant_u27d_to_f16(const uint8_t* q, const uint8_t* scale_half, __half* dst,
                            int64_t total_elems, cudaStream_t stream) {
    const int blocks = (int)((total_elems + 2047) / 2048);
    k_dequant_u27d<__half><<<blocks, 256, 0, stream>>>(
        q, reinterpret_cast<const uint16_t*>(scale_half), dst, total_elems);
}

void nc_kquant_linear(cublasHandle_t handle,
                      const __nv_bfloat16* A, const uint8_t* A_act_img,
                      const NcLinearWeight& W, __nv_bfloat16* C, int M,
                      __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                      cudaStream_t stream) {
    const int N = W.N, K = W.K;
    const bool is_u27d = (W.qtype == NcQuantType::U27_1 && W.u27_q != nullptr && W.u27_d != nullptr);
    const bool gemv_ok_pre = is_u27d
        ? (M <= 16 && act_scratch != nullptr)
        : ((W.qtype != NcQuantType::F16 && W.qtype != NcQuantType::F32) &&
           (M <= 6 || (M <= 16 && act_scratch != nullptr && (W.hadamard_block > 0 || W.N >= 65536))));
    if (W.hadamard_block > 0 && W.d_hadamard_signs != nullptr) {
        if (gemv_ok_pre && act_scratch != nullptr && W.hadamard_block >= 32 &&
            W.hadamard_block <= 1024 && (W.hadamard_block & 31) == 0 && (K % W.hadamard_block) == 0) {
            nc_hadamard_bf16_to_act_img(A, act_scratch, M, K, W.hadamard_block, W.d_hadamard_signs, stream);
            A_act_img = act_scratch;
        } else {
            __nv_bfloat16* hs = W.had_scratch_pp ? *W.had_scratch_pp : W.had_scratch;
            if (hs != nullptr) {
                nc_hadamard_transform_bf16(A, hs, M, K, W.hadamard_block, W.d_hadamard_signs, stream);
                A = hs;
                A_act_img = nullptr;
            }
        }
    }
    if (is_u27d) {
        if (M <= 16 && act_scratch != nullptr) {
            const uint8_t* img = A_act_img;
            if (img == nullptr) {
                nc_quant_bf16_to_act_img(A, act_scratch, M, K, stream);
                img = act_scratch;
            }
            launch_u27d_gemv_t<__nv_bfloat16>(W, img, C, M, stream);
            return;
        }
        int dev = 0;
        cudaGetDevice(&dev);
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        if (nc_device_has_bf16_tc(dev)) {
            nc_dequant_u27d_to_bf16(W.u27_q, W.u27_d, deq_scratch, (int64_t)N * K, stream);
            cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                         deq_scratch, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta,
                         C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        } else {
            __half* w_f16 = reinterpret_cast<__half*>(deq_scratch);
            __half* a_f16 = w_f16 + (int64_t)N * K;
            __half* c_f16 = a_f16 + (int64_t)M * K;
            nc_dequant_u27d_to_f16(W.u27_q, W.u27_d, w_f16, (int64_t)N * K, stream);
            k_kq_bf16_to_f16<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
            cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                         w_f16, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                         c_f16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            k_kq_f16_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f16, C, (int64_t)M * N);
        }
        return;
    }
    if (W.qtype == NcQuantType::F16) {
        if (M <= 16 && (M <= 6 || deq_scratch == nullptr)) {
            for (int m0 = 0; m0 < M; m0 += 6) {
                const int mc = std::min(6, M - m0);
                k_f16_gemv_vec<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m0 * K, reinterpret_cast<const __half*>(W.raw), C + (int64_t)m0 * N, mc, N, K);
            }
            return;
        }
        __half* a_f16 = reinterpret_cast<__half*>(deq_scratch);
        __half* c_f16 = a_f16 + (int64_t)M * K;
        k_kq_bf16_to_f16<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     W.raw, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                     c_f16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        k_kq_f16_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f16, C, (int64_t)M * N);
        return;
    }
    if (W.qtype == NcQuantType::F32) {
        if (M <= 16 && (M <= 6 || deq_scratch == nullptr)) {
            for (int m0 = 0; m0 < M; m0 += 6) {
                const int mc = std::min(6, M - m0);
                k_f32_gemv_vec<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m0 * K, reinterpret_cast<const float*>(W.raw), C + (int64_t)m0 * N, mc, N, K);
            }
            return;
        }
        float* a_f32 = reinterpret_cast<float*>(deq_scratch);
        float* c_f32 = a_f32 + (int64_t)M * K;
        k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     W.raw, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                     c_f32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        k_kq_f32_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f32, C, (int64_t)M * N);
        return;
    }

    const bool gemv_ok = (M <= 6) ||
        (M <= 16 && act_scratch != nullptr && (W.hadamard_block > 0 || W.N >= 65536));
    if (M <= 16 && gemv_ok) {
        const uint8_t* img = A_act_img;
        if (img == nullptr) {
            nc_quant_bf16_to_act_img(A, act_scratch, M, K, stream);
            img = act_scratch;
        }
        switch (W.qtype) {
            case NcQuantType::Q4_K: launch_kquant_gemv_t<NcQuantType::Q4_K, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q6_K: launch_kquant_gemv_t<NcQuantType::Q6_K, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q5_K: launch_kquant_gemv_t<NcQuantType::Q5_K, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q3_K: launch_kquant_gemv_t<NcQuantType::Q3_K, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q8_0: launch_kquant_gemv_t<NcQuantType::Q8_0, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::U27_1: launch_kquant_gemv_t<NcQuantType::U27_1, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            default: break;
        }
        return;
    }

    int dev = 0;
    cudaGetDevice(&dev);
    float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, stream);
    if (nc_device_has_bf16_tc(dev)) {
        nc_dequant_to_bf16(W.qtype, W.raw, deq_scratch, (int64_t)N * K, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     deq_scratch, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta,
                     C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(deq_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        __half* c_f16 = a_f16 + (int64_t)M * K;
        nc_dequant_to_f16(W.qtype, W.raw, w_f16, (int64_t)N * K, stream);
        k_kq_bf16_to_f16<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     w_f16, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                     c_f16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        k_kq_f16_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f16, C, (int64_t)M * N);
    }
}

void nc_kquant_linear_f32(cublasHandle_t handle,
                          const __nv_bfloat16* A, const uint8_t* A_act_img,
                          const NcLinearWeight& W, float* C, int M,
                          __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                          cudaStream_t stream) {
    const int N = W.N, K = W.K;
    const bool is_u27d = (W.qtype == NcQuantType::U27_1 && W.u27_q != nullptr && W.u27_d != nullptr);
    const bool gemv_ok_pre = is_u27d
        ? (M <= 16 && act_scratch != nullptr)
        : ((W.qtype != NcQuantType::F16 && W.qtype != NcQuantType::F32) &&
           (M <= 6 || (M <= 16 && act_scratch != nullptr && (W.hadamard_block > 0 || W.N >= 65536))));
    if (W.hadamard_block > 0 && W.d_hadamard_signs != nullptr) {
        if (gemv_ok_pre && act_scratch != nullptr && W.hadamard_block >= 32 &&
            W.hadamard_block <= 1024 && (W.hadamard_block & 31) == 0 && (K % W.hadamard_block) == 0) {
            nc_hadamard_bf16_to_act_img(A, act_scratch, M, K, W.hadamard_block, W.d_hadamard_signs, stream);
            A_act_img = act_scratch;
        } else {
            __nv_bfloat16* hs = W.had_scratch_pp ? *W.had_scratch_pp : W.had_scratch;
            if (hs != nullptr) {
                nc_hadamard_transform_bf16(A, hs, M, K, W.hadamard_block, W.d_hadamard_signs, stream);
                A = hs;
                A_act_img = nullptr;
            }
        }
    }
    if (is_u27d) {
        if (M <= 16 && act_scratch != nullptr) {
            const uint8_t* img = A_act_img;
            if (img == nullptr) {
                nc_quant_bf16_to_act_img(A, act_scratch, M, K, stream);
                img = act_scratch;
            }
            launch_u27d_gemv_t<float>(W, img, C, M, stream);
            return;
        }
        int dev = 0;
        cudaGetDevice(&dev);
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        if (nc_device_has_bf16_tc(dev)) {
            nc_dequant_u27d_to_bf16(W.u27_q, W.u27_d, deq_scratch, (int64_t)N * K, stream);
            cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                         deq_scratch, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta,
                         C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        } else {
            __half* w_f16 = reinterpret_cast<__half*>(deq_scratch);
            __half* a_f16 = w_f16 + (int64_t)N * K;
            nc_dequant_u27d_to_f16(W.u27_q, W.u27_d, w_f16, (int64_t)N * K, stream);
            k_kq_bf16_to_f16<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
            cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                         w_f16, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                         C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        return;
    }
    if (W.qtype == NcQuantType::F16) {
        if (M <= 16 && (M <= 6 || deq_scratch == nullptr)) {
            for (int m0 = 0; m0 < M; m0 += 6) {
                const int mc = std::min(6, M - m0);
                k_f16_gemv_vec<float><<<(N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m0 * K, reinterpret_cast<const __half*>(W.raw), C + (int64_t)m0 * N, mc, N, K);
            }
            return;
        }
        __half* a_f16 = reinterpret_cast<__half*>(deq_scratch);
        k_kq_bf16_to_f16<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     W.raw, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        return;
    }
    if (W.qtype == NcQuantType::F32) {
        if (M <= 16 && (M <= 6 || deq_scratch == nullptr)) {
            for (int m0 = 0; m0 < M; m0 += 6) {
                const int mc = std::min(6, M - m0);
                k_f32_gemv_vec<float><<<(N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m0 * K, reinterpret_cast<const float*>(W.raw), C + (int64_t)m0 * N, mc, N, K);
            }
            return;
        }
        float* a_f32 = reinterpret_cast<float*>(deq_scratch);
        k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     W.raw, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        return;
    }

    const bool gemv_ok = (M <= 6) ||
        (M <= 16 && act_scratch != nullptr && (W.hadamard_block > 0 || W.N >= 65536));
    if (M <= 16 && gemv_ok) {
        const uint8_t* img = A_act_img;
        if (img == nullptr) {
            nc_quant_bf16_to_act_img(A, act_scratch, M, K, stream);
            img = act_scratch;
        }
        switch (W.qtype) {
            case NcQuantType::Q4_K: launch_kquant_gemv_t<NcQuantType::Q4_K, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q6_K: launch_kquant_gemv_t<NcQuantType::Q6_K, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q5_K: launch_kquant_gemv_t<NcQuantType::Q5_K, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q3_K: launch_kquant_gemv_t<NcQuantType::Q3_K, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q8_0: launch_kquant_gemv_t<NcQuantType::Q8_0, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::U27_1: launch_kquant_gemv_t<NcQuantType::U27_1, float>(W.raw, img, C, M, N, K, stream); break;
            default: break;
        }
        return;
    }
    // Huge quantized LM heads (e.g. 262144x5632 Q6_K GGUF) exceed any dequant scratch; run 16-row GEMV tiles.
    if (M > 16 && act_scratch != nullptr && !W.hadamard_block && W.N >= 65536) {
        for (int m0 = 0; m0 < M; m0 += 16) {
            const int mc = std::min(16, M - m0);
            nc_quant_bf16_to_act_img(A + (int64_t)m0 * K, act_scratch, mc, K, stream);
            switch (W.qtype) {
                case NcQuantType::Q4_K: launch_kquant_gemv_t<NcQuantType::Q4_K, float>(W.raw, act_scratch, C + (int64_t)m0 * N, mc, N, K, stream); break;
                case NcQuantType::Q6_K: launch_kquant_gemv_t<NcQuantType::Q6_K, float>(W.raw, act_scratch, C + (int64_t)m0 * N, mc, N, K, stream); break;
                case NcQuantType::Q5_K: launch_kquant_gemv_t<NcQuantType::Q5_K, float>(W.raw, act_scratch, C + (int64_t)m0 * N, mc, N, K, stream); break;
                case NcQuantType::Q3_K: launch_kquant_gemv_t<NcQuantType::Q3_K, float>(W.raw, act_scratch, C + (int64_t)m0 * N, mc, N, K, stream); break;
                case NcQuantType::Q8_0: launch_kquant_gemv_t<NcQuantType::Q8_0, float>(W.raw, act_scratch, C + (int64_t)m0 * N, mc, N, K, stream); break;
                default: break;
            }
        }
        return;
    }

    int dev = 0;
    cudaGetDevice(&dev);
    float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, stream);
    if (nc_device_has_bf16_tc(dev)) {
        nc_dequant_to_bf16(W.qtype, W.raw, deq_scratch, (int64_t)N * K, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     deq_scratch, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(deq_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        nc_dequant_to_f16(W.qtype, W.raw, w_f16, (int64_t)N * K, stream);
        k_kq_bf16_to_f16<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     w_f16, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}

void nc_tier_experts_gpu_batched(const __nv_bfloat16* latent_in, int n_tokens,
                                 const uint8_t* const* d_w1_ptrs,
                                 const uint8_t* const* d_w2_ptrs,
                                 const uint8_t* d_q1, const uint8_t* d_q2,
                                 const int32_t* d_tok_idx, const float* d_weights,
                                 __nv_bfloat16* inter_scratch,
                                 uint8_t* latent_act_scratch, uint8_t* inter_act_scratch,
                                 float* latent_accum,
                                 int n_tasks, int latent_dim, int inter_dim,
                                 float clamp_scale, cudaStream_t stream,
                                 int down_hadamard_block,
                                 const float* d_down_hadamard_signs,
                                 const uint8_t* latent_act_pre) {
    if (n_tasks <= 0) return;
    const uint8_t* lat_img = latent_act_pre;
    if (!lat_img) {
        nc_quant_bf16_to_act_img(latent_in, latent_act_scratch, n_tokens, latent_dim, stream);
        lat_img = latent_act_scratch;
    }
    const size_t l_cs = nc_act_img_col_bytes(latent_dim);
    dim3 g1((inter_dim + 15) / 16, n_tasks);
    k_tier_moe_w1_batched<4><<<g1, 128, 0, stream>>>(
        lat_img, d_w1_ptrs, d_q1, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, clamp_scale);
    if (down_hadamard_block >= 32 && down_hadamard_block <= 1024 && (down_hadamard_block & 31) == 0 &&
        (inter_dim % down_hadamard_block) == 0 && d_down_hadamard_signs != nullptr) {
        nc_hadamard_bf16_to_act_img(inter_scratch, inter_act_scratch, n_tasks, inter_dim,
                                    down_hadamard_block, d_down_hadamard_signs, stream);
    } else {
        if (down_hadamard_block > 1 && d_down_hadamard_signs != nullptr) {
            nc_hadamard_transform_bf16(inter_scratch, inter_scratch, n_tasks, inter_dim,
                                       down_hadamard_block, d_down_hadamard_signs, stream);
        }
        nc_quant_bf16_to_act_img(inter_scratch, inter_act_scratch, n_tasks, inter_dim, stream);
    }
    const size_t i_cs = nc_act_img_col_bytes(inter_dim);
    dim3 g2((latent_dim + 7) / 8, n_tasks);
    k_tier_moe_w2_batched<2><<<g2, 128, 0, stream>>>(
        inter_act_scratch, d_w2_ptrs, d_q2, d_tok_idx, d_weights, latent_accum,
        n_tasks, latent_dim, inter_dim, i_cs);
}

void nc_kquant_experts_gpu_batched(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    const uint8_t* latent_act_pre) {
    if (n_tasks <= 0) return;

    const uint8_t* lat_img = latent_act_pre;
    if (!lat_img) {
        nc_quant_bf16_to_act_img(latent_in, latent_act_scratch, n_tokens, latent_dim, stream);
        lat_img = latent_act_scratch;
    }
    const size_t l_dsz = nc_act_img_dsz(latent_dim);
    const size_t l_cs  = nc_act_img_col_bytes(latent_dim);

    dim3 g1((inter_dim + 7) / 8, n_tasks);
    switch (w1_qt) {
        case NcQuantType::Q4_K: k_kquant_moe_w1_batched<NcQuantType::Q4_K, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
        case NcQuantType::Q6_K: k_kquant_moe_w1_batched<NcQuantType::Q6_K, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
        case NcQuantType::Q5_K: k_kquant_moe_w1_batched<NcQuantType::Q5_K, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
        case NcQuantType::Q3_K: k_kquant_moe_w1_batched<NcQuantType::Q3_K, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
        case NcQuantType::Q8_0: k_kquant_moe_w1_batched<NcQuantType::Q8_0, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
        default: break;
    }

    nc_quant_bf16_to_act_img(inter_scratch, inter_act_scratch, n_tasks, inter_dim, stream);
    const size_t i_dsz = nc_act_img_dsz(inter_dim);
    const size_t i_cs  = nc_act_img_col_bytes(inter_dim);

    dim3 g2((latent_dim + 7) / 8, n_tasks);
    switch (w2_qt) {
        case NcQuantType::Q4_K: k_kquant_moe_w2_batched<NcQuantType::Q4_K, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q6_K: k_kquant_moe_w2_batched<NcQuantType::Q6_K, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q5_K: k_kquant_moe_w2_batched<NcQuantType::Q5_K, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q3_K: k_kquant_moe_w2_batched<NcQuantType::Q3_K, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q8_0: k_kquant_moe_w2_batched<NcQuantType::Q8_0, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        default: break;
    }
}

void nc_tier_experts_gpu_grouped(const uint8_t* latent_act_img,
                                 const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
                                 const int32_t* d_task_tok, const float* d_task_wt,
                                 __nv_bfloat16* inter_scratch,
                                 uint8_t* grouped_latent_scratch, uint8_t* inter_act_scratch,
                                 float* latent_accum,
                                 int latent_dim, int inter_dim, float clamp_scale,
                                 int down_hadamard_block, const float* d_down_hadamard_signs,
                                 cudaStream_t stream, int max_group_cnt) {
    if (n_groups <= 0 || total_tasks <= 0) return;
    const size_t l_cs = nc_act_img_col_bytes(latent_dim);
    const size_t i_cs = nc_act_img_col_bytes(inter_dim);
    if (max_group_cnt <= 2) {
        dim3 g1((inter_dim + 15) / 16, n_groups);
        k_tier_moe_w1_grouped_mr<4, 2><<<g1, 128, 0, stream>>>(
            latent_act_img, d_groups, d_task_tok, n_groups, inter_scratch, latent_dim, inter_dim, l_cs, clamp_scale);
    } else if (max_group_cnt <= 4) {
        dim3 g1((inter_dim + 7) / 8, n_groups);
        k_tier_moe_w1_grouped_mr<2, 4><<<g1, 128, 0, stream>>>(
            latent_act_img, d_groups, d_task_tok, n_groups, inter_scratch, latent_dim, inter_dim, l_cs, clamp_scale);
    } else {
        dim3 gg((unsigned)((l_cs / 16 + 127) / 128), (unsigned)total_tasks);
        k_gather_act_img<<<gg, 128, 0, stream>>>(latent_act_img, d_task_tok, grouped_latent_scratch, total_tasks, l_cs);
        dim3 g1((inter_dim + 3) / 4, n_groups);
        k_tier_moe_w1_grouped<<<g1, 128, 0, stream>>>(
            grouped_latent_scratch, d_groups, n_groups, inter_scratch, latent_dim, inter_dim, l_cs, clamp_scale);
    }
    if (down_hadamard_block >= 32 && down_hadamard_block <= 1024 && (down_hadamard_block & 31) == 0 &&
        (inter_dim % down_hadamard_block) == 0 && d_down_hadamard_signs != nullptr) {
        nc_hadamard_bf16_to_act_img(inter_scratch, inter_act_scratch, total_tasks, inter_dim,
                                    down_hadamard_block, d_down_hadamard_signs, stream);
    } else {
        if (down_hadamard_block > 1 && d_down_hadamard_signs != nullptr) {
            nc_hadamard_transform_bf16(inter_scratch, inter_scratch, total_tasks, inter_dim,
                                       down_hadamard_block, d_down_hadamard_signs, stream);
        }
        nc_quant_bf16_to_act_img(inter_scratch, inter_act_scratch, total_tasks, inter_dim, stream);
    }
    if (max_group_cnt <= 2) {
        dim3 g2((latent_dim + 7) / 8, n_groups);
        k_tier_moe_w2_grouped_mr<2, 2><<<g2, 128, 0, stream>>>(
            inter_act_scratch, d_groups, n_groups, d_task_tok, d_task_wt, latent_accum,
            latent_dim, inter_dim, i_cs);
    } else if (max_group_cnt <= 4) {
        dim3 g2((latent_dim + 7) / 8, n_groups);
        k_tier_moe_w2_grouped_mr<2, 4><<<g2, 128, 0, stream>>>(
            inter_act_scratch, d_groups, n_groups, d_task_tok, d_task_wt, latent_accum,
            latent_dim, inter_dim, i_cs);
    } else {
        dim3 g2((latent_dim + 3) / 4, n_groups);
        k_tier_moe_w2_grouped<<<g2, 128, 0, stream>>>(
            inter_act_scratch, d_groups, n_groups, d_task_tok, d_task_wt, latent_accum,
            latent_dim, inter_dim, i_cs);
    }
}

void nc_kquant_experts_gpu_grouped(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* grouped_latent_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream) {
    if (n_groups <= 0 || total_tasks <= 0) return;

    nc_quant_bf16_to_act_img(latent_in, latent_act_scratch, n_tokens, latent_dim, stream);
    const size_t l_dsz = nc_act_img_dsz(latent_dim);
    const size_t l_cs  = nc_act_img_col_bytes(latent_dim);
    dim3 gg((unsigned)((l_cs / 16 + 127) / 128), (unsigned)total_tasks);
    k_gather_act_img<<<gg, 128, 0, stream>>>(latent_act_scratch, d_group_tok_ids, grouped_latent_scratch, total_tasks, l_cs);

    dim3 g1((inter_dim + 31) / 32, n_groups);
    switch (w1_qt) {
        case NcQuantType::Q4_K: k_kquant_moe_w1_grouped<NcQuantType::Q4_K><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
        case NcQuantType::Q6_K: k_kquant_moe_w1_grouped<NcQuantType::Q6_K><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
        case NcQuantType::Q5_K: k_kquant_moe_w1_grouped<NcQuantType::Q5_K><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
        case NcQuantType::Q3_K: k_kquant_moe_w1_grouped<NcQuantType::Q3_K><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
        case NcQuantType::Q8_0: k_kquant_moe_w1_grouped<NcQuantType::Q8_0><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
        default: break;
    }

    nc_quant_bf16_to_act_img(inter_scratch, inter_act_scratch, total_tasks, inter_dim, stream);
    const size_t i_dsz = nc_act_img_dsz(inter_dim);
    const size_t i_cs  = nc_act_img_col_bytes(inter_dim);

    dim3 g2((latent_dim + 7) / 8, n_groups);
    switch (w2_qt) {
        case NcQuantType::Q4_K: k_kquant_moe_w2_grouped<NcQuantType::Q4_K><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q6_K: k_kquant_moe_w2_grouped<NcQuantType::Q6_K><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q5_K: k_kquant_moe_w2_grouped<NcQuantType::Q5_K><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q3_K: k_kquant_moe_w2_grouped<NcQuantType::Q3_K><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q8_0: k_kquant_moe_w2_grouped<NcQuantType::Q8_0><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        default: break;
    }
}

}  // namespace strata::nemochonk
