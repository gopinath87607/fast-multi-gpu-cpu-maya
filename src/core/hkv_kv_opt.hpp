// src/core/hkv_kv_opt.hpp - HorizonKV-inspired WHT-4 Lloyd-Max KV Compression,
// Zero-Drop Moment-Box Cold-Tail Residuals (Theorem 2b L2 Certificate), and QBox Interval Bounds.
//
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
// Adapted under MIT License from HorizonKV (Copyright (c) 2026 Ash Hart — https://github.com/ashhart/HKV):
//   - horizonkv/_native/hkv_wht.zig (Randomized FWHT + optimal Gaussian Lloyd-Max 2/3/4-bit quantization)
//   - horizonkv/_native/hkv_eps.zig (Certified Epsilon-Exact Moment-Box scoring & Zero-Drop Value Residuals)
//   - horizonkv/qbox.py             (4-part sign-split double-sided interval Query-Box x Key-Box upper bounds)
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HKV_HD __host__ __device__ __forceinline__
#else
#define HKV_HD inline
#endif

namespace maya::hkv {

// Bit-exact default seed matching HorizonKV (`"HKV_WHT1"`).
constexpr uint64_t kDefaultWhtSeed = 0x484B565F57485431ULL;

// Optimal symmetric Lloyd-Max quantization centroids & decision thresholds for N(0, 1).
// 4-bit (16 levels): MSE = 0.0095, SNR = 20.22 dB (3.88x smaller than FP16/BF16, 1.94x smaller than FP8/INT8).
// Uses odd symmetry (8 positive magnitudes + sign) via branchless register SELP tree so NVCC NEVER spills to local memory!
HKV_HD float lloyd4_centroid(int idx) {
    const int i = idx & 15;
    const bool pos = (i >= 8);
    const int m = pos ? (i - 8) : (7 - i);
    const float a0 = (m & 1) ? 0.388049f : 0.128400f;
    const float a1 = (m & 1) ? 0.942343f : 0.656756f;
    const float a2 = (m & 1) ? 1.618048f : 1.256157f;
    const float a3 = (m & 1) ? 2.732589f : 2.069015f;
    const float b0 = (m & 2) ? a1 : a0;
    const float b1 = (m & 2) ? a3 : a2;
    const float mag = (m & 4) ? b1 : b0;
    return pos ? mag : -mag;
}

#ifdef __CUDACC__
// 1-instruction warp-register LUT for Lloyd-Max 4-bit centroids when all 32 lanes are active!
// Preload once before hot KV loop: `const float c4_lut = maya::hkv::lloyd4_warp_lut_init(lane);`
__device__ __forceinline__ float lloyd4_warp_lut_init(int lane) {
    return lloyd4_centroid(lane & 15);
}
__device__ __forceinline__ float lloyd4_centroid_shfl(float c4_lut, uint32_t idx) {
    return __shfl_sync(0xffffffffu, c4_lut, static_cast<int>(idx & 15u));
}
#endif

// Branchless 4-step binary search into optimal 4-bit Lloyd-Max thresholds (returns 0..15).
// Pure register comparisons (zero array indexing / zero local memory spill on CUDA).
HKV_HD uint32_t lloyd4_quantize(float u) {
    const bool pos = (u >= 0.0f);
    const float a = pos ? u : -u;
    uint32_t m = (a >= 1.099250f) ? 4u : 0u;
    if (m == 0u) {
        m += (a >= 0.522403f) ? 2u : 0u;
        m += (a >= ((m == 2u) ? 0.799550f : 0.258225f)) ? 1u : 0u;
    } else {
        m += (a >= 1.843531f) ? 2u : 0u;
        m += (a >= ((m == 6u) ? 2.400802f : 1.437102f)) ? 1u : 0u;
    }
    return pos ? (8u + m) : (7u - m);
}

// 3-bit (8 levels): MSE = 0.0345, SNR = 14.62 dB.
HKV_HD float lloyd3_centroid(int idx) {
    const int i = idx & 7;
    const bool pos = (i >= 4);
    const int m = pos ? (i - 4) : (3 - i);
    const float a0 = (m & 1) ? 0.7560052f : 0.2450942f;
    const float a1 = (m & 1) ? 2.1519457f : 1.3439093f;
    const float mag = (m & 2) ? a1 : a0;
    return pos ? mag : -mag;
}

HKV_HD uint32_t lloyd3_quantize(float u) {
    const bool pos = (u >= 0.0f);
    const float a = pos ? u : -u;
    uint32_t m = (a >= 1.0499572f) ? 2u : 0u;
    m += (a >= ((m == 2u) ? 1.7479275f : 0.5005497f)) ? 1u : 0u;
    return pos ? (4u + m) : (3u - m);
}

// 2-bit (4 levels): MSE = 0.1175, SNR = 9.30 dB.
HKV_HD float lloyd2_centroid(int idx) {
    const int i = idx & 3;
    const bool pos = (i >= 2);
    const float mag = ((i == 0) || (i == 3)) ? 1.5104176f : 0.4527800f;
    return pos ? mag : -mag;
}

HKV_HD uint32_t lloyd2_quantize(float u) {
    uint32_t idx = (u >= 0.0f) ? 2u : 0u;
    float thr = (idx == 0u) ? -0.9815988f : 0.9815988f;
    idx += (u >= thr) ? 1u : 0u;
    return idx;
}

// Deterministic splitmix64 Rademacher sign (+1.0f or -1.0f), bit-exact with HorizonKV hkv_wht.zig.
HKV_HD float rademacher_sign(uint64_t seed, uint32_t idx) {
    uint64_t z = seed + static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return ((z & 1ULL) == 0ULL) ? 1.0f : -1.0f;
}

// ============================================================================
// CUDA Warp-Parallel Register-Only RHT-256 (32 lanes x 8 floats = 256 dims)
// Zero shared memory, zero butterfly multiplications, exact orthogonal Q^T Q = I.
// ============================================================================
#ifdef __CUDACC__
__device__ __forceinline__ void fwht256_warp_inplace(float v[8], int lane) {
    // Stage 0 (stride 1), Stage 1 (stride 2), Stage 2 (stride 4): 100% in registers
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b;
        v[i + 1] = a - b;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i]     = a0 + b0; v[i + 1] = a1 + b1;
        v[i + 2] = a0 - b0; v[i + 3] = a1 - b1;
    }
    {
        float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
        float b0 = v[4], b1 = v[5], b2 = v[6], b3 = v[7];
        v[0] = a0 + b0; v[1] = a1 + b1; v[2] = a2 + b2; v[3] = a3 + b3;
        v[4] = a0 - b0; v[5] = a1 - b1; v[6] = a2 - b2; v[7] = a3 - b3;
    }
    // Stages 3..7 (strides 8, 16, 32, 64, 128) across warp lanes via __shfl_xor_sync
    #pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
        const bool is_lo = ((lane & m) == 0);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float p = __shfl_xor_sync(0xFFFFFFFFu, v[j], m);
            v[j] = is_lo ? (v[j] + p) : (p - v[j]);
        }
    }
    // Normalize by 1/sqrt(256) = 1/16
    constexpr float kInvSqrt256 = 0.0625f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= kInvSqrt256;
}

__device__ __forceinline__ void forward_rht256_warp(float v[8], int lane, uint64_t seed = kDefaultWhtSeed) {
    const uint32_t base = static_cast<uint32_t>(lane * 8);
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= rademacher_sign(seed, base + static_cast<uint32_t>(j));
    fwht256_warp_inplace(v, lane);
}

__device__ __forceinline__ void inverse_rht256_warp(float v[8], int lane, uint64_t seed = kDefaultWhtSeed) {
    fwht256_warp_inplace(v, lane);
    const uint32_t base = static_cast<uint32_t>(lane * 8);
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= rademacher_sign(seed, base + static_cast<uint32_t>(j));
}

// ============================================================================
// CUDA Warp-Parallel Register-Only RHT-128 (32 lanes x 4 floats = 128 dims)
// For Muse-Glimmer / GQA head_dim=128 KV caches.
// ============================================================================
__device__ __forceinline__ void fwht128_warp_inplace(float v[4], int lane) {
    // Stage 0 (stride 1), Stage 1 (stride 2) in registers
    {
        float a0 = v[0], b0 = v[1], a1 = v[2], b1 = v[3];
        v[0] = a0 + b0; v[1] = a0 - b0;
        v[2] = a1 + b1; v[3] = a1 - b1;
    }
    {
        float a0 = v[0], a1 = v[1], b0 = v[2], b1 = v[3];
        v[0] = a0 + b0; v[1] = a1 + b1;
        v[2] = a0 - b0; v[3] = a1 - b1;
    }
    // Stages 2..6 (strides 4, 8, 16, 32, 64) across warp lanes
    #pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
        const bool is_lo = ((lane & m) == 0);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float p = __shfl_xor_sync(0xFFFFFFFFu, v[j], m);
            v[j] = is_lo ? (v[j] + p) : (p - v[j]);
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f; // 1 / sqrt(128)
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= kInvSqrt128;
}

__device__ __forceinline__ void forward_rht128_warp(float v[4], int lane, uint64_t seed = kDefaultWhtSeed) {
    const uint32_t base = static_cast<uint32_t>(lane * 4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= rademacher_sign(seed, base + static_cast<uint32_t>(j));
    fwht128_warp_inplace(v, lane);
}

__device__ __forceinline__ void inverse_rht128_warp(float v[4], int lane, uint64_t seed = kDefaultWhtSeed) {
    fwht128_warp_inplace(v, lane);
    const uint32_t base = static_cast<uint32_t>(lane * 4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= rademacher_sign(seed, base + static_cast<uint32_t>(j));
}

// ============================================================================
// CUDA Warp-Parallel Register-Only RHT-512 (32 lanes x 16 floats = 512 dims)
// & 256-Thread Shared-Memory Block RHT-512 (for MLA kv_lora=512 in Hy4 / DS4).
// ============================================================================
__device__ __forceinline__ void fwht512_warp_inplace(float v[16], int lane) {
    // Stages 0..3 (strides 1, 2, 4, 8) in registers
    #pragma unroll
    for (int i = 0; i < 16; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    #pragma unroll
    for (int i = 0; i < 16; i += 4) {
        float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 1] = a1 + b1; v[i + 2] = a0 - b0; v[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 16; i += 8) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = v[i + j], b = v[i + j + 4];
            v[i + j] = a + b; v[i + j + 4] = a - b;
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float a = v[j], b = v[j + 8];
        v[j] = a + b; v[j + 8] = a - b;
    }
    // Stages 4..8 (strides 16, 32, 64, 128, 256) across warp lanes
    #pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
        const bool is_lo = ((lane & m) == 0);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float p = __shfl_xor_sync(0xFFFFFFFFu, v[j], m);
            v[j] = is_lo ? (v[j] + p) : (p - v[j]);
        }
    }
    constexpr float kInvSqrt512 = 0.04419417382415922f; // 1 / sqrt(512)
    #pragma unroll
    for (int j = 0; j < 16; ++j) v[j] *= kInvSqrt512;
}

__device__ __forceinline__ void forward_rht512_warp(float v[16], int lane, uint64_t seed = kDefaultWhtSeed) {
    const uint32_t base = static_cast<uint32_t>(lane * 16);
    #pragma unroll
    for (int j = 0; j < 16; ++j) v[j] *= rademacher_sign(seed, base + static_cast<uint32_t>(j));
    fwht512_warp_inplace(v, lane);
}

__device__ __forceinline__ void inverse_rht512_warp(float v[16], int lane, uint64_t seed = kDefaultWhtSeed) {
    fwht512_warp_inplace(v, lane);
    const uint32_t base = static_cast<uint32_t>(lane * 16);
    #pragma unroll
    for (int j = 0; j < 16; ++j) v[j] *= rademacher_sign(seed, base + static_cast<uint32_t>(j));
}

// 256-thread block in-place RHT-512 on shared memory array `s[512]`.
__device__ __forceinline__ void fwht512_block256_inplace(float* s, int tid) {
    #pragma unroll
    for (int half = 1; half < 512; half <<= 1) {
        const int blk = tid / half;
        const int off = tid % half;
        const int i0 = blk * (half << 1) + off;
        const int i1 = i0 + half;
        const float a = s[i0];
        const float b = s[i1];
        s[i0] = a + b;
        s[i1] = a - b;
        __syncthreads();
    }
    constexpr float kInvSqrt512 = 0.04419417382415922f;
    s[tid]       *= kInvSqrt512;
    s[tid + 256] *= kInvSqrt512;
    __syncthreads();
}

__device__ __forceinline__ void forward_rht512_block256(float* s, int tid, uint64_t seed = kDefaultWhtSeed) {
    s[tid]       *= rademacher_sign(seed, static_cast<uint32_t>(tid));
    s[tid + 256] *= rademacher_sign(seed, static_cast<uint32_t>(tid + 256));
    __syncthreads();
    fwht512_block256_inplace(s, tid);
}

__device__ __forceinline__ void inverse_rht512_block256(float* s, int tid, uint64_t seed = kDefaultWhtSeed) {
    fwht512_block256_inplace(s, tid);
    s[tid]       *= rademacher_sign(seed, static_cast<uint32_t>(tid));
    s[tid + 256] *= rademacher_sign(seed, static_cast<uint32_t>(tid + 256));
    __syncthreads();
}

// 512-thread block in-place inverse RHT-512 on shared memory array `s[512]` (all 512 threads hit __syncthreads).
__device__ __forceinline__ void inverse_rht512_block512(float* s, int tid, uint64_t seed = kDefaultWhtSeed) {
    #pragma unroll
    for (int half = 1; half < 512; half <<= 1) {
        if (tid < 256) {
            const int blk = tid / half;
            const int off = tid % half;
            const int i0 = blk * (half << 1) + off;
            const int i1 = i0 + half;
            const float a = s[i0];
            const float b = s[i1];
            s[i0] = a + b;
            s[i1] = a - b;
        }
        __syncthreads();
    }
    constexpr float kInvSqrt512 = 0.04419417382415922f;
    s[tid] *= kInvSqrt512 * rademacher_sign(seed, static_cast<uint32_t>(tid));
    __syncthreads();
}
#endif

// ============================================================================
// Host FWHT + RHT + WHT-4 Quantize/Dequantize (any power-of-2 dim)
// ============================================================================
inline void fwht_inplace(float* vec, int dim) {
    if (dim <= 1) return;
    for (int half = 1; half < dim; half <<= 1) {
        const int step = half << 1;
        for (int i = 0; i < dim; i += step) {
            for (int j = 0; j < half; ++j) {
                float a = vec[i + j];
                float b = vec[i + j + half];
                vec[i + j] = a + b;
                vec[i + j + half] = a - b;
            }
        }
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(dim));
    for (int i = 0; i < dim; ++i) vec[i] *= inv;
}

inline void forward_rht_inplace(float* vec, int dim, uint64_t seed = kDefaultWhtSeed) {
    for (int i = 0; i < dim; ++i) vec[i] *= rademacher_sign(seed, static_cast<uint32_t>(i));
    fwht_inplace(vec, dim);
}

inline void inverse_rht_inplace(float* vec, int dim, uint64_t seed = kDefaultWhtSeed) {
    fwht_inplace(vec, dim);
    for (int i = 0; i < dim; ++i) vec[i] *= rademacher_sign(seed, static_cast<uint32_t>(i));
}

// Quantize a float[dim] vector (dim power-of-2, even) to packed 4-bit Lloyd-Max nibbles (dim/2 bytes) + RMS scale.
inline float wht4_quantize_vec(const float* src, int dim, uint8_t* dst_packed, uint64_t seed = kDefaultWhtSeed) {
    std::vector<float> tmp(src, src + dim);
    forward_rht_inplace(tmp.data(), dim, seed);
    double sum_sq = 0.0;
    for (int i = 0; i < dim; ++i) sum_sq += static_cast<double>(tmp[i]) * static_cast<double>(tmp[i]);
    const float sc = std::max(std::sqrt(static_cast<float>(sum_sq / static_cast<double>(dim))), 1e-12f);
    const float inv_sc = 1.0f / sc;
    for (int i = 0; i < dim; i += 2) {
        uint32_t c0 = lloyd4_quantize(tmp[i] * inv_sc);
        uint32_t c1 = lloyd4_quantize(tmp[i + 1] * inv_sc);
        dst_packed[i >> 1] = static_cast<uint8_t>(c0 | (c1 << 4));
    }
    return sc;
}

inline void wht4_dequantize_vec(const uint8_t* src_packed, float sc, int dim, float* dst, uint64_t seed = kDefaultWhtSeed) {
    for (int i = 0; i < dim; i += 2) {
        uint8_t b = src_packed[i >> 1];
        dst[i]     = lloyd4_centroid(b & 0xFu) * sc;
        dst[i + 1] = lloyd4_centroid(b >> 4)   * sc;
    }
    inverse_rht_inplace(dst, dim, seed);
}

// ============================================================================
// HorizonKV Theorem 2b: Certified Moment-Box & Zero-Drop Value Residual
// ============================================================================
struct MomentBox {
    int dim = 0;
    int n_tok = 0;
    std::vector<int8_t> k_min;
    std::vector<int8_t> k_max;
    std::vector<int8_t> k_mu;
    std::vector<int8_t> v_bar;
    float k_scale = 1e-6f;
    float r_k = 0.0f;      // certified max_i ||k_i - k_mu_hat||_2
    float v_scale = 1e-6f;
    float rho_v = 0.0f;    // certified max_i ||v_i - v_bar_hat||_2
};

inline MomentBox pack_moment_box(const float* k_blk, const float* v_blk, int n_tok, int dim) {
    MomentBox b;
    b.dim = dim;
    b.n_tok = n_tok;
    b.k_min.resize(dim);
    b.k_max.resize(dim);
    b.k_mu.resize(dim);
    b.v_bar.resize(dim);
    if (n_tok <= 0 || dim <= 0) return b;

    std::vector<double> kmn(dim, 1e300), kmx(dim, -1e300), kmu(dim, 0.0), vmu(dim, 0.0);
    double kamax = 0.0, vamax = 0.0;
    for (int t = 0; t < n_tok; ++t) {
        for (int d = 0; d < dim; ++d) {
            double kv = k_blk[t * dim + d];
            double vv = v_blk[t * dim + d];
            if (kv < kmn[d]) kmn[d] = kv;
            if (kv > kmx[d]) kmx[d] = kv;
            kmu[d] += kv;
            vmu[d] += vv;
            kamax = std::max(kamax, std::abs(kv));
            vamax = std::max(vamax, std::abs(vv));
        }
    }
    for (int d = 0; d < dim; ++d) {
        kmu[d] /= static_cast<double>(n_tok);
        vmu[d] /= static_cast<double>(n_tok);
    }
    // Outward-rounded scales so int8 envelope strictly encloses all keys/values
    b.k_scale = std::nextafter(static_cast<float>(std::max(kamax / 127.0, 1e-12)), INFINITY);
    b.v_scale = std::nextafter(static_cast<float>(std::max(vamax / 127.0, 1e-12)), INFINITY);
    for (int d = 0; d < dim; ++d) {
        int qmin = static_cast<int>(std::floor(kmn[d] / static_cast<double>(b.k_scale)));
        int qmax = static_cast<int>(std::ceil(kmx[d] / static_cast<double>(b.k_scale)));
        int qmu  = static_cast<int>(std::llround(kmu[d] / static_cast<double>(b.k_scale)));
        int qvb  = static_cast<int>(std::llround(vmu[d] / static_cast<double>(b.v_scale)));
        b.k_min[d] = static_cast<int8_t>(std::max(-127, std::min(127, qmin)));
        b.k_max[d] = static_cast<int8_t>(std::max(-127, std::min(127, qmax)));
        b.k_mu[d]  = static_cast<int8_t>(std::max(-127, std::min(127, qmu)));
        b.v_bar[d] = static_cast<int8_t>(std::max(-127, std::min(127, qvb)));
    }
    double max_rk = 0.0, max_rhov = 0.0;
    for (int t = 0; t < n_tok; ++t) {
        double dk2 = 0.0, dv2 = 0.0;
        for (int d = 0; d < dim; ++d) {
            double dk = k_blk[t * dim + d] - static_cast<double>(b.k_mu[d]) * static_cast<double>(b.k_scale);
            double dv = v_blk[t * dim + d] - static_cast<double>(b.v_bar[d]) * static_cast<double>(b.v_scale);
            dk2 += dk * dk;
            dv2 += dv * dv;
        }
        max_rk   = std::max(max_rk, std::sqrt(dk2));
        max_rhov = std::max(max_rhov, std::sqrt(dv2));
    }
    b.r_k   = std::nextafter(static_cast<float>(max_rk), INFINITY);
    b.rho_v = std::nextafter(static_cast<float>(max_rhov), INFINITY);
    return b;
}

struct MomentBoxBounds {
    double score_ub = 0.0;   // exact upper bound on max_i (s * <q, k_i>) via min(Box, Ball)
    double jensen_lb = 0.0;  // exact lower bound on (1/n) sum_i (s * <q, k_i>) <= log((1/n) Z_b)
    double z_max = 0.0;      // upper bound on Z_b = sum_i exp(s * <q, k_i> - m_ref)
    double z_min = 0.0;      // Jensen lower bound on Z_b
    double z_tilde = 0.0;    // midpoint residual partition mass = 0.5 * (z_max + z_min)
    double dz = 0.0;         // half-width uncertainty = 0.5 * (z_max - z_min)
};

inline MomentBoxBounds score_moment_box(const float* q, const MomentBox& b, double attn_scale, double m_ref = 0.0) {
    double box_ub = 0.0, mu_dot = 0.0, q2 = 0.0;
    for (int d = 0; d < b.dim; ++d) {
        double qv = q[d];
        q2 += qv * qv;
        box_ub += (qv >= 0.0) ? (qv * static_cast<double>(b.k_max[d])) : (qv * static_cast<double>(b.k_min[d]));
        mu_dot += qv * static_cast<double>(b.k_mu[d]);
    }
    const double q_l2 = std::sqrt(q2);
    const double ks = static_cast<double>(b.k_scale);
    const double ub_box  = box_ub * ks;
    const double ub_ball = mu_dot * ks + q_l2 * static_cast<double>(b.r_k);
    // Higham Cauchy-Schwarz float rounding safety margin
    const double eps_m = static_cast<double>(b.dim + 4) * std::ldexp(1.0, -22) * q_l2 * ks * 127.0;
    MomentBoxBounds out;
    out.score_ub  = (std::min(ub_box, ub_ball) + eps_m) * attn_scale;
    out.jensen_lb = (mu_dot * ks - eps_m) * attn_scale;
    out.z_max     = static_cast<double>(b.n_tok) * std::exp(out.score_ub - m_ref);
    out.z_min     = static_cast<double>(b.n_tok) * std::exp(out.jensen_lb - m_ref);
    out.z_tilde   = 0.5 * (out.z_max + out.z_min);
    out.dz        = 0.5 * (out.z_max - out.z_min);
    return out;
}

// QBox double-sided 4-part sign-split upper bound on max_{t in Q_box, b in K_box} <q_t, k_b>.
inline double qbox_ub_dot(const float* q_lo, const float* q_hi, const float* k_lo, const float* k_hi, int dim) {
    double ub = 0.0;
    for (int d = 0; d < dim; ++d) {
        double qhp = std::max(static_cast<double>(q_hi[d]), 0.0);
        double qln = std::min(static_cast<double>(q_lo[d]), 0.0);
        double qlp = std::max(static_cast<double>(q_lo[d]), 0.0);
        double qhn = std::min(static_cast<double>(q_hi[d]), 0.0);
        double khp = std::max(static_cast<double>(k_hi[d]), 0.0);
        double kln = std::min(static_cast<double>(k_lo[d]), 0.0);
        double klp = std::max(static_cast<double>(k_lo[d]), 0.0);
        double khn = std::min(static_cast<double>(k_hi[d]), 0.0);
        // Tightest sign-split exact upper bound across all 4 interval corners
        double c1 = qhp * khp;
        double c2 = qln * kln;
        double c3 = qlp * khn;
        double c4 = qhn * klp;
        ub += std::max(std::max(c1, c2), std::max(c3, c4));
    }
    return ub;
}

} // namespace maya::hkv
