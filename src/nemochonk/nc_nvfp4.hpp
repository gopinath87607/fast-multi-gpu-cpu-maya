// engine/src/nemochonk/nc_nvfp4.hpp - RHT-128 Randomized Hadamard Transform + NVFP4 (FP4 E2M1, block-16 FP8 E4M3 scales)
// Host quantization/dequantization and deterministic Rademacher sign helpers for STRATA_NC_GDP_NVFP4=1.
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
// Inspired by NimbleChonk RHT-128 NVFP4 GDP quantization (BSD-3-Clause).
#pragma once

#include "nc_hadamard.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::nemochonk {

// Deterministic SplitMix64 Rademacher +/-1 sign vector for RHT-128.
// Exact same sign vector is used on CPU weight quantization and GPU activation transform.
inline std::vector<float> nc_nvfp4_rht128_signs(int K) {
    std::vector<float> signs((size_t)std::max(0, K), 1.0f);
    for (int k = 0; k < K; ++k) {
        uint64_t z = 0x4E56465034524854ULL + (uint64_t)k * 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        signs[(size_t)k] = (z & 1ULL) ? 1.0f : -1.0f;
    }
    return signs;
}

inline float nc_nvfp4_bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline float nc_nvfp4_e2m1_lut(uint8_t nib) noexcept {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0x0Fu];
}

// Nearest FP4 E2M1 nibble (bit 3 = sign, bits 2..0 = magnitude index).
inline uint8_t nc_nvfp4_f32_to_e2m1(float x) noexcept {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = std::fabs(x);
    uint8_t mag = 0u;
    if      (ax < 0.25f) mag = 0u;
    else if (ax < 0.75f) mag = 1u;
    else if (ax < 1.25f) mag = 2u;
    else if (ax < 1.75f) mag = 3u;
    else if (ax < 2.50f) mag = 4u;
    else if (ax < 3.50f) mag = 5u;
    else if (ax < 5.00f) mag = 6u;
    else                 mag = 7u;
    return (uint8_t)(sign | mag);
}

// Host FP8 E4M3FN decode matching d_fp8_e4m3_to_f32 in nc_kernels.cu bit-for-bit.
inline float nc_nvfp4_fp8_e4m3_to_f32(uint8_t b) noexcept {
    const uint32_t e = (b >> 3) & 0x0Fu;
    const uint32_t m = b & 0x07u;
    const uint32_t s = (uint32_t)(b & 0x80u) << 24;
    if (e == 0u) {
        float sub = (float)m * (1.0f / 512.0f);
        uint32_t bits;
        std::memcpy(&bits, &sub, 4);
        bits |= s;
        std::memcpy(&sub, &bits, 4);
        return sub;
    }
    const uint32_t norm_bits = s | ((e + 120u) << 23) | (m << 20);
    float f;
    std::memcpy(&f, &norm_bits, 4);
    return f;
}

// Host FP8 E4M3FN encode matching d_f32_to_fp8_e4m3 in nc_kernels.cu bit-for-bit.
inline uint8_t nc_nvfp4_f32_to_fp8_e4m3(float x) noexcept {
    uint32_t fbits;
    std::memcpy(&fbits, &x, 4);
    const uint8_t sign = (uint8_t)((fbits >> 24) & 0x80u);
    const uint32_t abits = fbits & 0x7FFFFFFFu;
    float ax;
    std::memcpy(&ax, &abits, 4);
    if (!(ax < 448.0f)) return (uint8_t)(sign | 0x7Eu);
    if (ax < (1.0f / 64.0f)) {
        int m = (int)std::lrintf(ax * 512.0f);
        if (m >= 8) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (uint8_t)std::max(0, m));
    }
    const uint32_t exp_e4 = ((abits >> 23) & 0xFFu) - 120u;
    const uint32_t m      = (abits >> 20) & 0x7u;
    const uint32_t rem    = abits & 0xFFFFFu;
    uint32_t code = (exp_e4 << 3) | m;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) code += 1u;
    if (code > 0x7Eu) code = 0x7Eu;
    return (uint8_t)(sign | (uint8_t)code);
}

// Quantize row-major float32 matrix W[N, K] (K divisible by 128) using RHT-128 + NVFP4 (block-16 FP8 E4M3 scales).
// Produces:
//   packed_out:      [N, K/2]   packed E2M1 nibbles (lo = even col, hi = odd col)
//   scales_e4m3_out: [N, K/16]  per-16-element unsigned FP8 E4M3FN scales
//   tensor_scale_out: global float32 scale such that w_rot[r, c] ~= e2m1 * e4m3_to_f32(scale[r, c/16]) * tensor_scale
inline bool nc_quantize_f32_to_nvfp4_rht128(
    const float* W_f32,
    int N,
    int K,
    std::vector<uint8_t>& packed_out,
    std::vector<uint8_t>& scales_e4m3_out,
    float& tensor_scale_out,
    const float* signs_override = nullptr) {
    if (!W_f32 || N <= 0 || K <= 0 || (K % 128) != 0) return false;

    std::vector<float> default_signs;
    const float* signs = signs_override;
    if (!signs) {
        default_signs = nc_nvfp4_rht128_signs(K);
        signs = default_signs.data();
    }

    // Rotate W_rot = W * diag(signs) * H_128 so outliers spread evenly across 128 columns.
    std::vector<float> rot((size_t)N * (size_t)K);
    float global_amax = 0.0f;
    for (int r = 0; r < N; ++r) {
        const float* src = W_f32 + (size_t)r * (size_t)K;
        float* dst = rot.data() + (size_t)r * (size_t)K;
        std::memcpy(dst, src, (size_t)K * sizeof(float));
        nc_hadamard_transform_f32_inplace_cpu(dst, K, 128, signs);
        for (int c = 0; c < K; ++c) {
            float a = std::fabs(dst[c]);
            if (a > global_amax) global_amax = a;
        }
    }

    // Global scale maps the tensor's max block-scale onto FP8 E4M3 max (448.0 * 6.0 = 2688.0).
    // Keep a safe floor so near-zero weights don't produce NaN/Inf.
    constexpr float kFp4Max = 6.0f;
    constexpr float kFp8Max = 448.0f;
    const float ts = (global_amax > 1e-12f) ? (global_amax / (kFp4Max * kFp8Max)) : 1.0f;
    tensor_scale_out = ts;

    const int nblk = K >> 4;
    packed_out.assign((size_t)N * (size_t)(K >> 1), 0u);
    scales_e4m3_out.assign((size_t)N * (size_t)nblk, 0u);

    for (int r = 0; r < N; ++r) {
        const float* row = rot.data() + (size_t)r * (size_t)K;
        uint8_t* prow = packed_out.data() + (size_t)r * (size_t)(K >> 1);
        uint8_t* srow = scales_e4m3_out.data() + (size_t)r * (size_t)nblk;
        for (int b = 0; b < nblk; ++b) {
            const float* blk = row + (size_t)(b << 4);
            float bmax = 0.0f;
            for (int i = 0; i < 16; ++i) {
                float a = std::fabs(blk[i]);
                if (a > bmax) bmax = a;
            }
            if (bmax <= 0.0f) {
                srow[b] = 0u;
                continue;
            }
            float raw_s = bmax / (kFp4Max * ts);
            uint8_t s_code = nc_nvfp4_f32_to_fp8_e4m3(raw_s);
            if (s_code == 0u && bmax > 0.0f) s_code = 1u; // smallest positive subnormal
            srow[b] = s_code;
            const float eff_s = nc_nvfp4_fp8_e4m3_to_f32(s_code) * ts;
            const float inv_s = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;
            uint8_t* pb = prow + (size_t)(b << 3);
            for (int i = 0; i < 8; ++i) {
                uint8_t lo = nc_nvfp4_f32_to_e2m1(blk[2 * i + 0] * inv_s);
                uint8_t hi = nc_nvfp4_f32_to_e2m1(blk[2 * i + 1] * inv_s);
                pb[i] = (uint8_t)(lo | (hi << 4));
            }
        }
    }
    return true;
}

inline bool nc_quantize_bf16_to_nvfp4_rht128(
    const uint16_t* W_bf16,
    int N,
    int K,
    std::vector<uint8_t>& packed_out,
    std::vector<uint8_t>& scales_e4m3_out,
    float& tensor_scale_out,
    const float* signs_override = nullptr) {
    if (!W_bf16 || N <= 0 || K <= 0 || (K % 128) != 0) return false;
    const size_t total = (size_t)N * (size_t)K;
    std::vector<float> wf(total);
    for (size_t i = 0; i < total; ++i) wf[i] = nc_nvfp4_bf16_to_f32(W_bf16[i]);
    return nc_quantize_f32_to_nvfp4_rht128(
        wf.data(), N, K, packed_out, scales_e4m3_out, tensor_scale_out, signs_override);
}

// Reference CPU dequantization of a single NVFP4 block-16 row (still in rotated domain).
inline void nc_dequant_nvfp4_b16_row_cpu(
    const uint8_t* packed_row,
    const uint8_t* scales_row,
    float tensor_scale,
    int K,
    float* out_row) noexcept {
    const int nblk = K >> 4;
    for (int b = 0; b < nblk; ++b) {
        const float sc = nc_nvfp4_fp8_e4m3_to_f32(scales_row[b]) * tensor_scale;
        const uint8_t* pb = packed_row + (size_t)(b << 3);
        float* dst = out_row + (size_t)(b << 4);
        for (int i = 0; i < 8; ++i) {
            const uint8_t byte = pb[i];
            dst[2 * i + 0] = nc_nvfp4_e2m1_lut(byte & 0x0Fu) * sc;
            dst[2 * i + 1] = nc_nvfp4_e2m1_lut(byte >> 4) * sc;
        }
    }
}

// Reference CPU matvec y = W_nvfp4 * H_128(signs .* x) (returns exact dequantized projection).
inline void nc_nvfp4_rht128_matvec_cpu(
    const uint8_t* packed,
    const uint8_t* scales_e4m3,
    float tensor_scale,
    const float* x,
    int N,
    int K,
    float* y_out,
    const float* signs_override = nullptr) {
    std::vector<float> default_signs;
    const float* signs = signs_override;
    if (!signs) {
        default_signs = nc_nvfp4_rht128_signs(K);
        signs = default_signs.data();
    }
    std::vector<float> x_rot((size_t)K);
    nc_hadamard_transform_f32_cpu(x, x_rot.data(), K, 128, signs);
    std::vector<float> w_row((size_t)K);
    const int nblk = K >> 4;
    for (int r = 0; r < N; ++r) {
        nc_dequant_nvfp4_b16_row_cpu(
            packed + (size_t)r * (size_t)(K >> 1),
            scales_e4m3 + (size_t)r * (size_t)nblk,
            tensor_scale, K, w_row.data());
        double acc = 0.0;
        for (int c = 0; c < K; ++c) acc += (double)w_row[(size_t)c] * (double)x_rot[(size_t)c];
        y_out[r] = (float)acc;
    }
}

}  // namespace strata::nemochonk
