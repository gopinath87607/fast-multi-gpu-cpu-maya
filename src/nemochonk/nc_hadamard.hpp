// engine/src/nemochonk/nc_hadamard.hpp - Prism Hadamard-folded weight input transform (CPU reference helper).
// TernaryNet GGUF files store linear weights as W_f = W * diag(signs) * H_block, where H is the normalized
// Sylvester-Walsh-Hadamard matrix per block of `block` input elements. Since H*H = I and signs^2 = I,
// W*x = W_f * (H_blockdiag * (signs .* x)). This header implements that activation-side transform on CPU;
// the CUDA counterpart lives in nc_kernels.cu (nc_hadamard_transform_bf16 / nc_hadamard_transform_f32_inplace).
// Format support for TernaryNet GGUF in Strata by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
#pragma once

#include <cmath>
#include <cstddef>

namespace strata::nemochonk {

inline void nc_hadamard_transform_f32_inplace_cpu(float* x, int K, int block, const float* signs) noexcept {
    if (!x || K <= 0 || block <= 1 || (block & (block - 1)) != 0 || (K % block) != 0) return;
    const float scale = 1.0f / std::sqrt((float)block);
    for (int base = 0; base < K; base += block) {
        float* p = x + base;
        if (signs) {
            for (int i = 0; i < block; ++i) p[i] *= signs[base + i];
        }
        for (int len = 1; len < block; len <<= 1) {
            for (int i = 0; i < block; i += 2 * len) {
                for (int j = 0; j < len; ++j) {
                    const float u = p[i + j];
                    const float v = p[i + j + len];
                    p[i + j]       = u + v;
                    p[i + j + len] = u - v;
                }
            }
        }
        for (int i = 0; i < block; ++i) p[i] *= scale;
    }
}

inline void nc_hadamard_transform_f32_cpu(const float* x, float* out, int K, int block, const float* signs) noexcept {
    if (!x || !out || K <= 0) return;
    for (int i = 0; i < K; ++i) out[i] = x[i];
    nc_hadamard_transform_f32_inplace_cpu(out, K, block, signs);
}

}  // namespace strata::nemochonk
