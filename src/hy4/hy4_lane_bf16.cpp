// src/hy4/hy4_lane_bf16.cpp - AVX2+FMA(+F16C) multi-token / multi-row BF16 and Q8_0 CPU-lane kernels for maya-hy4
// (native BF16, Q8_0, and mixed Q8_0+BF16 routed experts).
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
#include "hy4_lane.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace hy4 {

namespace {

inline float bf16_to_f32_scalar(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

#if defined(__AVX2__) && defined(__FMA__)
inline float hsum256(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

inline __m256 load_bf16_8(const uint16_t* p) {
    const __m128i w16 = _mm_loadu_si128((const __m128i*) p);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w16), 16));
}

// Specialized T=1 decode path: 2 output rows at a time, 4 accumulators per row (8 YMM regs, zero spills),
// reusing each x vector across both rows and prefetching upcoming weight cache lines.
void bf16_rows_avx2_1(const uint16_t* w, int k, const float* x, float* out, int r0, int r1) {
    const int k8 = k & ~7;
    int r = r0;
    for (; r + 1 < r1; r += 2) {
        const uint16_t* wr0 = w + (size_t) r * (size_t) k;
        const uint16_t* wr1 = wr0 + (size_t) k;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 32 <= k8; j += 32) {
            _mm_prefetch((const char*) (wr0 + j + 64), _MM_HINT_T0);
            _mm_prefetch((const char*) (wr1 + j + 64), _MM_HINT_T0);
            const __m256 x0 = _mm256_loadu_ps(x + j);
            const __m256 x1 = _mm256_loadu_ps(x + j + 8);
            const __m256 x2 = _mm256_loadu_ps(x + j + 16);
            const __m256 x3 = _mm256_loadu_ps(x + j + 24);
            a0 = _mm256_fmadd_ps(load_bf16_8(wr0 + j), x0, a0);
            b0 = _mm256_fmadd_ps(load_bf16_8(wr1 + j), x0, b0);
            a1 = _mm256_fmadd_ps(load_bf16_8(wr0 + j + 8), x1, a1);
            b1 = _mm256_fmadd_ps(load_bf16_8(wr1 + j + 8), x1, b1);
            a2 = _mm256_fmadd_ps(load_bf16_8(wr0 + j + 16), x2, a2);
            b2 = _mm256_fmadd_ps(load_bf16_8(wr1 + j + 16), x2, b2);
            a3 = _mm256_fmadd_ps(load_bf16_8(wr0 + j + 24), x3, a3);
            b3 = _mm256_fmadd_ps(load_bf16_8(wr1 + j + 24), x3, b3);
        }
        for (; j < k8; j += 8) {
            const __m256 x0 = _mm256_loadu_ps(x + j);
            a0 = _mm256_fmadd_ps(load_bf16_8(wr0 + j), x0, a0);
            b0 = _mm256_fmadd_ps(load_bf16_8(wr1 + j), x0, b0);
        }
        float s0 = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        float s1 = hsum256(_mm256_add_ps(_mm256_add_ps(b0, b1), _mm256_add_ps(b2, b3)));
        for (int i = k8; i < k; ++i) {
            const float xv = x[i];
            s0 += bf16_to_f32_scalar(wr0[i]) * xv;
            s1 += bf16_to_f32_scalar(wr1[i]) * xv;
        }
        out[r] = s0;
        out[r + 1] = s1;
    }
    for (; r < r1; ++r) {
        const uint16_t* wr = w + (size_t) r * (size_t) k;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 32 <= k8; j += 32) {
            a0 = _mm256_fmadd_ps(load_bf16_8(wr + j), _mm256_loadu_ps(x + j), a0);
            a1 = _mm256_fmadd_ps(load_bf16_8(wr + j + 8), _mm256_loadu_ps(x + j + 8), a1);
            a2 = _mm256_fmadd_ps(load_bf16_8(wr + j + 16), _mm256_loadu_ps(x + j + 16), a2);
            a3 = _mm256_fmadd_ps(load_bf16_8(wr + j + 24), _mm256_loadu_ps(x + j + 24), a3);
        }
        for (; j < k8; j += 8) a0 = _mm256_fmadd_ps(load_bf16_8(wr + j), _mm256_loadu_ps(x + j), a0);
        float sum = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        for (int i = k8; i < k; ++i) sum += bf16_to_f32_scalar(wr[i]) * x[i];
        out[r] = sum;
    }
}

// Fast AVX2+FMA expf(x) via range reduction x = k*ln(2) + r, |r| <= ln(2)/2, degree-5 minimax polynomial (<3e-7 rel err).
inline __m256 exp256_ps(__m256 x) {
    const __m256 c_lo = _mm256_set1_ps(-88.3762626647949f);
    const __m256 c_hi = _mm256_set1_ps(88.3762626647949f);
    x = _mm256_max_ps(c_lo, _mm256_min_ps(c_hi, x));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, x);
    r = _mm256_fnmadd_ps(fx, ln2_lo, r);
    // Horner degree-5 polynomial for exp(r)
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i emm0 = _mm256_cvttps_epi32(fx);
    emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(0x7f));
    emm0 = _mm256_slli_epi32(emm0, 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(emm0));
}

inline void silu_mul_avx2_impl(float* gp, const float* up, int n, float limit) {
    int i = 0;
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    if (limit > 0.0f) {
        const __m256 vlim = _mm256_set1_ps(limit);
        const __m256 vnlim = _mm256_set1_ps(-limit);
        for (; i + 8 <= n; i += 8) {
            __m256 gv = _mm256_min_ps(_mm256_loadu_ps(gp + i), vlim);
            __m256 uv = _mm256_max_ps(vnlim, _mm256_min_ps(_mm256_loadu_ps(up + i), vlim));
            __m256 eg = exp256_ps(_mm256_sub_ps(zero, gv));
            __m256 res = _mm256_mul_ps(_mm256_div_ps(gv, _mm256_add_ps(one, eg)), uv);
            _mm256_storeu_ps(gp + i, res);
        }
    } else {
        for (; i + 8 <= n; i += 8) {
            __m256 gv = _mm256_loadu_ps(gp + i);
            __m256 uv = _mm256_loadu_ps(up + i);
            __m256 eg = exp256_ps(_mm256_sub_ps(zero, gv));
            __m256 res = _mm256_mul_ps(_mm256_div_ps(gv, _mm256_add_ps(one, eg)), uv);
            _mm256_storeu_ps(gp + i, res);
        }
    }
    for (; i < n; ++i) {
        float gv = gp[i], uv = up[i];
        if (limit > 0.0f) {
            if (gv > limit) gv = limit;
            if (uv > limit) uv = limit;
            else if (uv < -limit) uv = -limit;
        }
        gp[i] = (gv / (1.0f + std::exp(-gv))) * uv;
    }
}

// 2-row unrolled multi-token BF16 path for NT=2 or NT=3: 2 output rows x NT tokens (4 or 6 YMM accumulators, zero
// spills), reusing every x[t] load across both rows.
template <int NT>
void bf16_rows_avx2_2row_nt(const uint16_t* w, int k, const float* const* x, float* const* out, int r0, int r1) {
    const int k8 = k & ~7;
    int r = r0;
    for (; r + 1 < r1; r += 2) {
        const uint16_t* wr0 = w + (size_t) r * (size_t) k;
        const uint16_t* wr1 = wr0 + (size_t) k;
        __m256 a0[NT], a1[NT];
        for (int t = 0; t < NT; ++t) {
            a0[t] = _mm256_setzero_ps();
            a1[t] = _mm256_setzero_ps();
        }
        int j = 0;
        for (; j + 16 <= k8; j += 16) {
            _mm_prefetch((const char*) (wr0 + j + 64), _MM_HINT_T0);
            _mm_prefetch((const char*) (wr1 + j + 64), _MM_HINT_T0);
            const __m256 w00 = load_bf16_8(wr0 + j);
            const __m256 w10 = load_bf16_8(wr1 + j);
            for (int t = 0; t < NT; ++t) {
                const __m256 xt = _mm256_loadu_ps(x[t] + j);
                a0[t] = _mm256_fmadd_ps(w00, xt, a0[t]);
                a1[t] = _mm256_fmadd_ps(w10, xt, a1[t]);
            }
            const __m256 w01 = load_bf16_8(wr0 + j + 8);
            const __m256 w11 = load_bf16_8(wr1 + j + 8);
            for (int t = 0; t < NT; ++t) {
                const __m256 xt = _mm256_loadu_ps(x[t] + j + 8);
                a0[t] = _mm256_fmadd_ps(w01, xt, a0[t]);
                a1[t] = _mm256_fmadd_ps(w11, xt, a1[t]);
            }
        }
        for (; j < k8; j += 8) {
            const __m256 w00 = load_bf16_8(wr0 + j);
            const __m256 w10 = load_bf16_8(wr1 + j);
            for (int t = 0; t < NT; ++t) {
                const __m256 xt = _mm256_loadu_ps(x[t] + j);
                a0[t] = _mm256_fmadd_ps(w00, xt, a0[t]);
                a1[t] = _mm256_fmadd_ps(w10, xt, a1[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            float s0 = hsum256(a0[t]);
            float s1 = hsum256(a1[t]);
            for (int i = k8; i < k; ++i) {
                const float xv = x[t][i];
                s0 += bf16_to_f32_scalar(wr0[i]) * xv;
                s1 += bf16_to_f32_scalar(wr1[i]) * xv;
            }
            out[t][r] = s0;
            out[t][r + 1] = s1;
        }
    }
    for (; r < r1; ++r) {
        const uint16_t* wr = w + (size_t) r * (size_t) k;
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        for (int j = 0; j < k8; j += 8) {
            const __m256 w0 = load_bf16_8(wr + j);
            for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x[t] + j), acc[t]);
        }
        for (int t = 0; t < NT; ++t) {
            float sum = hsum256(acc[t]);
            for (int i = k8; i < k; ++i) sum += bf16_to_f32_scalar(wr[i]) * x[t][i];
            out[t][r] = sum;
        }
    }
}

// Multi-token path for NT=4 (2 accumulators/token -> 8 YMM regs, zero spills)
template <int NT>
void bf16_rows_avx2_nt(const uint16_t* w, int k, const float* const* x, float* const* out, int r0, int r1) {
    const int k8 = k & ~7;
    for (int r = r0; r < r1; ++r) {
        const uint16_t* wr = w + (size_t) r * (size_t) k;
        __m256 acc0[NT], acc1[NT];
        for (int t = 0; t < NT; ++t) {
            acc0[t] = _mm256_setzero_ps();
            acc1[t] = _mm256_setzero_ps();
        }
        int j = 0;
        for (; j + 16 <= k8; j += 16) {
            _mm_prefetch((const char*) (wr + j + 64), _MM_HINT_T0);
            const __m256 w0 = load_bf16_8(wr + j);
            const __m256 w1 = load_bf16_8(wr + j + 8);
            for (int t = 0; t < NT; ++t) {
                acc0[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x[t] + j), acc0[t]);
                acc1[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x[t] + j + 8), acc1[t]);
            }
        }
        for (; j < k8; j += 8) {
            const __m256 w0 = load_bf16_8(wr + j);
            for (int t = 0; t < NT; ++t) acc0[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x[t] + j), acc0[t]);
        }
        for (int t = 0; t < NT; ++t) {
            float sum = hsum256(_mm256_add_ps(acc0[t], acc1[t]));
            for (int i = k8; i < k; ++i) sum += bf16_to_f32_scalar(wr[i]) * x[t][i];
            out[t][r] = sum;
        }
    }
}

// Single-pass 5..8-token path: 1 accumulator per token (5..8 YMM regs -> fits cleanly in 16 AVX2 YMM regs, zero spills,
// eliminates 2x DRAM traffic on NT=5,6,7 verify windows and prefill remainders!)
template <int NT>
void bf16_rows_avx2_1row_nt(const uint16_t* w, int k, const float* const* x, float* const* out, int r0, int r1) {
    const int k8 = k & ~7;
    for (int r = r0; r < r1; ++r) {
        const uint16_t* wr = w + (size_t) r * (size_t) k;
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        int j = 0;
        for (; j + 16 <= k8; j += 16) {
            _mm_prefetch((const char*) (wr + j + 64), _MM_HINT_T0);
            const __m256 w0 = load_bf16_8(wr + j);
            for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x[t] + j), acc[t]);
            const __m256 w1 = load_bf16_8(wr + j + 8);
            for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x[t] + j + 8), acc[t]);
        }
        for (; j < k8; j += 8) {
            const __m256 w0 = load_bf16_8(wr + j);
            for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x[t] + j), acc[t]);
        }
        for (int t = 0; t < NT; ++t) {
            float sum = hsum256(acc[t]);
            for (int i = k8; i < k; ++i) sum += bf16_to_f32_scalar(wr[i]) * x[t][i];
            out[t][r] = sum;
        }
    }
}

// ---------------------------------------------------------------- Q8_0 AVX2+FMA+F16C kernels
// block_q8_0 layout: uint16_t d (IEEE fp16 scale) + int8_t qs[32] = 34 bytes per 32 elements.
inline uint16_t rd16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline float f16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
#else
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    uint32_t b;
    if (e == 0) {
        const float f = (float) m * 5.9604644775390625e-8f;
        std::memcpy(&b, &f, 4);
        b |= s;
    } else if (e == 31) {
        b = s | 0x7f800000u | (m << 13);
    } else {
        b = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &b, 4);
    return f;
#endif
}

inline __m128 f16x4_to_f32(uint16_t d0, uint16_t d1, uint16_t d2, uint16_t d3) {
#if defined(__F16C__)
    const uint64_t pack = (uint64_t) d0 | ((uint64_t) d1 << 16) | ((uint64_t) d2 << 32) | ((uint64_t) d3 << 48);
    return _mm_cvtph_ps(_mm_cvtsi64_si128((long long) pack));
#else
    return _mm_setr_ps(f16_to_f32(d0), f16_to_f32(d1), f16_to_f32(d2), f16_to_f32(d3));
#endif
}

inline __m256 mul_sum_i8_pairs_f32(__m256i qx, __m256i qy, __m256i ones16) {
    const __m256i ax = _mm256_sign_epi8(qx, qx);
    const __m256i sy = _mm256_sign_epi8(qy, qx);
    const __m256i p16 = _mm256_maddubs_epi16(ax, sy);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ones16));
}

inline void extract_q8_scales(const uint8_t* y, int nb, float* yd) {
    int ib = 0;
    for (; ib + 4 <= nb; ib += 4) {
        const __m128 v = f16x4_to_f32(rd16(y + (size_t) ib * 34), rd16(y + (size_t) (ib + 1) * 34),
                                      rd16(y + (size_t) (ib + 2) * 34), rd16(y + (size_t) (ib + 3) * 34));
        _mm_storeu_ps(yd + ib, v);
    }
    for (; ib < nb; ++ib) yd[ib] = f16_to_f32(rd16(y + (size_t) ib * 34));
}

// Compute dot products of 2 weight rows (p0, p1) against one Q8_0 activation y (with pre-converted scales yd).
inline void q8_0_dot2_avx2(const uint8_t* p0, const uint8_t* p1, const uint8_t* y, const float* yd, int nb,
                           float& s0, float& s1) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    int ib = 0;
    for (; ib + 2 <= nb; ib += 2) {
        const uint8_t* q0 = p0 + (size_t) ib * 34;
        const uint8_t* q1 = p1 + (size_t) ib * 34;
        const uint8_t* qy = y + (size_t) ib * 34;
        _mm_prefetch((const char*) (q0 + 8 * 34), _MM_HINT_T0);
        _mm_prefetch((const char*) (q1 + 8 * 34), _MM_HINT_T0);
        const __m128 wd = f16x4_to_f32(rd16(q0), rd16(q0 + 34), rd16(q1), rd16(q1 + 34));
        const __m128 sc = _mm_mul_ps(wd, _mm_castpd_ps(_mm_loaddup_pd((const double*) (yd + ib))));
        const __m256i y0 = _mm256_loadu_si256((const __m256i*) (qy + 2));
        const __m256i y1 = _mm256_loadu_si256((const __m256i*) (qy + 36));
        const __m256i x00 = _mm256_loadu_si256((const __m256i*) (q0 + 2));
        const __m256i x10 = _mm256_loadu_si256((const __m256i*) (q1 + 2));
        const __m256i x01 = _mm256_loadu_si256((const __m256i*) (q0 + 36));
        const __m256i x11 = _mm256_loadu_si256((const __m256i*) (q1 + 36));
        a0 = _mm256_fmadd_ps(_mm256_broadcastss_ps(sc), mul_sum_i8_pairs_f32(x00, y0, ones16), a0);
        b0 = _mm256_fmadd_ps(_mm256_broadcastss_ps(_mm_permute_ps(sc, 0xAA)), mul_sum_i8_pairs_f32(x10, y0, ones16), b0);
        a1 = _mm256_fmadd_ps(_mm256_broadcastss_ps(_mm_permute_ps(sc, 0x55)), mul_sum_i8_pairs_f32(x01, y1, ones16), a1);
        b1 = _mm256_fmadd_ps(_mm256_broadcastss_ps(_mm_permute_ps(sc, 0xFF)), mul_sum_i8_pairs_f32(x11, y1, ones16), b1);
    }
    for (; ib < nb; ++ib) {
        const uint8_t* q0 = p0 + (size_t) ib * 34;
        const uint8_t* q1 = p1 + (size_t) ib * 34;
        const uint8_t* qy = y + (size_t) ib * 34;
        const __m256i y0 = _mm256_loadu_si256((const __m256i*) (qy + 2));
        a0 = _mm256_fmadd_ps(_mm256_set1_ps(f16_to_f32(rd16(q0)) * yd[ib]),
                             mul_sum_i8_pairs_f32(_mm256_loadu_si256((const __m256i*) (q0 + 2)), y0, ones16), a0);
        b0 = _mm256_fmadd_ps(_mm256_set1_ps(f16_to_f32(rd16(q1)) * yd[ib]),
                             mul_sum_i8_pairs_f32(_mm256_loadu_si256((const __m256i*) (q1 + 2)), y0, ones16), b0);
    }
    s0 = hsum256(_mm256_add_ps(a0, a1));
    s1 = hsum256(_mm256_add_ps(b0, b1));
}

void q8_0_gate_up_avx2_1(const uint8_t* gate, const uint8_t* up, size_t rb, int nb, const uint8_t* y, float* ff,
                         int r0, int r1, float limit) {
    float yd_stk[512];
    thread_local std::vector<float> yd_vec;
    float* yd = nb <= 512 ? yd_stk : (yd_vec.resize((size_t) nb), yd_vec.data());
    extract_q8_scales(y, nb, yd);
    const bool clamp = limit > 0.0f;
    for (int r = r0; r < r1; ++r) {
        float g = 0.0f, u = 0.0f;
        q8_0_dot2_avx2(gate + (size_t) r * rb, up + (size_t) r * rb, y, yd, nb, g, u);
        if (clamp) {
            if (g > limit) g = limit;
            if (u > limit) u = limit;
            else if (u < -limit) u = -limit;
        }
        ff[r] = (g / (1.0f + std::exp(-g))) * u;
    }
}

// 2-row unrolled multi-token Q8_0 rows for NT = 2, 3: 2 output rows x NT tokens (4 or 6 YMM accumulators, zero
// spills), SIMD f16x4 scale conversion (2 blocks/row at once for NT=2, 1 block x 2 rows), reuses every activation
// vector across both weight rows and reads each weight matrix ONCE (eliminating 2x DRAM traffic on nt=3).
template <int NT>
void q8_0_rows_avx2_2row_nt(const uint8_t* w, size_t rb, int nb, const uint8_t* const* y, float* const* out, int r0,
                            int r1, int out_base) {
    float yd_stk[NT][512];
    thread_local std::vector<float> yd_vec;
    float* yd[NT];
    if (nb <= 512) {
        for (int t = 0; t < NT; ++t) yd[t] = yd_stk[t];
    } else {
        yd_vec.resize((size_t) NT * (size_t) nb);
        for (int t = 0; t < NT; ++t) yd[t] = yd_vec.data() + (size_t) t * (size_t) nb;
    }
    for (int t = 0; t < NT; ++t) extract_q8_scales(y[t], nb, yd[t]);
    const __m256i ones16 = _mm256_set1_epi16(1);
    int r = r0;
    for (; r + 1 < r1; r += 2) {
        const uint8_t* w0 = w + (size_t) r * rb;
        const uint8_t* w1 = w0 + rb;
        __m256 a0[NT], a1[NT];
        for (int t = 0; t < NT; ++t) {
            a0[t] = _mm256_setzero_ps();
            a1[t] = _mm256_setzero_ps();
        }
        for (int ib = 0; ib < nb; ++ib) {
            const uint8_t* q0 = w0 + (size_t) ib * 34;
            const uint8_t* q1 = w1 + (size_t) ib * 34;
            _mm_prefetch((const char*) (q0 + 8 * 34), _MM_HINT_T0);
            _mm_prefetch((const char*) (q1 + 8 * 34), _MM_HINT_T0);
            const float dx0 = f16_to_f32(rd16(q0));
            const float dx1 = f16_to_f32(rd16(q1));
            const __m256i qx0 = _mm256_loadu_si256((const __m256i*) (q0 + 2));
            const __m256i qx1 = _mm256_loadu_si256((const __m256i*) (q1 + 2));
            const __m256i ax0 = _mm256_sign_epi8(qx0, qx0);
            const __m256i ax1 = _mm256_sign_epi8(qx1, qx1);
            for (int t = 0; t < NT; ++t) {
                const __m256i qy = _mm256_loadu_si256((const __m256i*) (y[t] + (size_t) ib * 34 + 2));
                const float ydt = yd[t][ib];
                const __m256i sy0 = _mm256_sign_epi8(qy, qx0);
                const __m256i sy1 = _mm256_sign_epi8(qy, qx1);
                const __m256 pf0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ax0, sy0), ones16));
                const __m256 pf1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ax1, sy1), ones16));
                a0[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx0 * ydt), pf0, a0[t]);
                a1[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx1 * ydt), pf1, a1[t]);
            }
        }
        const int orow = r - out_base;
        for (int t = 0; t < NT; ++t) {
            out[t][orow] = hsum256(a0[t]);
            out[t][orow + 1] = hsum256(a1[t]);
        }
    }
    for (; r < r1; ++r) {
        const uint8_t* wr = w + (size_t) r * rb;
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        for (int ib = 0; ib < nb; ++ib) {
            const uint8_t* qb = wr + (size_t) ib * 34;
            const float dx = f16_to_f32(rd16(qb));
            const __m256i qx = _mm256_loadu_si256((const __m256i*) (qb + 2));
            const __m256i ax = _mm256_sign_epi8(qx, qx);
            for (int t = 0; t < NT; ++t) {
                const __m256i qy = _mm256_loadu_si256((const __m256i*) (y[t] + (size_t) ib * 34 + 2));
                const __m256i sy = _mm256_sign_epi8(qy, qx);
                const __m256 pf = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones16));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * yd[t][ib]), pf, acc[t]);
            }
        }
        const int orow = r - out_base;
        for (int t = 0; t < NT; ++t) out[t][orow] = hsum256(acc[t]);
    }
}

// Horizontal int32 sum of 4 __m256i vectors -> 4 int32 lanes [sum(v0), sum(v1), sum(v2), sum(v3)].
inline __m128i hsum4_i32(__m256i v0, __m256i v1, __m256i v2, __m256i v3) {
    const __m256i s0 = _mm256_add_epi32(_mm256_unpacklo_epi32(v0, v1), _mm256_unpackhi_epi32(v0, v1));
    const __m256i s1 = _mm256_add_epi32(_mm256_unpacklo_epi32(v2, v3), _mm256_unpackhi_epi32(v2, v3));
    const __m256i c0 = _mm256_add_epi32(_mm256_unpacklo_epi64(s0, s1), _mm256_unpackhi_epi64(s0, s1));
    return _mm_add_epi32(_mm256_castsi256_si128(c0), _mm256_extracti128_si256(c0, 1));
}

// Horizontal int32 sum of 8 __m256i vectors -> 8 int32 lanes [sum(v0) .. sum(v7)].
// Reduces 8x vcvtdq2ps + 8x vmulss + 8x vbroadcastss + 8x vfmadd231ps down to 1x each and 1 YMM accumulator per row!
inline __m256i hsum8_i32(__m256i v0, __m256i v1, __m256i v2, __m256i v3,
                         __m256i v4, __m256i v5, __m256i v6, __m256i v7) {
    const __m256i s0 = _mm256_add_epi32(_mm256_unpacklo_epi32(v0, v1), _mm256_unpackhi_epi32(v0, v1));
    const __m256i s1 = _mm256_add_epi32(_mm256_unpacklo_epi32(v2, v3), _mm256_unpackhi_epi32(v2, v3));
    const __m256i c0 = _mm256_add_epi32(_mm256_unpacklo_epi64(s0, s1), _mm256_unpackhi_epi64(s0, s1));
    const __m256i s2 = _mm256_add_epi32(_mm256_unpacklo_epi32(v4, v5), _mm256_unpackhi_epi32(v4, v5));
    const __m256i s3 = _mm256_add_epi32(_mm256_unpacklo_epi32(v6, v7), _mm256_unpackhi_epi32(v6, v7));
    const __m256i c1 = _mm256_add_epi32(_mm256_unpacklo_epi64(s2, s3), _mm256_unpackhi_epi64(s2, s3));
    const __m256i lo = _mm256_permute2x128_si256(c0, c1, 0x20);
    const __m256i hi = _mm256_permute2x128_si256(c0, c1, 0x31);
    return _mm256_add_epi32(lo, hi);
}

inline __m256i i8_dot32_8(__m256i ax, __m256i qx, __m256i qy, __m256i ones16) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(qy, qx)), ones16);
}

// 2-row unrolled, transposed 8-token Q8_0 rows kernel (handles active_nt in 5..8 in one weight pass, 2 YMM accs total).
void q8_0_rows_avx2_nt8_2row(const uint8_t* w, size_t rb, int nb, const uint8_t* const* y, int active_nt,
                             float* const* out, int r0, int r1, int out_base) {
    const uint8_t* yp[8];
    for (int t = 0; t < 8; ++t) yp[t] = t < active_nt ? y[t] : y[0];
    alignas(32) float yd_stk[512 * 8];
    thread_local std::vector<float> yd_vec;
    float* ydt = yd_stk;
    if (nb > 512) {
        yd_vec.resize((size_t) nb * 8);
        ydt = yd_vec.data();
    }
    for (int ib = 0; ib < nb; ++ib) {
        const size_t off = (size_t) ib * 34;
        float* d = ydt + (size_t) ib * 8;
        const __m128 d0 = f16x4_to_f32(rd16(yp[0] + off), rd16(yp[1] + off), rd16(yp[2] + off), rd16(yp[3] + off));
        const __m128 d1 = f16x4_to_f32(rd16(yp[4] + off), rd16(yp[5] + off), rd16(yp[6] + off), rd16(yp[7] + off));
        _mm_storeu_ps(d, d0);
        _mm_storeu_ps(d + 4, d1);
    }
    const __m256i ones16 = _mm256_set1_epi16(1);
    int r = r0;
    for (; r + 1 < r1; r += 2) {
        const uint8_t* w0 = w + (size_t) r * rb;
        const uint8_t* w1 = w0 + rb;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (int ib = 0; ib < nb; ++ib) {
            const size_t off = (size_t) ib * 34;
            const uint8_t* q0 = w0 + off;
            const uint8_t* q1 = w1 + off;
            _mm_prefetch((const char*) (q0 + 8 * 34), _MM_HINT_T0);
            _mm_prefetch((const char*) (q1 + 8 * 34), _MM_HINT_T0);
            const __m256 vdx0 = _mm256_set1_ps(f16_to_f32(rd16(q0)));
            const __m256 vdx1 = _mm256_set1_ps(f16_to_f32(rd16(q1)));
            const __m256 vyd = _mm256_loadu_ps(ydt + (size_t) ib * 8);
            const __m256i qx0 = _mm256_loadu_si256((const __m256i*) (q0 + 2));
            const __m256i ax0 = _mm256_sign_epi8(qx0, qx0);
            const __m256i qx1 = _mm256_loadu_si256((const __m256i*) (q1 + 2));
            const __m256i ax1 = _mm256_sign_epi8(qx1, qx1);
            const __m256i y0 = _mm256_loadu_si256((const __m256i*) (yp[0] + off + 2));
            const __m256i y1 = _mm256_loadu_si256((const __m256i*) (yp[1] + off + 2));
            const __m256i y2 = _mm256_loadu_si256((const __m256i*) (yp[2] + off + 2));
            const __m256i y3 = _mm256_loadu_si256((const __m256i*) (yp[3] + off + 2));
            const __m256i a0 = i8_dot32_8(ax0, qx0, y0, ones16);
            const __m256i b0 = i8_dot32_8(ax1, qx1, y0, ones16);
            const __m256i a1 = i8_dot32_8(ax0, qx0, y1, ones16);
            const __m256i b1 = i8_dot32_8(ax1, qx1, y1, ones16);
            const __m256i a2 = i8_dot32_8(ax0, qx0, y2, ones16);
            const __m256i b2 = i8_dot32_8(ax1, qx1, y2, ones16);
            const __m256i a3 = i8_dot32_8(ax0, qx0, y3, ones16);
            const __m256i b3 = i8_dot32_8(ax1, qx1, y3, ones16);
            const __m256i y4 = _mm256_loadu_si256((const __m256i*) (yp[4] + off + 2));
            const __m256i y5 = _mm256_loadu_si256((const __m256i*) (yp[5] + off + 2));
            const __m256i y6 = _mm256_loadu_si256((const __m256i*) (yp[6] + off + 2));
            const __m256i y7 = _mm256_loadu_si256((const __m256i*) (yp[7] + off + 2));
            const __m256i a4 = i8_dot32_8(ax0, qx0, y4, ones16);
            const __m256i b4 = i8_dot32_8(ax1, qx1, y4, ones16);
            const __m256i a5 = i8_dot32_8(ax0, qx0, y5, ones16);
            const __m256i b5 = i8_dot32_8(ax1, qx1, y5, ones16);
            const __m256i a6 = i8_dot32_8(ax0, qx0, y6, ones16);
            const __m256i b6 = i8_dot32_8(ax1, qx1, y6, ones16);
            const __m256i a7 = i8_dot32_8(ax0, qx0, y7, ones16);
            const __m256i b7 = i8_dot32_8(ax1, qx1, y7, ones16);
            const __m256 pf0 = _mm256_cvtepi32_ps(hsum8_i32(a0, a1, a2, a3, a4, a5, a6, a7));
            const __m256 pf1 = _mm256_cvtepi32_ps(hsum8_i32(b0, b1, b2, b3, b4, b5, b6, b7));
            acc0 = _mm256_fmadd_ps(_mm256_mul_ps(vdx0, vyd), pf0, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_mul_ps(vdx1, vyd), pf1, acc1);
        }
        alignas(32) float res0[8], res1[8];
        _mm256_store_ps(res0, acc0);
        _mm256_store_ps(res1, acc1);
        const int orow = r - out_base;
        for (int t = 0; t < active_nt; ++t) {
            out[t][orow] = res0[t];
            out[t][orow + 1] = res1[t];
        }
    }
    if (r < r1) {
        const uint8_t* w0 = w + (size_t) r * rb;
        __m256 acc0 = _mm256_setzero_ps();
        for (int ib = 0; ib < nb; ++ib) {
            const size_t off = (size_t) ib * 34;
            const uint8_t* q0 = w0 + off;
            const __m256 vdx0 = _mm256_set1_ps(f16_to_f32(rd16(q0)));
            const __m256 vyd = _mm256_loadu_ps(ydt + (size_t) ib * 8);
            const __m256i qx0 = _mm256_loadu_si256((const __m256i*) (q0 + 2));
            const __m256i ax0 = _mm256_sign_epi8(qx0, qx0);
            const __m256i a0 = i8_dot32_8(ax0, qx0, _mm256_loadu_si256((const __m256i*) (yp[0] + off + 2)), ones16);
            const __m256i a1 = i8_dot32_8(ax0, qx0, _mm256_loadu_si256((const __m256i*) (yp[1] + off + 2)), ones16);
            const __m256i a2 = i8_dot32_8(ax0, qx0, _mm256_loadu_si256((const __m256i*) (yp[2] + off + 2)), ones16);
            const __m256i a3 = i8_dot32_8(ax0, qx0, _mm256_loadu_si256((const __m256i*) (yp[3] + off + 2)), ones16);
            const __m256i a4 = i8_dot32_8(ax0, qx0, _mm256_loadu_si256((const __m256i*) (yp[4] + off + 2)), ones16);
            const __m256i a5 = i8_dot32_8(ax0, qx0, _mm256_loadu_si256((const __m256i*) (yp[5] + off + 2)), ones16);
            const __m256i a6 = i8_dot32_8(ax0, qx0, _mm256_loadu_si256((const __m256i*) (yp[6] + off + 2)), ones16);
            const __m256i a7 = i8_dot32_8(ax0, qx0, _mm256_loadu_si256((const __m256i*) (yp[7] + off + 2)), ones16);
            const __m256 pf0 = _mm256_cvtepi32_ps(hsum8_i32(a0, a1, a2, a3, a4, a5, a6, a7));
            acc0 = _mm256_fmadd_ps(_mm256_mul_ps(vdx0, vyd), pf0, acc0);
        }
        alignas(32) float res0[8];
        _mm256_store_ps(res0, acc0);
        const int orow = r - out_base;
        for (int t = 0; t < active_nt; ++t) out[t][orow] = res0[t];
    }
}

// 2-row unrolled, transposed 4-token Q8_0 rows kernel (2 XMM accs total, zero spills).
void q8_0_rows_avx2_nt4_2row(const uint8_t* w, size_t rb, int nb, const uint8_t* const* y, float* const* out, int r0,
                             int r1, int out_base) {
    alignas(16) float yd_stk[512 * 4];
    thread_local std::vector<float> yd_vec;
    float* ydt = yd_stk;
    if (nb > 512) {
        yd_vec.resize((size_t) nb * 4);
        ydt = yd_vec.data();
    }
    for (int ib = 0; ib < nb; ++ib) {
        const size_t off = (size_t) ib * 34;
        const __m128 d0 = f16x4_to_f32(rd16(y[0] + off), rd16(y[1] + off), rd16(y[2] + off), rd16(y[3] + off));
        _mm_storeu_ps(ydt + (size_t) ib * 4, d0);
    }
    const __m256i ones16 = _mm256_set1_epi16(1);
    int r = r0;
    for (; r + 1 < r1; r += 2) {
        const uint8_t* w0 = w + (size_t) r * rb;
        const uint8_t* w1 = w0 + rb;
        __m128 acc0 = _mm_setzero_ps();
        __m128 acc1 = _mm_setzero_ps();
        for (int ib = 0; ib < nb; ++ib) {
            const size_t off = (size_t) ib * 34;
            const uint8_t* q0 = w0 + off;
            const uint8_t* q1 = w1 + off;
            _mm_prefetch((const char*) (q0 + 8 * 34), _MM_HINT_T0);
            _mm_prefetch((const char*) (q1 + 8 * 34), _MM_HINT_T0);
            const __m128 vdx0 = _mm_set1_ps(f16_to_f32(rd16(q0)));
            const __m128 vdx1 = _mm_set1_ps(f16_to_f32(rd16(q1)));
            const __m128 vyd = _mm_loadu_ps(ydt + (size_t) ib * 4);
            const __m256i qx0 = _mm256_loadu_si256((const __m256i*) (q0 + 2));
            const __m256i ax0 = _mm256_sign_epi8(qx0, qx0);
            const __m256i qx1 = _mm256_loadu_si256((const __m256i*) (q1 + 2));
            const __m256i ax1 = _mm256_sign_epi8(qx1, qx1);
            const __m256i y0 = _mm256_loadu_si256((const __m256i*) (y[0] + off + 2));
            const __m256i y1 = _mm256_loadu_si256((const __m256i*) (y[1] + off + 2));
            const __m256i y2 = _mm256_loadu_si256((const __m256i*) (y[2] + off + 2));
            const __m256i y3 = _mm256_loadu_si256((const __m256i*) (y[3] + off + 2));
            const __m128 pf0 = _mm_cvtepi32_ps(hsum4_i32(
                i8_dot32_8(ax0, qx0, y0, ones16), i8_dot32_8(ax0, qx0, y1, ones16),
                i8_dot32_8(ax0, qx0, y2, ones16), i8_dot32_8(ax0, qx0, y3, ones16)));
            const __m128 pf1 = _mm_cvtepi32_ps(hsum4_i32(
                i8_dot32_8(ax1, qx1, y0, ones16), i8_dot32_8(ax1, qx1, y1, ones16),
                i8_dot32_8(ax1, qx1, y2, ones16), i8_dot32_8(ax1, qx1, y3, ones16)));
            acc0 = _mm_fmadd_ps(_mm_mul_ps(vdx0, vyd), pf0, acc0);
            acc1 = _mm_fmadd_ps(_mm_mul_ps(vdx1, vyd), pf1, acc1);
        }
        alignas(16) float res0[4], res1[4];
        _mm_store_ps(res0, acc0);
        _mm_store_ps(res1, acc1);
        const int orow = r - out_base;
        for (int t = 0; t < 4; ++t) {
            out[t][orow] = res0[t];
            out[t][orow + 1] = res1[t];
        }
    }
    if (r < r1) {
        const uint8_t* w0 = w + (size_t) r * rb;
        __m128 acc0 = _mm_setzero_ps();
        for (int ib = 0; ib < nb; ++ib) {
            const size_t off = (size_t) ib * 34;
            const uint8_t* q0 = w0 + off;
            const __m128 vdx0 = _mm_set1_ps(f16_to_f32(rd16(q0)));
            const __m128 vyd = _mm_loadu_ps(ydt + (size_t) ib * 4);
            const __m256i qx0 = _mm256_loadu_si256((const __m256i*) (q0 + 2));
            const __m256i ax0 = _mm256_sign_epi8(qx0, qx0);
            const __m128 pf0 = _mm_cvtepi32_ps(hsum4_i32(
                i8_dot32_8(ax0, qx0, _mm256_loadu_si256((const __m256i*) (y[0] + off + 2)), ones16),
                i8_dot32_8(ax0, qx0, _mm256_loadu_si256((const __m256i*) (y[1] + off + 2)), ones16),
                i8_dot32_8(ax0, qx0, _mm256_loadu_si256((const __m256i*) (y[2] + off + 2)), ones16),
                i8_dot32_8(ax0, qx0, _mm256_loadu_si256((const __m256i*) (y[3] + off + 2)), ones16)));
            acc0 = _mm_fmadd_ps(_mm_mul_ps(vdx0, vyd), pf0, acc0);
        }
        alignas(16) float res0[4];
        _mm_store_ps(res0, acc0);
        const int orow = r - out_base;
        for (int t = 0; t < 4; ++t) out[t][orow] = res0[t];
    }
}

// Fused Gate+Up+SwiGLU in registers for active_nt in 4..8: loads activations ONCE for both gate & up,
// eliminates ubuf round-trip and runs vectorized exp256_ps right on the two register accumulators.
void q8_0_gate_up_avx2_nt8(const uint8_t* gate, const uint8_t* up, size_t rb, int nb, const uint8_t* const* y,
                           int active_nt, float* const* ff, int r0, int r1, float limit) {
    const uint8_t* yp[8];
    for (int t = 0; t < 8; ++t) yp[t] = t < active_nt ? y[t] : y[0];
    alignas(32) float yd_stk[512 * 8];
    thread_local std::vector<float> yd_vec;
    float* ydt = yd_stk;
    if (nb > 512) {
        yd_vec.resize((size_t) nb * 8);
        ydt = yd_vec.data();
    }
    for (int ib = 0; ib < nb; ++ib) {
        const size_t off = (size_t) ib * 34;
        float* d = ydt + (size_t) ib * 8;
        const __m128 d0 = f16x4_to_f32(rd16(yp[0] + off), rd16(yp[1] + off), rd16(yp[2] + off), rd16(yp[3] + off));
        const __m128 d1 = f16x4_to_f32(rd16(yp[4] + off), rd16(yp[5] + off), rd16(yp[6] + off), rd16(yp[7] + off));
        _mm_storeu_ps(d, d0);
        _mm_storeu_ps(d + 4, d1);
    }
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    const bool clamp = limit > 0.0f;
    const __m256 vlim = _mm256_set1_ps(limit);
    const __m256 vnlim = _mm256_set1_ps(-limit);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* wg = gate + (size_t) r * rb;
        const uint8_t* wu = up + (size_t) r * rb;
        __m256 ag = _mm256_setzero_ps();
        __m256 au = _mm256_setzero_ps();
        for (int ib = 0; ib < nb; ++ib) {
            const size_t off = (size_t) ib * 34;
            const uint8_t* qg = wg + off;
            const uint8_t* qu = wu + off;
            _mm_prefetch((const char*) (qg + 8 * 34), _MM_HINT_T0);
            _mm_prefetch((const char*) (qu + 8 * 34), _MM_HINT_T0);
            const __m256 vdxg = _mm256_set1_ps(f16_to_f32(rd16(qg)));
            const __m256 vdxu = _mm256_set1_ps(f16_to_f32(rd16(qu)));
            const __m256 vyd = _mm256_loadu_ps(ydt + (size_t) ib * 8);
            const __m256i qxg = _mm256_loadu_si256((const __m256i*) (qg + 2));
            const __m256i axg = _mm256_sign_epi8(qxg, qxg);
            const __m256i qxu = _mm256_loadu_si256((const __m256i*) (qu + 2));
            const __m256i axu = _mm256_sign_epi8(qxu, qxu);
            const __m256i y0 = _mm256_loadu_si256((const __m256i*) (yp[0] + off + 2));
            const __m256i y1 = _mm256_loadu_si256((const __m256i*) (yp[1] + off + 2));
            const __m256i y2 = _mm256_loadu_si256((const __m256i*) (yp[2] + off + 2));
            const __m256i y3 = _mm256_loadu_si256((const __m256i*) (yp[3] + off + 2));
            const __m256i g0 = i8_dot32_8(axg, qxg, y0, ones16);
            const __m256i u0 = i8_dot32_8(axu, qxu, y0, ones16);
            const __m256i g1 = i8_dot32_8(axg, qxg, y1, ones16);
            const __m256i u1 = i8_dot32_8(axu, qxu, y1, ones16);
            const __m256i g2 = i8_dot32_8(axg, qxg, y2, ones16);
            const __m256i u2 = i8_dot32_8(axu, qxu, y2, ones16);
            const __m256i g3 = i8_dot32_8(axg, qxg, y3, ones16);
            const __m256i u3 = i8_dot32_8(axu, qxu, y3, ones16);
            const __m256i y4 = _mm256_loadu_si256((const __m256i*) (yp[4] + off + 2));
            const __m256i y5 = _mm256_loadu_si256((const __m256i*) (yp[5] + off + 2));
            const __m256i y6 = _mm256_loadu_si256((const __m256i*) (yp[6] + off + 2));
            const __m256i y7 = _mm256_loadu_si256((const __m256i*) (yp[7] + off + 2));
            const __m256i g4 = i8_dot32_8(axg, qxg, y4, ones16);
            const __m256i u4 = i8_dot32_8(axu, qxu, y4, ones16);
            const __m256i g5 = i8_dot32_8(axg, qxg, y5, ones16);
            const __m256i u5 = i8_dot32_8(axu, qxu, y5, ones16);
            const __m256i g6 = i8_dot32_8(axg, qxg, y6, ones16);
            const __m256i u6 = i8_dot32_8(axu, qxu, y6, ones16);
            const __m256i g7 = i8_dot32_8(axg, qxg, y7, ones16);
            const __m256i u7 = i8_dot32_8(axu, qxu, y7, ones16);
            const __m256 pfg = _mm256_cvtepi32_ps(hsum8_i32(g0, g1, g2, g3, g4, g5, g6, g7));
            const __m256 pfu = _mm256_cvtepi32_ps(hsum8_i32(u0, u1, u2, u3, u4, u5, u6, u7));
            ag = _mm256_fmadd_ps(_mm256_mul_ps(vdxg, vyd), pfg, ag);
            au = _mm256_fmadd_ps(_mm256_mul_ps(vdxu, vyd), pfu, au);
        }
        if (clamp) {
            ag = _mm256_min_ps(ag, vlim);
            au = _mm256_max_ps(vnlim, _mm256_min_ps(au, vlim));
        }
        const __m256 eg = exp256_ps(_mm256_sub_ps(zero, ag));
        const __m256 res = _mm256_mul_ps(_mm256_div_ps(ag, _mm256_add_ps(one, eg)), au);
        alignas(32) float outv[8];
        _mm256_store_ps(outv, res);
        for (int t = 0; t < active_nt; ++t) ff[t][r] = outv[t];
    }
}

void q8_0_gate_up_avx2_nt4(const uint8_t* gate, const uint8_t* up, size_t rb, int nb, const uint8_t* const* y,
                           float* const* ff, int r0, int r1, float limit) {
    alignas(16) float yd_stk[512 * 4];
    thread_local std::vector<float> yd_vec;
    float* ydt = yd_stk;
    if (nb > 512) {
        yd_vec.resize((size_t) nb * 4);
        ydt = yd_vec.data();
    }
    for (int ib = 0; ib < nb; ++ib) {
        const size_t off = (size_t) ib * 34;
        const __m128 d0 = f16x4_to_f32(rd16(y[0] + off), rd16(y[1] + off), rd16(y[2] + off), rd16(y[3] + off));
        _mm_storeu_ps(ydt + (size_t) ib * 4, d0);
    }
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    const bool clamp = limit > 0.0f;
    const __m256 vlim = _mm256_set1_ps(limit);
    const __m256 vnlim = _mm256_set1_ps(-limit);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* wg = gate + (size_t) r * rb;
        const uint8_t* wu = up + (size_t) r * rb;
        __m128 ag = _mm_setzero_ps();
        __m128 au = _mm_setzero_ps();
        for (int ib = 0; ib < nb; ++ib) {
            const size_t off = (size_t) ib * 34;
            const uint8_t* qg = wg + off;
            const uint8_t* qu = wu + off;
            _mm_prefetch((const char*) (qg + 8 * 34), _MM_HINT_T0);
            _mm_prefetch((const char*) (qu + 8 * 34), _MM_HINT_T0);
            const __m128 vdxg = _mm_set1_ps(f16_to_f32(rd16(qg)));
            const __m128 vdxu = _mm_set1_ps(f16_to_f32(rd16(qu)));
            const __m128 vyd = _mm_loadu_ps(ydt + (size_t) ib * 4);
            const __m256i qxg = _mm256_loadu_si256((const __m256i*) (qg + 2));
            const __m256i axg = _mm256_sign_epi8(qxg, qxg);
            const __m256i qxu = _mm256_loadu_si256((const __m256i*) (qu + 2));
            const __m256i axu = _mm256_sign_epi8(qxu, qxu);
            const __m256i y0 = _mm256_loadu_si256((const __m256i*) (y[0] + off + 2));
            const __m256i y1 = _mm256_loadu_si256((const __m256i*) (y[1] + off + 2));
            const __m256i y2 = _mm256_loadu_si256((const __m256i*) (y[2] + off + 2));
            const __m256i y3 = _mm256_loadu_si256((const __m256i*) (y[3] + off + 2));
            const __m128 pfg = _mm_cvtepi32_ps(hsum4_i32(
                i8_dot32_8(axg, qxg, y0, ones16), i8_dot32_8(axg, qxg, y1, ones16),
                i8_dot32_8(axg, qxg, y2, ones16), i8_dot32_8(axg, qxg, y3, ones16)));
            const __m128 pfu = _mm_cvtepi32_ps(hsum4_i32(
                i8_dot32_8(axu, qxu, y0, ones16), i8_dot32_8(axu, qxu, y1, ones16),
                i8_dot32_8(axu, qxu, y2, ones16), i8_dot32_8(axu, qxu, y3, ones16)));
            ag = _mm_fmadd_ps(_mm_mul_ps(vdxg, vyd), pfg, ag);
            au = _mm_fmadd_ps(_mm_mul_ps(vdxu, vyd), pfu, au);
        }
        __m256 ag8 = _mm256_set_m128(ag, ag);
        __m256 au8 = _mm256_set_m128(au, au);
        if (clamp) {
            ag8 = _mm256_min_ps(ag8, vlim);
            au8 = _mm256_max_ps(vnlim, _mm256_min_ps(au8, vlim));
        }
        const __m256 eg = exp256_ps(_mm256_sub_ps(zero, ag8));
        const __m256 res = _mm256_mul_ps(_mm256_div_ps(ag8, _mm256_add_ps(one, eg)), au8);
        alignas(16) float outv[4];
        _mm_store_ps(outv, _mm256_castps256_ps128(res));
        for (int t = 0; t < 4; ++t) ff[t][r] = outv[t];
    }
}

void q8_0_rows_avx2_1_off(const uint8_t* w, size_t rb, int nb, const uint8_t* y, float* out, int r0, int r1,
                          int out_base) {
    float yd_stk[512];
    thread_local std::vector<float> yd_vec;
    float* yd = nb <= 512 ? yd_stk : (yd_vec.resize((size_t) nb), yd_vec.data());
    extract_q8_scales(y, nb, yd);
    int r = r0;
    for (; r + 1 < r1; r += 2) {
        const uint8_t* p0 = w + (size_t) r * rb;
        q8_0_dot2_avx2(p0, p0 + rb, y, yd, nb, out[r - out_base], out[r + 1 - out_base]);
    }
    if (r < r1) {
        const uint8_t* p0 = w + (size_t) r * rb;
        float dummy = 0.0f;
        q8_0_dot2_avx2(p0, p0, y, yd, nb, out[r - out_base], dummy);
    }
}

void q8_0_rows_dispatch(const uint8_t* w, size_t row_bytes, int k, const void* const* act, int nt, float* const* out,
                        int r0, int r1, int out_base) {
    const int nb = k / 32;
    const uint8_t* const* y = reinterpret_cast<const uint8_t* const*>(act);
    for (int t0 = 0; t0 < nt;) {
        const int rem = nt - t0;
        if (rem >= 8) {
            q8_0_rows_avx2_nt8_2row(w, row_bytes, nb, y + t0, 8, out + t0, r0, r1, out_base);
            t0 += 8;
        } else if (rem >= 5) {
            q8_0_rows_avx2_nt8_2row(w, row_bytes, nb, y + t0, rem, out + t0, r0, r1, out_base);
            t0 += rem;
        } else if (rem == 4) {
            q8_0_rows_avx2_nt4_2row(w, row_bytes, nb, y + t0, out + t0, r0, r1, out_base);
            t0 += 4;
        } else if (rem == 3) {
            q8_0_rows_avx2_2row_nt<3>(w, row_bytes, nb, y + t0, out + t0, r0, r1, out_base);
            t0 += 3;
        } else if (rem == 2) {
            q8_0_rows_avx2_2row_nt<2>(w, row_bytes, nb, y + t0, out + t0, r0, r1, out_base);
            t0 += 2;
        } else {
            q8_0_rows_avx2_1_off(w, row_bytes, nb, y[t0], out[t0], r0, r1, out_base);
            t0 += 1;
        }
    }
}
#endif

}  // namespace

bool q8_0_cpu_available() {
#if defined(__AVX2__) && defined(__FMA__)
    return true;
#else
    return false;
#endif
}

void q8_0_cpu_rows(const uint8_t* w, size_t row_bytes, int k, const void* const* act, int nt, float* const* out, int r0,
                   int r1) {
    if (r1 <= r0 || nt <= 0) return;
#if defined(__AVX2__) && defined(__FMA__)
    q8_0_rows_dispatch(w, row_bytes, k, act, nt, out, r0, r1, 0);
#else
    (void) w; (void) row_bytes; (void) k; (void) act; (void) nt; (void) out; (void) r0; (void) r1;
#endif
}

void q8_0_cpu_gate_up(const uint8_t* gate, const uint8_t* up, size_t row_bytes, int k, const void* const* act, int nt,
                      float* const* ff, int r0, int r1, float limit) {
    if (r1 <= r0 || nt <= 0) return;
#if defined(__AVX2__) && defined(__FMA__)
    const int nb = k / 32;
    const uint8_t* const* y = reinterpret_cast<const uint8_t* const*>(act);
    for (int t0 = 0; t0 < nt;) {
        const int rem = nt - t0;
        if (rem >= 8) {
            q8_0_gate_up_avx2_nt8(gate, up, row_bytes, nb, y + t0, 8, ff + t0, r0, r1, limit);
            t0 += 8;
        } else if (rem >= 5) {
            q8_0_gate_up_avx2_nt8(gate, up, row_bytes, nb, y + t0, rem, ff + t0, r0, r1, limit);
            t0 += rem;
        } else if (rem == 4) {
            q8_0_gate_up_avx2_nt4(gate, up, row_bytes, nb, y + t0, ff + t0, r0, r1, limit);
            t0 += 4;
        } else if (rem == 1) {
            q8_0_gate_up_avx2_1(gate, up, row_bytes, nb, y[t0], ff[t0], r0, r1, limit);
            t0 += 1;
        } else {
            const int nr = r1 - r0;
            thread_local std::vector<float> ubuf;
            float* uo[3];
            ubuf.resize((size_t) rem * (size_t) nr);
            for (int t = 0; t < rem; ++t) uo[t] = ubuf.data() + (size_t) t * (size_t) nr;
            q8_0_rows_dispatch(gate, row_bytes, k, act + t0, rem, ff + t0, r0, r1, 0);
            q8_0_rows_dispatch(up, row_bytes, k, act + t0, rem, uo, r0, r1, r0);
            for (int t = 0; t < rem; ++t) silu_mul_avx2_impl(ff[t0 + t] + r0, uo[t], nr, limit);
            t0 += rem;
        }
    }
#else
    (void) gate; (void) up; (void) row_bytes; (void) k; (void) act; (void) nt; (void) ff; (void) r0; (void) r1;
    (void) limit;
#endif
}

void silu_mul_rows(float* gate, const float* up, int n, float limit) {
    if (n <= 0) return;
#if defined(__AVX2__) && defined(__FMA__)
    silu_mul_avx2_impl(gate, up, n, limit);
#else
    for (int i = 0; i < n; ++i) {
        float gv = gate[i], uv = up[i];
        if (limit > 0.0f) {
            if (gv > limit) gv = limit;
            if (uv > limit) uv = limit;
            else if (uv < -limit) uv = -limit;
        }
        gate[i] = (gv / (1.0f + std::exp(-gv))) * uv;
    }
#endif
}

void bf16_cpu_rows(const uint16_t* w, int k, const float* const* x, int nt, float* const* out, int r0, int r1) {
    if (r1 <= r0 || nt <= 0) return;
#if defined(__AVX2__) && defined(__FMA__)
    for (int t0 = 0; t0 < nt;) {
        const int rem = nt - t0;
        if (rem >= 8) {
            bf16_rows_avx2_1row_nt<8>(w, k, x + t0, out + t0, r0, r1);
            t0 += 8;
        } else if (rem == 7) {
            bf16_rows_avx2_1row_nt<7>(w, k, x + t0, out + t0, r0, r1);
            t0 += 7;
        } else if (rem == 6) {
            bf16_rows_avx2_1row_nt<6>(w, k, x + t0, out + t0, r0, r1);
            t0 += 6;
        } else if (rem == 5) {
            bf16_rows_avx2_1row_nt<5>(w, k, x + t0, out + t0, r0, r1);
            t0 += 5;
        } else if (rem == 4) {
            bf16_rows_avx2_nt<4>(w, k, x + t0, out + t0, r0, r1);
            t0 += 4;
        } else if (rem == 3) {
            bf16_rows_avx2_2row_nt<3>(w, k, x + t0, out + t0, r0, r1);
            t0 += 3;
        } else if (rem == 2) {
            bf16_rows_avx2_2row_nt<2>(w, k, x + t0, out + t0, r0, r1);
            t0 += 2;
        } else {
            bf16_rows_avx2_1(w, k, x[t0], out[t0], r0, r1);
            t0 += 1;
        }
    }
#else
    for (int r = r0; r < r1; ++r) {
        const uint16_t* wr = w + (size_t) r * (size_t) k;
        for (int t = 0; t < nt; ++t) {
            float sum = 0.0f;
            const float* xt = x[t];
            for (int j = 0; j < k; ++j) sum += bf16_to_f32_scalar(wr[j]) * xt[j];
            out[t][r] = sum;
        }
    }
#endif
}

void memcpy_nt(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
#if defined(__AVX2__)
    uint8_t* d = (uint8_t*) dst;
    const uint8_t* s = (const uint8_t*) src;
    if (bytes < 4096) {
        std::memcpy(d, s, bytes);
        return;
    }
    const size_t mis = (uintptr_t) d & 31u;
    if (mis != 0) {
        const size_t head = 32u - mis;
        std::memcpy(d, s, head);
        d += head;
        s += head;
        bytes -= head;
    }
    size_t i = 0;
    for (; i + 256 <= bytes; i += 256) {
        _mm_prefetch((const char*) (s + i + 512), _MM_HINT_NTA);
        _mm_prefetch((const char*) (s + i + 576), _MM_HINT_NTA);
        _mm_prefetch((const char*) (s + i + 640), _MM_HINT_NTA);
        _mm_prefetch((const char*) (s + i + 704), _MM_HINT_NTA);
        const __m256i v0 = _mm256_loadu_si256((const __m256i*) (s + i + 0));
        const __m256i v1 = _mm256_loadu_si256((const __m256i*) (s + i + 32));
        const __m256i v2 = _mm256_loadu_si256((const __m256i*) (s + i + 64));
        const __m256i v3 = _mm256_loadu_si256((const __m256i*) (s + i + 96));
        const __m256i v4 = _mm256_loadu_si256((const __m256i*) (s + i + 128));
        const __m256i v5 = _mm256_loadu_si256((const __m256i*) (s + i + 160));
        const __m256i v6 = _mm256_loadu_si256((const __m256i*) (s + i + 192));
        const __m256i v7 = _mm256_loadu_si256((const __m256i*) (s + i + 224));
        _mm256_stream_si256((__m256i*) (d + i + 0), v0);
        _mm256_stream_si256((__m256i*) (d + i + 32), v1);
        _mm256_stream_si256((__m256i*) (d + i + 64), v2);
        _mm256_stream_si256((__m256i*) (d + i + 96), v3);
        _mm256_stream_si256((__m256i*) (d + i + 128), v4);
        _mm256_stream_si256((__m256i*) (d + i + 160), v5);
        _mm256_stream_si256((__m256i*) (d + i + 192), v6);
        _mm256_stream_si256((__m256i*) (d + i + 224), v7);
    }
    for (; i + 32 <= bytes; i += 32) {
        _mm256_stream_si256((__m256i*) (d + i), _mm256_loadu_si256((const __m256i*) (s + i)));
    }
    _mm_sfence();
    if (i < bytes) std::memcpy(d + i, s + i, bytes - i);
#else
    std::memcpy(dst, src, bytes);
#endif
}

void add_f32_inplace(float* dst, const float* src, size_t n) {
    size_t i = 0;
#if defined(__AVX2__)
    for (; i + 32 <= n; i += 32) {
        _mm256_storeu_ps(dst + i + 0, _mm256_add_ps(_mm256_loadu_ps(dst + i + 0), _mm256_loadu_ps(src + i + 0)));
        _mm256_storeu_ps(dst + i + 8, _mm256_add_ps(_mm256_loadu_ps(dst + i + 8), _mm256_loadu_ps(src + i + 8)));
        _mm256_storeu_ps(dst + i + 16, _mm256_add_ps(_mm256_loadu_ps(dst + i + 16), _mm256_loadu_ps(src + i + 16)));
        _mm256_storeu_ps(dst + i + 24, _mm256_add_ps(_mm256_loadu_ps(dst + i + 24), _mm256_loadu_ps(src + i + 24)));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
#endif
    for (; i < n; ++i) dst[i] += src[i];
}

void f32_to_f16_host(const float* src, uint16_t* dst, size_t n) {
    size_t i = 0;
#if defined(__AVX2__) && defined(__F16C__)
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128((__m128i*) (dst + i), h);
    }
#endif
    for (; i < n; ++i) {
        const float f = src[i];
        uint32_t u;
        std::memcpy(&u, &f, 4);
        const uint32_t sign = (u >> 16) & 0x8000u;
        const int exp = (int) ((u >> 23) & 0xffu) - 127 + 15;
        uint32_t mant = u & 0x7fffffu;
        uint16_t h = 0;
        if (exp <= 0) {
            h = (uint16_t) sign;
        } else if (exp >= 31) {
            h = (uint16_t) (sign | 0x7c00u);
        } else {
            h = (uint16_t) (sign | ((uint32_t) exp << 10) | ((mant + 0x1000u) >> 13));
        }
        dst[i] = h;
    }
}

}  // namespace hy4
