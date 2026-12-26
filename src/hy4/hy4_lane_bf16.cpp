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

// Multi-token Q8_0 rows: decodes weight block (qx, abs(qx), dx) ONCE and reuses across all NT tokens (NT = 4..8).
template <int NT>
void q8_0_rows_avx2_nt(const uint8_t* w, size_t rb, int nb, const uint8_t* const* y, float* const* out, int r0,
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
    for (int r = r0; r < r1; ++r) {
        const uint8_t* wr = w + (size_t) r * rb;
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        for (int ib = 0; ib < nb; ++ib) {
            const uint8_t* qb = wr + (size_t) ib * 34;
            _mm_prefetch((const char*) (qb + 8 * 34), _MM_HINT_T0);
            const float dx = f16_to_f32(rd16(qb));
            const __m256i qx = _mm256_loadu_si256((const __m256i*) (qb + 2));
            const __m256i ax = _mm256_sign_epi8(qx, qx);
            for (int t = 0; t < NT; ++t) {
                const __m256i qy = _mm256_loadu_si256((const __m256i*) (y[t] + (size_t) ib * 34 + 2));
                const __m256i sy = _mm256_sign_epi8(qy, qx);
                const __m256i p16 = _mm256_maddubs_epi16(ax, sy);
                const __m256 pf = _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ones16));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * yd[t][ib]), pf, acc[t]);
            }
        }
        const int orow = r - out_base;
        for (int t = 0; t < NT; ++t) out[t][orow] = hsum256(acc[t]);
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
            q8_0_rows_avx2_nt<8>(w, row_bytes, nb, y + t0, out + t0, r0, r1, out_base);
            t0 += 8;
        } else if (rem == 7) {
            q8_0_rows_avx2_nt<7>(w, row_bytes, nb, y + t0, out + t0, r0, r1, out_base);
            t0 += 7;
        } else if (rem == 6) {
            q8_0_rows_avx2_nt<6>(w, row_bytes, nb, y + t0, out + t0, r0, r1, out_base);
            t0 += 6;
        } else if (rem == 5) {
            q8_0_rows_avx2_nt<5>(w, row_bytes, nb, y + t0, out + t0, r0, r1, out_base);
            t0 += 5;
        } else if (rem == 4) {
            q8_0_rows_avx2_nt<4>(w, row_bytes, nb, y + t0, out + t0, r0, r1, out_base);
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
    if (nt == 1) {
        q8_0_gate_up_avx2_1(gate, up, row_bytes, nb, reinterpret_cast<const uint8_t*>(act[0]), ff[0], r0, r1, limit);
        return;
    }
    const int nr = r1 - r0;
    thread_local std::vector<float> ubuf;
    thread_local std::vector<float*> uo;
    ubuf.resize((size_t) nt * (size_t) nr);
    uo.resize((size_t) nt);
    for (int t = 0; t < nt; ++t) uo[(size_t) t] = ubuf.data() + (size_t) t * (size_t) nr;
    q8_0_rows_dispatch(gate, row_bytes, k, act, nt, ff, r0, r1, 0);
    q8_0_rows_dispatch(up, row_bytes, k, act, nt, uo.data(), r0, r1, r0);
    for (int t = 0; t < nt; ++t) silu_mul_avx2_impl(ff[t] + r0, uo[(size_t) t], nr, limit);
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

}  // namespace hy4
