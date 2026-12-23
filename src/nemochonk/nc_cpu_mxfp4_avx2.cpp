// engine/src/nemochonk/nc_cpu_mxfp4_avx2.cpp - Isolated AVX2+FMA+F16C translation unit for MXFP4 + K-quant CPU experts.
// Compiled ONLY on x86_64 with -mavx2 -mfma -mf16c (/arch:AVX2 on MSVC).
// Zero static initializers, called strictly behind runtime CPUID check (nc_cpu_has_avx2()).
#include "nc_cpu_mxfp4.hpp"
#include "nc_trit_tables.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#endif

namespace strata::nemochonk {

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
namespace {

inline float hsum256_ps_avx2(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline int hsum128_epi32_avx2(__m128i v) noexcept {
    __m128i t = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1)));
}

inline int hsum256_epi32_avx2(__m256i v) noexcept {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    return hsum128_epi32_avx2(s);
}

inline float fp16_u16_to_f32_avx2(uint16_t h) noexcept {
#if defined(__F16C__) || defined(_MSC_VER)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
#else
    return nc_dq::fp16_to_f32(h);
#endif
}

inline uint16_t rd_u16_avx2(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline float e8m0_to_f32_avx2(uint8_t e) noexcept {
    if (e == 0) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Returns [sum_lo16, sum_hi16] exact int32 dot products of 32 unsigned bytes u and 32 signed bytes s
inline void dot_u8s8_halves_avx2(__m256i u, __m256i s, int& lo16, int& hi16) noexcept {
    __m256i p16 = _mm256_maddubs_epi16(u, s);
    __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    lo16 = hsum128_epi32_avx2(_mm256_castsi256_si128(p32));
    hi16 = hsum128_epi32_avx2(_mm256_extracti128_si256(p32, 1));
}

inline int dot_u8s8_sum32_avx2(__m256i u, __m256i s) noexcept {
    __m256i p16 = _mm256_maddubs_epi16(u, s);
    __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    return hsum256_epi32_avx2(p32);
}

// Unpack 32 ternary-part codes {-1,0,1} of one chunk from qs[24] + qh[2] into 32 int8 lanes in weight order.
inline __m256i unpack_trit_chunk_avx2(const uint8_t* qs, const uint8_t* qh, int c) noexcept {
    const uint8_t* w = qs + 4 * c;
    const uint8_t w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    const __m128i src = _mm_setr_epi32((int)kTritTblLo[w0], (int)kTritTblLo[w1],
                                       (int)kTritTblLo[w2], (int)kTritTblLo[w3]);
    const __m128i shuf = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m128i lo16 = _mm_shuffle_epi8(src, shuf);
    const uint32_t g4 = (uint32_t)kTritTblHi[w0] | ((uint32_t)kTritTblHi[w1] << 8) |
                        ((uint32_t)kTritTblHi[w2] << 16) | ((uint32_t)kTritTblHi[w3] << 24);
    const uint8_t x0 = qs[16 + 2 * c], x1 = qs[17 + 2 * c];
    const uint8_t sh = qh[c >> 1];
    const int p = 2 * (c & 1);
    const uint32_t sh_codes = kTritTblLo[sh];
    const uint32_t dp  = (sh_codes >> (8 * p)) & 0xFFu;
    const uint32_t dp1 = (sh_codes >> (8 * (p + 1))) & 0xFFu;
    const uint32_t tail = (uint32_t)kTritTblHi[x0] | ((uint32_t)kTritTblHi[x1] << 8) |
                          (dp << 16) | (dp1 << 24);
    const __m128i hi16 = _mm_setr_epi32((int)g4, (int)kTritTblLo[x0], (int)kTritTblLo[x1], (int)tail);
    return _mm256_set_m128i(hi16, lo16);
}

inline int dot_signed_codes_avx2(__m256i qv, const NcCpuActQ8_1& a) noexcept {
    const __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs));
    return dot_u8s8_sum32_avx2(_mm256_abs_epi8(qv), _mm256_sign_epi8(aq, qv));
}

inline void get_scale_min_k4_avx2(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (uint8_t)((q[j + 4] & 15u) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

}  // namespace
#endif

float nc_mxfp4_dot_f32_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                 const float* x, int K) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m256 total_acc = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const float half_scale = 0.5f * e8m0_to_f32_avx2(e);
        const __m256 vscale = _mm256_set1_ps(half_scale);

        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo_idx = _mm_and_si128(raw, mask_lo);
        const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
        const __m128i lo_q = _mm_shuffle_epi8(lut_2x, lo_idx);
        const __m128i hi_q = _mm_shuffle_epi8(lut_2x, hi_idx);
        const __m128i q0 = _mm_unpacklo_epi8(lo_q, hi_q);
        const __m128i q1 = _mm_unpackhi_epi8(lo_q, hi_q);

        const float* xb = x + (b << 5);
        __m256 blk_acc = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), _mm256_loadu_ps(xb + 0));
        blk_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), _mm256_loadu_ps(xb + 8), blk_acc);
        blk_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), _mm256_loadu_ps(xb + 16), blk_acc);
        blk_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), _mm256_loadu_ps(xb + 24), blk_acc);
        total_acc = _mm256_fmadd_ps(blk_acc, vscale, total_acc);
    }
    return hsum256_ps_avx2(total_acc);
#else
    (void)packed_row; (void)scale_row; (void)x; (void)K;
    return 0.0f;
#endif
}

void nc_mxfp4_gemv_4rows_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                   const uint8_t* scale_base,  size_t scale_stride,
                                   const float* x, int K, float out4[4]) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    const uint8_t* p0 = packed_base, *p1 = p0 + packed_stride, *p2 = p1 + packed_stride, *p3 = p2 + packed_stride;
    const uint8_t* s0 = scale_base,  *s1 = s0 + scale_stride,  *s2 = s1 + scale_stride,  *s3 = s2 + scale_stride;

    for (int b = 0; b < n_blocks; ++b) {
        if (b + 4 < n_blocks) {
            const int p_off = (b + 4) << 4;
            _mm_prefetch(reinterpret_cast<const char*>(p0 + p_off), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + p_off), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + p_off), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + p_off), _MM_HINT_T0);
        }
        const float* xb = x + (b << 5);
        const __m256 x0 = _mm256_loadu_ps(xb + 0),  x1 = _mm256_loadu_ps(xb + 8);
        const __m256 x2 = _mm256_loadu_ps(xb + 16), x3 = _mm256_loadu_ps(xb + 24);
        auto do_row = [&](const uint8_t* pr, uint8_t e, __m256& acc) {
            uint32_t sbits = static_cast<uint32_t>(e) << 23;
            float sc; std::memcpy(&sc, &sbits, sizeof(sc));
            const __m256 vs = _mm256_set1_ps(0.5f * sc);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + (b << 4)));
            const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
            const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
            const __m128i q0 = _mm_unpacklo_epi8(lo, hi), q1 = _mm_unpackhi_epi8(lo, hi);
            __m256 ba = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), x0);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), x1, ba);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), x2, ba);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), x3, ba);
            acc = _mm256_fmadd_ps(ba, vs, acc);
        };
        do_row(p0, s0[b], acc0); do_row(p1, s1[b], acc1);
        do_row(p2, s2[b], acc2); do_row(p3, s3[b], acc3);
    }
    out4[0] = hsum256_ps_avx2(acc0); out4[1] = hsum256_ps_avx2(acc1);
    out4[2] = hsum256_ps_avx2(acc2); out4[3] = hsum256_ps_avx2(acc3);
#else
    (void)packed_base; (void)packed_stride; (void)scale_base; (void)scale_stride; (void)x; (void)K;
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
#endif
}

void nc_mxfp4_row_multi_tok_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                      const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc[8];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const __m256 vs = _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
        const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
        const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
        const __m128i q1 = _mm_unpackhi_epi8(lo, hi);

        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), vs);
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), vs);
        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), vs);
        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), vs);

        const int off = b << 5;
        for (int m = 0; m < cnt; ++m) {
            const float* xb = x_ptrs[m] + off;
            __m256 a = acc[m];
            a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 0),  a);
            a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8),  a);
            a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), a);
            a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), a);
            acc[m] = a;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = hsum256_ps_avx2(acc[m]);
#else
    (void)packed_row; (void)scale_row; (void)x_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

// Fast AVX2 integer-dot MXFP4 x Q8_1 (maddubs_epi16 + madd_epi16).
// Uses |w| in [0..12] (unsigned) and sign(x_q8, w) (exact since x_q8 is clamped to [-127, 127]).
void nc_mxfp4_gemv_4rows_q8_1_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                        const uint8_t* scale_base,  size_t scale_stride,
                                        const NcCpuActQ8_1* act, int K, float out4[4]) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    const uint8_t* p0 = packed_base, *p1 = p0 + packed_stride, *p2 = p1 + packed_stride, *p3 = p2 + packed_stride;
    const uint8_t* s0 = scale_base,  *s1 = s0 + scale_stride,  *s2 = s1 + scale_stride,  *s3 = s2 + scale_stride;

    for (int b = 0; b < n_blocks; ++b) {
        if (b + 4 < n_blocks) {
            const int p_off = (b + 4) << 4;
            _mm_prefetch(reinterpret_cast<const char*>(p0 + p_off), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + p_off), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + p_off), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + p_off), _MM_HINT_T0);
        }
        const float xd = 0.5f * act[b].d;
        if (xd == 0.0f) continue;
        const __m256i xq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act[b].qs));
        auto do_row = [&](const uint8_t* pr, uint8_t e, __m256& acc) {
            if (e == 0) return;
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + (b << 4)));
            const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
            const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
            const __m256i w_sgn = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
            const __m256i w_abs = _mm256_abs_epi8(w_sgn);
            const __m256i x_adj = _mm256_sign_epi8(xq, w_sgn);
            const __m256i p16 = _mm256_maddubs_epi16(w_abs, x_adj);
            const __m256i p32 = _mm256_madd_epi16(p16, ones16);
            const float sc = e8m0_to_f32_avx2(e) * xd;
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(sc), acc);
        };
        do_row(p0, s0[b], acc0); do_row(p1, s1[b], acc1);
        do_row(p2, s2[b], acc2); do_row(p3, s3[b], acc3);
    }
    out4[0] = hsum256_ps_avx2(acc0); out4[1] = hsum256_ps_avx2(acc1);
    out4[2] = hsum256_ps_avx2(acc2); out4[3] = hsum256_ps_avx2(acc3);
#else
    (void)packed_base; (void)packed_stride; (void)scale_base; (void)scale_stride; (void)act; (void)K;
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
#endif
}

void nc_mxfp4_row_multi_tok_q8_1_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                           const NcCpuActQ8_1* const* act_ptrs, int cnt, int K,
                                           float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 acc[8];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        if (b + 4 < n_blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(packed_row + ((b + 4) << 4)), _MM_HINT_T0);
        }
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const float half_sc = 0.5f * e8m0_to_f32_avx2(e);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
        const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
        const __m256i w_sgn = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
        const __m256i w_abs = _mm256_abs_epi8(w_sgn);
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1& ab = act_ptrs[m][b];
            const __m256i xq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab.qs));
            const __m256i p16 = _mm256_maddubs_epi16(w_abs, _mm256_sign_epi8(xq, w_sgn));
            const __m256i p32 = _mm256_madd_epi16(p16, ones16);
            acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(half_sc * ab.d), acc[m]);
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = hsum256_ps_avx2(acc[m]);
#else
    (void)packed_row; (void)scale_row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

// ============================================================================
// Fast AVX2+FMA+F16C K-Quant CPU Activation Quantizer & Multi-Token Row Dots
// ============================================================================

void nc_quant_f32_to_q8_1_avx2_impl(const float* x, NcCpuActQ8_1* out, int K) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 5;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vmax127 = _mm256_set1_ps(127.0f);
    const __m256 vmin127 = _mm256_set1_ps(-127.0f);
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 5);
        __m256 v0 = _mm256_loadu_ps(xb + 0),  v1 = _mm256_loadu_ps(xb + 8);
        __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
        __m256 mx = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v0, absmask), _mm256_and_ps(v1, absmask)),
                                  _mm256_max_ps(_mm256_and_ps(v2, absmask), _mm256_and_ps(v3, absmask)));
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0x4E));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0xB1));
        const float amax = _mm_cvtss_f32(m128);
        if (amax < 1e-30f) {
            out[b].d = 0.0f;
            out[b].s = 0.0f;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[b].qs), _mm256_setzero_si256());
            continue;
        }
        const float d = amax / 127.0f;
        const __m256 vid = _mm256_set1_ps(127.0f / amax);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v0, vid))));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v1, vid))));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v2, vid))));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v3, vid))));
        int sum_q = hsum256_epi32_avx2(_mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
        // Pack 4 x 8 int32 -> 32 int8 in linear lane order
        __m128i p01 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        __m128i p23 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        __m128i p45 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
        __m128i p67 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 0),  _mm_packs_epi16(p01, p23));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 16), _mm_packs_epi16(p45, p67));
        out[b].d = d;
        out[b].s = d * (float)sum_q;
    }
#else
    (void)x; (void)out; (void)K;
#endif
}

void nc_q4k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    float acc[8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 144u;
        const float d = fp16_u16_to_f32_avx2(rd_u16_avx2(p));
        const float dmin = fp16_u16_to_f32_avx2(rd_u16_avx2(p + 2));
        const uint8_t* sc = p + 4;
        const uint8_t* qs = p + 16;

        __m256i wv[8];
        float ds[8], mn[8];
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_avx2(2 * g,     sc, sc0, m0);
            get_scale_min_k4_avx2(2 * g + 1, sc, sc1, m1);
            ds[2 * g]     = d * (float)sc0; mn[2 * g]     = dmin * (float)m0;
            ds[2 * g + 1] = d * (float)sc1; mn[2 * g + 1] = dmin * (float)m1;
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * g));
            wv[2 * g]     = _mm256_and_si256(raw, m4);
            wv[2 * g + 1] = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
        }
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int j = 0; j < 8; ++j) {
                int dot = dot_u8s8_sum32_avx2(wv[j], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[j].qs)));
                s += (ds[j] * a[j].d) * (float)dot - mn[j] * a[j].s;
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q5k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m1 = _mm256_set1_epi8(0x01);
    float acc[8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 176u;
        const float d = fp16_u16_to_f32_avx2(rd_u16_avx2(p));
        const float dmin = fp16_u16_to_f32_avx2(rd_u16_avx2(p + 2));
        const uint8_t* sc = p + 4;
        const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16));
        const uint8_t* qs = p + 48;

        __m256i wv[8];
        float ds[8], mn[8];
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0, m0, sc1, m1v;
            get_scale_min_k4_avx2(2 * g,     sc, sc0, m0);
            get_scale_min_k4_avx2(2 * g + 1, sc, sc1, m1v);
            ds[2 * g]     = d * (float)sc0; mn[2 * g]     = dmin * (float)m0;
            ds[2 * g + 1] = d * (float)sc1; mn[2 * g + 1] = dmin * (float)m1v;
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * g));
            __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2 * g), m1), 4);
            __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2 * g + 1), m1), 4);
            wv[2 * g]     = _mm256_or_si256(_mm256_and_si256(raw, m4), h0);
            wv[2 * g + 1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m4), h1);
        }
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int j = 0; j < 8; ++j) {
                int dot = dot_u8s8_sum32_avx2(wv[j], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[j].qs)));
                s += (ds[j] * a[j].d) * (float)dot - mn[j] * a[j].s;
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q6k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m3 = _mm256_set1_epi8(0x03);
    const __m256i bias = _mm256_set1_epi8(32);
    float acc[8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 210u;
        const float d = fp16_u16_to_f32_avx2(rd_u16_avx2(p + 208));
        const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);

        __m256i qv[8], av[8];
        for (int n = 0; n < 2; ++n) {
            const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64 * n));
            const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64 * n + 32));
            const __m256i qh  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 128 + 32 * n));
            qv[4 * n + 0] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql0, m4),
                _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4)), bias);
            qv[4 * n + 1] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql1, m4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m3), 4)), bias);
            qv[4 * n + 2] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m3), 4)), bias);
            qv[4 * n + 3] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m3), 4)), bias);
        }
        for (int b = 0; b < 8; ++b) av[b] = _mm256_abs_epi8(qv[b]);

        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int b = 0; b < 8; ++b) {
                __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
                int lo16, hi16;
                dot_u8s8_halves_avx2(av[b], _mm256_sign_epi8(aq, qv[b]), lo16, hi16);
                s += (d * a[b].d) * (float)((int)sc[2 * b] * lo16 + (int)sc[2 * b + 1] * hi16);
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q3k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m3 = _mm256_set1_epi8(0x03);
    const __m256i m1 = _mm256_set1_epi8(0x01);
    const __m256i four = _mm256_set1_epi8(4);
    float acc[8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 110u;
        const __m256i hm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        const uint8_t* sc_raw = p + 96;
        const float d = fp16_u16_to_f32_avx2(rd_u16_avx2(p + 108));
        int sc[16];
        for (int t = 0; t < 16; ++t) {
            const int lo4 = (t < 8) ? (sc_raw[t] & 15) : (sc_raw[t - 8] >> 4);
            const int hi2 = (sc_raw[8 + (t & 3)] >> (2 * (t >> 2))) & 3;
            sc[t] = (lo4 | (hi2 << 4)) - 32;
        }
        __m256i qv[8], av[8];
        for (int n = 0; n < 2; ++n) {
            const __m256i qs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32 + 32 * n));
            for (int k = 0; k < 4; ++k) {
                __m256i lo2 = _mm256_and_si256(_mm256_srli_epi16(qs, 2 * k), m3);
                __m256i hb  = _mm256_and_si256(_mm256_srli_epi16(hm, 4 * n + k), m1);
                __m256i sub = _mm256_slli_epi16(_mm256_xor_si256(hb, m1), 2); // 0 if hb==1, 4 if hb==0
                qv[4 * n + k] = _mm256_sub_epi8(lo2, _mm256_and_si256(sub, four));
                av[4 * n + k] = _mm256_abs_epi8(qv[4 * n + k]);
            }
        }
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int b = 0; b < 8; ++b) {
                __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
                int lo16, hi16;
                dot_u8s8_halves_avx2(av[b], _mm256_sign_epi8(aq, qv[b]), lo16, hi16);
                s += (d * a[b].d) * (float)(sc[2 * b] * lo16 + sc[2 * b + 1] * hi16);
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q8_0_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                     int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 5;
    float acc[8] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t)b * 34u;
        const float dw = fp16_u16_to_f32_avx2(rd_u16_avx2(p));
        const __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2));
        const __m256i aw = _mm256_abs_epi8(qw);
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1& a = act_ptrs[m][b];
            __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs));
            int dot = dot_u8s8_sum32_avx2(aw, _mm256_sign_epi8(aq, qw));
            acc[m] += (dw * a.d) * (float)dot;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_t3_2_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                     int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nblk = K >> 9;
    float acc[8] = {};
    for (int i = 0; i < nblk; ++i) {
        const uint8_t* p = row + (size_t)i * 108u;
        for (int s = 0; s < 4; ++s) {
            const float d = nc_t3_2_grid[p[s]];
            const uint8_t* qh = p + 4 + 2 * s;
            const uint8_t* qs = p + 12 + 24 * s;
            __m256i qv[4];
            for (int c = 0; c < 4; ++c) qv[c] = unpack_trit_chunk_avx2(qs, qh, c);
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + i * 16 + s * 4;
                float sub = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    sub += (float)dot_signed_codes_avx2(qv[c], a[c]) * a[c].d;
                }
                acc[m] += d * sub;
            }
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_u9_2_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                     int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nblk = K >> 8;
    float acc[8] = {};
    for (int i = 0; i < nblk; ++i) {
        const uint8_t* p = row + (size_t)i * 106u;
        for (int s = 0; s < 2; ++s) {
            const float d = nc_t3_2_grid[p[s]];
            const uint8_t* sub = p + 2 + 52 * s;
            const uint8_t* qha = sub + 0;
            const uint8_t* qsa = sub + 2;
            const uint8_t* qsb = sub + 26;
            const uint8_t* qhb = sub + 50;
            __m256i qv[4];
            for (int c = 0; c < 4; ++c) {
                const __m256i ta = unpack_trit_chunk_avx2(qsa, qha, c);
                const __m256i tb = unpack_trit_chunk_avx2(qsb, qhb, c);
                qv[c] = _mm256_add_epi8(_mm256_add_epi8(ta, _mm256_add_epi8(ta, ta)), tb);
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + i * 8 + s * 4;
                float sub = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    sub += (float)dot_signed_codes_avx2(qv[c], a[c]) * a[c].d;
                }
                acc[m] += d * sub;
            }
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_clamped_relu2_vec_avx2_impl(float* y, int n, float clamp_scale) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const __m256 v_zero   = _mm256_setzero_ps();
    const __m256 v_one    = _mm256_set1_ps(1.0f);
    const __m256 v_inv_c  = _mm256_set1_ps(clamp_scale > 0.0f ? (1.0f / clamp_scale) : 0.0f);
    const __m256 v_clamp  = _mm256_set1_ps(clamp_scale);
    const __m256 v_u_max  = _mm256_set1_ps(9.0f);
    const __m256 v_u_sm   = _mm256_set1_ps(0.0625f);
    const __m256 v_m2     = _mm256_set1_ps(-2.0f);
    const __m256 v_log2e  = _mm256_set1_ps(1.4426950408889634f);
    const __m256 v_ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 v_ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 v_c5     = _mm256_set1_ps(8.33333333e-3f);
    const __m256 v_c4     = _mm256_set1_ps(4.16666667e-2f);
    const __m256 v_c3     = _mm256_set1_ps(1.66666667e-1f);
    const __m256 v_c2     = _mm256_set1_ps(0.5f);
    const __m256 v_t3     = _mm256_set1_ps(-0.3333333333f);
    const __m256 v_t5     = _mm256_set1_ps(0.1333333333f);
    const __m256i v_127   = _mm256_set1_epi32(127);
    const __m256i v_1     = _mm256_set1_epi32(1);
    const __m256i v_7fff  = _mm256_set1_epi32(0x7FFF);
    const __m256i v_hi16  = _mm256_set1_epi32((int)0xFFFF0000u);
    auto bf16_round8 = [&](__m256 x) -> __m256 {
        __m256i u = _mm256_castps_si256(x);
        __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), v_1);
        u = _mm256_add_epi32(u, _mm256_add_epi32(v_7fff, lsb));
        return _mm256_castsi256_ps(_mm256_and_si256(u, v_hi16));
    };
    auto bf16_round1 = [](float x) -> float {
        uint32_t u; std::memcpy(&u, &x, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        u &= 0xFFFF0000u;
        std::memcpy(&x, &u, 4);
        return x;
    };

    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v   = _mm256_loadu_ps(y + i);
        const __m256 pos = _mm256_cmp_ps(v, v_zero, _CMP_GT_OQ);
        if (_mm256_testz_ps(pos, pos)) {
            _mm256_storeu_ps(y + i, v_zero);
            continue;
        }
        const __m256 u    = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v, v_inv_c), v_zero), v_u_max);
        const __m256 z    = _mm256_mul_ps(u, v_m2);
        const __m256 nf   = _mm256_round_ps(_mm256_mul_ps(z, v_log2e),
                                            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r          = _mm256_fnmadd_ps(nf, v_ln2_hi, z);
        r                 = _mm256_fnmadd_ps(nf, v_ln2_lo, r);
        __m256 p          = _mm256_fmadd_ps(v_c5, r, v_c4);
        p                 = _mm256_fmadd_ps(p, r, v_c3);
        p                 = _mm256_fmadd_ps(p, r, v_c2);
        p                 = _mm256_fmadd_ps(p, r, v_one);
        p                 = _mm256_fmadd_ps(p, r, v_one);
        const __m256i ni  = _mm256_cvtps_epi32(nf);
        const __m256 pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, v_127), 23));
        const __m256 e    = _mm256_mul_ps(p, pow2);
        const __m256 th_e = _mm256_div_ps(_mm256_sub_ps(v_one, e), _mm256_add_ps(v_one, e));

        const __m256 u2   = _mm256_mul_ps(u, u);
        const __m256 th_s = _mm256_mul_ps(u, _mm256_fmadd_ps(u2, _mm256_fmadd_ps(u2, v_t5, v_t3), v_one));
        const __m256 sm   = _mm256_cmp_ps(u, v_u_sm, _CMP_LT_OQ);
        const __m256 th   = _mm256_blendv_ps(th_e, th_s, sm);
        const __m256 t    = bf16_round8(_mm256_mul_ps(v_clamp, th));
        const __m256 sq   = bf16_round8(_mm256_mul_ps(t, t));
        const __m256 out  = _mm256_and_ps(sq, pos);
        _mm256_storeu_ps(y + i, out);
    }
    for (; i < n; ++i) {
        float x = y[i];
        if (x <= 0.0f) {
            y[i] = 0.0f;
        } else {
            float c = bf16_round1(clamp_scale * std::tanh(x / clamp_scale));
            y[i] = c > 0.0f ? bf16_round1(c * c) : 0.0f;
        }
    }
#else
    for (int i = 0; i < n; ++i) {
        float x = y[i];
        if (x <= 0.0f) {
            y[i] = 0.0f;
        } else {
            uint32_t u;
            float c = clamp_scale * std::tanh(x / clamp_scale);
            std::memcpy(&u, &c, 4); u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u; std::memcpy(&c, &u, 4);
            if (c > 0.0f) {
                float c2 = c * c;
                std::memcpy(&u, &c2, 4); u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u; std::memcpy(&c2, &u, 4);
                y[i] = c2;
            } else {
                y[i] = 0.0f;
            }
        }
    }
#endif
}

}  // namespace strata::nemochonk
