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

// Unpack 64 two-bit unsigned codes (16 packed bytes) into two 32-code byte vectors.
inline void unpack_2bit_2chunks_avx2(const uint8_t* p, __m256i& c0, __m256i& c1) noexcept {
    __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    __m128i sh = _mm_srli_si128(s0, 8);
    __m256i v = _mm256_set_m128i(sh, s0);
    const __m256i m0F = _mm256_set1_epi8(0x0F);
    __m256i lo = _mm256_and_si256(v, m0F);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
    const __m256i tblA = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3));
    const __m256i tblB = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3));
    __m256i a_lo = _mm256_shuffle_epi8(tblA, lo);
    __m256i b_lo = _mm256_shuffle_epi8(tblB, lo);
    __m256i a_hi = _mm256_shuffle_epi8(tblA, hi);
    __m256i b_hi = _mm256_shuffle_epi8(tblB, hi);
    __m256i lo1 = _mm256_unpacklo_epi8(a_lo, b_lo);
    __m256i hi1 = _mm256_unpacklo_epi8(a_hi, b_hi);
    __m256i out_lo = _mm256_unpacklo_epi16(lo1, hi1);
    __m256i out_hi = _mm256_unpackhi_epi16(lo1, hi1);
    c0 = _mm256_permute2x128_si256(out_lo, out_hi, 0x20);
    c1 = _mm256_permute2x128_si256(out_lo, out_hi, 0x31);
}

// Unpack 64 four-bit unsigned codes (32 packed bytes) into two 32-code byte vectors.
inline void unpack_4bit_2chunks_avx2(const uint8_t* p, __m256i& c0, __m256i& c1) noexcept {
    __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
    __m256i v = _mm256_set_m128i(s1, s0);
    const __m256i m0F = _mm256_set1_epi8(0x0F);
    __m256i lo = _mm256_and_si256(v, m0F);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
    __m256i out_lo = _mm256_unpacklo_epi8(lo, hi);
    __m256i out_hi = _mm256_unpackhi_epi8(lo, hi);
    c0 = _mm256_permute2x128_si256(out_lo, out_hi, 0x20);
    c1 = _mm256_permute2x128_si256(out_lo, out_hi, 0x31);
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

void nc_mxfp4_gemv_2rows_2tok_f32_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                            const uint8_t* scale_base,  size_t scale_stride,
                                            const float* x0, const float* x1, int K,
                                            float out0[2], float out1[2]) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
    const uint8_t* p0 = packed_base;
    const uint8_t* p1 = packed_base + packed_stride;
    const uint8_t* s0 = scale_base;
    const uint8_t* s1 = scale_base + scale_stride;

    for (int b = 0; b < n_blocks; ++b) {
        if (b + 4 < n_blocks) {
            const int p_off = (b + 4) << 4;
            _mm_prefetch(reinterpret_cast<const char*>(p0 + p_off), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + p_off), _MM_HINT_T0);
        }
        const int xoff = b << 5;
        const float* xb0 = x0 + xoff;
        const float* xb1 = x1 + xoff;
        auto do_row = [&](const uint8_t* pr, uint8_t e, __m256& acc0, __m256& acc1) {
            uint32_t sbits = static_cast<uint32_t>(e) << 23;
            float sc; std::memcpy(&sc, &sbits, sizeof(sc));
            const __m256 vs = _mm256_set1_ps(0.5f * sc);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + (b << 4)));
            const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
            const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
            const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
            const __m128i q1 = _mm_unpackhi_epi8(lo, hi);
            const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
            const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
            const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
            const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));

            __m256 ba0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xb0 + 0));
            ba0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb0 + 8),  ba0);
            ba0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb0 + 16), ba0);
            ba0 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb0 + 24), ba0);
            acc0 = _mm256_fmadd_ps(ba0, vs, acc0);

            __m256 ba1 = _mm256_mul_ps(w0, _mm256_loadu_ps(xb1 + 0));
            ba1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb1 + 8),  ba1);
            ba1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb1 + 16), ba1);
            ba1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb1 + 24), ba1);
            acc1 = _mm256_fmadd_ps(ba1, vs, acc1);
        };
        do_row(p0, s0[b], a00, a01);
        do_row(p1, s1[b], a10, a11);
    }
    out0[0] = hsum256_ps_avx2(a00); out0[1] = hsum256_ps_avx2(a10);
    out1[0] = hsum256_ps_avx2(a01); out1[1] = hsum256_ps_avx2(a11);
#else
    (void)packed_base; (void)packed_stride; (void)scale_base; (void)scale_stride;
    (void)x0; (void)x1; (void)K;
    out0[0] = out0[1] = out1[0] = out1[1] = 0.0f;
#endif
}

void nc_mxfp4_gemv_2rows_3tok_f32_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                            const uint8_t* scale_base,  size_t scale_stride,
                                            const float* x0, const float* x1, const float* x2, int K,
                                            float out0[2], float out1[2], float out2[2]) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps();
    const uint8_t* p0 = packed_base;
    const uint8_t* p1 = packed_base + packed_stride;
    const uint8_t* s0 = scale_base;
    const uint8_t* s1 = scale_base + scale_stride;

    for (int b = 0; b < n_blocks; ++b) {
        if (b + 4 < n_blocks) {
            const int p_off = (b + 4) << 4;
            _mm_prefetch(reinterpret_cast<const char*>(p0 + p_off), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + p_off), _MM_HINT_T0);
        }
        const int xoff = b << 5;
        const float* xb0 = x0 + xoff;
        const float* xb1 = x1 + xoff;
        const float* xb2 = x2 + xoff;
        auto do_row = [&](const uint8_t* pr, uint8_t e, __m256& acc0, __m256& acc1, __m256& acc2) {
            uint32_t sbits = static_cast<uint32_t>(e) << 23;
            float sc; std::memcpy(&sc, &sbits, sizeof(sc));
            const __m256 vs = _mm256_set1_ps(0.5f * sc);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + (b << 4)));
            const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
            const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
            const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
            const __m128i q1 = _mm_unpackhi_epi8(lo, hi);
            const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
            const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
            const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
            const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));

            __m256 ba = _mm256_mul_ps(w0, _mm256_loadu_ps(xb0 + 0));
            ba = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb0 + 8),  ba);
            ba = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb0 + 16), ba);
            ba = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb0 + 24), ba);
            acc0 = _mm256_fmadd_ps(ba, vs, acc0);

            ba = _mm256_mul_ps(w0, _mm256_loadu_ps(xb1 + 0));
            ba = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb1 + 8),  ba);
            ba = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb1 + 16), ba);
            ba = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb1 + 24), ba);
            acc1 = _mm256_fmadd_ps(ba, vs, acc1);

            ba = _mm256_mul_ps(w0, _mm256_loadu_ps(xb2 + 0));
            ba = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb2 + 8),  ba);
            ba = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb2 + 16), ba);
            ba = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb2 + 24), ba);
            acc2 = _mm256_fmadd_ps(ba, vs, acc2);
        };
        do_row(p0, s0[b], a00, a01, a02);
        do_row(p1, s1[b], a10, a11, a12);
    }
    out0[0] = hsum256_ps_avx2(a00); out0[1] = hsum256_ps_avx2(a10);
    out1[0] = hsum256_ps_avx2(a01); out1[1] = hsum256_ps_avx2(a11);
    out2[0] = hsum256_ps_avx2(a02); out2[1] = hsum256_ps_avx2(a12);
#else
    (void)packed_base; (void)packed_stride; (void)scale_base; (void)scale_stride;
    (void)x0; (void)x1; (void)x2; (void)K;
    out0[0] = out0[1] = out1[0] = out1[1] = out2[0] = out2[1] = 0.0f;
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

    __m256 acc[NC_CPU_MAX_GROUP_TOKS];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        if (b + 4 < n_blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(packed_row + ((b + 4) << 4)), _MM_HINT_T0);
        }
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const __m256 vs = _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
        const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
        const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
        const __m128i q1 = _mm_unpackhi_epi8(lo, hi);

        const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
        const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
        const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
        const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));

        const int off = b << 5;
        for (int m = 0; m < cnt; ++m) {
            const float* xb = x_ptrs[m] + off;
            __m256 ba = _mm256_mul_ps(w0, _mm256_loadu_ps(xb + 0));
            ba = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8),  ba);
            ba = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), ba);
            ba = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), ba);
            acc[m] = _mm256_fmadd_ps(ba, vs, acc[m]);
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

    __m256 acc[NC_CPU_MAX_GROUP_TOKS];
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

void nc_quant_f32_to_q8_1_blk128_avx2_impl(const float* x, NcCpuActQ8_1* out, int K, bool total_bias) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int ng = K >> 7;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vmax127 = _mm256_set1_ps(127.0f);
    const __m256 vmin127 = _mm256_set1_ps(-127.0f);
    for (int g = 0; g < ng; ++g) {
        const float* xg = x + (g << 7);
        const int b0 = g << 2;
        __m256 mx = _mm256_setzero_ps();
        for (int j = 0; j < 16; ++j) {
            __m256 v = _mm256_loadu_ps(xg + (j << 3));
            mx = _mm256_max_ps(mx, _mm256_and_ps(v, absmask));
        }
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0x4E));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0xB1));
        const float amax = _mm_cvtss_f32(m128);
        if (amax < 1e-30f) {
            for (int j = 0; j < 4; ++j) {
                out[b0 + j].d = 0.0f;
                out[b0 + j].s = 0.0f;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[b0 + j].qs), _mm256_setzero_si256());
            }
            continue;
        }
        const float d = amax / 127.0f;
        const __m256 vid = _mm256_set1_ps(127.0f / amax);
        int total_sum_q = 0;
        for (int j = 0; j < 4; ++j) {
            const float* xb = xg + (j << 5);
            __m256 v0 = _mm256_loadu_ps(xb + 0),  v1 = _mm256_loadu_ps(xb + 8);
            __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
            __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v0, vid))));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v1, vid))));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v2, vid))));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v3, vid))));
            int sum_q = hsum256_epi32_avx2(_mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
            __m128i p01 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            __m128i p23 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            __m128i p45 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
            __m128i p67 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b0 + j].qs + 0),  _mm_packs_epi16(p01, p23));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b0 + j].qs + 16), _mm_packs_epi16(p45, p67));
            out[b0 + j].d = d;
            if (total_bias) {
                out[b0 + j].s = 0.0f;
                total_sum_q += sum_q;
            } else {
                out[b0 + j].s = d * (float)sum_q;
            }
        }
        if (total_bias) out[b0].s = d * (float)total_sum_q;
    }
#else
    (void)x; (void)out; (void)K; (void)total_bias;
#endif
}

void nc_q4k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    float acc[NC_CPU_MAX_GROUP_TOKS] = {};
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
    float acc[NC_CPU_MAX_GROUP_TOKS] = {};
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
    float acc[NC_CPU_MAX_GROUP_TOKS] = {};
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
    float acc[NC_CPU_MAX_GROUP_TOKS] = {};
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
    float acc[NC_CPU_MAX_GROUP_TOKS] = {};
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
    float acc[NC_CPU_MAX_GROUP_TOKS] = {};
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
    float acc[NC_CPU_MAX_GROUP_TOKS] = {};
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

// Pre-decoded TernaryNet expert formats (T3_2_D: 16B fp32 scales + 128B 2-bit codes per 512w;
// U9_2_D: 8B fp32 scales + 128B 4-bit codes per 256w). Activations use a shared Q8 quant scale per
// 128 weights so 4 chunk maddubs results pack into int16 lanes and one float FMA covers 128 weights.
template <int CNT>
inline void t3_2d_row_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs, int K, float* out_m, bool total_bias) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 9;
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 fsum[CNT];
    float bias[CNT];
    #pragma unroll
    for (int m = 0; m < CNT; ++m) { fsum[m] = _mm256_setzero_ps(); bias[m] = 0.0f; }
    for (int i = 0; i < nb; ++i) {
        const uint8_t* p = row + (size_t)i * 144u;
        float sc[4];
        std::memcpy(sc, p, 16);
        const uint8_t* codes = p + 16;
        for (int s = 0; s < 4; ++s) {
            __m256i qv[4];
            const uint8_t* q = codes + 32 * s;
            unpack_2bit_2chunks_avx2(q, qv[0], qv[1]);
            unpack_2bit_2chunks_avx2(q + 16, qv[2], qv[3]);
            const float ds = sc[s];
            #pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + i * 16 + s * 4;
                __m256i aq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[0].qs));
                __m256i aq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[1].qs));
                __m256i aq2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[2].qs));
                __m256i aq3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[3].qs));
                __m256i p16 = _mm256_maddubs_epi16(qv[0], aq0);
                p16 = _mm256_add_epi16(p16, _mm256_maddubs_epi16(qv[1], aq1));
                p16 = _mm256_add_epi16(p16, _mm256_maddubs_epi16(qv[2], aq2));
                p16 = _mm256_add_epi16(p16, _mm256_maddubs_epi16(qv[3], aq3));
                __m256i p32 = _mm256_madd_epi16(p16, ones16);
                fsum[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32),
                                          _mm256_set1_ps(ds * a[0].d), fsum[m]);
                const float ss = total_bias ? a[0].s : ((a[0].s + a[1].s) + (a[2].s + a[3].s));
                bias[m] += ds * ss;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < CNT; ++m) out_m[m] = hsum256_ps_avx2(fsum[m]) - bias[m];
#else
    (void)row; (void)act_ptrs; (void)K; (void)total_bias;
    #pragma unroll
    for (int m = 0; m < CNT; ++m) out_m[m] = 0.0f;
#endif
}

template <int CNT>
inline void u9_2d_row_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs, int K, float* out_m, bool total_bias) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 8;
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 fsum[CNT];
    float bias[CNT];
    #pragma unroll
    for (int m = 0; m < CNT; ++m) { fsum[m] = _mm256_setzero_ps(); bias[m] = 0.0f; }
    for (int i = 0; i < nb; ++i) {
        const uint8_t* p = row + (size_t)i * 136u;
        float sc[2];
        std::memcpy(sc, p, 8);
        const uint8_t* codes = p + 8;
        for (int s = 0; s < 2; ++s) {
            __m256i qv[4];
            const uint8_t* q = codes + 64 * s;
            unpack_4bit_2chunks_avx2(q, qv[0], qv[1]);
            unpack_4bit_2chunks_avx2(q + 32, qv[2], qv[3]);
            const float ds = sc[s];
            #pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + i * 8 + s * 4;
                __m256i aq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[0].qs));
                __m256i aq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[1].qs));
                __m256i aq2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[2].qs));
                __m256i aq3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[3].qs));
                __m256i p16 = _mm256_maddubs_epi16(qv[0], aq0);
                p16 = _mm256_add_epi16(p16, _mm256_maddubs_epi16(qv[1], aq1));
                p16 = _mm256_add_epi16(p16, _mm256_maddubs_epi16(qv[2], aq2));
                p16 = _mm256_add_epi16(p16, _mm256_maddubs_epi16(qv[3], aq3));
                __m256i p32 = _mm256_madd_epi16(p16, ones16);
                fsum[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32),
                                          _mm256_set1_ps(ds * a[0].d), fsum[m]);
                const float ss = total_bias ? a[0].s : ((a[0].s + a[1].s) + (a[2].s + a[3].s));
                bias[m] += ds * 4.0f * ss;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < CNT; ++m) out_m[m] = hsum256_ps_avx2(fsum[m]) - bias[m];
#else
    (void)row; (void)act_ptrs; (void)K; (void)total_bias;
    #pragma unroll
    for (int m = 0; m < CNT; ++m) out_m[m] = 0.0f;
#endif
}

void nc_t3_2d_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                      int cnt, int K, float* out_m, bool total_bias) noexcept {
    switch (cnt) {
        case 1: t3_2d_row_impl<1>(row, act_ptrs, K, out_m, total_bias); return;
        case 2: t3_2d_row_impl<2>(row, act_ptrs, K, out_m, total_bias); return;
        case 3: t3_2d_row_impl<3>(row, act_ptrs, K, out_m, total_bias); return;
        case 4: t3_2d_row_impl<4>(row, act_ptrs, K, out_m, total_bias); return;
        case 5: t3_2d_row_impl<5>(row, act_ptrs, K, out_m, total_bias); return;
        case 6: t3_2d_row_impl<6>(row, act_ptrs, K, out_m, total_bias); return;
        case 7: t3_2d_row_impl<7>(row, act_ptrs, K, out_m, total_bias); return;
        case 8: t3_2d_row_impl<8>(row, act_ptrs, K, out_m, total_bias); return;
        case 9: t3_2d_row_impl<9>(row, act_ptrs, K, out_m, total_bias); return;
        case 10: t3_2d_row_impl<10>(row, act_ptrs, K, out_m, total_bias); return;
        case 11: t3_2d_row_impl<11>(row, act_ptrs, K, out_m, total_bias); return;
        case 12: t3_2d_row_impl<12>(row, act_ptrs, K, out_m, total_bias); return;
        case 13: t3_2d_row_impl<13>(row, act_ptrs, K, out_m, total_bias); return;
        case 14: t3_2d_row_impl<14>(row, act_ptrs, K, out_m, total_bias); return;
        case 15: t3_2d_row_impl<15>(row, act_ptrs, K, out_m, total_bias); return;
        case 16: t3_2d_row_impl<16>(row, act_ptrs, K, out_m, total_bias); return;
        default:
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* p1[1] = { act_ptrs[m] };
                float v = 0.0f;
                t3_2d_row_impl<1>(row, p1, K, &v, total_bias);
                out_m[m] = v;
            }
            return;
    }
}

void nc_u9_2d_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                      int cnt, int K, float* out_m, bool total_bias) noexcept {
    switch (cnt) {
        case 1: u9_2d_row_impl<1>(row, act_ptrs, K, out_m, total_bias); return;
        case 2: u9_2d_row_impl<2>(row, act_ptrs, K, out_m, total_bias); return;
        case 3: u9_2d_row_impl<3>(row, act_ptrs, K, out_m, total_bias); return;
        case 4: u9_2d_row_impl<4>(row, act_ptrs, K, out_m, total_bias); return;
        case 5: u9_2d_row_impl<5>(row, act_ptrs, K, out_m, total_bias); return;
        case 6: u9_2d_row_impl<6>(row, act_ptrs, K, out_m, total_bias); return;
        case 7: u9_2d_row_impl<7>(row, act_ptrs, K, out_m, total_bias); return;
        case 8: u9_2d_row_impl<8>(row, act_ptrs, K, out_m, total_bias); return;
        case 9: u9_2d_row_impl<9>(row, act_ptrs, K, out_m, total_bias); return;
        case 10: u9_2d_row_impl<10>(row, act_ptrs, K, out_m, total_bias); return;
        case 11: u9_2d_row_impl<11>(row, act_ptrs, K, out_m, total_bias); return;
        case 12: u9_2d_row_impl<12>(row, act_ptrs, K, out_m, total_bias); return;
        case 13: u9_2d_row_impl<13>(row, act_ptrs, K, out_m, total_bias); return;
        case 14: u9_2d_row_impl<14>(row, act_ptrs, K, out_m, total_bias); return;
        case 15: u9_2d_row_impl<15>(row, act_ptrs, K, out_m, total_bias); return;
        case 16: u9_2d_row_impl<16>(row, act_ptrs, K, out_m, total_bias); return;
        default:
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* p1[1] = { act_ptrs[m] };
                float v = 0.0f;
                u9_2d_row_impl<1>(row, p1, K, &v, total_bias);
                out_m[m] = v;
            }
            return;
    }
}

// ============================================================================
// Zero-Shuffle De-Interleaved AVX2 Kernels for T3_2_D (stride-4) & U9_2_D (stride-2)
// Eliminates all Port-5 shuffle/unpack bottlenecks: 1 load + 3 shifts + 4 ANDs per 128w!
// ============================================================================
void nc_quant_f32_to_deint128_s4_avx2_impl(const float* x, NcCpuActDeint128* out, int K) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int ng = K >> 7;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vmax127 = _mm256_set1_ps(127.0f);
    const __m256 vmin127 = _mm256_set1_ps(-127.0f);
    const __m256i sh4 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
    for (int g = 0; g < ng; ++g) {
        const float* xg = x + (g << 7);
        __m256 mx0 = _mm256_setzero_ps(), mx1 = _mm256_setzero_ps();
        for (int j = 0; j < 16; j += 2) {
            mx0 = _mm256_max_ps(mx0, _mm256_and_ps(_mm256_loadu_ps(xg + (j << 3)), absmask));
            mx1 = _mm256_max_ps(mx1, _mm256_and_ps(_mm256_loadu_ps(xg + ((j + 1) << 3)), absmask));
        }
        __m256 mx = _mm256_max_ps(mx0, mx1);
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0x4E));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0xB1));
        const float amax = _mm_cvtss_f32(m128);
        if (amax < 1e-30f) {
            out[g].d = 0.0f;
            out[g].s = 0.0f;
            const __m256i z = _mm256_setzero_si256();
            _mm256_store_si256(reinterpret_cast<__m256i*>(out[g].qs + 0),  z);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out[g].qs + 32), z);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out[g].qs + 64), z);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out[g].qs + 96), z);
            continue;
        }
        const float d = amax / 127.0f;
        const __m256 vid = _mm256_set1_ps(127.0f / amax);
        __m256i q[4];
        __m256i sum_v = _mm256_setzero_si256();
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float* xb = xg + (j << 5);
            __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(_mm256_loadu_ps(xb + 0),  vid))));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(_mm256_loadu_ps(xb + 8),  vid))));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(_mm256_loadu_ps(xb + 16), vid))));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(_mm256_loadu_ps(xb + 24), vid))));
            sum_v = _mm256_add_epi32(sum_v, _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
            __m128i p01 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            __m128i p23 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            __m128i p45 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
            __m128i p67 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
            q[j] = _mm256_set_m128i(_mm_packs_epi16(p45, p67), _mm_packs_epi16(p01, p23));
        }
        const __m256i s0 = _mm256_shuffle_epi8(q[0], sh4);
        const __m256i s1 = _mm256_shuffle_epi8(q[1], sh4);
        const __m256i s2 = _mm256_shuffle_epi8(q[2], sh4);
        const __m256i s3 = _mm256_shuffle_epi8(q[3], sh4);
        const __m256i a0 = _mm256_permute2x128_si256(s0, s2, 0x20);
        const __m256i a1 = _mm256_permute2x128_si256(s0, s2, 0x31);
        const __m256i a2 = _mm256_permute2x128_si256(s1, s3, 0x20);
        const __m256i a3 = _mm256_permute2x128_si256(s1, s3, 0x31);
        const __m256i t0 = _mm256_unpacklo_epi32(a0, a1);
        const __m256i t1 = _mm256_unpackhi_epi32(a0, a1);
        const __m256i t2 = _mm256_unpacklo_epi32(a2, a3);
        const __m256i t3 = _mm256_unpackhi_epi32(a2, a3);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out[g].qs + 0),  _mm256_unpacklo_epi64(t0, t2));
        _mm256_store_si256(reinterpret_cast<__m256i*>(out[g].qs + 32), _mm256_unpackhi_epi64(t0, t2));
        _mm256_store_si256(reinterpret_cast<__m256i*>(out[g].qs + 64), _mm256_unpacklo_epi64(t1, t3));
        _mm256_store_si256(reinterpret_cast<__m256i*>(out[g].qs + 96), _mm256_unpackhi_epi64(t1, t3));
        out[g].d = d;
        out[g].s = d * (float)hsum256_epi32_avx2(sum_v);
    }
#else
    (void)x; (void)out; (void)K;
#endif
}

void nc_quant_f32_to_deint128_s2_avx2_impl(const float* x, NcCpuActDeint128* out, int K) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int ng = K >> 7;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vmax127 = _mm256_set1_ps(127.0f);
    const __m256 vmin127 = _mm256_set1_ps(-127.0f);
    const __m256i sh2 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15));
    for (int g = 0; g < ng; ++g) {
        const float* xg = x + (g << 7);
        __m256 mx0 = _mm256_setzero_ps(), mx1 = _mm256_setzero_ps();
        for (int j = 0; j < 16; j += 2) {
            mx0 = _mm256_max_ps(mx0, _mm256_and_ps(_mm256_loadu_ps(xg + (j << 3)), absmask));
            mx1 = _mm256_max_ps(mx1, _mm256_and_ps(_mm256_loadu_ps(xg + ((j + 1) << 3)), absmask));
        }
        __m256 mx = _mm256_max_ps(mx0, mx1);
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0x4E));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0xB1));
        const float amax = _mm_cvtss_f32(m128);
        if (amax < 1e-30f) {
            out[g].d = 0.0f;
            out[g].s = 0.0f;
            const __m256i z = _mm256_setzero_si256();
            _mm256_store_si256(reinterpret_cast<__m256i*>(out[g].qs + 0),  z);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out[g].qs + 32), z);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out[g].qs + 64), z);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out[g].qs + 96), z);
            continue;
        }
        const float d = amax / 127.0f;
        const __m256 vid = _mm256_set1_ps(127.0f / amax);
        __m256i q[4];
        __m256i sum_v = _mm256_setzero_si256();
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float* xb = xg + (j << 5);
            __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(_mm256_loadu_ps(xb + 0),  vid))));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(_mm256_loadu_ps(xb + 8),  vid))));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(_mm256_loadu_ps(xb + 16), vid))));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(_mm256_loadu_ps(xb + 24), vid))));
            sum_v = _mm256_add_epi32(sum_v, _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
            __m128i p01 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            __m128i p23 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            __m128i p45 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
            __m128i p67 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
            q[j] = _mm256_set_m128i(_mm_packs_epi16(p45, p67), _mm_packs_epi16(p01, p23));
        }
        auto deint2_pair = [&](__m256i qa, __m256i qb, int8_t* dst) {
            const __m256i sa = _mm256_shuffle_epi8(qa, sh2);
            const __m256i sb = _mm256_shuffle_epi8(qb, sh2);
            const __m256i p0 = _mm256_permute2x128_si256(sa, sb, 0x20);
            const __m256i p1 = _mm256_permute2x128_si256(sa, sb, 0x31);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 0),  _mm256_unpacklo_epi64(p0, p1));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 32), _mm256_unpackhi_epi64(p0, p1));
        };
        deint2_pair(q[0], q[1], out[g].qs + 0);
        deint2_pair(q[2], q[3], out[g].qs + 64);
        out[g].d = d;
        out[g].s = d * (float)hsum256_epi32_avx2(sum_v);
    }
#else
    (void)x; (void)out; (void)K;
#endif
}

void nc_t3_2d_gemv_4rows_deint_avx2_impl(const uint8_t* base, size_t row_stride,
                                         const NcCpuActDeint128* act, int K, float out4[4]) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 9;
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const uint8_t* r0 = base;
    const uint8_t* r1 = r0 + row_stride;
    const uint8_t* r2 = r1 + row_stride;
    const uint8_t* r3 = r2 + row_stride;
    __m256 f0 = _mm256_setzero_ps(), f1 = _mm256_setzero_ps();
    __m256 f2 = _mm256_setzero_ps(), f3 = _mm256_setzero_ps();
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const size_t off = (size_t)i * 144u;
        if (i + 2 < nb) {
            const size_t pf = off + 288u;
            _mm_prefetch(reinterpret_cast<const char*>(r0 + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r1 + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r2 + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r3 + pf), _MM_HINT_T0);
        }
        const uint8_t* p0 = r0 + off;
        const uint8_t* p1 = r1 + off;
        const uint8_t* p2 = r2 + off;
        const uint8_t* p3 = r3 + off;
        float sc0[4], sc1[4], sc2[4], sc3[4];
        std::memcpy(sc0, p0, 16);
        std::memcpy(sc1, p1, 16);
        std::memcpy(sc2, p2, 16);
        std::memcpy(sc3, p3, 16);
        for (int s = 0; s < 4; ++s) {
            const NcCpuActDeint128& ab = act[i * 4 + s];
            const __m256i ax0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + 0));
            const __m256i ax1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + 32));
            const __m256i ax2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + 64));
            const __m256i ax3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + 96));
            const float ad = ab.d;
            const float as = ab.s;
            const size_t coff = 16u + (size_t)s * 32u;
            auto do_row = [&](const uint8_t* pr, float ds, __m256& fsum, float& bias) {
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pr + coff));
                __m256i p16 = _mm256_maddubs_epi16(_mm256_and_si256(raw, m03), ax0);
                p16 = _mm256_add_epi16(p16, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw, 2), m03), ax1));
                p16 = _mm256_add_epi16(p16, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m03), ax2));
                p16 = _mm256_add_epi16(p16, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw, 6), m03), ax3));
                const __m256i p32 = _mm256_madd_epi16(p16, ones16);
                fsum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(ds * ad), fsum);
                bias += ds * as;
            };
            do_row(p0, sc0[s], f0, b0);
            do_row(p1, sc1[s], f1, b1);
            do_row(p2, sc2[s], f2, b2);
            do_row(p3, sc3[s], f3, b3);
        }
    }
    out4[0] = hsum256_ps_avx2(f0) - b0;
    out4[1] = hsum256_ps_avx2(f1) - b1;
    out4[2] = hsum256_ps_avx2(f2) - b2;
    out4[3] = hsum256_ps_avx2(f3) - b3;
#else
    (void)base; (void)row_stride; (void)act; (void)K;
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
#endif
}

void nc_u9_2d_gemv_4rows_deint_avx2_impl(const uint8_t* base, size_t row_stride,
                                         const NcCpuActDeint128* act, int K, float out4[4]) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 8;
    const __m256i m0F = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const uint8_t* r0 = base;
    const uint8_t* r1 = r0 + row_stride;
    const uint8_t* r2 = r1 + row_stride;
    const uint8_t* r3 = r2 + row_stride;
    __m256 f0 = _mm256_setzero_ps(), f1 = _mm256_setzero_ps();
    __m256 f2 = _mm256_setzero_ps(), f3 = _mm256_setzero_ps();
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const size_t off = (size_t)i * 136u;
        if (i + 2 < nb) {
            const size_t pf = off + 272u;
            _mm_prefetch(reinterpret_cast<const char*>(r0 + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r1 + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r2 + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r3 + pf), _MM_HINT_T0);
        }
        const uint8_t* p0 = r0 + off;
        const uint8_t* p1 = r1 + off;
        const uint8_t* p2 = r2 + off;
        const uint8_t* p3 = r3 + off;
        float sc0[2], sc1[2], sc2[2], sc3[2];
        std::memcpy(sc0, p0, 8);
        std::memcpy(sc1, p1, 8);
        std::memcpy(sc2, p2, 8);
        std::memcpy(sc3, p3, 8);
        for (int s = 0; s < 2; ++s) {
            const NcCpuActDeint128& ab = act[i * 2 + s];
            const __m256i ax0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + 0));
            const __m256i ax1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + 32));
            const __m256i ax2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + 64));
            const __m256i ax3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + 96));
            const float ad = ab.d;
            const float as4 = 4.0f * ab.s;
            const size_t coff = 8u + (size_t)s * 64u;
            auto do_row = [&](const uint8_t* pr, float ds, __m256& fsum, float& bias) {
                const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pr + coff));
                const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pr + coff + 32));
                __m256i p16 = _mm256_maddubs_epi16(_mm256_and_si256(raw0, m0F), ax0);
                p16 = _mm256_add_epi16(p16, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw0, 4), m0F), ax1));
                p16 = _mm256_add_epi16(p16, _mm256_maddubs_epi16(_mm256_and_si256(raw1, m0F), ax2));
                p16 = _mm256_add_epi16(p16, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw1, 4), m0F), ax3));
                const __m256i p32 = _mm256_madd_epi16(p16, ones16);
                fsum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(ds * ad), fsum);
                bias += ds * as4;
            };
            do_row(p0, sc0[s], f0, b0);
            do_row(p1, sc1[s], f1, b1);
            do_row(p2, sc2[s], f2, b2);
            do_row(p3, sc3[s], f3, b3);
        }
    }
    out4[0] = hsum256_ps_avx2(f0) - b0;
    out4[1] = hsum256_ps_avx2(f1) - b1;
    out4[2] = hsum256_ps_avx2(f2) - b2;
    out4[3] = hsum256_ps_avx2(f3) - b3;
#else
    (void)base; (void)row_stride; (void)act; (void)K;
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
#endif
}

// 2-row x 2-token zero-shuffle de-interleaved AVX2 GEMV for T3_2_D & U9_2_D (MTP d=1 verify T=2)
void nc_t3_2d_gemv_2rows_2tok_deint_avx2_impl(const uint8_t* base, size_t row_stride,
                                              const NcCpuActDeint128* act0, const NcCpuActDeint128* act1,
                                              int K, float out0[2], float out1[2]) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 9;
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const uint8_t* r0 = base;
    const uint8_t* r1 = r0 + row_stride;
    __m256 f00 = _mm256_setzero_ps(), f01 = _mm256_setzero_ps();
    __m256 f10 = _mm256_setzero_ps(), f11 = _mm256_setzero_ps();
    float b00 = 0.0f, b01 = 0.0f, b10 = 0.0f, b11 = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const size_t off = (size_t)i * 144u;
        if (i + 2 < nb) {
            const size_t pf = off + 288u;
            _mm_prefetch(reinterpret_cast<const char*>(r0 + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r1 + pf), _MM_HINT_T0);
        }
        const uint8_t* p0 = r0 + off;
        const uint8_t* p1 = r1 + off;
        float sc0[4], sc1[4];
        std::memcpy(sc0, p0, 16);
        std::memcpy(sc1, p1, 16);
        for (int s = 0; s < 4; ++s) {
            const size_t coff = 16u + (size_t)s * 32u;
            const int gi = i * 4 + s;
            const NcCpuActDeint128& a0 = act0[gi];
            const NcCpuActDeint128& a1 = act1[gi];
            const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + coff));
            const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + coff));
            const float d0 = sc0[s], d1 = sc1[s];

            const __m256i w00 = _mm256_and_si256(raw0, m03);
            const __m256i w01 = _mm256_and_si256(_mm256_srli_epi16(raw0, 2), m03);
            const __m256i w02 = _mm256_and_si256(_mm256_srli_epi16(raw0, 4), m03);
            const __m256i w03 = _mm256_and_si256(_mm256_srli_epi16(raw0, 6), m03);
            const __m256i w10 = _mm256_and_si256(raw1, m03);
            const __m256i w11 = _mm256_and_si256(_mm256_srli_epi16(raw1, 2), m03);
            const __m256i w12 = _mm256_and_si256(_mm256_srli_epi16(raw1, 4), m03);
            const __m256i w13 = _mm256_and_si256(_mm256_srli_epi16(raw1, 6), m03);

            {
                const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a0.qs + 0));
                const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a0.qs + 32));
                const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a0.qs + 64));
                const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a0.qs + 96));
                __m256i p16a = _mm256_maddubs_epi16(w00, x0);
                p16a = _mm256_add_epi16(p16a, _mm256_maddubs_epi16(w01, x1));
                p16a = _mm256_add_epi16(p16a, _mm256_maddubs_epi16(w02, x2));
                p16a = _mm256_add_epi16(p16a, _mm256_maddubs_epi16(w03, x3));
                f00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16a, ones16)), _mm256_set1_ps(d0 * a0.d), f00);
                b00 += d0 * a0.s;

                __m256i p16b = _mm256_maddubs_epi16(w10, x0);
                p16b = _mm256_add_epi16(p16b, _mm256_maddubs_epi16(w11, x1));
                p16b = _mm256_add_epi16(p16b, _mm256_maddubs_epi16(w12, x2));
                p16b = _mm256_add_epi16(p16b, _mm256_maddubs_epi16(w13, x3));
                f10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16b, ones16)), _mm256_set1_ps(d1 * a0.d), f10);
                b10 += d1 * a0.s;
            }
            {
                const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a1.qs + 0));
                const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a1.qs + 32));
                const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a1.qs + 64));
                const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a1.qs + 96));
                __m256i p16a = _mm256_maddubs_epi16(w00, x0);
                p16a = _mm256_add_epi16(p16a, _mm256_maddubs_epi16(w01, x1));
                p16a = _mm256_add_epi16(p16a, _mm256_maddubs_epi16(w02, x2));
                p16a = _mm256_add_epi16(p16a, _mm256_maddubs_epi16(w03, x3));
                f01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16a, ones16)), _mm256_set1_ps(d0 * a1.d), f01);
                b01 += d0 * a1.s;

                __m256i p16b = _mm256_maddubs_epi16(w10, x0);
                p16b = _mm256_add_epi16(p16b, _mm256_maddubs_epi16(w11, x1));
                p16b = _mm256_add_epi16(p16b, _mm256_maddubs_epi16(w12, x2));
                p16b = _mm256_add_epi16(p16b, _mm256_maddubs_epi16(w13, x3));
                f11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16b, ones16)), _mm256_set1_ps(d1 * a1.d), f11);
                b11 += d1 * a1.s;
            }
        }
    }
    out0[0] = hsum256_ps_avx2(f00) - b00;
    out0[1] = hsum256_ps_avx2(f10) - b10;
    out1[0] = hsum256_ps_avx2(f01) - b01;
    out1[1] = hsum256_ps_avx2(f11) - b11;
#else
    (void)base; (void)row_stride; (void)act0; (void)act1; (void)K;
    out0[0] = out0[1] = out1[0] = out1[1] = 0.0f;
#endif
}

void nc_u9_2d_gemv_2rows_2tok_deint_avx2_impl(const uint8_t* base, size_t row_stride,
                                              const NcCpuActDeint128* act0, const NcCpuActDeint128* act1,
                                              int K, float out0[2], float out1[2]) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 8;
    const __m256i m0F = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const uint8_t* r0 = base;
    const uint8_t* r1 = r0 + row_stride;
    __m256 f00 = _mm256_setzero_ps(), f01 = _mm256_setzero_ps();
    __m256 f10 = _mm256_setzero_ps(), f11 = _mm256_setzero_ps();
    float b00 = 0.0f, b01 = 0.0f, b10 = 0.0f, b11 = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const size_t off = (size_t)i * 136u;
        if (i + 2 < nb) {
            const size_t pf = off + 272u;
            _mm_prefetch(reinterpret_cast<const char*>(r0 + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r1 + pf), _MM_HINT_T0);
        }
        const uint8_t* p0 = r0 + off;
        const uint8_t* p1 = r1 + off;
        float sc0[2], sc1[2];
        std::memcpy(sc0, p0, 8);
        std::memcpy(sc1, p1, 8);
        for (int s = 0; s < 2; ++s) {
            const size_t coff = 8u + (size_t)s * 64u;
            const int gi = i * 2 + s;
            const NcCpuActDeint128& a0 = act0[gi];
            const NcCpuActDeint128& a1 = act1[gi];
            const __m256i raw0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + coff));
            const __m256i raw0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + coff + 32));
            const __m256i raw1a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + coff));
            const __m256i raw1b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + coff + 32));
            const float d0 = sc0[s], d1 = sc1[s];
            const float d04 = 4.0f * d0, d14 = 4.0f * d1;

            const __m256i w00 = _mm256_and_si256(raw0a, m0F);
            const __m256i w01 = _mm256_and_si256(_mm256_srli_epi16(raw0a, 4), m0F);
            const __m256i w02 = _mm256_and_si256(raw0b, m0F);
            const __m256i w03 = _mm256_and_si256(_mm256_srli_epi16(raw0b, 4), m0F);
            const __m256i w10 = _mm256_and_si256(raw1a, m0F);
            const __m256i w11 = _mm256_and_si256(_mm256_srli_epi16(raw1a, 4), m0F);
            const __m256i w12 = _mm256_and_si256(raw1b, m0F);
            const __m256i w13 = _mm256_and_si256(_mm256_srli_epi16(raw1b, 4), m0F);

            {
                const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a0.qs + 0));
                const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a0.qs + 32));
                const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a0.qs + 64));
                const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a0.qs + 96));
                __m256i p16a = _mm256_maddubs_epi16(w00, x0);
                p16a = _mm256_add_epi16(p16a, _mm256_maddubs_epi16(w01, x1));
                p16a = _mm256_add_epi16(p16a, _mm256_maddubs_epi16(w02, x2));
                p16a = _mm256_add_epi16(p16a, _mm256_maddubs_epi16(w03, x3));
                f00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16a, ones16)), _mm256_set1_ps(d0 * a0.d), f00);
                b00 += d04 * a0.s;

                __m256i p16b = _mm256_maddubs_epi16(w10, x0);
                p16b = _mm256_add_epi16(p16b, _mm256_maddubs_epi16(w11, x1));
                p16b = _mm256_add_epi16(p16b, _mm256_maddubs_epi16(w12, x2));
                p16b = _mm256_add_epi16(p16b, _mm256_maddubs_epi16(w13, x3));
                f10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16b, ones16)), _mm256_set1_ps(d1 * a0.d), f10);
                b10 += d14 * a0.s;
            }
            {
                const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a1.qs + 0));
                const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a1.qs + 32));
                const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a1.qs + 64));
                const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a1.qs + 96));
                __m256i p16a = _mm256_maddubs_epi16(w00, x0);
                p16a = _mm256_add_epi16(p16a, _mm256_maddubs_epi16(w01, x1));
                p16a = _mm256_add_epi16(p16a, _mm256_maddubs_epi16(w02, x2));
                p16a = _mm256_add_epi16(p16a, _mm256_maddubs_epi16(w03, x3));
                f01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16a, ones16)), _mm256_set1_ps(d0 * a1.d), f01);
                b01 += d04 * a1.s;

                __m256i p16b = _mm256_maddubs_epi16(w10, x0);
                p16b = _mm256_add_epi16(p16b, _mm256_maddubs_epi16(w11, x1));
                p16b = _mm256_add_epi16(p16b, _mm256_maddubs_epi16(w12, x2));
                p16b = _mm256_add_epi16(p16b, _mm256_maddubs_epi16(w13, x3));
                f11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16b, ones16)), _mm256_set1_ps(d1 * a1.d), f11);
                b11 += d14 * a1.s;
            }
        }
    }
    out0[0] = hsum256_ps_avx2(f00) - b00;
    out0[1] = hsum256_ps_avx2(f10) - b10;
    out1[0] = hsum256_ps_avx2(f01) - b01;
    out1[1] = hsum256_ps_avx2(f11) - b11;
#else
    (void)base; (void)row_stride; (void)act0; (void)act1; (void)K;
    out0[0] = out0[1] = out1[0] = out1[1] = 0.0f;
#endif
}

// 2-row x 3-token zero-shuffle de-interleaved AVX2 GEMV for T3_2_D & U9_2_D (MTP d=2 verify T=3)
void nc_t3_2d_gemv_2rows_3tok_deint_avx2_impl(const uint8_t* base, size_t row_stride,
                                              const NcCpuActDeint128* act0, const NcCpuActDeint128* act1,
                                              const NcCpuActDeint128* act2,
                                              int K, float out0[2], float out1[2], float out2[2]) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 9;
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const uint8_t* r0 = base;
    const uint8_t* r1 = r0 + row_stride;
    __m256 f00 = _mm256_setzero_ps(), f01 = _mm256_setzero_ps(), f02 = _mm256_setzero_ps();
    __m256 f10 = _mm256_setzero_ps(), f11 = _mm256_setzero_ps(), f12 = _mm256_setzero_ps();
    float b00 = 0.0f, b01 = 0.0f, b02 = 0.0f, b10 = 0.0f, b11 = 0.0f, b12 = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const size_t off = (size_t)i * 144u;
        if (i + 2 < nb) {
            const size_t pf = off + 288u;
            _mm_prefetch(reinterpret_cast<const char*>(r0 + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r1 + pf), _MM_HINT_T0);
        }
        const uint8_t* p0 = r0 + off;
        const uint8_t* p1 = r1 + off;
        float sc0[4], sc1[4];
        std::memcpy(sc0, p0, 16);
        std::memcpy(sc1, p1, 16);
        for (int s = 0; s < 4; ++s) {
            const size_t coff = 16u + (size_t)s * 32u;
            const int gi = i * 4 + s;
            const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + coff));
            const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + coff));
            const float d0 = sc0[s], d1 = sc1[s];
            const __m256i w00 = _mm256_and_si256(raw0, m03);
            const __m256i w01 = _mm256_and_si256(_mm256_srli_epi16(raw0, 2), m03);
            const __m256i w02 = _mm256_and_si256(_mm256_srli_epi16(raw0, 4), m03);
            const __m256i w03 = _mm256_and_si256(_mm256_srli_epi16(raw0, 6), m03);
            const __m256i w10 = _mm256_and_si256(raw1, m03);
            const __m256i w11 = _mm256_and_si256(_mm256_srli_epi16(raw1, 2), m03);
            const __m256i w12 = _mm256_and_si256(_mm256_srli_epi16(raw1, 4), m03);
            const __m256i w13 = _mm256_and_si256(_mm256_srli_epi16(raw1, 6), m03);
            auto do_tok = [&](const NcCpuActDeint128& a, __m256& fa, float& ba, __m256& fb, float& bb) {
                const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.qs + 0));
                const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.qs + 32));
                const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.qs + 64));
                const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.qs + 96));
                __m256i p16a = _mm256_maddubs_epi16(w00, x0);
                p16a = _mm256_add_epi16(p16a, _mm256_maddubs_epi16(w01, x1));
                p16a = _mm256_add_epi16(p16a, _mm256_maddubs_epi16(w02, x2));
                p16a = _mm256_add_epi16(p16a, _mm256_maddubs_epi16(w03, x3));
                fa = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16a, ones16)), _mm256_set1_ps(d0 * a.d), fa);
                ba += d0 * a.s;
                __m256i p16b = _mm256_maddubs_epi16(w10, x0);
                p16b = _mm256_add_epi16(p16b, _mm256_maddubs_epi16(w11, x1));
                p16b = _mm256_add_epi16(p16b, _mm256_maddubs_epi16(w12, x2));
                p16b = _mm256_add_epi16(p16b, _mm256_maddubs_epi16(w13, x3));
                fb = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16b, ones16)), _mm256_set1_ps(d1 * a.d), fb);
                bb += d1 * a.s;
            };
            do_tok(act0[gi], f00, b00, f10, b10);
            do_tok(act1[gi], f01, b01, f11, b11);
            do_tok(act2[gi], f02, b02, f12, b12);
        }
    }
    out0[0] = hsum256_ps_avx2(f00) - b00; out0[1] = hsum256_ps_avx2(f10) - b10;
    out1[0] = hsum256_ps_avx2(f01) - b01; out1[1] = hsum256_ps_avx2(f11) - b11;
    out2[0] = hsum256_ps_avx2(f02) - b02; out2[1] = hsum256_ps_avx2(f12) - b12;
#else
    (void)base; (void)row_stride; (void)act0; (void)act1; (void)act2; (void)K;
    out0[0] = out0[1] = out1[0] = out1[1] = out2[0] = out2[1] = 0.0f;
#endif
}

void nc_u9_2d_gemv_2rows_3tok_deint_avx2_impl(const uint8_t* base, size_t row_stride,
                                              const NcCpuActDeint128* act0, const NcCpuActDeint128* act1,
                                              const NcCpuActDeint128* act2,
                                              int K, float out0[2], float out1[2], float out2[2]) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 8;
    const __m256i m0F = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const uint8_t* r0 = base;
    const uint8_t* r1 = r0 + row_stride;
    __m256 f00 = _mm256_setzero_ps(), f01 = _mm256_setzero_ps(), f02 = _mm256_setzero_ps();
    __m256 f10 = _mm256_setzero_ps(), f11 = _mm256_setzero_ps(), f12 = _mm256_setzero_ps();
    float b00 = 0.0f, b01 = 0.0f, b02 = 0.0f, b10 = 0.0f, b11 = 0.0f, b12 = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const size_t off = (size_t)i * 136u;
        if (i + 2 < nb) {
            const size_t pf = off + 272u;
            _mm_prefetch(reinterpret_cast<const char*>(r0 + pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r1 + pf), _MM_HINT_T0);
        }
        const uint8_t* p0 = r0 + off;
        const uint8_t* p1 = r1 + off;
        float sc0[2], sc1[2];
        std::memcpy(sc0, p0, 8);
        std::memcpy(sc1, p1, 8);
        for (int s = 0; s < 2; ++s) {
            const size_t coff = 8u + (size_t)s * 64u;
            const int gi = i * 2 + s;
            const __m256i raw0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + coff));
            const __m256i raw0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + coff + 32));
            const __m256i raw1a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + coff));
            const __m256i raw1b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + coff + 32));
            const float d0 = sc0[s], d1 = sc1[s];
            const float d04 = 4.0f * d0, d14 = 4.0f * d1;
            const __m256i w00 = _mm256_and_si256(raw0a, m0F);
            const __m256i w01 = _mm256_and_si256(_mm256_srli_epi16(raw0a, 4), m0F);
            const __m256i w02 = _mm256_and_si256(raw0b, m0F);
            const __m256i w03 = _mm256_and_si256(_mm256_srli_epi16(raw0b, 4), m0F);
            const __m256i w10 = _mm256_and_si256(raw1a, m0F);
            const __m256i w11 = _mm256_and_si256(_mm256_srli_epi16(raw1a, 4), m0F);
            const __m256i w12 = _mm256_and_si256(raw1b, m0F);
            const __m256i w13 = _mm256_and_si256(_mm256_srli_epi16(raw1b, 4), m0F);
            auto do_tok = [&](const NcCpuActDeint128& a, __m256& fa, float& ba, __m256& fb, float& bb) {
                const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.qs + 0));
                const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.qs + 32));
                const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.qs + 64));
                const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.qs + 96));
                __m256i p16a = _mm256_maddubs_epi16(w00, x0);
                p16a = _mm256_add_epi16(p16a, _mm256_maddubs_epi16(w01, x1));
                p16a = _mm256_add_epi16(p16a, _mm256_maddubs_epi16(w02, x2));
                p16a = _mm256_add_epi16(p16a, _mm256_maddubs_epi16(w03, x3));
                fa = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16a, ones16)), _mm256_set1_ps(d0 * a.d), fa);
                ba += d04 * a.s;
                __m256i p16b = _mm256_maddubs_epi16(w10, x0);
                p16b = _mm256_add_epi16(p16b, _mm256_maddubs_epi16(w11, x1));
                p16b = _mm256_add_epi16(p16b, _mm256_maddubs_epi16(w12, x2));
                p16b = _mm256_add_epi16(p16b, _mm256_maddubs_epi16(w13, x3));
                fb = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16b, ones16)), _mm256_set1_ps(d1 * a.d), fb);
                bb += d14 * a.s;
            };
            do_tok(act0[gi], f00, b00, f10, b10);
            do_tok(act1[gi], f01, b01, f11, b11);
            do_tok(act2[gi], f02, b02, f12, b12);
        }
    }
    out0[0] = hsum256_ps_avx2(f00) - b00; out0[1] = hsum256_ps_avx2(f10) - b10;
    out1[0] = hsum256_ps_avx2(f01) - b01; out1[1] = hsum256_ps_avx2(f11) - b11;
    out2[0] = hsum256_ps_avx2(f02) - b02; out2[1] = hsum256_ps_avx2(f12) - b12;
#else
    (void)base; (void)row_stride; (void)act0; (void)act1; (void)act2; (void)K;
    out0[0] = out0[1] = out1[0] = out1[1] = out2[0] = out2[1] = 0.0f;
#endif
}

template <int CNT>
inline void t3_2d_row_deint_impl(const uint8_t* row, const NcCpuActDeint128* const* act_ptrs, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 9;
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 fsum[CNT];
    float bias[CNT];
    #pragma unroll
    for (int m = 0; m < CNT; ++m) { fsum[m] = _mm256_setzero_ps(); bias[m] = 0.0f; }
    for (int i = 0; i < nb; ++i) {
        const uint8_t* p = row + (size_t)i * 144u;
        float sc[4];
        std::memcpy(sc, p, 16);
        const uint8_t* codes = p + 16;
        for (int s = 0; s < 4; ++s) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + 32 * s));
            const __m256i w0 = _mm256_and_si256(raw, m03);
            const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(raw, 2), m03);
            const __m256i w2 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m03);
            const __m256i w3 = _mm256_and_si256(_mm256_srli_epi16(raw, 6), m03);
            const float ds = sc[s];
            const int gi = i * 4 + s;
            #pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const NcCpuActDeint128& ab = act_ptrs[m][gi];
                __m256i p16 = _mm256_maddubs_epi16(w0, _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + 0)));
                p16 = _mm256_add_epi16(p16, _mm256_maddubs_epi16(w1, _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + 32))));
                p16 = _mm256_add_epi16(p16, _mm256_maddubs_epi16(w2, _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + 64))));
                p16 = _mm256_add_epi16(p16, _mm256_maddubs_epi16(w3, _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + 96))));
                const __m256i p32 = _mm256_madd_epi16(p16, ones16);
                fsum[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(ds * ab.d), fsum[m]);
                bias[m] += ds * ab.s;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < CNT; ++m) out_m[m] = hsum256_ps_avx2(fsum[m]) - bias[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    #pragma unroll
    for (int m = 0; m < CNT; ++m) out_m[m] = 0.0f;
#endif
}

template <int CNT>
inline void u9_2d_row_deint_impl(const uint8_t* row, const NcCpuActDeint128* const* act_ptrs, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 8;
    const __m256i m0F = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 fsum[CNT];
    float bias[CNT];
    #pragma unroll
    for (int m = 0; m < CNT; ++m) { fsum[m] = _mm256_setzero_ps(); bias[m] = 0.0f; }
    for (int i = 0; i < nb; ++i) {
        const uint8_t* p = row + (size_t)i * 136u;
        float sc[2];
        std::memcpy(sc, p, 8);
        const uint8_t* codes = p + 8;
        for (int s = 0; s < 2; ++s) {
            const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + 64 * s));
            const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + 64 * s + 32));
            const __m256i w0 = _mm256_and_si256(raw0, m0F);
            const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(raw0, 4), m0F);
            const __m256i w2 = _mm256_and_si256(raw1, m0F);
            const __m256i w3 = _mm256_and_si256(_mm256_srli_epi16(raw1, 4), m0F);
            const float ds = sc[s];
            const float ds4 = 4.0f * ds;
            const int gi = i * 2 + s;
            #pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const NcCpuActDeint128& ab = act_ptrs[m][gi];
                __m256i p16 = _mm256_maddubs_epi16(w0, _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + 0)));
                p16 = _mm256_add_epi16(p16, _mm256_maddubs_epi16(w1, _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + 32))));
                p16 = _mm256_add_epi16(p16, _mm256_maddubs_epi16(w2, _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + 64))));
                p16 = _mm256_add_epi16(p16, _mm256_maddubs_epi16(w3, _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + 96))));
                const __m256i p32 = _mm256_madd_epi16(p16, ones16);
                fsum[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(ds * ab.d), fsum[m]);
                bias[m] += ds4 * ab.s;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < CNT; ++m) out_m[m] = hsum256_ps_avx2(fsum[m]) - bias[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    #pragma unroll
    for (int m = 0; m < CNT; ++m) out_m[m] = 0.0f;
#endif
}

void nc_t3_2d_row_multi_tok_deint_avx2_impl(const uint8_t* row, const NcCpuActDeint128* const* act_ptrs,
                                            int cnt, int K, float* out_m) noexcept {
    switch (cnt) {
        case 1: t3_2d_row_deint_impl<1>(row, act_ptrs, K, out_m); return;
        case 2: t3_2d_row_deint_impl<2>(row, act_ptrs, K, out_m); return;
        case 3: t3_2d_row_deint_impl<3>(row, act_ptrs, K, out_m); return;
        case 4: t3_2d_row_deint_impl<4>(row, act_ptrs, K, out_m); return;
        case 5: t3_2d_row_deint_impl<5>(row, act_ptrs, K, out_m); return;
        case 6: t3_2d_row_deint_impl<6>(row, act_ptrs, K, out_m); return;
        case 7: t3_2d_row_deint_impl<7>(row, act_ptrs, K, out_m); return;
        case 8: t3_2d_row_deint_impl<8>(row, act_ptrs, K, out_m); return;
        case 9: t3_2d_row_deint_impl<9>(row, act_ptrs, K, out_m); return;
        case 10: t3_2d_row_deint_impl<10>(row, act_ptrs, K, out_m); return;
        case 11: t3_2d_row_deint_impl<11>(row, act_ptrs, K, out_m); return;
        case 12: t3_2d_row_deint_impl<12>(row, act_ptrs, K, out_m); return;
        case 13: t3_2d_row_deint_impl<13>(row, act_ptrs, K, out_m); return;
        case 14: t3_2d_row_deint_impl<14>(row, act_ptrs, K, out_m); return;
        case 15: t3_2d_row_deint_impl<15>(row, act_ptrs, K, out_m); return;
        case 16: t3_2d_row_deint_impl<16>(row, act_ptrs, K, out_m); return;
        default:
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActDeint128* p1[1] = { act_ptrs[m] };
                float v = 0.0f;
                t3_2d_row_deint_impl<1>(row, p1, K, &v);
                out_m[m] = v;
            }
            return;
    }
}

void nc_u9_2d_row_multi_tok_deint_avx2_impl(const uint8_t* row, const NcCpuActDeint128* const* act_ptrs,
                                            int cnt, int K, float* out_m) noexcept {
    switch (cnt) {
        case 1: u9_2d_row_deint_impl<1>(row, act_ptrs, K, out_m); return;
        case 2: u9_2d_row_deint_impl<2>(row, act_ptrs, K, out_m); return;
        case 3: u9_2d_row_deint_impl<3>(row, act_ptrs, K, out_m); return;
        case 4: u9_2d_row_deint_impl<4>(row, act_ptrs, K, out_m); return;
        case 5: u9_2d_row_deint_impl<5>(row, act_ptrs, K, out_m); return;
        case 6: u9_2d_row_deint_impl<6>(row, act_ptrs, K, out_m); return;
        case 7: u9_2d_row_deint_impl<7>(row, act_ptrs, K, out_m); return;
        case 8: u9_2d_row_deint_impl<8>(row, act_ptrs, K, out_m); return;
        case 9: u9_2d_row_deint_impl<9>(row, act_ptrs, K, out_m); return;
        case 10: u9_2d_row_deint_impl<10>(row, act_ptrs, K, out_m); return;
        case 11: u9_2d_row_deint_impl<11>(row, act_ptrs, K, out_m); return;
        case 12: u9_2d_row_deint_impl<12>(row, act_ptrs, K, out_m); return;
        case 13: u9_2d_row_deint_impl<13>(row, act_ptrs, K, out_m); return;
        case 14: u9_2d_row_deint_impl<14>(row, act_ptrs, K, out_m); return;
        case 15: u9_2d_row_deint_impl<15>(row, act_ptrs, K, out_m); return;
        case 16: u9_2d_row_deint_impl<16>(row, act_ptrs, K, out_m); return;
        default:
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActDeint128* p1[1] = { act_ptrs[m] };
                float v = 0.0f;
                u9_2d_row_deint_impl<1>(row, p1, K, &v);
                out_m[m] = v;
            }
            return;
    }
}

void nc_hadamard_transform_f32_inplace_avx2_impl(float* x, int K, int block, const float* signs) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    if (!x || K <= 0 || block < 8 || (block & (block - 1)) != 0 || (K % block) != 0) return;
    const __m256 vscale = _mm256_set1_ps(1.0f / std::sqrt((float)block));
    for (int base = 0; base < K; base += block) {
        float* p = x + base;
        // Stages len = 1, 2, 4 + sign multiply fused in a single register pass!
        for (int i = 0; i < block; i += 8) {
            __m256 v = _mm256_loadu_ps(p + i);
            if (signs) v = _mm256_mul_ps(v, _mm256_loadu_ps(signs + base + i));
            {
                __m256 sw = _mm256_permute_ps(v, 0xB1);
                v = _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0xAA);
            }
            {
                __m256 sw = _mm256_permute_ps(v, 0x4E);
                v = _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0xCC);
            }
            {
                __m256 sw = _mm256_permute2f128_ps(v, v, 0x01);
                v = _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0xF0);
            }
            if (block == 8) v = _mm256_mul_ps(v, vscale);
            _mm256_storeu_ps(p + i, v);
        }
        for (int len = 8; len < block; len <<= 1) {
            const bool last = ((len << 1) == block);
            for (int i = 0; i < block; i += 2 * len) {
                for (int j = 0; j < len; j += 8) {
                    __m256 u = _mm256_loadu_ps(p + i + j);
                    __m256 v = _mm256_loadu_ps(p + i + j + len);
                    __m256 a = _mm256_add_ps(u, v);
                    __m256 d = _mm256_sub_ps(u, v);
                    if (last) {
                        a = _mm256_mul_ps(a, vscale);
                        d = _mm256_mul_ps(d, vscale);
                    }
                    _mm256_storeu_ps(p + i + j, a);
                    _mm256_storeu_ps(p + i + j + len, d);
                }
            }
        }
    }
#else
    (void)x; (void)K; (void)block; (void)signs;
#endif
}

void nc_ternary_convert_rows_avx2_impl(NcQuantType raw_qt, const uint8_t* raw_rows, const float* row_scales,
                                       uint8_t* dst_rows, int nrows, int K) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    if (raw_qt == NcQuantType::T3_2) {
        const int nb = K >> 9;
        const __m256i one8 = _mm256_set1_epi8(1);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i w2 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            1, 4, 16, 64, 1, 4, 16, 64, 1, 4, 16, 64, 1, 4, 16, 64));
        const __m256i pmask = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1));
        for (int r = 0; r < nrows; ++r) {
            const float rs = row_scales ? row_scales[r] : 1.0f;
            const uint8_t* src_row = raw_rows + (size_t)r * nb * 108u;
            uint8_t* dst_row = dst_rows + (size_t)r * nb * 144u;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* src = src_row + (size_t)i * 108u;
                uint8_t* dst = dst_row + (size_t)i * 144u;
                float* sc = reinterpret_cast<float*>(dst);
                sc[0] = rs * nc_t3_2_grid[src[0]];
                sc[1] = rs * nc_t3_2_grid[src[1]];
                sc[2] = rs * nc_t3_2_grid[src[2]];
                sc[3] = rs * nc_t3_2_grid[src[3]];
                for (int s = 0; s < 4; ++s) {
                    const uint8_t* qh = src + 4 + 2 * s;
                    const uint8_t* qs = src + 12 + 24 * s;
                    uint8_t* dc = dst + 16 + 32 * s;
                    for (int c = 0; c < 4; ++c) {
                        __m256i sv = unpack_trit_chunk_avx2(qs, qh, c);
                        __m256i uv = _mm256_add_epi8(sv, one8);
                        __m256i p16 = _mm256_maddubs_epi16(uv, w2);
                        __m256i p32 = _mm256_madd_epi16(p16, ones16);
                        __m256i sh = _mm256_shuffle_epi8(p32, pmask);
                        uint32_t lo = (uint32_t)_mm_cvtsi128_si32(_mm256_castsi256_si128(sh));
                        uint32_t hi = (uint32_t)_mm_cvtsi128_si32(_mm256_extracti128_si256(sh, 1));
                        std::memcpy(dc + 8 * c, &lo, 4);
                        std::memcpy(dc + 8 * c + 4, &hi, 4);
                    }
                }
            }
        }
        return;
    }
    if (raw_qt == NcQuantType::U9_2) {
        const int nb = K >> 8;
        const __m256i four8 = _mm256_set1_epi8(4);
        const __m256i wN = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16));
        for (int r = 0; r < nrows; ++r) {
            const float rs = row_scales ? row_scales[r] : 1.0f;
            const uint8_t* src_row = raw_rows + (size_t)r * nb * 106u;
            uint8_t* dst_row = dst_rows + (size_t)r * nb * 136u;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* src = src_row + (size_t)i * 106u;
                uint8_t* dst = dst_row + (size_t)i * 136u;
                float* sc = reinterpret_cast<float*>(dst);
                sc[0] = rs * nc_t3_2_grid[src[0]];
                sc[1] = rs * nc_t3_2_grid[src[1]];
                for (int s = 0; s < 2; ++s) {
                    const uint8_t* sub = src + 2 + 52 * s;
                    const uint8_t* qha = sub + 0;
                    const uint8_t* qsa = sub + 2;
                    const uint8_t* qsb = sub + 26;
                    const uint8_t* qhb = sub + 50;
                    uint8_t* dc = dst + 8 + 64 * s;
                    for (int c = 0; c < 4; ++c) {
                        __m256i ta = unpack_trit_chunk_avx2(qsa, qha, c);
                        __m256i tb = unpack_trit_chunk_avx2(qsb, qhb, c);
                        __m256i qv = _mm256_add_epi8(
                            _mm256_add_epi8(_mm256_add_epi8(ta, _mm256_add_epi8(ta, ta)), tb), four8);
                        __m256i p16 = _mm256_maddubs_epi16(qv, wN);
                        __m256i pk = _mm256_packus_epi16(p16, p16);
                        uint64_t lo = (uint64_t)_mm_cvtsi128_si64(_mm256_castsi256_si128(pk));
                        uint64_t hi = (uint64_t)_mm_cvtsi128_si64(_mm256_extracti128_si256(pk, 1));
                        std::memcpy(dc + 16 * c, &lo, 8);
                        std::memcpy(dc + 16 * c + 8, &hi, 8);
                    }
                }
            }
        }
        return;
    }
#else
    (void)raw_qt; (void)raw_rows; (void)row_scales; (void)dst_rows; (void)nrows; (void)K;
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
