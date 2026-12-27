// engine/src/nemochonk/nc_cpu_mxfp4.cpp - Baseline-ISA CPU expert coordinator with runtime AVX2 / ARM64 NEON / scalar dispatch + Strata S_K gemm_sk_q8_1.
#include "nc_cpu_mxfp4.hpp"
#include "nc_hadamard.hpp"
#include "../core/lmx_cpu_opt.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <utility>

#if defined(__linux__)
#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace strata::nemochonk {

static inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

bool nc_cpu_has_avx2() noexcept {
#if defined(NC_HAVE_AVX2_TU)
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuid(regs, 1);
    bool osxsave = (regs[2] & (1 << 27)) != 0;
    bool avx     = (regs[2] & (1 << 28)) != 0;
    bool fma     = (regs[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !fma) return false;
    unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
#else
    return false;
#endif
}

const char* active_mxfp4_cpu_isa() noexcept {
    if (nc_cpu_has_avx2()) return "avx2-fma";
#if defined(__aarch64__) || defined(_M_ARM64)
    return "neon";
#else
    return "scalar";
#endif
}

static inline float e8m0_to_f32(uint8_t e) noexcept {
    if (e == 0) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float v;
    std::memcpy(&v, &bits, sizeof(float));
    return v;
}

static inline float bf16_round_f32(float x) noexcept {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(float));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    std::memcpy(&x, &u, sizeof(float));
    return x;
}

static inline float bf16_dot_row_f32(const uint8_t* row, const float* x, int K) noexcept {
    const uint16_t* w = reinterpret_cast<const uint16_t*>(row);
    float acc = 0.0f;
    for (int i = 0; i < K; ++i) {
        uint32_t u = static_cast<uint32_t>(w[i]) << 16;
        float wf;
        std::memcpy(&wf, &u, sizeof(float));
        acc = std::fma(wf, x[i], acc);
    }
    return acc;
}

static inline float clamped_relu2_scalar(float x, float clamp_scale) noexcept {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * std::tanh(x / clamp_scale);
    c = bf16_round_f32(c);
    return c > 0.0f ? bf16_round_f32(c * c) : 0.0f;
}

// Opt-in activation sparsity pruning after clamped_relu2 (STRATA_NC_CPU_GATE_CUT=F, default 0.0 = 100% lossless).
static inline float nc_cpu_gate_cut() noexcept {
    static const float cut = []() {
        const char* s = std::getenv("STRATA_NC_CPU_GATE_CUT");
        if (!s || !*s) return 0.0f;
        const float v = (float)std::atof(s);
        return v > 0.0f ? std::min(v, 0.5f) : 0.0f;
    }();
    return cut;
}

static inline void nc_prune_inter_inplace(float* y, int n) noexcept {
    const float cut = nc_cpu_gate_cut();
    if (cut <= 0.0f || n <= 0) return;
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += y[i] * y[i];
    const float thr = cut * std::sqrt(ss / (float)n + 1e-12f);
    for (int i = 0; i < n; ++i) {
        if (y[i] < thr) y[i] = 0.0f;
    }
}

static inline void clamped_relu2_vec(bool use_avx2, float* y, int n, float clamp_scale) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (use_avx2 && n >= 8) {
        nc_clamped_relu2_vec_avx2_impl(y, n, clamp_scale);
        nc_prune_inter_inplace(y, n);
        return;
    }
#else
    (void)use_avx2;
#endif
    for (int i = 0; i < n; ++i) y[i] = clamped_relu2_scalar(y[i], clamp_scale);
    nc_prune_inter_inplace(y, n);
}

void nc_clamped_relu2_vec(float* y, int n, float clamp_scale) noexcept {
    clamped_relu2_vec(nc_cpu_has_avx2(), y, n, clamp_scale);
}

static inline strata::quant::sk::SkCode fmt_to_sk(ExpertFmt f) noexcept {
    using strata::quant::sk::SkCode;
    if (f == ExpertFmt::S4_K) return SkCode::S4_K;
    if (f == ExpertFmt::S3_K) return SkCode::S3_K;
    return SkCode::S2_K;
}

static constexpr float kE2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

#if defined(__aarch64__) || defined(_M_ARM64)
static float mxfp4_dot_f32_neon(const uint8_t* packed_row, const uint8_t* scale_row,
                                const float* x, int K) noexcept {
    static constexpr int8_t kLut2x[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    const int8x16_t lut = vld1q_s8(kLut2x);
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    const int n_blocks = K >> 5;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const float32x4_t vs = vdupq_n_f32(0.5f * e8m0_to_f32(e));
        const uint8x16_t raw = vld1q_u8(packed_row + (b << 4));
        const int8x16_t lo = vqtbl1q_s8(lut, vandq_u8(raw, mask_lo));
        const int8x16_t hi = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
        const int8x16x2_t zipped = vzipq_s8(lo, hi);
        const float* xb = x + (b << 5);
        auto accum16 = [&](int8x16_t q16, const float* xp) {
            int16x8_t s0 = vmovl_s8(vget_low_s8(q16));
            int16x8_t s1 = vmovl_s8(vget_high_s8(q16));
            float32x4_t b0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))), vld1q_f32(xp + 0));
            b0 = vmlaq_f32(b0, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vld1q_f32(xp + 4));
            float32x4_t b1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))), vld1q_f32(xp + 8));
            b1 = vmlaq_f32(b1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vld1q_f32(xp + 12));
            acc0 = vmlaq_f32(acc0, b0, vs);
            acc1 = vmlaq_f32(acc1, b1, vs);
        };
        accum16(zipped.val[0], xb + 0);
        accum16(zipped.val[1], xb + 16);
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}
#endif

static float mxfp4_dot_f32_scalar(const uint8_t* packed_row, const uint8_t* scale_row,
                                  const float* x, int K) noexcept {
    const int n_blocks = K >> 5;
    float total = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const float sc = e8m0_to_f32(scale_row[b]);
        if (sc == 0.0f) continue;
        float bacc = 0.0f;
        const uint8_t* pb = packed_row + (b << 4);
        const float* xb = x + (b << 5);
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = pb[j];
            bacc += kE2M1Lut[byte & 0x0F] * xb[2 * j] + kE2M1Lut[byte >> 4] * xb[2 * j + 1];
        }
        total += bacc * sc;
    }
    return total;
}

float mxfp4_dot_f32_avx2(const uint8_t* packed_row, const uint8_t* scale_row,
                         const float* x, int K) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (nc_cpu_has_avx2()) {
        return nc_mxfp4_dot_f32_avx2_impl(packed_row, scale_row, x, K);
    }
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    return mxfp4_dot_f32_neon(packed_row, scale_row, x, K);
#else
    return mxfp4_dot_f32_scalar(packed_row, scale_row, x, K);
#endif
}

static inline void mxfp4_gemv_4rows(
    bool use_avx2,
    const uint8_t* packed_base, size_t packed_stride,
    const uint8_t* scale_base,  size_t scale_stride,
    const float* x, int K, float out4[4]) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (use_avx2) {
        nc_mxfp4_gemv_4rows_avx2_impl(packed_base, packed_stride, scale_base, scale_stride, x, K, out4);
        return;
    }
#else
    (void)use_avx2;
#endif
    for (int r = 0; r < 4; ++r) {
        out4[r] = mxfp4_dot_f32_avx2(packed_base + (size_t)r * packed_stride,
                                     scale_base + (size_t)r * scale_stride, x, K);
    }
}

static inline void mxfp4_row_multi_tok(
    bool use_avx2,
    const uint8_t* packed_row, const uint8_t* scale_row,
    const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (use_avx2) {
        nc_mxfp4_row_multi_tok_avx2_impl(packed_row, scale_row, x_ptrs, cnt, K, out_m);
        return;
    }
#else
    (void)use_avx2;
#endif
    for (int m = 0; m < cnt; ++m) {
        out_m[m] = mxfp4_dot_f32_avx2(packed_row, scale_row, x_ptrs[m], K);
    }
}

static inline void mxfp4_gemv_4rows_q8(
    bool use_avx2,
    const uint8_t* packed_base, size_t packed_stride,
    const uint8_t* scale_base,  size_t scale_stride,
    const NcCpuActQ8_1* act, int K, float out4[4]) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (use_avx2) {
        nc_mxfp4_gemv_4rows_q8_1_avx2_impl(packed_base, packed_stride, scale_base, scale_stride, act, K, out4);
        return;
    }
#else
    (void)use_avx2; (void)packed_base; (void)packed_stride; (void)scale_base; (void)scale_stride; (void)act; (void)K;
#endif
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
}

static inline void mxfp4_row_multi_tok_q8(
    bool use_avx2,
    const uint8_t* packed_row, const uint8_t* scale_row,
    const NcCpuActQ8_1* const* act_ptrs, int cnt, int K, float* out_m) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (use_avx2) {
        nc_mxfp4_row_multi_tok_q8_1_avx2_impl(packed_row, scale_row, act_ptrs, cnt, K, out_m);
        return;
    }
#else
    (void)use_avx2; (void)packed_row; (void)scale_row; (void)act_ptrs; (void)K;
#endif
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
}


// ---- Portable scalar K-quant activation quantizer & dot fallbacks (used on non-AVX2 / ARM64) ----
namespace {

inline void quant_f32_to_q8_1_scalar(const float* x, NcCpuActQ8_1* out, int K) noexcept {
    const int nb = K >> 5;
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 5);
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        if (amax < 1e-30f) {
            out[b].d = 0.0f;
            out[b].s = 0.0f;
            std::memset(out[b].qs, 0, 32);
            continue;
        }
        const float d = amax / 127.0f;
        const float id = 127.0f / amax;
        int sum_q = 0;
        for (int i = 0; i < 32; ++i) {
            float r = xb[i] * id;
            if (r > 127.0f) r = 127.0f;
            if (r < -127.0f) r = -127.0f;
            int q = (int)std::nearbyintf(r);
            out[b].qs[i] = (int8_t)q;
            sum_q += q;
        }
        out[b].d = d;
        out[b].s = d * (float)sum_q;
    }
}

inline void kquant_row_multi_tok_scalar(NcQuantType qt, const uint8_t* row,
                                        const NcCpuActQ8_1* const* act_ptrs, int cnt, int K,
                                        float* out_m, bool total_bias) noexcept {
    float acc[NC_CPU_MAX_GROUP_TOKS] = {};
    if (qt == NcQuantType::Q4_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 144u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const float dmin = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 2));
            const uint8_t* sc = p + 4;
            const uint8_t* qs = p + 16;
            for (int g = 0; g < 4; ++g) {
                uint8_t sc0, m0, sc1, m1;
                nc_dq::get_scale_min_k4(2 * g,     sc, sc0, m0);
                nc_dq::get_scale_min_k4(2 * g + 1, sc, sc1, m1);
                const float d0 = d * (float)sc0, n0 = dmin * (float)m0;
                const float d1 = d * (float)sc1, n1 = dmin * (float)m1;
                for (int m = 0; m < cnt; ++m) {
                    const NcCpuActQ8_1& a0 = act_ptrs[m][(sb << 3) + 2 * g];
                    const NcCpuActQ8_1& a1 = act_ptrs[m][(sb << 3) + 2 * g + 1];
                    int i0 = 0, i1 = 0;
                    for (int l = 0; l < 32; ++l) {
                        uint8_t v = qs[32 * g + l];
                        i0 += (int)(v & 15u) * (int)a0.qs[l];
                        i1 += (int)(v >> 4)  * (int)a1.qs[l];
                    }
                    acc[m] += (d0 * a0.d) * (float)i0 - n0 * a0.s + (d1 * a1.d) * (float)i1 - n1 * a1.s;
                }
            }
        }
    } else if (qt == NcQuantType::Q5_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 176u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const float dmin = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 2));
            const uint8_t* sc = p + 4;
            const uint8_t* qh = p + 16;
            const uint8_t* qs = p + 48;
            for (int g = 0; g < 4; ++g) {
                uint8_t sc0, m0, sc1, m1;
                nc_dq::get_scale_min_k4(2 * g,     sc, sc0, m0);
                nc_dq::get_scale_min_k4(2 * g + 1, sc, sc1, m1);
                const float d0 = d * (float)sc0, n0 = dmin * (float)m0;
                const float d1 = d * (float)sc1, n1 = dmin * (float)m1;
                for (int m = 0; m < cnt; ++m) {
                    const NcCpuActQ8_1& a0 = act_ptrs[m][(sb << 3) + 2 * g];
                    const NcCpuActQ8_1& a1 = act_ptrs[m][(sb << 3) + 2 * g + 1];
                    int i0 = 0, i1 = 0;
                    for (int l = 0; l < 32; ++l) {
                        uint8_t v = qs[32 * g + l];
                        int q0 = (int)(v & 15u) | (int)(((qh[l] >> (2 * g)) & 1u) << 4);
                        int q1 = (int)(v >> 4)  | (int)(((qh[l] >> (2 * g + 1)) & 1u) << 4);
                        i0 += q0 * (int)a0.qs[l];
                        i1 += q1 * (int)a1.qs[l];
                    }
                    acc[m] += (d0 * a0.d) * (float)i0 - n0 * a0.s + (d1 * a1.d) * (float)i1 - n1 * a1.s;
                }
            }
        }
    } else if (qt == NcQuantType::Q6_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 210u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 208));
            const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);
            int8_t q[256];
            for (int n = 0; n < 2; ++n) {
                const uint8_t* ql = p + 64 * n;
                const uint8_t* qh = p + 128 + 32 * n;
                for (int l = 0; l < 32; ++l) {
                    q[128 * n + l +  0] = (int8_t)(((ql[l] & 15u)      | (((qh[l] >> 0) & 3u) << 4)) - 32);
                    q[128 * n + l + 32] = (int8_t)(((ql[l + 32] & 15u) | (((qh[l] >> 2) & 3u) << 4)) - 32);
                    q[128 * n + l + 64] = (int8_t)(((ql[l] >> 4)       | (((qh[l] >> 4) & 3u) << 4)) - 32);
                    q[128 * n + l + 96] = (int8_t)(((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3u) << 4)) - 32);
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int lo16 = 0, hi16 = 0;
                    for (int l = 0; l < 16; ++l) {
                        lo16 += (int)q[32 * b + l]      * (int)a[b].qs[l];
                        hi16 += (int)q[32 * b + 16 + l] * (int)a[b].qs[16 + l];
                    }
                    acc[m] += (d * a[b].d) * (float)((int)sc[2 * b] * lo16 + (int)sc[2 * b + 1] * hi16);
                }
            }
        }
    } else if (qt == NcQuantType::Q3_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 110u;
            const uint8_t* hm = p;
            const uint8_t* qs = p + 32;
            const uint8_t* sc_raw = p + 96;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 108));
            int sc[16];
            for (int t = 0; t < 16; ++t) {
                int lo4 = (t < 8) ? (sc_raw[t] & 15) : (sc_raw[t - 8] >> 4);
                int hi2 = (sc_raw[8 + (t & 3)] >> (2 * (t >> 2))) & 3;
                sc[t] = (lo4 | (hi2 << 4)) - 32;
            }
            int8_t q[256];
            for (int n = 0; n < 2; ++n) {
                for (int k = 0; k < 4; ++k) {
                    for (int l = 0; l < 32; ++l) {
                        int lo = (qs[32 * n + l] >> (2 * k)) & 3;
                        int hb = (hm[l] >> (4 * n + k)) & 1;
                        q[128 * n + 32 * k + l] = (int8_t)(hb ? lo : (lo - 4));
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int lo16 = 0, hi16 = 0;
                    for (int l = 0; l < 16; ++l) {
                        lo16 += (int)q[32 * b + l]      * (int)a[b].qs[l];
                        hi16 += (int)q[32 * b + 16 + l] * (int)a[b].qs[16 + l];
                    }
                    acc[m] += (d * a[b].d) * (float)(sc[2 * b] * lo16 + sc[2 * b + 1] * hi16);
                }
            }
        }
    } else if (qt == NcQuantType::Q8_0) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 34u;
            const float dw = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[m][b];
                int dot = 0;
                for (int l = 0; l < 32; ++l) dot += (int)(int8_t)p[2 + l] * (int)a.qs[l];
                acc[m] += (dw * a.d) * (float)dot;
            }
        }
    } else if (qt == NcQuantType::T3_2) {
        const int nblk = K >> 9; // 512 weights / block
        for (int i = 0; i < nblk; ++i) {
            const uint8_t* p = row + (size_t)i * 108u;
            for (int s = 0; s < 4; ++s) {
                const float d = nc_t3_2_grid[p[s]];
                const uint8_t* qh = p + 4 + 2 * s;
                const uint8_t* qs = p + 12 + 24 * s;
                for (int c = 0; c < 4; ++c) {
                    int t[32];
                    nc_dq::nc_trit_part_chunk(qs, qh, c, t);
                    const int abase = i * 16 + s * 4 + c;
                    for (int m = 0; m < cnt; ++m) {
                        const NcCpuActQ8_1& a = act_ptrs[m][abase];
                        int sumi = 0;
                        for (int r = 0; r < 32; ++r) sumi += (t[r] - 1) * (int)a.qs[r];
                        acc[m] += (d * a.d) * (float)sumi;
                    }
                }
            }
        }
    } else if (qt == NcQuantType::U9_2) {
        const int nblk = K >> 8; // 256 weights / block
        for (int i = 0; i < nblk; ++i) {
            const uint8_t* p = row + (size_t)i * 106u;
            for (int s = 0; s < 2; ++s) {
                const float d = nc_t3_2_grid[p[s]];
                const uint8_t* sub = p + 2 + 52 * s;
                const uint8_t* qha = sub + 0;
                const uint8_t* qsa = sub + 2;
                const uint8_t* qsb = sub + 26;
                const uint8_t* qhb = sub + 50;
                for (int c = 0; c < 4; ++c) {
                    int ta[32], tb[32];
                    nc_dq::nc_trit_part_chunk(qsa, qha, c, ta);
                    nc_dq::nc_trit_part_chunk(qsb, qhb, c, tb);
                    const int abase = i * 8 + s * 4 + c;
                    for (int m = 0; m < cnt; ++m) {
                        const NcCpuActQ8_1& a = act_ptrs[m][abase];
                        int sumi = 0;
                        for (int r = 0; r < 32; ++r) sumi += (3 * ta[r] + tb[r] - 4) * (int)a.qs[r];
                        acc[m] += (d * a.d) * (float)sumi;
                    }
                }
            }
        }
    } else if (qt == NcQuantType::T3_2_D) {
        const int nblk = K >> 9;
        for (int i = 0; i < nblk; ++i) {
            const uint8_t* p = row + (size_t)i * 144u;
            float sc[4];
            std::memcpy(sc, p, 16);
            const uint8_t* dc = p + 16;
            for (int s = 0; s < 4; ++s) {
                const float ds = sc[s];
                const int base_ai = i * 16 + s * 4;
                for (int m = 0; m < cnt; ++m) {
                    float sub = 0.0f;
                    float old_bias = 0.0f;
                    for (int c = 0; c < 4; ++c) {
                        const uint8_t* q = dc + 32 * s + 8 * c;
                        const NcCpuActQ8_1& a = act_ptrs[m][base_ai + c];
                        int dot_u = 0;
                        for (int r = 0; r < 32; ++r) {
                            const int code = (q[r >> 2] >> (2 * (r & 3))) & 3;
                            dot_u += code * (int)a.qs[r];
                        }
                        sub += a.d * (float)dot_u;
                        old_bias += a.s;
                    }
                    acc[m] += ds * (sub - (total_bias ? act_ptrs[m][base_ai].s : old_bias));
                }
            }
        }
    } else if (qt == NcQuantType::U9_2_D) {
        const int nblk = K >> 8;
        for (int i = 0; i < nblk; ++i) {
            const uint8_t* p = row + (size_t)i * 136u;
            float sc[2];
            std::memcpy(sc, p, 8);
            const uint8_t* dc = p + 8;
            for (int s = 0; s < 2; ++s) {
                const float ds = sc[s];
                const int base_ai = i * 8 + s * 4;
                for (int m = 0; m < cnt; ++m) {
                    float sub = 0.0f;
                    float old_bias = 0.0f;
                    for (int c = 0; c < 4; ++c) {
                        const uint8_t* q = dc + 64 * s + 16 * c;
                        const NcCpuActQ8_1& a = act_ptrs[m][base_ai + c];
                        int dot_u = 0;
                        for (int r = 0; r < 32; ++r) {
                            const int code = (r & 1) ? (q[r >> 1] >> 4) : (q[r >> 1] & 15);
                            dot_u += code * (int)a.qs[r];
                        }
                        sub += a.d * (float)dot_u;
                        old_bias += a.s;
                    }
                    acc[m] += ds * (sub - 4.0f * (total_bias ? act_ptrs[m][base_ai].s : old_bias));
                }
            }
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
}

}  // namespace

void nc_quant_f32_to_q8_1_cpu(const float* x, NcCpuActQ8_1* out, int K) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (nc_cpu_has_avx2()) {
        nc_quant_f32_to_q8_1_avx2_impl(x, out, K);
        return;
    }
#endif
    quant_f32_to_q8_1_scalar(x, out, K);
}

static void quant_f32_to_q8_1_blk128_impl(const float* x, NcCpuActQ8_1* out, int K, bool total_bias) noexcept {
    if ((K & 127) != 0) {
        nc_quant_f32_to_q8_1_cpu(x, out, K);
        return;
    }
#if defined(NC_HAVE_AVX2_TU)
    if (nc_cpu_has_avx2()) {
        nc_quant_f32_to_q8_1_blk128_avx2_impl(x, out, K, total_bias);
        return;
    }
#endif
    const int nb = K >> 5;
    for (int b0 = 0; b0 + 4 <= nb; b0 += 4) {
        float amax = 0.0f;
        for (int j = 0; j < 128; ++j) {
            float a = std::fabs(x[b0 * 32 + j]);
            if (a > amax) amax = a;
        }
        if (amax < 1e-30f) {
            for (int j = 0; j < 4; ++j) {
                out[b0 + j].d = 0.0f;
                out[b0 + j].s = 0.0f;
                std::memset(out[b0 + j].qs, 0, 32);
            }
            continue;
        }
        const float d = amax / 127.0f;
        const float id = 127.0f / amax;
        int total_sum_q = 0;
        for (int j = 0; j < 4; ++j) {
            const float* xb = x + (b0 + j) * 32;
            int sum_q = 0;
            for (int i = 0; i < 32; ++i) {
                float r = xb[i] * id;
                if (r > 127.0f) r = 127.0f;
                if (r < -127.0f) r = -127.0f;
                int q = (int)std::nearbyintf(r);
                out[b0 + j].qs[i] = (int8_t)q;
                sum_q += q;
            }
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
}

void nc_quant_f32_to_q8_1_blk128_cpu(const float* x, NcCpuActQ8_1* out, int K) noexcept {
    quant_f32_to_q8_1_blk128_impl(x, out, K, false);
}

void nc_quant_f32_to_q8_1_blk128_total_cpu(const float* x, NcCpuActQ8_1* out, int K) noexcept {
    quant_f32_to_q8_1_blk128_impl(x, out, K, true);
}

void nc_kquant_row_multi_tok_cpu(NcQuantType qt, const uint8_t* row,
                                 const NcCpuActQ8_1* const* act_ptrs, int cnt, int K, float* out_m,
                                 bool total_bias) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (nc_cpu_has_avx2()) {
        switch (qt) {
            case NcQuantType::Q4_K: nc_q4k_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::Q6_K: nc_q6k_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::Q5_K: nc_q5k_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::Q3_K: nc_q3k_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::Q8_0: nc_q8_0_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::T3_2: nc_t3_2_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::U9_2: nc_u9_2_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::T3_2_D: nc_t3_2d_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m, total_bias); return;
            case NcQuantType::U9_2_D: nc_u9_2d_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m, total_bias); return;
            default: break;
        }
    }
#endif
    kquant_row_multi_tok_scalar(qt, row, act_ptrs, cnt, K, out_m, total_bias);
}

void nc_ternary_convert_rows_cpu(NcQuantType raw_qt, const uint8_t* raw_rows, const float* row_scales,
                                 uint8_t* dst_rows, int nrows, int K) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (nc_cpu_has_avx2() && (raw_qt == NcQuantType::T3_2 || raw_qt == NcQuantType::U9_2)) {
        nc_ternary_convert_rows_avx2_impl(raw_qt, raw_rows, row_scales, dst_rows, nrows, K);
        return;
    }
#endif
    if (raw_qt == NcQuantType::T3_2) {
        const int nb = K >> 9;
        for (int r = 0; r < nrows; ++r) {
            const float rs = row_scales ? row_scales[r] : 1.0f;
            const uint8_t* src_row = raw_rows + (size_t)r * nb * 108u;
            uint8_t* dst_row = dst_rows + (size_t)r * nb * 144u;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* src = src_row + (size_t)i * 108u;
                uint8_t* dst = dst_row + (size_t)i * 144u;
                float sc[4];
                for (int s = 0; s < 4; ++s) sc[s] = rs * nc_t3_2_grid[src[s]];
                std::memcpy(dst, sc, 16);
                uint8_t* codes = dst + 16;
                std::memset(codes, 0, 128);
                for (int s = 0; s < 4; ++s) {
                    const uint8_t* qh = src + 4 + 2 * s;
                    const uint8_t* qs = src + 12 + 24 * s;
                    for (int c = 0; c < 4; ++c) {
                        int t[32];
                        nc_dq::nc_trit_part_chunk(qs, qh, c, t);
                        for (int j = 0; j < 32; ++j) {
                            const int idx = (s * 4 + c) * 32 + j;
                            codes[idx >> 2] |= (uint8_t)((t[j] & 3) << (2 * (idx & 3)));
                        }
                    }
                }
            }
        }
    } else if (raw_qt == NcQuantType::U9_2) {
        const int nb = K >> 8;
        for (int r = 0; r < nrows; ++r) {
            const float rs = row_scales ? row_scales[r] : 1.0f;
            const uint8_t* src_row = raw_rows + (size_t)r * nb * 106u;
            uint8_t* dst_row = dst_rows + (size_t)r * nb * 136u;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* src = src_row + (size_t)i * 106u;
                uint8_t* dst = dst_row + (size_t)i * 136u;
                float sc[2];
                for (int s = 0; s < 2; ++s) sc[s] = rs * nc_t3_2_grid[src[s]];
                std::memcpy(dst, sc, 8);
                uint8_t* codes = dst + 8;
                std::memset(codes, 0, 128);
                for (int s = 0; s < 2; ++s) {
                    const uint8_t* sub = src + 2 + 52 * s;
                    const uint8_t* qha = sub + 0;
                    const uint8_t* qsa = sub + 2;
                    const uint8_t* qsb = sub + 26;
                    const uint8_t* qhb = sub + 50;
                    for (int c = 0; c < 4; ++c) {
                        int ta[32], tb[32];
                        nc_dq::nc_trit_part_chunk(qsa, qha, c, ta);
                        nc_dq::nc_trit_part_chunk(qsb, qhb, c, tb);
                        for (int j = 0; j < 32; ++j) {
                            const uint8_t code = (uint8_t)(3 * ta[j] + tb[j]);
                            const int idx = (s * 4 + c) * 32 + j;
                            if (idx & 1) codes[idx >> 1] |= (uint8_t)(code << 4);
                            else         codes[idx >> 1] |= (uint8_t)code;
                        }
                    }
                }
            }
        }
    }
}

float nc_kquant_dot_q8_1_cpu(NcQuantType qt, const uint8_t* row, const NcCpuActQ8_1* act, int K) noexcept {
    const NcCpuActQ8_1* ptrs[1] = { act };
    float out = 0.0f;
    nc_kquant_row_multi_tok_cpu(qt, row, ptrs, 1, K, &out);
    return out;
}

static int detect_physical_core_count(int fallback,
                                      std::vector<int>* out_phys_cpus = nullptr,
                                      std::vector<int>* out_ordered_cpus = nullptr,
                                      int filter_numa_node = -1) noexcept {
#if defined(__linux__)
    cpu_set_t proc_mask;
    CPU_ZERO(&proc_mask);
    const bool have_affinity = (::sched_getaffinity(0, sizeof(cpu_set_t), &proc_mask) == 0);

    DIR* dir = ::opendir("/sys/devices/system/cpu");
    if (!dir) return fallback;
    std::set<std::pair<int, int>> cores;
    std::vector<int> cpu_ids;
    struct dirent* ent = nullptr;
    while ((ent = ::readdir(dir)) != nullptr) {
        if (std::strncmp(ent->d_name, "cpu", 3) != 0) continue;
        char* endp = nullptr;
        long cpu_id = std::strtol(ent->d_name + 3, &endp, 10);
        if (endp == ent->d_name + 3 || *endp != '\0' || cpu_id < 0) continue;
        if (have_affinity && cpu_id < CPU_SETSIZE && !CPU_ISSET((int)cpu_id, &proc_mask)) continue;
        if (filter_numa_node >= 0) {
            char npath[160];
            std::snprintf(npath, sizeof(npath), "/sys/devices/system/node/node%d/cpu%ld", filter_numa_node, cpu_id);
            if (::access(npath, F_OK) != 0) continue;
        }
        cpu_ids.push_back((int)cpu_id);
    }
    ::closedir(dir);
    std::sort(cpu_ids.begin(), cpu_ids.end());
    if (out_phys_cpus) out_phys_cpus->clear();
    if (out_ordered_cpus) out_ordered_cpus->clear();
    std::vector<int> phys_list, ht_list;
    for (int cpu_id : cpu_ids) {
        char pkg_path[128], core_path[128];
        std::snprintf(pkg_path, sizeof(pkg_path), "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu_id);
        std::snprintf(core_path, sizeof(core_path), "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu_id);
        FILE* fp_pkg = std::fopen(pkg_path, "r");
        FILE* fp_core = std::fopen(core_path, "r");
        int pkg = 0, cid = -1;
        if (fp_pkg) { if (std::fscanf(fp_pkg, "%d", &pkg) != 1) pkg = 0; std::fclose(fp_pkg); }
        if (fp_core) {
            if (std::fscanf(fp_core, "%d", &cid) == 1 && cid >= 0) {
                if (cores.emplace(pkg, cid).second) {
                    phys_list.push_back(cpu_id);
                } else {
                    ht_list.push_back(cpu_id);
                }
            }
            std::fclose(fp_core);
        }
    }
    if (out_phys_cpus) *out_phys_cpus = phys_list;
    if (out_ordered_cpus) {
        *out_ordered_cpus = phys_list;
        out_ordered_cpus->insert(out_ordered_cpus->end(), ht_list.begin(), ht_list.end());
    }
    if (!cores.empty()) return static_cast<int>(cores.size());
#else
    (void)out_phys_cpus;
    (void)out_ordered_cpus;
    (void)filter_numa_node;
#endif
    return fallback;
}

CpuMxfp4Pool::CpuMxfp4Pool(int num_threads, int numa_node, int numa_part_idx, int numa_part_count)
    : numa_node_(numa_node) {
    use_avx2_ = nc_cpu_has_avx2();
    std::vector<int> phys_cpus, ordered_cpus;
    const bool auto_thr = (num_threads <= 0);
    const int avail_hc = static_cast<int>(std::thread::hardware_concurrency());
    const int phys = detect_physical_core_count(std::max(1, avail_hc), &phys_cpus, &ordered_cpus, numa_node_);
    const int eff_hc = !ordered_cpus.empty() ? static_cast<int>(ordered_cpus.size()) : avail_hc;

    if (auto_thr) {
        if (numa_node_ >= 0 && !ordered_cpus.empty()) {
            // Reserve 1 physical core (plus its HT sibling) on each socket so CUDA host dispatch,
            // HTTP request loops, and CUDA event handlers never contend with compute-bound workers.
            const size_t n_phys = phys_cpus.size();
            if (n_phys >= 4) {
                std::vector<int> filt_phys, filt_ht;
                const int reserved_phys = phys_cpus[0];
                int reserved_ht = -1;
                if (ordered_cpus.size() > n_phys) {
                    // Find HT sibling matching reserved physical core's core_id if present
                    char cpath[160];
                    std::snprintf(cpath, sizeof(cpath), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", reserved_phys);
                    if (FILE* fp = std::fopen(cpath, "r")) {
                        int a = -1, b = -1;
                        if (std::fscanf(fp, "%d,%d", &a, &b) == 2) {
                            reserved_ht = (a == reserved_phys) ? b : a;
                        }
                        std::fclose(fp);
                    }
                }
                for (int c : phys_cpus) {
                    if (c != reserved_phys) filt_phys.push_back(c);
                }
                for (size_t i = n_phys; i < ordered_cpus.size(); ++i) {
                    int c = ordered_cpus[i];
                    if (c != reserved_ht && c != reserved_phys) filt_ht.push_back(c);
                }
                phys_cpus = std::move(filt_phys);
                ordered_cpus = phys_cpus;
                ordered_cpus.insert(ordered_cpus.end(), filt_ht.begin(), filt_ht.end());
            }
            // Optional disjoint partitioning for multi-GPU sockets (eliminates lock contention in wavefront prefill).
            if (numa_part_count > 1 && numa_part_idx >= 0 && numa_part_idx < numa_part_count &&
                (int)phys_cpus.size() >= numa_part_count) {
                const size_t n_p = phys_cpus.size();
                const size_t n_ht_avail = (ordered_cpus.size() > n_p) ? (ordered_cpus.size() - n_p) : 0;
                const size_t p0 = (n_p * (size_t)numa_part_idx) / (size_t)numa_part_count;
                const size_t p1 = (n_p * (size_t)(numa_part_idx + 1)) / (size_t)numa_part_count;
                const size_t h0 = (n_ht_avail * (size_t)numa_part_idx) / (size_t)numa_part_count;
                const size_t h1 = (n_ht_avail * (size_t)(numa_part_idx + 1)) / (size_t)numa_part_count;
                std::vector<int> part_phys(phys_cpus.begin() + (ptrdiff_t)p0, phys_cpus.begin() + (ptrdiff_t)p1);
                std::vector<int> part_ord = part_phys;
                if (h1 > h0) {
                    part_ord.insert(part_ord.end(),
                                    ordered_cpus.begin() + (ptrdiff_t)(n_p + h0),
                                    ordered_cpus.begin() + (ptrdiff_t)(n_p + h1));
                }
                phys_cpus = std::move(part_phys);
                ordered_cpus = std::move(part_ord);
            }
            const int avail_phys = std::max(1, static_cast<int>(phys_cpus.size()));
            const char* env_ht = std::getenv("STRATA_NC_CPU_HT");
            const bool disable_ht = (env_ht != nullptr && std::atoi(env_ht) == 0);
            // Default: create HT sibling workers so small-batch decode (T<=3, incl. MTP verify)
            // can use them, but keep them parked in kernel sleep for larger batches/prefill where
            // physical cores alone saturate DDR4 bandwidth better.
            num_threads_ = (disable_ht || numa_part_count > 1)
                ? avail_phys
                : std::max(1, static_cast<int>(ordered_cpus.size()));
            prefill_threads_ = avail_phys;
        } else {
            // Reserve 1 physical core (and its HT sibling) on each socket for CUDA dispatch & OS
            // when we have >= 8 physical cores across dual/single sockets.
            if (!phys_cpus.empty() && phys >= 8 && eff_hc >= 2 * phys) {
                const int per_sock = phys / 2;
                const int res0 = phys_cpus[0];
                const int res1 = phys_cpus[(size_t)per_sock];
                std::vector<int> f_phys, f_ht;
                for (int c : phys_cpus) {
                    if (c != res0 && c != res1) f_phys.push_back(c);
                }
                for (size_t i = phys_cpus.size(); i < ordered_cpus.size(); ++i) {
                    int c = ordered_cpus[i];
                    if (c != res0 + phys && c != res1 + phys) f_ht.push_back(c);
                }
                if (f_phys.size() >= 4) {
                    phys_cpus = std::move(f_phys);
                    ordered_cpus = phys_cpus;
                    ordered_cpus.insert(ordered_cpus.end(), f_ht.begin(), f_ht.end());
                }
            }
            const int avail_phys = !phys_cpus.empty() ? static_cast<int>(phys_cpus.size()) : std::max(1, phys - 2);
            const int avail_ord  = !ordered_cpus.empty() ? static_cast<int>(ordered_cpus.size()) : std::max(1, eff_hc - 2);
            num_threads_ = std::max(1, avail_ord);
            prefill_threads_ = std::max(1, std::min(num_threads_, avail_phys));
        }
    } else {
        if (numa_node_ >= 0 && !ordered_cpus.empty()) {
            num_threads_ = std::max(1, std::min(num_threads, static_cast<int>(ordered_cpus.size())));
        } else {
            num_threads_ = std::max(1, num_threads);
        }
        prefill_threads_ = num_threads_;
    }
    if (const char* env_at = std::getenv("STRATA_NC_AUTO_THREADS"); env_at && *env_at && std::atoi(env_at) != 0) {
        static const maya::opt::AutoBenchThreadsResult br = maya::opt::auto_bench_cpu_threads();
        if (br.best_threads > 0) {
            const int target = (numa_node_ >= 0 && numa_part_count > 1)
                ? std::max(1, br.best_threads / std::max(1, numa_part_count))
                : br.best_threads;
            prefill_threads_ = std::max(1, std::min(num_threads_, target));
            if (numa_node_ < 0 && auto_thr) num_threads_ = std::max(prefill_threads_, std::min(num_threads_, target));
            std::fprintf(stderr, "[nc] STRATA_NC_AUTO_THREADS=1: node=%d picked prefill=%d pool=%d (%.2f / %.2f GB/s)\n",
                         numa_node_, prefill_threads_, num_threads_, br.best_gbps, br.peak_gbps);
        }
    }
    if (const char* env_pf = std::getenv("STRATA_NC_PREFILL_THREADS")) {
        int pf = std::atoi(env_pf);
        if (pf > 0) prefill_threads_ = std::min(num_threads_, pf);
    }
    if (const char* env_spin = std::getenv("STRATA_NC_CPU_SPIN_US")) {
        spin_us_ = std::max(0, std::atoi(env_spin));
    }
#if defined(__linux__)
    const bool use_node_pin = (numa_node_ >= 0 && !ordered_cpus.empty());
    const bool use_global_pin = (!use_node_pin && auto_thr && !ordered_cpus.empty() &&
                                 (int)ordered_cpus.size() >= num_threads_);
    if (use_node_pin || use_global_pin) {
        numa_bind_cpus_ = ordered_cpus;
    }
#endif
    worker_done_ = std::vector<WorkerSlot>(static_cast<size_t>(num_threads_));
    workers_.reserve(static_cast<size_t>(num_threads_ - 1));
    for (int t = 1; t < num_threads_; ++t) {
        workers_.emplace_back([this, t]() { worker_loop(t); });
#if defined(__linux__)
        if (use_node_pin || use_global_pin) {
            int cpu_id = ordered_cpus[static_cast<size_t>(t) % ordered_cpus.size()];
            if (cpu_id >= 0 && cpu_id < CPU_SETSIZE) {
                cpu_set_t one;
                CPU_ZERO(&one);
                CPU_SET(cpu_id, &one);
                (void)::pthread_setaffinity_np(workers_.back().native_handle(), sizeof(cpu_set_t), &one);
            }
        }
#endif
    }
    async_thread_ = std::thread([this]() { async_loop(); });
#if defined(__linux__)
    if (use_node_pin || use_global_pin) {
        int cpu_id = ordered_cpus[0];
        if (cpu_id >= 0 && cpu_id < CPU_SETSIZE) {
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(cpu_id, &one);
            (void)::pthread_setaffinity_np(async_thread_.native_handle(), sizeof(cpu_set_t), &one);
        }
    }
#endif
}

CpuMxfp4Pool::~CpuMxfp4Pool() {
    wait_groups_async();
    stop_.store(true, std::memory_order_seq_cst);
    {
        std::lock_guard<std::mutex> lk(ht_mu_);
        ht_sleeping_ = false;
    }
    ht_cv_.notify_all();
    epoch_.fetch_add(1, std::memory_order_seq_cst);
    async_epoch_.fetch_add(1, std::memory_order_seq_cst);
    {
        std::lock_guard<std::mutex> lk(idle_mu_);
        idle_cv_.notify_all();
    }
    {
        std::lock_guard<std::mutex> alk(async_mu_);
        async_cv_.notify_all();
    }
    if (async_thread_.joinable()) async_thread_.join();
    for (auto& w : workers_) if (w.joinable()) w.join();
}

void CpuMxfp4Pool::wake_idle() {
    if (idle_sleepers_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(idle_mu_);
        idle_cv_.notify_all();
    }
}

void CpuMxfp4Pool::async_loop() {
#if defined(__linux__) && defined(SYS_set_mempolicy)
    if (numa_node_ >= 0 && numa_node_ < 256) {
        unsigned long bmask[4] = {};
        const size_t wi = static_cast<size_t>(numa_node_) / (sizeof(unsigned long) * 8);
        const size_t bi = static_cast<size_t>(numa_node_) % (sizeof(unsigned long) * 8);
        if (wi < 4) {
            bmask[wi] = (1ul << bi);
            (void)::syscall(SYS_set_mempolicy, 2 /* MPOL_BIND */, bmask, (unsigned long)(sizeof(bmask) * 8));
        }
    }
#endif
    uint64_t seen = 0;
    while (true) {
        uint64_t cur = async_epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            if (seen > 0 && spin_us_ > 0) {
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us_);
                do {
                    for (int s = 0; s < 64; ++s) {
                        cur = async_epoch_.load(std::memory_order_acquire);
                        if (cur != seen || stop_.load(std::memory_order_acquire)) break;
                        cpu_relax();
                    }
                    if (cur != seen || stop_.load(std::memory_order_acquire)) break;
                } while (std::chrono::steady_clock::now() < deadline);
            }
            if (cur == seen && !stop_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(async_mu_);
                async_sleeping_.store(1, std::memory_order_seq_cst);
                async_cv_.wait(lk, [&]() {
                    return stop_.load(std::memory_order_acquire) ||
                           async_epoch_.load(std::memory_order_seq_cst) != seen;
                });
                async_sleeping_.store(0, std::memory_order_relaxed);
                cur = async_epoch_.load(std::memory_order_acquire);
            }
        }
        seen = cur;
        if (stop_.load(std::memory_order_acquire)) break;
        run_groups(async_groups_, async_n_groups_, async_latent_all_, async_out_,
                   async_n_tokens_, async_latent_dim_, async_inter_dim_, async_clamp_);
        async_done_.store(true, std::memory_order_release);
    }
}

void CpuMxfp4Pool::start_groups_async(const CpuExpertGroup* groups, int n_groups,
                                      const float* latent_in_all, float* out_accum, int n_tokens,
                                      int latent_dim, int inter_dim, float clamp_scale) {
    if (n_groups <= 0) {
        async_done_.store(true, std::memory_order_release);
        return;
    }
    async_groups_ = groups;
    async_n_groups_ = n_groups;
    async_latent_all_ = latent_in_all;
    async_out_ = out_accum;
    async_n_tokens_ = n_tokens;
    async_latent_dim_ = latent_dim;
    async_inter_dim_ = inter_dim;
    async_clamp_ = clamp_scale;
    async_done_.store(false, std::memory_order_release);
    async_epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (async_sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(async_mu_);
        async_cv_.notify_one();
    }
}

void CpuMxfp4Pool::wait_groups_async() {
    while (!async_done_.load(std::memory_order_acquire)) {
        for (int spin = 0; spin < 1000; ++spin) {
            if (async_done_.load(std::memory_order_acquire)) return;
            cpu_relax();
        }
        std::this_thread::yield();
    }
}

void CpuMxfp4Pool::worker_loop(int tid) {
    uint64_t seen = 0;
    while (true) {
        uint64_t cur = epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            // Never sleep on a futex while a run_groups() call is mid-flight (phase_ >= 0):
            // inter-phase skew across 26+ cores easily exceeds 10 us, and falling into idle_cv_.wait
            // mid-call adds ~150-200 us of futex sleep/wake latency per layer!
            for (int spin = 0; spin < 20000 && phase_.load(std::memory_order_acquire) >= 0; ++spin) {
                cur = epoch_.load(std::memory_order_acquire);
                if (cur != seen || stop_.load(std::memory_order_acquire)) break;
                cpu_relax();
            }
            if (cur == seen && seen > 0 && spin_us_ > 0 && !stop_.load(std::memory_order_acquire)) {
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us_);
                do {
                    for (int s = 0; s < 64; ++s) {
                        cur = epoch_.load(std::memory_order_acquire);
                        if (cur != seen || stop_.load(std::memory_order_acquire)) break;
                        cpu_relax();
                    }
                    if (cur != seen || stop_.load(std::memory_order_acquire)) break;
                } while (std::chrono::steady_clock::now() < deadline);
            }
            if (cur == seen && !stop_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(idle_mu_);
                idle_sleepers_.fetch_add(1, std::memory_order_seq_cst);
                idle_cv_.wait(lk, [&]() {
                    return stop_.load(std::memory_order_acquire) ||
                           epoch_.load(std::memory_order_seq_cst) != seen;
                });
                idle_sleepers_.fetch_sub(1, std::memory_order_relaxed);
                cur = epoch_.load(std::memory_order_acquire);
            }
        }
        seen = cur;
        if (stop_.load(std::memory_order_acquire)) break;
        if (tid >= prefill_threads_ && ht_want_sleep_.load(std::memory_order_acquire)) {
            worker_done_[static_cast<size_t>(tid)].done_epoch.store(cur, std::memory_order_release);
            {
                std::unique_lock<std::mutex> lk(ht_mu_);
                ht_cv_.wait(lk, [&]() { return stop_.load(std::memory_order_acquire) || !ht_sleeping_; });
            }
            if (stop_.load(std::memory_order_acquire)) break;
            seen = epoch_.load(std::memory_order_acquire);
            ht_ready_.fetch_add(1, std::memory_order_release);
            continue;
        }
        run_single_range(tid);
        worker_done_[static_cast<size_t>(tid)].done_epoch.store(cur, std::memory_order_release);
    }
}

void CpuMxfp4Pool::run_single_range(int tid) {
    const int p = phase_.load(std::memory_order_relaxed);
    const int n_groups = cur_n_groups_;
    const int H = cur_latent_dim_;
    const int I = cur_inter_dim_;
    const size_t w1_pstride = static_cast<size_t>(H >> 1);
    const size_t w1_sstride = static_cast<size_t>(H >> 5);
    const size_t w2_pstride = static_cast<size_t>(I >> 1);
    const size_t w2_sstride = static_cast<size_t>(I >> 5);
    const size_t q8_per_H = static_cast<size_t>(H >> 6);
    const size_t q8_per_I = static_cast<size_t>(I >> 6);

    if (p == 0) {
#if defined(NC_HAVE_AVX2_TU)
        if (cur_direct_t1_decoded_) {
            const int q_per_g = I >> 2;
            const int total_q = n_groups * q_per_g;
            const int q0 = (int)((int64_t)tid * total_q / cur_active_);
            const int q1 = (int)((int64_t)(tid + 1) * total_q / cur_active_);
            const size_t dg_per_H = static_cast<size_t>(H >> 7);
            for (int q = q0; q < q1; ) {
                const int g_i = q / q_per_g;
                const int rq0 = q % q_per_g;
                const int rq1 = std::min(q_per_g, rq0 + (q1 - q));
                const auto& grp = cur_groups_[g_i];
                const bool is_u9 = (grp.w1_qtype == NcQuantType::U9_2_D);
                const size_t rb = is_u9 ? (static_cast<size_t>(H >> 8) * 136u)
                                        : (static_cast<size_t>(H >> 9) * 144u);
                const NcCpuActDeint128* ax = (is_u9 ? deint_u9_x_.data() : deint_t3_x_.data()) +
                                             static_cast<size_t>(grp.token_idx[0]) * dg_per_H;
                float* dst = inter_buf_.data() + static_cast<size_t>(grp_inter_off_[g_i]) * I;
                const int r0 = rq0 << 2;
                const int r1 = rq1 << 2;
                if (is_u9) {
                    for (int r = r0; r < r1; r += 4) {
                        nc_u9_2d_gemv_4rows_deint_avx2_impl(grp.w1_packed + static_cast<size_t>(r) * rb, rb, ax, H, dst + r);
                    }
                } else {
                    for (int r = r0; r < r1; r += 4) {
                        nc_t3_2d_gemv_4rows_deint_avx2_impl(grp.w1_packed + static_cast<size_t>(r) * rb, rb, ax, H, dst + r);
                    }
                }
                clamped_relu2_vec(true, dst + r0, r1 - r0, cur_clamp_);
                q += (rq1 - rq0);
            }
            return;
        }
        if (cur_all_decoded_ && (I & 3) == 0) {
            const int q_per_g = I >> 2;
            const int total_q = n_groups * q_per_g;
            const int q0 = (int)((int64_t)tid * total_q / cur_active_);
            const int q1 = (int)((int64_t)(tid + 1) * total_q / cur_active_);
            const size_t dg_per_H = static_cast<size_t>(H >> 7);
            const NcCpuActDeint128* act_ptrs[NC_CPU_MAX_GROUP_TOKS];
            float om[NC_CPU_MAX_GROUP_TOKS];
            for (int q = q0; q < q1; ) {
                const int g_i = q / q_per_g;
                const int rq0 = q % q_per_g;
                const int rq1 = std::min(q_per_g, rq0 + (q1 - q));
                const auto& grp = cur_groups_[g_i];
                const int cnt = grp.count;
                const int ioff = grp_inter_off_[g_i];
                const bool is_u9 = (grp.w1_qtype == NcQuantType::U9_2_D);
                const size_t rb = is_u9 ? (static_cast<size_t>(H >> 8) * 136u)
                                        : (static_cast<size_t>(H >> 9) * 144u);
                const NcCpuActDeint128* base_ax = is_u9 ? deint_u9_x_.data() : deint_t3_x_.data();
                const int r0 = rq0 << 2;
                const int r1 = rq1 << 2;
                if (cnt == 1) {
                    const NcCpuActDeint128* ax = base_ax + static_cast<size_t>(grp.token_idx[0]) * dg_per_H;
                    float* dst = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                    if (is_u9) {
                        for (int r = r0; r < r1; r += 4)
                            nc_u9_2d_gemv_4rows_deint_avx2_impl(grp.w1_packed + static_cast<size_t>(r) * rb, rb, ax, H, dst + r);
                    } else {
                        for (int r = r0; r < r1; r += 4)
                            nc_t3_2d_gemv_4rows_deint_avx2_impl(grp.w1_packed + static_cast<size_t>(r) * rb, rb, ax, H, dst + r);
                    }
                    clamped_relu2_vec(true, dst + r0, r1 - r0, cur_clamp_);
                } else if (cnt == 2) {
                    const NcCpuActDeint128* ax0 = base_ax + static_cast<size_t>(grp.token_idx[0]) * dg_per_H;
                    const NcCpuActDeint128* ax1 = base_ax + static_cast<size_t>(grp.token_idx[1]) * dg_per_H;
                    float* dst0 = inter_buf_.data() + static_cast<size_t>(ioff + 0) * I;
                    float* dst1 = inter_buf_.data() + static_cast<size_t>(ioff + 1) * I;
                    if (is_u9) {
                        for (int r = r0; r < r1; r += 2)
                            nc_u9_2d_gemv_2rows_2tok_deint_avx2_impl(grp.w1_packed + static_cast<size_t>(r) * rb, rb, ax0, ax1, H, dst0 + r, dst1 + r);
                    } else {
                        for (int r = r0; r < r1; r += 2)
                            nc_t3_2d_gemv_2rows_2tok_deint_avx2_impl(grp.w1_packed + static_cast<size_t>(r) * rb, rb, ax0, ax1, H, dst0 + r, dst1 + r);
                    }
                    clamped_relu2_vec(true, dst0 + r0, r1 - r0, cur_clamp_);
                    clamped_relu2_vec(true, dst1 + r0, r1 - r0, cur_clamp_);
                } else if (cnt == 3) {
                    const NcCpuActDeint128* ax0 = base_ax + static_cast<size_t>(grp.token_idx[0]) * dg_per_H;
                    const NcCpuActDeint128* ax1 = base_ax + static_cast<size_t>(grp.token_idx[1]) * dg_per_H;
                    const NcCpuActDeint128* ax2 = base_ax + static_cast<size_t>(grp.token_idx[2]) * dg_per_H;
                    float* dst0 = inter_buf_.data() + static_cast<size_t>(ioff + 0) * I;
                    float* dst1 = inter_buf_.data() + static_cast<size_t>(ioff + 1) * I;
                    float* dst2 = inter_buf_.data() + static_cast<size_t>(ioff + 2) * I;
                    if (is_u9) {
                        for (int r = r0; r < r1; r += 2)
                            nc_u9_2d_gemv_2rows_3tok_deint_avx2_impl(grp.w1_packed + static_cast<size_t>(r) * rb, rb, ax0, ax1, ax2, H, dst0 + r, dst1 + r, dst2 + r);
                    } else {
                        for (int r = r0; r < r1; r += 2)
                            nc_t3_2d_gemv_2rows_3tok_deint_avx2_impl(grp.w1_packed + static_cast<size_t>(r) * rb, rb, ax0, ax1, ax2, H, dst0 + r, dst1 + r, dst2 + r);
                    }
                    clamped_relu2_vec(true, dst0 + r0, r1 - r0, cur_clamp_);
                    clamped_relu2_vec(true, dst1 + r0, r1 - r0, cur_clamp_);
                    clamped_relu2_vec(true, dst2 + r0, r1 - r0, cur_clamp_);
                } else {
                    for (int m = 0; m < cnt; ++m) act_ptrs[m] = base_ax + static_cast<size_t>(grp.token_idx[m]) * dg_per_H;
                    for (int r = r0; r < r1; ++r) {
                        if (is_u9) nc_u9_2d_row_multi_tok_deint_avx2_impl(grp.w1_packed + static_cast<size_t>(r) * rb, act_ptrs, cnt, H, om);
                        else       nc_t3_2d_row_multi_tok_deint_avx2_impl(grp.w1_packed + static_cast<size_t>(r) * rb, act_ptrs, cnt, H, om);
                        for (int m = 0; m < cnt; ++m) inter_buf_[static_cast<size_t>(ioff + m) * I + r] = om[m];
                    }
                    for (int m = 0; m < cnt; ++m) {
                        clamped_relu2_vec(true, inter_buf_.data() + static_cast<size_t>(ioff + m) * I + r0,
                                          r1 - r0, cur_clamp_);
                    }
                }
                q += (rq1 - rq0);
            }
            return;
        }
#endif
        if (cur_direct_t1_) {
            if (use_mxfp4_q8_ && (I & 31) == 0) {
                const int b32_per_g = I >> 5;
                const int total_b = n_groups * b32_per_g;
                const int b0 = (int)((int64_t)tid * total_b / cur_active_);
                const int b1 = (int)((int64_t)(tid + 1) * total_b / cur_active_);
                const size_t kq_per_H = static_cast<size_t>(H >> 5);
                const size_t kq_per_I = static_cast<size_t>(I >> 5);
                for (int bi = b0; bi < b1; ) {
                    const int g_i = bi / b32_per_g;
                    const int rb0 = bi % b32_per_g;
                    const int rb1 = std::min(b32_per_g, rb0 + (b1 - bi));
                    const auto& grp = cur_groups_[g_i];
                    const NcCpuActQ8_1* xq = kq_x_q8_.data() + static_cast<size_t>(grp.token_idx[0]) * kq_per_H;
                    float* dst = inter_buf_.data() + static_cast<size_t>(grp_inter_off_[g_i]) * I;
                    const int r0 = rb0 << 5;
                    const int r1 = rb1 << 5;
                    for (int r = r0; r < r1; r += 4) {
                        mxfp4_gemv_4rows_q8(
                            use_avx2_,
                            grp.w1_packed + static_cast<size_t>(r) * w1_pstride, w1_pstride,
                            grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, w1_sstride,
                            xq, H, dst + r);
                    }
                    clamped_relu2_vec(use_avx2_, dst + r0, r1 - r0, cur_clamp_);
                    nc_quant_f32_to_q8_1_cpu(
                        dst + r0,
                        kq_inter_q8_.data() + static_cast<size_t>(grp_inter_off_[g_i]) * kq_per_I + (size_t)rb0,
                        r1 - r0);
                    bi += (rb1 - rb0);
                }
                return;
            }
            const int q_per_g = I >> 2;
            const int total_q = n_groups * q_per_g;
            const int q0 = (int)((int64_t)tid * total_q / cur_active_);
            const int q1 = (int)((int64_t)(tid + 1) * total_q / cur_active_);
            for (int q = q0; q < q1; ) {
                const int g_i = q / q_per_g;
                const int rq0 = q % q_per_g;
                const int rq1 = std::min(q_per_g, rq0 + (q1 - q));
                const auto& grp = cur_groups_[g_i];
                const float* x = cur_latent_all_ + static_cast<size_t>(grp.token_idx[0]) * H;
                float* dst = inter_buf_.data() + static_cast<size_t>(grp_inter_off_[g_i]) * I;
                for (int rq = rq0; rq < rq1; ++rq) {
                    const int r = rq << 2;
                    mxfp4_gemv_4rows(
                        use_avx2_,
                        grp.w1_packed + static_cast<size_t>(r) * w1_pstride, w1_pstride,
                        grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, w1_sstride,
                        x, H, dst + r);
                }
                clamped_relu2_vec(use_avx2_, dst + (rq0 << 2), (rq1 - rq0) << 2, cur_clamp_);
                q += (rq1 - rq0);
            }
            return;
        }
        if (cur_all_mxfp4_) {
            if (use_mxfp4_q8_ && (I & 31) == 0) {
                const int b32_per_g = I >> 5;
                const int total_b = n_groups * b32_per_g;
                const int b0 = (int)((int64_t)tid * total_b / cur_active_);
                const int b1 = (int)((int64_t)(tid + 1) * total_b / cur_active_);
                const size_t kq_per_H = static_cast<size_t>(H >> 5);
                const size_t kq_per_I = static_cast<size_t>(I >> 5);
                const NcCpuActQ8_1* act_ptrs[NC_CPU_MAX_GROUP_TOKS];
                float om[NC_CPU_MAX_GROUP_TOKS];
                for (int bi = b0; bi < b1; ) {
                    const int g_i = bi / b32_per_g;
                    const int rb0 = bi % b32_per_g;
                    const int rb1 = std::min(b32_per_g, rb0 + (b1 - bi));
                    const auto& grp = cur_groups_[g_i];
                    const int cnt = grp.count;
                    const int ioff = grp_inter_off_[g_i];
                    const int r0 = rb0 << 5;
                    const int r1 = rb1 << 5;
                    if (cnt == 1) {
                        const NcCpuActQ8_1* xq = kq_x_q8_.data() + static_cast<size_t>(grp.token_idx[0]) * kq_per_H;
                        float* dst = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                        for (int r = r0; r < r1; r += 4) {
                            mxfp4_gemv_4rows_q8(
                                use_avx2_,
                                grp.w1_packed + static_cast<size_t>(r) * w1_pstride, w1_pstride,
                                grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, w1_sstride,
                                xq, H, dst + r);
                        }
                        clamped_relu2_vec(use_avx2_, dst + r0, r1 - r0, cur_clamp_);
                        nc_quant_f32_to_q8_1_cpu(
                            dst + r0,
                            kq_inter_q8_.data() + static_cast<size_t>(ioff) * kq_per_I + (size_t)rb0,
                            r1 - r0);
                    } else {
                        for (int m = 0; m < cnt; ++m) {
                            act_ptrs[m] = kq_x_q8_.data() + static_cast<size_t>(grp.token_idx[m]) * kq_per_H;
                        }
                        for (int r = r0; r < r1; ++r) {
                            mxfp4_row_multi_tok_q8(
                                use_avx2_,
                                grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                                grp.w1_scale  + static_cast<size_t>(r) * w1_sstride,
                                act_ptrs, cnt, H, om);
                            for (int m = 0; m < cnt; ++m) {
                                inter_buf_[static_cast<size_t>(ioff + m) * I + r] = om[m];
                            }
                        }
                        for (int m = 0; m < cnt; ++m) {
                            float* dst = inter_buf_.data() + static_cast<size_t>(ioff + m) * I + r0;
                            clamped_relu2_vec(use_avx2_, dst, r1 - r0, cur_clamp_);
                            nc_quant_f32_to_q8_1_cpu(
                                dst,
                                kq_inter_q8_.data() + static_cast<size_t>(ioff + m) * kq_per_I + (size_t)rb0,
                                r1 - r0);
                        }
                    }
                    bi += (rb1 - rb0);
                }
                return;
            }
            const int q_per_g = I >> 2;
            const int total_q = n_groups * q_per_g;
            const int q0 = (int)((int64_t)tid * total_q / cur_active_);
            const int q1 = (int)((int64_t)(tid + 1) * total_q / cur_active_);
            const float* x_ptrs[NC_CPU_MAX_GROUP_TOKS];
            float om[NC_CPU_MAX_GROUP_TOKS];
            for (int q = q0; q < q1; ) {
                const int g_i = q / q_per_g;
                const int rq0 = q % q_per_g;
                const int rq1 = std::min(q_per_g, rq0 + (q1 - q));
                const auto& grp = cur_groups_[g_i];
                const int cnt = grp.count;
                const int ioff = grp_inter_off_[g_i];
                const int r0 = rq0 << 2;
                const int r1 = rq1 << 2;
                if (cnt == 1) {
                    const float* x = cur_latent_all_ + static_cast<size_t>(grp.token_idx[0]) * H;
                    float* dst = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                    for (int r = r0; r < r1; r += 4) {
                        mxfp4_gemv_4rows(
                            use_avx2_,
                            grp.w1_packed + static_cast<size_t>(r) * w1_pstride, w1_pstride,
                            grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, w1_sstride,
                            x, H, dst + r);
                    }
                    clamped_relu2_vec(use_avx2_, dst + r0, r1 - r0, cur_clamp_);
                } else if (cnt == 2 && use_avx2_) {
#if defined(NC_HAVE_AVX2_TU)
                    const float* x0 = cur_latent_all_ + static_cast<size_t>(grp.token_idx[0]) * H;
                    const float* x1 = cur_latent_all_ + static_cast<size_t>(grp.token_idx[1]) * H;
                    float* d0 = inter_buf_.data() + static_cast<size_t>(ioff + 0) * I;
                    float* d1 = inter_buf_.data() + static_cast<size_t>(ioff + 1) * I;
                    for (int r = r0; r < r1; r += 2) {
                        nc_mxfp4_gemv_2rows_2tok_f32_avx2_impl(
                            grp.w1_packed + static_cast<size_t>(r) * w1_pstride, w1_pstride,
                            grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, w1_sstride,
                            x0, x1, H, d0 + r, d1 + r);
                    }
                    clamped_relu2_vec(use_avx2_, d0 + r0, r1 - r0, cur_clamp_);
                    clamped_relu2_vec(use_avx2_, d1 + r0, r1 - r0, cur_clamp_);
#endif
                } else if (cnt == 3 && use_avx2_) {
#if defined(NC_HAVE_AVX2_TU)
                    const float* x0 = cur_latent_all_ + static_cast<size_t>(grp.token_idx[0]) * H;
                    const float* x1 = cur_latent_all_ + static_cast<size_t>(grp.token_idx[1]) * H;
                    const float* x2 = cur_latent_all_ + static_cast<size_t>(grp.token_idx[2]) * H;
                    float* d0 = inter_buf_.data() + static_cast<size_t>(ioff + 0) * I;
                    float* d1 = inter_buf_.data() + static_cast<size_t>(ioff + 1) * I;
                    float* d2 = inter_buf_.data() + static_cast<size_t>(ioff + 2) * I;
                    for (int r = r0; r < r1; r += 2) {
                        nc_mxfp4_gemv_2rows_3tok_f32_avx2_impl(
                            grp.w1_packed + static_cast<size_t>(r) * w1_pstride, w1_pstride,
                            grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, w1_sstride,
                            x0, x1, x2, H, d0 + r, d1 + r, d2 + r);
                    }
                    clamped_relu2_vec(use_avx2_, d0 + r0, r1 - r0, cur_clamp_);
                    clamped_relu2_vec(use_avx2_, d1 + r0, r1 - r0, cur_clamp_);
                    clamped_relu2_vec(use_avx2_, d2 + r0, r1 - r0, cur_clamp_);
#endif
                } else {
                    for (int m = 0; m < cnt; ++m) x_ptrs[m] = cur_latent_all_ + static_cast<size_t>(grp.token_idx[m]) * H;
                    for (int r = r0; r < r1; ++r) {
                        mxfp4_row_multi_tok(
                            use_avx2_,
                            grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                            grp.w1_scale  + static_cast<size_t>(r) * w1_sstride,
                            x_ptrs, cnt, H, om);
                        for (int m = 0; m < cnt; ++m) {
                            inter_buf_[static_cast<size_t>(ioff + m) * I + r] = om[m];
                        }
                    }
                    for (int m = 0; m < cnt; ++m) {
                        clamped_relu2_vec(use_avx2_, inter_buf_.data() + static_cast<size_t>(ioff + m) * I + r0,
                                          r1 - r0, cur_clamp_);
                    }
                }
                q += (rq1 - rq0);
            }
            return;
        }
        constexpr int TILE = 64;
        const int tiles_per_grp = (I + TILE - 1) / TILE;
        const int total_work = n_groups * tiles_per_grp;
        while (true) {
            int w = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (w >= total_work) break;
            int g_i = w / tiles_per_grp;
            int r0  = (w % tiles_per_grp) * TILE;
            int r1  = std::min(r0 + TILE, I);
            const auto& grp = cur_groups_[g_i];
            const int cnt = grp.count;
            const int ioff = grp_inter_off_[g_i];

            if (grp.fmt == ExpertFmt::BF16) {
                const size_t row_bytes = static_cast<size_t>(H) * 2u;
                for (int m = 0; m < cnt; ++m) {
                    const float* x = cur_latent_all_ + static_cast<size_t>(grp.token_idx[m]) * H;
                    float* dst = inter_buf_.data() + static_cast<size_t>(ioff + m) * I;
                    for (int r = r0; r < r1; ++r) {
                        dst[r] = clamped_relu2_scalar(
                            bf16_dot_row_f32(grp.w1_packed + static_cast<size_t>(r) * row_bytes, x, H),
                            cur_clamp_);
                    }
                }
            } else if (grp.fmt == ExpertFmt::MXFP4) {
                if (use_mxfp4_q8_) {
                    const size_t kq_per_H = static_cast<size_t>(H >> 5);
                    if (cnt == 1) {
                        const NcCpuActQ8_1* xq = kq_x_q8_.data() + static_cast<size_t>(grp.token_idx[0]) * kq_per_H;
                        float* dst = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                        int r = r0;
                        for (; r + 3 < r1; r += 4) {
                            mxfp4_gemv_4rows_q8(
                                use_avx2_,
                                grp.w1_packed + static_cast<size_t>(r) * w1_pstride, w1_pstride,
                                grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, w1_sstride,
                                xq, H, dst + r);
                        }
                        for (; r < r1; ++r) {
                            dst[r] = mxfp4_dot_f32_avx2(grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                                                        grp.w1_scale  + static_cast<size_t>(r) * w1_sstride,
                                                        cur_latent_all_ + static_cast<size_t>(grp.token_idx[0]) * H, H);
                        }
                        clamped_relu2_vec(use_avx2_, dst + r0, r1 - r0, cur_clamp_);
                    } else {
                        const NcCpuActQ8_1* act_ptrs[NC_CPU_MAX_GROUP_TOKS];
                        for (int m = 0; m < cnt; ++m) {
                            act_ptrs[m] = kq_x_q8_.data() + static_cast<size_t>(grp.token_idx[m]) * kq_per_H;
                        }
                        float om[NC_CPU_MAX_GROUP_TOKS];
                        for (int r = r0; r < r1; ++r) {
                            mxfp4_row_multi_tok_q8(
                                use_avx2_,
                                grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                                grp.w1_scale  + static_cast<size_t>(r) * w1_sstride,
                                act_ptrs, cnt, H, om);
                            for (int m = 0; m < cnt; ++m) {
                                inter_buf_[static_cast<size_t>(ioff + m) * I + r] = clamped_relu2_scalar(om[m], cur_clamp_);
                            }
                        }
                    }
                } else if (cnt == 1) {
                    const float* x = cur_latent_all_ + static_cast<size_t>(grp.token_idx[0]) * H;
                    float* dst = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                    int r = r0;
                    for (; r + 3 < r1; r += 4) {
                        mxfp4_gemv_4rows(
                            use_avx2_,
                            grp.w1_packed + static_cast<size_t>(r) * w1_pstride, w1_pstride,
                            grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, w1_sstride,
                            x, H, dst + r);
                    }
                    for (; r < r1; ++r) {
                        dst[r] = mxfp4_dot_f32_avx2(grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                                                    grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, x, H);
                    }
                    clamped_relu2_vec(use_avx2_, dst + r0, r1 - r0, cur_clamp_);
                } else {
                    const float* x_ptrs[NC_CPU_MAX_GROUP_TOKS];
                    for (int m = 0; m < cnt; ++m) x_ptrs[m] = cur_latent_all_ + static_cast<size_t>(grp.token_idx[m]) * H;
                    float om[NC_CPU_MAX_GROUP_TOKS];
                    for (int r = r0; r < r1; ++r) {
                        mxfp4_row_multi_tok(
                            use_avx2_,
                            grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                            grp.w1_scale  + static_cast<size_t>(r) * w1_sstride,
                            x_ptrs, cnt, H, om);
                        for (int m = 0; m < cnt; ++m) {
                            inter_buf_[static_cast<size_t>(ioff + m) * I + r] = clamped_relu2_scalar(om[m], cur_clamp_);
                        }
                    }
                }
            } else if (grp.fmt == ExpertFmt::KQUANT) {
#if defined(NC_HAVE_AVX2_TU)
                if (cur_all_decoded_) {
                    const bool is_u9 = (grp.w1_qtype == NcQuantType::U9_2_D);
                    const size_t rb = is_u9 ? (static_cast<size_t>(H >> 8) * 136u)
                                            : (static_cast<size_t>(H >> 9) * 144u);
                    const size_t dg_per_H = static_cast<size_t>(H >> 7);
                    const NcCpuActDeint128* base_ax = is_u9 ? deint_u9_x_.data() : deint_t3_x_.data();
                    if (cnt == 1) {
                        const NcCpuActDeint128* ax = base_ax + static_cast<size_t>(grp.token_idx[0]) * dg_per_H;
                        float* dst = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                        int r = r0;
                        if (is_u9) {
                            for (; r + 3 < r1; r += 4)
                                nc_u9_2d_gemv_4rows_deint_avx2_impl(grp.w1_packed + static_cast<size_t>(r) * rb, rb, ax, H, dst + r);
                            for (; r < r1; ++r) {
                                const NcCpuActDeint128* p1[1] = { ax };
                                nc_u9_2d_row_multi_tok_deint_avx2_impl(grp.w1_packed + static_cast<size_t>(r) * rb, p1, 1, H, dst + r);
                            }
                        } else {
                            for (; r + 3 < r1; r += 4)
                                nc_t3_2d_gemv_4rows_deint_avx2_impl(grp.w1_packed + static_cast<size_t>(r) * rb, rb, ax, H, dst + r);
                            for (; r < r1; ++r) {
                                const NcCpuActDeint128* p1[1] = { ax };
                                nc_t3_2d_row_multi_tok_deint_avx2_impl(grp.w1_packed + static_cast<size_t>(r) * rb, p1, 1, H, dst + r);
                            }
                        }
                        clamped_relu2_vec(true, dst + r0, r1 - r0, cur_clamp_);
                    } else {
                        const NcCpuActDeint128* act_ptrs[NC_CPU_MAX_GROUP_TOKS];
                        for (int m = 0; m < cnt; ++m) act_ptrs[m] = base_ax + static_cast<size_t>(grp.token_idx[m]) * dg_per_H;
                        float om[NC_CPU_MAX_GROUP_TOKS];
                        for (int r = r0; r < r1; ++r) {
                            if (is_u9) nc_u9_2d_row_multi_tok_deint_avx2_impl(grp.w1_packed + static_cast<size_t>(r) * rb, act_ptrs, cnt, H, om);
                            else       nc_t3_2d_row_multi_tok_deint_avx2_impl(grp.w1_packed + static_cast<size_t>(r) * rb, act_ptrs, cnt, H, om);
                            for (int m = 0; m < cnt; ++m) inter_buf_[static_cast<size_t>(ioff + m) * I + r] = om[m];
                        }
                        for (int m = 0; m < cnt; ++m) {
                            clamped_relu2_vec(true, inter_buf_.data() + static_cast<size_t>(ioff + m) * I + r0,
                                              r1 - r0, cur_clamp_);
                        }
                    }
                    continue;
                }
#endif
                const size_t rb = nc_qtype_row_bytes(grp.w1_qtype, H);
                const size_t kq_per_H = static_cast<size_t>(H >> 5);
                const NcCpuActQ8_1* act_ptrs[NC_CPU_MAX_GROUP_TOKS];
                for (int m = 0; m < cnt; ++m) {
                    act_ptrs[m] = kq_x_q8_.data() + static_cast<size_t>(grp.token_idx[m]) * kq_per_H;
                }
                float om[NC_CPU_MAX_GROUP_TOKS];
                for (int r = r0; r < r1; ++r) {
                    nc_kquant_row_multi_tok_cpu(grp.w1_qtype, grp.w1_packed + static_cast<size_t>(r) * rb, act_ptrs, cnt, H, om, cur_total_bias_q8_);
                    const float rs = grp.w1_row_scale ? grp.w1_row_scale[r] : 1.0f;
                    for (int m = 0; m < cnt; ++m) {
                        inter_buf_[static_cast<size_t>(ioff + m) * I + r] = om[m] * rs;
                    }
                }
                for (int m = 0; m < cnt; ++m) {
                    clamped_relu2_vec(use_avx2_, inter_buf_.data() + static_cast<size_t>(ioff + m) * I + r0,
                                      r1 - r0, cur_clamp_);
                }
            } else {
                // Strata native S4_K / S3_K / S2_K with fwht64 + Q8_1_G64 (uses multi-token gemm_sk_q8_1 for cnt>1!)
                thread_local std::vector<strata::quant::sk::BlockQ8_1_G64> qx_grp;
                thread_local std::vector<float> sk_tile_out;
                auto code = fmt_to_sk(grp.fmt);
                const size_t row_bytes = static_cast<size_t>(H / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(code);
                const int nrows = r1 - r0;
                if (cnt == 1) {
                    const auto* qx = sk_x_q8_.data() + static_cast<size_t>(grp.token_idx[0]) * q8_per_H;
                    float* dst = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                    for (int r = r0; r < r1; ++r) {
                        dst[r] = strata::quant::sk::dot_sk_q8_1_row(
                            grp.w1_packed + static_cast<size_t>(r) * row_bytes, code, qx, static_cast<size_t>(H));
                    }
                    clamped_relu2_vec(use_avx2_, dst + r0, nrows, cur_clamp_);
                } else {
                    qx_grp.resize(static_cast<size_t>(cnt) * q8_per_H);
                    for (int m = 0; m < cnt; ++m) {
                        std::memcpy(qx_grp.data() + static_cast<size_t>(m) * q8_per_H,
                                    sk_x_q8_.data() + static_cast<size_t>(grp.token_idx[m]) * q8_per_H,
                                    q8_per_H * sizeof(strata::quant::sk::BlockQ8_1_G64));
                    }
                    sk_tile_out.resize(static_cast<size_t>(cnt) * static_cast<size_t>(nrows));
                    strata::quant::sk::gemm_sk_q8_1(
                        grp.w1_packed + static_cast<size_t>(r0) * row_bytes,
                        code, qx_grp.data(), sk_tile_out.data(),
                        static_cast<size_t>(nrows), static_cast<size_t>(H), static_cast<size_t>(cnt));
                    clamped_relu2_vec(use_avx2_, sk_tile_out.data(), cnt * nrows, cur_clamp_);
                    for (int m = 0; m < cnt; ++m) {
                        float* dst = inter_buf_.data() + static_cast<size_t>(ioff + m) * I + r0;
                        const float* src = sk_tile_out.data() + static_cast<size_t>(m) * nrows;
                        std::memcpy(dst, src, static_cast<size_t>(nrows) * sizeof(float));
                    }
                }
            }
        }
    } else if (p == 2) {
#if defined(NC_HAVE_AVX2_TU)
        if (cur_all_decoded_) {
            const int chunk_sz = cur_phase2_chunk_;
            const int chunks_per_tok = I / chunk_sz;
            const int total_chunks = cur_total_group_toks_ * chunks_per_tok;
            const int c0 = (int)((int64_t)tid * total_chunks / cur_active_);
            const int c1 = (int)((int64_t)(tid + 1) * total_chunks / cur_active_);
            const size_t dg_per_I = static_cast<size_t>(I >> 7);
            for (int c = c0; c < c1; ++c) {
                const int idx = c / chunks_per_tok;
                const int off = (c % chunks_per_tok) * chunk_sz;
                float* xp = inter_buf_.data() + static_cast<size_t>(idx) * I + off;
                const auto& grp = cur_groups_[grp_tok_owner_[(size_t)idx]];
                if (grp.w2_hadamard_block > 0 && grp.w2_hadamard_signs != nullptr) {
                    if (grp.w2_hadamard_block >= 8) {
                        nc_hadamard_transform_f32_inplace_avx2_impl(xp, chunk_sz, grp.w2_hadamard_block,
                                                                    grp.w2_hadamard_signs + off);
                    } else {
                        nc_hadamard_transform_f32_inplace_cpu(xp, chunk_sz, grp.w2_hadamard_block,
                                                              grp.w2_hadamard_signs + off);
                    }
                }
                NcCpuActDeint128* dst_blk = deint_inter_.data() + static_cast<size_t>(idx) * dg_per_I + static_cast<size_t>(off >> 7);
                if (grp.w2_qtype == NcQuantType::U9_2_D) {
                    nc_quant_f32_to_deint128_s2_avx2_impl(xp, dst_blk, chunk_sz);
                } else {
                    nc_quant_f32_to_deint128_s4_avx2_impl(xp, dst_blk, chunk_sz);
                }
            }
            return;
        }
#endif
        const size_t kq_per_I = static_cast<size_t>(I >> 5);
        while (true) {
            int idx = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= cur_total_group_toks_) break;
            float* xrow = inter_buf_.data() + static_cast<size_t>(idx) * I;
            if (idx < (int)grp_tok_owner_.size()) {
                const auto& grp = cur_groups_[grp_tok_owner_[(size_t)idx]];
                if (grp.w2_hadamard_block > 0 && grp.w2_hadamard_signs != nullptr) {
#if defined(NC_HAVE_AVX2_TU)
                    if (use_avx2_ && grp.w2_hadamard_block >= 8) {
                        nc_hadamard_transform_f32_inplace_avx2_impl(xrow, I, grp.w2_hadamard_block, grp.w2_hadamard_signs);
                    } else
#endif
                    {
                        nc_hadamard_transform_f32_inplace_cpu(xrow, I, grp.w2_hadamard_block, grp.w2_hadamard_signs);
                    }
                }
            }
            if (cur_total_bias_q8_) {
                nc_quant_f32_to_q8_1_blk128_total_cpu(
                    xrow,
                    kq_inter_q8_.data() + static_cast<size_t>(idx) * kq_per_I, I);
            } else if (cur_blk128_q8_) {
                nc_quant_f32_to_q8_1_blk128_cpu(
                    xrow,
                    kq_inter_q8_.data() + static_cast<size_t>(idx) * kq_per_I, I);
            } else {
                nc_quant_f32_to_q8_1_cpu(
                    xrow,
                    kq_inter_q8_.data() + static_cast<size_t>(idx) * kq_per_I, I);
            }
        }
    } else {
#if defined(NC_HAVE_AVX2_TU)
        if (cur_direct_t1_decoded_) {
            const int quads_H = H >> 2;
            const int r0 = ((int)((int64_t)tid * quads_H / cur_active_)) << 2;
            const int r1 = ((int)((int64_t)(tid + 1) * quads_H / cur_active_)) << 2;
            if (r0 >= r1) return;
            const size_t dg_per_I = static_cast<size_t>(I >> 7);
            for (int g_i = 0; g_i < n_groups; ++g_i) {
                const auto& grp = cur_groups_[g_i];
                const bool is_u9 = (grp.w2_qtype == NcQuantType::U9_2_D);
                const size_t rb = is_u9 ? (static_cast<size_t>(I >> 8) * 136u)
                                        : (static_cast<size_t>(I >> 9) * 144u);
                const NcCpuActDeint128* ax = deint_inter_.data() + static_cast<size_t>(grp_inter_off_[g_i]) * dg_per_I;
                float* dst = cur_out_ + static_cast<size_t>(grp.token_idx[0]) * H;
                const float wt = grp.weight[0];
                if (is_u9) {
                    for (int r = r0; r < r1; r += 4) {
                        float o4[4];
                        nc_u9_2d_gemv_4rows_deint_avx2_impl(grp.w2_packed + static_cast<size_t>(r) * rb, rb, ax, I, o4);
                        dst[r + 0] += o4[0] * wt;
                        dst[r + 1] += o4[1] * wt;
                        dst[r + 2] += o4[2] * wt;
                        dst[r + 3] += o4[3] * wt;
                    }
                } else {
                    for (int r = r0; r < r1; r += 4) {
                        float o4[4];
                        nc_t3_2d_gemv_4rows_deint_avx2_impl(grp.w2_packed + static_cast<size_t>(r) * rb, rb, ax, I, o4);
                        dst[r + 0] += o4[0] * wt;
                        dst[r + 1] += o4[1] * wt;
                        dst[r + 2] += o4[2] * wt;
                        dst[r + 3] += o4[3] * wt;
                    }
                }
            }
            return;
        }
        if (cur_all_decoded_) {
            const int r0 = (int)((int64_t)tid * H / cur_active_);
            const int r1 = (int)((int64_t)(tid + 1) * H / cur_active_);
            if (r0 >= r1) return;
            const size_t dg_per_I = static_cast<size_t>(I >> 7);
            for (int g_i = 0; g_i < n_groups; ++g_i) {
                const auto& grp = cur_groups_[g_i];
                const int cnt = grp.count;
                const int ioff = grp_inter_off_[g_i];
                const bool is_u9 = (grp.w2_qtype == NcQuantType::U9_2_D);
                const size_t rb = is_u9 ? (static_cast<size_t>(I >> 8) * 136u)
                                        : (static_cast<size_t>(I >> 9) * 144u);
                if (cnt == 1) {
                    const NcCpuActDeint128* ax = deint_inter_.data() + static_cast<size_t>(ioff) * dg_per_I;
                    float* dst = cur_out_ + static_cast<size_t>(grp.token_idx[0]) * H;
                    const float wt = grp.weight[0];
                    int r = r0;
                    if (is_u9) {
                        for (; r + 3 < r1; r += 4) {
                            float o4[4];
                            nc_u9_2d_gemv_4rows_deint_avx2_impl(grp.w2_packed + static_cast<size_t>(r) * rb, rb, ax, I, o4);
                            dst[r + 0] += o4[0] * wt; dst[r + 1] += o4[1] * wt;
                            dst[r + 2] += o4[2] * wt; dst[r + 3] += o4[3] * wt;
                        }
                        for (; r < r1; ++r) {
                            const NcCpuActDeint128* p1[1] = { ax };
                            float v = 0.0f;
                            nc_u9_2d_row_multi_tok_deint_avx2_impl(grp.w2_packed + static_cast<size_t>(r) * rb, p1, 1, I, &v);
                            dst[r] += v * wt;
                        }
                    } else {
                        for (; r + 3 < r1; r += 4) {
                            float o4[4];
                            nc_t3_2d_gemv_4rows_deint_avx2_impl(grp.w2_packed + static_cast<size_t>(r) * rb, rb, ax, I, o4);
                            dst[r + 0] += o4[0] * wt; dst[r + 1] += o4[1] * wt;
                            dst[r + 2] += o4[2] * wt; dst[r + 3] += o4[3] * wt;
                        }
                        for (; r < r1; ++r) {
                            const NcCpuActDeint128* p1[1] = { ax };
                            float v = 0.0f;
                            nc_t3_2d_row_multi_tok_deint_avx2_impl(grp.w2_packed + static_cast<size_t>(r) * rb, p1, 1, I, &v);
                            dst[r] += v * wt;
                        }
                    }
                } else if (cnt == 2) {
                    const NcCpuActDeint128* ax0 = deint_inter_.data() + static_cast<size_t>(ioff + 0) * dg_per_I;
                    const NcCpuActDeint128* ax1 = deint_inter_.data() + static_cast<size_t>(ioff + 1) * dg_per_I;
                    float* dst0 = cur_out_ + static_cast<size_t>(grp.token_idx[0]) * H;
                    float* dst1 = cur_out_ + static_cast<size_t>(grp.token_idx[1]) * H;
                    const float w0 = grp.weight[0], w1 = grp.weight[1];
                    int r = r0;
                    for (; r + 1 < r1; r += 2) {
                        float o0[2], o1[2];
                        if (is_u9) nc_u9_2d_gemv_2rows_2tok_deint_avx2_impl(grp.w2_packed + static_cast<size_t>(r) * rb, rb, ax0, ax1, I, o0, o1);
                        else       nc_t3_2d_gemv_2rows_2tok_deint_avx2_impl(grp.w2_packed + static_cast<size_t>(r) * rb, rb, ax0, ax1, I, o0, o1);
                        dst0[r + 0] += o0[0] * w0; dst0[r + 1] += o0[1] * w0;
                        dst1[r + 0] += o1[0] * w1; dst1[r + 1] += o1[1] * w1;
                    }
                    if (r < r1) {
                        const NcCpuActDeint128* p2[2] = { ax0, ax1 };
                        float om[2];
                        if (is_u9) nc_u9_2d_row_multi_tok_deint_avx2_impl(grp.w2_packed + static_cast<size_t>(r) * rb, p2, 2, I, om);
                        else       nc_t3_2d_row_multi_tok_deint_avx2_impl(grp.w2_packed + static_cast<size_t>(r) * rb, p2, 2, I, om);
                        dst0[r] += om[0] * w0; dst1[r] += om[1] * w1;
                    }
                } else if (cnt == 3) {
                    const NcCpuActDeint128* ax0 = deint_inter_.data() + static_cast<size_t>(ioff + 0) * dg_per_I;
                    const NcCpuActDeint128* ax1 = deint_inter_.data() + static_cast<size_t>(ioff + 1) * dg_per_I;
                    const NcCpuActDeint128* ax2 = deint_inter_.data() + static_cast<size_t>(ioff + 2) * dg_per_I;
                    float* dst0 = cur_out_ + static_cast<size_t>(grp.token_idx[0]) * H;
                    float* dst1 = cur_out_ + static_cast<size_t>(grp.token_idx[1]) * H;
                    float* dst2 = cur_out_ + static_cast<size_t>(grp.token_idx[2]) * H;
                    const float w0 = grp.weight[0], w1 = grp.weight[1], w2 = grp.weight[2];
                    int r = r0;
                    for (; r + 1 < r1; r += 2) {
                        float o0[2], o1[2], o2[2];
                        if (is_u9) nc_u9_2d_gemv_2rows_3tok_deint_avx2_impl(grp.w2_packed + static_cast<size_t>(r) * rb, rb, ax0, ax1, ax2, I, o0, o1, o2);
                        else       nc_t3_2d_gemv_2rows_3tok_deint_avx2_impl(grp.w2_packed + static_cast<size_t>(r) * rb, rb, ax0, ax1, ax2, I, o0, o1, o2);
                        dst0[r + 0] += o0[0] * w0; dst0[r + 1] += o0[1] * w0;
                        dst1[r + 0] += o1[0] * w1; dst1[r + 1] += o1[1] * w1;
                        dst2[r + 0] += o2[0] * w2; dst2[r + 1] += o2[1] * w2;
                    }
                    if (r < r1) {
                        const NcCpuActDeint128* p3[3] = { ax0, ax1, ax2 };
                        float om[3];
                        if (is_u9) nc_u9_2d_row_multi_tok_deint_avx2_impl(grp.w2_packed + static_cast<size_t>(r) * rb, p3, 3, I, om);
                        else       nc_t3_2d_row_multi_tok_deint_avx2_impl(grp.w2_packed + static_cast<size_t>(r) * rb, p3, 3, I, om);
                        dst0[r] += om[0] * w0; dst1[r] += om[1] * w1; dst2[r] += om[2] * w2;
                    }
                } else {
                    const NcCpuActDeint128* act_ptrs[NC_CPU_MAX_GROUP_TOKS];
                    for (int m = 0; m < cnt; ++m) act_ptrs[m] = deint_inter_.data() + static_cast<size_t>(ioff + m) * dg_per_I;
                    float om[NC_CPU_MAX_GROUP_TOKS];
                    for (int r = r0; r < r1; ++r) {
                        if (is_u9) nc_u9_2d_row_multi_tok_deint_avx2_impl(grp.w2_packed + static_cast<size_t>(r) * rb, act_ptrs, cnt, I, om);
                        else       nc_t3_2d_row_multi_tok_deint_avx2_impl(grp.w2_packed + static_cast<size_t>(r) * rb, act_ptrs, cnt, I, om);
                        for (int m = 0; m < cnt; ++m) {
                            cur_out_[static_cast<size_t>(grp.token_idx[m]) * H + r] += om[m] * grp.weight[m];
                        }
                    }
                }
            }
            return;
        }
#endif
        // K-quant / pre-decoded tiered experts: partition output rows across threads so every thread
        // accumulates directly into its disjoint output slice (no per-thread tls_out merge).
        if (cur_all_kq_) {
            const int r0 = (int)((int64_t)tid * H / cur_active_);
            const int r1 = (int)((int64_t)(tid + 1) * H / cur_active_);
            if (r0 >= r1) return;
            const size_t kq_per_I = static_cast<size_t>(I >> 5);
            for (int g_i = 0; g_i < n_groups; ++g_i) {
                const auto& grp = cur_groups_[g_i];
                const int cnt = grp.count;
                const int ioff = grp_inter_off_[g_i];
                const size_t rb = nc_qtype_row_bytes(grp.w2_qtype, I);
                const NcCpuActQ8_1* act_ptrs[NC_CPU_MAX_GROUP_TOKS];
                for (int m = 0; m < cnt; ++m) {
                    act_ptrs[m] = kq_inter_q8_.data() + static_cast<size_t>(ioff + m) * kq_per_I;
                }
                const float* rs = grp.w2_row_scale;
                float om[NC_CPU_MAX_GROUP_TOKS];
                for (int r = r0; r < r1; ++r) {
                    nc_kquant_row_multi_tok_cpu(grp.w2_qtype, grp.w2_packed + static_cast<size_t>(r) * rb,
                                                act_ptrs, cnt, I, om, cur_total_bias_q8_);
                    const float rsv = rs ? rs[r] : 1.0f;
                    for (int m = 0; m < cnt; ++m) {
                        cur_out_[static_cast<size_t>(grp.token_idx[m]) * H + r] += om[m] * rsv * grp.weight[m];
                    }
                }
            }
            return;
        }
        if (cur_direct_t1_) {
            const int quads_H = H >> 2;
            const int r0 = ((int)((int64_t)tid * quads_H / cur_active_)) << 2;
            const int r1 = ((int)((int64_t)(tid + 1) * quads_H / cur_active_)) << 2;
            if (r0 >= r1) return;
            if (use_mxfp4_q8_ && (I & 31) == 0) {
                const size_t kq_per_I = static_cast<size_t>(I >> 5);
                for (int g_i = 0; g_i < n_groups; ++g_i) {
                    const auto& grp = cur_groups_[g_i];
                    const NcCpuActQ8_1* xq = kq_inter_q8_.data() + static_cast<size_t>(grp_inter_off_[g_i]) * kq_per_I;
                    float* dst = cur_out_ + static_cast<size_t>(grp.token_idx[0]) * H;
                    const float wt = grp.weight[0];
                    for (int r = r0; r < r1; r += 4) {
                        float o4[4];
                        mxfp4_gemv_4rows_q8(
                            use_avx2_,
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride, w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, w2_sstride,
                            xq, I, o4);
                        dst[r + 0] += o4[0] * wt;
                        dst[r + 1] += o4[1] * wt;
                        dst[r + 2] += o4[2] * wt;
                        dst[r + 3] += o4[3] * wt;
                    }
                }
                return;
            }
            for (int g_i = 0; g_i < n_groups; ++g_i) {
                const auto& grp = cur_groups_[g_i];
                const float* x = inter_buf_.data() + static_cast<size_t>(grp_inter_off_[g_i]) * I;
                float* dst = cur_out_ + static_cast<size_t>(grp.token_idx[0]) * H;
                const float wt = grp.weight[0];
                for (int r = r0; r < r1; r += 4) {
                    float o4[4];
                    mxfp4_gemv_4rows(
                        use_avx2_,
                        grp.w2_packed + static_cast<size_t>(r) * w2_pstride, w2_pstride,
                        grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, w2_sstride,
                        x, I, o4);
                    dst[r + 0] += o4[0] * wt;
                    dst[r + 1] += o4[1] * wt;
                    dst[r + 2] += o4[2] * wt;
                    dst[r + 3] += o4[3] * wt;
                }
            }
            return;
        }
        if (cur_all_mxfp4_) {
            const int quads_H = H >> 2;
            const int r0 = ((int)((int64_t)tid * quads_H / cur_active_)) << 2;
            const int r1 = ((int)((int64_t)(tid + 1) * quads_H / cur_active_)) << 2;
            if (r0 >= r1) return;
            if (use_mxfp4_q8_ && (I & 31) == 0) {
                const size_t kq_per_I = static_cast<size_t>(I >> 5);
                const NcCpuActQ8_1* act_ptrs[NC_CPU_MAX_GROUP_TOKS];
                float om[NC_CPU_MAX_GROUP_TOKS];
                for (int g_i = 0; g_i < n_groups; ++g_i) {
                    const auto& grp = cur_groups_[g_i];
                    const int cnt = grp.count;
                    const int ioff = grp_inter_off_[g_i];
                    if (cnt == 1) {
                        const NcCpuActQ8_1* xq = kq_inter_q8_.data() + static_cast<size_t>(ioff) * kq_per_I;
                        float* dst = cur_out_ + static_cast<size_t>(grp.token_idx[0]) * H;
                        const float wt = grp.weight[0];
                        for (int r = r0; r < r1; r += 4) {
                            float o4[4];
                            mxfp4_gemv_4rows_q8(
                                use_avx2_,
                                grp.w2_packed + static_cast<size_t>(r) * w2_pstride, w2_pstride,
                                grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, w2_sstride,
                                xq, I, o4);
                            dst[r + 0] += o4[0] * wt;
                            dst[r + 1] += o4[1] * wt;
                            dst[r + 2] += o4[2] * wt;
                            dst[r + 3] += o4[3] * wt;
                        }
                    } else {
                        for (int m = 0; m < cnt; ++m) {
                            act_ptrs[m] = kq_inter_q8_.data() + static_cast<size_t>(ioff + m) * kq_per_I;
                        }
                        for (int r = r0; r < r1; ++r) {
                            mxfp4_row_multi_tok_q8(
                                use_avx2_,
                                grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                                grp.w2_scale  + static_cast<size_t>(r) * w2_sstride,
                                act_ptrs, cnt, I, om);
                            for (int m = 0; m < cnt; ++m) {
                                cur_out_[static_cast<size_t>(grp.token_idx[m]) * H + r] += om[m] * grp.weight[m];
                            }
                        }
                    }
                }
                return;
            }
            const float* x_ptrs[NC_CPU_MAX_GROUP_TOKS];
            float om[NC_CPU_MAX_GROUP_TOKS];
            for (int g_i = 0; g_i < n_groups; ++g_i) {
                const auto& grp = cur_groups_[g_i];
                const int cnt = grp.count;
                const int ioff = grp_inter_off_[g_i];
                if (cnt == 1) {
                    const float* x = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                    float* dst = cur_out_ + static_cast<size_t>(grp.token_idx[0]) * H;
                    const float wt = grp.weight[0];
                    for (int r = r0; r < r1; r += 4) {
                        float o4[4];
                        mxfp4_gemv_4rows(
                            use_avx2_,
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride, w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, w2_sstride,
                            x, I, o4);
                        dst[r + 0] += o4[0] * wt;
                        dst[r + 1] += o4[1] * wt;
                        dst[r + 2] += o4[2] * wt;
                        dst[r + 3] += o4[3] * wt;
                    }
                } else if (cnt == 2 && use_avx2_) {
#if defined(NC_HAVE_AVX2_TU)
                    const float* x0 = inter_buf_.data() + static_cast<size_t>(ioff + 0) * I;
                    const float* x1 = inter_buf_.data() + static_cast<size_t>(ioff + 1) * I;
                    float* d0 = cur_out_ + static_cast<size_t>(grp.token_idx[0]) * H;
                    float* d1 = cur_out_ + static_cast<size_t>(grp.token_idx[1]) * H;
                    const float w0 = grp.weight[0], w1 = grp.weight[1];
                    for (int r = r0; r < r1; r += 2) {
                        float o0[2], o1[2];
                        nc_mxfp4_gemv_2rows_2tok_f32_avx2_impl(
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride, w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, w2_sstride,
                            x0, x1, I, o0, o1);
                        d0[r + 0] += o0[0] * w0; d0[r + 1] += o0[1] * w0;
                        d1[r + 0] += o1[0] * w1; d1[r + 1] += o1[1] * w1;
                    }
#endif
                } else if (cnt == 3 && use_avx2_) {
#if defined(NC_HAVE_AVX2_TU)
                    const float* x0 = inter_buf_.data() + static_cast<size_t>(ioff + 0) * I;
                    const float* x1 = inter_buf_.data() + static_cast<size_t>(ioff + 1) * I;
                    const float* x2 = inter_buf_.data() + static_cast<size_t>(ioff + 2) * I;
                    float* d0 = cur_out_ + static_cast<size_t>(grp.token_idx[0]) * H;
                    float* d1 = cur_out_ + static_cast<size_t>(grp.token_idx[1]) * H;
                    float* d2 = cur_out_ + static_cast<size_t>(grp.token_idx[2]) * H;
                    const float w0 = grp.weight[0], w1 = grp.weight[1], w2 = grp.weight[2];
                    for (int r = r0; r < r1; r += 2) {
                        float o0[2], o1[2], o2[2];
                        nc_mxfp4_gemv_2rows_3tok_f32_avx2_impl(
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride, w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, w2_sstride,
                            x0, x1, x2, I, o0, o1, o2);
                        d0[r + 0] += o0[0] * w0; d0[r + 1] += o0[1] * w0;
                        d1[r + 0] += o1[0] * w1; d1[r + 1] += o1[1] * w1;
                        d2[r + 0] += o2[0] * w2; d2[r + 1] += o2[1] * w2;
                    }
#endif
                } else {
                    for (int m = 0; m < cnt; ++m) x_ptrs[m] = inter_buf_.data() + static_cast<size_t>(ioff + m) * I;
                    for (int r = r0; r < r1; ++r) {
                        mxfp4_row_multi_tok(
                            use_avx2_,
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride,
                            x_ptrs, cnt, I, om);
                        for (int m = 0; m < cnt; ++m) {
                            cur_out_[static_cast<size_t>(grp.token_idx[m]) * H + r] += om[m] * grp.weight[m];
                        }
                    }
                }
            }
            return;
        }
        const int TILE = (n_groups <= 2) ? 16 : 32;
        const int tiles_per_grp = (H + TILE - 1) / TILE;
        const int total_work = n_groups * tiles_per_grp;
        float* my_out = tls_out_.data() + static_cast<size_t>(tid) * static_cast<size_t>(cur_n_tokens_) * static_cast<size_t>(H);
        bool touched = false;

        thread_local std::vector<float> rot_tmp;
        thread_local std::vector<strata::quant::sk::BlockQ8_1_G64> qi_tmp;
        thread_local std::vector<float> sk_tile_out;
        int cached_sk_grp = -1;

        while (true) {
            int w = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (w >= total_work) break;
            if (!touched) {
                std::memset(my_out, 0, static_cast<size_t>(cur_n_tokens_) * static_cast<size_t>(H) * sizeof(float));
                tls_touched_[static_cast<size_t>(tid)] = 1;
                touched = true;
            }
            int g_i = w / tiles_per_grp;
            int r0  = (w % tiles_per_grp) * TILE;
            int r1  = std::min(r0 + TILE, H);
            const auto& grp = cur_groups_[g_i];
            const int cnt = grp.count;
            const int ioff = grp_inter_off_[g_i];

            if (grp.fmt == ExpertFmt::BF16) {
                const size_t row_bytes = static_cast<size_t>(I) * 2u;
                for (int m = 0; m < cnt; ++m) {
                    const float* x = inter_buf_.data() + static_cast<size_t>(ioff + m) * I;
                    float* dst = my_out + static_cast<size_t>(grp.token_idx[m]) * H;
                    const float wt = grp.weight[m];
                    for (int r = r0; r < r1; ++r) {
                        dst[r] += bf16_dot_row_f32(grp.w2_packed + static_cast<size_t>(r) * row_bytes, x, I) * wt;
                    }
                }
            } else if (grp.fmt == ExpertFmt::MXFP4) {
                if (use_mxfp4_q8_) {
                    const size_t kq_per_I = static_cast<size_t>(I >> 5);
                    if (cnt == 1) {
                        const NcCpuActQ8_1* xq = kq_inter_q8_.data() + static_cast<size_t>(ioff) * kq_per_I;
                        float* dst = my_out + static_cast<size_t>(grp.token_idx[0]) * H;
                        const float wt = grp.weight[0];
                        int r = r0;
                        for (; r + 3 < r1; r += 4) {
                            float o4[4];
                            mxfp4_gemv_4rows_q8(
                                use_avx2_,
                                grp.w2_packed + static_cast<size_t>(r) * w2_pstride, w2_pstride,
                                grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, w2_sstride,
                                xq, I, o4);
                            dst[r + 0] += o4[0] * wt;
                            dst[r + 1] += o4[1] * wt;
                            dst[r + 2] += o4[2] * wt;
                            dst[r + 3] += o4[3] * wt;
                        }
                        for (; r < r1; ++r) {
                            dst[r] += mxfp4_dot_f32_avx2(
                                grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                                grp.w2_scale  + static_cast<size_t>(r) * w2_sstride,
                                inter_buf_.data() + static_cast<size_t>(ioff) * I, I) * wt;
                        }
                    } else {
                        const NcCpuActQ8_1* act_ptrs[NC_CPU_MAX_GROUP_TOKS];
                        for (int m = 0; m < cnt; ++m) {
                            act_ptrs[m] = kq_inter_q8_.data() + static_cast<size_t>(ioff + m) * kq_per_I;
                        }
                        float om[NC_CPU_MAX_GROUP_TOKS];
                        for (int r = r0; r < r1; ++r) {
                            mxfp4_row_multi_tok_q8(
                                use_avx2_,
                                grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                                grp.w2_scale  + static_cast<size_t>(r) * w2_sstride,
                                act_ptrs, cnt, I, om);
                            for (int m = 0; m < cnt; ++m) {
                                my_out[static_cast<size_t>(grp.token_idx[m]) * H + r] += om[m] * grp.weight[m];
                            }
                        }
                    }
                } else if (cnt == 1) {
                    const float* x = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                    float* dst = my_out + static_cast<size_t>(grp.token_idx[0]) * H;
                    const float wt = grp.weight[0];
                    int r = r0;
                    for (; r + 3 < r1; r += 4) {
                        float o4[4];
                        mxfp4_gemv_4rows(
                            use_avx2_,
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride, w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, w2_sstride,
                            x, I, o4);
                        dst[r + 0] += o4[0] * wt;
                        dst[r + 1] += o4[1] * wt;
                        dst[r + 2] += o4[2] * wt;
                        dst[r + 3] += o4[3] * wt;
                    }
                    for (; r < r1; ++r) {
                        dst[r] += mxfp4_dot_f32_avx2(
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, x, I) * wt;
                    }
                } else {
                    const float* x_ptrs[NC_CPU_MAX_GROUP_TOKS];
                    for (int m = 0; m < cnt; ++m) x_ptrs[m] = inter_buf_.data() + static_cast<size_t>(ioff + m) * I;
                    float om[NC_CPU_MAX_GROUP_TOKS];
                    for (int r = r0; r < r1; ++r) {
                        mxfp4_row_multi_tok(
                            use_avx2_,
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride,
                            x_ptrs, cnt, I, om);
                        for (int m = 0; m < cnt; ++m) {
                            my_out[static_cast<size_t>(grp.token_idx[m]) * H + r] += om[m] * grp.weight[m];
                        }
                    }
                }
            } else if (grp.fmt == ExpertFmt::KQUANT) {
                const size_t rb = nc_qtype_row_bytes(grp.w2_qtype, I);
                const size_t kq_per_I = static_cast<size_t>(I >> 5);
                const NcCpuActQ8_1* act_ptrs[NC_CPU_MAX_GROUP_TOKS];
                for (int m = 0; m < cnt; ++m) {
                    act_ptrs[m] = kq_inter_q8_.data() + static_cast<size_t>(ioff + m) * kq_per_I;
                }
                float om[NC_CPU_MAX_GROUP_TOKS];
                for (int r = r0; r < r1; ++r) {
                    nc_kquant_row_multi_tok_cpu(grp.w2_qtype, grp.w2_packed + static_cast<size_t>(r) * rb, act_ptrs, cnt, I, om, cur_total_bias_q8_);
                    const float rs = grp.w2_row_scale ? grp.w2_row_scale[r] : 1.0f;
                    for (int m = 0; m < cnt; ++m) {
                        my_out[static_cast<size_t>(grp.token_idx[m]) * H + r] += om[m] * rs * grp.weight[m];
                    }
                }
            } else {
                auto code = fmt_to_sk(grp.fmt);
                const size_t row_bytes = static_cast<size_t>(I / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(code);
                if (cached_sk_grp != g_i) {
                    rot_tmp.resize(static_cast<size_t>(I));
                    qi_tmp.resize(static_cast<size_t>(cnt) * q8_per_I);
                    for (int m = 0; m < cnt; ++m) {
                        const float* xm = inter_buf_.data() + static_cast<size_t>(ioff + m) * I;
                        strata::quant::sk::fwht64_f32(xm, rot_tmp.data(), static_cast<size_t>(I));
                        strata::quant::sk::quantize_q8_1_g64(rot_tmp.data(), qi_tmp.data() + static_cast<size_t>(m) * q8_per_I, static_cast<size_t>(I));
                    }
                    cached_sk_grp = g_i;
                }
                const int nrows = r1 - r0;
                if (cnt == 1) {
                    float* dst = my_out + static_cast<size_t>(grp.token_idx[0]) * H;
                    const float wt = grp.weight[0];
                    for (int r = r0; r < r1; ++r) {
                        float v = strata::quant::sk::dot_sk_q8_1_row(
                            grp.w2_packed + static_cast<size_t>(r) * row_bytes, code, qi_tmp.data(), static_cast<size_t>(I));
                        dst[r] += v * wt;
                    }
                } else {
                    sk_tile_out.resize(static_cast<size_t>(cnt) * static_cast<size_t>(nrows));
                    strata::quant::sk::gemm_sk_q8_1(
                        grp.w2_packed + static_cast<size_t>(r0) * row_bytes,
                        code, qi_tmp.data(), sk_tile_out.data(),
                        static_cast<size_t>(nrows), static_cast<size_t>(I), static_cast<size_t>(cnt));
                    for (int m = 0; m < cnt; ++m) {
                        float* dst = my_out + static_cast<size_t>(grp.token_idx[m]) * H + r0;
                        const float* src = sk_tile_out.data() + static_cast<size_t>(m) * nrows;
                        const float wt = grp.weight[m];
                        for (int j = 0; j < nrows; ++j) dst[j] += src[j] * wt;
                    }
                }
            }
        }
    }
}

void CpuMxfp4Pool::run_groups(const CpuExpertGroup* groups, int n_groups,
                              const float* latent_in_all, float* out_accum, int n_tokens,
                              int latent_dim, int inter_dim, float clamp_scale) {
    if (n_groups <= 0) return;
    cur_groups_ = groups;
    cur_n_groups_ = n_groups;
    cur_latent_all_ = latent_in_all;
    cur_out_ = out_accum;
    cur_n_tokens_ = n_tokens;
    cur_latent_dim_ = latent_dim;
    cur_inter_dim_ = inter_dim;
    cur_clamp_ = clamp_scale;

    grp_inter_off_.resize(static_cast<size_t>(n_groups));
    int total_toks = 0;
    static const bool mxfp4_q8_env = []() {
        const char* e = std::getenv("STRATA_NC_CPU_MXFP4_Q8");
        return e == nullptr || std::atoi(e) != 0;
    }();
    bool any_mxfp4 = false;
    bool any_decoded = false;
    bool all_decoded = (n_groups > 0);
    bool all_kq = (n_groups > 0);
    bool mxfp4_no_had = true;
    bool dec_has_t3_x = false, dec_has_u9_x = false;
    bool dec_no_row_scales = true;
    int  dec_had_block = groups[0].w2_hadamard_block;
    bool dec_uniform_had = true;
    has_sk_groups_ = false;
    has_kq_groups_ = false;
    has_bf16_groups_ = false;
    grp_tok_owner_.clear();
    for (int g = 0; g < n_groups; ++g) {
        grp_inter_off_[static_cast<size_t>(g)] = total_toks;
        for (int c = 0; c < groups[g].count; ++c) grp_tok_owner_.push_back(g);
        total_toks += groups[g].count;
        if (groups[g].fmt == ExpertFmt::KQUANT) {
            has_kq_groups_ = true;
            const auto q1 = groups[g].w1_qtype, q2 = groups[g].w2_qtype;
            const bool d1 = (q1 == NcQuantType::T3_2_D || q1 == NcQuantType::U9_2_D);
            const bool d2 = (q2 == NcQuantType::T3_2_D || q2 == NcQuantType::U9_2_D);
            if (d1 || d2) any_decoded = true;
            if (!(d1 && d2)) all_decoded = false;
            if (q1 == NcQuantType::T3_2_D) dec_has_t3_x = true;
            if (q1 == NcQuantType::U9_2_D) dec_has_u9_x = true;
            if (groups[g].w1_row_scale != nullptr || groups[g].w2_row_scale != nullptr) dec_no_row_scales = false;
            if (groups[g].w2_hadamard_block != dec_had_block) dec_uniform_had = false;
        } else {
            all_decoded = false;
            all_kq = false;
            if (groups[g].fmt == ExpertFmt::MXFP4) {
                any_mxfp4 = true;
                if (groups[g].w2_hadamard_block != 0) mxfp4_no_had = false;
            } else if (groups[g].fmt == ExpertFmt::BF16) {
                has_bf16_groups_ = true;
            } else {
                has_sk_groups_ = true;
            }
        }
    }
    use_mxfp4_q8_ = (mxfp4_q8_env && use_avx2_ && any_mxfp4 && (latent_dim & 31) == 0 && (inter_dim & 31) == 0);
    cur_blk128_q8_ = (any_decoded && n_groups > 0 && (latent_dim & 127) == 0 && (inter_dim & 127) == 0);
    cur_total_bias_q8_ = (cur_blk128_q8_ && all_decoded);
    cur_all_kq_ = all_kq;
    cur_total_group_toks_ = total_toks;

    int phase2_chunk = inter_dim;
    if (dec_uniform_had && dec_had_block > 0 && (dec_had_block & 127) == 0 && (inter_dim % dec_had_block) == 0) {
        phase2_chunk = dec_had_block;
    } else if (dec_uniform_had && dec_had_block == 0 && (inter_dim % 1024) == 0) {
        phase2_chunk = 1024;
    } else if (dec_uniform_had && dec_had_block == 0 && (inter_dim % 512) == 0) {
        phase2_chunk = 512;
    }
    cur_phase2_chunk_ = phase2_chunk;

#if defined(NC_HAVE_AVX2_TU)
    cur_all_decoded_ = (use_avx2_ && all_decoded && dec_no_row_scales &&
                        (latent_dim & 511) == 0 && (inter_dim & 511) == 0 &&
                        (dec_uniform_had || dec_had_block == 0) &&
                        (phase2_chunk > 0 && (inter_dim % phase2_chunk) == 0 && (phase2_chunk & 127) == 0));
#else
    cur_all_decoded_ = false;
#endif

    if (has_sk_groups_) {
        const size_t q8_per_H = static_cast<size_t>(latent_dim >> 6);
        sk_x_q8_.resize(static_cast<size_t>(n_tokens) * q8_per_H);
        std::vector<float> rot(static_cast<size_t>(latent_dim));
        for (int t = 0; t < n_tokens; ++t) {
            strata::quant::sk::fwht64_f32(latent_in_all + static_cast<size_t>(t) * latent_dim, rot.data(), static_cast<size_t>(latent_dim));
            strata::quant::sk::quantize_q8_1_g64(rot.data(), sk_x_q8_.data() + static_cast<size_t>(t) * q8_per_H, static_cast<size_t>(latent_dim));
        }
    }
    if (cur_all_decoded_) {
#if defined(NC_HAVE_AVX2_TU)
        const size_t dg_per_H = static_cast<size_t>(latent_dim >> 7);
        const size_t need_dx = static_cast<size_t>(n_tokens) * dg_per_H;
        if (dec_has_t3_x) {
            if (deint_t3_x_.size() < need_dx) deint_t3_x_.resize(need_dx);
            for (int t = 0; t < n_tokens; ++t) {
                nc_quant_f32_to_deint128_s4_avx2_impl(
                    latent_in_all + static_cast<size_t>(t) * latent_dim,
                    deint_t3_x_.data() + static_cast<size_t>(t) * dg_per_H, latent_dim);
            }
        }
        if (dec_has_u9_x) {
            if (deint_u9_x_.size() < need_dx) deint_u9_x_.resize(need_dx);
            for (int t = 0; t < n_tokens; ++t) {
                nc_quant_f32_to_deint128_s2_avx2_impl(
                    latent_in_all + static_cast<size_t>(t) * latent_dim,
                    deint_u9_x_.data() + static_cast<size_t>(t) * dg_per_H, latent_dim);
            }
        }
        const size_t dg_per_I = static_cast<size_t>(inter_dim >> 7);
        const size_t need_di = static_cast<size_t>(total_toks) * dg_per_I;
        if (deint_inter_.size() < need_di) deint_inter_.resize(need_di);
#endif
    } else if (has_kq_groups_ || use_mxfp4_q8_) {
        const size_t kq_per_H = static_cast<size_t>(latent_dim >> 5);
        const size_t need_kx = static_cast<size_t>(n_tokens) * kq_per_H;
        if (kq_x_q8_.size() < need_kx) kq_x_q8_.resize(need_kx);
        for (int t = 0; t < n_tokens; ++t) {
            if (cur_total_bias_q8_) {
                nc_quant_f32_to_q8_1_blk128_total_cpu(
                    latent_in_all + static_cast<size_t>(t) * latent_dim,
                    kq_x_q8_.data() + static_cast<size_t>(t) * kq_per_H, latent_dim);
            } else if (cur_blk128_q8_) {
                nc_quant_f32_to_q8_1_blk128_cpu(latent_in_all + static_cast<size_t>(t) * latent_dim,
                                                kq_x_q8_.data() + static_cast<size_t>(t) * kq_per_H, latent_dim);
            } else {
                nc_quant_f32_to_q8_1_cpu(latent_in_all + static_cast<size_t>(t) * latent_dim,
                                         kq_x_q8_.data() + static_cast<size_t>(t) * kq_per_H, latent_dim);
            }
        }
        const size_t kq_per_I = static_cast<size_t>(inter_dim >> 5);
        const size_t need_ki = static_cast<size_t>(total_toks) * kq_per_I;
        if (kq_inter_q8_.size() < need_ki) kq_inter_q8_.resize(need_ki);
    }

    const size_t need_inter = static_cast<size_t>(total_toks) * static_cast<size_t>(inter_dim);
    if (inter_buf_.size() < need_inter) inter_buf_.resize(need_inter);

    // HT sibling threads sleep for large batches/prefill (physical cores saturate DDR4 without
    // L1/FMA thrashing). Default: wake them only for tiny decode windows (T<=3, single decode +
    // MTP verify); STRATA_NC_CPU_HT=1 keeps the old <32-token heuristic, =0 disables HT.
    static const int ht_mode = []() {
        const char* e = std::getenv("STRATA_NC_CPU_HT");
        if (e == nullptr) return 0;
        return std::atoi(e) == 0 ? -1 : 1;
    }();
    static const int ht_tmax = []() {
        const char* e = std::getenv("STRATA_NC_CPU_HT_TMAX");
        return e ? std::max(1, std::atoi(e)) : 3;
    }();
    const bool want_ht = (ht_mode > 0) ? true
                       : (ht_mode < 0) ? false
                       : (any_decoded ? true : (n_tokens <= ht_tmax));
    const bool need_ht = want_ht || (prefill_threads_ >= num_threads_);
    const int active = need_ht ? num_threads_ : prefill_threads_;
    const int n_ht = num_threads_ - prefill_threads_;
    cur_active_ = std::max(1, active);
    cur_direct_t1_ = (!has_kq_groups_ && !has_sk_groups_ && !has_bf16_groups_ && n_tokens == 1 &&
                      total_toks == n_groups && (inter_dim & 3) == 0 && (latent_dim & 3) == 0);
    cur_all_mxfp4_ = (!has_kq_groups_ && !has_sk_groups_ && !has_bf16_groups_ && any_mxfp4 && mxfp4_no_had &&
                      !cur_direct_t1_ && (inter_dim & 3) == 0 && (latent_dim & 3) == 0);
    cur_direct_t1_decoded_ = (cur_all_decoded_ && n_tokens == 1 && total_toks == n_groups &&
                              (inter_dim & 3) == 0 && (latent_dim & 3) == 0);
    const bool direct_out = cur_direct_t1_ || cur_all_mxfp4_ || cur_direct_t1_decoded_ || cur_all_kq_;
    if (!direct_out) {
        const size_t need_tls = static_cast<size_t>(num_threads_) * static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim);
        if (tls_out_.size() < need_tls) tls_out_.resize(need_tls);
        tls_touched_.assign(static_cast<size_t>(num_threads_), 0);
    }

    if (n_ht > 0) {
        if (need_ht && !ht_awake_) {
            ht_ready_.store(0, std::memory_order_release);
            ht_want_sleep_.store(false, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(ht_mu_);
                ht_sleeping_ = false;
            }
            ht_cv_.notify_all();
            while (ht_ready_.load(std::memory_order_acquire) < n_ht) cpu_relax();
            ht_awake_ = true;
        } else if (!need_ht && ht_awake_) {
            {
                std::lock_guard<std::mutex> lk(ht_mu_);
                ht_sleeping_ = true;
            }
            ht_want_sleep_.store(true, std::memory_order_release);
        }
    }

    auto run_phase = [&](int ph) {
        const int n_wait = ht_awake_ ? num_threads_ : prefill_threads_;
        phase_.store(ph, std::memory_order_release);
        next_work_.store(0, std::memory_order_relaxed);
        uint64_t target_ep = 0;
        if (n_wait > 1) {
            target_ep = epoch_.fetch_add(1, std::memory_order_seq_cst) + 1;
            wake_idle();
        }
        run_single_range(0);
        for (int t = 1; t < n_wait; ++t) {
            int sp = 0;
            while (worker_done_[static_cast<size_t>(t)].done_epoch.load(std::memory_order_acquire) < target_ep) {
                if (++sp < 2048) cpu_relax();
                else { sp = 0; std::this_thread::yield(); }
            }
        }
        if (n_ht > 0 && !need_ht && ht_awake_) {
            ht_awake_ = false;
        }
    };

    run_phase(0);
    if (cur_all_decoded_) {
        const int total_chunks = total_toks * (inter_dim / cur_phase2_chunk_);
        if (total_chunks > 1 && active > 1) {
            run_phase(2);
        } else {
#if defined(NC_HAVE_AVX2_TU)
            const size_t dg_per_I = static_cast<size_t>(inter_dim >> 7);
            for (int i = 0; i < total_toks; ++i) {
                float* xrow = inter_buf_.data() + static_cast<size_t>(i) * inter_dim;
                const auto& grp = groups[grp_tok_owner_[(size_t)i]];
                if (grp.w2_hadamard_block > 0 && grp.w2_hadamard_signs != nullptr) {
                    if (grp.w2_hadamard_block >= 8) {
                        nc_hadamard_transform_f32_inplace_avx2_impl(xrow, inter_dim, grp.w2_hadamard_block, grp.w2_hadamard_signs);
                    } else {
                        nc_hadamard_transform_f32_inplace_cpu(xrow, inter_dim, grp.w2_hadamard_block, grp.w2_hadamard_signs);
                    }
                }
                NcCpuActDeint128* dst_blk = deint_inter_.data() + static_cast<size_t>(i) * dg_per_I;
                if (grp.w2_qtype == NcQuantType::U9_2_D) {
                    nc_quant_f32_to_deint128_s2_avx2_impl(xrow, dst_blk, inter_dim);
                } else {
                    nc_quant_f32_to_deint128_s4_avx2_impl(xrow, dst_blk, inter_dim);
                }
            }
#endif
        }
    } else if (has_kq_groups_ || (use_mxfp4_q8_ && !cur_direct_t1_ && !cur_all_mxfp4_)) {
        if (total_toks >= 4 && active > 1) {
            run_phase(2);
        } else {
            const size_t kq_per_I = static_cast<size_t>(inter_dim >> 5);
            for (int i = 0; i < total_toks; ++i) {
                float* xrow = inter_buf_.data() + static_cast<size_t>(i) * inter_dim;
                if (i < (int)grp_tok_owner_.size()) {
                    const auto& grp = groups[grp_tok_owner_[(size_t)i]];
                    if (grp.w2_hadamard_block > 0 && grp.w2_hadamard_signs != nullptr) {
#if defined(NC_HAVE_AVX2_TU)
                        if (use_avx2_ && grp.w2_hadamard_block >= 8) {
                            nc_hadamard_transform_f32_inplace_avx2_impl(xrow, inter_dim, grp.w2_hadamard_block, grp.w2_hadamard_signs);
                        } else
#endif
                        {
                            nc_hadamard_transform_f32_inplace_cpu(xrow, inter_dim, grp.w2_hadamard_block, grp.w2_hadamard_signs);
                        }
                    }
                }
                if (cur_total_bias_q8_) {
                    nc_quant_f32_to_q8_1_blk128_total_cpu(
                        xrow, kq_inter_q8_.data() + static_cast<size_t>(i) * kq_per_I, inter_dim);
                } else if (cur_blk128_q8_) {
                    nc_quant_f32_to_q8_1_blk128_cpu(
                        xrow, kq_inter_q8_.data() + static_cast<size_t>(i) * kq_per_I, inter_dim);
                } else {
                    nc_quant_f32_to_q8_1_cpu(
                        xrow, kq_inter_q8_.data() + static_cast<size_t>(i) * kq_per_I, inter_dim);
                }
            }
        }
    }
    run_phase(1);
    phase_.store(-1, std::memory_order_release);

    if (!direct_out) {
        const size_t out_elems = static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim);
        float* __restrict__ oa = out_accum;
        for (int t = 0; t < active; ++t) {
            if (!tls_touched_[static_cast<size_t>(t)]) continue;
            const float* __restrict__ src = tls_out_.data() + static_cast<size_t>(t) * out_elems;
            for (size_t i = 0; i < out_elems; ++i) oa[i] += src[i];
        }
    }
}

void CpuMxfp4Pool::run_tasks(const CpuExpertTask* tasks, int n_tasks,
                             float* out_accum, int n_tokens,
                             int latent_dim, int inter_dim, float clamp_scale) {
    if (n_tasks <= 0) return;
    std::vector<CpuExpertGroup> grps(static_cast<size_t>(n_tasks));
    std::vector<float> lat(static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim), 0.0f);
    for (int i = 0; i < n_tasks; ++i) {
        std::memcpy(lat.data() + static_cast<size_t>(tasks[i].token_idx) * latent_dim, tasks[i].latent_in, static_cast<size_t>(latent_dim) * 4);
        grps[static_cast<size_t>(i)].fmt = ExpertFmt::MXFP4;
        grps[static_cast<size_t>(i)].w1_packed = tasks[i].w1_packed;
        grps[static_cast<size_t>(i)].w1_scale  = tasks[i].w1_scale;
        grps[static_cast<size_t>(i)].w2_packed = tasks[i].w2_packed;
        grps[static_cast<size_t>(i)].w2_scale  = tasks[i].w2_scale;
        grps[static_cast<size_t>(i)].count = 1;
        grps[static_cast<size_t>(i)].token_idx[0] = tasks[i].token_idx;
        grps[static_cast<size_t>(i)].weight[0] = tasks[i].weight;
    }
    run_groups(grps.data(), n_tasks, lat.data(), out_accum, n_tokens, latent_dim, inter_dim, clamp_scale);
}

}  // namespace strata::nemochonk
