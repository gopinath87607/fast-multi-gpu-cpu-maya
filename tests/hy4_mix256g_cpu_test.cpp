// tests/hy4_mix256g_cpu_test.cpp - Offline CPU-only verification of maya-hy4's Mix-256G additions:
//   1. AVX2+FMA multi-token bf16_cpu_rows() against F64 scalar reference (1..16 tokens, 1536x1536).
//   2. CpuExperts + cpu_experts() for all Mix-256G expert layouts:
//      (Q8_0, BF16, Q8_0), (BF16, Q8_0, Q8_0), (BF16, BF16, BF16), and (Q8_0, Q8_0, Q8_0)
//      with clamped SwiGLU (limit = 10.0), comparing against an exact F64 reference.
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
#include "../src/hy4/hy4_lane.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int fails = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);     \
            ++fails;                                                              \
        }                                                                         \
    } while (0)

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t bias = 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) ((u + bias) >> 16);
}
float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u;
    int e = (int) ((x >> 23) & 0xffu) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) return (uint16_t) s;
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    return (uint16_t) (s | ((uint32_t) e << 10) | ((m + 0x1000u) >> 13));
}
float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    uint32_t f = e == 0 ? s : (s | ((e + 127 - 15) << 23) | (m << 13));
    float r;
    std::memcpy(&r, &f, 4);
    return r;
}

void quant_q8_0(const float* x, int k, uint8_t* out) {
    for (int b = 0; b < k / 32; ++b) {
        float am = 0.0f;
        for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(x[b * 32 + i]));
        const float d = am / 127.0f, id = d ? 1.0f / d : 0.0f;
        const uint16_t dh = f32_to_f16(d);
        std::memcpy(out + b * 34, &dh, 2);
        for (int i = 0; i < 32; ++i) {
            int q = (int) std::lround(x[b * 32 + i] * id);
            q = std::max(-127, std::min(127, q));
            out[b * 34 + 2 + i] = (uint8_t) (int8_t) q;
        }
    }
}
void dequant_q8_0(const uint8_t* src, int k, double* dst) {
    for (int b = 0; b < k / 32; ++b) {
        uint16_t dh;
        std::memcpy(&dh, src + b * 34, 2);
        const double d = f16_to_f32(dh);
        for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * (double) (int8_t) src[b * 34 + 2 + i];
    }
}

double rel_err(const std::vector<float>& a, const std::vector<double>& r) {
    double d2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - r[i];
        d2 += d * d;
        r2 += r[i] * r[i];
    }
    return std::sqrt(d2 / std::max(r2, 1e-30));
}

void test_bf16_rows(std::mt19937& rng) {
    const int K = 1536, N = 256;
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<uint16_t> w((size_t) N * K);
    for (uint16_t& v : w) v = f32_to_bf16(nd(rng));
    for (int nt : {1, 2, 3, 4, 7, 8, 13}) {
        std::vector<float> x((size_t) nt * K), out((size_t) nt * N, -999.0f);
        for (float& v : x) v = nd(rng);
        std::vector<const float*> xp((size_t) nt);
        std::vector<float*> op((size_t) nt);
        for (int t = 0; t < nt; ++t) {
            xp[(size_t) t] = x.data() + (size_t) t * K;
            op[(size_t) t] = out.data() + (size_t) t * N;
        }
        hy4::bf16_cpu_rows(w.data(), K, xp.data(), nt, op.data(), 32, 224);
        std::vector<float> sub;
        std::vector<double> ref;
        for (int t = 0; t < nt; ++t) {
            for (int r = 0; r < N; ++r) {
                if (r < 32 || r >= 224) {
                    CHECK(out[(size_t) t * N + r] == -999.0f);
                    continue;
                }
                double s = 0.0;
                for (int j = 0; j < K; ++j) s += (double) bf16_to_f32(w[(size_t) r * K + j]) * (double) x[(size_t) t * K + j];
                sub.push_back(out[(size_t) t * N + r]);
                ref.push_back(s);
            }
        }
        const double e = rel_err(sub, ref);
        std::printf("  bf16_cpu_rows nt=%2d: rel=%.2e\n", nt, e);
        CHECK(e < 1e-6);
    }
}

void test_q8_0_rows(std::mt19937& rng) {
    if (!hy4::q8_0_cpu_available()) return;
    const int K = 1536, N = 256;
    const size_t rb = (size_t) (K / 32) * 34;
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<uint8_t> wg((size_t) N * rb), wu((size_t) N * rb);
    std::vector<double> dg((size_t) N * K), du((size_t) N * K);
    std::vector<float> tmp((size_t) K);
    for (int r = 0; r < N; ++r) {
        for (float& v : tmp) v = nd(rng);
        quant_q8_0(tmp.data(), K, wg.data() + (size_t) r * rb);
        dequant_q8_0(wg.data() + (size_t) r * rb, K, dg.data() + (size_t) r * K);
        for (float& v : tmp) v = nd(rng);
        quant_q8_0(tmp.data(), K, wu.data() + (size_t) r * rb);
        dequant_q8_0(wu.data() + (size_t) r * rb, K, du.data() + (size_t) r * K);
    }
    for (int nt : {1, 2, 3, 4, 5, 6, 7, 8, 11, 13}) {
        std::vector<uint8_t> aq((size_t) nt * rb);
        std::vector<double> ad((size_t) nt * K);
        std::vector<const void*> ap((size_t) nt);
        for (int t = 0; t < nt; ++t) {
            for (float& v : tmp) v = nd(rng);
            quant_q8_0(tmp.data(), K, aq.data() + (size_t) t * rb);
            dequant_q8_0(aq.data() + (size_t) t * rb, K, ad.data() + (size_t) t * K);
            ap[(size_t) t] = aq.data() + (size_t) t * rb;
        }
        std::vector<float> out((size_t) nt * N, -999.0f), ff((size_t) nt * N, -999.0f);
        std::vector<float*> op((size_t) nt), fp((size_t) nt);
        for (int t = 0; t < nt; ++t) {
            op[(size_t) t] = out.data() + (size_t) t * N;
            fp[(size_t) t] = ff.data() + (size_t) t * N;
        }
        // Odd row range [31, 224) tests both 2-row main loop and odd-row tail.
        hy4::q8_0_cpu_rows(wg.data(), rb, K, ap.data(), nt, op.data(), 31, 224);
        hy4::q8_0_cpu_gate_up(wg.data(), wu.data(), rb, K, ap.data(), nt, fp.data(), 31, 224, 10.0f);
        std::vector<float> sub, fsub;
        std::vector<double> ref, fref;
        for (int t = 0; t < nt; ++t) {
            for (int r = 0; r < N; ++r) {
                if (r < 31 || r >= 224) {
                    CHECK(out[(size_t) t * N + r] == -999.0f);
                    CHECK(ff[(size_t) t * N + r] == -999.0f);
                    continue;
                }
                double sg = 0.0, su = 0.0;
                for (int j = 0; j < K; ++j) {
                    sg += dg[(size_t) r * K + j] * ad[(size_t) t * K + j];
                    su += du[(size_t) r * K + j] * ad[(size_t) t * K + j];
                }
                sub.push_back(out[(size_t) t * N + r]);
                ref.push_back(sg);
                const double gc = std::min(sg, 10.0), uc = std::max(-10.0, std::min(10.0, su));
                fsub.push_back(ff[(size_t) t * N + r]);
                fref.push_back((gc / (1.0 + std::exp(-gc))) * uc);
            }
        }
        const double er = rel_err(sub, ref), ef = rel_err(fsub, fref);
        std::printf("  q8_0_cpu_rows/gu nt=%2d: rows=%.2e  gu=%.2e\n", nt, er, ef);
        CHECK(er < 1e-6);
        CHECK(ef < 1e-5);
    }
}

void test_mixed_lane(hy4::Lane& lane, int tg, int tu, int td, int T, std::mt19937& rng) {
    const int E = 1536, F = 1536, n_exp = 6;
    const float limit = 10.0f;
    hy4::CpuExperts ex;
    std::string err;
    CHECK(ex.init(tg, tu, td, E, F, err));
    if (!err.empty()) {
        std::fprintf(stderr, "init failed: %s\n", err.c_str());
        return;
    }
    std::vector<uint8_t> wg((size_t) n_exp * ex.g_stride);
    std::vector<uint8_t> wu((size_t) n_exp * ex.u_stride);
    std::vector<uint8_t> wd((size_t) n_exp * ex.d_stride);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    auto fill_mat = [&](int type, int rows, int cols, uint8_t* dst, size_t rb) {
        std::vector<float> tmp((size_t) cols);
        for (int r = 0; r < rows; ++r) {
            for (float& v : tmp) v = nd(rng);
            uint8_t* row = dst + (size_t) r * rb;
            if (type == 30) {
                uint16_t* p = (uint16_t*) row;
                for (int j = 0; j < cols; ++j) p[j] = f32_to_bf16(tmp[(size_t) j]);
            } else {
                quant_q8_0(tmp.data(), cols, row);
            }
        }
    };
    for (int e = 0; e < n_exp; ++e) {
        fill_mat(tg, F, E, wg.data() + (size_t) e * ex.g_stride, ex.g_row);
        fill_mat(tu, F, E, wu.data() + (size_t) e * ex.u_stride, ex.u_row);
        fill_mat(td, E, F, wd.data() + (size_t) e * ex.d_stride, ex.d_row);
    }
    ex.gate = wg.data();
    ex.up = wu.data();
    ex.down = wd.data();
    ex.limit = limit;

    std::vector<float> x((size_t) T * E), out((size_t) T * E, 0.0f);
    std::normal_distribution<float> nx(0.0f, 1.0f);
    for (float& v : x) v = nx(rng);
    std::vector<hy4::CpuEntry> entries;
    for (int t = 0; t < T; ++t) {
        entries.push_back({t, t % n_exp, 0.4f});
        entries.push_back({t, (t + 2) % n_exp, 0.6f});
    }
    hy4::cpu_experts(lane, ex, entries, x.data(), T, out.data());

    // 1. Exact F64 reference (unquantized activations) + 2. Q8_0-activation F64 reference (matches ggml Q8_0 dot)
    std::vector<double> ref_f((size_t) T * E, 0.0), ref_q((size_t) T * E, 0.0);
    std::vector<double> row_d((size_t) std::max(E, F));
    auto dot_row = [&](int type, const uint8_t* ptr, size_t rb, int r, int k, const double* xv) {
        if (type == 30) {
            const uint16_t* p = (const uint16_t*) (ptr + (size_t) r * rb);
            double s = 0.0;
            for (int j = 0; j < k; ++j) s += (double) bf16_to_f32(p[j]) * xv[j];
            return s;
        }
        dequant_q8_0(ptr + (size_t) r * rb, k, row_d.data());
        double s = 0.0;
        for (int j = 0; j < k; ++j) s += row_d[(size_t) j] * xv[j];
        return s;
    };
    std::vector<double> xt((size_t) E), xq((size_t) E), ht_f((size_t) F), ht_q((size_t) F), hq_d((size_t) F);
    std::vector<float> h_f32((size_t) F);
    std::vector<uint8_t> qbuf((size_t) (std::max(E, F) / 32) * 34);
    for (const auto& ent : entries) {
        const float* xptr = x.data() + (size_t) ent.t * E;
        for (int j = 0; j < E; ++j) xt[(size_t) j] = xptr[j];
        quant_q8_0(xptr, E, qbuf.data());
        dequant_q8_0(qbuf.data(), E, xq.data());
        for (int r = 0; r < F; ++r) {
            double gf = dot_row(tg, ex.G((size_t) ent.e), ex.g_row, r, E, xt.data());
            double uf = dot_row(tu, ex.U((size_t) ent.e), ex.u_row, r, E, xt.data());
            double gq = dot_row(tg, ex.G((size_t) ent.e), ex.g_row, r, E, tg == 30 ? xt.data() : xq.data());
            double uq = dot_row(tu, ex.U((size_t) ent.e), ex.u_row, r, E, tu == 30 ? xt.data() : xq.data());
            if (limit > 0.0f) {
                gf = std::min(gf, (double) limit);
                uf = std::max(-(double) limit, std::min((double) limit, uf));
                gq = std::min(gq, (double) limit);
                uq = std::max(-(double) limit, std::min((double) limit, uq));
            }
            ht_f[(size_t) r] = (gf / (1.0 + std::exp(-gf))) * uf;
            ht_q[(size_t) r] = (gq / (1.0 + std::exp(-gq))) * uq;
            h_f32[(size_t) r] = (float) ht_q[(size_t) r];
        }
        quant_q8_0(h_f32.data(), F, qbuf.data());
        dequant_q8_0(qbuf.data(), F, hq_d.data());
        for (int r = 0; r < E; ++r) {
            const double yf = dot_row(td, ex.D((size_t) ent.e), ex.d_row, r, F, ht_f.data());
            const double yq = dot_row(td, ex.D((size_t) ent.e), ex.d_row, r, F, td == 30 ? ht_q.data() : hq_d.data());
            ref_f[(size_t) ent.t * E + r] += (double) ent.w * yf;
            ref_q[(size_t) ent.t * E + r] += (double) ent.w * yq;
        }
    }
    const double ef = rel_err(out, ref_f);
    const double eq = rel_err(out, ref_q);
    // Match vs Q8_0-quantized-act F64 reference (< 1e-3; float32 rounding + occasional half-tie difference between
    // scalar lround and ggml's AVX2 quantizer; mixed cases without ties are ~1.4e-7) and sanity check vs unquantized F64.
    const double tol_q = (tg == 30 && tu == 30 && td == 30) ? 1e-5 : 1e-3;
    const double tol_f = (tg == 30 && tu == 30 && td == 30) ? 1e-5 : 2e-2;
    std::printf("  cpu_experts (%d,%d,%d) T=%d: rel_q=%.3e (tol=%.1e)  rel_f64=%.3e (tol=%.1e)\n",
                tg, tu, td, T, eq, tol_q, ef, tol_f);
    CHECK(eq < tol_q);
    CHECK(ef < tol_f);
}

}  // namespace

int main() {
    std::mt19937 rng(12345);
    test_bf16_rows(rng);
    test_q8_0_rows(rng);
    hy4::Lane lane(4);
    for (int T : {1, 5}) {
        test_mixed_lane(lane, 8, 30, 8, T, rng);    // Mix-256G 12 layers: Q8_0 gate, BF16 up, Q8_0 down
        test_mixed_lane(lane, 30, 8, 8, T, rng);    // Mix-256G 4 layers:  BF16 gate, Q8_0 up, Q8_0 down
        test_mixed_lane(lane, 30, 30, 30, T, rng);  // Pure BF16
        test_mixed_lane(lane, 8, 8, 8, T, rng);     // Pure Q8_0 (25 layers)
    }
    std::printf("hy4_mix256g_cpu_test: %s\n", fails ? "FAILED" : "PASS");
    return fails ? 1 : 0;
}
