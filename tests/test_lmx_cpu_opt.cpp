// tests/test_lmx_cpu_opt.cpp - Pure CPU-only unit test suite for FastMaya's lmx_cpu_opt.hpp primitives.
// Zero GPU / VRAM usage — safe to run while inference servers are active.
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya

#include "../src/core/lmx_cpu_opt.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);           \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

static int test_hush_gate() {
    // Set MAYA_HUSH=1 before first hush_enabled() call!
    setenv("MAYA_HUSH", "1", 1);
    CHECK(maya::opt::hush_enabled(), "hush_enabled() should be true when MAYA_HUSH=1");
    CHECK(!maya::opt::hush_active(), "hush_active() should start false");
    {
        maya::opt::HushGuard g(true);
        CHECK(maya::opt::hush_active(), "hush_active() should be true inside HushGuard");
        std::atomic<bool> yielded{false};
        std::thread bg([&] {
            maya::opt::hush_yield_bg(nullptr, 20);
            yielded.store(true);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        bg.join();
        CHECK(yielded.load(), "bg thread should finish after max_yields");
    }
    CHECK(!maya::opt::hush_active(), "hush_active() should return false after HushGuard exit");
    std::printf("PASS test_hush_gate\n");
    return 0;
}

static int test_f16_pack_unpack() {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-20.0f, 20.0f);
    const size_t N = 4099; // non-multiple of 8 to cover scalar tail too
    std::vector<float> src(N), dst(N), dst_add(N, 1.5f);
    std::vector<uint16_t> h(N);
    for (size_t i = 0; i < N; ++i) src[i] = dist(rng);

    maya::opt::pack_f32_to_f16(src.data(), h.data(), N);
    maya::opt::unpack_f16_to_f32(h.data(), dst.data(), N);
    maya::opt::unpack_f16_add_f32(h.data(), dst_add.data(), N);

    for (size_t i = 0; i < N; ++i) {
        const float err = std::fabs(dst[i] - src[i]);
        const float tol = 0.02f + 0.002f * std::fabs(src[i]);
        CHECK(err <= tol, "f16 roundtrip error exceeded tolerance");
        const float err_add = std::fabs(dst_add[i] - (1.5f + dst[i]));
        CHECK(err_add < 1e-5f, "unpack_f16_add_f32 mismatch");
    }
    std::printf("PASS test_f16_pack_unpack (N=%zu)\n", N);
    return 0;
}

static int test_eg_row_lru() {
    maya::opt::EgRowLru lru;
    CHECK(lru.init_mb(1, 96), "EgRowLru init_mb(1, 96) failed");
    CHECK(lru.enabled() && lru.capacity_rows() >= 256, "EgRowLru capacity invalid");

    uint8_t row[96], out[96];
    for (uint64_t k = 0; k < 500; ++k) {
        for (int i = 0; i < 96; ++i) row[i] = (uint8_t)((k * 31 + i) & 0xFF);
        lru.put(k, row);
    }
    int hits = 0;
    for (uint64_t k = 0; k < 500; ++k) {
        if (lru.get(k, out)) {
            ++hits;
            for (int i = 0; i < 96; ++i) {
                CHECK(out[i] == (uint8_t)((k * 31 + i) & 0xFF), "EgRowLru payload corruption");
            }
        }
    }
    CHECK(hits >= 450, "EgRowLru hit rate unexpectedly low for 500 rows in 1 MB cache");

    // Multi-thread concurrency test
    std::vector<std::thread> ths;
    std::atomic<int> bad{0};
    for (int t = 0; t < 4; ++t) {
        ths.emplace_back([&, t] {
            uint8_t r[96], o[96];
            for (uint64_t k = (uint64_t)t * 1000; k < (uint64_t)t * 1000 + 800; ++k) {
                std::memset(r, (int)(k & 0xFF), 96);
                lru.put(k, r);
                if (lru.get(k, o)) {
                    for (int i = 0; i < 96; ++i)
                        if (o[i] != (uint8_t)(k & 0xFF)) bad.fetch_add(1);
                }
            }
        });
    }
    for (auto& th : ths) th.join();
    CHECK(bad.load() == 0, "EgRowLru concurrent read/write mismatch");
    std::printf("PASS test_eg_row_lru (cap=%zu rows, hits=%d/500)\n", lru.capacity_rows(), hits);
    return 0;
}

static int test_silu_gate_prune() {
    float g0[8] = {-5.0f, -2.0f, -0.01f, 0.0f, 0.01f, 1.0f, 3.0f, 5.0f};
    float g1[8];
    std::memcpy(g1, g0, sizeof(g0));
    int act[8];
    int n_act = 0;

    // cut=0.0 -> 100% lossless, zero rows pruned
    maya::opt::silu_gate_and_prune(g0, 8, 0.0f, 0.0f, act, n_act);
    CHECK(n_act == 8, "cut=0.0 must prune 0 rows");
    for (int i = 0; i < 8; ++i) {
        const float orig = g1[i];
        const float ref = orig / (1.0f + std::exp(-orig));
        CHECK(std::fabs(g0[i] - ref) < 1e-6f, "cut=0.0 SiLU exact mismatch");
    }

    // cut=0.1 -> tiny near-zero gates pruned, large gates preserved
    maya::opt::silu_gate_and_prune(g1, 8, 0.0f, 0.1f, act, n_act);
    CHECK(n_act > 0 && n_act < 8, "cut=0.1 should prune small rows while keeping large rows");
    CHECK(g1[3] == 0.0f && g1[7] > 4.0f, "cut=0.1 pruned wrong elements");
    std::printf("PASS test_silu_gate_prune (kept %d/8 at cut=0.1)\n", n_act);
    return 0;
}

static int test_lut_wide64_gemv() {
    const size_t cols = 512; // 2 superblocks of 256
    const size_t nsb = cols / 256;
    std::mt19937 rng(777);
    std::uniform_int_distribution<int> wdist(-1, 1);
    std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);

    std::vector<int8_t> w64(64 * cols);
    std::vector<float> d64(64 * nsb);
    std::vector<float> x(cols);
    for (auto& v : w64) v = (int8_t)wdist(rng);
    for (auto& v : d64) v = fdist(rng);
    for (auto& v : x) v = fdist(rng);

    std::vector<uint8_t> packed(nsb * maya::opt::kLutWideSbBytes);
    maya::opt::lut_pack_wide_64(w64.data(), d64.data(), cols, packed.data());
    auto tbl = maya::opt::build_lut_act_table(x.data(), cols);

    float out_fast[64] = {};
    maya::opt::lut_gemv_wide_64(packed.data(), tbl, out_fast);

    // Reference dot product using the exact same quantized int8 activations (mx/31)
    float out_ref[64] = {};
    for (size_t sb = 0; sb < nsb; ++sb) {
        for (size_t g = 0; g < 8; ++g) {
            const size_t gi = sb * 8 + g;
            const float xs = tbl.xs[gi];
            const float inv = (xs > 1e-30f) ? (1.0f / xs) : 0.0f;
            int8_t q[32];
            for (int i = 0; i < 32; ++i) {
                int iv = (int)std::lrintf(x[gi * 32 + i] * inv);
                q[i] = (int8_t)std::max(-31, std::min(31, iv));
            }
            for (size_t r = 0; r < 64; ++r) {
                int32_t s = 0;
                for (int i = 0; i < 32; ++i) s += (int32_t)w64[r * cols + gi * 32 + i] * (int32_t)q[i];
                out_ref[r] += d64[r * nsb + sb] * ((float)s * xs);
            }
        }
    }

    float max_diff = 0.0f;
    for (int r = 0; r < 64; ++r) {
        max_diff = std::max(max_diff, std::fabs(out_fast[r] - out_ref[r]));
    }
    CHECK(max_diff < 1e-3f, "lut_gemv_wide_64 diverged from reference");
    std::printf("PASS test_lut_wide64_gemv (max_diff=%.2e)\n", max_diff);
    return 0;
}

static int test_iq2xxs_masked_avx2() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (!maya::opt::cpu_has_avx2_fma_f16c()) {
        std::printf("SKIP test_iq2xxs_masked_avx2 (no AVX2+FMA+F16C)\n");
        return 0;
    }
    std::mt19937 rng(999);
    // Synthetic grid256 of 8 uint8 magnitudes per entry (values 0..15)
    uint64_t grid256[256];
    for (int i = 0; i < 256; ++i) {
        uint8_t bytes[8];
        for (int j = 0; j < 8; ++j) bytes[j] = (uint8_t)((i * 7 + j * 3) & 15);
        std::memcpy(&grid256[i], bytes, 8);
    }
    const size_t n_sb = 4;
    std::vector<uint8_t> row(n_sb * 66);
    for (size_t sb = 0; sb < n_sb; ++sb) {
        uint8_t* b = row.data() + sb * 66;
        uint16_t dh = maya::opt::f32_to_f16_scalar(0.5f + 0.1f * (float)sb);
        std::memcpy(b, &dh, 2);
        for (int j = 2; j < 66; ++j) b[j] = (uint8_t)(rng() & 0xFF);
    }
    std::vector<int8_t> xq_buf[4];
    std::vector<float> xd_buf[4];
    const int8_t* xq[4];
    const float* xd[4];
    std::uniform_int_distribution<int> qd(-60, 60);
    std::uniform_real_distribution<float> fd(0.05f, 0.5f);
    for (int t = 0; t < 4; ++t) {
        xq_buf[t].resize(n_sb * 256);
        xd_buf[t].resize(n_sb);
        for (auto& v : xq_buf[t]) v = (int8_t)qd(rng);
        for (auto& v : xd_buf[t]) v = fd(rng);
        xq[t] = xq_buf[t].data();
        xd[t] = xd_buf[t].data();
    }

    float out4[4] = {};
    maya::opt::iq2xxs_dot_masked_n_avx2<4>(row.data(), n_sb, grid256, xq, xd, out4);

    // Exact scalar IQ2_XXS reference
    auto parity7 = [](uint8_t x7) -> uint8_t {
        int c = __builtin_popcount((unsigned)(x7 & 0x7Fu));
        return (c & 1) ? (uint8_t)(x7 | 0x80u) : (uint8_t)(x7 & 0x7Fu);
    };
    float ref4[4] = {};
    for (size_t sb = 0; sb < n_sb; ++sb) {
        const uint8_t* b = row.data() + sb * 66;
        uint16_t dh;
        std::memcpy(&dh, b, 2);
        const float d = 0.125f * maya::opt::f16_to_f32_scalar(dh);
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* q = b + 2 + 8 * ib;
            uint32_t aux32 = 0;
            std::memcpy(&aux32, q + 4, 4);
            const int ls = 2 * (int)(aux32 >> 28) + 1;
            for (int l = 0; l < 4; ++l) {
                uint8_t gbytes[8];
                std::memcpy(gbytes, &grid256[q[l]], 8);
                const uint8_t signs = parity7((uint8_t)((aux32 >> (7 * l)) & 0x7Fu));
                for (int j = 0; j < 8; ++j) {
                    const int sgn = (signs & (1u << j)) ? -1 : 1;
                    const int w = sgn * (int)gbytes[j] * ls;
                    for (int t = 0; t < 4; ++t) {
                        ref4[t] += d * xd[t][sb] * (float)(w * (int)xq[t][sb * 256 + 32 * ib + 8 * l + j]);
                    }
                }
            }
        }
    }
    float max_diff = 0.0f;
    for (int t = 0; t < 4; ++t) {
        max_diff = std::max(max_diff, std::fabs(out4[t] - ref4[t]));
    }
    CHECK(max_diff < 1e-2f, "iq2xxs_dot_masked_n_avx2<4> diverged from scalar reference");
    std::printf("PASS test_iq2xxs_masked_avx2 (max_diff=%.2e)\n", max_diff);
#endif
    return 0;
}

static int test_iq1s_lut_wide64() {
    struct MockQ8K {
        float d;
        int8_t qs[256];
        int16_t bsums[16];
    };
    std::mt19937 rng(2026);
    // Synthetic 2048-entry ternary grid {-1, 0, +1}
    std::vector<uint64_t> grid(2048);
    std::uniform_int_distribution<int> tdist(-1, 1);
    for (int i = 0; i < 2048; ++i) {
        int8_t b[8];
        for (int j = 0; j < 8; ++j) b[j] = (int8_t)tdist(rng);
        std::memcpy(&grid[i], b, 8);
    }
    const size_t n_sb = 2; // 512 cols
    const size_t rb = n_sb * 50;
    std::vector<uint8_t> raw(64 * rb);
    for (size_t r = 0; r < 64; ++r) {
        for (size_t sb = 0; sb < n_sb; ++sb) {
            uint8_t* blk = raw.data() + r * rb + sb * 50;
            uint16_t dh = maya::opt::f32_to_f16_scalar(0.25f + 0.01f * (float)r);
            std::memcpy(blk, &dh, 2);
            for (int j = 2; j < 50; ++j) blk[j] = (uint8_t)(rng() & 0xFF);
        }
    }
    std::vector<MockQ8K> y(n_sb);
    std::uniform_int_distribution<int> qd(-90, 90);
    for (size_t sb = 0; sb < n_sb; ++sb) {
        y[sb].d = 0.05f + 0.02f * (float)sb;
        for (int j = 0; j < 256; ++j) y[sb].qs[j] = (int8_t)qd(rng);
        for (int k = 0; k < 16; ++k) {
            int32_t s = 0;
            for (int j = 0; j < 16; ++j) s += y[sb].qs[k * 16 + j];
            y[sb].bsums[k] = (int16_t)s;
        }
    }
    std::vector<uint8_t> packed(n_sb * maya::opt::kIq1sLutSbBytes);
    maya::opt::iq1s_pack_wide_64(raw.data(), rb, n_sb, grid.data(), packed.data());
    auto act = maya::opt::build_iq1s_lut_act_from_q8k(y.data(), n_sb);

    float out_fast[64] = {};
    maya::opt::iq1s_gemv_wide_64(packed.data(), act, out_fast);

    // Exact scalar IQ1_S reference (using the exact same kTop=31 activation quant as LUT)
    float out_ref[64] = {};
    for (size_t r = 0; r < 64; ++r) {
        float acc = 0.0f;
        for (size_t sb = 0; sb < n_sb; ++sb) {
            const uint8_t* blk = raw.data() + r * rb + sb * 50;
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float dw = maya::opt::f16_to_f32_scalar(dh);
            const uint8_t* qs = blk + 2;
            float part = 0.0f;
            for (size_t g = 0; g < 8; ++g) {
                uint16_t qhg;
                std::memcpy(&qhg, blk + 34 + g * 2, 2);
                const int ls = 2 * ((qhg >> 12) & 7u) + 1;
                const int sl = (qhg & 0x8000u) ? -ls : ls;
                int mx = 0;
                for (int i = 0; i < 32; ++i) mx = std::max(mx, std::abs((int)y[sb].qs[g * 32 + i]));
                const float fmx = mx > 0 ? (float)mx : 1.0f;
                const float xs = y[sb].d * (fmx / 31.0f);
                const float inv = 31.0f / fmx;
                int32_t s = 0;
                for (int sub = 0; sub < 4; ++sub) {
                    const uint16_t idx = (uint16_t)(qs[4 * g + sub] | (((qhg >> (3 * sub)) & 7u) << 8));
                    const uint64_t gw = grid[idx];
                    for (int j = 0; j < 8; ++j) {
                        const int8_t wv = (int8_t)((gw >> (8 * j)) & 0xFFu);
                        int iv = (int)std::lrintf((float)y[sb].qs[g * 32 + sub * 8 + j] * inv);
                        iv = std::max(-31, std::min(31, iv));
                        s += (int32_t)wv * iv;
                    }
                }
                const int32_t bsum_g = (int32_t)y[sb].bsums[2 * g] + (int32_t)y[sb].bsums[2 * g + 1];
                part += (float)(s * ls) * xs + 0.125f * y[sb].d * (float)(sl * bsum_g);
            }
            acc += dw * part;
        }
        out_ref[r] = acc;
    }
    float max_diff = 0.0f;
    for (int r = 0; r < 64; ++r) max_diff = std::max(max_diff, std::fabs(out_fast[r] - out_ref[r]));
    CHECK(max_diff < 1e-2f, "iq1s_gemv_wide_64 diverged from reference");
    std::printf("PASS test_iq1s_lut_wide64 (max_diff=%.2e)\n", max_diff);
    return 0;
}

static int test_auto_bench_threads() {
    auto res = maya::opt::auto_bench_cpu_threads(0, 8);
    CHECK(res.best_threads >= 1, "auto_bench_cpu_threads returned invalid thread count");
    CHECK(res.peak_gbps > 0.0, "auto_bench_cpu_threads peak_gbps must be positive");
    std::printf("PASS test_auto_bench_threads (best=%d, %.2f / %.2f GB/s)\n",
                res.best_threads, res.best_gbps, res.peak_gbps);
    return 0;
}

int main() {
    if (test_hush_gate()) return 1;
    if (test_f16_pack_unpack()) return 1;
    if (test_eg_row_lru()) return 1;
    if (test_silu_gate_prune()) return 1;
    if (test_lut_wide64_gemv()) return 1;
    if (test_iq2xxs_masked_avx2()) return 1;
    if (test_iq1s_lut_wide64()) return 1;
    if (test_auto_bench_threads()) return 1;
    std::printf("ALL 8 CPU-ONLY UNIT TESTS PASSED!\n");
    return 0;
}
