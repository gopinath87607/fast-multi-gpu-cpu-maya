// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
// Scratch microbenchmark + bit-exactness check for DS4-4.1-Flash CPU EXL3 lane
#include "maya/kernels/cpu/exl3_cpu.hpp"
#include "ds4/ds4_cpu_exl3.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace kc = maya::kernels::cpu;
namespace ds4 = maya::ds4;
using clk = std::chrono::steady_clock;

static double secs(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t) (g_rng >> 16);
}
static std::vector<uint16_t> make_scales(int n) {
    std::vector<uint16_t> v((size_t) n);
    for (auto& s : v) s = (uint16_t) (0x3800 | (rnd() & 0x3ff) | ((rnd() & 1u) << 15));
    return v;
}

constexpr int E = 5120, FF = 2304;

struct Expert {
    std::vector<uint32_t> tr[3];
    std::vector<uint16_t> suh[3], svh[3];
    int k2 = 6;
    void init(int k2_) {
        k2 = k2_;
        for (int r = 0; r < 3; ++r) {
            int k = r < 2 ? E : FF;
            int n = r < 2 ? FF : E;
            tr[r].resize((size_t) (k / 16) * (n / 16) * 4 * k2);
            for (auto& w : tr[r]) w = rnd();
            suh[r] = make_scales(k);
            svh[r] = make_scales(n);
        }
    }
    kc::Exl3Part part(int r) const {
        kc::Exl3Part p;
        p.trellis = tr[r].data();
        p.suh = suh[r].data();
        p.svh = svh[r].data();
        p.k = r < 2 ? E : FF;
        p.n = r < 2 ? FF : E;
        p.k2 = k2;
        return p;
    }
};

static bool parity_check() {
    const int k2s[] = {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16};
    constexpr int K = 256, N = 256;
    std::vector<float> x((size_t) 8 * K);
    for (auto& v : x) v = (float) ((int) (rnd() % 4001) - 2000) / 997.0f;
    std::vector<float> ref((size_t) 8 * N), got((size_t) 8 * N);
    std::vector<float> wcb(kc::exl3_cpu_gemm_scratch() + 16);
    float* wc = wcb.data();
    while (((uintptr_t) wc & 63) != 0) ++wc;

    for (int k2 : k2s) {
        std::vector<uint32_t> tr((size_t) (K / 16) * (N / 16) * 4 * k2);
        for (auto& w : tr) w = rnd();
        kc::Exl3Part m;
        m.trellis = tr.data();
        m.k = K;
        m.n = N;
        m.k2 = k2;
        const float* xp[8];
        float *rp[8], *gp[8];
        for (int i = 0; i < 8; ++i) {
            xp[i] = x.data() + (size_t) i * K;
            rp[i] = ref.data() + (size_t) i * N;
            gp[i] = got.data() + (size_t) i * N;
        }
        for (int n = 1; n <= 8; ++n) {
            // Reference: tier 1 (AVX2, w16=false, shuf=false)
            kc::exl3_cpu_set_w16(false);
            kc::exl3_cpu_set_avx2_shuf(false);
            kc::exl3_cpu_rows_acc_n(m, xp, n, 0, K / 16, rp);

            // Compare all combos: (w16=false,shuf=true), (w16=true,shuf=false), (w16=true,shuf=true)
            for (int w16 = 0; w16 <= 1; ++w16) {
                for (int shuf = 0; shuf <= 1; ++shuf) {
                    if (!w16 && !shuf) continue;
                    kc::exl3_cpu_set_w16(w16 != 0);
                    kc::exl3_cpu_set_avx2_shuf(shuf != 0);
                    std::fill(got.begin(), got.end(), -999.0f);
                    kc::exl3_cpu_rows_acc_n(m, xp, n, 0, K / 16, gp);
                    for (int i = 0; i < n; ++i) {
                        if (std::memcmp(rp[i], gp[i], (size_t) N * 4) != 0) {
                            std::fprintf(stderr, "PARITY FAIL rows: k2=%d n=%d w16=%d shuf=%d tok=%d\n",
                                         k2, n, w16, shuf, i);
                            return false;
                        }
                    }
                    // Also check band_acc_n
                    std::fill(got.begin(), got.end(), -999.0f);
                    for (int c0 = 0; c0 < N; c0 += 128) {
                        float* gpb[8];
                        for (int i = 0; i < n; ++i) gpb[i] = gp[i] + c0;
                        kc::exl3_cpu_band_acc_n(m, xp, n, c0, 0, K / 16, gpb);
                    }
                    for (int i = 0; i < n; ++i) {
                        if (std::memcmp(rp[i], gp[i], (size_t) N * 4) != 0) {
                            std::fprintf(stderr, "PARITY FAIL band: k2=%d n=%d w16=%d shuf=%d tok=%d\n",
                                         k2, n, w16, shuf, i);
                            return false;
                        }
                    }
                    // Also check band_gemm
                    std::fill(got.begin(), got.end(), -999.0f);
                    kc::exl3_cpu_band_gemm(m, xp, n, 0, N / 128, gp, wc);
                    for (int i = 0; i < n; ++i) {
                        if (std::memcmp(rp[i], gp[i], (size_t) N * 4) != 0) {
                            std::fprintf(stderr, "PARITY FAIL gemm: k2=%d n=%d w16=%d shuf=%d tok=%d\n",
                                         k2, n, w16, shuf, i);
                            return false;
                        }
                    }
                }
            }
        }
    }
    std::printf("PARITY: ALL 11 bitrates x N=1..8 x (rows, band, gemm) x (w16, shuf): 0 bit diffs PASS\n");
    return true;
}

int main() {
    if (!parity_check()) return 1;

    kc::exl3_cpu_set_w16(true);
    kc::exl3_cpu_set_avx2_shuf(true);

    // 1. HOT single-thread rows_acc_cols_n benchmark on DS4 gate piece (ks=0..16, cols=0..1152 or 2304)
    std::printf("\n=== HOT 1-thread rows_acc_cols_n (DS4 gate piece: 256 x 2304, W16=1 SHUF=1) ===\n");
    std::vector<float> xin((size_t) 8 * E);
    for (auto& v : xin) v = (float) ((int) (rnd() % 2001) - 1000) / 400.0f;

    for (int k2 : {6, 5, 8}) {
        Expert ex;
        ex.init(k2);
        kc::Exl3Part p = ex.part(0);
        std::vector<float> xh((size_t) 8 * E), acc((size_t) 8 * FF);
        for (int i = 0; i < 8; ++i) kc::exl3_cpu_prepare(p, xin.data() + (size_t) i * E, xh.data() + (size_t) i * E);
        const float* xp[8];
        float* ap[8];
        for (int i = 0; i < 8; ++i) xp[i] = xh.data() + (size_t) i * E, ap[i] = acc.data() + (size_t) i * FF;

        for (int n : {1, 2, 3, 4, 5, 6, 8}) {
            kc::exl3_cpu_rows_acc_cols_n(p, xp, n, 0, 16, 0, FF, ap);
            const int reps = 200;
            double best = 1e30;
            for (int r = 0; r < 5; ++r) {
                auto t0 = clk::now();
                for (int it = 0; it < reps; ++it) kc::exl3_cpu_rows_acc_cols_n(p, xp, n, 0, 16, 0, FF, ap);
                best = std::min(best, secs(t0, clk::now()) / reps);
            }
            double weights = 256.0 * FF;
            std::printf("  K=%.1f (k2=%d) N=%d: %6.1f us/piece | %7.1f M w/s | %7.1f M w*tok/s | %.3f ms/exp-tok(1T)\n",
                        k2 / 2.0, k2, n, best * 1e6, weights / best / 1e6, weights * n / best / 1e6,
                        best / n * (3.0 * E * FF / weights) * 1e3);
        }
    }

    // 2. COLD 28-thread DS4 exl3_experts (full flow + split_cols, DRAM-cold rotating pool of 48 experts)
    std::printf("\n=== COLD 28-thread DS4 exl3_experts (E=5120 FF=2304, split_cols=1, flow=1, W16=1 SHUF=1) ===\n");
    std::vector<int> cpus;
    for (int i = 1; i < 28; ++i) cpus.push_back(i);  // physical cores 1..27 for workers, 0 for caller
    ds4::Pool pool(27, cpus, 200);
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(0, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }

    ds4::Exl3Lane c;
    c.E = E;
    c.FF = FF;
    c.NH = 1;
    c.slots = 64;
    c.lim = 10.0f;
    c.ff_off[0] = 0;
    c.ff_n[0] = FF;
    c.ff_stride = FF;
    c.split_w = 28;
    std::vector<float> c_xh((size_t) c.slots * 2 * E);
    std::vector<float> c_xsb((size_t) c.slots * 2 * (E / 128));
    std::vector<float> c_acc((size_t) c.slots * 2 * (E / 256) * FF);
    std::vector<float> c_xhd((size_t) c.slots * FF);
    std::vector<float> c_xsd((size_t) c.slots * (FF / 128));
    std::vector<float> c_accd((size_t) c.slots * (FF / 128) * E);
    std::vector<float> c_yd((size_t) c.slots * E);
    c.xh = c_xh.data(); c.xsb = c_xsb.data(); c.acc = c_acc.data();
    c.xhd = c_xhd.data(); c.xsd = c_xsd.data(); c.accd = c_accd.data();
    c.yd = c_yd.data();
    c.alloc_counters(1);

    auto nodes = [&](int n, const std::function<void(int)>* f, int) { pool.run(n, f[0]); };
    auto phase = [](int) {};

    for (int k2 : {6, 5}) {
        const int pool_n = 48;  // ~600 MB (> 70 MB L3)
        std::vector<Expert> exs(pool_n);
        for (int i = 0; i < pool_n; ++i) exs[i].init(k2);
        auto part = [&](int e, int, int r) { return exs[(size_t) e].part(r); };

        for (auto [ne, ntok] : std::vector<std::pair<int,int>>{{1,1}, {2,1}, {3,1}, {4,1}, {2,2}, {2,4}, {2,6}, {4,4}}) {
            std::vector<ds4::LaneEnt> ents((size_t) ne);
            auto run_call = [&](int base) {
                for (int i = 0; i < ne; ++i) {
                    ents[i].e = (base + i) % pool_n;
                    ents[i].n = ntok;
                    ents[i].slot0 = i * ntok;
                    for (int t = 0; t < ntok; ++t) ents[i].tok[t] = t;
                }
                ds4::exl3_experts(c, xin.data(), E, ents.data(), ne, part, nodes, phase, true);
            };
            run_call(0);
            double best = 1e30;
            const int calls = pool_n / ne;
            for (int pass = 0; pass < 4; ++pass) {
                auto t0 = clk::now();
                for (int b = 0; b + ne <= pool_n; b += ne) run_call(b);
                best = std::min(best, secs(t0, clk::now()) / calls);
            }
            const double exp_mb = 3.0 * E * FF * (k2 / 2.0) / 8.0 / 1e6;
            std::printf("  COLD K=%.1f ne=%d N=%d: %6.3f ms/call | %.3f ms/exp | %.3f ms/exp-tok | %.1f GB/s\n",
                        k2 / 2.0, ne, ntok, best * 1e3, best * 1e3 / ne, best * 1e3 / (ne * ntok),
                        ne * exp_mb / (best * 1e3));
        }
    }
    return 0;
}
