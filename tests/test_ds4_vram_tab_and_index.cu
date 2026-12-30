// tests/test_ds4_vram_tab_and_index.cu - Lightweight (<16 MiB VRAM) CUDA regression test for:
//   1. compact_table_updates() last-write-wins deduplication (small <=64 and large >64 paths)
//   2. tab_set() live GPU parity across reused host-mapped pinned slots (kTabIn=4) under
//      same-tick map+evict sequences that previously caused parallel warp write-write races
//      leaving stale non-zero vram_tab entries (Bug #3 / DS4_RECENT_SCORE=1)
//   3. index_score() with DS4_INDEX_TC=1 (CUDA int8 MMA) vs scalar index_score_kernel on
//      FP4-packed keys with sb==0, tiny sb=1..5 + small queries, and subnormal queries (a<1e-35f)
//      that previously wrapped (127 + ea + q0) << 23 into -INFINITY / NaN.
//
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya

#include "../src/ds4/ds4_cache_swap.hpp"
#include "../src/ds4/ds4_kernels.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK_CUDA(call)                                                                  \
    do {                                                                               \
        cudaError_t _e = (call);                                                       \
        if (_e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,          \
                         cudaGetErrorString(_e));                                      \
            return 1;                                                                  \
        }                                                                              \
    } while (0)

#define CHECK(cond, msg)                                                               \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);       \
            return 1;                                                                  \
        }                                                                              \
    } while (0)

static int test_compact_table_updates() {
    using maya::ds4::compact_table_updates;

    // 1. Small path (<=64): exact rc_tick same-tick map+evict pattern
    std::vector<unsigned long long> p = {
        0x1000ull, 0x78b836d3b000ull,  // Loop 2: map e=39
        0x2000ull, 0x78b84e799800ull,  // Loop 2: map e=135
        0x1000ull, 0ull,               // Loop 3: evict e=39 in same tick
        0x3000ull, 0x78b85e3d8800ull,  // Loop 2: map e=282
        0x2000ull, 0x78b86e017800ull,  // Overwrite e=135 with newer ptr
        0x2000ull, 0ull,               // Evict e=135
    };
    compact_table_updates(p);
    CHECK(p.size() == 6, "small path expected 3 unique pairs");
    CHECK(p[0] == 0x1000ull && p[1] == 0ull, "e=39 must retain last write (0)");
    CHECK(p[2] == 0x2000ull && p[3] == 0ull, "e=135 must retain last write (0)");
    CHECK(p[4] == 0x3000ull && p[5] == 0x78b85e3d8800ull, "e=282 must retain ptr");

    // 2. Large path (>64): 200 pairs touching 80 unique addresses
    std::vector<unsigned long long> big;
    std::vector<unsigned long long> ref(80, 0ull);
    for (int i = 0; i < 200; ++i) {
        const unsigned long long idx = (unsigned long long)(i % 80);
        const unsigned long long val = (i >= 120 && (idx % 3 == 0)) ? 0ull : (0xAAA00000ull + (unsigned long long)i * 16);
        big.push_back(0x900000ull + idx * 8);
        big.push_back(val);
        ref[(size_t)idx] = val;
    }
    compact_table_updates(big);
    CHECK(big.size() == 160, "large path expected 80 unique pairs");
    for (size_t i = 0; i < big.size(); i += 2) {
        const size_t idx = (size_t)((big[i] - 0x900000ull) / 8);
        CHECK(idx < 80 && big[i + 1] == ref[idx], "large path value mismatch");
    }
    std::printf("PASS test_compact_table_updates (small + large paths)\n");
    return 0;
}

static int test_tab_set_live_gpu() {
    using maya::ds4::compact_table_updates;
    using maya::ds4::tab_set;
    using maya::ds4::take_table_input;

    constexpr int kExp = 384;
    constexpr int kTabIn = 4;
    constexpr int kRcUpd = 256;
    cudaStream_t st = nullptr;
    CK_CUDA(cudaStreamCreate(&st));

    unsigned long long* d_vtab = nullptr;
    CK_CUDA(cudaMalloc(&d_vtab, (size_t)kExp * 8));
    CK_CUDA(cudaMemset(d_vtab, 0, (size_t)kExp * 8));

    unsigned long long* rc_upd = nullptr;
    CK_CUDA(cudaHostAlloc(&rc_upd, (size_t)kTabIn * 2 * kRcUpd * 8, cudaHostAllocMapped | cudaHostAllocPortable));
    cudaEvent_t ev[kTabIn];
    for (int k = 0; k < kTabIn; ++k) CK_CUDA(cudaEventCreateWithFlags(&ev[k], cudaEventDisableTiming));

    std::vector<unsigned long long> ref(kExp, 0ull);
    std::mt19937 rng(2026);
    int tab_next = 0;

    for (int tick = 1; tick <= 500; ++tick) {
        std::vector<unsigned long long> u;
        // Inject 12 same-tick map+evict conflicts + 12 normal updates every tick
        for (int j = 0; j < 12; ++j) {
            const int e = (int)(rng() % kExp);
            const unsigned long long ptr = 0x78b800000000ull + (unsigned long long)(tick * 64 + j) * 4096ull;
            u.push_back((unsigned long long)(d_vtab + e));
            u.push_back(ptr);
            // Evict in the exact same tick (reproduces DS4_RECENT_SCORE=1 Loop 2 + Loop 3)
            u.push_back((unsigned long long)(d_vtab + e));
            u.push_back(0ull);
            ref[(size_t)e] = 0ull;
        }
        for (int j = 0; j < 12; ++j) {
            const int e = (int)(rng() % kExp);
            const unsigned long long val = (tick + j) & 1 ? (0x78b600000000ull + (unsigned long long)(tick * 32 + j) * 4096ull) : 0ull;
            u.push_back((unsigned long long)(d_vtab + e));
            u.push_back(val);
            ref[(size_t)e] = val;
        }
        compact_table_updates(u);
        const int k = take_table_input(tab_next, kTabIn, [&](int i) {
            const cudaError_t q = cudaEventQuery(ev[i]);
            return q == cudaSuccess ? 0 : q == cudaErrorNotReady ? 1 : -1;
        }, [&](int i) {
            return cudaEventSynchronize(ev[i]) == cudaSuccess;
        });
        CHECK(k >= 0, "take_table_input failed");
        const int n = (int)(u.size() / 2);
        unsigned long long* in = rc_upd + (size_t)k * 2 * kRcUpd;
        std::memcpy(in, u.data(), (size_t)n * 16);
        tab_set(in, n, st);
        CK_CUDA(cudaEventRecord(ev[k], st));
    }
    CK_CUDA(cudaStreamSynchronize(st));

    std::vector<unsigned long long> got(kExp, 0ull);
    CK_CUDA(cudaMemcpy(got.data(), d_vtab, (size_t)kExp * 8, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int e = 0; e < kExp; ++e) if (got[(size_t)e] != ref[(size_t)e]) ++bad;
    CHECK(bad == 0, "tab_set live GPU parity mismatch after 500 rapid conflict ticks");
    std::printf("PASS test_tab_set_live_gpu (500 ticks, 0/%d bad)\n", kExp);

    for (int k = 0; k < kTabIn; ++k) cudaEventDestroy(ev[k]);
    cudaFreeHost(rc_upd);
    cudaFree(d_vtab);
    cudaStreamDestroy(st);
    return 0;
}

static int test_index_score_tc_edge_scales() {
    using namespace maya::ds4;
    setenv("DS4_INDEX_TC", "1", 1);

    constexpr int heads = 32;
    constexpr int hd = 128;
    constexpr int T = 4;
    constexpr int N = 256;  // 2 tiles of 128 keys
    constexpr size_t RB = kv_row_bytes(kKvFp4p, hd);

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> u_qgrid(-8, 8);

    std::vector<float> h_q((size_t)T * heads * hd, 0.0f);
    std::vector<float> h_w((size_t)T * 64, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < heads; ++h) {
            h_w[(size_t)t * 64 + h] = (h % 5 == 0) ? -0.25f : 0.5f;
            for (int c = 0; c < hd; ++c) {
                float v = 0.0f;
                if (t == 0) v = (float)u_qgrid(rng) * 0.125f;         // exact 4-bit grid query (matches finish_vec FP4 queries)
                else if (t == 1) v = (float)u_qgrid(rng) * (1.0f / 65536.0f);  // tiny exact-grid query (q0 ~ -16)
                else if (t == 2) v = (c < 32) ? 1.0e-40f : (float)u_qgrid(rng) * (1.0f / 65536.0f);  // subnormal + tiny exact-grid
                else v = 0.0f;                                        // all-zero query
                h_q[((size_t)t * heads + h) * hd + c] = v;
            }
        }
    }

    std::vector<uint8_t> h_k((size_t)N * RB, 0u);
    for (int p = 0; p < N; ++p) {
        uint8_t* kr = h_k.data() + (size_t)p * RB;
        for (int b = 0; b < hd / 2; ++b) kr[b] = (uint8_t)(rng() & 0xffu);
        for (int g = 0; g < hd / 32; ++g) {
            if (p < 64) kr[hd / 2 + g] = 0u;                  // sb == 0 (previously wrapped -> -INFINITY / NaN!)
            else if (p < 128) kr[hd / 2 + g] = (uint8_t)(1 + (p + g) % 6);  // sb = 1..6 (127+ea+q0 <= 0!)
            else if (p < 192) kr[hd / 2 + g] = (uint8_t)(124 + (p + g) % 8);  // normal scales ~2^-3..2^4
            else kr[hd / 2 + g] = (g == 0) ? 0u : (uint8_t)(126 + (p % 4));  // mixed sb==0 + normal
        }
    }

    float *d_q = nullptr, *d_w = nullptr, *d_out_tc = nullptr, *d_out_ref = nullptr;
    uint8_t* d_k = nullptr;
    CK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_k, h_k.size()));
    CK_CUDA(cudaMalloc(&d_out_tc, (size_t)T * N * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_out_ref, (size_t)T * N * sizeof(float)));
    CK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice));

    Rows lim{};
    for (int t = 0; t < T; ++t) {
        lim.n[t] = N;
        lim.k[t] = 0;
    }

    index_score(d_q, d_w, d_k, heads, hd, T, N, nullptr, 0, 1, lim, d_out_tc, N, 0, kKvFp4p, true);
    index_score(d_q, d_w, d_k, heads, hd, T, N, nullptr, 0, 1, lim, d_out_ref, N, 0, kKvFp4p, false);
    CK_CUDA(cudaDeviceSynchronize());

    std::vector<float> out_tc((size_t)T * N), out_ref((size_t)T * N);
    CK_CUDA(cudaMemcpy(out_tc.data(), d_out_tc, out_tc.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK_CUDA(cudaMemcpy(out_ref.data(), d_out_ref, out_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int nonfinite = 0;
    int sb0_nonzero = 0;
    float max_rel = 0.0f;
    for (int t = 0; t < T; ++t) {
        for (int p = 0; p < N; ++p) {
            const float a = out_tc[(size_t)t * N + p];
            const float b = out_ref[(size_t)t * N + p];
            if (!std::isfinite(a)) ++nonfinite;
            if (p < 64 && a != 0.0f) ++sb0_nonzero;
            const float denom = std::max(1.0f, std::fabs(b));
            const float rel = std::fabs(a - b) / denom;
            if (rel > max_rel) max_rel = rel;
        }
    }
    CHECK(nonfinite == 0, "index_score_tc_kernel produced NaN/Inf on sb==0 / tiny scales / subnormal queries");
    CHECK(sb0_nonzero == 0, "index_score_tc_kernel produced non-zero score for sb==0 rows");
    CHECK(max_rel < 1e-4f, "index_score_tc_kernel diverged from scalar index_score_kernel");
    std::printf("PASS test_index_score_tc_edge_scales (T=%d, N=%d, nonfinite=%d, sb0_nonzero=%d, max_rel=%.6f)\n",
                T, N, nonfinite, sb0_nonzero, max_rel);

    cudaFree(d_out_ref);
    cudaFree(d_out_tc);
    cudaFree(d_k);
    cudaFree(d_w);
    cudaFree(d_q);
    return 0;
}

int main() {
    int rc = 0;
    rc |= test_compact_table_updates();
    rc |= test_tab_set_live_gpu();
    rc |= test_index_score_tc_edge_scales();
    if (rc == 0) std::printf("test_ds4_vram_tab_and_index: ALL PASSED\n");
    return rc;
}
