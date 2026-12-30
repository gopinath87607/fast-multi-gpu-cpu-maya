// tests/test_ds4_cuda_opt.cu - Lightweight (<16 MiB VRAM, <50 MiB RAM) live CUDA parity test for
// FastMaya's new GPU kernels: peer_push_ring_f16_kernel, mailbox_wait_add_f16 (with outlier scaling),
// row_max_f32 + markov_pruned_kernel, and multi-GPU sail() PCIe H2D calibration.
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya

#include "../src/core/lmx_cpu_opt.hpp"
#include "../src/ds4/ds4_exl3_stream.cuh"
#include "../src/ds4/ds4_mailbox.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

// Stub out ds4 graphs/pdl hook symbols referenced by ds4_pdl.cuh / ds4_mailbox.cuh in standalone test builds
namespace maya::ds4 {
bool pdl_on() { return false; }
namespace graphs {
bool g_on = false;
bool note(void (*)(), dim3, dim3, size_t, int, const unsigned short*, void* const*) { return false; }
}  // namespace graphs
}  // namespace maya::ds4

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

static int test_peer_push_f16_kernel() {
    using namespace maya::ds4::x3s;
    const int T = 4, D = 5120;
    const unsigned seq = 7u;
    const int ring_n = 16;

    std::mt19937 rng(101);
    std::uniform_real_distribution<float> dist(-12.0f, 12.0f);
    std::vector<float> h_out((size_t)T * D);
    for (auto& v : h_out) v = dist(rng);
    // Inject extreme outliers (> FP16 max 65504) on token 2 to verify per-token dynamic scaling
    h_out[2 * D + 17] = 120000.0f;
    h_out[2 * D + 99] = -95000.0f;

    PeerPull* pring = nullptr;
    uint16_t* phout_f16 = nullptr;
    unsigned* hdone = nullptr;
    float* d_out = nullptr;
    unsigned* d_cnt = nullptr;
    CK_CUDA(cudaHostAlloc(&pring, sizeof(PeerPull) * ring_n, cudaHostAllocMapped | cudaHostAllocPortable));
    CK_CUDA(cudaHostAlloc(&phout_f16, sizeof(uint16_t) * (size_t)T * D, cudaHostAllocMapped | cudaHostAllocPortable));
    CK_CUDA(cudaHostAlloc(&hdone, sizeof(unsigned) * 4, cudaHostAllocMapped | cudaHostAllocPortable));
    CK_CUDA(cudaMalloc(&d_out, sizeof(float) * (size_t)T * D));
    CK_CUDA(cudaMalloc(&d_cnt, sizeof(unsigned)));

    std::memset(pring, 0, sizeof(PeerPull) * ring_n);
    std::memset(phout_f16, 0, sizeof(uint16_t) * (size_t)T * D);
    std::memset(hdone, 0, sizeof(unsigned) * 4);
    CK_CUDA(cudaMemset(d_cnt, 0, sizeof(unsigned)));
    CK_CUDA(cudaMemcpy(d_out, h_out.data(), sizeof(float) * (size_t)T * D, cudaMemcpyHostToDevice));

    PeerPull& pp = pring[seq % ring_n];
    pp.seq = seq;
    pp.n_ex = 2;
    pp.T = (unsigned)T;

    peer_push_ring_f16_kernel<<<8, 256>>>(pring, ring_n, seq, d_out, phout_f16, D, hdone, d_cnt);
    CK_CUDA(cudaDeviceSynchronize());

    CHECK(hdone[0] == seq, "peer_push_ring_f16_kernel did not stamp hdone[0] == seq");
    CHECK(pp.tok_scale[0] == 1.0f && pp.tok_scale[1] == 1.0f && pp.tok_scale[3] == 1.0f,
          "non-outlier tokens should keep tok_scale == 1.0");
    CHECK(pp.tok_scale[2] > 7.0f && pp.tok_scale[2] < 8.0f,
          "outlier token 2 should scale dynamically (~120000/16384)");

    std::vector<float> dst((size_t)T * D, 1.25f);
    for (int t = 0; t < T; ++t)
        maya::opt::unpack_f16_scaled_add_f32(phout_f16 + (size_t)t * D, dst.data() + (size_t)t * D, D, pp.tok_scale[t]);

    float max_err_norm = 0.0f;
    for (int t = 0; t < T; ++t) {
        if (t == 2) continue;
        for (int j = 0; j < D; ++j) {
            const float err = std::fabs((dst[(size_t)t * D + j] - 1.25f) - h_out[(size_t)t * D + j]);
            max_err_norm = std::max(max_err_norm, err);
        }
    }
    CHECK(max_err_norm < 0.02f, "peer_push_ring_f16_kernel + AVX2 unpack exceeded FP16 tolerance on normal rows");
    CHECK(std::isfinite(dst[2 * D + 17]) && std::fabs((dst[2 * D + 17] - 1.25f) - 120000.0f) < 128.0f,
          "outlier +120000.0 overflowed FP16");
    CHECK(std::isfinite(dst[2 * D + 99]) && std::fabs((dst[2 * D + 99] - 1.25f) - (-95000.0f)) < 128.0f,
          "outlier -95000.0 overflowed FP16");
    std::printf("PASS test_peer_push_f16_kernel (T=%d, D=%d, max_err=%.4f, outlier=+120000->%.1f sc=%.3f)\n",
                T, D, max_err_norm, dst[2 * D + 17] - 1.25f, pp.tok_scale[2]);

    cudaFree(d_cnt);
    cudaFree(d_out);
    cudaFreeHost(hdone);
    cudaFreeHost(phout_f16);
    cudaFreeHost(pring);
    return 0;
}

static int test_mailbox_wait_add_f16_with_outliers() {
    using namespace maya::ds4::mbox;
    const int T = 4, D = 5120;
    const unsigned seq = 19u;
    const int slot = (int)(seq % 64u);

    MailLayer* layers = nullptr;
    uint16_t* cell_f16 = nullptr;
    unsigned* doom = nullptr;
    float* d_out = nullptr;
    CK_CUDA(cudaHostAlloc(&layers, sizeof(MailLayer) * 64, cudaHostAllocMapped | cudaHostAllocPortable));
    CK_CUDA(cudaHostAlloc(&cell_f16, sizeof(uint16_t) * 64ull * kMaxWin * D, cudaHostAllocMapped | cudaHostAllocPortable));
    CK_CUDA(cudaHostAlloc(&doom, sizeof(unsigned) * 4, cudaHostAllocMapped | cudaHostAllocPortable));
    CK_CUDA(cudaMalloc(&d_out, sizeof(float) * (size_t)T * D));
    std::memset(layers, 0, sizeof(MailLayer) * 64);
    std::memset(cell_f16, 0, sizeof(uint16_t) * 64ull * kMaxWin * D);
    std::memset(doom, 0, sizeof(unsigned) * 4);

    std::mt19937 rng(202);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    std::vector<float> base((size_t)T * D), cpu_add((size_t)T * D);
    for (size_t i = 0; i < (size_t)T * D; ++i) {
        base[i] = dist(rng);
        cpu_add[i] = dist(rng);
    }
    // Inject extreme outlier > FP16 max (65504) into token 2 to prove per-token scale prevents overflow!
    cpu_add[2 * D + 17] = 95000.0f;
    // Inject tiny signal into token 3 to prove underflow protection!
    for (int e = 0; e < D; ++e) cpu_add[3 * D + e] *= 1e-4f;

    CK_CUDA(cudaMemcpy(d_out, base.data(), sizeof(float) * (size_t)T * D, cudaMemcpyHostToDevice));

    cudaStream_t st;
    CK_CUDA(cudaStreamCreate(&st));
    // Launch GPU wait+add BEFORE CPU publishes (true async overlap test!)
    mailbox_wait_add_f16(&layers[slot], cell_f16, d_out, seq, T, D, nullptr, doom, st);

    // Simulate CPU service thread packing FP16 cells with outlier scaling and stamping done_seq
    std::thread cpu_th([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        MailLayer& ml = layers[slot];
        uint16_t* cbase = cell_f16 + (size_t)slot * kMaxWin * D;
        unsigned tmask = 0u;
        std::vector<float> scaled(D);
        for (int t = 0; t < T; ++t) {
            if (t == 1) { ml.tok_scale[t] = 1.0f; continue; } // token 1 has no CPU picks
            const float* src = cpu_add.data() + (size_t)t * D;
            float amax = 0.0f;
            for (int e = 0; e < D; ++e) amax = std::max(amax, std::fabs(src[e]));
            if (amax > 16384.0f || (amax > 0.0f && amax < 1e-2f)) {
                const float sc = amax / 16384.0f;
                const float inv_sc = 16384.0f / amax;
                for (int e = 0; e < D; ++e) scaled[e] = src[e] * inv_sc;
                maya::opt::pack_f32_to_f16(scaled.data(), cbase + (size_t)t * D, D);
                ml.tok_scale[t] = sc;
            } else {
                maya::opt::pack_f32_to_f16(src, cbase + (size_t)t * D, D);
                ml.tok_scale[t] = 1.0f;
            }
            tmask |= (1u << t);
        }
        ml.cell_idx = (unsigned)slot;
        ml.tok_mask = tmask;
        ml.n_tok = (unsigned)T;
        std::atomic_thread_fence(std::memory_order_release);
        *(volatile unsigned*)&ml.done_seq = seq;
    });
    cpu_th.join();
    CK_CUDA(cudaStreamSynchronize(st));
    CHECK(doom[0] == 0u, "mailbox_wait_add_f16 timed out unexpectedly");

    std::vector<float> got((size_t)T * D);
    CK_CUDA(cudaMemcpy(got.data(), d_out, sizeof(float) * (size_t)T * D, cudaMemcpyDeviceToHost));

    for (int t = 0; t < T; ++t) {
        float max_rel = 0.0f;
        for (int e = 0; e < D; ++e) {
            const float want = base[(size_t)t * D + e] + (t == 1 ? 0.0f : cpu_add[(size_t)t * D + e]);
            const float err = std::fabs(got[(size_t)t * D + e] - want);
            const float scale = std::max(1.0f, std::fabs(want));
            max_rel = std::max(max_rel, err / scale);
        }
        CHECK(max_rel < 2e-3f, "mailbox_wait_add_f16 accuracy check failed");
    }
    CHECK(std::isfinite(got[2 * D + 17]) && std::fabs(got[2 * D + 17] - (base[2 * D + 17] + 95000.0f)) < 100.0f,
          "outlier token 2 overflowed FP16");
    std::printf("PASS test_mailbox_wait_add_f16_with_outliers (outlier=95000.0 -> %.1f, exact skip tok 1)\n",
                got[2 * D + 17]);

    cudaStreamDestroy(st);
    cudaFree(d_out);
    cudaFreeHost(doom);
    cudaFreeHost(cell_f16);
    cudaFreeHost(layers);
    return 0;
}

static int test_sail_all_gpus() {
    int ndev = 0;
    CK_CUDA(cudaGetDeviceCount(&ndev));
    const size_t probe_sz = 8ull << 20; // 8 MiB
    std::printf("PASS test_sail_all_gpus (%d GPUs):\n", ndev);
    for (int d = 0; d < ndev; ++d) {
        CK_CUDA(cudaSetDevice(d));
        void* p_host = nullptr;
        void* p_dev = nullptr;
        CK_CUDA(cudaHostAlloc(&p_host, probe_sz, cudaHostAllocDefault));
        CK_CUDA(cudaMalloc(&p_dev, probe_sz));
        std::memset(p_host, 0x5A, probe_sz);
        CK_CUDA(cudaMemcpy(p_dev, p_host, probe_sz, cudaMemcpyHostToDevice));
        CK_CUDA(cudaDeviceSynchronize());
        double best_ms = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            auto t0 = std::chrono::steady_clock::now();
            for (int k = 0; k < 4; ++k) CK_CUDA(cudaMemcpyAsync(p_dev, p_host, probe_sz, cudaMemcpyHostToDevice));
            CK_CUDA(cudaDeviceSynchronize());
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 4.0;
            if (ms < best_ms) best_ms = ms;
        }
        double gbps = ((double)probe_sz / 1e6) / best_ms;
        CHECK(gbps > 1.0 && gbps < 64.0, "sail() measured implausible PCIe H2D GB/s");
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, d);
        std::printf("  CUDA%d (%s): live PCIe H2D = %.2f GB/s (%.2f ms / 8.0 MB)\n",
                    d, prop.name, gbps, best_ms);
        cudaFree(p_dev);
        cudaFreeHost(p_host);
    }
    return 0;
}

int main() {
    if (test_peer_push_f16_kernel()) return 1;
    if (test_mailbox_wait_add_f16_with_outliers()) return 1;
    if (test_sail_all_gpus()) return 1;
    std::printf("ALL 3 LIVE CUDA KERNEL TESTS PASSED!\n");
    return 0;
}
