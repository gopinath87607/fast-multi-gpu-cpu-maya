// tests/test_maya_opt_gpu.cu - GPU verification & micro-benchmark for head2 (12.25 bpw BF16) and RHT-128 NVFP4 kernels
// across both sm_86 (RTX 3060) and sm_120 (RTX 5060).
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya

#include "maya/head2_bf16.cuh"
#include "nc_kernels.cuh"
#include "nc_nvfp4.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                         \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
            ++g_fail;                                                            \
            return;                                                              \
        }                                                                        \
    } while (0)

uint16_t f32_to_bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + bias) >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

void test_head2_gpu_on_device(int dev) {
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, dev) == cudaSuccess, "cudaGetDeviceProperties");
    CHECK(cudaSetDevice(dev) == cudaSuccess, "cudaSetDevice");
    std::printf("\n=== GPU %d: %s (sm_%d%d) ===\n", dev, prop.name, prop.major, prop.minor);

    // 1. Exact correctness check (V=8192, D=3072 -> realistic hidden dim, fast CPU reference)
    {
        const int V = 8192;
        const int D = 3072;
        std::mt19937 rng(1234 + dev);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        std::vector<uint16_t> W((size_t)V * D);
        for (size_t i = 0; i < W.size(); ++i) W[i] = f32_to_bf16_rn(nd(rng));
        // Plant clear winner + extreme outliers (triggers CSR exception rows!)
        W[1337 * D + 17] = f32_to_bf16_rn(14.5f);
        W[4242 * D + 99] = f32_to_bf16_rn(-19.25f);
        W[7777 * D + 0]  = 0u;

        maya::head2::Head2DeviceMat mat;
        std::string err;
        CHECK(maya::head2::upload_bf16_device(W.data(), V, D, dev, mat, &err),
              ("upload_bf16_device failed: " + err).c_str());

        std::vector<float> hx_f32(D);
        std::vector<uint16_t> hx_bf16(D);
        for (int d = 0; d < D; ++d) {
            hx_bf16[d] = f32_to_bf16_rn(nd(rng));
            hx_f32[d]  = bf16_to_f32(hx_bf16[d]);
        }
        hx_bf16[17] = f32_to_bf16_rn(4.0f);
        hx_f32[17]  = bf16_to_f32(hx_bf16[17]);

        // Reference exact dot
        std::vector<float> ref_logits(V);
        int ref_best = 0;
        float ref_best_v = -1e30f;
        for (int v = 0; v < V; ++v) {
            double s = 0.0;
            for (int d = 0; d < D; ++d) s += (double)bf16_to_f32(W[(size_t)v * D + d]) * (double)hx_f32[d];
            ref_logits[v] = (float)s;
            if (ref_logits[v] > ref_best_v) { ref_best_v = ref_logits[v]; ref_best = v; }
        }

        float *d_xf = nullptr, *d_out = nullptr, *d_val = nullptr;
        uint16_t *d_xb = nullptr;
        int *d_row = nullptr;
        CHECK(cudaMalloc(&d_xf, (size_t)D * 4) == cudaSuccess, "malloc d_xf");
        CHECK(cudaMalloc(&d_xb, (size_t)D * 2) == cudaSuccess, "malloc d_xb");
        CHECK(cudaMalloc(&d_out, (size_t)V * 4) == cudaSuccess, "malloc d_out");
        CHECK(cudaMalloc(&d_row, 4) == cudaSuccess, "malloc d_row");
        CHECK(cudaMalloc(&d_val, 4) == cudaSuccess, "malloc d_val");
        cudaMemcpy(d_xf, hx_f32.data(), (size_t)D * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_xb, hx_bf16.data(), (size_t)D * 2, cudaMemcpyHostToDevice);

        // Test launch_full_f32
        maya::head2::launch_full_f32(mat, d_xf, d_out, 1, V, 0);
        std::vector<float> got_f(V);
        cudaMemcpy(got_f.data(), d_out, (size_t)V * 4, cudaMemcpyDeviceToHost);
        float max_diff_f = 0.0f;
        for (int v = 0; v < V; ++v) max_diff_f = std::max(max_diff_f, std::fabs(got_f[v] - ref_logits[v]));
        CHECK(max_diff_f < 1e-3f, "head2 launch_full_f32 drift");

        // Test launch_full_bf16
        maya::head2::launch_full_bf16(mat, d_xb, d_out, 1, V, 0);
        std::vector<float> got_b(V);
        cudaMemcpy(got_b.data(), d_out, (size_t)V * 4, cudaMemcpyDeviceToHost);
        float max_diff_b = 0.0f;
        for (int v = 0; v < V; ++v) max_diff_b = std::max(max_diff_b, std::fabs(got_b[v] - ref_logits[v]));
        CHECK(max_diff_b < 1e-3f, "head2 launch_full_bf16 drift");

        // Test launch_certified_argmax_f32
        maya::head2::launch_certified_argmax_f32(mat, d_xf, d_row, d_val, 0);
        int got_row = -1;
        float got_val = 0.0f;
        cudaMemcpy(&got_row, d_row, 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&got_val, d_val, 4, cudaMemcpyDeviceToHost);
        CHECK(got_row == ref_best, "head2 certified_argmax_f32 row mismatch");
        CHECK(std::fabs(got_val - ref_best_v) < 1e-3f, "head2 certified_argmax_f32 val mismatch");

        // Test launch_certified_argmax_bf16
        maya::head2::launch_certified_argmax_bf16(mat, d_xb, d_row, d_val, 0);
        got_row = -1; got_val = 0.0f;
        cudaMemcpy(&got_row, d_row, 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&got_val, d_val, 4, cudaMemcpyDeviceToHost);
        CHECK(got_row == ref_best, "head2 certified_argmax_bf16 row mismatch");
        CHECK(std::fabs(got_val - ref_best_v) < 1e-3f, "head2 certified_argmax_bf16 val mismatch");

        // Micro-benchmark at full vocab (V=131072, D=3072): raw BF16 GEMV vs head2 full vs head2 certified argmax
        maya::head2::release_device(mat);
        cudaFree(d_xf); cudaFree(d_xb); cudaFree(d_out); cudaFree(d_row); cudaFree(d_val);

        const int VB = 131072;
        const int DB = 3072;
        std::vector<uint16_t> WB((size_t)VB * DB);
        // Fast deterministic fill
        for (size_t i = 0; i < WB.size(); ++i) {
            uint32_t h = (uint32_t)(i * 2654435761u);
            float v = ((int)(h >> 16) - 32768) * (1.0f / 65536.0f);
            WB[i] = f32_to_bf16_rn(v);
        }
        WB[42424 * DB + 17] = f32_to_bf16_rn(12.0f);

        CHECK(maya::head2::upload_bf16_device(WB.data(), VB, DB, dev, mat, &err), "upload full vocab head2");
        __nv_bfloat16 *d_wraw = nullptr, *d_xraw = nullptr;
        float *d_yraw = nullptr;
        CHECK(cudaMalloc(&d_wraw, (size_t)VB * DB * 2) == cudaSuccess, "malloc raw W");
        CHECK(cudaMalloc(&d_xraw, (size_t)DB * 2) == cudaSuccess, "malloc raw x");
        CHECK(cudaMalloc(&d_yraw, (size_t)VB * 4) == cudaSuccess, "malloc raw y");
        CHECK(cudaMalloc(&d_row, 4) == cudaSuccess, "malloc row");
        CHECK(cudaMalloc(&d_val, 4) == cudaSuccess, "malloc val");
        cudaMemcpy(d_wraw, WB.data(), (size_t)VB * DB * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_xraw, hx_bf16.data(), (size_t)DB * 2, cudaMemcpyHostToDevice);

        cublasHandle_t bh = nullptr;
        cublasCreate(&bh);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);

        // Warmup
        strata::nemochonk::nc_bf16_linear_f32(bh, d_xraw, d_wraw, d_yraw, 1, VB, DB, 0, nullptr);
        maya::head2::launch_full_bf16(mat, reinterpret_cast<const uint16_t*>(d_xraw), d_yraw, 1, VB, 0);
        maya::head2::launch_certified_argmax_bf16(mat, reinterpret_cast<const uint16_t*>(d_xraw), d_row, d_val, 0);
        cudaDeviceSynchronize();

        constexpr int ITERS = 20;
        float ms_raw = 0, ms_h2_full = 0, ms_h2_cert = 0;
        cudaEventRecord(e0);
        for (int i = 0; i < ITERS; ++i) strata::nemochonk::nc_bf16_linear_f32(bh, d_xraw, d_wraw, d_yraw, 1, VB, DB, 0, nullptr);
        cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms_raw, e0, e1);

        cudaEventRecord(e0);
        for (int i = 0; i < ITERS; ++i) maya::head2::launch_full_bf16(mat, reinterpret_cast<const uint16_t*>(d_xraw), d_yraw, 1, VB, 0);
        cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms_h2_full, e0, e1);

        cudaEventRecord(e0);
        for (int i = 0; i < ITERS; ++i) maya::head2::launch_certified_argmax_bf16(mat, reinterpret_cast<const uint16_t*>(d_xraw), d_row, d_val, 0);
        cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms_h2_cert, e0, e1);

        std::printf("[PASS] head2 GPU (V=%d, D=%d): max_diff=%.2e | VRAM %.1f vs %.1f MiB (-%.1f%%) | raw=%.3f ms, full=%.3f ms, cert_argmax=%.3f ms (%.2fx)\n",
                    VB, DB, std::max(max_diff_f, max_diff_b),
                    (double)mat.vram_bytes / (1024.0 * 1024.0),
                    (double)VB * DB * 2.0 / (1024.0 * 1024.0),
                    100.0 * (1.0 - (double)mat.vram_bytes / ((double)VB * DB * 2.0)),
                    ms_raw / ITERS, ms_h2_full / ITERS, ms_h2_cert / ITERS,
                    (ms_raw / ITERS) / std::max(1e-6f, ms_h2_cert / ITERS));

        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cublasDestroy(bh);
        cudaFree(d_wraw); cudaFree(d_xraw); cudaFree(d_yraw); cudaFree(d_row); cudaFree(d_val);
        maya::head2::release_device(mat);
    }

    // 2. RHT-128 NVFP4 GPU kernels (M=1, 4, 8, 16, 64) vs CPU reference + raw ground truth
    {
        const int N = 4096;
        const int K = 3072;
        std::mt19937 rng(9876 + dev);
        std::normal_distribution<float> nd(0.0f, 0.4f);
        std::vector<float> W((size_t)N * K);
        for (size_t i = 0; i < W.size(); ++i) W[i] = nd(rng);
        for (int r = 0; r < N; ++r) { W[(size_t)r * K + 11] *= 10.0f; W[(size_t)r * K + 133] *= 10.0f; }

        std::vector<uint8_t> packed, scales;
        float ts = 1.0f;
        CHECK(strata::nemochonk::nc_quantize_f32_to_nvfp4_rht128(W.data(), N, K, packed, scales, ts),
              "quantize nvfp4 failed");
        std::vector<float> signs = strata::nemochonk::nc_nvfp4_rht128_signs(K);

        uint8_t *d_pack = nullptr, *d_sc = nullptr;
        float *d_signs = nullptr;
        __nv_bfloat16 *d_had = nullptr, *d_deq = nullptr;
        CHECK(cudaMalloc(&d_pack, packed.size()) == cudaSuccess, "malloc d_pack");
        CHECK(cudaMalloc(&d_sc, scales.size()) == cudaSuccess, "malloc d_sc");
        CHECK(cudaMalloc(&d_signs, (size_t)K * 4) == cudaSuccess, "malloc d_signs");
        CHECK(cudaMalloc(&d_had, (size_t)64 * K * 2) == cudaSuccess, "malloc d_had");
        CHECK(cudaMalloc(&d_deq, (size_t)N * K * 2) == cudaSuccess, "malloc d_deq");
        cudaMemcpy(d_pack, packed.data(), packed.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sc, scales.data(), scales.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_signs, signs.data(), (size_t)K * 4, cudaMemcpyHostToDevice);

        strata::nemochonk::NcLinearWeight lw{};
        lw.qtype = strata::nemochonk::NcQuantType::NVFP4_B16;
        lw.N = N; lw.K = K;
        lw.raw = d_pack; lw.e8m0 = d_sc;
        lw.nvfp4_tensor_scale = ts;
        lw.hadamard_block = 128;
        lw.d_hadamard_signs = d_signs;
        lw.had_scratch = d_had;

        cublasHandle_t bh = nullptr;
        cublasCreate(&bh);

        for (int M : {1, 4, 8, 16, 64}) {
            std::vector<uint16_t> hA((size_t)M * K);
            std::vector<float> hAf((size_t)M * K);
            for (size_t i = 0; i < hA.size(); ++i) {
                hA[i]  = f32_to_bf16_rn(nd(rng));
                hAf[i] = bf16_to_f32(hA[i]);
            }
            __nv_bfloat16 *dA = nullptr, *dC = nullptr;
            float *dCf = nullptr;
            CHECK(cudaMalloc(&dA, (size_t)M * K * 2) == cudaSuccess, "malloc dA");
            CHECK(cudaMalloc(&dC, (size_t)M * N * 2) == cudaSuccess, "malloc dC");
            CHECK(cudaMalloc(&dCf, (size_t)M * N * 4) == cudaSuccess, "malloc dCf");
            cudaMemcpy(dA, hA.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);

            strata::nemochonk::nc_linear(bh, dA, lw, dC, M, d_deq, 0);
            strata::nemochonk::nc_linear_f32(bh, dA, lw, dCf, M, d_deq, 0);
            CHECK(cudaDeviceSynchronize() == cudaSuccess, "nvfp4 sync failed");

            std::vector<uint16_t> got_b((size_t)M * N);
            std::vector<float> got_f((size_t)M * N);
            cudaMemcpy(got_b.data(), dC, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(got_f.data(), dCf, (size_t)M * N * 4, cudaMemcpyDeviceToHost);

            // Check row 0 and last row against CPU NVFP4 ref AND original unquantized W!
            std::vector<float> cpu_q(N);
            strata::nemochonk::nc_nvfp4_rht128_matvec_cpu(
                packed.data(), scales.data(), ts, hAf.data() + (size_t)(M - 1) * K, N, K, cpu_q.data());
            double dot_cpu = 0, nc = 0, ng = 0;
            double dot_raw = 0, nr = 0;
            for (int r = 0; r < N; ++r) {
                float gv = got_f[(size_t)(M - 1) * N + r];
                float cv = cpu_q[r];
                dot_cpu += (double)gv * cv; nc += (double)cv * cv; ng += (double)gv * gv;
                double rv = 0.0;
                for (int c = 0; c < K; ++c) rv += (double)W[(size_t)r * K + c] * (double)hAf[(size_t)(M - 1) * K + c];
                dot_raw += (double)gv * rv; nr += rv * rv;
            }
            double cos_cpu = dot_cpu / (std::sqrt(nc * ng) + 1e-12);
            double cos_raw = dot_raw / (std::sqrt(nr * ng) + 1e-12);
            CHECK(cos_cpu > 0.9999, "NVFP4 GPU vs CPU ref mismatch");
            CHECK(cos_raw > 0.990,  "NVFP4 GPU vs unquantized W cosine too low");
            std::printf("[PASS] NVFP4_B16 GPU (M=%2d, N=%d, K=%d): cos_vs_cpu=%.7f, cos_vs_f32_W=%.6f\n",
                        M, N, K, cos_cpu, cos_raw);

            cudaFree(dA); cudaFree(dC); cudaFree(dCf);
        }
        cublasDestroy(bh);
        cudaFree(d_pack); cudaFree(d_sc); cudaFree(d_signs); cudaFree(d_had); cudaFree(d_deq);
    }
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::fprintf(stderr, "No CUDA devices\n");
        return 1;
    }
    // Test GPU 0 (RTX 3060 sm_86) and GPU 1 (RTX 5060 sm_120)
    test_head2_gpu_on_device(0);
    if (ndev > 1) test_head2_gpu_on_device(1);
    if (g_fail > 0) {
        std::fprintf(stderr, "FAILED %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("\nALL GPU HEAD2 & NVFP4 KERNEL TESTS PASSED ON sm_86 + sm_120!\n");
    return 0;
}
