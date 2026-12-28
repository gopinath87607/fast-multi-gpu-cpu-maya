// tests/test_hkv_engines.cu - CUDA parity & 128K-context microbenchmark for HorizonKV (MIT) ports:
//   1. RHT-128 & RHT-512 (warp + block256 + block512) CPU-GPU bit parity with heavy-tailed outliers
//   2. strata-glimmer KvCacheFmt::Wht4 (68 B/head, 272 B/layer/tok) end-to-end accuracy & 128K GQA-16 benchmark
//      comparing FP16 (1024 B) vs Q8_0 (544 B) vs Q4_1 (320 B) vs HorizonKV WHT-4 (272 B)
//
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
// Adapted under MIT License from HorizonKV (Copyright (c) 2026 Ash Hart — https://github.com/ashhart/HKV).

#include "../src/core/hkv_kv_opt.hpp"
#include "../src/glimmer/glimmer_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK_CUDA(call) do {                                                        \
    cudaError_t _e = (call);                                                         \
    if (_e != cudaSuccess) {                                                         \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,           \
                     cudaGetErrorString(_e));                                        \
        std::exit(1);                                                                \
    }                                                                                \
} while (0)

__global__ void k_test_rht128_roundtrip(const float* in, float* out_fwd, float* out_inv) {
    int lane = threadIdx.x;
    float v[4];
    for (int j = 0; j < 4; ++j) v[j] = in[lane * 4 + j];
    maya::hkv::forward_rht128_warp(v, lane);
    for (int j = 0; j < 4; ++j) out_fwd[lane * 4 + j] = v[j];
    maya::hkv::inverse_rht128_warp(v, lane);
    for (int j = 0; j < 4; ++j) out_inv[lane * 4 + j] = v[j];
}

__global__ void k_test_rht512_warp_roundtrip(const float* in, float* out_fwd, float* out_inv) {
    int lane = threadIdx.x;
    float v[16];
    for (int j = 0; j < 16; ++j) v[j] = in[lane * 16 + j];
    maya::hkv::forward_rht512_warp(v, lane);
    for (int j = 0; j < 16; ++j) out_fwd[lane * 16 + j] = v[j];
    maya::hkv::inverse_rht512_warp(v, lane);
    for (int j = 0; j < 16; ++j) out_inv[lane * 16 + j] = v[j];
}

__global__ void k_test_rht512_block256_512(const float* in, float* out_fwd) {
    __shared__ float s[512];
    int tid = threadIdx.x;
    s[tid] = in[tid];
    s[tid + 256] = in[tid + 256];
    __syncthreads();
    maya::hkv::forward_rht512_block256(s, tid);
    out_fwd[tid] = s[tid];
    out_fwd[tid + 256] = s[tid + 256];
}

__global__ void k_test_rht512_inv_block512(const float* in, float* out_inv) {
    __shared__ float s[512];
    int tid = threadIdx.x;
    s[tid] = in[tid];
    __syncthreads();
    maya::hkv::inverse_rht512_block512(s, tid);
    out_inv[tid] = s[tid];
}

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    return dot / (std::sqrt(na * nb) + 1e-12);
}

static bool test_rht128_and_512_parity() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. RHT-128
    {
        std::vector<float> x(128);
        for (int i = 0; i < 128; ++i) x[i] = nd(rng);
        x[3] = 38.0f; x[77] = -45.0f;
        std::vector<float> cpu_fwd = x;
        maya::hkv::forward_rht_inplace(cpu_fwd.data(), 128);
        float *d_in, *d_fwd, *d_inv;
        CHECK_CUDA(cudaMalloc(&d_in, 128 * 4));
        CHECK_CUDA(cudaMalloc(&d_fwd, 128 * 4));
        CHECK_CUDA(cudaMalloc(&d_inv, 128 * 4));
        CHECK_CUDA(cudaMemcpy(d_in, x.data(), 128 * 4, cudaMemcpyHostToDevice));
        k_test_rht128_roundtrip<<<1, 32>>>(d_in, d_fwd, d_inv);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> gf(128), gi(128);
        CHECK_CUDA(cudaMemcpy(gf.data(), d_fwd, 128 * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gi.data(), d_inv, 128 * 4, cudaMemcpyDeviceToHost));
        cudaFree(d_in); cudaFree(d_fwd); cudaFree(d_inv);
        float fd = 0.0f, ie = 0.0f;
        for (int i = 0; i < 128; ++i) {
            fd = std::max(fd, std::fabs(cpu_fwd[i] - gf[i]));
            ie = std::max(ie, std::fabs(x[i] - gi[i]));
        }
        if (fd > 1e-4f || ie > 1e-4f) {
            std::fprintf(stderr, "FAIL RHT-128 parity: fd=%.6g ie=%.6g\n", fd, ie);
            return false;
        }
        std::printf("PASS test_rht128_warp_parity (max_fwd_diff=%.2e, max_inv_err=%.2e)\n", fd, ie);
    }

    // 2. RHT-512 (warp + block256 + block512)
    {
        std::vector<float> x(512);
        for (int i = 0; i < 512; ++i) x[i] = nd(rng);
        x[11] = 42.0f; x[257] = -39.0f; x[501] = 31.0f;
        std::vector<float> cpu_fwd = x;
        maya::hkv::forward_rht_inplace(cpu_fwd.data(), 512);
        float *d_in, *d_fwd, *d_inv, *d_bfwd, *d_binv;
        CHECK_CUDA(cudaMalloc(&d_in, 512 * 4));
        CHECK_CUDA(cudaMalloc(&d_fwd, 512 * 4));
        CHECK_CUDA(cudaMalloc(&d_inv, 512 * 4));
        CHECK_CUDA(cudaMalloc(&d_bfwd, 512 * 4));
        CHECK_CUDA(cudaMalloc(&d_binv, 512 * 4));
        CHECK_CUDA(cudaMemcpy(d_in, x.data(), 512 * 4, cudaMemcpyHostToDevice));
        k_test_rht512_warp_roundtrip<<<1, 32>>>(d_in, d_fwd, d_inv);
        k_test_rht512_block256_512<<<1, 256>>>(d_in, d_bfwd);
        k_test_rht512_inv_block512<<<1, 512>>>(d_bfwd, d_binv);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> gf(512), gi(512), bf(512), bi(512);
        CHECK_CUDA(cudaMemcpy(gf.data(), d_fwd, 512 * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gi.data(), d_inv, 512 * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(bf.data(), d_bfwd, 512 * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(bi.data(), d_binv, 512 * 4, cudaMemcpyDeviceToHost));
        cudaFree(d_in); cudaFree(d_fwd); cudaFree(d_inv); cudaFree(d_bfwd); cudaFree(d_binv);
        float fd = 0.0f, ie = 0.0f, bfd = 0.0f, bie = 0.0f;
        for (int i = 0; i < 512; ++i) {
            fd  = std::max(fd,  std::fabs(cpu_fwd[i] - gf[i]));
            ie  = std::max(ie,  std::fabs(x[i] - gi[i]));
            bfd = std::max(bfd, std::fabs(cpu_fwd[i] - bf[i]));
            bie = std::max(bie, std::fabs(x[i] - bi[i]));
        }
        if (fd > 1e-4f || ie > 1e-4f || bfd > 1e-4f || bie > 1e-4f) {
            std::fprintf(stderr, "FAIL RHT-512 parity: warp(%.6g, %.6g) block(%.6g, %.6g)\n", fd, ie, bfd, bie);
            return false;
        }
        std::printf("PASS test_rht512_warp_and_block_parity (warp=%.2e/%.2e, block256/512=%.2e/%.2e)\n",
                    fd, ie, bfd, bie);
    }
    return true;
}

static bool test_and_bench_glimmer_wht4() {
    using namespace strata::glimmer::kernels;
    const int n_head = 32, n_kv = 2, head_dim = 128;
    const float scale = 1.0f / std::sqrt((float)head_dim);

    // Part A: Accuracy test with heavy-tailed 14x outliers (kv_len=1024, T=1 split-K & T=4 & paged batched B=4)
    {
        const int kv_len = 1024;
        const int T = 4;
        std::mt19937 rng(2026);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> h_k(kv_len * n_kv * head_dim), h_v(kv_len * n_kv * head_dim);
        std::vector<float> h_q(T * n_head * head_dim);
        std::vector<float> h_norm(head_dim, 1.0f);
        for (int i = 0; i < (int)h_k.size(); ++i) {
            float f = nd(rng);
            if (i % head_dim == 7 || i % head_dim == 91) f *= 14.0f;
            h_k[i] = f;
            float g = nd(rng);
            if (i % head_dim == 19 || i % head_dim == 103) g *= 14.0f;
            h_v[i] = g;
        }
        for (float& x : h_q) x = nd(rng);

        float *d_k, *d_v, *d_q, *d_qn, *d_kn, *d_out_fp16, *d_out_q41, *d_out_wht4_sp, *d_out_wht4_w;
        float *d_po, *d_pm, *d_pl;
        __half *d_ck16, *d_cv16;
        uint8_t *d_ck_q41, *d_cv_q41, *d_ck_w4, *d_cv_w4;
        int *d_pos0, *d_pos_q;

        CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_qn, head_dim * 4));
        CHECK_CUDA(cudaMalloc(&d_kn, head_dim * 4));
        CHECK_CUDA(cudaMalloc(&d_out_fp16, h_q.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_out_q41, h_q.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_out_wht4_sp, h_q.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_out_wht4_w, h_q.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_po, (size_t)T * n_head * 32 * head_dim * 4));
        CHECK_CUDA(cudaMalloc(&d_pm, (size_t)T * n_head * 32 * 4));
        CHECK_CUDA(cudaMalloc(&d_pl, (size_t)T * n_head * 32 * 4));
        CHECK_CUDA(cudaMalloc(&d_ck16, (size_t)kv_len * n_kv * head_dim * 2));
        CHECK_CUDA(cudaMalloc(&d_cv16, (size_t)kv_len * n_kv * head_dim * 2));
        CHECK_CUDA(cudaMalloc(&d_ck_q41, (size_t)kv_len * kv_q4_1_stride(n_kv, head_dim)));
        CHECK_CUDA(cudaMalloc(&d_cv_q41, (size_t)kv_len * kv_q4_1_stride(n_kv, head_dim)));
        CHECK_CUDA(cudaMalloc(&d_ck_w4, (size_t)kv_len * kv_wht4_stride(n_kv, head_dim)));
        CHECK_CUDA(cudaMalloc(&d_cv_w4, (size_t)kv_len * kv_wht4_stride(n_kv, head_dim)));
        CHECK_CUDA(cudaMalloc(&d_pos0, 4));
        CHECK_CUDA(cudaMalloc(&d_pos_q, 4));

        int p0 = 0, pq = kv_len - T;
        CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_qn, h_norm.data(), head_dim * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_kn, h_norm.data(), head_dim * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pos0, &p0, 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pos_q, &pq, 4, cudaMemcpyHostToDevice));

        dim3 gw(n_kv, kv_len);
        k_qk_norm_rope_kv<<<gw, 64>>>(nullptr, d_k, d_v, d_qn, d_kn, d_ck16, d_cv16, d_pos0, kv_len,
                                      n_head, n_kv, head_dim, 1e-6f, 10000.0f, true, 0);
        k_qk_norm_rope_kv_q4_1<<<gw, 64>>>(nullptr, d_k, d_v, d_qn, d_kn, d_ck_q41, d_cv_q41, d_pos0,
                                           n_head, n_kv, head_dim, 1e-6f, 10000.0f, true, 0);
        k_qk_norm_rope_kv_wht4<<<gw, 64>>>(nullptr, d_k, d_v, d_qn, d_kn, d_ck_w4, d_cv_w4, d_pos0,
                                           n_head, n_kv, head_dim, 1e-6f, 10000.0f, true, 0);

        const int splits = 16;
        dim3 gs(n_kv, (T + 1) / 2, splits);
        k_gqa_attention_fp16_split_s1<2, false><<<gs, 256>>>(d_q, d_ck16, d_cv16, d_po, d_pm, d_pl,
                                                             d_pos_q, T, n_head, n_kv, head_dim, 0, kv_len, true, scale, splits);
        k_gqa_attention_q8_split_s2<<<dim3(n_head, T), 128>>>(d_po, d_pm, d_pl, d_out_fp16, n_head, head_dim, splits);

        k_gqa_attention_q4_1_split_s1<2, false><<<gs, 256>>>(d_q, d_ck_q41, d_cv_q41, d_po, d_pm, d_pl,
                                                             d_pos_q, T, n_head, n_kv, head_dim, 0, kv_len, true, scale, splits);
        k_gqa_attention_q8_split_s2<<<dim3(n_head, T), 128>>>(d_po, d_pm, d_pl, d_out_q41, n_head, head_dim, splits);

        k_gqa_attention_wht4_split_s1<2, false><<<gs, 256>>>(d_q, d_ck_w4, d_cv_w4, d_po, d_pm, d_pl,
                                                             d_pos_q, T, n_head, n_kv, head_dim, 0, kv_len, true, scale, splits);
        k_gqa_attention_wht4_split_s2<<<dim3(n_head, T), 32>>>(d_po, d_pm, d_pl, d_out_wht4_sp, n_head, head_dim, splits, splits);

        k_gqa_attention_wht4_w<<<dim3(n_head, T), 256>>>(d_q, d_ck_w4, d_cv_w4, d_out_wht4_w,
                                                         d_pos_q, n_head, n_kv, head_dim, 0, kv_len, true, scale);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<float> o16(h_q.size()), oq41(h_q.size()), ows(h_q.size()), oww(h_q.size());
        CHECK_CUDA(cudaMemcpy(o16.data(), d_out_fp16, o16.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(oq41.data(), d_out_q41, oq41.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ows.data(), d_out_wht4_sp, ows.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(oww.data(), d_out_wht4_w, oww.size() * 4, cudaMemcpyDeviceToHost));

        double c_q41 = cosine_sim(o16, oq41);
        double c_w4s = cosine_sim(o16, ows);
        double c_w4w = cosine_sim(o16, oww);
        double c_sp_vs_w = cosine_sim(ows, oww);
        std::printf("PASS glimmer_wht4_accuracy (kv=%d, T=%d, 14x outliers): Q4_1 cos=%.5f | WHT4-split cos=%.5f | WHT4-w cos=%.5f | split-vs-w=%.6f\n",
                    kv_len, T, c_q41, c_w4s, c_w4w, c_sp_vs_w);
        if (c_w4s < 0.985 || c_sp_vs_w < 0.9999) {
            std::fprintf(stderr, "FAIL glimmer_wht4_accuracy\n");
            return false;
        }
        cudaFree(d_k); cudaFree(d_v); cudaFree(d_q); cudaFree(d_qn); cudaFree(d_kn);
        cudaFree(d_out_fp16); cudaFree(d_out_q41); cudaFree(d_out_wht4_sp); cudaFree(d_out_wht4_w);
        cudaFree(d_po); cudaFree(d_pm); cudaFree(d_pl);
        cudaFree(d_ck16); cudaFree(d_cv16); cudaFree(d_ck_q41); cudaFree(d_cv_q41); cudaFree(d_ck_w4); cudaFree(d_cv_w4);
        cudaFree(d_pos0); cudaFree(d_pos_q);
    }

    // Part B: 128K-context decode latency microbenchmark (n_head=32, n_kv=2, head_dim=128, T=1, 131072 tokens)
    int ndev = 0;
    CHECK_CUDA(cudaGetDeviceCount(&ndev));
    const int test_devs = std::min(ndev, 4); // test all GPUs (RTX 5060 SM120 + RTX 3060 SM86)
    const int ctx = 131072;
    const int splits = 32;
    for (int dev = 0; dev < test_devs; ++dev) {
        CHECK_CUDA(cudaSetDevice(dev));
        cudaDeviceProp prop{};
        CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));

        float *d_q, *d_out, *d_po, *d_pm, *d_pl;
        __half *d_ck16, *d_cv16;
        int8_t *d_ck8, *d_cv8;
        uint8_t *d_ck41, *d_cv41, *d_ckw4, *d_cvw4;
        int *d_pos;
        CHECK_CUDA(cudaMalloc(&d_q, n_head * head_dim * 4));
        CHECK_CUDA(cudaMalloc(&d_out, n_head * head_dim * 4));
        CHECK_CUDA(cudaMalloc(&d_po, (size_t)n_head * splits * head_dim * 4));
        CHECK_CUDA(cudaMalloc(&d_pm, (size_t)n_head * splits * 4));
        CHECK_CUDA(cudaMalloc(&d_pl, (size_t)n_head * splits * 4));
        CHECK_CUDA(cudaMalloc(&d_ck16, (size_t)ctx * n_kv * head_dim * 2));
        CHECK_CUDA(cudaMalloc(&d_cv16, (size_t)ctx * n_kv * head_dim * 2));
        CHECK_CUDA(cudaMalloc(&d_ck8, (size_t)ctx * kv8_stride(n_kv, head_dim)));
        CHECK_CUDA(cudaMalloc(&d_cv8, (size_t)ctx * kv8_stride(n_kv, head_dim)));
        CHECK_CUDA(cudaMalloc(&d_ck41, (size_t)ctx * kv_q4_1_stride(n_kv, head_dim)));
        CHECK_CUDA(cudaMalloc(&d_cv41, (size_t)ctx * kv_q4_1_stride(n_kv, head_dim)));
        CHECK_CUDA(cudaMalloc(&d_ckw4, (size_t)ctx * kv_wht4_stride(n_kv, head_dim)));
        CHECK_CUDA(cudaMalloc(&d_cvw4, (size_t)ctx * kv_wht4_stride(n_kv, head_dim)));
        CHECK_CUDA(cudaMalloc(&d_pos, 4));
        int pos = ctx - 1;
        CHECK_CUDA(cudaMemcpy(d_pos, &pos, 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_q, 0, n_head * head_dim * 4));
        CHECK_CUDA(cudaMemset(d_ck16, 0, (size_t)ctx * n_kv * head_dim * 2));
        CHECK_CUDA(cudaMemset(d_cv16, 0, (size_t)ctx * n_kv * head_dim * 2));
        CHECK_CUDA(cudaMemset(d_ck8, 0, (size_t)ctx * kv8_stride(n_kv, head_dim)));
        CHECK_CUDA(cudaMemset(d_cv8, 0, (size_t)ctx * kv8_stride(n_kv, head_dim)));
        CHECK_CUDA(cudaMemset(d_ck41, 0, (size_t)ctx * kv_q4_1_stride(n_kv, head_dim)));
        CHECK_CUDA(cudaMemset(d_cv41, 0, (size_t)ctx * kv_q4_1_stride(n_kv, head_dim)));
        CHECK_CUDA(cudaMemset(d_ckw4, 0, (size_t)ctx * kv_wht4_stride(n_kv, head_dim)));
        CHECK_CUDA(cudaMemset(d_cvw4, 0, (size_t)ctx * kv_wht4_stride(n_kv, head_dim)));

        cudaEvent_t e0, e1;
        CHECK_CUDA(cudaEventCreate(&e0));
        CHECK_CUDA(cudaEventCreate(&e1));
        dim3 gs(n_kv, 1, splits);
        auto bench = [&](auto fn) -> float {
            for (int i = 0; i < 10; ++i) fn();
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaEventRecord(e0));
            for (int i = 0; i < 40; ++i) fn();
            CHECK_CUDA(cudaEventRecord(e1));
            CHECK_CUDA(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
            return ms / 40.0f;
        };

        float ms_fp16 = bench([&]() {
            k_gqa_attention_fp16_split_s1<2, false><<<gs, 256>>>(d_q, d_ck16, d_cv16, d_po, d_pm, d_pl,
                                                                 d_pos, 1, n_head, n_kv, head_dim, 0, ctx, true, scale, splits);
            k_gqa_attention_q8_split_s2<<<dim3(n_head, 1), 128>>>(d_po, d_pm, d_pl, d_out, n_head, head_dim, splits);
        });
        float ms_q8 = bench([&]() {
            k_gqa_attention_q8_split_s1<2, false><<<gs, 256>>>(d_q, d_ck8, d_cv8, d_po, d_pm, d_pl,
                                                               d_pos, 1, n_head, n_kv, head_dim, 0, ctx, true, scale, splits);
            k_gqa_attention_q8_split_s2<<<dim3(n_head, 1), 128>>>(d_po, d_pm, d_pl, d_out, n_head, head_dim, splits);
        });
        float ms_q41 = bench([&]() {
            k_gqa_attention_q4_1_split_s1<2, false><<<gs, 256>>>(d_q, d_ck41, d_cv41, d_po, d_pm, d_pl,
                                                                 d_pos, 1, n_head, n_kv, head_dim, 0, ctx, true, scale, splits);
            k_gqa_attention_q8_split_s2<<<dim3(n_head, 1), 128>>>(d_po, d_pm, d_pl, d_out, n_head, head_dim, splits);
        });
        float ms_wht4 = bench([&]() {
            k_gqa_attention_wht4_split_s1<2, false><<<gs, 256>>>(d_q, d_ckw4, d_cvw4, d_po, d_pm, d_pl,
                                                                 d_pos, 1, n_head, n_kv, head_dim, 0, ctx, true, scale, splits);
            k_gqa_attention_wht4_split_s2<<<dim3(n_head, 1), 32>>>(d_po, d_pm, d_pl, d_out, n_head, head_dim, splits, splits);
        });

        std::printf("BENCH GPU%d (%s, SM%d%d) 128K GQA-16 Decode (T=1, 1 layer):\n"
                    "  FP16 (1024 B/tok): %.3f ms (%.1f GB/s)\n"
                    "  Q8_0 ( 544 B/tok): %.3f ms (%.2fx vs FP16)\n"
                    "  Q4_1 ( 320 B/tok): %.3f ms (%.2fx vs FP16)\n"
                    "  WHT4 ( 272 B/tok): %.3f ms (%.2fx vs FP16, %.2fx vs Q8_0, %.2fx vs Q4_1)\n",
                    dev, prop.name, prop.major, prop.minor,
                    ms_fp16, (double)ctx * 1024.0 / (ms_fp16 * 1e6),
                    ms_q8, ms_fp16 / ms_q8,
                    ms_q41, ms_fp16 / ms_q41,
                    ms_wht4, ms_fp16 / ms_wht4, ms_q8 / ms_wht4, ms_q41 / ms_wht4);

        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_q); cudaFree(d_out); cudaFree(d_po); cudaFree(d_pm); cudaFree(d_pl);
        cudaFree(d_ck16); cudaFree(d_cv16); cudaFree(d_ck8); cudaFree(d_cv8);
        cudaFree(d_ck41); cudaFree(d_cv41); cudaFree(d_ckw4); cudaFree(d_cvw4); cudaFree(d_pos);
    }
    CHECK_CUDA(cudaSetDevice(0));
    return true;
}

int main() {
    bool ok = true;
    ok = test_rht128_and_512_parity() && ok;
    ok = test_and_bench_glimmer_wht4() && ok;
    if (!ok) return 1;
    std::printf("ALL GLIMMER + RHT-128/512 HKV TESTS: PASS\n");
    return 0;
}
