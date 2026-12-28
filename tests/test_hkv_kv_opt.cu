// tests/test_hkv_kv_opt.cu - CPU + CUDA parity and mathematical certificate tests for
// HorizonKV-inspired WHT-4 Lloyd-Max KV Compression, Moment-Box Theorem 2b Residuals, and QBox bounds.
//
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
// Adapted under MIT License from HorizonKV (Copyright (c) 2026 Ash Hart — https://github.com/ashhart/HKV).

#include "../src/core/hkv_kv_opt.hpp"
#include "../src/nemochonk/nc_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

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

__global__ void k_test_rht256_roundtrip(const float* in, float* out_fwd, float* out_inv) {
    int lane = threadIdx.x;
    float v[8];
    for (int j = 0; j < 8; ++j) v[j] = in[lane * 8 + j];
    maya::hkv::forward_rht256_warp(v, lane);
    for (int j = 0; j < 8; ++j) out_fwd[lane * 8 + j] = v[j];
    maya::hkv::inverse_rht256_warp(v, lane);
    for (int j = 0; j < 8; ++j) out_inv[lane * 8 + j] = v[j];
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

static bool test_rht256_cpu_gpu_parity() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(256);
    for (int i = 0; i < 256; ++i) x[i] = nd(rng);
    // Inject extreme heavy-tailed channel outliers (like real Transformer K/V!)
    x[7] = 35.0f; x[113] = -42.0f; x[201] = 28.5f;

    std::vector<float> cpu_fwd = x;
    maya::hkv::forward_rht_inplace(cpu_fwd.data(), 256);
    std::vector<float> cpu_inv = cpu_fwd;
    maya::hkv::inverse_rht_inplace(cpu_inv.data(), 256);

    float *d_in = nullptr, *d_fwd = nullptr, *d_inv = nullptr;
    CHECK_CUDA(cudaMalloc(&d_in, 256 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_fwd, 256 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_inv, 256 * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_in, x.data(), 256 * sizeof(float), cudaMemcpyHostToDevice));
    k_test_rht256_roundtrip<<<1, 32>>>(d_in, d_fwd, d_inv);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> gpu_fwd(256), gpu_inv(256);
    CHECK_CUDA(cudaMemcpy(gpu_fwd.data(), d_fwd, 256 * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(gpu_inv.data(), d_inv, 256 * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_in); cudaFree(d_fwd); cudaFree(d_inv);

    float max_fwd_diff = 0.0f, max_inv_err = 0.0f;
    for (int i = 0; i < 256; ++i) {
        max_fwd_diff = std::max(max_fwd_diff, std::fabs(cpu_fwd[i] - gpu_fwd[i]));
        max_inv_err  = std::max(max_inv_err,  std::fabs(x[i] - gpu_inv[i]));
    }
    if (max_fwd_diff > 1e-4f || max_inv_err > 1e-4f) {
        std::fprintf(stderr, "FAIL test_rht256_cpu_gpu_parity: fwd_diff=%.6g inv_err=%.6g\n",
                     max_fwd_diff, max_inv_err);
        return false;
    }
    std::printf("PASS test_rht256_cpu_gpu_parity (max_fwd_diff=%.2e, max_inv_err=%.2e, outliers=42.0)\n",
                max_fwd_diff, max_inv_err);
    return true;
}

static bool test_wht4_mqa_attention_gpu() {
    using namespace strata::nemochonk;
    const int D = 256;
    const int n_heads = 32;
    const int kv_len = 640; // triggers split-K on T=1 (>=512) and TC on T=16!

    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto gen_bf16 = [&](int n, bool add_outliers) {
        std::vector<__nv_bfloat16> v(n);
        for (int i = 0; i < n; ++i) {
            float f = nd(rng);
            if (add_outliers && (i % D == 5 || i % D == 131)) f *= 14.0f;
            v[i] = __float2bfloat16(f);
        }
        return v;
    };

    auto h_k = gen_bf16(kv_len * D, true);
    auto h_v = gen_bf16(kv_len * D, true);
    auto h_q16 = gen_bf16(16 * n_heads * D, false);

    __nv_bfloat16 *d_k_bf, *d_v_bf, *d_q, *d_out_ref, *d_out_wht;
    uint8_t *d_k_w4, *d_v_w4;
    float *d_ks, *d_vs, *d_so, *d_sml;
    CHECK_CUDA(cudaMalloc(&d_k_bf, (size_t)kv_len * D * 2));
    CHECK_CUDA(cudaMalloc(&d_v_bf, (size_t)kv_len * D * 2));
    CHECK_CUDA(cudaMalloc(&d_q, (size_t)16 * n_heads * D * 2));
    CHECK_CUDA(cudaMalloc(&d_out_ref, (size_t)16 * n_heads * D * 2));
    CHECK_CUDA(cudaMalloc(&d_out_wht, (size_t)16 * n_heads * D * 2));
    CHECK_CUDA(cudaMalloc(&d_k_w4, (size_t)kv_len * (D / 2)));
    CHECK_CUDA(cudaMalloc(&d_v_w4, (size_t)kv_len * (D / 2)));
    CHECK_CUDA(cudaMalloc(&d_ks, (size_t)kv_len * 4));
    CHECK_CUDA(cudaMalloc(&d_vs, (size_t)kv_len * 4));
    CHECK_CUDA(cudaMalloc(&d_so, (size_t)16 * n_heads * 32 * D * 4));
    CHECK_CUDA(cudaMalloc(&d_sml, (size_t)16 * n_heads * 32 * 2 * 4));

    CHECK_CUDA(cudaMemcpy(d_k_bf, h_k.data(), (size_t)kv_len * D * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v_bf, h_v.data(), (size_t)kv_len * D * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q, h_q16.data(), (size_t)16 * n_heads * D * 2, cudaMemcpyHostToDevice));

    nc_kv_cache_append_wht4(d_k_bf, d_v_bf, d_k_w4, d_ks, d_v_w4, d_vs, 0, kv_len, D, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Test 3 regimes: T=1 (split-K=32 + merge_wht4), T=4 (split-K=16), T=16 (WMMA Tensor Core + split-K=4)
    const int Ts[3] = {1, 4, 16};
    bool ok = true;
    for (int T : Ts) {
        const int pos_start = kv_len - T;
        nc_mqa_attention(d_q, d_k_bf, d_v_bf, nullptr, 2048, d_out_ref, d_so, d_sml,
                         pos_start, T, n_heads, D, nullptr);
        nc_mqa_attention_wht4(d_q, d_k_w4, d_ks, d_v_w4, d_vs, nullptr, 2048, d_out_wht, d_so, d_sml,
                              pos_start, T, n_heads, D, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        const size_t n = (size_t)T * n_heads * D;
        std::vector<__nv_bfloat16> o_ref_bf(n), o_wht_bf(n);
        CHECK_CUDA(cudaMemcpy(o_ref_bf.data(), d_out_ref, n * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(o_wht_bf.data(), d_out_wht, n * 2, cudaMemcpyDeviceToHost));
        std::vector<float> o_ref(n), o_wht(n);
        for (size_t i = 0; i < n; ++i) {
            o_ref[i] = __bfloat162float(o_ref_bf[i]);
            o_wht[i] = __bfloat162float(o_wht_bf[i]);
        }
        double cos = cosine_sim(o_ref, o_wht);
        std::printf("  T=%2d (kv=%d, outliers=14x): WHT-4 vs BF16 cosine=%.5f\n", T, kv_len, cos);
        if (cos < 0.955) {
            std::fprintf(stderr, "FAIL test_wht4_mqa_attention_gpu T=%d: cosine=%.5f < 0.955\n", T, cos);
            ok = false;
        }
    }
    // Also verify high-accuracy cosine (>0.985) on standard unit-scale K/V across T=1, T=4, T=16
    auto h_k_std = gen_bf16(kv_len * D, false);
    auto h_v_std = gen_bf16(kv_len * D, false);
    CHECK_CUDA(cudaMemcpy(d_k_bf, h_k_std.data(), (size_t)kv_len * D * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v_bf, h_v_std.data(), (size_t)kv_len * D * 2, cudaMemcpyHostToDevice));
    nc_kv_cache_append_wht4(d_k_bf, d_v_bf, d_k_w4, d_ks, d_v_w4, d_vs, 0, kv_len, D, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    for (int T : Ts) {
        const int pos_start = kv_len - T;
        nc_mqa_attention(d_q, d_k_bf, d_v_bf, nullptr, 2048, d_out_ref, d_so, d_sml,
                         pos_start, T, n_heads, D, nullptr);
        nc_mqa_attention_wht4(d_q, d_k_w4, d_ks, d_v_w4, d_vs, nullptr, 2048, d_out_wht, d_so, d_sml,
                              pos_start, T, n_heads, D, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        const size_t n = (size_t)T * n_heads * D;
        std::vector<__nv_bfloat16> o_ref_bf(n), o_wht_bf(n);
        CHECK_CUDA(cudaMemcpy(o_ref_bf.data(), d_out_ref, n * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(o_wht_bf.data(), d_out_wht, n * 2, cudaMemcpyDeviceToHost));
        std::vector<float> o_ref(n), o_wht(n);
        for (size_t i = 0; i < n; ++i) {
            o_ref[i] = __bfloat162float(o_ref_bf[i]);
            o_wht[i] = __bfloat162float(o_wht_bf[i]);
        }
        double cos = cosine_sim(o_ref, o_wht);
        std::printf("  T=%2d (kv=%d, std):          WHT-4 vs BF16 cosine=%.5f\n", T, kv_len, cos);
        if (cos < 0.985) {
            std::fprintf(stderr, "FAIL test_wht4_mqa_attention_gpu std T=%d: cosine=%.5f < 0.985\n", T, cos);
            ok = false;
        }
    }

    cudaFree(d_k_bf); cudaFree(d_v_bf); cudaFree(d_q); cudaFree(d_out_ref); cudaFree(d_out_wht);
    cudaFree(d_k_w4); cudaFree(d_v_w4); cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_so); cudaFree(d_sml);
    if (ok) std::printf("PASS test_wht4_mqa_attention_gpu (T=1 split-K, T=4 decode, T=16 WMMA TC)\n");
    return ok;
}

static bool test_moment_box_and_qbox_certificates() {
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int D = 64, B = 16, NB = 8;
    const double s = 1.0 / std::sqrt((double)D);

    std::vector<float> q(D);
    for (int d = 0; d < D; ++d) q[d] = nd(rng);

    std::vector<std::vector<float>> K(NB, std::vector<float>(B * D));
    std::vector<std::vector<float>> V(NB, std::vector<float>(B * D));
    std::vector<maya::hkv::MomentBox> boxes(NB);
    for (int b = 0; b < NB; ++b) {
        for (int i = 0; i < B * D; ++i) {
            K[b][i] = nd(rng) * 0.4f + (b == 3 ? 0.5f : 0.0f);
            V[b][i] = nd(rng) * 0.3f + (b * 0.2f);
        }
        boxes[b] = maya::hkv::pack_moment_box(K[b].data(), V[b].data(), B, D);
    }

    // Exact attention over all NB * B tokens
    std::vector<double> scores(NB * B);
    double m_max = -1e300;
    for (int b = 0; b < NB; ++b) {
        for (int t = 0; t < B; ++t) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += (double)q[d] * (double)K[b][t * D + d];
            scores[b * B + t] = dot * s;
            m_max = std::max(m_max, scores[b * B + t]);
        }
    }
    double z_exact = 0.0;
    std::vector<double> o_exact(D, 0.0);
    for (int b = 0; b < NB; ++b) {
        for (int t = 0; t < B; ++t) {
            double w = std::exp(scores[b * B + t] - m_max);
            z_exact += w;
            for (int d = 0; d < D; ++d) o_exact[d] += w * (double)V[b][t * D + d];
        }
    }
    for (int d = 0; d < D; ++d) o_exact[d] /= z_exact;

    // Keep blocks 0..3 exact; prune blocks 4..7 using Zero-Drop Moment-Box Residual + verify Theorem 2b bound!
    double z_hat = 0.0, z_min_tot = 0.0;
    std::vector<double> o_hat(D, 0.0);
    for (int b = 0; b < 4; ++b) {
        for (int t = 0; t < B; ++t) {
            double w = std::exp(scores[b * B + t] - m_max);
            z_hat += w;
            z_min_tot += w;
            for (int d = 0; d < D; ++d) o_hat[d] += w * (double)V[b][t * D + d];
        }
    }
    std::vector<maya::hkv::MomentBoxBounds> bnds(NB);
    for (int b = 4; b < NB; ++b) {
        bnds[b] = maya::hkv::score_moment_box(q.data(), boxes[b], s, m_max);
        // Verify sound block score UB and Jensen LB
        double true_blk_max = -1e300, true_blk_z = 0.0;
        for (int t = 0; t < B; ++t) {
            true_blk_max = std::max(true_blk_max, scores[b * B + t]);
            true_blk_z += std::exp(scores[b * B + t] - m_max);
        }
        if (bnds[b].score_ub + 1e-9 < true_blk_max || bnds[b].z_max + 1e-9 < true_blk_z || bnds[b].z_min - 1e-9 > true_blk_z) {
            std::fprintf(stderr, "FAIL MomentBox bound unsound on block %d\n", b);
            return false;
        }
        z_hat += bnds[b].z_tilde;
        z_min_tot += bnds[b].z_min;
        for (int d = 0; d < D; ++d) {
            o_hat[d] += bnds[b].z_tilde * (double)boxes[b].v_bar[d] * (double)boxes[b].v_scale;
        }
    }
    for (int d = 0; d < D; ++d) o_hat[d] /= z_hat;

    double true_l2 = 0.0;
    for (int d = 0; d < D; ++d) { double df = o_exact[d] - o_hat[d]; true_l2 += df * df; }
    true_l2 = std::sqrt(true_l2);

    double cert_num = 0.0;
    for (int b = 4; b < NB; ++b) {
        double dv2 = 0.0;
        for (int d = 0; d < D; ++d) {
            double df = (double)boxes[b].v_bar[d] * (double)boxes[b].v_scale - o_hat[d];
            dv2 += df * df;
        }
        cert_num += bnds[b].z_max * (double)boxes[b].rho_v + bnds[b].dz * std::sqrt(dv2);
    }
    double cert_l2 = cert_num / z_min_tot;
    if (true_l2 > cert_l2 + 1e-9) {
        std::fprintf(stderr, "FAIL Theorem 2b certificate violated: true_l2=%.6g > cert=%.6g\n", true_l2, cert_l2);
        return false;
    }

    // QBox double-sided interval upper bound soundness check
    std::vector<float> q_lo(D, 1e30f), q_hi(D, -1e30f), k_lo(D, 1e30f), k_hi(D, -1e30f);
    std::vector<std::vector<float>> Qs(8, std::vector<float>(D));
    for (int i = 0; i < 8; ++i)
        for (int d = 0; d < D; ++d) {
            Qs[i][d] = nd(rng);
            q_lo[d] = std::min(q_lo[d], Qs[i][d]);
            q_hi[d] = std::max(q_hi[d], Qs[i][d]);
        }
    for (int t = 0; t < B; ++t)
        for (int d = 0; d < D; ++d) {
            k_lo[d] = std::min(k_lo[d], K[0][t * D + d]);
            k_hi[d] = std::max(k_hi[d], K[0][t * D + d]);
        }
    double true_max_qk = -1e300;
    for (int i = 0; i < 8; ++i)
        for (int t = 0; t < B; ++t) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += (double)Qs[i][d] * (double)K[0][t * D + d];
            true_max_qk = std::max(true_max_qk, dot);
        }
    double qbox_ub = maya::hkv::qbox_ub_dot(q_lo.data(), q_hi.data(), k_lo.data(), k_hi.data(), D);
    if (qbox_ub + 1e-9 < true_max_qk) {
        std::fprintf(stderr, "FAIL QBox UB violated: true=%.6g > ub=%.6g\n", true_max_qk, qbox_ub);
        return false;
    }
    std::printf("PASS test_moment_box_and_qbox_certificates (true_l2=%.4f <= cert=%.4f; qbox_true=%.3f <= ub=%.3f)\n",
                true_l2, cert_l2, true_max_qk, qbox_ub);
    return true;
}

int main() {
    bool ok = true;
    ok &= test_rht256_cpu_gpu_parity();
    ok &= test_wht4_mqa_attention_gpu();
    ok &= test_moment_box_and_qbox_certificates();
    if (!ok) { std::fprintf(stderr, "SOME HKV TESTS FAILED\n"); return 1; }
    std::printf("ALL 3 HKV KV OPT TESTS PASSED!\n");
    return 0;
}
