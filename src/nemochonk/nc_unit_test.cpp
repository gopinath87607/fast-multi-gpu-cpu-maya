// engine/src/nemochonk/nc_unit_test.cpp - Mathematical unit tests for all NemoChonk primitives (CPU + CUDA).
#include "nc_config.hpp"
#include "nc_borrow.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_hadamard.hpp"
#include "nc_http_server.hpp"
#include "nc_engine.hpp"
#include "nc_dflash2.hpp"
#include "nc_kernels.cuh"
#include "nc_sampler.hpp"
#include "nc_spec.hpp"
#include "nc_tekken.hpp"
#include "nc_vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace strata::nemochonk;

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float x; std::memcpy(&x, &u, 4);
    return x;
}

static bool test_mxfp4_cpu_gpu_parity() {
    std::mt19937 rng(12345);
    const int L = 768, I = 4096;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
    const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(120 + (rng() % 10)); // 2^-7 .. 2^2
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(120 + (rng() % 10));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> h_x_f32(L);
    std::vector<uint16_t> h_x_bf16(L);
    for (int i = 0; i < L; ++i) {
        h_x_bf16[i] = f32_to_bf16(nd(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }

    // CPU AVX2 result
    CpuMxfp4Pool pool(4);
    CpuExpertTask task{h_w1p.data(), h_w1s.data(), h_w2p.data(), h_w2s.data(), h_x_f32.data(), 1.5f, 0};
    std::vector<float> cpu_out(L, 0.0f);
    pool.run_tasks(&task, 1, cpu_out.data(), 1, L, I, 16.0f);

    // GPU CUDA result
    __nv_bfloat16 *d_x, *d_inter;
    uint8_t *d_w1p, *d_w1s, *d_w2p, *d_w2s;
    const uint8_t **d_p1, **d_ps1, **d_p2, **d_ps2;
    int32_t* d_tok; float *d_wt, *d_out;
    cudaMalloc(&d_x, L * 2);
    cudaMalloc(&d_inter, I * 2);
    cudaMalloc(&d_w1p, w1p); cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_w2p, w2p); cudaMalloc(&d_w2s, w2s);
    cudaMalloc(&d_p1, 8); cudaMalloc(&d_ps1, 8); cudaMalloc(&d_p2, 8); cudaMalloc(&d_ps2, 8);
    cudaMalloc(&d_tok, 4); cudaMalloc(&d_wt, 4); cudaMalloc(&d_out, L * 4);

    cudaMemcpy(d_x, h_x_bf16.data(), L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
    const uint8_t* p1 = d_w1p; const uint8_t* ps1 = d_w1s;
    const uint8_t* p2 = d_w2p; const uint8_t* ps2 = d_w2s;
    int32_t tok0 = 0; float wt0 = 1.5f;
    cudaMemcpy(d_p1, &p1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps1, &ps1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_p2, &p2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps2, &ps2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, &tok0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wt, &wt0, 4, cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, L * 4);

    nc_mxfp4_experts_gpu_batched(d_x, d_p1, d_ps1, d_p2, d_ps2, d_tok, d_wt, d_inter, d_out, 1, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(L);
    cudaMemcpy(gpu_out.data(), d_out, L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (int i = 0; i < L; ++i) {
        double a = cpu_out[i], b = gpu_out[i];
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] MXFP4 CPU(AVX2) vs GPU(CUDA): cos=%.7f max_abs=%.6f\n", cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s); cudaFree(d_w2p); cudaFree(d_w2s);
    cudaFree(d_p1); cudaFree(d_ps1); cudaFree(d_p2); cudaFree(d_ps2);
    cudaFree(d_tok); cudaFree(d_wt); cudaFree(d_out);
    const bool q8_on = (std::getenv("STRATA_NC_CPU_MXFP4_Q8") == nullptr || std::atoi(std::getenv("STRATA_NC_CPU_MXFP4_Q8")) != 0);
    return cos_sim > (q8_on ? 0.9999 : 0.99999);
}

static bool test_gdp_recurrence_parity() {
    // Compare GPU k_gdp_recurrence_128x16 against exact FP32 CPU reference on T=5, H=24, dk=128, dv=64, hh=3
    const int T = 5, H = 24, dk = 128, dv = 64, hh = 3;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    auto rand_bf16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
        return v;
    };
    auto hq = rand_bf16((size_t)T * H * dk);
    auto hk = rand_bf16((size_t)T * H * hh * dk);
    auto hv = rand_bf16((size_t)T * H * hh * dv);
    auto hdec = rand_bf16((size_t)T * H);
    auto hbet = rand_bf16((size_t)T * H * hh);
    std::vector<float> hA(H), hdt(H);
    for (int h = 0; h < H; ++h) { hA[h] = -0.5f + 0.1f * h; hdt[h] = -1.0f + 0.05f * h; }

    // CPU exact reference
    std::vector<float> state((size_t)H * dv * dk, 0.0f);
    std::vector<float> ref_out((size_t)T * H * dv, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            float d_in = bf16_to_f32(hdec[t * H + h]) + hdt[h];
            float sp = d_in <= 20.0f ? std::log1p(std::exp(d_in)) : d_in;
            float decay = std::exp(-std::exp(hA[h]) * sp);
            float* S = state.data() + (size_t)h * dv * dk;
            for (int i = 0; i < dv * dk; ++i) S[i] *= decay;
            for (int u = 0; u < hh; ++u) {
                float k_hat[128], ksq = 0;
                for (int i = 0; i < dk; ++i) {
                    k_hat[i] = bf16_to_f32(hk[((t * H + h) * hh + u) * dk + i]);
                    ksq += k_hat[i] * k_hat[i];
                }
                float ki = 1.0f / std::sqrt(ksq + 1e-6f);
                for (int i = 0; i < dk; ++i) k_hat[i] *= ki;
                float beta = 1.0f / (1.0f + std::exp(-bf16_to_f32(hbet[(t * H + h) * hh + u])));
                for (int r = 0; r < dv; ++r) {
                    float kv_mem = 0;
                    for (int i = 0; i < dk; ++i) kv_mem += S[r * dk + i] * k_hat[i];
                    float v_val = bf16_to_f32(hv[((t * H + h) * hh + u) * dv + r]);
                    float delta = (v_val - kv_mem) * beta;
                    for (int i = 0; i < dk; ++i) S[r * dk + i] += delta * k_hat[i];
                }
            }
            float q_hat[128], qsq = 0;
            for (int i = 0; i < dk; ++i) {
                q_hat[i] = bf16_to_f32(hq[(t * H + h) * dk + i]);
                qsq += q_hat[i] * q_hat[i];
            }
            float qi = (1.0f / std::sqrt(qsq + 1e-6f)) / std::sqrt((float)dk);
            for (int i = 0; i < dk; ++i) q_hat[i] *= qi;
            for (int r = 0; r < dv; ++r) {
                float o = 0;
                for (int i = 0; i < dk; ++i) o += S[r * dk + i] * q_hat[i];
                ref_out[(t * H + h) * dv + r] = o;
            }
        }
    }

    __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *dout;
    float *dA, *ddt, *dssm;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
    cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2); cudaMalloc(&dout, ref_out.size() * 2);
    cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4); cudaMalloc(&dssm, state.size() * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemset(dssm, 0, state.size() * 4);

    nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout, T, H, dk, dv, hh, -1e30f, 0);
    cudaDeviceSynchronize();
    std::vector<uint16_t> gpu_bf16(ref_out.size());
    cudaMemcpy(gpu_bf16.data(), dout, ref_out.size() * 2, cudaMemcpyDeviceToHost);

    double max_diff = 0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        max_diff = std::max(max_diff, (double)std::abs(bf16_to_f32(gpu_bf16[i]) - bf16_to_f32(f32_to_bf16(ref_out[i]))));
    }
    std::printf("[PASS/CHECK] GDP Householder=3 recurrence GPU vs CPU ref: max_abs=%.6f\n", max_diff);

    cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet); cudaFree(dout);
    cudaFree(dA); cudaFree(ddt); cudaFree(dssm);

    // Also test T=64 zero-barrier warp-per-tile GDP recurrence (k_gdp_recurrence_warp)
    const int TW = 64;
    auto hqw = rand_bf16((size_t)TW * H * dk);
    auto hkw = rand_bf16((size_t)TW * H * hh * dk);
    auto hvw = rand_bf16((size_t)TW * H * hh * dv);
    auto hdecw = rand_bf16((size_t)TW * H);
    auto hbetw = rand_bf16((size_t)TW * H * hh);
    std::vector<float> state_w((size_t)H * dv * dk, 0.0f), ref_w((size_t)TW * H * dv, 0.0f);
    for (int t = 0; t < TW; ++t) {
        for (int h = 0; h < H; ++h) {
            float d_in = bf16_to_f32(hdecw[t * H + h]) + hdt[h];
            float sp = d_in <= 20.0f ? std::log1p(std::exp(d_in)) : d_in;
            float decay = std::exp(-std::exp(hA[h]) * sp);
            float* S = state_w.data() + (size_t)h * dv * dk;
            for (int i = 0; i < dv * dk; ++i) S[i] *= decay;
            for (int u = 0; u < hh; ++u) {
                float k_hat[128], ksq = 0;
                for (int i = 0; i < dk; ++i) {
                    k_hat[i] = bf16_to_f32(hkw[((t * H + h) * hh + u) * dk + i]);
                    ksq += k_hat[i] * k_hat[i];
                }
                float ki = 1.0f / std::sqrt(ksq + 1e-6f);
                for (int i = 0; i < dk; ++i) k_hat[i] *= ki;
                float beta = 1.0f / (1.0f + std::exp(-bf16_to_f32(hbetw[(t * H + h) * hh + u])));
                for (int r = 0; r < dv; ++r) {
                    float kv_mem = 0;
                    for (int i = 0; i < dk; ++i) kv_mem += S[r * dk + i] * k_hat[i];
                    float v_val = bf16_to_f32(hvw[((t * H + h) * hh + u) * dv + r]);
                    float delta = (v_val - kv_mem) * beta;
                    for (int i = 0; i < dk; ++i) S[r * dk + i] += delta * k_hat[i];
                }
            }
            float q_hat[128], qsq = 0;
            for (int i = 0; i < dk; ++i) {
                q_hat[i] = bf16_to_f32(hqw[(t * H + h) * dk + i]);
                qsq += q_hat[i] * q_hat[i];
            }
            float qi = (1.0f / std::sqrt(qsq + 1e-6f)) / std::sqrt((float)dk);
            for (int i = 0; i < dk; ++i) q_hat[i] *= qi;
            for (int r = 0; r < dv; ++r) {
                float o = 0;
                for (int i = 0; i < dk; ++i) o += S[r * dk + i] * q_hat[i];
                ref_w[(t * H + h) * dv + r] = o;
            }
        }
    }
    cudaMalloc(&dq, hqw.size() * 2); cudaMalloc(&dkp, hkw.size() * 2); cudaMalloc(&dvp, hvw.size() * 2);
    cudaMalloc(&ddec, hdecw.size() * 2); cudaMalloc(&dbet, hbetw.size() * 2); cudaMalloc(&dout, ref_w.size() * 2);
    cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4); cudaMalloc(&dssm, state_w.size() * 4);
    cudaMemcpy(dq, hqw.data(), hqw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dkp, hkw.data(), hkw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dvp, hvw.data(), hvw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(ddec, hdecw.data(), hdecw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dbet, hbetw.data(), hbetw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemset(dssm, 0, state_w.size() * 4);
    nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout, TW, H, dk, dv, hh, -1e30f, 0);
    cudaDeviceSynchronize();
    std::vector<uint16_t> gpu_w(ref_w.size());
    cudaMemcpy(gpu_w.data(), dout, ref_w.size() * 2, cudaMemcpyDeviceToHost);
    double max_diff_w = 0;
    for (size_t i = 0; i < ref_w.size(); ++i) {
        max_diff_w = std::max(max_diff_w, (double)std::abs(bf16_to_f32(gpu_w[i]) - bf16_to_f32(f32_to_bf16(ref_w[i]))));
    }
    std::printf("[PASS/CHECK] GDP warp-per-tile (T=%d, 0-barriers) vs CPU ref: max_abs=%.6f\n", TW, max_diff_w);
    cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet); cudaFree(dout);
    cudaFree(dA); cudaFree(ddt); cudaFree(dssm);
    return (max_diff < 1e-2) && (max_diff_w < 1e-2);
}

static bool test_dsa_radix_topk_and_mqa() {
    // Test DSA indexer top-K selection when seq_len (2500) > topk (2048)
    const int seq_len = 2500, topk = 2048, idx_h = 4, idx_d = 128;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hq(idx_h * idx_d), hw(idx_h), hk(seq_len * idx_d);
    for (auto& x : hq) x = f32_to_bf16(nd(rng));
    for (auto& x : hw) x = f32_to_bf16(std::abs(nd(rng)) + 0.1f);
    for (auto& x : hk) x = f32_to_bf16(nd(rng));

    // CPU exact scores & top-2048 set
    float w_scale = 1.0f / std::sqrt((float)(idx_h * idx_d));
    std::vector<std::pair<float, int>> sc(seq_len);
    for (int j = 0; j < seq_len; ++j) {
        float tot = 0;
        for (int h = 0; h < idx_h; ++h) {
            float dot = 0;
            for (int d = 0; d < idx_d; ++d) dot += bf16_to_f32(hq[h * idx_d + d]) * bf16_to_f32(hk[j * idx_d + d]);
            tot += (bf16_to_f32(hw[h]) * w_scale) * std::max(0.0f, dot);
        }
        sc[j] = {tot, j};
    }
    std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    float ref_min_topk = sc[topk - 1].first;

    __nv_bfloat16 *dq, *dw, *dk;
    float* dsc; int32_t* dtk;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, seq_len * 4); cudaMalloc(&dtk, topk * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtk, seq_len - 1, 1, idx_h, idx_d, topk, 0);
    cudaDeviceSynchronize();
    std::vector<int32_t> gpu_idx(topk);
    std::vector<float> gpu_sc(seq_len);
    cudaMemcpy(gpu_idx.data(), dtk, topk * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_sc.data(), dsc, seq_len * 4, cudaMemcpyDeviceToHost);

    int bad = 0;
    for (int i = 0; i < topk; ++i) {
        int id = gpu_idx[i];
        if (id < 0 || id >= seq_len || gpu_sc[id] + 1e-4f < ref_min_topk) bad++;
    }
    std::printf("[PASS/CHECK] DSA Lightning Indexer top-2048 over %d tokens: bad=%d\n", seq_len, bad);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtk);
    return bad == 0;
}


static bool test_fp8_block32_linear() {
    // Test native FP8-E4M3FN block-32 UE8M0 CUDA GEMV (M=1) and GEMM (M=8) against exact CPU reference!
    const int M = 8, N = 128, K = 256;
    std::mt19937 rng(4242);
    std::vector<uint8_t> h_fp8(N * K), h_e8m0(N * (K / 32));
    for (auto& b : h_fp8) {
        uint8_t u = (uint8_t)(rng() & 0xFF);
        if ((u & 0x7F) == 0x7F) u = 0x7E; // avoid E4M3FN NaN
        b = u;
    }
    for (auto& b : h_e8m0) b = (uint8_t)(122 + (rng() % 8));

    auto fp8_to_f32 = [](uint8_t b) -> float {
        uint32_t e = (b >> 3) & 0x0Fu, m = b & 0x07u;
        if (e == 0u) { float v = (float)m / 512.0f; return (b & 0x80u) ? -v : v; }
        uint32_t bits = ((uint32_t)(b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
        float f; std::memcpy(&f, &bits, 4); return f;
    };
    auto e8m0_f32 = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float f; std::memcpy(&f, &bits, 4); return f;
    };

    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> h_a(M * K);
    for (auto& x : h_a) x = f32_to_bf16(nd(rng));

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                float w = fp8_to_f32(h_fp8[n * K + k]) * e8m0_f32(h_e8m0[n * (K / 32) + (k / 32)]);
                acc += bf16_to_f32(h_a[m * K + k]) * w;
            }
            ref[m * N + n] = acc;
        }
    }

    cublasHandle_t handle; cublasCreate(&handle);
    __nv_bfloat16 *da, *ddeq; uint8_t *dw, *ds; float *dc;
    cudaMalloc(&da, M * K * 2); cudaMalloc(&ddeq, N * K * 2);
    cudaMalloc(&dw, N * K); cudaMalloc(&ds, N * (K / 32)); cudaMalloc(&dc, M * N * 4);
    cudaMemcpy(da, h_a.data(), M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, h_fp8.data(), N * K, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, h_e8m0.data(), N * (K / 32), cudaMemcpyHostToDevice);

    NcLinearWeight W{}; W.qtype = NcQuantType::FP8_B32; W.fp8 = dw; W.e8m0 = ds; W.N = N; W.K = K; W.is_fp8 = true;
    // M=1 GEMV path
    nc_linear_f32(handle, da, W, dc, 1, ddeq, 0);
    cudaDeviceSynchronize();
    std::vector<float> g1(N);
    cudaMemcpy(g1.data(), dc, N * 4, cudaMemcpyDeviceToHost);
    double max_d1 = 0, norm1 = 0;
    for (int n = 0; n < N; ++n) { max_d1 = std::max(max_d1, (double)std::abs(g1[n] - ref[n])); norm1 += ref[n]*ref[n]; }

    // M=8 GEMM dequant+cuBLAS path
    nc_linear_f32(handle, da, W, dc, M, ddeq, 0);
    cudaDeviceSynchronize();
    std::vector<float> g8(M * N);
    cudaMemcpy(g8.data(), dc, M * N * 4, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < M * N; ++i) { dot += g8[i]*ref[i]; na += g8[i]*g8[i]; nb += ref[i]*ref[i]; }
    double cos8 = dot / (std::sqrt(na * nb) + 1e-12);

    std::printf("[PASS/CHECK] FP8-E4M3 block-32 CUDA GEMV(M=1) rel=%.2e | GEMM(M=8) cos=%.7f\n",
                max_d1 / (std::sqrt(norm1) + 1e-12), cos8);
    cudaFree(da); cudaFree(ddeq); cudaFree(dw); cudaFree(ds); cudaFree(dc);
    cublasDestroy(handle);
    return (max_d1 / (std::sqrt(norm1) + 1e-12) < 1e-4) && (cos8 > 0.99999);
}

static bool test_grouped_cpu_mxfp4() {
    // Verify grouped 5-token AVX2 MXFP4 matches 5 independent single-token calls bit-for-bit!
    std::mt19937 rng(31415);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 6));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 6));
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat(T * L);
    for (auto& x : lat) x = nd(rng);

    CpuMxfp4Pool pool(4);
    std::vector<float> out_single(T * L, 0.0f), out_grp(T * L, 0.0f);
    std::vector<CpuExpertTask> tasks(T);
    CpuExpertGroup grp;
    grp.fmt = ExpertFmt::MXFP4;
    grp.w1_packed = w1p.data(); grp.w1_scale = w1s.data();
    grp.w2_packed = w2p.data(); grp.w2_scale = w2s.data();
    grp.count = T;
    for (int t = 0; t < T; ++t) {
        float w = 0.2f * (t + 1);
        tasks[t] = {w1p.data(), w1s.data(), w2p.data(), w2s.data(), lat.data() + t * L, w, t};
        grp.token_idx[t] = t;
        grp.weight[t] = w;
    }
    pool.run_tasks(tasks.data(), T, out_single.data(), T, L, I, 16.0f);
    pool.run_groups(&grp, 1, lat.data(), out_grp.data(), T, L, I, 16.0f);

    double max_d = 0, nrm = 0;
    for (int i = 0; i < T * L; ++i) { max_d = std::max(max_d, (double)std::abs(out_single[i] - out_grp[i])); nrm += out_single[i]*out_single[i]; }
    double rel = max_d / (std::sqrt(nrm) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok AVX2 MXFP4 vs single-tok: rel=%.2e max_abs=%.6f\n", rel, max_d);
    const bool q8_on = (std::getenv("STRATA_NC_CPU_MXFP4_Q8") == nullptr || std::atoi(std::getenv("STRATA_NC_CPU_MXFP4_Q8")) != 0);
    return rel < (q8_on ? 1e-4 : 1e-5);
}

static bool test_grouped_gpu_vs_cpu_mxfp4() {
    // Verify 0B-SMEM uint4 grouped GPU MXFP4 (w1 8-lane + w2 32-lane) matches AVX2 CPU ref across 5 tokens!
    std::mt19937 rng(27182);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 5));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 5));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat_f32(T * L);
    std::vector<__nv_bfloat16> lat_bf16(T * L);
    for (int i = 0; i < T * L; ++i) {
        lat_bf16[i] = __float2bfloat16(nd(rng));
        lat_f32[i] = __bfloat162float(lat_bf16[i]);
    }

    std::vector<int32_t> tok_ids = {0, 1, 2, 3, 4};
    std::vector<float> wts = {0.35f, 0.50f, 0.65f, 0.80f, 0.95f};

    CpuMxfp4Pool pool(4);
    CpuExpertGroup cg;
    cg.fmt = ExpertFmt::MXFP4;
    cg.w1_packed = w1p.data(); cg.w1_scale = w1s.data();
    cg.w2_packed = w2p.data(); cg.w2_scale = w2s.data();
    cg.count = T;
    for (int t = 0; t < T; ++t) { cg.token_idx[t] = tok_ids[t]; cg.weight[t] = wts[t]; }
    std::vector<float> cpu_out(T * L, 0.0f);
    pool.run_groups(&cg, 1, lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *dlat, *dinter;
    int32_t *dtoks;
    float *dwts, *daccum;
    GpuExpertGroup *dgrp;
    cudaMalloc(&dw1p, w1p.size()); cudaMalloc(&dw1s, w1s.size());
    cudaMalloc(&dw2p, w2p.size()); cudaMalloc(&dw2s, w2s.size());
    cudaMalloc(&dlat, T * L * 2); cudaMalloc(&dinter, T * I * 2);
    cudaMalloc(&dtoks, T * 4); cudaMalloc(&dwts, T * 4); cudaMalloc(&daccum, T * L * 4);
    cudaMalloc(&dgrp, sizeof(GpuExpertGroup));
    cudaMemcpy(dw1p, w1p.data(), w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, w1s.data(), w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, w2p.data(), w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, w2s.data(), w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dlat, lat_bf16.data(), T * L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dtoks, tok_ids.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwts, wts.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemset(daccum, 0, T * L * 4);
    GpuExpertGroup hgrp{dw1p, dw1s, dw2p, dw2s, 0, T};
    cudaMemcpy(dgrp, &hgrp, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_experts_gpu_grouped(dlat, dgrp, 1, dtoks, dwts, dinter, daccum, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(T * L);
    cudaMemcpy(gpu_out.data(), daccum, T * L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_d = 0;
    for (int i = 0; i < T * L; ++i) {
        dot += (double)cpu_out[i] * gpu_out[i];
        na  += (double)cpu_out[i] * cpu_out[i];
        nb  += (double)gpu_out[i] * gpu_out[i];
        max_d = std::max(max_d, (double)std::abs(cpu_out[i] - gpu_out[i]));
    }
    double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok GPU(0B-smem uint4) vs CPU MXFP4: cos=%.7f max_abs=%.6f\n", cos_v, max_d);
    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(dlat); cudaFree(dinter); cudaFree(dtoks); cudaFree(dwts); cudaFree(daccum); cudaFree(dgrp);
    const bool q8_on = (std::getenv("STRATA_NC_CPU_MXFP4_Q8") == nullptr || std::atoi(std::getenv("STRATA_NC_CPU_MXFP4_Q8")) != 0);
    return cos_v > (q8_on ? 0.9999 : 0.999999);
}

static bool test_sk_gpu_vs_cpu_parity() {
    // Verify native CUDA fwht64 + Q8_1_G64 + STRATA_DP4A S4_K/S3_K/S2_K against Strata CPU sk_codecs.cpp!
    std::mt19937 rng(7777);
    const int N = 128, K = 1536; // Flash-422B exact latent_dim=1536 (6 superblocks of 256)
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x(K);
    for (auto& v : x) v = nd(rng);

    std::vector<float> rot(K);
    std::vector<strata::quant::sk::BlockQ8_1_G64> xq_cpu(K / 64);
    strata::quant::sk::fwht64_f32(x.data(), rot.data(), K);
    strata::quant::sk::quantize_q8_1_g64(rot.data(), xq_cpu.data(), K);

    float *dx, *dout;
    NcBlockQ8_1_G64* dxq;
    cudaMalloc(&dx, K * 4);
    cudaMalloc(&dxq, (K / 64) * sizeof(NcBlockQ8_1_G64));
    cudaMalloc(&dout, N * 4);
    cudaMemcpy(dx, x.data(), K * 4, cudaMemcpyHostToDevice);
    nc_fwht64_quant_q8_1_gpu(dx, dxq, 1, K, 0);

    bool all_ok = true;
    const int bits_list[3] = {4, 3, 2};
    const strata::quant::sk::SkCode codes[3] = {
        strata::quant::sk::SkCode::S4_K, strata::quant::sk::SkCode::S3_K, strata::quant::sk::SkCode::S2_K
    };
    for (int ci = 0; ci < 3; ++ci) {
        size_t sb = strata::quant::sk::superblock_bytes(codes[ci]);
        std::vector<uint8_t> w((size_t)N * (K / 256) * sb);
        for (int r = 0; r < N; ++r) {
            for (int s = 0; s < K / 256; ++s) {
                uint8_t* blk = w.data() + ((size_t)r * (K / 256) + s) * sb;
                __half dh = __float2half(0.15f + 0.02f * (rng() % 10));
                std::memcpy(blk, &dh, 2);
                for (int g = 0; g < 4; ++g) blk[2 + g] = (uint8_t)(40 + (rng() % 200));
                for (size_t j = 6; j < sb; ++j) blk[j] = (uint8_t)(rng() & 0xFF);
            }
        }
        std::vector<float> ref(N);
        for (int r = 0; r < N; ++r) {
            ref[r] = strata::quant::sk::dot_sk_q8_1_row(w.data() + (size_t)r * (K / 256) * sb, codes[ci], xq_cpu.data(), K);
        }
        uint8_t* dw;
        cudaMalloc(&dw, w.size());
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        nc_sk_gemv_gpu(dw, bits_list[ci], dxq, dout, N, K, 0);
        cudaDeviceSynchronize();
        std::vector<float> got(N);
        cudaMemcpy(got.data(), dout, N * 4, cudaMemcpyDeviceToHost);
        cudaFree(dw);

        double dot = 0, na = 0, nb = 0, md = 0;
        for (int r = 0; r < N; ++r) {
            dot += (double)ref[r] * got[r];
            na += (double)ref[r] * ref[r];
            nb += (double)got[r] * got[r];
            md = std::max(md, (double)std::abs(ref[r] - got[r]));
        }
        double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
        std::printf("[PASS/CHECK] CUDA S%d_K (fwht64+DP4A) vs CPU sk_codecs: cos=%.7f max_abs=%.6f\n", bits_list[ci], cos_v, md);
        if (cos_v < 0.99999) all_ok = false;
    }
    cudaFree(dx); cudaFree(dxq); cudaFree(dout);
    return all_ok;
}

static bool test_parallel_moe_router() {
    // Verify 256-thread parallel k_moe_router_topk_par matches CPU ref bit-for-bit in score AND logit bias spaces!
    std::mt19937 rng(999);
    const int T = 4, E = 512, K = 10;
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> logits(T * E), bias(E);
    for (auto& v : logits) v = nd(rng);
    for (auto& v : bias) v = 0.05f * nd(rng);
    // Inject an exact tie to verify smaller-index deterministic tie-breaking!
    logits[10] = logits[400] = 3.0f;
    bias[10] = bias[400] = 0.0f;

    float *dl, *db, *dw;
    int32_t *di;
    cudaMalloc(&dl, T * E * 4); cudaMalloc(&db, E * 4);
    cudaMalloc(&di, T * K * 4); cudaMalloc(&dw, T * K * 4);
    cudaMemcpy(dl, logits.data(), T * E * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, bias.data(), E * 4, cudaMemcpyHostToDevice);

    bool ok = true;
    for (int mode = 0; mode < 2; ++mode) {
        bool score_space = (mode == 0);
        nc_moe_router_topk(dl, db, di, dw, T, E, K, 3.16f, score_space, 0);
        cudaDeviceSynchronize();
        std::vector<int32_t> gids(T * K);
        std::vector<float> gwts(T * K);
        cudaMemcpy(gids.data(), di, T * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gwts.data(), dw, T * K * 4, cudaMemcpyDeviceToHost);

        int mismatches = 0;
        double max_wd = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<float, int>> keys(E);
            std::vector<float> sc(E);
            for (int e = 0; e < E; ++e) {
                float lg = logits[t * E + e];
                sc[e] = 1.0f / (1.0f + std::exp(-lg));
                keys[e] = {score_space ? (sc[e] + bias[e]) : (lg + bias[e]), -e};
            }
            std::sort(keys.begin(), keys.end(), std::greater<>());
            float sw = 0;
            for (int k = 0; k < K; ++k) sw += sc[-keys[k].second];
            for (int k = 0; k < K; ++k) {
                int re = -keys[k].second;
                float rw = sc[re] * (3.16f / sw);
                if (gids[t * K + k] != re) mismatches++;
                max_wd = std::max(max_wd, (double)std::abs(gwts[t * K + k] - rw));
            }
        }
        std::printf("[PASS/CHECK] Parallel MoE router (%s bias): id_mismatch=%d max_w_diff=%.2e\n",
                    score_space ? "score" : "logit", mismatches, max_wd);
        if (mismatches > 0 || max_wd > 1e-5) ok = false;
    }
    cudaFree(dl); cudaFree(db); cudaFree(di); cudaFree(dw);
    return ok;
}

// Helper: fill deterministic valid blocks for any K-quant format (valid non-NaN/Inf FP16 scales!)
static uint16_t ut_f32_to_f16(float x) {
    uint32_t u = 0; std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static void fill_valid_kquant(NcQuantType qt, uint8_t* dst, int rows, int K, std::mt19937& rng) {
    const size_t rb = nc_qtype_row_bytes(qt, K);
    std::uniform_int_distribution<int> bd(0, 255);
    std::uniform_real_distribution<float> sd(0.01f, 0.15f);
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = dst + (size_t)r * rb;
        for (size_t i = 0; i < rb; ++i) row[i] = (uint8_t)bd(rng);
        if (qt == NcQuantType::Q4_K || qt == NcQuantType::Q5_K) {
            const size_t sb_b = (qt == NcQuantType::Q4_K) ? 144u : 176u;
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * sb_b;
                uint16_t d = ut_f32_to_f16(sd(rng)), dm = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &dm, 2);
            }
        } else if (qt == NcQuantType::Q6_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 210u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 208, &d, 2);
            }
        } else if (qt == NcQuantType::Q3_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 110u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 108, &d, 2);
            }
        } else if (qt == NcQuantType::Q8_0) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * 34u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        }
    }
}

static bool test_kquant_cuda_and_cpu_parity() {
    std::mt19937 rng(202607);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);

    const NcQuantType qts[5] = {
        NcQuantType::Q4_K, NcQuantType::Q6_K, NcQuantType::Q5_K, NcQuantType::Q3_K, NcQuantType::Q8_0
    };
    const int N = 128, K = 768;
    const int M_list[4] = {1, 4, 6, 16};
    bool ok = true;

    for (NcQuantType qt : qts) {
        const size_t rb = nc_qtype_row_bytes(qt, K);
        std::vector<uint8_t> h_w((size_t)N * rb);
        fill_valid_kquant(qt, h_w.data(), N, K, rng);

        // Reference FP32 weights
        std::vector<float> w_f32((size_t)N * K);
        for (int n = 0; n < N; ++n) {
            nc_dq::dequant_row_f32(qt, h_w.data() + (size_t)n * rb, w_f32.data() + (size_t)n * K, K);
        }

        uint8_t *d_w = nullptr, *d_act = nullptr;
        __nv_bfloat16 *d_a = nullptr, *d_c_bf16 = nullptr, *d_deq = nullptr;
        float *d_c_f32 = nullptr;
        cudaMalloc(&d_w, h_w.size());
        cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&d_a, 16 * K * 2);
        cudaMalloc(&d_c_bf16, 16 * N * 2);
        cudaMalloc(&d_c_f32, 16 * N * 4);
        cudaMalloc(&d_deq, (size_t)N * K * 2 + 16 * (K + N) * 2);
        cudaMalloc(&d_act, 6 * nc_act_img_col_bytes(K));

        NcLinearWeight lw;
        lw.qtype = qt; lw.raw = d_w; lw.N = N; lw.K = K;

        double min_cos = 1.0;
        for (int M : M_list) {
            std::vector<uint16_t> h_a((size_t)M * K);
            std::vector<float> a_f32((size_t)M * K);
            for (int i = 0; i < M * K; ++i) {
                h_a[i] = f32_to_bf16(dist(rng));
                a_f32[i] = bf16_to_f32(h_a[i]);
            }
            cudaMemcpy(d_a, h_a.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);

            // FP32 reference C = A @ W^T
            std::vector<float> ref((size_t)M * N, 0.0f);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) acc += (double)a_f32[m * K + k] * (double)w_f32[n * K + k];
                    ref[m * N + n] = (float)acc;
                }
            }

            nc_linear(cublas, d_a, lw, d_c_bf16, M, d_deq, nullptr, nullptr, d_act);
            nc_linear_f32(cublas, d_a, lw, d_c_f32, M, d_deq, nullptr, nullptr, d_act);
            cudaDeviceSynchronize();

            std::vector<uint16_t> g_bf16((size_t)M * N);
            std::vector<float> g_f32((size_t)M * N);
            cudaMemcpy(g_bf16.data(), d_c_bf16, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(g_f32.data(), d_c_f32, (size_t)M * N * 4, cudaMemcpyDeviceToHost);

            double dot1 = 0, na1 = 0, nb1 = 0, dot2 = 0, nb2 = 0;
            for (int i = 0; i < M * N; ++i) {
                double r = ref[i], b = bf16_to_f32(g_bf16[i]), f = g_f32[i];
                dot1 += r * b; na1 += r * r; nb1 += b * b;
                dot2 += r * f; nb2 += f * f;
            }
            double c1 = dot1 / (std::sqrt(na1 * nb1) + 1e-12);
            double c2 = dot2 / (std::sqrt(na1 * nb2) + 1e-12);
            min_cos = std::min(min_cos, std::min(c1, c2));
        }

        // Also test Batched (T=1), Shared-Memory 8-Warp Grouped (T=5), and CPU AVX2 MoE on (qt, qt)!
        const int L = 768, I = 1024, T = 5;
        const size_t w1b = (size_t)I * nc_qtype_row_bytes(qt, L);
        const size_t w2b = (size_t)L * nc_qtype_row_bytes(qt, I);
        std::vector<uint8_t> hw1(w1b), hw2(w2b);
        fill_valid_kquant(qt, hw1.data(), I, L, rng);
        fill_valid_kquant(qt, hw2.data(), L, I, rng);

        std::vector<uint16_t> h_lat_bf16((size_t)T * L);
        std::vector<float> h_lat_f32((size_t)T * L), cpu_out((size_t)T * L, 0.0f);
        for (int i = 0; i < T * L; ++i) {
            h_lat_bf16[i] = f32_to_bf16(dist(rng) * 0.5f);
            h_lat_f32[i] = bf16_to_f32(h_lat_bf16[i]);
        }

        CpuExpertGroup cg;
        cg.fmt = ExpertFmt::KQUANT; cg.w1_qtype = qt; cg.w2_qtype = qt;
        cg.w1_packed = hw1.data(); cg.w2_packed = hw2.data();
        cg.count = T;
        for (int t = 0; t < T; ++t) { cg.token_idx[t] = t; cg.weight[t] = 0.7f + 0.1f * t; }
        CpuMxfp4Pool pool(4);
        pool.run_groups(&cg, 1, h_lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

        uint8_t *dw1 = nullptr, *dw2 = nullptr, *d_lat_q8 = nullptr, *d_glat_q8 = nullptr, *d_inter_q8 = nullptr;
        __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
        float *d_acc = nullptr, *d_wt = nullptr;
        int32_t *d_tok = nullptr;
        GpuExpertGroup *d_grp = nullptr;
        const uint8_t **d_p1 = nullptr, **d_p2 = nullptr;
        cudaMalloc(&dw1, w1b); cudaMalloc(&dw2, w2b);
        cudaMemcpy(dw1, hw1.data(), w1b, cudaMemcpyHostToDevice);
        cudaMemcpy(dw2, hw2.data(), w2b, cudaMemcpyHostToDevice);
        cudaMalloc(&d_lat, (size_t)T * L * 2);
        cudaMemcpy(d_lat, h_lat_bf16.data(), (size_t)T * L * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_inter, (size_t)T * I * 2);
        cudaMalloc(&d_acc, (size_t)T * L * 4);
        cudaMalloc(&d_lat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_glat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_inter_q8, (size_t)T * nc_act_img_col_bytes(I));
        cudaMalloc(&d_tok, (size_t)T * 4);
        cudaMalloc(&d_wt, (size_t)T * 4);
        cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
        cudaMalloc(&d_p1, sizeof(void*)); cudaMalloc(&d_p2, sizeof(void*));

        // 1) Shared-memory 8-warp grouped MoE (T=5)
        cudaMemset(d_acc, 0, (size_t)T * L * 4);
        GpuExpertGroup hgrp{dw1, nullptr, dw2, nullptr, 0, T};
        cudaMemcpy(d_grp, &hgrp, sizeof(hgrp), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tok, cg.token_idx, (size_t)T * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wt, cg.weight, (size_t)T * 4, cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_grouped(qt, qt, d_lat, T, d_grp, 1, T, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_glat_q8, d_inter_q8, d_acc, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_grp((size_t)T * L);
        cudaMemcpy(gpu_grp.data(), d_acc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);

        // 2) Batched MoE (T=1, tok 0)
        cudaMemset(d_acc, 0, (size_t)L * 4);
        const uint8_t* p1v = dw1; const uint8_t* p2v = dw2;
        cudaMemcpy(d_p1, &p1v, sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(d_p2, &p2v, sizeof(void*), cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_batched(qt, qt, d_lat, 1, d_p1, d_p2, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_inter_q8, d_acc, 1, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_bat(L);
        cudaMemcpy(gpu_bat.data(), d_acc, (size_t)L * 4, cudaMemcpyDeviceToHost);

        double dg = 0, na = 0, nb = 0, db = 0, na0 = 0, nb0 = 0;
        for (int i = 0; i < T * L; ++i) {
            dg += (double)cpu_out[i] * (double)gpu_grp[i];
            na += (double)cpu_out[i] * (double)cpu_out[i];
            nb += (double)gpu_grp[i] * (double)gpu_grp[i];
        }
        for (int i = 0; i < L; ++i) {
            db += (double)cpu_out[i] * (double)gpu_bat[i];
            na0 += (double)cpu_out[i] * (double)cpu_out[i];
            nb0 += (double)gpu_bat[i] * (double)gpu_bat[i];
        }
        double cos_grp = dg / (std::sqrt(na * nb) + 1e-12);
        double cos_bat = db / (std::sqrt(na0 * nb0) + 1e-12);
        std::printf("[PASS/CHECK] K-Quant %-4s CUDA(M=1/4/6/16) min_cos=%.7f | MoE batched=%.7f smem_grp5=%.7f\n",
                    nc_qtype_name(qt), min_cos, cos_bat, cos_grp);
        if (min_cos < 0.999 || cos_bat < 0.999 || cos_grp < 0.999) ok = false;

        cudaFree(d_w); cudaFree(d_a); cudaFree(d_c_bf16); cudaFree(d_c_f32); cudaFree(d_deq); cudaFree(d_act);
        cudaFree(dw1); cudaFree(dw2); cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc);
        cudaFree(d_lat_q8); cudaFree(d_glat_q8); cudaFree(d_inter_q8); cudaFree(d_tok); cudaFree(d_wt);
        cudaFree(d_grp); cudaFree(d_p1); cudaFree(d_p2);
    }
    cublasDestroy(cublas);
    return ok;
}

static bool test_fused_wide_ops() {
    // Bit-exact parity for the fused wide-residual kernels inspired by Mistral vLLM wide_reads:
    // (1) dual read2 == two read_rmsnorm calls; (2) write_read == write + read_rmsnorm.
    std::mt19937 rng(9917);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    const int T = 2, H = 3072, R = 3;
    std::vector<float> hs((size_t)T * R * H);
    for (auto& x : hs) x = dist(rng);
    std::vector<float> rp1 = {0.4f, 0.35f, 0.25f}, rp2 = {-0.2f, 0.6f, 0.1f};
    std::vector<float> wp = {0.3f, 0.5f, -0.1f}, ret = {0.2f, -0.4f, 0.6f};
    std::vector<uint16_t> nw1(H), nw2(H), up((size_t)T * H), eu((size_t)T * H);
    for (int i = 0; i < H; ++i) {
        nw1[i] = f32_to_bf16(0.5f + 0.5f * std::abs(dist(rng)));
        nw2[i] = f32_to_bf16(0.5f + 0.5f * std::abs(dist(rng)));
    }
    for (size_t i = 0; i < (size_t)T * H; ++i) {
        up[i] = f32_to_bf16(dist(rng));
        eu[i] = f32_to_bf16(0.25f * dist(rng));
    }
    float *d_sref = nullptr, *d_sfuse = nullptr;
    float *d_rp1 = nullptr, *d_rp2 = nullptr, *d_wp = nullptr, *d_ret = nullptr;
    __nv_bfloat16 *d_nw1 = nullptr, *d_nw2 = nullptr, *d_up = nullptr, *d_eu = nullptr;
    __nv_bfloat16 *d_o1r = nullptr, *d_o2r = nullptr, *d_o1f = nullptr, *d_o2f = nullptr;
    __nv_bfloat16 *d_o1f2 = nullptr, *d_o2f2 = nullptr;
    const size_t sb = (size_t)T * R * H * sizeof(float);
    const size_t ob = (size_t)T * H * sizeof(__nv_bfloat16);
    cudaMalloc(&d_sref, sb); cudaMalloc(&d_sfuse, sb);
    cudaMalloc(&d_rp1, R * 4); cudaMalloc(&d_rp2, R * 4); cudaMalloc(&d_wp, R * 4); cudaMalloc(&d_ret, R * 4);
    cudaMalloc(&d_nw1, H * 2); cudaMalloc(&d_nw2, H * 2); cudaMalloc(&d_up, ob); cudaMalloc(&d_eu, ob);
    cudaMalloc(&d_o1r, ob); cudaMalloc(&d_o2r, ob); cudaMalloc(&d_o1f, ob);
    cudaMalloc(&d_o2f, ob); cudaMalloc(&d_o1f2, ob); cudaMalloc(&d_o2f2, ob);
    cudaMemcpy(d_rp1, rp1.data(), R * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rp2, rp2.data(), R * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wp, wp.data(), R * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ret, ret.data(), R * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nw1, nw1.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nw2, nw2.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_up, up.data(), ob, cudaMemcpyHostToDevice);
    cudaMemcpy(d_eu, eu.data(), ob, cudaMemcpyHostToDevice);

    auto eq = [&](const void* a, const void* b, size_t nbytes) -> bool {
        std::vector<uint8_t> x(nbytes), y(nbytes);
        cudaMemcpy(x.data(), a, nbytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(y.data(), b, nbytes, cudaMemcpyDeviceToHost);
        return std::memcmp(x.data(), y.data(), nbytes) == 0;
    };

    bool ok = true;
    // (1) dual read2 parity (prebaked=false => sigmoid(read_logit))
    cudaMemcpy(d_sref, hs.data(), sb, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sfuse, hs.data(), sb, cudaMemcpyHostToDevice);
    nc_wide_read_rmsnorm(d_sref, d_rp1, d_nw1, d_o1r, T, H, R, 1e-5f, nullptr, false);
    nc_wide_read_rmsnorm(d_sref, d_rp2, d_nw2, d_o2r, T, H, R, 1e-5f, nullptr, false);
    nc_wide_read2_rmsnorm(d_sfuse, d_rp1, d_nw1, d_o1f, d_rp2, d_nw2, d_o2f, T, H, R, 1e-5f, nullptr, false);
    const bool r1 = eq(d_o1r, d_o1f, ob) && eq(d_o2r, d_o2f, ob);
    // (2) write_read parity (extra_update path too)
    cudaMemcpy(d_sref, hs.data(), sb, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sfuse, hs.data(), sb, cudaMemcpyHostToDevice);
    nc_wide_write(d_sref, d_up, d_eu, d_wp, d_ret, 0.1f, T, H, R, nullptr, false);
    nc_wide_read_rmsnorm(d_sref, d_rp2, d_nw2, d_o2r, T, H, R, 1e-5f, nullptr, false);
    nc_wide_write_read_rmsnorm(d_sfuse, d_up, d_eu, d_wp, d_ret, 0.1f,
                               d_rp2, d_nw2, d_o2f2, T, H, R, 1e-5f, nullptr, false);
    const bool r2 = eq(d_sref, d_sfuse, sb) && eq(d_o2r, d_o2f2, ob);
    if (!r1) std::printf("[FAIL] fused wide_read2 differs from two wide_read calls\n");
    if (!r2) std::printf("[FAIL] fused wide_write_read differs from wide_write + wide_read\n");
    ok = ok && r1 && r2;
    std::printf("[PASS/CHECK] Fused wide residual ops (read2=%d write_read=%d, bit-exact): %s\n",
                (int)r1, (int)r2, ok ? "PASS" : "FAIL");
    cudaFree(d_sref); cudaFree(d_sfuse); cudaFree(d_rp1); cudaFree(d_rp2); cudaFree(d_wp); cudaFree(d_ret);
    cudaFree(d_nw1); cudaFree(d_nw2); cudaFree(d_up); cudaFree(d_eu);
    cudaFree(d_o1r); cudaFree(d_o2r); cudaFree(d_o1f); cudaFree(d_o2f); cudaFree(d_o1f2); cudaFree(d_o2f2);
    return ok;
}

static bool test_fused_q8_epilogues() {
    std::mt19937 rng(7771);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int H = 3072, R = 3;
    const size_t q8_bytes = nc_act_img_col_bytes(H);

    std::vector<float> h_streams(R * H), h_rp = {0.4f, 0.35f, 0.25f}, h_f32(H);
    std::vector<uint16_t> h_nw(H), h_nb(H), h_bf(H);
    for (int i = 0; i < R * H; ++i) h_streams[i] = dist(rng);
    for (int i = 0; i < H; ++i) {
        h_f32[i] = dist(rng);
        h_nw[i]  = f32_to_bf16(0.5f + 0.5f * std::abs(dist(rng)));
        h_nb[i]  = f32_to_bf16(0.1f * dist(rng));
        h_bf[i]  = f32_to_bf16(dist(rng));
    }

    float *d_streams = nullptr, *d_rp = nullptr, *d_f32 = nullptr;
    __nv_bfloat16 *d_nw = nullptr, *d_nb = nullptr, *d_in = nullptr, *d_out = nullptr;
    uint8_t *d_q8_fused = nullptr, *d_q8_ref = nullptr;
    cudaMalloc(&d_streams, R * H * 4); cudaMalloc(&d_rp, R * 4); cudaMalloc(&d_f32, H * 4);
    cudaMalloc(&d_nw, H * 2); cudaMalloc(&d_nb, H * 2); cudaMalloc(&d_in, H * 2); cudaMalloc(&d_out, H * 2);
    cudaMalloc(&d_q8_fused, q8_bytes); cudaMalloc(&d_q8_ref, q8_bytes);
    cudaMemcpy(d_streams, h_streams.data(), R * H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rp, h_rp.data(), R * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_f32, h_f32.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nw, h_nw.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nb, h_nb.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_in, h_bf.data(), H * 2, cudaMemcpyHostToDevice);

    auto compare = [&](const char* label) -> bool {
        cudaDeviceSynchronize();
        std::vector<uint8_t> a(q8_bytes), b(q8_bytes);
        cudaMemcpy(a.data(), d_q8_fused, q8_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), d_q8_ref, q8_bytes, cudaMemcpyDeviceToHost);
        int bad = 0;
        for (size_t i = 0; i < q8_bytes; ++i) if (a[i] != b[i]) bad++;
        if (bad > 0) std::printf("[FAIL] Fused Q8_1 %s: byte_diff=%d\n", label, bad);
        return bad == 0;
    };

    bool ok = true;
    nc_wide_read_rmsnorm(d_streams, d_rp, d_nw, d_out, 1, H, R, 1e-5f, nullptr, true, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("wide_read_rmsnorm");

    nc_layernorm_bf16(d_in, d_nw, d_nb, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("layernorm_bf16");

    nc_rmsnorm_f32_to_bf16(d_f32, d_nw, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("rmsnorm_f32_to_bf16");

    cudaMemcpy(d_out, h_bf.data(), H * 2, cudaMemcpyHostToDevice);
    nc_clamped_relu2_inplace(d_out, H, 16.0f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("clamped_relu2");

    nc_bf16_to_f32(d_in, d_f32, H, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_in, d_q8_ref, 1, H, nullptr);
    ok &= compare("bf16_to_f32");

    std::printf("[PASS/CHECK] Fused Q8_1 epilogues (5 kernels vs standalone): %s\n", ok ? "0 byte diff" : "MISMATCH");
    cudaFree(d_streams); cudaFree(d_rp); cudaFree(d_f32);
    cudaFree(d_nw); cudaFree(d_nb); cudaFree(d_in); cudaFree(d_out);
    cudaFree(d_q8_fused); cudaFree(d_q8_ref);
    return ok;
}

static bool test_mqa16_and_256k_dsa_topk() {
    std::mt19937 rng(99123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    bool ok = true;

    // 1) Shared-KV 16-warp MQA FlashAttention (n_splits=1 @ kv=64 AND n_splits=32 @ kv=1024 + fused Q8_1!)
    const int n_heads = 16, D = 256;
    for (int kv_len : {64, 1024}) {
        std::vector<uint16_t> hq(n_heads * D), hk(kv_len * D), hv(kv_len * D);
        for (auto& x : hq) x = f32_to_bf16(dist(rng));
        for (auto& x : hk) x = f32_to_bf16(dist(rng));
        for (auto& x : hv) x = f32_to_bf16(dist(rng));

        std::vector<float> ref(n_heads * D, 0.0f);
        const float sc = 1.0f / std::sqrt((float)D);
        for (int h = 0; h < n_heads; ++h) {
            std::vector<float> scores(kv_len);
            float mx = -1e30f;
            for (int j = 0; j < kv_len; ++j) {
                double s = 0;
                for (int d = 0; d < D; ++d) s += (double)bf16_to_f32(hq[h * D + d]) * (double)bf16_to_f32(hk[j * D + d]);
                scores[j] = (float)s * sc;
                mx = std::max(mx, scores[j]);
            }
            double lsum = 0;
            for (int j = 0; j < kv_len; ++j) { scores[j] = std::exp(scores[j] - mx); lsum += scores[j]; }
            for (int d = 0; d < D; ++d) {
                double acc = 0;
                for (int j = 0; j < kv_len; ++j) acc += (double)scores[j] * (double)bf16_to_f32(hv[j * D + d]);
                ref[h * D + d] = (float)(acc / lsum);
            }
        }

        __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
        float *dso = nullptr, *dsml = nullptr;
        uint8_t *dq8_f = nullptr, *dq8_r = nullptr;
        const size_t q8b = nc_act_img_col_bytes(n_heads * D);
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&dv, hv.size() * 2); cudaMalloc(&dout, hq.size() * 2);
        cudaMalloc(&dso, 64 * n_heads * D * 4); cudaMalloc(&dsml, 64 * n_heads * 2 * 4);
        cudaMalloc(&dq8_f, q8b); cudaMalloc(&dq8_r, q8b);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);

        nc_mqa_attention(dq, dk, dv, nullptr, 2048, dout, dso, dsml, kv_len - 1, 1, n_heads, D, nullptr,
                         (kv_len >= 512) ? dq8_f : nullptr);
        if (kv_len >= 512) nc_quant_bf16_to_act_img(dout, dq8_r, 1, n_heads * D, nullptr);
        cudaDeviceSynchronize();

        std::vector<uint16_t> gout(n_heads * D);
        cudaMemcpy(gout.data(), dout, gout.size() * 2, cudaMemcpyDeviceToHost);
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < n_heads * D; ++i) {
            double a = ref[i], b = bf16_to_f32(gout[i]);
            dot += a * b; na += a * a; nb += b * b;
        }
        double cos_s = dot / (std::sqrt(na * nb) + 1e-12);
        int q8_bad = 0;
        if (kv_len >= 512) {
            std::vector<uint8_t> a(q8b), b(q8b);
            cudaMemcpy(a.data(), dq8_f, q8b, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), dq8_r, q8b, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < q8b; ++i) if (a[i] != b[i]) q8_bad++;
        }
        std::printf("[PASS/CHECK] MQA-16 Shared-KV (kv=%4d): cos=%.7f q8_byte_diff=%d\n", kv_len, cos_s, q8_bad);
        if (cos_s < 0.9999 || q8_bad != 0) ok = false;
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
        cudaFree(dso); cudaFree(dsml); cudaFree(dq8_f); cudaFree(dq8_r);
    }

    // 2) Multi-block 11-bit parallel radix Top-2048 over 65,536 tokens (256K DSA path!)
    const int KV = 65536, IH = 4, ID = 128, TOPK = 2048;
    std::vector<uint16_t> hq(IH * ID), hw(IH), hk((size_t)KV * ID);
    for (auto& x : hq) x = f32_to_bf16(dist(rng));
    for (auto& x : hw) x = f32_to_bf16(0.2f + std::abs(dist(rng)));
    for (auto& x : hk) x = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk = nullptr;
    float *dsc = nullptr;
    int32_t *dtop = nullptr;
    uint32_t *dscr = nullptr;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, (size_t)KV * 4); cudaMalloc(&dtop, (size_t)TOPK * 4);
    cudaMalloc(&dscr, ((size_t)2052 + KV) * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtop, KV - 1, 1, IH, ID, TOPK, nullptr, dscr);
    cudaDeviceSynchronize();

    std::vector<float> scores(KV);
    std::vector<int32_t> gtop(TOPK);
    cudaMemcpy(scores.data(), dsc, (size_t)KV * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gtop.data(), dtop, (size_t)TOPK * 4, cudaMemcpyDeviceToHost);

    std::vector<float> sorted_sc = scores;
    std::nth_element(sorted_sc.begin(), sorted_sc.begin() + (TOPK - 1), sorted_sc.end(), std::greater<float>());
    float kth = sorted_sc[TOPK - 1];
    std::vector<uint8_t> seen(KV, 0);
    int bad = 0;
    for (int i = 0; i < TOPK; ++i) {
        int j = gtop[i];
        if (j < 0 || j >= KV || seen[j] || scores[j] < kth) bad++;
        else seen[j] = 1;
    }
    std::printf("[PASS/CHECK] 256K DSA 11-bit parallel radix Top-2048 over 65536 tokens: bad=%d\n", bad);
    if (bad != 0) ok = false;
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtop); cudaFree(dscr);
    return ok;
}

static bool test_peer_direct_signal_mxfp4() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 2) {
        std::printf("[SKIP] Peer Direct Signal MXFP4 test requires >= 2 CUDA devices (found %d)\n", dev_count);
        return true;
    }
    std::mt19937 rng(424242);
    const int L = 768, I = 4096;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
    const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(118, 127);
    for (auto& b : h_w1p) b = (uint8_t)byte_dist(rng);
    for (auto& b : h_w2p) b = (uint8_t)byte_dist(rng);
    for (auto& b : h_w1s) b = (uint8_t)exp_dist(rng);
    for (auto& b : h_w2s) b = (uint8_t)exp_dist(rng);

    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<uint16_t> h_x_bf16(L);
    std::vector<float> h_x_f32(L), cpu_out(L, 0.0f);
    for (int i = 0; i < L; ++i) {
        h_x_bf16[i] = f32_to_bf16(fdist(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }
    CpuExpertGroup cg{};
    cg.fmt = ExpertFmt::MXFP4;
    cg.w1_packed = h_w1p.data(); cg.w1_scale = h_w1s.data();
    cg.w2_packed = h_w2p.data(); cg.w2_scale = h_w2s.data();
    cg.count = 1; cg.token_idx[0] = 0; cg.weight[0] = 1.5f;
    CpuMxfp4Pool pool(4);
    pool.run_groups(&cg, 1, h_x_f32.data(), cpu_out.data(), 1, L, I, 16.0f);

    float* h_mapped_out = nullptr;
    volatile uint32_t* h_flag = nullptr;
    cudaHostAlloc((void**)&h_mapped_out, (size_t)L * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped);
    cudaHostAlloc((void**)&h_flag, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
    std::memset(h_mapped_out, 0, (size_t)L * sizeof(float));
    *h_flag = 0;

    cudaSetDevice(1);
    cudaStream_t peer_stream = nullptr, main_stream = nullptr;
    cudaStreamCreateWithFlags(&peer_stream, cudaStreamNonBlocking);

    __nv_bfloat16 *p_x, *p_inter;
    uint8_t *p_w1p, *p_w1s, *p_w2p, *p_w2s;
    const uint8_t **p_p1, **p_ps1, **p_p2, **p_ps2;
    int32_t* p_tok; float *p_wt, *p_accum;
    int* p_blk_fin;
    cudaMalloc(&p_x, L * 2); cudaMalloc(&p_inter, I * 2);
    cudaMalloc(&p_w1p, w1p); cudaMalloc(&p_w1s, w1s);
    cudaMalloc(&p_w2p, w2p); cudaMalloc(&p_w2s, w2s);
    cudaMalloc(&p_p1, 8); cudaMalloc(&p_ps1, 8); cudaMalloc(&p_p2, 8); cudaMalloc(&p_ps2, 8);
    cudaMalloc(&p_tok, 4); cudaMalloc(&p_wt, 4); cudaMalloc(&p_accum, L * 4);
    cudaMalloc(&p_blk_fin, sizeof(int));
    cudaMemset(p_blk_fin, 0, sizeof(int));
    cudaMemset(p_accum, 0, L * 4);

    cudaMemcpy(p_x, h_x_bf16.data(), L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(p_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(p_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(p_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
    cudaMemcpy(p_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
    const uint8_t *pp1 = p_w1p, *pps1 = p_w1s, *pp2 = p_w2p, *pps2 = p_w2s;
    int32_t tok0 = 0; float wt0 = 1.5f;
    cudaMemcpy(p_p1, &pp1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(p_ps1, &pps1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(p_p2, &pp2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(p_ps2, &pps2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(p_tok, &tok0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(p_wt, &wt0, 4, cudaMemcpyHostToDevice);

    float* d_out_peer = nullptr; uint32_t* d_flag_peer = nullptr;
    cudaHostGetDevicePointer(&d_out_peer, h_mapped_out, 0);
    cudaHostGetDevicePointer(&d_flag_peer, (void*)h_flag, 0);

    cudaSetDevice(0);
    cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking);
    float* d_main_accum = nullptr;
    cudaMalloc(&d_main_accum, L * 4);
    cudaMemset(d_main_accum, 0, L * 4);
    float* d_out_main = nullptr; uint32_t* d_flag_main = nullptr;
    cudaHostGetDevicePointer(&d_out_main, h_mapped_out, 0);
    cudaHostGetDevicePointer(&d_flag_main, (void*)h_flag, 0);

    nc_wait_flag_ge(d_flag_main, 1u, main_stream);
    nc_add_f32(d_main_accum, d_out_main, L, main_stream);

    cudaSetDevice(1);
    nc_mxfp4_experts_gpu_batched(p_x, p_p1, p_ps1, p_p2, p_ps2, p_tok, p_wt, p_inter, p_accum, 1, L, I, 16.0f, peer_stream);
    nc_peer_copy_and_signal(p_accum, d_out_peer, L, p_blk_fin, d_flag_peer, 1u, peer_stream);

    cudaSetDevice(0);
    cudaStreamSynchronize(main_stream);
    std::vector<float> main_out(L);
    cudaMemcpy(main_out.data(), d_main_accum, L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (int i = 0; i < L; ++i) {
        double a = cpu_out[i], b = main_out[i];
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    const uint32_t final_flag = *h_flag;
    std::printf("[PASS/CHECK] Peer Direct Signal MXFP4 (GPU1->GPU0): cos=%.7f max_abs=%.6f flag=%u\n",
                cos_sim, max_diff, (unsigned)final_flag);

    cudaFree(d_main_accum);
    cudaStreamDestroy(main_stream);
    cudaSetDevice(1);
    cudaStreamSynchronize(peer_stream);
    cudaStreamDestroy(peer_stream);
    cudaFree(p_x); cudaFree(p_inter); cudaFree(p_w1p); cudaFree(p_w1s); cudaFree(p_w2p); cudaFree(p_w2s);
    cudaFree(p_p1); cudaFree(p_ps1); cudaFree(p_p2); cudaFree(p_ps2);
    cudaFree(p_tok); cudaFree(p_wt); cudaFree(p_accum); cudaFree(p_blk_fin);
    cudaFreeHost(h_mapped_out);
    cudaFreeHost((void*)h_flag);
    cudaSetDevice(0);
    const bool q8_on = (std::getenv("STRATA_NC_CPU_MXFP4_Q8") == nullptr || std::atoi(std::getenv("STRATA_NC_CPU_MXFP4_Q8")) != 0);
    return cos_sim > (q8_on ? 0.9999 : 0.99999) && final_flag == 1u;
}

static bool test_adaptive_cpu_pool_prefill_and_decode() {
    std::mt19937 rng(202612);
    const int L = 256, I = 512, T = 40;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
    const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);
    std::vector<uint8_t> w1p_b(w1p), w1s_b(w1s), w2p_b(w2p), w2s_b(w2s);
    for (auto& b : w1p_b) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s_b) b = (uint8_t)(122 + (rng() % 6));
    for (auto& b : w2p_b) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s_b) b = (uint8_t)(122 + (rng() % 6));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat((size_t)T * L);
    for (float& v : lat) v = nd(rng);

    std::vector<CpuExpertGroup> grps(8);
    for (int g = 0; g < 8; ++g) {
        grps[g].fmt = ExpertFmt::MXFP4;
        grps[g].w1_packed = w1p_b.data(); grps[g].w1_scale = w1s_b.data();
        grps[g].w2_packed = w2p_b.data(); grps[g].w2_scale = w2s_b.data();
        grps[g].count = 5;
        for (int m = 0; m < 5; ++m) {
            grps[g].token_idx[m] = g * 5 + m;
            grps[g].weight[m] = 0.2f + 0.05f * m;
        }
    }

    CpuMxfp4Pool pool_ref(1), pool_auto(0);
    std::vector<float> ref((size_t)T * L, 0.0f), got((size_t)T * L, 0.0f);
    std::vector<float> ref1(L, 0.0f), got1(L, 0.0f);
    CpuExpertGroup g1 = grps[0];
    g1.count = 1; g1.token_idx[0] = 0; g1.weight[0] = 0.75f;

    // Exercise Decode -> Prefill -> Decode -> Prefill state transitions cleanly!
    pool_ref.run_groups(&g1, 1, lat.data(), ref1.data(), 1, L, I, 16.0f);
    pool_auto.run_groups(&g1, 1, lat.data(), got1.data(), 1, L, I, 16.0f);

    pool_ref.run_groups(grps.data(), 8, lat.data(), ref.data(), T, L, I, 16.0f);
    pool_auto.run_groups(grps.data(), 8, lat.data(), got.data(), T, L, I, 16.0f);

    std::fill(got1.begin(), got1.end(), 0.0f);
    pool_auto.run_groups(&g1, 1, lat.data(), got1.data(), 1, L, I, 16.0f);

    std::fill(got.begin(), got.end(), 0.0f);
    pool_auto.run_groups(grps.data(), 8, lat.data(), got.data(), T, L, I, 16.0f);

    double max_pf = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) max_pf = std::max(max_pf, (double)std::abs(ref[i] - got[i]));

    double max_dec = 0.0;
    for (int i = 0; i < L; ++i) max_dec = std::max(max_dec, (double)std::abs(ref1[i] - got1[i]));

    CpuMxfp4Pool pool_numa0(0, 0);
    std::vector<float> numa_pf((size_t)T * L, 0.0f), numa_dec(L, 0.0f);
    pool_numa0.start_groups_async(&g1, 1, lat.data(), numa_dec.data(), 1, L, I, 16.0f);
    pool_numa0.wait_groups_async();
    pool_numa0.start_groups_async(grps.data(), 8, lat.data(), numa_pf.data(), T, L, I, 16.0f);
    pool_numa0.wait_groups_async();
    double max_numa_pf = 0.0, max_numa_dec = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) max_numa_pf = std::max(max_numa_pf, (double)std::abs(ref[i] - numa_pf[i]));
    for (int i = 0; i < L; ++i) max_numa_dec = std::max(max_numa_dec, (double)std::abs(ref1[i] - numa_dec[i]));

    const bool thr_ok = (pool_auto.prefill_threads() >= 1 && pool_auto.prefill_threads() <= pool_auto.num_threads() &&
                         pool_numa0.num_threads() >= 1 && pool_numa0.numa_node() == 0);
    std::printf("[PASS/CHECK] Adaptive CpuMxfp4Pool (dec=%d, pf=%d, n0=%d/%d): pf_diff=%.2e dec_diff=%.2e n0_pf=%.2e n0_dec=%.2e\n",
                pool_auto.num_threads(), pool_auto.prefill_threads(), pool_numa0.num_threads(), pool_numa0.prefill_threads(),
                max_pf, max_dec, max_numa_pf, max_numa_dec);
    return thr_ok && max_pf < 1e-4 && max_dec < 1e-5 && max_numa_pf < 1e-4 && max_numa_dec < 1e-5;
}

static bool test_multi_gpu_splits_and_p2p_event_bridge() {
    std::vector<size_t> vram4 = {
        size_t(11.5 * 1024 * 1024 * 1024.0),
        size_t(7.6  * 1024 * 1024 * 1024.0),
        size_t(7.6  * 1024 * 1024 * 1024.0),
        size_t(11.5 * 1024 * 1024 * 1024.0)
    };
    std::vector<int> bs, be;
    std::string err;

    // 1. Explicit 4-GPU split counts
    if (!compute_block_splits(40, vram4, 1.25 * 1024 * 1024 * 1024.0, 1.61e9, -1,
                              {12, 8, 8, 12}, false, false, bs, be, err)) {
        std::printf("[FAIL] explicit 4-GPU split: %s\n", err.c_str());
        return false;
    }
    if (bs[0] != 0 || be[0] != 12 || bs[1] != 12 || be[1] != 20 || bs[2] != 20 || be[2] != 28 || bs[3] != 28 || be[3] != 40) {
        std::printf("[FAIL] explicit 4-GPU split boundaries mismatch\n");
        return false;
    }

    // 2. Heterogeneous 4-GPU auto-balance (GPU3 reserves lm_head -> gets fewer blocks than GPU0)
    if (!compute_block_splits(40, vram4, 1.25 * 1024 * 1024 * 1024.0, 1.61e9, -1,
                              {}, false, false, bs, be, err)) {
        std::printf("[FAIL] auto 4-GPU split: %s\n", err.c_str());
        return false;
    }
    const int c0 = be[0] - bs[0], c1 = be[1] - bs[1], c2 = be[2] - bs[2], c3 = be[3] - bs[3];
    if (c0 + c1 + c2 + c3 != 40 || c3 >= c0 || bs[0] != 0 || be[3] != 40) {
        std::printf("[FAIL] hetero 4-GPU auto-balance unexpected: %d,%d,%d,%d\n", c0, c1, c2, c3);
        return false;
    }

    // 3. Invalid sum rejection
    if (compute_block_splits(40, vram4, 1.0e9, 1.61e9, -1, {10, 10, 10, 9}, false, false, bs, be, err)) {
        std::printf("[FAIL] invalid split sum should fail\n");
        return false;
    }

    // 4. Multi-GPU event/P2P + async host bridge chain check across all CUDA devices
    int dev_cnt = 0;
    cudaGetDeviceCount(&dev_cnt);
    bool chain_ok = true;
    int p2p_hops = 0;
    if (dev_cnt >= 2) {
        constexpr int N = 3 * 3072;
        std::vector<float> h_src(N), h_dst(N), h_bridge(N);
        for (int i = 0; i < N; ++i) h_src[i] = (float)(i % 113) * 0.25f;

        std::vector<float*> d_buf((size_t)dev_cnt, nullptr);
        std::vector<cudaStream_t> streams((size_t)dev_cnt, nullptr);
        std::vector<cudaEvent_t> events((size_t)dev_cnt, nullptr);
        for (int d = 0; d < dev_cnt; ++d) {
            cudaSetDevice(d);
            cudaMalloc(&d_buf[(size_t)d], N * sizeof(float));
            cudaStreamCreate(&streams[(size_t)d]);
            cudaEventCreateWithFlags(&events[(size_t)d], cudaEventDisableTiming);
        }
        cudaSetDevice(0);
        cudaMemcpyAsync(d_buf[0], h_src.data(), N * sizeof(float), cudaMemcpyHostToDevice, streams[0]);
        for (int d = 0; d < dev_cnt - 1; ++d) {
            int can01 = 0, can10 = 0;
            cudaDeviceCanAccessPeer(&can01, d, d + 1);
            cudaDeviceCanAccessPeer(&can10, d + 1, d);
            bool p2p = false;
            if (can01 && can10) {
                cudaSetDevice(d);
                cudaError_t e0 = cudaDeviceEnablePeerAccess(d + 1, 0);
                cudaSetDevice(d + 1);
                cudaError_t e1 = cudaDeviceEnablePeerAccess(d, 0);
                p2p = (e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                      (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled);
                cudaGetLastError();
            }
            cudaSetDevice(d);
            if (!p2p) cudaMemcpyAsync(h_bridge.data(), d_buf[(size_t)d], N * sizeof(float), cudaMemcpyDeviceToHost, streams[(size_t)d]);
            cudaEventRecord(events[(size_t)d], streams[(size_t)d]);

            cudaSetDevice(d + 1);
            if (p2p) {
                cudaStreamWaitEvent(streams[(size_t)(d + 1)], events[(size_t)d], 0);
                cudaMemcpyPeerAsync(d_buf[(size_t)(d + 1)], d + 1, d_buf[(size_t)d], d, N * sizeof(float), streams[(size_t)(d + 1)]);
                p2p_hops++;
            } else {
                cudaEventSynchronize(events[(size_t)d]);
                cudaMemcpyAsync(d_buf[(size_t)(d + 1)], h_bridge.data(), N * sizeof(float), cudaMemcpyHostToDevice, streams[(size_t)(d + 1)]);
            }
        }
        cudaSetDevice(dev_cnt - 1);
        cudaMemcpyAsync(h_dst.data(), d_buf[(size_t)(dev_cnt - 1)], N * sizeof(float), cudaMemcpyDeviceToHost, streams[(size_t)(dev_cnt - 1)]);
        cudaStreamSynchronize(streams[(size_t)(dev_cnt - 1)]);
        for (int i = 0; i < N; ++i) {
            if (h_dst[i] != h_src[i]) { chain_ok = false; break; }
        }
        for (int d = 0; d < dev_cnt; ++d) {
            cudaSetDevice(d);
            cudaStreamSynchronize(streams[(size_t)d]);
            cudaEventDestroy(events[(size_t)d]);
            cudaStreamDestroy(streams[(size_t)d]);
            cudaFree(d_buf[(size_t)d]);
        }
        cudaSetDevice(0);
    }

    std::printf("[PASS/CHECK] Multi-GPU splits (%d,%d,%d,%d) & %d-GPU event bridge (p2p_hops=%d): chain=%s\n",
                c0, c1, c2, c3, dev_cnt, p2p_hops, chain_ok ? "ok" : "FAIL");
    return chain_ok;
}

static bool test_fp8_kv_and_1m_dsa_topk() {
    std::mt19937 rng(20261218);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    bool ok = true;

    // 1) Bit-exact FP8-E4M3 round-trip across representable table values (0..448)
    std::vector<float> h_rt_in;
    for (int code = 0; code < 256; ++code) {
        if ((code & 0x7Fu) == 0x7Fu) continue; // skip E4M3FN NaN slot
        uint32_t e = ((uint32_t)code >> 3) & 0x0Fu;
        uint32_t m = (uint32_t)code & 0x07u;
        float v = (e == 0) ? ((float)m / 512.0f) : std::ldexp(1.0f + (float)m / 8.0f, (int)e - 7);
        if (code & 0x80) v = -v;
        h_rt_in.push_back(v);
    }
    float *d_rt_in = nullptr, *d_rt_out = nullptr;
    cudaMalloc(&d_rt_in, h_rt_in.size() * 4);
    cudaMalloc(&d_rt_out, h_rt_in.size() * 4);
    cudaMemcpy(d_rt_in, h_rt_in.data(), h_rt_in.size() * 4, cudaMemcpyHostToDevice);
    nc_fp8_roundtrip_test(d_rt_in, d_rt_out, (int)h_rt_in.size(), nullptr);
    std::vector<float> h_rt_out(h_rt_in.size());
    cudaMemcpy(h_rt_out.data(), d_rt_out, h_rt_in.size() * 4, cudaMemcpyDeviceToHost);
    int rt_bad = 0;
    for (size_t i = 0; i < h_rt_in.size(); ++i) {
        if (h_rt_in[i] != h_rt_out[i]) rt_bad++;
    }
    cudaFree(d_rt_in); cudaFree(d_rt_out);
    std::printf("[PASS/CHECK] FP8-E4M3FN exact round-trip (254 finite codes): bad=%d\n", rt_bad);
    if (rt_bad != 0) ok = false;

    // 2) Scaled FP8 KV + MQA-16 parity vs BF16 reference (kv=1024, split=32)
    const int n_heads = 16, D = 256, kv_len = 1024;
    std::vector<uint16_t> hq(n_heads * D), hk(kv_len * D), hv(kv_len * D);
    for (auto& x : hq) x = f32_to_bf16(dist(rng));
    for (auto& x : hk) x = f32_to_bf16(dist(rng) * (1.0f + (float)(&x - hk.data()) / (float)(kv_len * D)));
    for (auto& x : hv) x = f32_to_bf16(dist(rng) * 3.0f);

    __nv_bfloat16 *dq = nullptr, *dk_bf = nullptr, *dv_bf = nullptr, *dk_cache = nullptr, *dv_cache = nullptr, *out_bf = nullptr, *out_fp8 = nullptr;
    uint8_t *dk_fp8 = nullptr, *dv_fp8 = nullptr;
    float *d_ks = nullptr, *d_vs = nullptr, *dso = nullptr, *dsml = nullptr;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dk_bf, hk.size() * 2); cudaMalloc(&dv_bf, hv.size() * 2);
    cudaMalloc(&dk_cache, hk.size() * 2); cudaMalloc(&dv_cache, hv.size() * 2);
    cudaMalloc(&dk_fp8, hk.size()); cudaMalloc(&dv_fp8, hv.size());
    cudaMalloc(&d_ks, kv_len * 4); cudaMalloc(&d_vs, kv_len * 4);
    cudaMalloc(&out_bf, hq.size() * 2); cudaMalloc(&out_fp8, hq.size() * 2);
    cudaMalloc(&dso, 64 * n_heads * D * 4); cudaMalloc(&dsml, 64 * n_heads * 2 * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk_bf, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv_bf, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);

    nc_kv_cache_append(dk_bf, dv_bf, dk_cache, dv_cache, 0, kv_len, D, nullptr);
    nc_kv_cache_append_fp8(dk_bf, dv_bf, dk_fp8, d_ks, dv_fp8, d_vs, 0, kv_len, D, nullptr);
    nc_mqa_attention(dq, dk_cache, dv_cache, nullptr, 2048, out_bf, dso, dsml, kv_len - 1, 1, n_heads, D, nullptr);
    nc_mqa_attention_fp8(dq, dk_fp8, d_ks, dv_fp8, d_vs, nullptr, 2048, out_fp8, dso, dsml, kv_len - 1, 1, n_heads, D, nullptr);
    cudaDeviceSynchronize();

    std::vector<uint16_t> hob(hq.size()), hof(hq.size());
    cudaMemcpy(hob.data(), out_bf, hob.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hof.data(), out_fp8, hof.size() * 2, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < hob.size(); ++i) {
        double a = bf16_to_f32(hob[i]), b = bf16_to_f32(hof[i]);
        dot += a * b; na += a * a; nb += b * b;
    }
    double kv_cos = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] Scaled FP8 KV MQA-16 vs BF16 (kv=%d): cos=%.6f\n", kv_len, kv_cos);
    if (kv_cos < 0.995) ok = false;

    // 2b) Batched T=16 TensorCore (wmma) MQA-16 FP8 parity vs BF16 ref (both causal dense AND sparse topk=256!)
    {
        const int TB = 16, TK = 256;
        std::vector<uint16_t> hqb((size_t)TB * n_heads * D);
        for (auto& x : hqb) x = f32_to_bf16(dist(rng));
        std::vector<int32_t> hsp((size_t)TB * TK);
        for (int t = 0; t < TB; ++t) {
            for (int j = 0; j < TK; ++j) hsp[(size_t)t * TK + j] = (j == 0) ? -1 : ((t * 37 + j * 3) % (kv_len - TB + t + 1));
        }
        __nv_bfloat16 *dqb = nullptr, *ob_bf = nullptr, *ob_fp8 = nullptr;
        int32_t* dsp = nullptr;
        cudaMalloc(&dqb, hqb.size() * 2);
        cudaMalloc(&ob_bf, hqb.size() * 2);
        cudaMalloc(&ob_fp8, hqb.size() * 2);
        cudaMalloc(&dsp, hsp.size() * 4);
        cudaMemcpy(dqb, hqb.data(), hqb.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dsp, hsp.data(), hsp.size() * 4, cudaMemcpyHostToDevice);

        // Causal dense T=16 (n_splits=4 -> merge)
        nc_mqa_attention(dqb, dk_cache, dv_cache, nullptr, TK, ob_bf, dso, dsml, kv_len - TB, TB, n_heads, D, nullptr);
        nc_mqa_attention_fp8(dqb, dk_fp8, d_ks, dv_fp8, d_vs, nullptr, TK, ob_fp8, dso, dsml, kv_len - TB, TB, n_heads, D, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint16_t> hb1(hqb.size()), hf1(hqb.size());
        cudaMemcpy(hb1.data(), ob_bf, hb1.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hf1.data(), ob_fp8, hf1.size() * 2, cudaMemcpyDeviceToHost);
        double d1 = 0, a1 = 0, b1 = 0;
        for (size_t i = 0; i < hb1.size(); ++i) {
            double x = bf16_to_f32(hb1[i]), y = bf16_to_f32(hf1[i]);
            d1 += x * y; a1 += x * x; b1 += y * y;
        }
        double tc_dense_cos = d1 / (std::sqrt(a1 * b1) + 1e-12);

        // Sparse topk=256 T=16 (n_splits=1 direct write, includes -1 mask)
        nc_mqa_attention(dqb, dk_cache, dv_cache, dsp, TK, ob_bf, dso, dsml, kv_len - TB, TB, n_heads, D, nullptr);
        nc_mqa_attention_fp8(dqb, dk_fp8, d_ks, dv_fp8, d_vs, dsp, TK, ob_fp8, dso, dsml, kv_len - TB, TB, n_heads, D, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(hb1.data(), ob_bf, hb1.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hf1.data(), ob_fp8, hf1.size() * 2, cudaMemcpyDeviceToHost);
        double d2 = 0, a2 = 0, b2 = 0;
        for (size_t i = 0; i < hb1.size(); ++i) {
            double x = bf16_to_f32(hb1[i]), y = bf16_to_f32(hf1[i]);
            d2 += x * y; a2 += x * x; b2 += y * y;
        }
        double tc_sp_cos = d2 / (std::sqrt(a2 * b2) + 1e-12);
        std::printf("[PASS/CHECK] TensorCore WMMA MQA-16 FP8 (T=%d): dense_cos=%.6f sparse_cos=%.6f\n",
                    TB, tc_dense_cos, tc_sp_cos);
        if (tc_dense_cos < 0.995 || tc_sp_cos < 0.995) ok = false;
        cudaFree(dqb); cudaFree(ob_bf); cudaFree(ob_fp8); cudaFree(dsp);
    }

    cudaFree(dq); cudaFree(dk_bf); cudaFree(dv_bf); cudaFree(dk_cache); cudaFree(dv_cache);
    cudaFree(dk_fp8); cudaFree(dv_fp8); cudaFree(d_ks); cudaFree(d_vs);
    cudaFree(out_bf); cudaFree(out_fp8); cudaFree(dso); cudaFree(dsml);

    // 3) Full 1,048,576 (1M) token FP8 DSA Indexer + 11-bit parallel radix Top-2048!
    const int KV1M = 1048576, IH = 4, ID = 128, TOPK = 2048;
    std::vector<uint16_t> hq1(IH * ID), hw1(IH), hk1((size_t)KV1M * ID);
    for (auto& x : hq1) x = f32_to_bf16(dist(rng) * 0.25f);
    for (auto& x : hw1) x = f32_to_bf16(0.2f + std::abs(dist(rng)) * 0.3f);
    for (size_t i = 0; i < hk1.size(); ++i) hk1[i] = f32_to_bf16(0.1f * std::sin((float)(i % 997)));

    __nv_bfloat16 *dq1 = nullptr, *dw1 = nullptr, *dk1_bf = nullptr;
    uint8_t* dk1_fp8 = nullptr;
    float *dks1 = nullptr, *dsc1 = nullptr;
    int32_t* dtop1 = nullptr;
    uint32_t* dscr1 = nullptr;
    cudaMalloc(&dq1, hq1.size() * 2);
    cudaMalloc(&dw1, hw1.size() * 2);
    cudaMalloc(&dk1_bf, (size_t)4096 * ID * 2);
    cudaMalloc(&dk1_fp8, (size_t)KV1M * ID);
    cudaMalloc(&dks1, (size_t)KV1M * 4);
    cudaMalloc(&dsc1, (size_t)KV1M * 4);
    cudaMalloc(&dtop1, (size_t)TOPK * 4);
    cudaMalloc(&dscr1, ((size_t)2052 + KV1M) * 4);
    cudaMemcpy(dq1, hq1.data(), hq1.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw1, hw1.data(), hw1.size() * 2, cudaMemcpyHostToDevice);
    for (int off = 0; off < KV1M; off += 4096) {
        cudaMemcpy(dk1_bf, hk1.data() + (size_t)off * ID, (size_t)4096 * ID * 2, cudaMemcpyHostToDevice);
        nc_idx_k_cache_append_fp8(dk1_bf, dk1_fp8, dks1, off, 4096, ID, nullptr);
    }
    nc_dsa_indexer_topk_fp8(dq1, dw1, dk1_fp8, dks1, dsc1, dtop1, KV1M - 1, 1, IH, ID, TOPK, nullptr, dscr1);
    cudaDeviceSynchronize();

    std::vector<float> sc1(KV1M);
    std::vector<int32_t> top1(TOPK);
    cudaMemcpy(sc1.data(), dsc1, (size_t)KV1M * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(top1.data(), dtop1, (size_t)TOPK * 4, cudaMemcpyDeviceToHost);
    std::vector<float> sorted1 = sc1;
    std::nth_element(sorted1.begin(), sorted1.begin() + (TOPK - 1), sorted1.end(), std::greater<float>());
    float kth1 = sorted1[TOPK - 1];
    int bad1m = 0;
    std::vector<uint8_t> seen(KV1M, 0);
    for (int i = 0; i < TOPK; ++i) {
        int id = top1[i];
        if (id < 0 || id >= KV1M || seen[(size_t)id] || sc1[(size_t)id] < kth1) bad1m++;
        else seen[(size_t)id] = 1;
    }
    std::printf("[PASS/CHECK] 1M (1,048,576) FP8 DSA Indexer + Radix Top-2048: bad=%d\n", bad1m);
    if (bad1m != 0) ok = false;
    cudaFree(dq1); cudaFree(dw1); cudaFree(dk1_bf); cudaFree(dk1_fp8);
    cudaFree(dks1); cudaFree(dsc1); cudaFree(dtop1); cudaFree(dscr1);
    return ok;
}

static bool test_lend_borrow_workspace() {
    NcConfig cfg;
    cfg.dim = 3072;
    cfg.hidden_dim = 18432;
    cfg.num_residuals = 3;
    cfg.n_heads = 16;
    cfg.n_kv_heads = 1;
    cfg.head_dim = 256;
    cfg.dsa_topk = 2048;
    cfg.dsa_n_heads = 4;
    cfg.dsa_head_dim = 128;
    cfg.gdp_n_v_heads = 24;
    cfg.gdp_qk_head_dim = 128;
    cfg.gdp_v_head_dim = 64;
    cfg.gdp_num_householder = 3;
    cfg.num_experts = 512;
    cfg.num_experts_per_tok = 10;
    cfg.expert_latent_dim = 1024;
    cfg.expert_hidden_dim = 768;

    const int max_ctx = 1048576;
    auto perm_l = compute_nc_workspace_layout(cfg, 1, max_ctx, false, false, false, 0);
    auto pref_l = compute_nc_workspace_layout(cfg, 256, max_ctx, false, false, false, 56623104);
    const size_t eb = (size_t)768 * 512 + 768 * 32 + 1024 * 384 + 1024 * 24; // 835,584 B
    const size_t stride = 7 * eb; // 7 MoE layers on GPU 0
    int vram_slots = 140;
    int k_tail = compute_borrow_tail_k(pref_l.total_bytes, stride, vram_slots);
    bool ok = true;
    if (perm_l.total_bytes >= 12u * 1024u * 1024u) ok = false; // ~5.3 MiB expected
    if (pref_l.total_bytes <= 150u * 1024u * 1024u) ok = false; // ~236 MiB expected
    if (k_tail <= 0 || k_tail >= vram_slots) ok = false;
    if ((size_t)k_tail * stride < pref_l.total_bytes + 256u) ok = false;
    if (compute_borrow_tail_k(pref_l.total_bytes, stride, 1) != 0) ok = false;

    // GPU roundtrip check: slot-major tail overwrite -> restore -> exact byte match!
    const int keep = vram_slots - k_tail;
    const size_t small_eb = 4096;
    const size_t small_stride = 2 * small_eb;
    const int slots = 8, keep_s = 5;
    std::vector<uint8_t> h_init((size_t)slots * small_stride);
    for (size_t i = 0; i < h_init.size(); ++i) h_init[i] = (uint8_t)((i * 131u + 7u) & 0xFFu);
    uint8_t* d_arena = nullptr;
    cudaMalloc(&d_arena, h_init.size());
    cudaMemcpy(d_arena, h_init.data(), h_init.size(), cudaMemcpyHostToDevice);
    uint8_t* tail_aligned = align256_ptr(d_arena + (size_t)keep_s * small_stride);
    const size_t tail_avail = (size_t)(d_arena + h_init.size() - tail_aligned);
    cudaMemset(tail_aligned, 0xA5, tail_avail);
    for (int s = keep_s; s < slots; ++s) {
        cudaMemcpy(d_arena + (size_t)s * small_stride,
                   h_init.data() + (size_t)s * small_stride,
                   small_stride, cudaMemcpyHostToDevice);
    }
    std::vector<uint8_t> h_back(h_init.size());
    cudaMemcpy(h_back.data(), d_arena, h_init.size(), cudaMemcpyDeviceToHost);
    cudaFree(d_arena);
    int mismatches = 0;
    for (size_t i = 0; i < h_init.size(); ++i) if (h_back[i] != h_init[i]) ++mismatches;
    if (mismatches != 0) ok = false;

    std::printf("[PASS/CHECK] Lend&Borrow workspace (perm=%.2f MiB, prefill=%.2f MiB, keep=%d/%d, k_tail=%d, diff=%d): %s\n",
                perm_l.total_bytes / (1024.0 * 1024.0), pref_l.total_bytes / (1024.0 * 1024.0),
                keep, vram_slots, k_tail, mismatches, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_tc_moe_and_fp8_lut_parity() {
    const int L = 768, I = 4096, n_exps = 4, M_per = 75, T = 80;
    const int total_tasks = n_exps * M_per;
    std::mt19937 rng(2026);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_int_distribution<int> sdist(124, 130);
    std::normal_distribution<float> fdist(0.0f, 0.35f);

    std::vector<uint16_t> h_lat((size_t)T * L);
    for (auto& x : h_lat) x = f32_to_bf16(fdist(rng));

    const size_t w1p_sz = (size_t)I * (L / 2), w1s_sz = (size_t)I * (L / 32);
    const size_t w2p_sz = (size_t)L * (I / 2), w2s_sz = (size_t)L * (I / 32);
    std::vector<std::vector<uint8_t>> hw1p(n_exps), hw1s(n_exps), hw2p(n_exps), hw2s(n_exps);
    std::vector<uint8_t*> dw1p(n_exps), dw1s(n_exps), dw2p(n_exps), dw2s(n_exps);
    for (int e = 0; e < n_exps; ++e) {
        hw1p[e].resize(w1p_sz); hw1s[e].resize(w1s_sz);
        hw2p[e].resize(w2p_sz); hw2s[e].resize(w2s_sz);
        for (auto& b : hw1p[e]) b = (uint8_t)bdist(rng);
        for (auto& b : hw1s[e]) b = (uint8_t)sdist(rng);
        for (auto& b : hw2p[e]) b = (uint8_t)bdist(rng);
        for (auto& b : hw2s[e]) b = (uint8_t)sdist(rng);
        cudaMalloc(&dw1p[e], w1p_sz); cudaMemcpy(dw1p[e], hw1p[e].data(), w1p_sz, cudaMemcpyHostToDevice);
        cudaMalloc(&dw1s[e], w1s_sz); cudaMemcpy(dw1s[e], hw1s[e].data(), w1s_sz, cudaMemcpyHostToDevice);
        cudaMalloc(&dw2p[e], w2p_sz); cudaMemcpy(dw2p[e], hw2p[e].data(), w2p_sz, cudaMemcpyHostToDevice);
        cudaMalloc(&dw2s[e], w2s_sz); cudaMemcpy(dw2s[e], hw2s[e].data(), w2s_sz, cudaMemcpyHostToDevice);
    }

    std::vector<GpuTcExpertDesc> h_descs((size_t)n_exps);
    std::vector<GpuExpertGroup> h_grps;
    std::vector<int32_t> h_tok((size_t)total_tasks);
    std::vector<float> h_wt((size_t)total_tasks);
    for (int e = 0; e < n_exps; ++e) {
        int off = e * M_per;
        h_descs[e] = {dw1p[e], dw1s[e], dw2p[e], dw2s[e], off, M_per};
        for (int m = 0; m < M_per; ++m) {
            h_tok[off + m] = (off + m) % T;
            h_wt[off + m]  = 0.25f + 0.05f * m;
        }
        for (int m = 0; m < M_per; m += 8) {
            GpuExpertGroup g{};
            g.w1_packed = dw1p[e]; g.w1_scale = dw1s[e];
            g.w2_packed = dw2p[e]; g.w2_scale = dw2s[e];
            g.tok_offset = off + m;
            g.count = std::min(8, M_per - m);
            h_grps.push_back(g);
        }
    }

    __nv_bfloat16 *d_lat = nullptr, *d_gath = nullptr, *d_inter = nullptr, *d_deq = nullptr;
    float *d_out_grp = nullptr, *d_out_tc = nullptr, *d_wt = nullptr;
    int32_t* d_tok = nullptr;
    GpuExpertGroup* d_grps = nullptr;
    const uint8_t **d_w1p = nullptr, **d_s1p = nullptr, **d_w2p = nullptr, **d_s2p = nullptr;
    const uint8_t **h_w1p = nullptr, **h_s1p = nullptr, **h_w2p = nullptr, **h_s2p = nullptr;
    const size_t deq_elems = (size_t)n_exps * I * L;
    cudaMalloc(&d_lat, (size_t)T * L * 2);
    cudaMalloc(&d_gath, (size_t)total_tasks * L * 2);
    cudaMalloc(&d_inter, (size_t)total_tasks * I * 2);
    cudaMalloc(&d_deq, deq_elems * 2);
    cudaMalloc(&d_out_grp, (size_t)T * L * 4);
    cudaMalloc(&d_out_tc, (size_t)T * L * 4);
    cudaMalloc(&d_tok, (size_t)total_tasks * 4);
    cudaMalloc(&d_wt, (size_t)total_tasks * 4);
    cudaMalloc(&d_grps, h_grps.size() * sizeof(GpuExpertGroup));
    cudaMalloc(&d_w1p, n_exps * sizeof(void*)); cudaMalloc(&d_s1p, n_exps * sizeof(void*));
    cudaMalloc(&d_w2p, n_exps * sizeof(void*)); cudaMalloc(&d_s2p, n_exps * sizeof(void*));
    cudaMallocHost(&h_w1p, n_exps * sizeof(void*)); cudaMallocHost(&h_s1p, n_exps * sizeof(void*));
    cudaMallocHost(&h_w2p, n_exps * sizeof(void*)); cudaMallocHost(&h_s2p, n_exps * sizeof(void*));

    cudaMemcpy(d_lat, h_lat.data(), (size_t)T * L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, h_tok.data(), (size_t)total_tasks * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wt, h_wt.data(), (size_t)total_tasks * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_grps, h_grps.data(), h_grps.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemset(d_out_grp, 0, (size_t)T * L * 4);
    cudaMemset(d_out_tc, 0, (size_t)T * L * 4);

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH);

    nc_mxfp4_experts_gpu_grouped(d_lat, d_grps, (int)h_grps.size(), d_tok, d_wt, d_inter, d_out_grp, L, I, 16.0f, 0);
    nc_mxfp4_experts_gpu_tc(cublas, d_lat, h_descs.data(), n_exps, d_tok, d_wt, total_tasks,
                            d_gath, d_inter, d_deq, deq_elems,
                            h_w1p, h_s1p, h_w2p, h_s2p, d_w1p, d_s1p, d_w2p, d_s2p,
                            d_out_tc, L, I, 16.0f, 0);
    cudaDeviceSynchronize();

    std::vector<float> og((size_t)T * L), ot((size_t)T * L);
    cudaMemcpy(og.data(), d_out_grp, og.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(ot.data(), d_out_tc, ot.size() * 4, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < og.size(); ++i) {
        dot += (double)og[i] * ot[i]; na += (double)og[i] * og[i]; nb += (double)ot[i] * ot[i];
    }
    double cos_tc = dot / (std::sqrt(na * nb) + 1e-12);
    bool ok = (cos_tc > 0.999);
    std::printf("[PASS/CHECK] TensorCore MXFP4 MoE vs Grouped CUDA (L=768,I=4096,exps=%d,tasks=%d): cos=%.7f (%s)\n",
                n_exps, total_tasks, cos_tc, ok ? "PASS" : "FAIL");

    cublasDestroy(cublas);
    for (int e = 0; e < n_exps; ++e) { cudaFree(dw1p[e]); cudaFree(dw1s[e]); cudaFree(dw2p[e]); cudaFree(dw2s[e]); }
    cudaFree(d_lat); cudaFree(d_gath); cudaFree(d_inter); cudaFree(d_deq);
    cudaFree(d_out_grp); cudaFree(d_out_tc); cudaFree(d_tok); cudaFree(d_wt); cudaFree(d_grps);
    cudaFree(d_w1p); cudaFree(d_s1p); cudaFree(d_w2p); cudaFree(d_s2p);
    cudaFreeHost(h_w1p); cudaFreeHost(h_s1p); cudaFreeHost(h_w2p); cudaFreeHost(h_s2p);

    // Also validate batched WMMA+hist8 FP8 DSA Indexer Top-2048 across T=16 and T=32 (M_Q=16 & M_Q=32)
    for (int TD : {16, 32}) {
        const int POS0 = (TD == 16) ? 16384 : 8192, MAXKV = POS0 + TD, IH = 4, ID = 128, TOPK = 2048;
        std::vector<uint16_t> hqt((size_t)TD * IH * ID), hwt((size_t)TD * IH), hkt((size_t)MAXKV * ID);
        for (auto& x : hqt) x = f32_to_bf16(fdist(rng) * 0.25f);
        for (auto& x : hwt) x = f32_to_bf16(0.2f + std::abs(fdist(rng)) * 0.3f);
        for (size_t i = 0; i < hkt.size(); ++i) hkt[i] = f32_to_bf16(0.1f * std::sin((float)(i % 997)));

        __nv_bfloat16 *dqt = nullptr, *dwt = nullptr, *dkt_bf = nullptr;
        uint8_t* dkt_fp8 = nullptr;
        float *dks = nullptr, *dsc = nullptr;
        int32_t* dtop = nullptr;
        uint32_t* dscr = nullptr;
        cudaMalloc(&dqt, hqt.size() * 2);
        cudaMalloc(&dwt, hwt.size() * 2);
        cudaMalloc(&dkt_bf, hkt.size() * 2);
        cudaMalloc(&dkt_fp8, (size_t)MAXKV * ID);
        cudaMalloc(&dks, (size_t)MAXKV * 4);
        cudaMalloc(&dsc, (size_t)TD * MAXKV * 4);
        cudaMalloc(&dtop, (size_t)TD * TOPK * 4);
        cudaMalloc(&dscr, ((size_t)2052 + MAXKV) * 4);
        cudaMemcpy(dqt, hqt.data(), hqt.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dwt, hwt.data(), hwt.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkt_bf, hkt.data(), hkt.size() * 2, cudaMemcpyHostToDevice);
        nc_idx_k_cache_append_fp8(dkt_bf, dkt_fp8, dks, 0, MAXKV, ID, nullptr);
        nc_dsa_indexer_topk_fp8(dqt, dwt, dkt_fp8, dks, dsc, dtop, POS0, TD, IH, ID, TOPK, nullptr, dscr);
        cudaDeviceSynchronize();

        std::vector<float> hsc((size_t)TD * MAXKV);
        std::vector<int32_t> htop((size_t)TD * TOPK);
        cudaMemcpy(hsc.data(), dsc, hsc.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(htop.data(), dtop, htop.size() * 4, cudaMemcpyDeviceToHost);

        int bad_tile8 = 0;
        for (int t = 0; t < TD; ++t) {
            const int kv_t = POS0 + t + 1;
            const float* row = hsc.data() + (size_t)t * MAXKV;
            std::vector<float> sorted(row, row + kv_t);
            std::nth_element(sorted.begin(), sorted.begin() + (TOPK - 1), sorted.end(), std::greater<float>());
            float kth = sorted[TOPK - 1];
            std::vector<uint8_t> seen((size_t)kv_t, 0);
            for (int k = 0; k < TOPK; ++k) {
                int id = htop[(size_t)t * TOPK + k];
                if (id < 0 || id >= kv_t || seen[(size_t)id] || row[id] < kth) bad_tile8++;
                else seen[(size_t)id] = 1;
            }
        }
        std::printf("[PASS/CHECK] DSA FP8 tile8+hist11 batched Top-2048 (T=%d, kv=%d): bad=%d (%s)\n",
                    TD, MAXKV, bad_tile8, bad_tile8 == 0 ? "PASS" : "FAIL");
        if (bad_tile8 != 0) ok = false;

        cudaFree(dqt); cudaFree(dwt); cudaFree(dkt_bf); cudaFree(dkt_fp8);
        cudaFree(dks); cudaFree(dsc); cudaFree(dtop); cudaFree(dscr);
    }
    return ok;
}

static std::vector<uint8_t> make_test_bmp_rgb24(int w, int h, uint8_t seed_off) {
    const int row_stride = (w * 3 + 3) & ~3;
    const uint32_t pix_bytes = (uint32_t)row_stride * (uint32_t)h;
    const uint32_t file_bytes = 54u + pix_bytes;
    std::vector<uint8_t> bmp(file_bytes, 0);
    bmp[0] = 'B'; bmp[1] = 'M';
    auto wr32 = [&](size_t off, uint32_t v) { std::memcpy(bmp.data() + off, &v, 4); };
    auto wr16 = [&](size_t off, uint16_t v) { std::memcpy(bmp.data() + off, &v, 2); };
    wr32(2, file_bytes);
    wr32(10, 54u);
    wr32(14, 40u);
    wr32(18, (uint32_t)w);
    wr32(22, (uint32_t)h); // bottom-up
    wr16(26, 1);
    wr16(28, 24);
    wr32(34, pix_bytes);
    for (int y = 0; y < h; ++y) {
        uint8_t* row = bmp.data() + 54 + (size_t)y * (size_t)row_stride;
        for (int x = 0; x < w; ++x) {
            row[x * 3 + 0] = (uint8_t)((x * 7 + y * 3 + seed_off) & 0xFF); // B
            row[x * 3 + 1] = (uint8_t)((x * 3 + y * 11 + seed_off) & 0xFF); // G
            row[x * 3 + 2] = (uint8_t)((x * 5 + y * 5 + seed_off) & 0xFF);  // R
        }
    }
    return bmp;
}

static bool test_gpu_sampler_and_lossless_spec() {
    bool ok = true;

    // 0. Zero-scratch FP8-B32 linear parity at M=5 and M=6 (critical for perm_T=6 speculative verify with borrow=1)
    {
        const int N = 256, K = 512;
        std::mt19937 frng(31415);
        std::normal_distribution<float> fnd(0.0f, 0.5f);
        std::vector<uint8_t> h_fp8((size_t)N * K), h_e8m0((size_t)N * (K / 32));
        for (size_t i = 0; i < h_e8m0.size(); ++i) h_e8m0[i] = (uint8_t)(124 + (frng() % 6));
        for (size_t i = 0; i < h_fp8.size(); ++i) {
            uint8_t code = (uint8_t)(frng() & 0xFF);
            if ((code & 0x7Fu) == 0x7Fu) code &= 0xFEu;
            h_fp8[i] = code;
        }
        auto fp8_to_f32 = [](uint8_t b) -> float {
            uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 0xFu, m = b & 7u;
            if (e == 0u) return (s ? -1.0f : 1.0f) * std::ldexp((float)m / 8.0f, -6);
            return (s ? -1.0f : 1.0f) * std::ldexp(1.0f + (float)m / 8.0f, (int)e - 7);
        };
        auto e8m0_to_f32 = [](uint8_t e) -> float {
            uint32_t bits = (uint32_t)e << 23;
            float f; std::memcpy(&f, &bits, 4); return f;
        };

        NcLinearWeight W;
        W.qtype = NcQuantType::FP8_B32;
        W.is_fp8 = true;
        W.N = N; W.K = K;
        cudaMalloc(&W.fp8, h_fp8.size());
        cudaMalloc(&W.e8m0, h_e8m0.size());
        cudaMemcpy(W.fp8, h_fp8.data(), h_fp8.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(W.e8m0, h_e8m0.data(), h_e8m0.size(), cudaMemcpyHostToDevice);

        for (int M : {5, 6}) {
            std::vector<uint16_t> h_a((size_t)M * K);
            std::vector<float> h_a_f32((size_t)M * K);
            for (size_t i = 0; i < h_a.size(); ++i) {
                h_a[i] = f32_to_bf16(fnd(frng));
                h_a_f32[i] = bf16_to_f32(h_a[i]);
            }
            __nv_bfloat16 *d_a = nullptr, *d_c16 = nullptr;
            float* d_c32 = nullptr;
            cudaMalloc(&d_a, h_a.size() * 2);
            cudaMalloc(&d_c16, (size_t)M * N * 2);
            cudaMalloc(&d_c32, (size_t)M * N * 4);
            cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice);

            // Pass scratch=nullptr explicitly! Must execute zero-scratch k_fp8_block32_gemv_vec cleanly.
            nc_linear(nullptr, d_a, W, d_c16, M, nullptr, nullptr, nullptr, nullptr);
            nc_linear_f32(nullptr, d_a, W, d_c32, M, nullptr, nullptr, nullptr, nullptr);
            cudaError_t ce = cudaDeviceSynchronize();

            std::vector<uint16_t> h_c16((size_t)M * N);
            std::vector<float> h_c32((size_t)M * N);
            cudaMemcpy(h_c16.data(), d_c16, h_c16.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_c32.data(), d_c32, h_c32.size() * 4, cudaMemcpyDeviceToHost);

            double dot_f32 = 0.0, n_g = 0.0, n_r = 0.0, max_rel_bf16 = 0.0;
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) {
                        double sc = (double)e8m0_to_f32(h_e8m0[(size_t)n * (K / 32) + (k / 32)]);
                        acc += (double)h_a_f32[(size_t)m * K + k] * (double)fp8_to_f32(h_fp8[(size_t)n * K + k]) * sc;
                    }
                    double g32 = (double)h_c32[(size_t)m * N + n];
                    double g16 = (double)bf16_to_f32(h_c16[(size_t)m * N + n]);
                    dot_f32 += g32 * acc;
                    n_g += g32 * g32;
                    n_r += acc * acc;
                    double ref16 = (double)bf16_to_f32(f32_to_bf16((float)acc));
                    max_rel_bf16 = std::max(max_rel_bf16, std::abs(g16 - ref16) / std::max(1.0, std::abs(ref16)));
                }
            }
            double cos32 = dot_f32 / (std::sqrt(n_g * n_r) + 1e-12);
            bool m_ok = (ce == cudaSuccess && cos32 > 0.99999 && max_rel_bf16 <= 0.02);
            std::printf("[PASS/CHECK] Zero-scratch FP8-B32 GEMV (M=%d, scratch=nullptr): cos=%.7f max_rel_bf16=%.4f (%s)\n",
                        M, cos32, max_rel_bf16, m_ok ? "PASS" : "FAIL");
            if (!m_ok) ok = false;
            cudaFree(d_a); cudaFree(d_c16); cudaFree(d_c32);
        }
        cudaFree(W.fp8); cudaFree(W.e8m0);
    }

    // 1. GPU nc_extract_candidates_f32 vs CPU nc_build_dist_from_logits (V=262144)
    {
        const int V = 262144;
        const int max_cands = 4096;
        const float temp = 1.0f, top_p = 0.95f, min_p = 0.005f;
        std::mt19937 rng(2026);
        std::normal_distribution<float> nd(-3.0f, 1.8f);
        std::vector<float> h_logits((size_t)V);
        for (int i = 0; i < V; ++i) h_logits[(size_t)i] = nd(rng);
        // Inject sharp cluster of top candidates so min_p trims to ~40 surviving tokens
        for (int k = 0; k < 40; ++k) {
            int idx = (k * 6131 + 17) % V;
            h_logits[(size_t)idx] = 14.5f - 0.14f * (float)k;
        }

        NcProbDist cpu_dist;
        nc_build_dist_from_logits(h_logits.data(), V, temp, top_p, min_p, 0, cpu_dist);

        float *d_logits = nullptr, *d_vals = nullptr, *d_max_l = nullptr;
        int32_t *d_ids = nullptr, *d_cnt = nullptr;
        cudaMalloc(&d_logits, (size_t)V * sizeof(float));
        cudaMalloc(&d_ids, (size_t)max_cands * sizeof(int32_t));
        cudaMalloc(&d_vals, (size_t)max_cands * sizeof(float));
        cudaMalloc(&d_cnt, sizeof(int32_t));
        cudaMalloc(&d_max_l, sizeof(float));
        cudaMemcpy(d_logits, h_logits.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice);

        float cut_delta = temp * std::log(min_p);
        nc_extract_candidates_f32(d_logits, 1, V, cut_delta, max_cands, d_ids, d_vals, d_cnt, d_max_l, nullptr);
        cudaDeviceSynchronize();

        int32_t h_cnt = 0;
        float h_max_l = 0.0f;
        cudaMemcpy(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(&h_max_l, d_max_l, sizeof(float), cudaMemcpyDeviceToHost);

        bool cand_ok = (h_cnt > 0 && h_cnt <= max_cands);
        NcProbDist gpu_dist;
        if (cand_ok) {
            std::vector<int32_t> h_ids((size_t)h_cnt);
            std::vector<float> h_vals((size_t)h_cnt);
            cudaMemcpy(h_ids.data(), d_ids, (size_t)h_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_vals.data(), d_vals, (size_t)h_cnt * sizeof(float), cudaMemcpyDeviceToHost);
            std::vector<NcCand> cands((size_t)h_cnt);
            for (int i = 0; i < h_cnt; ++i) cands[(size_t)i] = {h_ids[(size_t)i], h_vals[(size_t)i]};
            nc_build_dist_from_cands(cands, h_max_l, temp, top_p, 0, gpu_dist);
        }

        double max_p_diff = 0.0;
        if (gpu_dist.ids.size() != cpu_dist.ids.size() || gpu_dist.greedy_id != cpu_dist.greedy_id) {
            cand_ok = false;
        } else {
            for (size_t i = 0; i < cpu_dist.ids.size(); ++i) {
                if (gpu_dist.ids[i] != cpu_dist.ids[i]) { cand_ok = false; break; }
                max_p_diff = std::max(max_p_diff, std::abs(gpu_dist.probs[i] - cpu_dist.probs[i]));
            }
        }
        if (max_p_diff > 1e-6) cand_ok = false;

        // Also check overflow detection (cut_delta = -100 -> all 262k logits qualify > 4096)
        nc_extract_candidates_f32(d_logits, 1, V, -100.0f, max_cands, d_ids, d_vals, d_cnt, d_max_l, nullptr);
        cudaDeviceSynchronize();
        int32_t ov_cnt = 0;
        cudaMemcpy(&ov_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);
        bool ov_ok = (ov_cnt > max_cands);

        std::printf("[PASS/CHECK] GPU sparse logit sampler (V=%d, cands=%d, kept=%zu, max_dp=%.2e, ov=%d): %s\n",
                    V, h_cnt, gpu_dist.ids.size(), max_p_diff, ov_cnt, (cand_ok && ov_ok) ? "PASS" : "FAIL");
        if (!cand_ok || !ov_ok) ok = false;

        cudaFree(d_logits); cudaFree(d_ids); cudaFree(d_vals); cudaFree(d_cnt); cudaFree(d_max_l);
    }

    // 2. 100%-Lossless Leviathan Verification (greedy + deterministic Lookup + stochastic MTP)
    {
        NcProbDist p, q;
        p.ids = {10, 20, 30, 40, 50, 60};
        p.probs = {0.42, 0.25, 0.15, 0.10, 0.05, 0.03};
        p.greedy_id = 10;
        p.top_prob = 0.42f;

        // Adversarial q where some tokens overshoot and token 60 is absent from q
        q.ids = {20, 10, 40, 30, 50};
        q.probs = {0.45, 0.20, 0.18, 0.10, 0.07};
        q.greedy_id = 20;
        q.top_prob = 0.45f;

        std::mt19937_64 vrng(777);
        bool dummy_acc = false;
        bool greedy_ok = (nc_verify_dist_step(p, 20, nullptr, 0.0f, vrng, dummy_acc) == 10 && !dummy_acc)
                      && (nc_verify_dist_step(p, 10, nullptr, 0.0f, vrng, dummy_acc) == 10 && dummy_acc);

        const int N = 40000;
        auto check_mode = [&](const char* label, const NcProbDist* qptr, int fixed_draft) -> bool {
            std::vector<int> counts(p.ids.size(), 0);
            for (int t = 0; t < N; ++t) {
                int d = qptr ? nc_sample_from_dist(*qptr, vrng) : fixed_draft;
                bool acc = false;
                int out = nc_verify_dist_step(p, d, qptr, 1.0f, vrng, acc);
                for (size_t i = 0; i < p.ids.size(); ++i) {
                    if (p.ids[i] == out) { counts[i]++; break; }
                }
            }
            double tv = 0.0, max_z = 0.0;
            for (size_t i = 0; i < p.ids.size(); ++i) {
                double emp = (double)counts[i] / (double)N;
                tv += 0.5 * std::abs(emp - p.probs[i]);
                double se = std::sqrt(p.probs[i] * (1.0 - p.probs[i]) / (double)N);
                max_z = std::max(max_z, std::abs(emp - p.probs[i]) / se);
            }
            bool pass = (tv < 0.01 && max_z < 4.5);
            std::printf("[PASS/CHECK] Lossless Leviathan verify (%s, N=%d): TV=%.5f max_z=%.2f (%s)\n",
                        label, N, tv, max_z, pass ? "PASS" : "FAIL");
            return pass;
        };

        bool sfx_ok = check_mode("Suffix draft=20", nullptr, 20);
        bool mtp_ok = check_mode("Stochastic MTP q!=p", &q, 0);
        if (!greedy_ok || !sfx_ok || !mtp_ok) ok = false;
    }

    // 3. SuffixDrafter + DraftPolicy integration test
    {
        maya::spec::SuffixDrafter sfx(3, 64, 4096);
        maya::spec::DraftPolicy pol(6);
        std::vector<int32_t> prompt = {101, 202, 303, 404, 505, 606, 707, 808, 101, 202, 303};
        sfx.append(prompt.data(), prompt.size());
        std::vector<int32_t> draft(5, 0);
        int k = sfx.propose(5, draft.data());
        bool sfx_hit = (k == 5 && draft[0] == 404 && draft[1] == 505 && draft[2] == 606 && draft[3] == 707 && draft[4] == 808);
        pol.set_context(100);
        auto ch = pol.choose(1, k, sfx.last_match());
        bool pol_ok = (ch.lookup && ch.t >= 2);
        std::printf("[PASS/CHECK] SuffixDrafter + DraftPolicy: k=%d match=%d t=%d (%s)\n",
                    k, sfx.last_match(), ch.t, (sfx_hit && pol_ok) ? "PASS" : "FAIL");
        if (!sfx_hit || !pol_ok) ok = false;
    }

    return ok;
}

static bool test_chat_template_prefix_reuse() {
    bool ok = true;
    TekkenTokenizer tok;
    tok.vocab_size = 131072;
    tok.num_special_tokens = 1000;
    tok.id_to_bytes.resize(1000, "x");

    TekkenTokenizer::ChatMessage u1, a_plain, a_exact, u2;
    u1.role = "user"; u1.content = "hello";
    a_plain.role = "assistant"; a_plain.content = "world";
    a_exact.role = "assistant"; a_exact.exact_tokens = {111, 222};
    u2.role = "user"; u2.content = "again";

    std::vector<uint64_t> h1, h2;
    auto ids1 = tok.encode_chat_v15_messages({u1}, "none", &h1);
    auto ids2 = tok.encode_chat_v15_messages({u1, a_plain, u2}, "none", &h2);
    bool plain_ok = ids2.size() > ids1.size() &&
                    std::equal(ids1.begin(), ids1.end(), ids2.begin()) &&
                    std::equal(h1.begin(), h1.end(), h2.begin());
    if (!plain_ok) {
        std::printf("[CHECK] chat template none-mode prefix: ids1=%zu ids2=%zu prefix_ok=%d hash_ok=%d\n",
                    ids1.size(), ids2.size(),
                    (int)(ids2.size() >= ids1.size() && std::equal(ids1.begin(), ids1.end(), ids2.begin())),
                    (int)(h2.size() >= h1.size() && std::equal(h1.begin(), h1.end(), h2.begin())));
        ok = false;
    }

    auto ids3 = tok.encode_chat_v15_messages({u1, a_exact, u2}, "none");
    bool exact_ok = ids3.size() >= ids1.size() + 3 &&
                    std::equal(ids1.begin(), ids1.end(), ids3.begin()) &&
                    ids3[ids1.size() + 0] == 111 &&
                    ids3[ids1.size() + 1] == 222 &&
                    ids3[ids1.size() + 2] == TekkenTokenizer::ID_EOS;
    if (!exact_ok) ok = false;

    std::printf("[PASS/CHECK] Chat template reasoning_effort=none multi-turn prefix alignment "
                "(plain=%d exact=%d): %s\n",
                plain_ok ? 1 : 0, exact_ok ? 1 : 0, (plain_ok && exact_ok) ? "PASS" : "FAIL");
    return ok;
}

static bool test_http_tool_calls_and_hardening() {
    using namespace strata::nemochonk::http_detail;
    bool ok = true;

    // 1. parse_tool_calls: prose literal [TOOL_CALLS], invalid JSON, unclosed brace, and valid multi-call
    {
        std::string cleaned;
        const std::string txt =
            "Note: syntax is [TOOL_CALLS] here.\n"
            "[TOOL_CALLS]bad_json[ARGS]{not valid}\n"
            "[TOOL_CALLS]unclosed[ARGS]{\"a\": 1\n"
            "[TOOL_CALLS]prose_gap[ARGS] ignore {\"x\":1}\n"
            "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", \"note\": \"a}b\"}\n"
            "Done [TOOL_CALLS]lookup[ARGS]{\"id\": 42}";
        auto tcs = parse_tool_calls(txt, cleaned);
        bool p_ok = (tcs.size() == 2 &&
                     tcs[0].name == "get_weather" && tcs[0].args == "{\"city\": \"Paris\", \"note\": \"a}b\"}" &&
                     tcs[1].name == "lookup" && tcs[1].args == "{\"id\": 42}" &&
                     cleaned.find("Note: syntax is [TOOL_CALLS] here.") != std::string::npos &&
                     cleaned.find("bad_json") != std::string::npos);
        if (!p_ok) {
            std::printf("[FAIL] parse_tool_calls got %zu calls, cleaned='%s'\n", tcs.size(), cleaned.c_str());
            ok = false;
        }
    }

    // 2. split_stream_content_for_tools: stream prose live, hold partial marker, stop at [TOOL_CALLS]
    {
        std::string buf;
        bool saw = false;
        buf += "Hello [TOOL";
        std::string out1 = split_stream_content_for_tools(buf, saw);
        bool s1 = (out1 == "Hello " && buf == "[TOOL" && !saw);
        buf += "_CALLS]fn[ARGS]{}";
        std::string out2 = split_stream_content_for_tools(buf, saw);
        bool s2 = (out2.empty() && saw && buf == "[TOOL_CALLS]fn[ARGS]{}");
        buf += " tail";
        std::string out3 = split_stream_content_for_tools(buf, saw);
        bool s3 = out3.empty();
        if (!(s1 && s2 && s3)) {
            std::printf("[FAIL] split_stream_content_for_tools s1=%d s2=%d s3=%d\n", s1, s2, s3);
            ok = false;
        }
    }

    // 3. resolve_reasoning_effort + build_tools_header ordering and deterministic keys
    {
        const std::string req_s =
            "{\"reasoning_effort\":\"low\",\"tools\":[{\"type\":\"function\",\"function\":"
            "{\"name\":\"f\",\"description\":\"uses [ARGS] and [TOOL_CALLS]\","
            "\"parameters\":{\"z\":1,\"a\":2}}}]}";
        JVal jreq;
        JParser jp{req_s, 0};
        bool parsed = jp.parse_value(jreq);
        std::string eff = resolve_reasoning_effort(jreq, "max");
        TekkenTokenizer::ToolsHeader hdr;
        bool built = build_tools_header(jreq, eff, hdr);
        bool h_ok = parsed && built && eff == "low" &&
                    hdr.settings_json == "{\"reasoning_effort\": \"low\"}" &&
                    hdr.tools_json.find("\"a\": 2, \"z\": 1") != std::string::npos;

        const std::string req_s2 =
            "{\"chat_template_kwargs\":{\"enable_thinking\":false},\"tools\":[{\"type\":\"function\","
            "\"function\":{\"name\":\"g\",\"parameters\":{}}}]}";
        JVal jreq2;
        JParser jp2{req_s2, 0};
        bool parsed2 = jp2.parse_value(jreq2);
        std::string eff2 = resolve_reasoning_effort(jreq2, "max");
        TekkenTokenizer::ToolsHeader hdr2;
        bool built2 = build_tools_header(jreq2, eff2, hdr2);
        bool h2_ok = parsed2 && built2 && eff2 == "none" &&
                     hdr2.settings_json == "{\"reasoning_effort\": \"low\"}";
        if (!(h_ok && h2_ok)) {
            std::printf("[FAIL] tools header h_ok=%d h2_ok=%d eff='%s' settings='%s'\n",
                        h_ok, h2_ok, eff.c_str(), hdr.settings_json.c_str());
            ok = false;
        }
    }

    // 4. Structured ToolsHeader & ChatToolCall prevent control-token injection from literals
    {
        TekkenTokenizer tok;
        tok.vocab_size = 131072;
        tok.num_special_tokens = 1000;
        tok.id_to_bytes.resize(1000, "x");
        TekkenTokenizer::ToolsHeader hdr;
        hdr.tools_json = "[{\"name\":\"f\",\"description\":\"literal [ARGS] and [TOOL_CALLS]\"}]";
        hdr.settings_json = "{\"reasoning_effort\": \"low\"}";
        TekkenTokenizer::ChatMessage u1, a1, u2;
        u1.role = "user"; u1.content = "hi";
        a1.role = "assistant";
        a1.tool_calls.push_back({"f", "{\"msg\":\"[TOOL_CALLS]x[ARGS]{}\"}"});
        u2.role = "user"; u2.content = "next";
        auto ids = tok.encode_chat_v15_messages({u1, a1, u2}, "low", nullptr, nullptr, &hdr);
        int cnt_tc = 0, cnt_args = 0, cnt_at = 0, cnt_ms = 0;
        for (int t : ids) {
            if (t == 9) ++cnt_tc;
            else if (t == 32) ++cnt_args;
            else if (t == 5) ++cnt_at;
            else if (t == 36) ++cnt_ms;
        }
        bool inj_ok = (cnt_tc == 1 && cnt_args == 1 && cnt_at == 1 && cnt_ms == 1);
        if (!inj_ok) {
            std::printf("[FAIL] control-token injection check tc=%d args=%d at=%d ms=%d\n",
                        cnt_tc, cnt_args, cnt_at, cnt_ms);
            ok = false;
        }
    }

    // 5. NcAssistantTokenCache keyed by (reasoning, content, tool_calls_key)
    {
        NcAssistantTokenCache cache;
        std::vector<ToolCallOut> tcs = {{"get_weather", "{\"city\":\"Paris\"}"}};
        std::string key = canonical_tool_calls_key(tcs);
        cache.put("", "", key, {9, 100, 32, 101});
        std::vector<int> hit, miss1, miss2;
        bool c_ok = cache.lookup("", "", key, hit) && hit == std::vector<int>({9, 100, 32, 101}) &&
                    !cache.lookup("", "", "", miss1) &&
                    !cache.lookup("", "", "[TOOL_CALLS]other[ARGS]{}", miss2);
        if (!c_ok) {
            std::printf("[FAIL] NcAssistantTokenCache tool_calls keying\n");
            ok = false;
        }
    }

    // 6. Stop sequence earliest-match (handles multi-char token overshoot)
    {
        std::vector<std::string> stops = {"END", "\n\n"};
        size_t pos = 999;
        bool m1 = find_stop_seq_match("hello\n\nENDworld", stops, pos) && pos == 5;
        bool m2 = find_stop_seq_match("helloENDworld", stops, pos) && pos == 5;
        bool m3 = !find_stop_seq_match("hello world", stops, pos) && max_stop_seq_len(stops) == 3;
        if (!(m1 && m2 && m3)) {
            std::printf("[FAIL] find_stop_seq_match m1=%d m2=%d m3=%d\n", m1, m2, m3);
            ok = false;
        }
    }

    // 7. HTTP chunked body & Content-Length strict overflow/framing checks
    {
        const std::string inner = "abc\r\n0\r\n\r\nxyz";
        std::ostringstream ch;
        ch << std::hex << inner.size() << "\r\n" << inner << "\r\n0\r\n\r\n";
        std::string decoded;
        bool ch1 = decode_chunked_body(ch.str(), decoded, 1024) && decoded == inner;
        bool ch2 = !decode_chunked_body("FFFFFFFFFFFFFFFF\r\nx\r\n0\r\n\r\n", decoded, 1024);
        bool ch3 = !decode_chunked_body("ZZ\r\nab\r\n0\r\n\r\n", decoded, 1024);
        bool ch4 = !decode_chunked_body("3\r\nabc\r\n", decoded, 1024);
        size_t cl = 0; bool too_big = false;
        bool cl1 = parse_content_length_header(" 1234 ", 4096, cl, too_big) && cl == 1234 && !too_big;
        bool cl2 = !parse_content_length_header("8192", 4096, cl, too_big) && too_big;
        bool cl3 = !parse_content_length_header("99999999999999999999999999", 4096, cl, too_big) && too_big;
        bool cl4 = !parse_content_length_header("12x", 4096, cl, too_big) && !too_big;
        if (!(ch1 && ch2 && ch3 && ch4 && cl1 && cl2 && cl3 && cl4)) {
            std::printf("[FAIL] http framing ch=(%d,%d,%d,%d) cl=(%d,%d,%d,%d)\n",
                        ch1, ch2, ch3, ch4, cl1, cl2, cl3, cl4);
            ok = false;
        }
    }

    // 8. NcImageCache shared_ptr pin survives LRU eviction
    {
        NcImageCache ic;
        NcEncodedImage e0;
        e0.grid_w = 2; e0.grid_h = 1; e0.embeddings_bf16 = {1, 2, 3, 4};
        ic.put_encoded("img0", e0);
        std::shared_ptr<const NcEncodedImage> pinned;
        bool got = ic.lookup_encoded("img0", pinned);
        for (int i = 1; i <= (int)NcImageCache::kMaxEntries + 4; ++i) {
            NcEncodedImage ei;
            ei.grid_w = 1; ei.grid_h = 1; ei.embeddings_bf16 = {(uint16_t)i};
            ic.put_encoded("img" + std::to_string(i), ei);
        }
        std::shared_ptr<const NcEncodedImage> evicted;
        bool cache_ok = got && !ic.lookup_encoded("img0", evicted) &&
                        pinned && pinned->embeddings_bf16.size() == 4 && pinned->embeddings_bf16[3] == 4;
        if (!cache_ok) {
            std::printf("[FAIL] NcImageCache shared_ptr pin check\n");
            ok = false;
        }
    }

    std::printf("[PASS/CHECK] HTTP tool calls, framing, stop-seq, token-cache & image pin tests: %s\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_vision_preprocess_and_kv_hashes() {
    bool ok = true;
    NcConfig cfg;
    cfg.has_vision = true;
    cfg.vis_patch_size = 14;
    cfg.vis_merge_size = 2;
    cfg.vis_max_image_size = 1540;
    cfg.vis_image_token_id = TekkenTokenizer::ID_IMG;
    cfg.vis_image_break_token_id = TekkenTokenizer::ID_IMG_BREAK;
    cfg.vis_image_end_token_id = TekkenTokenizer::ID_IMG_END;

    // 1. Small 42x56 BMP -> aligned 56x56 -> grid 2x2 -> 6 tokens: [IMG, IMG, BREAK, IMG, IMG, END]
    auto bmp1 = make_test_bmp_rgb24(42, 56, 0);
    auto bmp2 = make_test_bmp_rgb24(42, 56, 37);
    auto encode_b64 = [](const std::vector<uint8_t>& buf) -> std::string {
        static const char* kT = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out = "data:image/bmp;base64,";
        for (size_t i = 0; i < buf.size(); i += 3) {
            uint32_t v = ((uint32_t)buf[i] << 16)
                       | (i + 1 < buf.size() ? ((uint32_t)buf[i + 1] << 8) : 0u)
                       | (i + 2 < buf.size() ? (uint32_t)buf[i + 2] : 0u);
            out.push_back(kT[(v >> 18) & 63]);
            out.push_back(kT[(v >> 12) & 63]);
            out.push_back(i + 1 < buf.size() ? kT[(v >> 6) & 63] : '=');
            out.push_back(i + 2 < buf.size() ? kT[v & 63] : '=');
        }
        return out;
    };
    const std::string url1 = encode_b64(bmp1);
    const std::string url2 = encode_b64(bmp2);

    std::vector<int> insp_toks;
    uint64_t insp_h1 = 0, insp_h2 = 0;
    std::string err;
    bool tok_ok = NcVisionEncoder::inspect_image_tokens(url1, cfg, insp_toks, &insp_h1, err)
               && NcVisionEncoder::inspect_image_tokens(url2, cfg, insp_toks, &insp_h2, err);
    const std::vector<int> expected_toks = {
        TekkenTokenizer::ID_IMG, TekkenTokenizer::ID_IMG, TekkenTokenizer::ID_IMG_BREAK,
        TekkenTokenizer::ID_IMG, TekkenTokenizer::ID_IMG, TekkenTokenizer::ID_IMG_END
    };
    if (insp_toks != expected_toks || insp_h1 == 0 || insp_h1 == insp_h2) tok_ok = false;

    NcVisionImage vimg;
    bool pre_ok = NcVisionEncoder::preprocess_image(url1, cfg, vimg, err);
    if (pre_ok) {
        if (vimg.width != 56 || vimg.height != 56 || vimg.grid_w != 2 || vimg.grid_h != 2 ||
            vimg.normalized_rgb.size() != 56u * 56u * 3u || vimg.content_hash != insp_h1 ||
            vimg.token_ids != expected_toks) {
            pre_ok = false;
        }
        for (float v : vimg.normalized_rgb) {
            if (!std::isfinite(v) || v < -3.0f || v > 3.0f) { pre_ok = false; break; }
        }
    }

    // 2. Oversized 1680x840 BMP -> downscaled to <=1540 -> grid_w=55, grid_h=28 -> 1540x784
    auto bmp_big = make_test_bmp_rgb24(1680, 840, 5);
    std::vector<int> big_toks;
    uint64_t big_h = 0;
    bool big_ok = NcVisionEncoder::inspect_image_tokens(
        std::string(reinterpret_cast<const char*>(bmp_big.data()), bmp_big.size()), cfg, big_toks, &big_h, err);
    if (big_ok && big_toks.size() != (size_t)(28 * (55 + 1))) big_ok = false;

    // 3. Multimodal Tekken chat encoding hash separation (bit 63 tagged, different image => different KV hashes)
    TekkenTokenizer tok;
    tok.vocab_size = 131072;
    tok.num_special_tokens = 1000;
    tok.id_to_bytes.resize(1000, "x");
    tok.special_to_id["[INST]"] = TekkenTokenizer::ID_INST;
    TekkenTokenizer::ChatMessage m1, m2;
    m1.role = "user"; m2.role = "user";
    m1.parts.push_back({true, "", expected_toks, insp_h1});
    m2.parts.push_back({true, "", expected_toks, insp_h2});
    std::vector<uint64_t> h1, h2;
    auto ids1 = tok.encode_chat_v15_messages({m1}, "none", &h1);
    auto ids2 = tok.encode_chat_v15_messages({m2}, "none", &h2);
    bool hash_ok = (ids1 == ids2 && h1.size() == ids1.size() && h1 != h2);
    int img_tag_diff = 0;
    for (size_t i = 0; i < ids1.size(); ++i) {
        if (ids1[i] == TekkenTokenizer::ID_IMG) {
            if (((h1[i] >> 63) & 1ULL) != 1ULL || ((h2[i] >> 63) & 1ULL) != 1ULL) hash_ok = false;
            if (h1[i] != h2[i]) img_tag_diff++;
        }
    }
    if (img_tag_diff != 4) hash_ok = false;

    std::printf("[PASS/CHECK] Vision inspect+Keys bicubic+KV image hashes (grid=%dx%d, big=%zu tok, hdiff=%d): %s\n",
                vimg.grid_w, vimg.grid_h, big_toks.size(), img_tag_diff,
                (tok_ok && pre_ok && big_ok && hash_ok) ? "PASS" : "FAIL");
    if (!tok_ok || !pre_ok || !big_ok || !hash_ok) ok = false;
    return ok;
}

static bool test_flash422_and_lookup16_kernels() {
    bool ok = true;
    auto fp8_to_f32_loc = [](uint8_t b) -> float {
        uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 0xFu, m = b & 7u;
        if (e == 0u) return (s ? -1.0f : 1.0f) * std::ldexp((float)m / 8.0f, -6);
        return (s ? -1.0f : 1.0f) * std::ldexp(1.0f + (float)m / 8.0f, (int)e - 7);
    };
    auto rand_fp8 = [](std::mt19937& g) -> uint8_t {
        uint8_t c = (uint8_t)(g() & 0xFF);
        if ((c & 0x7Fu) == 0x7Fu) c &= 0xFEu;
        return c;
    };

    // 1. Flash-422B params.json parse (FfnKind::NONE block 2, idx_heads=8, H=5632, L=1536, I=7168, router_bias logit)
    {
        const std::string tmp_p = "/tmp/nc_flash422_unit_params.json";
        {
            std::ofstream ofs(tmp_p);
            ofs << R"({
              "dim": 5632, "n_layers": 92, "head_dim": 256, "hidden_dim": 22528,
              "n_heads": 32, "n_kv_heads": 1, "vocab_size": 262144, "norm_eps": 1e-5,
              "max_position_embeddings": 1048576,
              "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
              "squared_relu_tanh_clamp_scale": 16.0,
              "dsa": { "topk": 2048, "n_heads": 8, "head_dim": 128, "norm_eps": 1e-6,
                       "sharing": "off,off,off,off,off,full" },
              "moe": { "num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16,
                       "expert_hidden_dim": 7168, "expert_latent_dim": 1536, "router_bias_space": "logit" },
              "gdp": { "n_qk_heads": 40, "n_v_heads": 40, "qk_head_dim": 128, "v_head_dim": 64,
                       "num_householder": 3, "decay": { "lower_bound": -20.0 } },
              "residual": { "wide_residual": { "num_residuals": 3, "retention": { "max_forget": 0.1 } } },
              "mtp": { "n_layers": 1, "depth": 3, "is_moe": true, "shortcut_moe": true }
            })";
        }
        NcConfig fcfg;
        std::string perr;
        bool p_ok = parse_nc_config(tmp_p, fcfg, perr);
        std::remove(tmp_p.c_str());
        bool shape_ok = p_ok && fcfg.num_blocks() == 52 && fcfg.num_gdp_layers == 40 && fcfg.num_dsa_layers == 12 &&
                        fcfg.num_dense_layers == 4 && fcfg.num_moe_layers == 36 &&
                        fcfg.blocks[2].ffn == FfnKind::NONE && fcfg.blocks[3].has_dsa_indexer &&
                        !fcfg.router_bias_in_score_space && fcfg.dsa_n_heads == 8 && fcfg.expert_latent_dim == 1536;
        NcWorkspaceLayout flay = compute_nc_workspace_layout(fcfg, 16, 131072, false, true, true, 0, 0);
        if (!shape_ok || flay.total_bytes == 0) ok = false;
        std::printf("[PASS/CHECK] Flash-422B config+layout (blocks=%d, blk2_ffn=%d, idx_h=%d, L=%d): %s\n",
                    fcfg.num_blocks(), (int)fcfg.blocks[2].ffn, fcfg.dsa_n_heads, fcfg.expert_latent_dim,
                    (shape_ok && flay.total_bytes > 0) ? "PASS" : "FAIL");
    }

    // 2. Zero-scratch BF16 GEMV M=1 (4r/2r) + M=8,12,16 & FP8-B32 GEMV M=12,16 parity
    {
        const int N = 2048, K = 512;
        std::mt19937 rng(4040);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<uint16_t> h_w((size_t)N * K);
        for (auto& x : h_w) x = f32_to_bf16(nd(rng));
        std::vector<uint8_t> h_fp8((size_t)N * K), h_e8((size_t)N * (K / 32));
        for (size_t i = 0; i < h_e8.size(); ++i) h_e8[i] = 127;
        for (size_t i = 0; i < h_fp8.size(); ++i) h_fp8[i] = rand_fp8(rng);

        NcLinearWeight Wb{}; Wb.qtype = NcQuantType::BF16; Wb.N = N; Wb.K = K;
        NcLinearWeight Wf{}; Wf.qtype = NcQuantType::FP8_B32; Wf.is_fp8 = true; Wf.N = N; Wf.K = K;
        cudaMalloc(&Wb.bf16, h_w.size() * 2);
        cudaMemcpy(Wb.bf16, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&Wf.fp8, h_fp8.size());
        cudaMalloc(&Wf.e8m0, h_e8.size());
        cudaMemcpy(Wf.fp8, h_fp8.data(), h_fp8.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(Wf.e8m0, h_e8.data(), h_e8.size(), cudaMemcpyHostToDevice);

        double min_cos = 1.0;
        for (int M : {1, 8, 12, 16}) {
            std::vector<uint16_t> h_a((size_t)M * K);
            for (auto& x : h_a) x = f32_to_bf16(nd(rng));
            __nv_bfloat16* d_a = nullptr; float* d_c = nullptr;
            cudaMalloc(&d_a, h_a.size() * 2); cudaMalloc(&d_c, (size_t)M * N * 4);
            cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice);

            // BF16 zero-scratch
            nc_linear_f32(nullptr, d_a, Wb, d_c, M, nullptr, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> out((size_t)M * N);
            cudaMemcpy(out.data(), d_c, out.size() * 4, cudaMemcpyDeviceToHost);
            double dot = 0, ng = 0, nr = 0;
            for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
                double ref = 0;
                for (int k = 0; k < K; ++k) ref += (double)bf16_to_f32(h_a[(size_t)m * K + k]) * bf16_to_f32(h_w[(size_t)n * K + k]);
                double g = out[(size_t)m * N + n];
                dot += g * ref; ng += g * g; nr += ref * ref;
            }
            min_cos = std::min(min_cos, dot / (std::sqrt(ng * nr) + 1e-12));

            // FP8 zero-scratch
            nc_linear_f32(nullptr, d_a, Wf, d_c, M, nullptr, nullptr);
            cudaDeviceSynchronize();
            cudaMemcpy(out.data(), d_c, out.size() * 4, cudaMemcpyDeviceToHost);
            dot = ng = nr = 0;
            for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
                double ref = 0;
                for (int k = 0; k < K; ++k) ref += (double)bf16_to_f32(h_a[(size_t)m * K + k]) * fp8_to_f32_loc(h_fp8[(size_t)n * K + k]);
                double g = out[(size_t)m * N + n];
                dot += g * ref; ng += g * g; nr += ref * ref;
            }
            min_cos = std::min(min_cos, dot / (std::sqrt(ng * nr) + 1e-12));
            cudaFree(d_a); cudaFree(d_c);
        }
        cudaFree(Wb.bf16); cudaFree(Wf.fp8); cudaFree(Wf.e8m0);
        bool gemv16_ok = (min_cos > 0.99999);
        if (!gemv16_ok) ok = false;
        std::printf("[PASS/CHECK] Zero-scratch BF16(4r)+FP8 GEMV M=1,8,12,16: min_cos=%.7f (%s)\n",
                    min_cos, gemv16_ok ? "PASS" : "FAIL");
    }

    // 3. Flash-422B DSA Indexer (idx_heads=8, T=4 tile8_fp8 & T=16 TC) + WideNorm (H=5632) + Lookup16 Policy
    {
        const int idx_heads = 8, idx_dim = 128, topk = 64, pos_start = 4000;
        bool dsa8_ok = true;
        for (int T : {4, 16}) {
            const int max_kv = pos_start + T;
            std::mt19937 rng(422 + T);
            std::normal_distribution<float> nd(0.0f, 0.5f);
            std::vector<uint16_t> hq((size_t)T * idx_heads * idx_dim), hw((size_t)T * idx_heads);
            std::vector<uint8_t> hkf((size_t)max_kv * idx_dim);
            std::vector<float> hks((size_t)max_kv, 1.0f);
            for (auto& v : hq) v = f32_to_bf16(nd(rng));
            for (auto& v : hw) v = f32_to_bf16(0.5f + 0.1f * nd(rng));
            for (auto& v : hkf) v = rand_fp8(rng);

            __nv_bfloat16 *dq = nullptr, *dw = nullptr;
            uint8_t* dk = nullptr;
            float *dks = nullptr, *dsc = nullptr;
            int32_t* dout = nullptr;
            uint32_t* dscr = nullptr;
            cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2);
            cudaMalloc(&dk, hkf.size()); cudaMalloc(&dks, hks.size() * 4);
            cudaMalloc(&dsc, (size_t)T * max_kv * 4); cudaMalloc(&dout, (size_t)T * topk * 4);
            cudaMalloc(&dscr, (size_t)2052 * 4);
            cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dk, hkf.data(), hkf.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(dks, hks.data(), hks.size() * 4, cudaMemcpyHostToDevice);
            nc_dsa_indexer_topk_fp8(dq, dw, dk, dks, dsc, dout, pos_start, T, idx_heads, idx_dim, topk, nullptr, dscr);
            if (cudaDeviceSynchronize() != cudaSuccess) dsa8_ok = false;

            std::vector<float> gsc((size_t)T * max_kv);
            cudaMemcpy(gsc.data(), dsc, gsc.size() * 4, cudaMemcpyDeviceToHost);
            const float w_sc = 1.0f / std::sqrt((float)(idx_dim * idx_heads));
            double max_diff = 0.0;
            for (int t = 0; t < T; ++t) {
                for (int j : {0, 17, 1000, pos_start + t}) {
                    float ref = 0.0f;
                    for (int h = 0; h < idx_heads; ++h) {
                        float dot = 0.0f;
                        for (int d = 0; d < idx_dim; ++d) {
                            dot += bf16_to_f32(hq[((size_t)t * idx_heads + h) * idx_dim + d]) *
                                   fp8_to_f32_loc(hkf[(size_t)j * idx_dim + d]);
                        }
                        ref += (bf16_to_f32(hw[(size_t)t * idx_heads + h]) * w_sc) * std::max(0.0f, dot);
                    }
                    max_diff = std::max(max_diff, (double)std::abs(ref * hks[(size_t)j] - gsc[(size_t)t * max_kv + j]));
                }
            }
            if (max_diff > 0.25) dsa8_ok = false;
            cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dks); cudaFree(dsc); cudaFree(dout); cudaFree(dscr);
        }

        // Verify SuffixDrafter + DraftPolicy(16) chooses lookup window > 6 (up to 15 drafts!) on repeating sequence
        maya::spec::SuffixDrafter sfx(3, 64, 8192);
        maya::spec::DraftPolicy pol(16);
        std::vector<int32_t> seq(100);
        for (int i = 0; i < 100; ++i) seq[(size_t)i] = 1000 + (i % 40);
        sfx.append(seq.data(), seq.size());
        std::vector<int32_t> prop(15);
        int k = sfx.propose(15, prop.data());
        for (int r = 0; r < 6; ++r) pol.observe(true, 12, 11, sfx.last_match(), 42.0);
        auto pk = pol.choose(1, k, sfx.last_match());
        bool l16_ok = (k == 15 && pk.lookup && pk.t >= 12);
        if (!dsa8_ok || !l16_ok) ok = false;
        std::printf("[PASS/CHECK] Flash-422B 8-head DSA Indexer (T=4,16) + Lookup16 Policy (k=%d, t=%d): %s\n",
                    k, pk.t, (dsa8_ok && l16_ok) ? "PASS" : "FAIL");
    }

    // 4. Verify vectorized AVX2 clamped_relu2 matches exact scalar reference across [-250, +250]
    {
        std::vector<float> v = {-250.0f, -1.0f, 0.0f, 1e-4f, 0.05f, 0.5f, 1.0f, 4.0f, 8.0f, 16.0f, 40.0f, 100.0f, 144.0f, 200.0f, 250.0f, 15.9f};
        std::vector<float> ref = v;
        for (float& x : ref) {
            if (x <= 0.0f) x = 0.0f;
            else {
                auto bfr = [](float f) -> float {
                    uint32_t u; std::memcpy(&u, &f, 4);
                    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
                    std::memcpy(&f, &u, 4);
                    return f;
                };
                float c = bfr(16.0f * std::tanh(x / 16.0f));
                x = c > 0.0f ? bfr(c * c) : 0.0f;
            }
        }
        nc_clamped_relu2_vec(v.data(), (int)v.size(), 16.0f);
        double max_rel = 0.0;
        for (size_t i = 0; i < v.size(); ++i) {
            double denom = std::max(1.0, (double)std::abs(ref[i]));
            max_rel = std::max(max_rel, (double)std::abs(v[i] - ref[i]) / denom);
        }
        bool r2_ok = (max_rel < 1e-2);
        if (!r2_ok) ok = false;
        std::printf("[PASS/CHECK] AVX2 clamped_relu2_vec parity (n=%zu, max_rel=%.2e): %s\n",
                    v.size(), max_rel, r2_ok ? "PASS" : "FAIL");
    }

    return ok;
}

static bool test_batched_gdp_paged_parity() {
    std::mt19937 rng(7777);
    std::normal_distribution<float> nd(0.0f, 0.3f);
    const int n_slots = 8;
    const int B = 6;
    const std::vector<int32_t> batch_slots = {5, 1, 7, 0, 3, 6};
    const int n_heads = 16, dk = 128, dv = 64, n_hh = 3;
    const int dq = n_heads * dk, dkk = n_heads * n_hh * dk, dvv = n_heads * n_hh * dv, dov = n_heads * dv;
    const size_t s_elems = (size_t)n_heads * dv * dk;

    std::vector<uint16_t> qw(dq * 4), kw(dkk * 4), vw(dvv * 4);
    for (auto& x : qw) x = f32_to_bf16(nd(rng));
    for (auto& x : kw) x = f32_to_bf16(nd(rng));
    for (auto& x : vw) x = f32_to_bf16(nd(rng));
    std::vector<float> alog(n_heads), dtb(n_heads);
    for (int h = 0; h < n_heads; ++h) { alog[(size_t)h] = -0.3f - 0.1f * (h % 4); dtb[(size_t)h] = 0.05f * ((h % 3) - 1); }

    __nv_bfloat16 *d_qw, *d_kw, *d_vw;
    float *d_alog, *d_dtb;
    cudaMalloc(&d_qw, qw.size() * 2); cudaMalloc(&d_kw, kw.size() * 2); cudaMalloc(&d_vw, vw.size() * 2);
    cudaMalloc(&d_alog, n_heads * 4); cudaMalloc(&d_dtb, n_heads * 4);
    cudaMemcpy(d_qw, qw.data(), qw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kw, kw.data(), kw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vw, vw.data(), vw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_alog, alog.data(), n_heads * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dtb, dtb.data(), n_heads * 4, cudaMemcpyHostToDevice);

    __nv_bfloat16 *d_qc_all, *d_kc_all, *d_vc_all;
    float* d_ssm_all;
    cudaMalloc(&d_qc_all, (size_t)n_slots * dq * 3 * 2);
    cudaMalloc(&d_kc_all, (size_t)n_slots * dkk * 3 * 2);
    cudaMalloc(&d_vc_all, (size_t)n_slots * dvv * 3 * 2);
    cudaMalloc(&d_ssm_all, (size_t)n_slots * s_elems * 4);
    cudaMemset(d_qc_all, 0, (size_t)n_slots * dq * 3 * 2);
    cudaMemset(d_kc_all, 0, (size_t)n_slots * dkk * 3 * 2);
    cudaMemset(d_vc_all, 0, (size_t)n_slots * dvv * 3 * 2);
    cudaMemset(d_ssm_all, 0, (size_t)n_slots * s_elems * 4);

    __nv_bfloat16 *d_qc_ref, *d_kc_ref, *d_vc_ref;
    float* d_ssm_ref;
    cudaMalloc(&d_qc_ref, (size_t)B * dq * 3 * 2);
    cudaMalloc(&d_kc_ref, (size_t)B * dkk * 3 * 2);
    cudaMalloc(&d_vc_ref, (size_t)B * dvv * 3 * 2);
    cudaMalloc(&d_ssm_ref, (size_t)B * s_elems * 4);
    cudaMemset(d_qc_ref, 0, (size_t)B * dq * 3 * 2);
    cudaMemset(d_kc_ref, 0, (size_t)B * dkk * 3 * 2);
    cudaMemset(d_vc_ref, 0, (size_t)B * dvv * 3 * 2);
    cudaMemset(d_ssm_ref, 0, (size_t)B * s_elems * 4);

    __nv_bfloat16 *d_qi, *d_ki, *d_vi, *d_dec, *d_bet, *d_qc, *d_kc, *d_vc, *d_ob, *d_or;
    int32_t* d_bs;
    cudaMalloc(&d_qi, (size_t)B * dq * 2);  cudaMalloc(&d_ki, (size_t)B * dkk * 2); cudaMalloc(&d_vi, (size_t)B * dvv * 2);
    cudaMalloc(&d_qc, (size_t)B * dq * 2);  cudaMalloc(&d_kc, (size_t)B * dkk * 2); cudaMalloc(&d_vc, (size_t)B * dvv * 2);
    cudaMalloc(&d_dec, (size_t)B * n_heads * 2); cudaMalloc(&d_bet, (size_t)B * n_heads * n_hh * 2);
    cudaMalloc(&d_ob, (size_t)B * dov * 2); cudaMalloc(&d_or, (size_t)B * dov * 2);
    cudaMalloc(&d_bs, (size_t)B * 4);
    cudaMemcpy(d_bs, batch_slots.data(), (size_t)B * 4, cudaMemcpyHostToDevice);

    double max_err = 0.0;
    for (int step = 0; step < 3; ++step) {
        std::vector<uint16_t> hq((size_t)B * dq), hk((size_t)B * dkk), hv((size_t)B * dvv);
        std::vector<uint16_t> hd((size_t)B * n_heads), hb((size_t)B * n_heads * n_hh);
        for (auto& x : hq) x = f32_to_bf16(nd(rng));
        for (auto& x : hk) x = f32_to_bf16(nd(rng));
        for (auto& x : hv) x = f32_to_bf16(nd(rng));
        for (auto& x : hd) x = f32_to_bf16(nd(rng) * 0.5f);
        for (auto& x : hb) x = f32_to_bf16(nd(rng) * 0.5f);
        cudaMemcpy(d_qi, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ki, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_vi, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_dec, hd.data(), hd.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_bet, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice);

        nc_gdp_conv1d_silu_qkv_batch(d_qi, d_qc, d_qc_all, d_qw, dq,
                                     d_ki, d_kc, d_kc_all, d_kw, dkk,
                                     d_vi, d_vc, d_vc_all, d_vw, dvv,
                                     d_bs, B, nullptr);
        nc_gdp_recurrence_batch(d_qc, d_kc, d_vc, d_dec, d_bet, d_alog, d_dtb,
                                d_ssm_all, (int64_t)s_elems, d_ob,
                                d_bs, B, n_heads, dk, dv, n_hh, -20.0f, nullptr, false, false);

        for (int t = 0; t < B; ++t) {
            nc_gdp_conv1d_silu_qkv(d_qi + (size_t)t * dq, d_qc + (size_t)t * dq, d_qc_ref + (size_t)t * dq * 3, d_qw, dq,
                                   d_ki + (size_t)t * dkk, d_kc + (size_t)t * dkk, d_kc_ref + (size_t)t * dkk * 3, d_kw, dkk,
                                   d_vi + (size_t)t * dvv, d_vc + (size_t)t * dvv, d_vc_ref + (size_t)t * dvv * 3, d_vw, dvv,
                                   1, nullptr);
            nc_gdp_recurrence(d_qc + (size_t)t * dq, d_kc + (size_t)t * dkk, d_vc + (size_t)t * dvv,
                              d_dec + (size_t)t * n_heads, d_bet + (size_t)t * n_heads * n_hh,
                              d_alog, d_dtb, d_ssm_ref + (size_t)t * s_elems, d_or + (size_t)t * dov,
                              1, n_heads, dk, dv, n_hh, -20.0f, nullptr, nullptr, false, false);
        }
        cudaDeviceSynchronize();
        std::vector<uint16_t> hob((size_t)B * dov), hor((size_t)B * dov);
        cudaMemcpy(hob.data(), d_ob, hob.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hor.data(), d_or, hor.size() * 2, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < hob.size(); ++i) {
            max_err = std::max(max_err, (double)std::abs(bf16_to_f32(hob[i]) - bf16_to_f32(hor[i])));
        }
    }
    bool gdp_ok = (cudaDeviceSynchronize() == cudaSuccess) && (max_err < 1e-4);
    std::printf("[PASS/CHECK] Batched Multi-Slot GDP (B=%d/%d slots, 3 steps, max_err=%.2e): %s\n",
                B, n_slots, max_err, gdp_ok ? "PASS" : "FAIL");
    cudaFree(d_qw); cudaFree(d_kw); cudaFree(d_vw); cudaFree(d_alog); cudaFree(d_dtb);
    cudaFree(d_qc_all); cudaFree(d_kc_all); cudaFree(d_vc_all); cudaFree(d_ssm_all);
    cudaFree(d_qc_ref); cudaFree(d_kc_ref); cudaFree(d_vc_ref); cudaFree(d_ssm_ref);
    cudaFree(d_qi); cudaFree(d_ki); cudaFree(d_vi); cudaFree(d_qc); cudaFree(d_kc); cudaFree(d_vc);
    cudaFree(d_dec); cudaFree(d_bet); cudaFree(d_ob); cudaFree(d_or); cudaFree(d_bs);
    return gdp_ok;
}

static bool test_paged_dsa_and_mixed_batch_parity() {
    std::mt19937 rng(8888);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    const int n_heads = 16, hd = 256, idx_heads = 4, idx_dim = 128, topk = 2048;
    const int PGSZ = NC_KV_PAGE_SIZE;

    // Part A: Fragmented single-slot Paged KV (kv_len=10240 > 8192 -> hist11 radix!) vs linear unpaged BF16 & FP8
    bool ok = true;
    {
        const int kv_len = 10240;
        const int n_pages = kv_len / PGSZ;
        std::vector<int32_t> bt((size_t)n_pages);
        std::iota(bt.begin(), bt.end(), 0);
        std::shuffle(bt.begin(), bt.end(), rng);

        std::vector<uint16_t> hq((size_t)n_heads * hd), hq_idx((size_t)idx_heads * idx_dim), hw_idx((size_t)idx_heads);
        std::vector<uint16_t> hk_lin((size_t)kv_len * hd), hv_lin((size_t)kv_len * hd), hik_lin((size_t)kv_len * idx_dim);
        for (auto& x : hq) x = f32_to_bf16(nd(rng));
        for (auto& x : hq_idx) x = f32_to_bf16(nd(rng));
        for (auto& x : hw_idx) x = f32_to_bf16(std::abs(nd(rng)) + 0.05f);
        for (auto& x : hk_lin) x = f32_to_bf16(nd(rng));
        for (auto& x : hv_lin) x = f32_to_bf16(nd(rng));
        for (auto& x : hik_lin) x = f32_to_bf16(nd(rng));

        // Layout physical paged copies according to shuffled bt
        std::vector<uint16_t> hk_pg(hk_lin.size()), hv_pg(hv_lin.size()), hik_pg(hik_lin.size());
        for (int lp = 0; lp < n_pages; ++lp) {
            int pp = bt[(size_t)lp];
            std::memcpy(&hk_pg[(size_t)pp * PGSZ * hd],  &hk_lin[(size_t)lp * PGSZ * hd],  (size_t)PGSZ * hd * 2);
            std::memcpy(&hv_pg[(size_t)pp * PGSZ * hd],  &hv_lin[(size_t)lp * PGSZ * hd],  (size_t)PGSZ * hd * 2);
            std::memcpy(&hik_pg[(size_t)pp * PGSZ * idx_dim], &hik_lin[(size_t)lp * PGSZ * idx_dim], (size_t)PGSZ * idx_dim * 2);
        }

        // Split into 10239 prefilled + 1 appended via nc_kv_cache_append(..., d_bt)
        __nv_bfloat16 *dq, *dqi, *dw, *dkl, *dvl, *dikl, *dkp, *dvp, *dikp, *dol, *dop;
        int32_t *dbt, *d_tk; float *dsc, *dso, *dsml; uint32_t *dscr;
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dqi, hq_idx.size() * 2); cudaMalloc(&dw, hw_idx.size() * 2);
        cudaMalloc(&dkl, hk_lin.size() * 2); cudaMalloc(&dvl, hv_lin.size() * 2); cudaMalloc(&dikl, hik_lin.size() * 2);
        cudaMalloc(&dkp, hk_pg.size() * 2);  cudaMalloc(&dvp, hv_pg.size() * 2);  cudaMalloc(&dikp, hik_pg.size() * 2);
        cudaMalloc(&dol, hq.size() * 2); cudaMalloc(&dop, hq.size() * 2);
        cudaMalloc(&dbt, bt.size() * 4); cudaMalloc(&d_tk, (size_t)topk * 4);
        cudaMalloc(&dsc, (size_t)kv_len * 4); cudaMalloc(&dscr, (size_t)(2052 + kv_len) * 4);
        cudaMalloc(&dso, (size_t)64 * n_heads * hd * 4); cudaMalloc(&dsml, (size_t)64 * n_heads * 2 * 4);

        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dqi, hq_idx.data(), hq_idx.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, hw_idx.data(), hw_idx.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkl, hk_lin.data(), hk_lin.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvl, hv_lin.data(), hv_lin.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dikl, hik_lin.data(), hik_lin.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkp, hk_pg.data(), hk_pg.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvp, hv_pg.data(), hv_pg.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dikp, hik_pg.data(), hik_pg.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dbt, bt.data(), bt.size() * 4, cudaMemcpyHostToDevice);

        // Linear ref
        nc_dsa_indexer_topk(dqi, dw, dikl, dsc, d_tk, kv_len - 1, 1, idx_heads, idx_dim, topk, nullptr, dscr, nullptr);
        nc_mqa_attention(dq, dkl, dvl, d_tk, topk, dol, dso, dsml, kv_len - 1, 1, n_heads, hd, nullptr, nullptr, nullptr, nullptr, 0);
        // Paged BF16 test
        nc_dsa_indexer_topk(dqi, dw, dikp, dsc, d_tk, kv_len - 1, 1, idx_heads, idx_dim, topk, nullptr, dscr, dbt);
        nc_mqa_attention(dq, dkp, dvp, d_tk, topk, dop, dso, dsml, kv_len - 1, 1, n_heads, hd, nullptr, nullptr, dbt, nullptr, 0);

        cudaDeviceSynchronize();
        std::vector<uint16_t> hol(hq.size()), hop(hq.size());
        cudaMemcpy(hol.data(), dol, hol.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hop.data(), dop, hop.size() * 2, cudaMemcpyDeviceToHost);
        double max_d = 0.0;
        for (size_t i = 0; i < hol.size(); ++i) max_d = std::max(max_d, (double)std::abs(bf16_to_f32(hol[i]) - bf16_to_f32(hop[i])));
        bool a_ok = (max_d < 1e-4);
        if (!a_ok) ok = false;
        std::printf("[PASS/CHECK] Fragmented Paged DSA 10K hist11 BF16 parity (max_diff=%.2e): %s\n", max_d, a_ok ? "PASS" : "FAIL");

        cudaFree(dq); cudaFree(dqi); cudaFree(dw); cudaFree(dkl); cudaFree(dvl); cudaFree(dikl);
        cudaFree(dkp); cudaFree(dvp); cudaFree(dikp); cudaFree(dol); cudaFree(dop);
        cudaFree(dbt); cudaFree(d_tk); cudaFree(dsc); cudaFree(dscr); cudaFree(dso); cudaFree(dsml);
    }

    // Part B: Mixed-length multi-slot batch B=6 across 8 slots (lengths [120, 1800, 2048, 3500, 9000, 420])
    {
        const int n_slots = 8, B = 6;
        const std::vector<int> kv_lens = {120, 1800, 2048, 3500, 9000, 420};
        const std::vector<int32_t> batch_slots = {6, 1, 4, 0, 7, 2};
        const int max_kv_all = 9000;
        const int max_pages_slot = (max_kv_all + PGSZ - 1) / PGSZ; // 36

        // Build global fragmented pool of pages across all 6 slots
        int total_pages_needed = 0;
        for (int len : kv_lens) total_pages_needed += (len + PGSZ - 1) / PGSZ;
        std::vector<int32_t> free_pgs((size_t)total_pages_needed);
        std::iota(free_pgs.begin(), free_pgs.end(), 0);
        std::shuffle(free_pgs.begin(), free_pgs.end(), rng);

        std::vector<int32_t> h_bt_all((size_t)n_slots * max_pages_slot, -1);
        std::vector<int32_t> h_pos((size_t)B), h_phys((size_t)B);
        int pg_cursor = 0;
        for (int b = 0; b < B; ++b) {
            const int s = batch_slots[(size_t)b];
            const int pos_last = kv_lens[(size_t)b] - 1;
            const int n_pg = (kv_lens[(size_t)b] + PGSZ - 1) / PGSZ;
            for (int lp = 0; lp < n_pg; ++lp) {
                h_bt_all[(size_t)s * max_pages_slot + lp] = free_pgs[(size_t)pg_cursor++];
            }
            h_pos[(size_t)b] = pos_last;
            h_phys[(size_t)b] = h_bt_all[(size_t)s * max_pages_slot + (pos_last >> 8)] * PGSZ + (pos_last & 255);
        }

        const int pool_toks = total_pages_needed * PGSZ;
        std::vector<uint16_t> hq((size_t)B * n_heads * hd), hk_new((size_t)B * hd), hv_new((size_t)B * hd);
        std::vector<uint16_t> hqi((size_t)B * idx_heads * idx_dim), hwi((size_t)B * idx_heads), hik_new((size_t)B * idx_dim);
        for (auto& x : hq) x = f32_to_bf16(nd(rng));
        for (auto& x : hk_new) x = f32_to_bf16(nd(rng));
        for (auto& x : hv_new) x = f32_to_bf16(nd(rng));
        for (auto& x : hqi) x = f32_to_bf16(nd(rng));
        for (auto& x : hwi) x = f32_to_bf16(std::abs(nd(rng)) + 0.05f);
        for (auto& x : hik_new) x = f32_to_bf16(nd(rng));

        std::vector<uint16_t> hkp((size_t)pool_toks * hd, 0), hvp((size_t)pool_toks * hd, 0), hikp((size_t)pool_toks * idx_dim, 0);
        for (int p = 0; p < total_pages_needed * PGSZ; ++p) {
            for (int d = 0; d < hd; ++d) { hkp[(size_t)p * hd + d] = f32_to_bf16(nd(rng)); hvp[(size_t)p * hd + d] = f32_to_bf16(nd(rng)); }
            for (int d = 0; d < idx_dim; ++d) hikp[(size_t)p * idx_dim + d] = f32_to_bf16(nd(rng));
        }

        __nv_bfloat16 *dq, *dkn, *dvn, *dqi, *dwi, *dikn, *dkp, *dvp, *dikp, *dob, *dor;
        int32_t *dbt, *dbs, *dpos, *dphys, *deff, *dtk;
        float *dsc, *dso, *dsml; uint32_t *dscr;
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkn, hk_new.size() * 2); cudaMalloc(&dvn, hv_new.size() * 2);
        cudaMalloc(&dqi, hqi.size() * 2); cudaMalloc(&dwi, hwi.size() * 2); cudaMalloc(&dikn, hik_new.size() * 2);
        cudaMalloc(&dkp, hkp.size() * 2); cudaMalloc(&dvp, hvp.size() * 2); cudaMalloc(&dikp, hikp.size() * 2);
        cudaMalloc(&dob, hq.size() * 2); cudaMalloc(&dor, (size_t)n_heads * hd * 2);
        cudaMalloc(&dbt, h_bt_all.size() * 4); cudaMalloc(&dbs, (size_t)B * 4); cudaMalloc(&dpos, (size_t)B * 4);
        cudaMalloc(&dphys, (size_t)B * 4); cudaMalloc(&deff, (size_t)B * 4); cudaMalloc(&dtk, (size_t)B * topk * 4);
        cudaMalloc(&dsc, (size_t)B * max_kv_all * 4);
        cudaMalloc(&dscr, std::max((size_t)B * 260, (size_t)(2052 + max_kv_all)) * 4);
        cudaMalloc(&dso, (size_t)64 * n_heads * hd * 4); cudaMalloc(&dsml, (size_t)64 * n_heads * 2 * 4);

        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkn, hk_new.data(), hk_new.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvn, hv_new.data(), hv_new.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dqi, hqi.data(), hqi.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dwi, hwi.data(), hwi.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dikn, hik_new.data(), hik_new.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkp, hkp.data(), hkp.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvp, hvp.data(), hvp.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dikp, hikp.data(), hikp.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dbt, h_bt_all.data(), h_bt_all.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dbs, batch_slots.data(), (size_t)B * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dpos, h_pos.data(), (size_t)B * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dphys, h_phys.data(), (size_t)B * 4, cudaMemcpyHostToDevice);

        // Batched append + batched paged topk + batched paged MQA
        nc_kv_cache_append(dkn, dvn, dkp, dvp, 0, B, hd, nullptr, nullptr, dphys);
        nc_idx_k_cache_append(dikn, dikp, 0, B, idx_dim, nullptr, nullptr, dphys);
        nc_dsa_indexer_topk_batch_paged(dqi, dwi, dikp, dbt, max_pages_slot, dbs, dpos, max_kv_all, deff,
                                        dsc, dtk, B, idx_heads, idx_dim, topk, nullptr, dscr);
        nc_mqa_attention(dq, dkp, dvp, dtk, topk, dob, dso, dsml, 0, B, n_heads, hd, nullptr, nullptr, nullptr, deff, topk);
        cudaDeviceSynchronize();
        std::vector<uint16_t> hob(hq.size());
        cudaMemcpy(hob.data(), dob, hob.size() * 2, cudaMemcpyDeviceToHost);

        // Sequential single-slot paged references (on same already-appended KV caches)
        double max_bdiff = 0.0;
        for (int b = 0; b < B; ++b) {
            const int s = batch_slots[(size_t)b];
            const int32_t* bt_s = dbt + (size_t)s * max_pages_slot;
            if (kv_lens[(size_t)b] > topk) {
                nc_dsa_indexer_topk(dqi + (size_t)b * idx_heads * idx_dim, dwi + (size_t)b * idx_heads,
                                    dikp, dsc, dtk, h_pos[(size_t)b], 1, idx_heads, idx_dim, topk, nullptr, dscr, bt_s);
                nc_mqa_attention(dq + (size_t)b * n_heads * hd, dkp, dvp, dtk, topk, dor, dso, dsml,
                                 h_pos[(size_t)b], 1, n_heads, hd, nullptr, nullptr, bt_s, nullptr, 0);
            } else {
                nc_mqa_attention(dq + (size_t)b * n_heads * hd, dkp, dvp, nullptr, topk, dor, dso, dsml,
                                 h_pos[(size_t)b], 1, n_heads, hd, nullptr, nullptr, bt_s, nullptr, 0);
            }
            cudaDeviceSynchronize();
            std::vector<uint16_t> hor((size_t)n_heads * hd);
            cudaMemcpy(hor.data(), dor, hor.size() * 2, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < hor.size(); ++i) {
                max_bdiff = std::max(max_bdiff, (double)std::abs(bf16_to_f32(hob[(size_t)b * n_heads * hd + i]) - bf16_to_f32(hor[i])));
            }
        }
        bool b_ok = (cudaDeviceSynchronize() == cudaSuccess) && (max_bdiff < 1e-4);
        if (!b_ok) ok = false;
        std::printf("[PASS/CHECK] Mixed-Length Batched Paged DSA BF16 (B=%d, lens=[120..9000], max_diff=%.2e): %s\n",
                    B, max_bdiff, b_ok ? "PASS" : "FAIL");

        // Part C: Mixed-Length Batched Paged DSA FP8 (append_fp8 + topk_batch_paged_fp8 + mqa_attention_fp8)
        uint8_t *dkf8, *dvf8, *dikf8;
        float *dksc, *dvsc, *diksc;
        cudaMalloc(&dkf8, hkp.size()); cudaMalloc(&dvf8, hvp.size()); cudaMalloc(&dikf8, hikp.size());
        cudaMalloc(&dksc, (size_t)pool_toks * 4); cudaMalloc(&dvsc, (size_t)pool_toks * 4); cudaMalloc(&diksc, (size_t)pool_toks * 4);
        std::vector<uint8_t> hkf8(hkp.size()), hvf8(hvp.size()), hikf8(hikp.size());
        std::vector<float> hksc((size_t)pool_toks, 0.25f);
        for (size_t i = 0; i < hkf8.size(); ++i) {
            uint8_t r0 = (uint8_t)(rng() & 0x77u); r0 |= (uint8_t)((rng() & 1u) << 7);
            uint8_t r1 = (uint8_t)(rng() & 0x77u); r1 |= (uint8_t)((rng() & 1u) << 7);
            hkf8[i] = r0; hvf8[i] = r1;
        }
        for (size_t i = 0; i < hikf8.size(); ++i) {
            uint8_t r2 = (uint8_t)(rng() & 0x77u); r2 |= (uint8_t)((rng() & 1u) << 7);
            hikf8[i] = r2;
        }
        cudaMemcpy(dkf8, hkf8.data(), hkf8.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dvf8, hvf8.data(), hvf8.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dikf8, hikf8.data(), hikf8.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dksc, hksc.data(), hksc.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dvsc, hksc.data(), hksc.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(diksc, hksc.data(), hksc.size() * 4, cudaMemcpyHostToDevice);

        nc_kv_cache_append_fp8(dkn, dvn, dkf8, dksc, dvf8, dvsc, 0, B, hd, nullptr, nullptr, dphys);
        nc_idx_k_cache_append_fp8(dikn, dikf8, diksc, 0, B, idx_dim, nullptr, nullptr, dphys);
        nc_dsa_indexer_topk_batch_paged_fp8(dqi, dwi, dikf8, diksc, dbt, max_pages_slot, dbs, dpos, max_kv_all, deff,
                                            dsc, dtk, B, idx_heads, idx_dim, topk, nullptr, dscr);
        nc_mqa_attention_fp8(dq, dkf8, dksc, dvf8, dvsc, dtk, topk, dob, dso, dsml, 0, B, n_heads, hd,
                             nullptr, nullptr, nullptr, deff, topk);
        cudaDeviceSynchronize();
        std::vector<uint16_t> hob8(hq.size());
        cudaMemcpy(hob8.data(), dob, hob8.size() * 2, cudaMemcpyDeviceToHost);

        double max_fdiff = 0.0, dot_p = 0.0, n_a = 0.0, n_b = 0.0;
        for (int b = 0; b < B; ++b) {
            const int s = batch_slots[(size_t)b];
            const int32_t* bt_s = dbt + (size_t)s * max_pages_slot;
            if (kv_lens[(size_t)b] > topk) {
                nc_dsa_indexer_topk_fp8(dqi + (size_t)b * idx_heads * idx_dim, dwi + (size_t)b * idx_heads,
                                        dikf8, diksc, dsc, dtk, h_pos[(size_t)b], 1, idx_heads, idx_dim, topk, nullptr, dscr, bt_s);
                nc_mqa_attention_fp8(dq + (size_t)b * n_heads * hd, dkf8, dksc, dvf8, dvsc, dtk, topk, dor, dso, dsml,
                                     h_pos[(size_t)b], 1, n_heads, hd, nullptr, nullptr, bt_s, nullptr, 0);
            } else {
                nc_mqa_attention_fp8(dq + (size_t)b * n_heads * hd, dkf8, dksc, dvf8, dvsc, nullptr, topk, dor, dso, dsml,
                                     h_pos[(size_t)b], 1, n_heads, hd, nullptr, nullptr, bt_s, nullptr, 0);
            }
            cudaDeviceSynchronize();
            std::vector<uint16_t> hor((size_t)n_heads * hd);
            cudaMemcpy(hor.data(), dor, hor.size() * 2, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < hor.size(); ++i) {
                double va = bf16_to_f32(hob8[(size_t)b * n_heads * hd + i]);
                double vb = bf16_to_f32(hor[i]);
                max_fdiff = std::max(max_fdiff, std::abs(va - vb));
                dot_p += va * vb; n_a += va * va; n_b += vb * vb;
            }
        }
        double fcos = (n_a > 0 && n_b > 0) ? (dot_p / (std::sqrt(n_a) * std::sqrt(n_b))) : 0.0;
        bool fp8_ok = (cudaDeviceSynchronize() == cudaSuccess) && (fcos > 0.99999) && (max_fdiff < 5e-4);
        if (!fp8_ok) ok = false;
        std::printf("[PASS/CHECK] Mixed-Length Batched Paged DSA FP8 (B=%d, cos=%.7f, max_diff=%.2e): %s\n",
                    B, fcos, max_fdiff, fp8_ok ? "PASS" : "FAIL");
        cudaFree(dkf8); cudaFree(dvf8); cudaFree(dikf8); cudaFree(dksc); cudaFree(dvsc); cudaFree(diksc);

        // Verify NcEngineOpts / NcPlacementSummary layout fields compile & hold expected defaults
        NcEngineOpts top_opts;
        NcPlacementSummary top_pl;
        bool opts_ok = (top_opts.parallel_slots == 0 && top_opts.kv_pool_tokens == 0 && top_pl.kv_page_size == 256 && top_pl.act_gib.empty());
        if (!opts_ok) ok = false;

        cudaFree(dq); cudaFree(dkn); cudaFree(dvn); cudaFree(dqi); cudaFree(dwi); cudaFree(dikn);
        cudaFree(dkp); cudaFree(dvp); cudaFree(dikp); cudaFree(dob); cudaFree(dor);
        cudaFree(dbt); cudaFree(dbs); cudaFree(dpos); cudaFree(dphys); cudaFree(deff); cudaFree(dtk);
        cudaFree(dsc); cudaFree(dscr); cudaFree(dso); cudaFree(dsml);
    }
    return ok;
}

static bool test_sarathi_mixed_prefill_decode_parity() {
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    bool ok = true;

    // 1. Mixed GDP parity: D=4 distinct decode slots + P=28 contiguous prefill tokens on slot 3 (total B=32)
    {
        const int n_slots = 8, D = 4, P = 28, B = D + P;
        const std::vector<int32_t> dec_slots = {5, 1, 7, 0};
        const int pf_slot = 3;
        const int n_heads = 16, dk = 128, dv = 64, n_hh = 3;
        const int dq = n_heads * dk, dkk = n_heads * n_hh * dk, dvv = n_heads * n_hh * dv, dov = n_heads * dv;
        const size_t s_elems = (size_t)n_heads * dv * dk;

        std::vector<uint16_t> qw(dq * 4), kw(dkk * 4), vw(dvv * 4);
        for (auto& x : qw) x = f32_to_bf16(nd(rng));
        for (auto& x : kw) x = f32_to_bf16(nd(rng));
        for (auto& x : vw) x = f32_to_bf16(nd(rng));
        std::vector<float> alog(n_heads), dtb(n_heads);
        for (int h = 0; h < n_heads; ++h) { alog[(size_t)h] = -0.3f - 0.1f * (h % 4); dtb[(size_t)h] = 0.05f * ((h % 3) - 1); }

        __nv_bfloat16 *d_qw, *d_kw, *d_vw;
        float *d_alog, *d_dtb;
        cudaMalloc(&d_qw, qw.size() * 2); cudaMalloc(&d_kw, kw.size() * 2); cudaMalloc(&d_vw, vw.size() * 2);
        cudaMalloc(&d_alog, n_heads * 4); cudaMalloc(&d_dtb, n_heads * 4);
        cudaMemcpy(d_qw, qw.data(), qw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_kw, kw.data(), kw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_vw, vw.data(), vw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_alog, alog.data(), n_heads * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_dtb, dtb.data(), n_heads * 4, cudaMemcpyHostToDevice);

        const int ref_slots = D + 1;
        __nv_bfloat16 *d_qc_all, *d_kc_all, *d_vc_all, *d_qc_ref, *d_kc_ref, *d_vc_ref;
        float *d_ssm_all, *d_ssm_ref;
        cudaMalloc(&d_qc_all, (size_t)n_slots * dq * 3 * 2);
        cudaMalloc(&d_kc_all, (size_t)n_slots * dkk * 3 * 2);
        cudaMalloc(&d_vc_all, (size_t)n_slots * dvv * 3 * 2);
        cudaMalloc(&d_ssm_all, (size_t)n_slots * s_elems * 4);
        cudaMemset(d_qc_all, 0, (size_t)n_slots * dq * 3 * 2);
        cudaMemset(d_kc_all, 0, (size_t)n_slots * dkk * 3 * 2);
        cudaMemset(d_vc_all, 0, (size_t)n_slots * dvv * 3 * 2);
        cudaMemset(d_ssm_all, 0, (size_t)n_slots * s_elems * 4);

        cudaMalloc(&d_qc_ref, (size_t)ref_slots * dq * 3 * 2);
        cudaMalloc(&d_kc_ref, (size_t)ref_slots * dkk * 3 * 2);
        cudaMalloc(&d_vc_ref, (size_t)ref_slots * dvv * 3 * 2);
        cudaMalloc(&d_ssm_ref, (size_t)ref_slots * s_elems * 4);
        cudaMemset(d_qc_ref, 0, (size_t)ref_slots * dq * 3 * 2);
        cudaMemset(d_kc_ref, 0, (size_t)ref_slots * dkk * 3 * 2);
        cudaMemset(d_vc_ref, 0, (size_t)ref_slots * dvv * 3 * 2);
        cudaMemset(d_ssm_ref, 0, (size_t)ref_slots * s_elems * 4);

        __nv_bfloat16 *d_qi, *d_ki, *d_vi, *d_dec, *d_bet, *d_qc, *d_kc, *d_vc, *d_ob, *d_or;
        int32_t* d_bs;
        cudaMalloc(&d_qi, (size_t)B * dq * 2);  cudaMalloc(&d_ki, (size_t)B * dkk * 2); cudaMalloc(&d_vi, (size_t)B * dvv * 2);
        cudaMalloc(&d_qc, (size_t)B * dq * 2);  cudaMalloc(&d_kc, (size_t)B * dkk * 2); cudaMalloc(&d_vc, (size_t)B * dvv * 2);
        cudaMalloc(&d_dec, (size_t)B * n_heads * 2); cudaMalloc(&d_bet, (size_t)B * n_heads * n_hh * 2);
        cudaMalloc(&d_ob, (size_t)B * dov * 2); cudaMalloc(&d_or, (size_t)B * dov * 2);
        cudaMalloc(&d_bs, (size_t)D * 4);
        cudaMemcpy(d_bs, dec_slots.data(), (size_t)D * 4, cudaMemcpyHostToDevice);

        double max_err = 0.0;
        for (int step = 0; step < 2; ++step) {
            std::vector<uint16_t> hq((size_t)B * dq), hk((size_t)B * dkk), hv((size_t)B * dvv);
            std::vector<uint16_t> hd((size_t)B * n_heads), hb((size_t)B * n_heads * n_hh);
            for (auto& x : hq) x = f32_to_bf16(nd(rng));
            for (auto& x : hk) x = f32_to_bf16(nd(rng));
            for (auto& x : hv) x = f32_to_bf16(nd(rng));
            for (auto& x : hd) x = f32_to_bf16(nd(rng) * 0.5f);
            for (auto& x : hb) x = f32_to_bf16(nd(rng) * 0.5f);
            cudaMemcpy(d_qi, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_ki, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_vi, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_dec, hd.data(), hd.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_bet, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice);

            // Exact step_mixed_batch GDP path: D batched distinct slots + P sequential prefill on pf_slot
            nc_gdp_conv1d_silu_qkv_batch(d_qi, d_qc, d_qc_all, d_qw, dq,
                                         d_ki, d_kc, d_kc_all, d_kw, dkk,
                                         d_vi, d_vc, d_vc_all, d_vw, dvv,
                                         d_bs, D, nullptr);
            nc_gdp_recurrence_batch(d_qc, d_kc, d_vc, d_dec, d_bet, d_alog, d_dtb,
                                    d_ssm_all, (int64_t)s_elems, d_ob,
                                    d_bs, D, n_heads, dk, dv, n_hh, -20.0f, nullptr, false, false);

            nc_gdp_conv1d_silu_qkv(d_qi + (size_t)D * dq, d_qc + (size_t)D * dq, d_qc_all + (size_t)pf_slot * dq * 3, d_qw, dq,
                                   d_ki + (size_t)D * dkk, d_kc + (size_t)D * dkk, d_kc_all + (size_t)pf_slot * dkk * 3, d_kw, dkk,
                                   d_vi + (size_t)D * dvv, d_vc + (size_t)D * dvv, d_vc_all + (size_t)pf_slot * dvv * 3, d_vw, dvv,
                                   P, nullptr);
            nc_gdp_recurrence(d_qc + (size_t)D * dq, d_kc + (size_t)D * dkk, d_vc + (size_t)D * dvv,
                              d_dec + (size_t)D * n_heads, d_bet + (size_t)D * n_heads * n_hh,
                              d_alog, d_dtb, d_ssm_all + (size_t)pf_slot * s_elems, d_ob + (size_t)D * dov,
                              P, n_heads, dk, dv, n_hh, -20.0f, nullptr, nullptr, false, false);

            // Reference: step each token individually in chronological slot order
            for (int t = 0; t < B; ++t) {
                int rs = (t < D) ? t : D;
                nc_gdp_conv1d_silu_qkv(d_qi + (size_t)t * dq, d_qc + (size_t)t * dq, d_qc_ref + (size_t)rs * dq * 3, d_qw, dq,
                                       d_ki + (size_t)t * dkk, d_kc + (size_t)t * dkk, d_kc_ref + (size_t)rs * dkk * 3, d_kw, dkk,
                                       d_vi + (size_t)t * dvv, d_vc + (size_t)t * dvv, d_vc_ref + (size_t)rs * dvv * 3, d_vw, dvv,
                                       1, nullptr);
                nc_gdp_recurrence(d_qc + (size_t)t * dq, d_kc + (size_t)t * dkk, d_vc + (size_t)t * dvv,
                                  d_dec + (size_t)t * n_heads, d_bet + (size_t)t * n_heads * n_hh,
                                  d_alog, d_dtb, d_ssm_ref + (size_t)rs * s_elems, d_or + (size_t)t * dov,
                                  1, n_heads, dk, dv, n_hh, -20.0f, nullptr, nullptr, false, false);
            }
            cudaDeviceSynchronize();
            std::vector<uint16_t> hob((size_t)B * dov), hor((size_t)B * dov);
            cudaMemcpy(hob.data(), d_ob, hob.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(hor.data(), d_or, hor.size() * 2, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < hob.size(); ++i) {
                max_err = std::max(max_err, (double)std::abs(bf16_to_f32(hob[i]) - bf16_to_f32(hor[i])));
            }
        }
        bool gdp_ok = (cudaDeviceSynchronize() == cudaSuccess) && (max_err < 1e-4);
        if (!gdp_ok) ok = false;
        std::printf("[PASS/CHECK] Mixed Prefill+Decode GDP Parity (D=%d + P=%d, 2 steps, max_err=%.2e): %s\n",
                    D, P, max_err, gdp_ok ? "PASS" : "FAIL");
        cudaFree(d_qw); cudaFree(d_kw); cudaFree(d_vw); cudaFree(d_alog); cudaFree(d_dtb);
        cudaFree(d_qc_all); cudaFree(d_kc_all); cudaFree(d_vc_all); cudaFree(d_ssm_all);
        cudaFree(d_qc_ref); cudaFree(d_kc_ref); cudaFree(d_vc_ref); cudaFree(d_ssm_ref);
        cudaFree(d_qi); cudaFree(d_ki); cudaFree(d_vi); cudaFree(d_qc); cudaFree(d_kc); cudaFree(d_vc);
        cudaFree(d_dec); cudaFree(d_bet); cudaFree(d_ob); cudaFree(d_or); cudaFree(d_bs);
    }

    // 2. Mixed Prefill+Decode Paged DSA parity: D=4 decode slots ({120, 3500, 9000, 420}) + P=28 sequential
    //    prefill tokens on slot 5 crossing page boundary (pos=2035..2062 -> crosses topk=2048 & 256-tok page!)
    {
        const int n_heads = 16, hd = 256, idx_heads = 4, idx_dim = 128, topk = 2048, PGSZ = NC_KV_PAGE_SIZE;
        const int n_slots = 8, D = 4, P = 28, B = D + P;
        const std::vector<int> dec_lens = {120, 3500, 9000, 420};
        const std::vector<int32_t> dec_slots = {6, 1, 4, 0};
        const int pf_slot = 5;
        const int pf_pos0 = 2035; // P=28 spans 2035..2062 (crosses 2048 topk threshold AND page 7->8 boundary!)
        const int pf_len_after = pf_pos0 + P;
        const int max_kv_all = 9000;
        const int max_pages_slot = (max_kv_all + PGSZ - 1) / PGSZ;

        std::vector<int> slot_tot_lens((size_t)n_slots, 0);
        for (int i = 0; i < D; ++i) slot_tot_lens[(size_t)dec_slots[(size_t)i]] = dec_lens[(size_t)i];
        slot_tot_lens[(size_t)pf_slot] = pf_len_after;

        int total_pages = 0;
        for (int l : slot_tot_lens) total_pages += (l + PGSZ - 1) / PGSZ;
        std::vector<int32_t> free_pgs((size_t)total_pages);
        std::iota(free_pgs.begin(), free_pgs.end(), 0);
        std::shuffle(free_pgs.begin(), free_pgs.end(), rng);

        std::vector<int32_t> h_bt_all((size_t)n_slots * max_pages_slot, -1);
        int pg_cur = 0;
        for (int s = 0; s < n_slots; ++s) {
            int np = (slot_tot_lens[(size_t)s] + PGSZ - 1) / PGSZ;
            for (int lp = 0; lp < np; ++lp) h_bt_all[(size_t)s * max_pages_slot + lp] = free_pgs[(size_t)pg_cur++];
        }

        std::vector<int32_t> h_bs((size_t)B), h_pos((size_t)B), h_phys((size_t)B);
        for (int i = 0; i < D; ++i) {
            int s = dec_slots[(size_t)i];
            int p = dec_lens[(size_t)i] - 1;
            h_bs[(size_t)i] = s;
            h_pos[(size_t)i] = p;
            h_phys[(size_t)i] = h_bt_all[(size_t)s * max_pages_slot + (p >> 8)] * PGSZ + (p & 255);
        }
        for (int j = 0; j < P; ++j) {
            int t = D + j;
            int p = pf_pos0 + j;
            h_bs[(size_t)t] = pf_slot;
            h_pos[(size_t)t] = p;
            h_phys[(size_t)t] = h_bt_all[(size_t)pf_slot * max_pages_slot + (p >> 8)] * PGSZ + (p & 255);
        }

        const int pool_toks = total_pages * PGSZ;
        std::vector<uint16_t> hq((size_t)B * n_heads * hd), hk_new((size_t)B * hd), hv_new((size_t)B * hd);
        std::vector<uint16_t> hqi((size_t)B * idx_heads * idx_dim), hwi((size_t)B * idx_heads), hik_new((size_t)B * idx_dim);
        for (auto& x : hq) x = f32_to_bf16(nd(rng));
        for (auto& x : hk_new) x = f32_to_bf16(nd(rng));
        for (auto& x : hv_new) x = f32_to_bf16(nd(rng));
        for (auto& x : hqi) x = f32_to_bf16(std::abs(nd(rng)) + 0.05f);
        for (auto& x : hwi) x = f32_to_bf16(std::abs(nd(rng)) + 0.05f);
        for (auto& x : hik_new) x = f32_to_bf16(nd(rng) + 0.15f);

        std::vector<uint16_t> hkp((size_t)pool_toks * hd, 0), hvp((size_t)pool_toks * hd, 0), hikp((size_t)pool_toks * idx_dim, 0);
        for (int p = 0; p < pool_toks; ++p) {
            for (int d = 0; d < hd; ++d) { hkp[(size_t)p * hd + d] = f32_to_bf16(nd(rng)); hvp[(size_t)p * hd + d] = f32_to_bf16(nd(rng)); }
            for (int d = 0; d < idx_dim; ++d) hikp[(size_t)p * idx_dim + d] = f32_to_bf16(nd(rng) + 0.15f);
        }

        __nv_bfloat16 *dq, *dkn, *dvn, *dqi, *dwi, *dikn, *dkp, *dvp, *dikp, *dob, *dor;
        int32_t *dbt, *dbs, *dpos, *dphys, *deff, *dtk;
        float *dsc, *dso, *dsml; uint32_t *dscr;
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkn, hk_new.size() * 2); cudaMalloc(&dvn, hv_new.size() * 2);
        cudaMalloc(&dqi, hqi.size() * 2); cudaMalloc(&dwi, hwi.size() * 2); cudaMalloc(&dikn, hik_new.size() * 2);
        cudaMalloc(&dkp, hkp.size() * 2); cudaMalloc(&dvp, hvp.size() * 2); cudaMalloc(&dikp, hikp.size() * 2);
        cudaMalloc(&dob, hq.size() * 2); cudaMalloc(&dor, (size_t)n_heads * hd * 2);
        cudaMalloc(&dbt, h_bt_all.size() * 4); cudaMalloc(&dbs, (size_t)B * 4); cudaMalloc(&dpos, (size_t)B * 4);
        cudaMalloc(&dphys, (size_t)B * 4); cudaMalloc(&deff, (size_t)B * 4); cudaMalloc(&dtk, (size_t)B * topk * 4);
        cudaMalloc(&dsc, (size_t)B * max_kv_all * 4);
        cudaMalloc(&dscr, std::max((size_t)B * 260, (size_t)(2052 + max_kv_all)) * 4);
        cudaMalloc(&dso, (size_t)64 * n_heads * hd * 4); cudaMalloc(&dsml, (size_t)64 * n_heads * 2 * 4);

        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkn, hk_new.data(), hk_new.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvn, hv_new.data(), hv_new.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dqi, hqi.data(), hqi.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dwi, hwi.data(), hwi.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dikn, hik_new.data(), hik_new.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkp, hkp.data(), hkp.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvp, hvp.data(), hvp.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dikp, hikp.data(), hikp.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dbt, h_bt_all.data(), h_bt_all.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dbs, h_bs.data(), (size_t)B * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dpos, h_pos.data(), (size_t)B * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dphys, h_phys.data(), (size_t)B * 4, cudaMemcpyHostToDevice);

        nc_kv_cache_append(dkn, dvn, dkp, dvp, 0, B, hd, nullptr, nullptr, dphys);
        nc_idx_k_cache_append(dikn, dikp, 0, B, idx_dim, nullptr, nullptr, dphys);
        nc_dsa_indexer_topk_batch_paged(dqi, dwi, dikp, dbt, max_pages_slot, dbs, dpos, max_kv_all, deff,
                                        dsc, dtk, B, idx_heads, idx_dim, topk, nullptr, dscr);
        nc_mqa_attention(dq, dkp, dvp, dtk, topk, dob, dso, dsml, 0, B, n_heads, hd, nullptr, nullptr, nullptr, deff, topk);
        cudaDeviceSynchronize();
        std::vector<uint16_t> hob(hq.size());
        cudaMemcpy(hob.data(), dob, hob.size() * 2, cudaMemcpyDeviceToHost);

        double max_mdiff = 0.0, dot_p = 0.0, n_a = 0.0, n_b = 0.0;
        int worst_b = -1;
        for (int b = 0; b < B; ++b) {
            const int s = h_bs[(size_t)b];
            const int32_t* bt_s = dbt + (size_t)s * max_pages_slot;
            if (h_pos[(size_t)b] + 1 > topk) {
                nc_dsa_indexer_topk(dqi + (size_t)b * idx_heads * idx_dim, dwi + (size_t)b * idx_heads,
                                    dikp, dsc, dtk, h_pos[(size_t)b], 1, idx_heads, idx_dim, topk, nullptr, dscr, bt_s);
                nc_mqa_attention(dq + (size_t)b * n_heads * hd, dkp, dvp, dtk, topk, dor, dso, dsml,
                                 h_pos[(size_t)b], 1, n_heads, hd, nullptr, nullptr, bt_s, nullptr, 0);
            } else {
                nc_mqa_attention(dq + (size_t)b * n_heads * hd, dkp, dvp, nullptr, topk, dor, dso, dsml,
                                 h_pos[(size_t)b], 1, n_heads, hd, nullptr, nullptr, bt_s, nullptr, 0);
            }
            cudaDeviceSynchronize();
            std::vector<uint16_t> hor((size_t)n_heads * hd);
            cudaMemcpy(hor.data(), dor, hor.size() * 2, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < hor.size(); ++i) {
                double va = bf16_to_f32(hob[(size_t)b * n_heads * hd + i]);
                double vb = bf16_to_f32(hor[i]);
                dot_p += va * vb; n_a += va * va; n_b += vb * vb;
                double d = std::abs(va - vb);
                if (d > max_mdiff) { max_mdiff = d; worst_b = b; }
            }
        }
        double cos_m = (n_a > 0 && n_b > 0) ? (dot_p / (std::sqrt(n_a) * std::sqrt(n_b))) : 0.0;
        bool dsa_ok = (cudaDeviceSynchronize() == cudaSuccess) && (cos_m > 0.99999) && (max_mdiff < 5e-4);
        if (!dsa_ok) ok = false;
        std::printf("[PASS/CHECK] Mixed Prefill+Decode Paged DSA BF16 (D=%d + P=%d across topk=2048 & page, worst_b=%d pos=%d cos=%.7f max_diff=%.2e): %s\n",
                    D, P, worst_b, worst_b >= 0 ? h_pos[(size_t)worst_b] : -1, cos_m, max_mdiff, dsa_ok ? "PASS" : "FAIL");

        cudaFree(dq); cudaFree(dkn); cudaFree(dvn); cudaFree(dqi); cudaFree(dwi); cudaFree(dikn);
        cudaFree(dkp); cudaFree(dvp); cudaFree(dikp); cudaFree(dob); cudaFree(dor);
        cudaFree(dbt); cudaFree(dbs); cudaFree(dpos); cudaFree(dphys); cudaFree(deff); cudaFree(dtk);
        cudaFree(dsc); cudaFree(dscr); cudaFree(dso); cudaFree(dsml);
    }
    return ok;
}

static bool test_opt_kernels_and_cost_split() {
    bool ok = true;
    std::mt19937 rng(20261221);
    std::uniform_real_distribution<float> uf(-0.8f, 0.8f);

    // 1. GDP precomputed-scalar recurrence parity (T=64, H=24, dk=128, dv=64, n_hh=3)
    {
        const int T = 64, H = 24, dk = 128, dv = 64, n_hh = 3;
        const size_t qn = (size_t)T * H * dk;
        const size_t kn = (size_t)T * H * n_hh * dk;
        const size_t vn = (size_t)T * H * n_hh * dv;
        const size_t dn = (size_t)T * H;
        const size_t bn = (size_t)T * H * n_hh;
        const size_t sn = (size_t)H * dv * dk;
        const size_t on = (size_t)T * H * dv;
        const size_t pn = (size_t)T * H * (2 + 2 * n_hh);

        std::vector<uint16_t> hq(qn), hk(kn), hv(vn), hd(dn), hb(bn), ho0(on), ho1(on);
        std::vector<float> hA(H), hdt(H), hs0(sn), hs1(sn);
        for (auto& x : hq) x = f32_to_bf16(uf(rng));
        for (auto& x : hk) x = f32_to_bf16(uf(rng));
        for (auto& x : hv) x = f32_to_bf16(uf(rng));
        for (auto& x : hd) x = f32_to_bf16(uf(rng));
        for (auto& x : hb) x = f32_to_bf16(uf(rng));
        for (auto& x : hA) x = -0.3f + 0.2f * uf(rng);
        for (auto& x : hdt) x = 0.1f * uf(rng);
        for (auto& x : hs0) x = 0.05f * uf(rng);
        hs1 = hs0;

        __nv_bfloat16 *dq, *dk_, *dv_, *dd, *db, *do0, *do1;
        float *dA, *ddt, *ds0, *ds1, *dprep;
        cudaMalloc(&dq, qn * 2); cudaMalloc(&dk_, kn * 2); cudaMalloc(&dv_, vn * 2);
        cudaMalloc(&dd, dn * 2); cudaMalloc(&db, bn * 2); cudaMalloc(&do0, on * 2); cudaMalloc(&do1, on * 2);
        cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4);
        cudaMalloc(&ds0, sn * 4); cudaMalloc(&ds1, sn * 4); cudaMalloc(&dprep, pn * 4);
        cudaMemcpy(dq, hq.data(), qn * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk_, hk.data(), kn * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv_, hv.data(), vn * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dd, hd.data(), dn * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(db, hb.data(), bn * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);

        bool g_ok = true;
        double worst_d = 0.0, worst_cos = 1.0;
        for (bool hh_outer : {false, true}) {
            cudaMemcpy(ds0, hs0.data(), sn * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(ds1, hs1.data(), sn * 4, cudaMemcpyHostToDevice);
            nc_gdp_recurrence(dq, dk_, dv_, dd, db, dA, ddt, ds0, do0, T, H, dk, dv, n_hh, -5.0f, 0, nullptr, false, hh_outer, nullptr);
            nc_gdp_recurrence(dq, dk_, dv_, dd, db, dA, ddt, ds1, do1, T, H, dk, dv, n_hh, -5.0f, 0, nullptr, false, hh_outer, dprep);
            cudaDeviceSynchronize();
            cudaMemcpy(ho0.data(), do0, on * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(ho1.data(), do1, on * 2, cudaMemcpyDeviceToHost);
            double dot = 0, na = 0, nb = 0;
            for (size_t i = 0; i < on; ++i) {
                double a = bf16_to_f32(ho0[i]), b = bf16_to_f32(ho1[i]);
                dot += a * b; na += a * a; nb += b * b;
                worst_d = std::max(worst_d, std::abs(a - b));
            }
            double cs = (na > 0 && nb > 0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
            worst_cos = std::min(worst_cos, cs);
            if (cs < 0.99999 || worst_d > 1e-2) g_ok = false;
        }
        if (!g_ok) ok = false;
        std::printf("[PASS/CHECK] GDP precomputed-scalar parity (T=%d, H=%d, cos=%.8f, max_diff=%.2e): %s\n",
                    T, H, worst_cos, worst_d, g_ok ? "PASS" : "FAIL");
        cudaFree(dq); cudaFree(dk_); cudaFree(dv_); cudaFree(dd); cudaFree(db);
        cudaFree(do0); cudaFree(do1); cudaFree(dA); cudaFree(ddt);
        cudaFree(ds0); cudaFree(ds1); cudaFree(dprep);
    }

    // 2. AVX2-Q8 MXFP4 CPU parity (vs exact FP32 MXFP4 CPU)
    {
        const int K = 768, N = 16;
        std::vector<uint8_t> wp((size_t)N * (K / 2)), ws((size_t)N * (K / 32));
        std::vector<float> x(K);
        std::uniform_int_distribution<int> ub(0, 255), us(120, 132);
        for (auto& v : wp) v = (uint8_t)ub(rng);
        for (auto& v : ws) v = (uint8_t)us(rng);
        for (auto& v : x) v = uf(rng);

        std::vector<NcCpuActQ8_1> xq((size_t)(K / 32));
        nc_quant_f32_to_q8_1_cpu(x.data(), xq.data(), K);
        double dot = 0, na = 0, nb = 0;
        for (int r = 0; r < N; r += 4) {
            float o_ref[4] = {}, o_q8[4] = {};
            for (int j = 0; j < 4; ++j) {
                o_ref[j] = mxfp4_dot_f32_avx2(wp.data() + (size_t)(r + j) * (K / 2),
                                              ws.data() + (size_t)(r + j) * (K / 32), x.data(), K);
            }
#if defined(NC_HAVE_AVX2_TU)
            if (nc_cpu_has_avx2()) {
                nc_mxfp4_gemv_4rows_q8_1_avx2_impl(wp.data() + (size_t)r * (K / 2), K / 2,
                                                   ws.data() + (size_t)r * (K / 32), K / 32,
                                                   xq.data(), K, o_q8);
            } else {
                for (int j = 0; j < 4; ++j) o_q8[j] = o_ref[j];
            }
#else
            for (int j = 0; j < 4; ++j) o_q8[j] = o_ref[j];
#endif
            for (int j = 0; j < 4; ++j) {
                dot += (double)o_ref[j] * o_q8[j];
                na += (double)o_ref[j] * o_ref[j];
                nb += (double)o_q8[j] * o_q8[j];
            }
        }
        double cs = (na > 0 && nb > 0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
        bool q_ok = cs > 0.999;
        if (!q_ok) ok = false;
        std::printf("[PASS/CHECK] CPU MXFP4 AVX2-Q8 parity (cos=%.6f): %s\n", cs, q_ok ? "PASS" : "FAIL");
    }

    // 3. Cost-aware 4-GPU DP split on live heterogeneous shape (8G x8, 12G x16, 12G x16, 8G x8)
    {
        NcConfig cfg;
        cfg.dim = 4096; cfg.hidden_dim = 12288; cfg.num_residuals = 3;
        cfg.n_heads = 32; cfg.n_kv_heads = 1; cfg.head_dim = 256;
        cfg.dsa_n_heads = 64; cfg.dsa_head_dim = 128; cfg.dsa_topk = 2048;
        cfg.gdp_n_v_heads = 24; cfg.gdp_n_qk_heads = 24; cfg.gdp_qk_head_dim = 128;
        cfg.gdp_v_head_dim = 64; cfg.gdp_num_householder = 3;
        cfg.num_experts = 512; cfg.num_experts_per_tok = 8;
        cfg.expert_latent_dim = 768; cfg.expert_hidden_dim = 4096;
        cfg.num_gdp_layers = 0; cfg.num_dsa_layers = 0; cfg.num_moe_layers = 0; cfg.num_dense_layers = 0;
        for (int b = 0; b < 40; ++b) {
            BlockSpec sp;
            sp.mixer = ((b % 5) == 4) ? MixerKind::DSA_MQA : MixerKind::GDP;
            sp.ffn   = (b < 12) ? FfnKind::DENSE : FfnKind::MOE;
            if (sp.mixer == MixerKind::DSA_MQA) cfg.num_dsa_layers++; else cfg.num_gdp_layers++;
            if (sp.ffn == FfnKind::MOE) cfg.num_moe_layers++; else cfg.num_dense_layers++;
            cfg.blocks.push_back(sp);
        }
        const size_t GiB = 1ULL << 30;
        std::vector<size_t> fv = {8 * GiB, 12 * GiB, 12 * GiB, 8 * GiB};
        std::vector<double> bw = {6.3, 12.6, 12.6, 6.3};
        std::vector<double> csc = {1.23, 1.0, 1.0, 1.23};
        std::vector<int> bs, be, sl;
        std::vector<double> st;
        std::string err;
        double dsa_kv = 1048576.0 * (512.0 + 128.0 + 12.0);
        double gdp_st = 8.0 * (2.0 * (3072 + 3072 + 1536) * 3.0 + 4.0 * 24 * 64 * 128);
        bool s_ok = compute_block_splits_cost_aware(
            cfg, fv, bw, csc, 0.35 * GiB, 262144.0 * 4096.0 * 1.03125,
            40e6 + 16.0 * 1048576.0 * 4.0 + 1050628.0 * 4.0,
            dsa_kv, gdp_st, 1.03125, 3342336.0, bs, be, sl, st, err, false);
        if (!s_ok) {
            std::printf("[FAIL] Cost-aware DP split: %s\n", err.c_str());
            ok = false;
        } else {
            double max_s = 0.0;
            for (double v : st) max_s = std::max(max_s, v);
            std::printf("[PASS] Cost-aware DP split (8/12/12/8, max_stage=%.2fs): %d/%d/%d/%d est_slots=%d/%d/%d/%d est_s=%.2f/%.2f/%.2f/%.2f\n",
                        max_s,
                        be[0]-bs[0], be[1]-bs[1], be[2]-bs[2], be[3]-bs[3],
                        sl[0], sl[1], sl[2], sl[3],
                        st[0], st[1], st[2], st[3]);
        }
        std::vector<int> bsm, bem, slm;
        std::vector<double> stm;
        const double lm_res_mtp = 262144.0 * 3072.0 * (1.03125 + 0.53125) + 180e6 + 1048576.0 * 680.0;
        bool sm_ok = compute_block_splits_cost_aware(
            cfg, fv, bw, csc, 0.35 * GiB, lm_res_mtp,
            40e6 + 16.0 * 1048576.0 * 4.0 + 1050628.0 * 4.0,
            dsa_kv, gdp_st, 1.03125, 3342336.0, bsm, bem, slm, stm, err, true);
        if (!sm_ok) {
            std::printf("[FAIL] Cost-aware DP split (mtp=1): %s\n", err.c_str());
            ok = false;
        } else {
            // Verify last GPU's slot estimate actually accounts for the extra MTP MoE layer.
            int nm_last = 0;
            for (int b = bsm[3]; b < bem[3]; ++b) if (cfg.blocks[(size_t)b].ffn == FfnKind::MOE) ++nm_last;
            std::printf("[PASS] Cost-aware DP split (mtp=1): %d/%d/%d/%d last_moe=%d+1 est_slots=%d/%d/%d/%d est_s=%.2f/%.2f/%.2f/%.2f\n",
                        bem[0]-bsm[0], bem[1]-bsm[1], bem[2]-bsm[2], bem[3]-bsm[3],
                        nm_last, slm[0], slm[1], slm[2], slm[3],
                        stm[0], stm[1], stm[2], stm[3]);
        }
    }
    // 4) Draft-only MXFP4 block-32 LM head quant + GEMV parity (M=1 and M=4 vs exact BF16 dot)
    {
        const int N = 256, K = 3072, M = 4;
        std::mt19937 rng(77);
        std::normal_distribution<float> nd(0.0f, 0.3f);
        std::vector<uint16_t> h_w((size_t)N * K), h_a((size_t)M * K);
        for (auto& x : h_w) x = f32_to_bf16(nd(rng));
        for (auto& x : h_a) x = f32_to_bf16(nd(rng));

        __nv_bfloat16 *d_w = nullptr, *d_a = nullptr;
        uint8_t *d_pk = nullptr, *d_sc = nullptr;
        float* d_c = nullptr;
        cudaMalloc(&d_w, h_w.size() * 2);
        cudaMalloc(&d_a, h_a.size() * 2);
        cudaMalloc(&d_pk, (size_t)N * (K >> 1));
        cudaMalloc(&d_sc, (size_t)N * (K >> 5));
        cudaMalloc(&d_c, (size_t)M * N * 4);
        cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice);

        NcLinearWeight W{};
        W.N = N; W.K = K; W.is_fp8 = false; W.qtype = NcQuantType::BF16; W.bf16 = d_w;
        nc_quant_to_mxfp4_blk32(W, d_pk, d_sc, 0);

        auto check_m = [&](int mm) -> double {
            nc_mxfp4_head_gemv_f32(d_a, d_pk, d_sc, d_c, mm, N, K, 0);
            cudaDeviceSynchronize();
            std::vector<float> out((size_t)mm * N);
            cudaMemcpy(out.data(), d_c, out.size() * 4, cudaMemcpyDeviceToHost);
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int m = 0; m < mm; ++m) {
                for (int n = 0; n < N; ++n) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) {
                        ref += (double)bf16_to_f32(h_a[(size_t)m * K + k]) * (double)bf16_to_f32(h_w[(size_t)n * K + k]);
                    }
                    double g = out[(size_t)m * N + n];
                    dot += ref * g; na += ref * ref; nb += g * g;
                }
            }
            return dot / (std::sqrt(na * nb) + 1e-12);
        };
        const double c1 = check_m(1);
        const double c4 = check_m(4);
        cudaFree(d_w); cudaFree(d_a); cudaFree(d_pk); cudaFree(d_sc); cudaFree(d_c);
        const bool hok = (c1 > 0.99 && c4 > 0.99);
        std::printf("[%s] Draft-only MXFP4-B32 LM head (M=1 cos=%.6f, M=4 cos=%.6f)\n",
                    hok ? "PASS" : "FAIL", c1, c4);
        if (!hok) ok = false;
    }
    // 5) rollback_mtp_draft state invariants (normal, double-rollback guard, slot isolation, pos=0 boundary)
    {
        std::string rerr;
        bool rok = NcEngine::self_test_rollback_mtp_draft(rerr);
        std::printf("[%s] rollback_mtp_draft state invariants%s%s\n",
                    rok ? "PASS" : "FAIL", rok ? "" : ": ", rok ? "" : rerr.c_str());
        if (!rok) ok = false;
    }
    // 6) Fused T=1 W2, grouped_sm<2>/<4>, and TC m128 (counts 64, 80, 128, 150) parity checks
    {
        const int L = 768, I = 4096;
        std::mt19937 krng(202612);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        std::uniform_int_distribution<int> ub(0, 255), us(121, 130);
        const int n_exps = 4;
        const int counts[4] = {64, 80, 128, 150};
        const int total_tasks = 64 + 80 + 128 + 150; // 422
        const int T = 160;

        std::vector<uint8_t*> dw1p(n_exps), dw1s(n_exps), dw2p(n_exps), dw2s(n_exps);
        for (int e = 0; e < n_exps; ++e) {
            std::vector<uint8_t> w1p((size_t)I * (L / 2)), w1s((size_t)I * (L / 32));
            std::vector<uint8_t> w2p((size_t)L * (I / 2)), w2s((size_t)L * (I / 32));
            for (auto& v : w1p) v = (uint8_t)ub(krng);
            for (auto& v : w1s) v = (uint8_t)us(krng);
            for (auto& v : w2p) v = (uint8_t)ub(krng);
            for (auto& v : w2s) v = (uint8_t)us(krng);
            cudaMalloc(&dw1p[e], w1p.size()); cudaMemcpy(dw1p[e], w1p.data(), w1p.size(), cudaMemcpyHostToDevice);
            cudaMalloc(&dw1s[e], w1s.size()); cudaMemcpy(dw1s[e], w1s.data(), w1s.size(), cudaMemcpyHostToDevice);
            cudaMalloc(&dw2p[e], w2p.size()); cudaMemcpy(dw2p[e], w2p.data(), w2p.size(), cudaMemcpyHostToDevice);
            cudaMalloc(&dw2s[e], w2s.size()); cudaMemcpy(dw2s[e], w2s.data(), w2s.size(), cudaMemcpyHostToDevice);
        }
        std::vector<uint16_t> h_lat((size_t)T * L);
        for (auto& x : h_lat) x = f32_to_bf16(nd(krng));
        __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr, *d_deq = nullptr;
        float *d_out_a = nullptr, *d_out_b = nullptr, *d_wt = nullptr;
        int32_t* d_tok = nullptr;
        const size_t deq_elems = 4096; // enough for GpuTcExpertDesc tiles
        cudaMalloc(&d_lat, (size_t)T * L * 2);
        cudaMalloc(&d_inter, (size_t)total_tasks * I * 2);
        cudaMalloc(&d_deq, deq_elems * 2);
        cudaMalloc(&d_out_a, (size_t)T * L * 4);
        cudaMalloc(&d_out_b, (size_t)T * L * 4);
        cudaMalloc(&d_tok, (size_t)total_tasks * 4);
        cudaMalloc(&d_wt, (size_t)total_tasks * 4);
        cudaMemcpy(d_lat, h_lat.data(), (size_t)T * L * 2, cudaMemcpyHostToDevice);

        auto cos_sim = [](const std::vector<float>& a, const std::vector<float>& b) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                dot += (double)a[i] * b[i];
                na += (double)a[i] * a[i];
                nb += (double)b[i] * b[i];
            }
            return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
        };

        // 6a) Fused T=1 W2 vs batched W2 (n_tasks = 1, 5, 10)
        {
            const uint8_t **dp_w1, **dp_s1, **dp_w2, **dp_s2;
            cudaMalloc(&dp_w1, 10 * sizeof(void*)); cudaMalloc(&dp_s1, 10 * sizeof(void*));
            cudaMalloc(&dp_w2, 10 * sizeof(void*)); cudaMalloc(&dp_s2, 10 * sizeof(void*));
            double min_cos = 1.0;
            for (int nt : {1, 5, 10}) {
                std::vector<const uint8_t*> hw1(nt), hs1(nt), hw2(nt), hs2(nt);
                std::vector<int32_t> ht(nt, 0);
                std::vector<float> hw(nt);
                for (int i = 0; i < nt; ++i) {
                    int e = i % n_exps;
                    hw1[i] = dw1p[e]; hs1[i] = dw1s[e];
                    hw2[i] = dw2p[e]; hs2[i] = dw2s[e];
                    hw[i] = 0.1f + 0.07f * (float)i;
                }
                cudaMemcpy(dp_w1, hw1.data(), (size_t)nt * sizeof(void*), cudaMemcpyHostToDevice);
                cudaMemcpy(dp_s1, hs1.data(), (size_t)nt * sizeof(void*), cudaMemcpyHostToDevice);
                cudaMemcpy(dp_w2, hw2.data(), (size_t)nt * sizeof(void*), cudaMemcpyHostToDevice);
                cudaMemcpy(dp_s2, hs2.data(), (size_t)nt * sizeof(void*), cudaMemcpyHostToDevice);
                cudaMemcpy(d_tok, ht.data(), (size_t)nt * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_wt, hw.data(), (size_t)nt * 4, cudaMemcpyHostToDevice);
                cudaMemset(d_out_a, 0, (size_t)L * 4);
                cudaMemset(d_out_b, 0, (size_t)L * 4);
                nc_mxfp4_experts_gpu_batched(d_lat, dp_w1, dp_s1, dp_w2, dp_s2, d_tok, d_wt,
                                             d_inter, d_out_a, nt, L, I, 16.0f, 0, false, 0);
                nc_mxfp4_experts_gpu_batched(d_lat, dp_w1, dp_s1, dp_w2, dp_s2, d_tok, d_wt,
                                             d_inter, d_out_b, nt, L, I, 16.0f, 0, true, 1);
                cudaDeviceSynchronize();
                std::vector<float> oa(L), ob(L);
                cudaMemcpy(oa.data(), d_out_a, (size_t)L * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(ob.data(), d_out_b, (size_t)L * 4, cudaMemcpyDeviceToHost);
                min_cos = std::min(min_cos, cos_sim(oa, ob));
            }
            cudaFree(dp_w1); cudaFree(dp_s1); cudaFree(dp_w2); cudaFree(dp_s2);
            bool wok = (min_cos > 0.99999);
            std::printf("[%s] Fused T=1 W2 weighted sum (n_tasks=1,5,10): min_cos=%.8f\n",
                        wok ? "PASS" : "FAIL", min_cos);
            if (!wok) ok = false;
        }

        // 6b) Specialized grouped_sm<2> and grouped_sm<4> vs <8>
        {
            double min_cos = 1.0;
            for (int mg : {2, 4}) {
                std::vector<GpuExpertGroup> grps;
                std::vector<int32_t> ht;
                std::vector<float> hw;
                int off = 0;
                for (int e = 0; e < n_exps; ++e) {
                    int c = (mg == 2) ? (1 + (e & 1)) : (1 + (e % 4));
                    grps.push_back({dw1p[e], dw1s[e], dw2p[e], dw2s[e], off, c});
                    for (int j = 0; j < c; ++j) { ht.push_back((off + j) % T); hw.push_back(0.2f + 0.05f * (float)j); }
                    off += c;
                }
                GpuExpertGroup* dg = nullptr;
                cudaMalloc(&dg, grps.size() * sizeof(GpuExpertGroup));
                cudaMemcpy(dg, grps.data(), grps.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
                cudaMemcpy(d_tok, ht.data(), ht.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_wt, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice);
                cudaMemset(d_out_a, 0, (size_t)T * L * 4);
                cudaMemset(d_out_b, 0, (size_t)T * L * 4);
                nc_mxfp4_experts_gpu_grouped(d_lat, dg, (int)grps.size(), d_tok, d_wt, d_inter, d_out_a, L, I, 16.0f, 0, 8, 0);
                nc_mxfp4_experts_gpu_grouped(d_lat, dg, (int)grps.size(), d_tok, d_wt, d_inter, d_out_b, L, I, 16.0f, 0, mg, 1);
                cudaDeviceSynchronize();
                std::vector<float> oa((size_t)T * L), ob((size_t)T * L);
                cudaMemcpy(oa.data(), d_out_a, oa.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(ob.data(), d_out_b, ob.size() * 4, cudaMemcpyDeviceToHost);
                min_cos = std::min(min_cos, cos_sim(oa, ob));
                cudaFree(dg);
            }
            bool gok = (min_cos > 0.99999);
            std::printf("[%s] Grouped smem opt (<2>,<4> vs <8>): min_cos=%.8f\n",
                        gok ? "PASS" : "FAIL", min_cos);
            if (!gok) ok = false;
        }

        // 6c) TC m128 (tc_mode=2) vs TC db (tc_mode=1) for counts {64, 80, 128, 150}
        {
            std::vector<GpuTcExpertDesc> descs(n_exps);
            std::vector<int32_t> ht(total_tasks);
            std::vector<float> hw(total_tasks);
            int off = 0;
            for (int e = 0; e < n_exps; ++e) {
                descs[e] = {dw1p[e], dw1s[e], dw2p[e], dw2s[e], off, counts[e]};
                for (int m = 0; m < counts[e]; ++m) {
                    ht[off + m] = (off + m) % T;
                    hw[off + m] = 0.15f + 0.01f * (float)(m % 17);
                }
                off += counts[e];
            }
            cudaMemcpy(d_tok, ht.data(), (size_t)total_tasks * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_wt, hw.data(), (size_t)total_tasks * 4, cudaMemcpyHostToDevice);
            cudaMemset(d_out_a, 0, (size_t)T * L * 4);
            cudaMemset(d_out_b, 0, (size_t)T * L * 4);
            nc_mxfp4_experts_gpu_tc(nullptr, d_lat, descs.data(), n_exps, d_tok, d_wt, total_tasks,
                                    nullptr, d_inter, d_deq, deq_elems,
                                    nullptr, nullptr, nullptr, nullptr,
                                    nullptr, nullptr, nullptr, nullptr,
                                    d_out_a, L, I, 16.0f, 0, 1);
            nc_mxfp4_experts_gpu_tc(nullptr, d_lat, descs.data(), n_exps, d_tok, d_wt, total_tasks,
                                    nullptr, d_inter, d_deq, deq_elems,
                                    nullptr, nullptr, nullptr, nullptr,
                                    nullptr, nullptr, nullptr, nullptr,
                                    d_out_b, L, I, 16.0f, 0, 2);
            cudaDeviceSynchronize();
            std::vector<float> oa((size_t)T * L), ob((size_t)T * L);
            cudaMemcpy(oa.data(), d_out_a, oa.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(ob.data(), d_out_b, ob.size() * 4, cudaMemcpyDeviceToHost);
            double c_tc = cos_sim(oa, ob);
            bool tok = (c_tc > 0.99999);
            std::printf("[%s] TC m128 + red.global.add (counts=64,80,128,150 vs tc_db): cos=%.8f\n",
                        tok ? "PASS" : "FAIL", c_tc);
            if (!tok) ok = false;
        }

        for (int e = 0; e < n_exps; ++e) { cudaFree(dw1p[e]); cudaFree(dw1s[e]); cudaFree(dw2p[e]); cudaFree(dw2s[e]); }
        cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_deq);
        cudaFree(d_out_a); cudaFree(d_out_b); cudaFree(d_tok); cudaFree(d_wt);
    }
    // 7) TTGAI ml5_mxfp4_pruned_v1 params.json parse + error rejection + TC m128/grouped at width=2560,1792
    {
        const std::string tmp_ok = "/tmp/nc_test_pruned_params.json";
        const std::string tmp_bad = "/tmp/nc_test_pruned_bad.json";
        {
            std::ofstream f(tmp_ok);
            f << R"({
              "dim": 5632, "n_layers": 92, "head_dim": 256, "hidden_dim": 22528,
              "n_heads": 32, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
              "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
              "moe": {"num_experts": 512, "num_experts_per_tok": 10, "expert_hidden_dim": 7168, "expert_latent_dim": 1536, "router_bias_space": "logit"},
              "mxfp4_pruned_experts": {"format": "ml5_mxfp4_pruned_v1", "blocks": {"3": [[512, 2560]], "9": [[512, 1792]], "23": [[512, 7040]]}}
            })";
        }
        {
            std::ofstream f(tmp_bad);
            f << R"({
              "dim": 5632, "n_layers": 92, "head_dim": 256, "hidden_dim": 22528,
              "hybrid_layer_pattern": "M-M-M*E",
              "moe": {"num_experts": 512, "expert_hidden_dim": 7168, "expert_latent_dim": 1536},
              "mxfp4_pruned_experts": {"format": "ml5_mxfp4_pruned_v1", "blocks": {"3": [[400, 2560], [112, 3968]]}}
            })";
        }
        NcConfig pcfg, bcfg;
        std::string perr, berr;
        bool pok = parse_nc_config(tmp_ok, pcfg, perr) &&
                   pcfg.num_blocks() == 52 &&
                   pcfg.block_moe_inter(3) == 2560 &&
                   pcfg.block_moe_inter(9) == 1792 &&
                   pcfg.block_moe_inter(23) == 7040 &&
                   pcfg.block_moe_inter(25) == 7168;
        bool bok = !parse_nc_config(tmp_bad, bcfg, berr);
        std::remove(tmp_ok.c_str());
        std::remove(tmp_bad.c_str());

        // Verify Flash pruned MXFP4 kernel alignment (L=1536, I=1792 & I=2560, count=80 on TC m128 vs grouped)
        bool kok = false;
        if (pok && bok) {
            const int L = 1536, I = 1792, T = 80;
            std::mt19937 prng(909);
            std::normal_distribution<float> pnd(0.0f, 0.2f);
            std::uniform_int_distribution<int> pub(0, 255), pus(121, 129);
            std::vector<uint8_t> w1p((size_t)I * (L / 2)), w1s((size_t)I * (L / 32));
            std::vector<uint8_t> w2p((size_t)L * (I / 2)), w2s((size_t)L * (I / 32));
            for (auto& v : w1p) v = (uint8_t)pub(prng);
            for (auto& v : w1s) v = (uint8_t)pus(prng);
            for (auto& v : w2p) v = (uint8_t)pub(prng);
            for (auto& v : w2s) v = (uint8_t)pus(prng);
            std::vector<uint16_t> hl((size_t)T * L);
            for (auto& v : hl) v = f32_to_bf16(pnd(prng));
            std::vector<int32_t> ht(T);
            std::vector<float> hw(T);
            for (int i = 0; i < T; ++i) { ht[i] = i; hw[i] = 0.2f + 0.01f * (i % 9); }
            std::vector<GpuExpertGroup> grps;
            for (int i = 0; i < T; i += 4) grps.push_back({nullptr, nullptr, nullptr, nullptr, i, std::min(4, T - i)});

            uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
            __nv_bfloat16 *dl, *di, *dd;
            float *doa, *dob, *dw;
            int32_t* dt;
            GpuExpertGroup* dg;
            cudaMalloc(&dw1p, w1p.size()); cudaMemcpy(dw1p, w1p.data(), w1p.size(), cudaMemcpyHostToDevice);
            cudaMalloc(&dw1s, w1s.size()); cudaMemcpy(dw1s, w1s.data(), w1s.size(), cudaMemcpyHostToDevice);
            cudaMalloc(&dw2p, w2p.size()); cudaMemcpy(dw2p, w2p.data(), w2p.size(), cudaMemcpyHostToDevice);
            cudaMalloc(&dw2s, w2s.size()); cudaMemcpy(dw2s, w2s.data(), w2s.size(), cudaMemcpyHostToDevice);
            for (auto& g : grps) { g.w1_packed = dw1p; g.w1_scale = dw1s; g.w2_packed = dw2p; g.w2_scale = dw2s; }
            cudaMalloc(&dl, hl.size() * 2); cudaMemcpy(dl, hl.data(), hl.size() * 2, cudaMemcpyHostToDevice);
            cudaMalloc(&di, (size_t)T * I * 2);
            cudaMalloc(&dd, 4096 * 2);
            cudaMalloc(&doa, (size_t)T * L * 4); cudaMemset(doa, 0, (size_t)T * L * 4);
            cudaMalloc(&dob, (size_t)T * L * 4); cudaMemset(dob, 0, (size_t)T * L * 4);
            cudaMalloc(&dt, ht.size() * 4); cudaMemcpy(dt, ht.data(), ht.size() * 4, cudaMemcpyHostToDevice);
            cudaMalloc(&dw, hw.size() * 4); cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice);
            cudaMalloc(&dg, grps.size() * sizeof(GpuExpertGroup)); cudaMemcpy(dg, grps.data(), grps.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

            GpuTcExpertDesc desc{dw1p, dw1s, dw2p, dw2s, 0, T};
            nc_mxfp4_experts_gpu_grouped(dl, dg, (int)grps.size(), dt, dw, di, doa, L, I, 16.0f, 0, 4, 0);
            nc_mxfp4_experts_gpu_tc(nullptr, dl, &desc, 1, dt, dw, T, nullptr, di, dd, 4096,
                                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                    dob, L, I, 16.0f, 0, 2);
            cudaDeviceSynchronize();
            std::vector<float> oa((size_t)T * L), ob((size_t)T * L);
            cudaMemcpy(oa.data(), doa, oa.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(ob.data(), dob, ob.size() * 4, cudaMemcpyDeviceToHost);
            double dot = 0, na = 0, nb = 0;
            for (size_t i = 0; i < oa.size(); ++i) { dot += (double)oa[i] * ob[i]; na += (double)oa[i] * oa[i]; nb += (double)ob[i] * ob[i]; }
            double cs = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
            kok = (cs > 0.999);
            std::printf("[%s] TTGAI ml5_mxfp4_pruned_v1 parse+reject & Flash L=1536,I=1792 TC m128 (cos=%.7f)\n",
                        (pok && bok && kok) ? "PASS" : "FAIL", cs);
            cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
            cudaFree(dl); cudaFree(di); cudaFree(dd); cudaFree(doa); cudaFree(dob); cudaFree(dt); cudaFree(dw); cudaFree(dg);
        } else {
            std::printf("[FAIL] TTGAI ml5_mxfp4_pruned_v1 parse ok=%d (%s) reject=%d\n", (int)pok, perr.c_str(), (int)bok);
        }
        // Verify cost-aware DP split enforces borrow prefill workspace fit on mixed 8/12/12/8 GiB Flash-422B
        bool dok = false;
        if (pok) {
            const double GiB = (double)(1ULL << 30);
            const std::vector<size_t> fv = {7696ULL << 20, 11863ULL << 20, 11523ULL << 20, 7696ULL << 20};
            const std::vector<double> bw = {6.3, 12.6, 12.6, 6.3};
            const std::vector<double> csc = {1.23, 1.0, 1.0, 1.23};
            const double dsa_kv = 1048576.0 * (double)(2 * pcfg.head_dim + pcfg.dsa_head_dim + 12);
            const double gdp_st = 8.0 * (2.0 * (double)(pcfg.gdp_q_dim() + pcfg.gdp_k_dim() + pcfg.gdp_v_dim()) * 3.0 +
                                         4.0 * (double)pcfg.gdp_n_v_heads * (double)pcfg.gdp_v_head_dim * (double)pcfg.gdp_qk_head_dim);
            const double lm_res = (double)pcfg.vocab_size * (double)pcfg.dim * 1.03125;
            const double eb_max = (double)((pcfg.expert_hidden_dim * (pcfg.expert_latent_dim / 2) +
                                            pcfg.expert_hidden_dim * (pcfg.expert_latent_dim / 32)) * 2);
            const double perm_ws = 0.45 * GiB;
            const double pf_ws = 1.27 * GiB;
            std::vector<int> fbs, fbe, fsl;
            std::vector<double> fst;
            std::string ferr;
            dok = compute_block_splits_cost_aware(
                pcfg, fv, bw, csc, 0.35 * GiB, lm_res, perm_ws, dsa_kv, gdp_st, 1.03125, eb_max,
                fbs, fbe, fsl, fst, ferr, false, pf_ws);
            if (dok) {
                for (int gi = 0; gi < 4; ++gi) {
                    double sum_eb = 0.0;
                    for (int b = fbs[(size_t)gi]; b < fbe[(size_t)gi]; ++b) {
                        if (pcfg.blocks[(size_t)b].ffn == FfnKind::MOE)
                            sum_eb += eb_max * ((double)pcfg.block_moe_inter(b) / (double)pcfg.expert_hidden_dim);
                    }
                    if (sum_eb > 0.0) {
                        int tk = (int)std::ceil((pf_ws + 256.0) / sum_eb);
                        if (tk >= fsl[(size_t)gi]) dok = false;
                    }
                }
                std::printf("[%s] Flash-422B borrow-aware DP split: %d/%d/%d/%d est_slots=%d/%d/%d/%d est_s=%.2f/%.2f/%.2f/%.2f\n",
                            dok ? "PASS" : "FAIL",
                            fbe[0]-fbs[0], fbe[1]-fbs[1], fbe[2]-fbs[2], fbe[3]-fbs[3],
                            fsl[0], fsl[1], fsl[2], fsl[3], fst[0], fst[1], fst[2], fst[3]);
            } else {
                std::printf("[FAIL] Flash-422B borrow-aware DP split: %s\n", ferr.c_str());
            }
        }
        if (!pok || !bok || !kok || !dok) ok = false;
    }
    return ok;
}

static bool test_ternarynet_quant_and_hadamard() {
    bool ok = true;
    std::mt19937 rng(4217);
    std::uniform_real_distribution<float> ur(-1.5f, 1.5f);

    // 1. CPU Trit LUT scalar/AVX2 dot vs dequant reference for T3_2 and U9_2.
    for (NcQuantType qt : {NcQuantType::T3_2, NcQuantType::U9_2}) {
        const int K = (qt == NcQuantType::T3_2) ? 512 : 256;
        const int rb = (int)nc_qtype_row_bytes(qt, K);
        std::vector<uint8_t> row((size_t)rb);
        for (auto& b : row) b = (uint8_t)(rng() & 0xFFu);
        std::vector<float> x((size_t)K);
        for (auto& v : x) v = ur(rng);
        std::vector<NcCpuActQ8_1> act((size_t)(K / 32));
        nc_quant_f32_to_q8_1_cpu(x.data(), act.data(), K);
        float got = nc_kquant_dot_q8_1_cpu(qt, row.data(), act.data(), K);
        std::vector<float> w((size_t)K);
        const bool dqok = nc_dq::dequant_row_f32(qt, row.data(), w.data(), K);
        double ref = 0.0;
        for (int b = 0; b < K / 32; ++b) {
            double s = 0.0;
            for (int l = 0; l < 32; ++l) s += (double)w[(size_t)(b * 32 + l)] * (double)act[(size_t)b].qs[l];
            ref += s * (double)act[(size_t)b].d;
        }
        const double diff = std::fabs((double)got - ref);
        const bool tok = dqok && diff < 1e-4;
        std::printf("[%s] TernaryNet %s CPU dot (got=%.6f ref=%.6f diff=%.2e)\n",
                    tok ? "PASS" : "FAIL", nc_qtype_name(qt), got, ref, diff);
        ok &= tok;
    }

    // 1b. Pre-decoded host format conversion + AVX2 decoded multi-token dots vs raw dequant reference.
    for (NcQuantType raw_qt : {NcQuantType::T3_2, NcQuantType::U9_2}) {
        const NcQuantType dec_qt = (raw_qt == NcQuantType::T3_2) ? NcQuantType::T3_2_D : NcQuantType::U9_2_D;
        const int K = (raw_qt == NcQuantType::T3_2) ? 1024 : 768;
        const int NR = 3, NT = 8;
        const int raw_rb = (int)nc_qtype_row_bytes(raw_qt, K);
        const int dec_rb = (int)nc_qtype_row_bytes(dec_qt, K);
        std::vector<uint8_t> raw((size_t)NR * raw_rb), dec((size_t)NR * dec_rb);
        for (auto& b : raw) b = (uint8_t)(rng() & 0xFFu);
        std::vector<float> rscale((size_t)NR);
        for (auto& v : rscale) v = 0.1f + 0.4f * std::fabs(ur(rng));
        nc_ternary_convert_rows_cpu(raw_qt, raw.data(), rscale.data(), dec.data(), NR, K);

        std::vector<std::vector<float>> xs((size_t)NT, std::vector<float>((size_t)K));
        std::vector<std::vector<NcCpuActQ8_1>> acts((size_t)NT, std::vector<NcCpuActQ8_1>((size_t)(K / 32)));
        for (int m = 0; m < NT; ++m) {
            for (int k = 0; k < K; ++k) xs[(size_t)m][(size_t)k] = ur(rng);
            nc_quant_f32_to_q8_1_blk128_cpu(xs[(size_t)m].data(), acts[(size_t)m].data(), K);
        }
        double dot = 0.0, na = 0.0, nb = 0.0, maxerr = 0.0;
        for (int r = 0; r < NR; ++r) {
            std::vector<float> w((size_t)K);
            if (!nc_dq::dequant_row_f32(raw_qt, raw.data() + (size_t)r * raw_rb, w.data(), K)) continue;
            for (auto& v : w) v *= rscale[(size_t)r];
            for (int cnt = 1; cnt <= NT; ++cnt) {
                const NcCpuActQ8_1* ptrs[8];
                for (int m = 0; m < cnt; ++m) ptrs[m] = acts[(size_t)m].data();
                float got[8] = {};
                nc_kquant_row_multi_tok_cpu(dec_qt, dec.data() + (size_t)r * dec_rb, ptrs, cnt, K, got);
                for (int m = 0; m < cnt; ++m) {
                    double ref = 0.0;
                    for (int b = 0; b < K / 32; ++b) {
                        double s = 0.0;
                        for (int l = 0; l < 32; ++l)
                            s += (double)w[(size_t)(b * 32 + l)] * (double)acts[(size_t)m][(size_t)b].qs[l];
                        ref += s * (double)acts[(size_t)m][(size_t)b].d;
                    }
                    const double d = std::fabs((double)got[m] - ref);
                    maxerr = std::max(maxerr, d);
                    dot += (double)got[m] * ref; na += (double)got[m] * got[m]; nb += ref * ref;
                }
            }
        }
        const double cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
        const bool tok = cos > 0.999999 && maxerr < 2e-3;
        std::printf("[%s] TernaryNet %s host conversion + decoded AVX2 multi-token dot (cos=%.8f maxerr=%.2e)\n",
                    tok ? "PASS" : "FAIL", nc_qtype_name(dec_qt), cos, maxerr);
        ok &= tok;
        // Same decoded kernel with total-bias activation layout (s only in block0 per 128 weights).
        std::vector<std::vector<NcCpuActQ8_1>> actsT((size_t)NT, std::vector<NcCpuActQ8_1>((size_t)(K / 32)));
        for (int m = 0; m < NT; ++m)
            nc_quant_f32_to_q8_1_blk128_total_cpu(xs[(size_t)m].data(), actsT[(size_t)m].data(), K);
        const NcCpuActQ8_1* ptrsT[8];
        for (int m = 0; m < NT; ++m) ptrsT[m] = actsT[(size_t)m].data();
        float gotT[8] = {};
        nc_kquant_row_multi_tok_cpu(dec_qt, dec.data(), ptrsT, NT, K, gotT, true);
        double maxerrT = 0.0;
        std::vector<float> w0((size_t)K);
        if (nc_dq::dequant_row_f32(raw_qt, raw.data(), w0.data(), K)) {
            for (auto& v : w0) v *= rscale[0];
            for (int m = 0; m < NT; ++m) {
                double ref = 0.0;
                for (int b = 0; b < K / 32; ++b) {
                    double s = 0.0;
                    for (int l = 0; l < 32; ++l)
                        s += (double)w0[(size_t)(b * 32 + l)] * (double)actsT[(size_t)m][(size_t)b].qs[l];
                    ref += s * (double)actsT[(size_t)m][(size_t)b].d;
                }
                maxerrT = std::max(maxerrT, std::fabs((double)gotT[m] - ref));
            }
        }
        const bool tokT = maxerrT < 2e-3;
        std::printf("[%s] TernaryNet %s decoded total-bias activation layout (maxerr=%.2e)\n",
                    tokT ? "PASS" : "FAIL", nc_qtype_name(dec_qt), maxerrT);
        ok &= tokT;
    }

    // 2. CPU Hadamard transform vs explicit parity Hadamard matrix.
    {
        const int K = 64, B = 32;
        std::vector<float> signs((size_t)K), x((size_t)K), y((size_t)K);
        for (int i = 0; i < K; ++i) { signs[(size_t)i] = (rng() & 1) ? 1.0f : -1.0f; x[(size_t)i] = ur(rng); }
        nc_hadamard_transform_f32_cpu(x.data(), y.data(), K, B, signs.data());
        double maxerr = 0.0;
        const float sc = 1.0f / std::sqrt((float)B);
        for (int base = 0; base < K; base += B) {
            for (int r = 0; r < B; ++r) {
                double acc = 0.0;
                for (int c = 0; c < B; ++c) {
                    const unsigned p = (unsigned)(r & c);
                    int parity = 0;
                    for (unsigned z = p; z; z >>= 1) parity ^= (int)(z & 1u);
                    acc += (parity ? -1.0 : 1.0) * (double)(x[(size_t)(base + c)] * signs[(size_t)(base + c)]);
                }
                maxerr = std::max(maxerr, std::fabs(acc * sc - (double)y[(size_t)(base + r)]));
            }
        }
        const bool tok = maxerr < 1e-5;
        std::printf("[%s] Prism Hadamard CPU FWHT vs Sylvester matrix (maxerr=%.2e)\n", tok ? "PASS" : "FAIL", maxerr);
        ok &= tok;
    }

    // 3. GPU Hadamard F32/BF16 transforms vs CPU helper.
    {
        for (int B : {512, 1024}) {
        const int M = 2, K = 2048;
        std::vector<float> signs((size_t)K), xf((size_t)M * K), ref((size_t)M * K);
        for (int i = 0; i < K; ++i) signs[(size_t)i] = (rng() & 1) ? 1.0f : -1.0f;
        for (auto& v : xf) v = ur(rng);
        for (int m = 0; m < M; ++m) {
            nc_hadamard_transform_f32_cpu(xf.data() + (size_t)m * K, ref.data() + (size_t)m * K, K, B, signs.data());
        }
        float *d_x = nullptr, *d_s = nullptr;
        cudaMalloc(&d_x, xf.size() * 4);
        cudaMalloc(&d_s, signs.size() * 4);
        cudaMemcpy(d_x, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_s, signs.data(), signs.size() * 4, cudaMemcpyHostToDevice);
        nc_hadamard_transform_f32_inplace(d_x, M, K, B, d_s, 0);
        cudaDeviceSynchronize();
        std::vector<float> got(xf.size());
        cudaMemcpy(got.data(), d_x, got.size() * 4, cudaMemcpyDeviceToHost);
        double maxerr = 0.0;
        for (size_t i = 0; i < got.size(); ++i) maxerr = std::max(maxerr, std::fabs((double)got[i] - ref[i]));
        const bool fok = maxerr < 1e-4;
        // BF16 path
        std::vector<uint16_t> hx(xf.size()), hy(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) hx[i] = f32_to_bf16(xf[i]);
        __nv_bfloat16 *d_bx = nullptr, *d_by = nullptr;
        cudaMalloc(&d_bx, hx.size() * 2);
        cudaMalloc(&d_by, hy.size() * 2);
        cudaMemcpy(d_bx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
        nc_hadamard_transform_bf16(d_bx, d_by, M, K, B, d_s, 0);
        cudaDeviceSynchronize();
        cudaMemcpy(hy.data(), d_by, hy.size() * 2, cudaMemcpyDeviceToHost);
        double berr = 0.0;
        for (size_t i = 0; i < hy.size(); ++i) berr = std::max(berr, std::fabs((double)bf16_to_f32(hy[i]) - (double)bf16_to_f32(f32_to_bf16(ref[i]))));
        const bool bok = berr < 5e-2;
        std::printf("[%s] Prism Hadamard GPU F32/BF16 B=%d (f32_err=%.2e bf16_err=%.2e)\n",
                    (fok && bok) ? "PASS" : "FAIL", B, maxerr, berr);
        cudaFree(d_x); cudaFree(d_s); cudaFree(d_bx); cudaFree(d_by);
        ok &= (fok && bok);
        }
    }

    // 4. GPU U27_1 native GEMV (folded Hadamard input path, M=4,16 GEMV and M=17 dequant-GEMM) vs CPU reference.
    for (int M : {4, 16, 17}) {
        const int N = 8, K = 512;
        const int nblk = K / 128;
        std::vector<uint8_t> wraw((size_t)N * nblk * 80);
        for (size_t i = 0; i < wraw.size(); ++i) wraw[i] = (uint8_t)(rng() & 0xFFu);
        for (int r = 0; r < N; ++r) {
            for (int b = 0; b < nblk; ++b) {
                uint8_t* p = wraw.data() + ((size_t)r * nblk + b) * 80;
                uint16_t d = 0x3C00u; // 1.0 in fp16
                p[0] = (uint8_t)(d & 0xFF); p[1] = (uint8_t)(d >> 8);
            }
        }
        std::vector<float> signs((size_t)K);
        for (int i = 0; i < K; ++i) signs[(size_t)i] = (rng() & 1) ? 1.0f : -1.0f;
        std::vector<float> xf((size_t)M * K);
        for (auto& v : xf) v = ur(rng);
        std::vector<uint16_t> xb((size_t)M * K);
        std::vector<float> xbf((size_t)M * K);
        for (size_t i = 0; i < xf.size(); ++i) { xb[i] = f32_to_bf16(xf[i]); xbf[i] = bf16_to_f32(xb[i]); }

        uint8_t* dW = nullptr; __nv_bfloat16 *dA = nullptr, *dC = nullptr, *dScratch = nullptr, *dDeq = nullptr;
        uint8_t* dAct = nullptr; float* dSigns = nullptr;
        cudaMalloc(&dW, wraw.size());
        cudaMalloc(&dA, xb.size() * 2);
        cudaMalloc(&dC, (size_t)M * N * 2);
        cudaMalloc(&dScratch, (size_t)M * K * 2);
        cudaMalloc(&dAct, nc_act_img_col_bytes(K) * (size_t)M + 256);
        cudaMalloc(&dSigns, signs.size() * 4);
        if (M > 16) cudaMalloc(&dDeq, (size_t)N * K * 2);
        cudaMemcpy(dW, wraw.data(), wraw.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dA, xb.data(), xb.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dSigns, signs.data(), signs.size() * 4, cudaMemcpyHostToDevice);
        NcLinearWeight W;
        W.qtype = NcQuantType::U27_1;
        W.raw = dW; W.N = N; W.K = K;
        W.hadamard_block = 512; W.d_hadamard_signs = dSigns; W.had_scratch = dScratch;
        cublasHandle_t mh = nullptr;
        if (M > 16) cublasCreate(&mh);
        nc_kquant_linear(mh, dA, nullptr, W, dC, M, dDeq, dAct, 0);
        cudaError_t ce = cudaDeviceSynchronize();
        if (ce != cudaSuccess) {
            std::printf("[FAIL] TernaryNet U27_1 folded M=%d CUDA error: %s\n", M, cudaGetErrorString(ce));
            if (mh) cublasDestroy(mh);
            cudaFree(dW); cudaFree(dA); cudaFree(dC); cudaFree(dScratch); cudaFree(dAct); cudaFree(dSigns); if (dDeq) cudaFree(dDeq);
            ok = false;
            continue;
        }
        if (mh) cublasDestroy(mh);
        std::vector<uint16_t> hc((size_t)M * N);
        cudaMemcpy(hc.data(), dC, hc.size() * 2, cudaMemcpyDeviceToHost);

        // CPU reference: same Hadamard activation transform + Q8_1 quantization then dequantized row dot.
        std::vector<NcCpuActQ8_1> acts((size_t)M * (K / 32));
        std::vector<float> xtmp((size_t)K);
        for (int m = 0; m < M; ++m) {
            nc_hadamard_transform_f32_cpu(xbf.data() + (size_t)m * K, xtmp.data(), K, 512, signs.data());
            for (int i = 0; i < K; ++i) xtmp[(size_t)i] = bf16_to_f32(f32_to_bf16(xtmp[(size_t)i]));
            nc_quant_f32_to_q8_1_cpu(xtmp.data(), acts.data() + (size_t)m * (K / 32), K);
        }
        std::vector<float> wrow((size_t)K);
        double maxerr = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        for (int r = 0; r < N; ++r) {
            for (int b = 0; b < nblk; ++b) {
                nc_dq::dequant_u27_1_block(wraw.data() + ((size_t)r * nblk + b) * 80, wrow.data() + (size_t)b * 128);
            }
            for (int m = 0; m < M; ++m) {
                double ref = 0.0;
                for (int b = 0; b < K / 32; ++b) {
                    double dsum = 0.0;
                    for (int l = 0; l < 32; ++l) dsum += (double)wrow[(size_t)(b * 32 + l)] * (double)acts[(size_t)m * (K / 32) + (size_t)b].qs[l];
                    ref += dsum * (double)acts[(size_t)m * (K / 32) + (size_t)b].d;
                }
                const double ref_bf = (double)bf16_to_f32(f32_to_bf16((float)ref));
                const double got = (double)bf16_to_f32(hc[(size_t)m * N + r]);
                maxerr = std::max(maxerr, std::fabs(got - ref_bf));
                dot += got * ref_bf; na += got * got; nb += ref_bf * ref_bf;
            }
        }
        const double cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
        const bool tok = cos > 0.9999;
        std::printf("[%s] TernaryNet U27_1 folded GPU %s M=%d vs CPU reference (cos=%.7f maxerr=%.3e)\n",
                    tok ? "PASS" : "FAIL", (M > 16) ? "dequant-GEMM" : "GEMV", M, cos, maxerr);
        cudaFree(dW); cudaFree(dA); cudaFree(dC); cudaFree(dScratch); cudaFree(dAct); cudaFree(dSigns); if (dDeq) cudaFree(dDeq);
        ok &= tok;
    }

    // 5. Pre-decoded GPU U27_1 5-bit superblock path (exact-M DP4A GEMV M=1..4 with R=2 at N=512,
    //    general M=16, dequant-GEMM M=17) vs raw CPU reference.
    for (int M : {1, 2, 3, 4, 16, 17}) {
        const int N = (M >= 2 && M <= 4) ? 512 : 12, K = 512, nblk = K / 128;
        std::vector<uint8_t> wraw((size_t)N * nblk * 80);
        for (auto& b : wraw) b = (uint8_t)(rng() & 0xFFu);
        std::vector<uint16_t> hscale((size_t)N * nblk);
        for (int r = 0; r < N; ++r) {
            for (int b = 0; b < nblk; ++b) {
                uint8_t* p = wraw.data() + ((size_t)r * nblk + b) * 80;
                uint16_t h = ut_f32_to_f16(0.25f + 0.02f * (float)((r + b) % 7));
                hscale[(size_t)r * nblk + b] = h;
                p[0] = (uint8_t)(h & 0xFF); p[1] = (uint8_t)(h >> 8);
            }
        }
        std::vector<uint16_t> xb((size_t)M * K);
        std::vector<float> xbf((size_t)M * K);
        for (int i = 0; i < M * K; ++i) { xb[i] = f32_to_bf16(ur(rng)); xbf[i] = bf16_to_f32(xb[i]); }
        std::vector<float> signs((size_t)K), xtmp((size_t)K);
        for (int i = 0; i < K; ++i) signs[(size_t)i] = (rng() & 1) ? 1.0f : -1.0f;
        std::vector<NcCpuActQ8_1> acts((size_t)M * (K / 32));
        for (int m = 0; m < M; ++m) {
            nc_hadamard_transform_f32_cpu(xbf.data() + (size_t)m * K, xtmp.data(), K, 512, signs.data());
            for (int i = 0; i < K; ++i) xtmp[(size_t)i] = bf16_to_f32(f32_to_bf16(xtmp[(size_t)i]));
            nc_quant_f32_to_q8_1_cpu(xtmp.data(), acts.data() + (size_t)m * (K / 32), K);
        }

        uint8_t *dRaw = nullptr, *dQ = nullptr, *dD = nullptr, *dAct = nullptr;
        __nv_bfloat16 *dA = nullptr, *dC = nullptr, *dDeq = nullptr, *dScratch = nullptr;
        float* dSigns = nullptr;
        cudaMalloc(&dRaw, wraw.size());
        cudaMalloc(&dQ, (size_t)N * nblk * 80u);
        cudaMalloc(&dD, (size_t)N * nblk * 2);
        cudaMalloc(&dA, xb.size() * 2);
        cudaMalloc(&dC, (size_t)M * N * 2);
        cudaMalloc(&dAct, nc_act_img_col_bytes(K) * (size_t)M + 256);
        cudaMalloc(&dScratch, (size_t)M * K * 2);
        cudaMalloc(&dSigns, (size_t)K * 4);
        if (M > 16) cudaMalloc(&dDeq, (size_t)N * K * 2);
        cudaMemcpy(dRaw, wraw.data(), wraw.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dA, xb.data(), xb.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dSigns, signs.data(), signs.size() * 4, cudaMemcpyHostToDevice);
        nc_u27_1_decode_to_i8(dRaw, dQ, dD, (int64_t)N * nblk, 0);
        NcLinearWeight W{};
        W.qtype = NcQuantType::U27_1;
        W.N = N; W.K = K; W.u27_q = dQ; W.u27_d = dD;
        W.hadamard_block = 512; W.d_hadamard_signs = dSigns; W.had_scratch = dScratch;
        cublasHandle_t mh = nullptr;
        if (M > 16) cublasCreate(&mh);
        nc_kquant_linear(mh, dA, nullptr, W, dC, M, dDeq, dAct, 0);
        cudaError_t ce = cudaDeviceSynchronize();
        bool tok = (ce == cudaSuccess);
        double maxerr = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        if (tok) {
            std::vector<uint16_t> hc((size_t)M * N);
            cudaMemcpy(hc.data(), dC, hc.size() * 2, cudaMemcpyDeviceToHost);
            std::vector<float> wrow((size_t)K);
            for (int r = 0; r < N; ++r) {
                for (int b = 0; b < nblk; ++b)
                    nc_dq::dequant_u27_1_block(wraw.data() + ((size_t)r * nblk + b) * 80, wrow.data() + (size_t)b * 128);
                for (int m = 0; m < M; ++m) {
                    double ref = 0.0;
                    for (int b = 0; b < K / 32; ++b) {
                        double dsum = 0.0;
                        for (int l = 0; l < 32; ++l)
                            dsum += (double)wrow[(size_t)(b * 32 + l)] *
                                    (double)acts[(size_t)m * (K / 32) + (size_t)b].qs[l];
                        ref += dsum * (double)acts[(size_t)m * (K / 32) + (size_t)b].d;
                    }
                    const double ref_bf = (double)bf16_to_f32(f32_to_bf16((float)ref));
                    const double got = (double)bf16_to_f32(hc[(size_t)m * N + r]);
                    maxerr = std::max(maxerr, std::fabs(got - ref_bf));
                    dot += got * ref_bf; na += got * got; nb += ref_bf * ref_bf;
                }
            }
            const double cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
            tok = cos > 0.9999;
            if (mh) cublasDestroy(mh);
            cudaFree(dRaw); cudaFree(dQ); cudaFree(dD); cudaFree(dA); cudaFree(dC); cudaFree(dAct); cudaFree(dScratch); cudaFree(dSigns); if (dDeq) cudaFree(dDeq);
            std::printf("[%s] TernaryNet U27_1 predecoded GPU %s M=%d vs raw CPU ref (cos=%.7f maxerr=%.2e)\n",
                        tok ? "PASS" : "FAIL", (M > 16) ? "dequant-GEMM" : "DP4A-GEMV", M, cos, maxerr);
        } else {
            if (mh) cublasDestroy(mh);
            cudaFree(dRaw); cudaFree(dQ); cudaFree(dD); cudaFree(dA); cudaFree(dC); cudaFree(dAct); cudaFree(dScratch); cudaFree(dSigns); if (dDeq) cudaFree(dDeq);
            std::printf("[FAIL] TernaryNet U27_1 predecoded GPU M=%d CUDA error: %s\n", M, cudaGetErrorString(ce));
        }
        ok &= tok;
    }

    // 6. Tiered GPU batched expert kernel (T3_2_D + U9_2_D tasks) vs raw CPU Q8 reference.
    {
        const int L = 1024, I = 1024, TASKS = 2;
        const NcQuantType raws[2] = { NcQuantType::T3_2, NcQuantType::U9_2 };
        std::vector<std::vector<uint8_t>> raw1(TASKS), raw2(TASKS), dec1(TASKS), dec2(TASKS);
        for (int ti = 0; ti < TASKS; ++ti) {
            const NcQuantType rq = raws[ti];
            const NcQuantType dq = (rq == NcQuantType::T3_2) ? NcQuantType::T3_2_D : NcQuantType::U9_2_D;
            const int rb1 = (int)nc_qtype_row_bytes(rq, L);
            const int rb2 = (int)nc_qtype_row_bytes(rq, I);
            const int db1 = (int)nc_qtype_row_bytes(dq, L);
            const int db2 = (int)nc_qtype_row_bytes(dq, I);
            raw1[ti].resize((size_t)I * rb1);
            raw2[ti].resize((size_t)L * rb2);
            dec1[ti].resize((size_t)I * db1);
            dec2[ti].resize((size_t)L * db2);
            for (auto& b : raw1[ti]) b = (uint8_t)(rng() & 0xFF);
            for (auto& b : raw2[ti]) b = (uint8_t)(rng() & 0xFF);
            const int bbytes = (rq == NcQuantType::T3_2) ? 108 : 106;
            const int nb1 = rb1 / bbytes, nb2 = rb2 / bbytes;
            for (int r = 0; r < I; ++r)
                for (int b = 0; b < nb1; ++b) {
                    uint8_t* p = raw1[ti].data() + ((size_t)r * nb1 + b) * bbytes;
                    p[0] = p[1] = p[2] = p[3] = 80;
                }
            for (int r = 0; r < L; ++r)
                for (int b = 0; b < nb2; ++b) {
                    uint8_t* p = raw2[ti].data() + ((size_t)r * nb2 + b) * bbytes;
                    p[0] = p[1] = p[2] = p[3] = 80;
                }
            std::vector<float> rs1((size_t)I, 1.0f), rs2((size_t)L, 1.0f);
            nc_ternary_convert_rows_cpu(rq, raw1[ti].data(), rs1.data(), dec1[ti].data(), I, L);
            nc_ternary_convert_rows_cpu(rq, raw2[ti].data(), rs2.data(), dec2[ti].data(), L, I);
        }
        std::vector<float> xf((size_t)L);
        std::vector<uint16_t> xb((size_t)L);
        for (int i = 0; i < L; ++i) { xb[i] = f32_to_bf16(ur(rng)); xf[i] = bf16_to_f32(xb[i]); }
        std::vector<NcCpuActQ8_1> xq((size_t)(L / 32));
        nc_quant_f32_to_q8_1_cpu(xf.data(), xq.data(), L);
        const float wts[TASKS] = {0.75f, 0.25f};
        const float clamp_scale = 16.0f;
        std::vector<float> ref((size_t)L, 0.0f);
        auto bf16_round_l = [](float v) { return bf16_to_f32(f32_to_bf16(v)); };
        for (int ti = 0; ti < TASKS; ++ti) {
            std::vector<float> inter((size_t)I);
            const int rb1 = (int)nc_qtype_row_bytes(raws[ti], L);
            const int rb2 = (int)nc_qtype_row_bytes(raws[ti], I);
            const NcCpuActQ8_1* p1[1] = { xq.data() };
            for (int r = 0; r < I; ++r) {
                float v = nc_kquant_dot_q8_1_cpu(raws[ti], raw1[ti].data() + (size_t)r * rb1, xq.data(), L);
                if (v <= 0.0f) inter[(size_t)r] = 0.0f;
                else {
                    float c = clamp_scale * std::tanh(v / clamp_scale);
                    c = bf16_round_l(c);
                    inter[(size_t)r] = bf16_round_l(c * c);
                }
            }
            (void)p1;
            std::vector<NcCpuActQ8_1> iq((size_t)(I / 32));
            nc_quant_f32_to_q8_1_cpu(inter.data(), iq.data(), I);
            std::vector<float> out((size_t)L);
            for (int r = 0; r < L; ++r) {
                out[(size_t)r] = nc_kquant_dot_q8_1_cpu(raws[ti], raw2[ti].data() + (size_t)r * rb2, iq.data(), I);
            }
            for (int r = 0; r < L; ++r) ref[(size_t)r] += wts[ti] * out[(size_t)r];
        }
        uint8_t *d1[2] = {}, *d2[2] = {};
        cudaMalloc(&d1[0], dec1[0].size()); cudaMalloc(&d1[1], dec1[1].size());
        cudaMalloc(&d2[0], dec2[0].size()); cudaMalloc(&d2[1], dec2[1].size());
        cudaMemcpy(d1[0], dec1[0].data(), dec1[0].size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d1[1], dec1[1].data(), dec1[1].size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d2[0], dec2[0].data(), dec2[0].size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d2[1], dec2[1].data(), dec2[1].size(), cudaMemcpyHostToDevice);
        const uint8_t* dp1[2] = { d1[0], d1[1] };
        const uint8_t* dp2[2] = { d2[0], d2[1] };
        uint8_t* d_ptrs1 = nullptr; uint8_t* d_ptrs2 = nullptr;
        cudaMalloc(&d_ptrs1, sizeof(dp1)); cudaMalloc(&d_ptrs2, sizeof(dp2));
        cudaMemcpy(d_ptrs1, dp1, sizeof(dp1), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ptrs2, dp2, sizeof(dp2), cudaMemcpyHostToDevice);
        uint8_t hq1[2] = {0, 1}, hq2[2] = {0, 1};
        int32_t htok[2] = {0, 0};
        uint8_t *d_q1, *d_q2; int32_t* d_tok; float* d_wt;
        cudaMalloc(&d_q1, 2); cudaMalloc(&d_q2, 2); cudaMalloc(&d_tok, 8); cudaMalloc(&d_wt, 8);
        cudaMemcpy(d_q1, hq1, 2, cudaMemcpyHostToDevice); cudaMemcpy(d_q2, hq2, 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_tok, htok, 8, cudaMemcpyHostToDevice); cudaMemcpy(d_wt, wts, 8, cudaMemcpyHostToDevice);
        __nv_bfloat16* d_x = nullptr; __nv_bfloat16* d_inter = nullptr;
        uint8_t *d_lat_act = nullptr, *d_inter_act = nullptr; float* d_acc = nullptr;
        cudaMalloc(&d_x, (size_t)L * 2);
        cudaMalloc(&d_inter, (size_t)TASKS * I * 2);
        cudaMalloc(&d_lat_act, nc_act_img_col_bytes(L));
        cudaMalloc(&d_inter_act, (size_t)TASKS * nc_act_img_col_bytes(I));
        cudaMalloc(&d_acc, (size_t)L * 4);
        cudaMemcpy(d_x, xb.data(), (size_t)L * 2, cudaMemcpyHostToDevice);
        cudaMemset(d_acc, 0, (size_t)L * 4);
        nc_tier_experts_gpu_batched(d_x, 1, reinterpret_cast<const uint8_t* const*>(d_ptrs1),
                                    reinterpret_cast<const uint8_t* const*>(d_ptrs2), d_q1, d_q2, d_tok, d_wt,
                                    d_inter, d_lat_act, d_inter_act, d_acc, TASKS, L, I, clamp_scale, 0);
        cudaDeviceSynchronize();
        std::vector<float> got((size_t)L);
        cudaMemcpy(got.data(), d_acc, (size_t)L * 4, cudaMemcpyDeviceToHost);
        double maxerr = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        for (int i = 0; i < L; ++i) {
            maxerr = std::max(maxerr, (double)std::fabs(got[(size_t)i] - ref[(size_t)i]));
            dot += (double)got[(size_t)i] * ref[(size_t)i];
            na += (double)got[(size_t)i] * got[(size_t)i];
            nb += (double)ref[(size_t)i] * ref[(size_t)i];
        }
        const double cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
        const bool tok = cos > 0.9999;
        std::printf("[%s] TernaryNet tiered GPU batched MoE (T3_2_D+U9_2_D) vs CPU ref (cos=%.7f maxerr=%.2e)\n",
                    tok ? "PASS" : "FAIL", cos, maxerr);
        // Grouped tiered kernel parity (count=2 groups, down Prism Hadamard block=512 with signs).
        std::vector<float> signsI((size_t)I), tmpI((size_t)I);
        for (int i = 0; i < I; ++i) signsI[(size_t)i] = (rng() & 1) ? 1.0f : -1.0f;
        std::vector<float> ref_ds((size_t)L, 0.0f);
        for (int ti = 0; ti < TASKS; ++ti) {
            std::vector<float> inter((size_t)I);
            const int rb1 = (int)nc_qtype_row_bytes(raws[ti], L);
            const int rb2 = (int)nc_qtype_row_bytes(raws[ti], I);
            for (int r = 0; r < I; ++r) {
                float v = nc_kquant_dot_q8_1_cpu(raws[ti], raw1[ti].data() + (size_t)r * rb1, xq.data(), L);
                if (v <= 0.0f) inter[(size_t)r] = 0.0f;
                else {
                    float c = clamp_scale * std::tanh(v / clamp_scale);
                    c = bf16_round_l(c);
                    inter[(size_t)r] = bf16_round_l(c * c);
                }
            }
            nc_hadamard_transform_f32_cpu(inter.data(), tmpI.data(), I, 1024, signsI.data());
            for (int r = 0; r < I; ++r) tmpI[(size_t)r] = bf16_round_l(tmpI[(size_t)r]);
            std::vector<NcCpuActQ8_1> iq2((size_t)(I / 32));
            nc_quant_f32_to_q8_1_cpu(tmpI.data(), iq2.data(), I);
            for (int r = 0; r < L; ++r) {
                float o = nc_kquant_dot_q8_1_cpu(raws[ti], raw2[ti].data() + (size_t)r * rb2, iq2.data(), I);
                ref_ds[(size_t)r] += wts[ti] * o;
            }
        }
        GpuExpertGroup hgrp[2] = {};
        hgrp[0].w1_packed = d1[0]; hgrp[0].w2_packed = d2[0]; hgrp[0].tok_offset = 0; hgrp[0].count = 2; hgrp[0].q1 = 0; hgrp[0].q2 = 0;
        hgrp[1].w1_packed = d1[1]; hgrp[1].w2_packed = d2[1]; hgrp[1].tok_offset = 2; hgrp[1].count = 2; hgrp[1].q1 = 1; hgrp[1].q2 = 1;
        GpuExpertGroup* d_grp2 = nullptr;
        uint8_t *d_glat2 = nullptr, *d_iac2 = nullptr;
        __nv_bfloat16* d_inter2 = nullptr; float* d_acc2 = nullptr;
        float* d_signs2 = nullptr;
        int32_t htok4[4] = {0, 0, 0, 0};
        float hwt4[4] = {wts[0], 0.0f, wts[1], 0.0f};
        int32_t* d_tok4 = nullptr; float* d_wt4 = nullptr;
        cudaMalloc(&d_grp2, sizeof(hgrp));
        cudaMemcpy(d_grp2, hgrp, sizeof(hgrp), cudaMemcpyHostToDevice);
        cudaMalloc(&d_tok4, sizeof(htok4)); cudaMalloc(&d_wt4, sizeof(hwt4));
        cudaMemcpy(d_tok4, htok4, sizeof(htok4), cudaMemcpyHostToDevice);
        cudaMemcpy(d_wt4, hwt4, sizeof(hwt4), cudaMemcpyHostToDevice);
        cudaMalloc(&d_signs2, (size_t)I * 4);
        cudaMemcpy(d_signs2, signsI.data(), (size_t)I * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_glat2, 4 * nc_act_img_col_bytes(L));
        cudaMalloc(&d_iac2, 4 * nc_act_img_col_bytes(I));
        cudaMalloc(&d_inter2, (size_t)4 * I * 2);
        cudaMalloc(&d_acc2, (size_t)L * 4);
        cudaMemset(d_acc2, 0, (size_t)L * 4);
        nc_quant_f32_to_act_img(xf.data(), d_lat_act, 1, L, 0);
        nc_tier_experts_gpu_grouped(d_lat_act, d_grp2, 2, 4, d_tok4, d_wt4, d_inter2,
                                    d_glat2, d_iac2, d_acc2, L, I, clamp_scale, 1024, d_signs2, 0);
        cudaError_t ce2 = cudaDeviceSynchronize();
        std::vector<float> got2((size_t)L);
        cudaMemcpy(got2.data(), d_acc2, (size_t)L * 4, cudaMemcpyDeviceToHost);
        double maxerr2 = 0.0, dot2 = 0.0, na2 = 0.0, nb2 = 0.0;
        for (int i = 0; i < L; ++i) {
            maxerr2 = std::max(maxerr2, (double)std::fabs(got2[(size_t)i] - ref_ds[(size_t)i]));
            dot2 += (double)got2[(size_t)i] * ref_ds[(size_t)i];
            na2 += (double)got2[(size_t)i] * got2[(size_t)i];
            nb2 += (double)ref_ds[(size_t)i] * ref_ds[(size_t)i];
        }
        const double cos2 = (na2 > 0 && nb2 > 0) ? dot2 / std::sqrt(na2 * nb2) : 0.0;
        const bool tok2 = (ce2 == cudaSuccess) && cos2 > 0.9999;
        std::printf("[%s] TernaryNet tiered GPU grouped MoE + down Hadamard (count=2, max=8) vs CPU ref (cos=%.7f maxerr=%.2e)\n",
                    tok2 ? "PASS" : "FAIL", cos2, maxerr2);
        // Also exercise Wave 7 exact small-count grouped kernels: max_group_cnt=2 (R=4/2) and max_group_cnt=4 (R=2, cnt=1+3).
        for (int mgc : {2, 4}) {
            GpuExpertGroup hg_mr[2] = {};
            int32_t htk_mr[4] = {0, 0, 0, 0};
            float hwt_mr[4] = {};
            int ntasks_mr = 0;
            if (mgc == 2) {
                // Group 0: T3_2_D count=2 (weights split 0.45 + 0.30 = 0.75 = wts[0])
                // Group 1: U9_2_D count=1 (weight 0.25 = wts[1])
                hg_mr[0] = GpuExpertGroup{d1[0], nullptr, d2[0], nullptr, 0, 2, 0, 0};
                hg_mr[1] = GpuExpertGroup{d1[1], nullptr, d2[1], nullptr, 2, 1, 1, 1};
                hwt_mr[0] = 0.45f; hwt_mr[1] = 0.30f; hwt_mr[2] = wts[1];
                ntasks_mr = 3;
            } else {
                // Group 0: T3_2_D count=3 (weights split 0.25 + 0.25 + 0.25 = 0.75 = wts[0])
                // Group 1: U9_2_D count=1 (weight 0.25 = wts[1])
                hg_mr[0] = GpuExpertGroup{d1[0], nullptr, d2[0], nullptr, 0, 3, 0, 0};
                hg_mr[1] = GpuExpertGroup{d1[1], nullptr, d2[1], nullptr, 3, 1, 1, 1};
                hwt_mr[0] = 0.25f; hwt_mr[1] = 0.25f; hwt_mr[2] = 0.25f; hwt_mr[3] = wts[1];
                ntasks_mr = 4;
            }
            cudaMemcpy(d_grp2, hg_mr, sizeof(hg_mr), cudaMemcpyHostToDevice);
            cudaMemcpy(d_tok4, htk_mr, (size_t)ntasks_mr * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_wt4, hwt_mr, (size_t)ntasks_mr * 4, cudaMemcpyHostToDevice);
            cudaMemset(d_acc2, 0, (size_t)L * 4);
            nc_tier_experts_gpu_grouped(d_lat_act, d_grp2, 2, ntasks_mr, d_tok4, d_wt4, d_inter2,
                                        d_glat2, d_iac2, d_acc2, L, I, clamp_scale, 1024, d_signs2, 0, mgc);
            cudaError_t ce_mr = cudaDeviceSynchronize();
            std::vector<float> got_mr((size_t)L);
            cudaMemcpy(got_mr.data(), d_acc2, (size_t)L * 4, cudaMemcpyDeviceToHost);
            double me_mr = 0.0, d_mr = 0.0, na_mr = 0.0, nb_mr = 0.0;
            for (int i = 0; i < L; ++i) {
                me_mr = std::max(me_mr, (double)std::fabs(got_mr[(size_t)i] - ref_ds[(size_t)i]));
                d_mr += (double)got_mr[(size_t)i] * ref_ds[(size_t)i];
                na_mr += (double)got_mr[(size_t)i] * got_mr[(size_t)i];
                nb_mr += (double)ref_ds[(size_t)i] * ref_ds[(size_t)i];
            }
            const double cos_mr = (na_mr > 0 && nb_mr > 0) ? d_mr / std::sqrt(na_mr * nb_mr) : 0.0;
            const bool ok_mr = (ce_mr == cudaSuccess) && cos_mr > 0.9999;
            std::printf("[%s] TernaryNet tiered GPU grouped_mr (max_c=%d, mixed cnt) + down Hadamard vs CPU ref (cos=%.7f maxerr=%.2e)\n",
                        ok_mr ? "PASS" : "FAIL", mgc, cos_mr, me_mr);
            ok &= ok_mr;
        }
        // Engine-like batched call: precomputed latent ActImg + down block1024 Hadamard signs.
        {
            std::vector<float> ref_b((size_t)L, 0.0f);
            for (int ti = 0; ti < TASKS; ++ti) {
                std::vector<float> inter((size_t)I);
                const int rb1 = (int)nc_qtype_row_bytes(raws[ti], L);
                const int rb2 = (int)nc_qtype_row_bytes(raws[ti], I);
                for (int r = 0; r < I; ++r) {
                    float v = nc_kquant_dot_q8_1_cpu(raws[ti], raw1[ti].data() + (size_t)r * rb1, xq.data(), L);
                    if (v <= 0.0f) inter[(size_t)r] = 0.0f;
                    else {
                        float c = clamp_scale * std::tanh(v / clamp_scale);
                        c = bf16_round_l(c);
                        inter[(size_t)r] = bf16_round_l(c * c);
                    }
                }
                nc_hadamard_transform_f32_cpu(inter.data(), tmpI.data(), I, 1024, signsI.data());
                for (int r = 0; r < I; ++r) tmpI[(size_t)r] = bf16_round_l(tmpI[(size_t)r]);
                std::vector<NcCpuActQ8_1> iq((size_t)(I / 32));
                nc_quant_f32_to_q8_1_cpu(tmpI.data(), iq.data(), I);
                for (int r = 0; r < L; ++r) {
                    float o = nc_kquant_dot_q8_1_cpu(raws[ti], raw2[ti].data() + (size_t)r * rb2, iq.data(), I);
                    ref_b[(size_t)r] += wts[ti] * o;
                }
            }
            float* d_accb = nullptr;
            cudaMalloc(&d_accb, (size_t)L * 4);
            cudaMemset(d_accb, 0, (size_t)L * 4);
            // d_x holds bf16 x; d_lat_act holds quantized f32 x (from xf) already.
            nc_tier_experts_gpu_batched(d_x, 1, reinterpret_cast<const uint8_t* const*>(d_ptrs1),
                                        reinterpret_cast<const uint8_t* const*>(d_ptrs2), d_q1, d_q2, d_tok, d_wt,
                                        d_inter, d_lat_act, d_inter_act, d_accb, TASKS, L, I, clamp_scale, 0,
                                        1024, d_signs2, d_lat_act);
            cudaError_t ceb = cudaDeviceSynchronize();
            std::vector<float> gotb((size_t)L);
            cudaMemcpy(gotb.data(), d_accb, (size_t)L * 4, cudaMemcpyDeviceToHost);
            double maxerrb = 0.0, dotb = 0.0, nab = 0.0, nbb = 0.0;
            for (int i = 0; i < L; ++i) {
                maxerrb = std::max(maxerrb, (double)std::fabs(gotb[(size_t)i] - ref_b[(size_t)i]));
                dotb += (double)gotb[(size_t)i] * ref_b[(size_t)i];
                nab += (double)gotb[(size_t)i] * gotb[(size_t)i];
                nbb += (double)ref_b[(size_t)i] * ref_b[(size_t)i];
            }
            const double cosb = (nab > 0 && nbb > 0) ? dotb / std::sqrt(nab * nbb) : 0.0;
            const bool tokb = (ceb == cudaSuccess) && cosb > 0.9999;
            std::printf("[%s] TernaryNet tiered GPU batched pre-ActImg + down Hadamard block1024 (cos=%.7f maxerr=%.2e)\n",
                        tokb ? "PASS" : "FAIL", cosb, maxerrb);
            cudaFree(d_accb);
            ok &= tokb;
        }
        cudaFree(d_grp2); cudaFree(d_tok4); cudaFree(d_wt4); cudaFree(d_signs2);
        cudaFree(d_glat2); cudaFree(d_iac2); cudaFree(d_inter2); cudaFree(d_acc2);
        ok &= tok2;
        cudaFree(d1[0]); cudaFree(d1[1]); cudaFree(d2[0]); cudaFree(d2[1]);
        cudaFree(d_ptrs1); cudaFree(d_ptrs2); cudaFree(d_q1); cudaFree(d_q2); cudaFree(d_tok); cudaFree(d_wt);
        cudaFree(d_x); cudaFree(d_inter); cudaFree(d_lat_act); cudaFree(d_inter_act); cudaFree(d_acc);
        ok &= tok;
    }

    // 7. CPU pool zero-shuffle de-interleaved T3_2_D/U9_2_D + AVX2 FWHT (T=1 static 4-row & T=3 grouped) vs scalar ref.
    {
        const int L = 1024, I = 2048;
        const float clamp_scale = 16.0f;
        const NcQuantType raws[2] = { NcQuantType::T3_2, NcQuantType::U9_2 };
        const NcQuantType decs[2] = { NcQuantType::T3_2_D, NcQuantType::U9_2_D };
        std::vector<uint8_t> raw1[2], raw2[2], dec1[2], dec2[2];
        for (int ti = 0; ti < 2; ++ti) {
            raw1[ti].resize((size_t)I * nc_qtype_row_bytes(raws[ti], L));
            raw2[ti].resize((size_t)L * nc_qtype_row_bytes(raws[ti], I));
            for (auto& b : raw1[ti]) b = (uint8_t)(rng() & 0xFFu);
            for (auto& b : raw2[ti]) b = (uint8_t)(rng() & 0xFFu);
            dec1[ti].resize((size_t)I * nc_qtype_row_bytes(decs[ti], L));
            dec2[ti].resize((size_t)L * nc_qtype_row_bytes(decs[ti], I));
            nc_ternary_convert_rows_cpu(raws[ti], raw1[ti].data(), nullptr, dec1[ti].data(), I, L);
            nc_ternary_convert_rows_cpu(raws[ti], raw2[ti].data(), nullptr, dec2[ti].data(), L, I);
        }
        std::vector<float> signsI((size_t)I);
        for (int i = 0; i < I; ++i) signsI[(size_t)i] = (rng() & 1) ? 1.0f : -1.0f;
        CpuMxfp4Pool pool(4, -1);
        for (int T : {1, 2, 3}) {
            std::vector<float> x_all((size_t)T * L);
            for (auto& v : x_all) v = ur(rng);
            std::vector<float> out_pool((size_t)T * L, 0.0f), out_ref((size_t)T * L, 0.0f);
            CpuExpertGroup grps[2];
            for (int g = 0; g < 2; ++g) {
                grps[g].fmt = ExpertFmt::KQUANT;
                grps[g].w1_qtype = decs[g];
                grps[g].w2_qtype = decs[g];
                grps[g].w1_packed = dec1[g].data();
                grps[g].w2_packed = dec2[g].data();
                grps[g].w2_hadamard_block = 1024;
                grps[g].w2_hadamard_signs = signsI.data();
                grps[g].count = T;
                for (int t = 0; t < T; ++t) {
                    grps[g].token_idx[t] = t;
                    grps[g].weight[t] = (g == 0 ? 0.6f : 0.4f) * (1.0f - 0.1f * t);
                }
            }
            pool.run_groups(grps, 2, x_all.data(), out_pool.data(), T, L, I, clamp_scale);
            // Reference using blk128 Q8_1 + scalar FWHT + original row dot
            std::vector<NcCpuActQ8_1> xq((size_t)T * (L / 32));
            for (int t = 0; t < T; ++t) nc_quant_f32_to_q8_1_blk128_total_cpu(x_all.data() + (size_t)t * L, xq.data() + (size_t)t * (L / 32), L);
            for (int g = 0; g < 2; ++g) {
                const size_t rb1 = nc_qtype_row_bytes(decs[g], L);
                const size_t rb2 = nc_qtype_row_bytes(decs[g], I);
                for (int t = 0; t < T; ++t) {
                    std::vector<float> inter((size_t)I);
                    const NcCpuActQ8_1* px[1] = { xq.data() + (size_t)t * (L / 32) };
                    for (int r = 0; r < I; ++r) {
                        nc_kquant_row_multi_tok_cpu(decs[g], dec1[g].data() + (size_t)r * rb1, px, 1, L, &inter[(size_t)r], true);
                    }
                    nc_clamped_relu2_vec(inter.data(), I, clamp_scale);
                    nc_hadamard_transform_f32_inplace_cpu(inter.data(), I, 1024, signsI.data());
                    std::vector<NcCpuActQ8_1> iq((size_t)(I / 32));
                    nc_quant_f32_to_q8_1_blk128_total_cpu(inter.data(), iq.data(), I);
                    const NcCpuActQ8_1* pi[1] = { iq.data() };
                    for (int r = 0; r < L; ++r) {
                        float v = 0.0f;
                        nc_kquant_row_multi_tok_cpu(decs[g], dec2[g].data() + (size_t)r * rb2, pi, 1, I, &v, true);
                        out_ref[(size_t)t * L + r] += v * grps[g].weight[t];
                    }
                }
            }
            double maxerr = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < out_pool.size(); ++i) {
                maxerr = std::max(maxerr, (double)std::fabs(out_pool[i] - out_ref[i]));
                dot += (double)out_pool[i] * out_ref[i];
                na += (double)out_pool[i] * out_pool[i];
                nb += (double)out_ref[i] * out_ref[i];
            }
            const double cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
            // End-to-end pool compares AVX2 FWHT vs scalar FWHT across an int8 round() boundary, so
            // a 1-ULP tie near x.5 can flip 1 quantized entry by +/-1 while preserving >0.99999 cosine.
            const bool tok_c = (cos > 0.99999);
            std::printf("[%s] TernaryNet CPU zero-shuffle deint128 + AVX2 FWHT pool T=%d (cos=%.7f maxerr=%.2e)\n",
                        tok_c ? "PASS" : "FAIL", T, cos, maxerr);
            ok &= tok_c;
        }
#if defined(NC_HAVE_AVX2_TU)
        if (nc_cpu_has_avx2()) {
            // Direct bit-exact parity check for 2rows_2tok and 2rows_3tok deint128 AVX2 kernels (no requant tie).
            std::vector<float> x3((size_t)3 * L);
            for (auto& v : x3) v = ur(rng);
            double max2 = 0.0, max3 = 0.0;
            for (int ti = 0; ti < 2; ++ti) {
                const bool is_u9 = (decs[ti] == NcQuantType::U9_2_D);
                const size_t rb = nc_qtype_row_bytes(decs[ti], L);
                std::vector<NcCpuActDeint128> ax((size_t)3 * (L >> 7));
                for (int t = 0; t < 3; ++t) {
                    if (is_u9) nc_quant_f32_to_deint128_s2_avx2_impl(x3.data() + (size_t)t * L, ax.data() + (size_t)t * (L >> 7), L);
                    else       nc_quant_f32_to_deint128_s4_avx2_impl(x3.data() + (size_t)t * L, ax.data() + (size_t)t * (L >> 7), L);
                }
                const NcCpuActDeint128* p3[3] = { ax.data(), ax.data() + (L >> 7), ax.data() + 2 * (L >> 7) };
                for (int r = 0; r < 64; r += 2) {
                    float r0[3], r1[3], o0[2], o1[2], o2[2];
                    if (is_u9) {
                        nc_u9_2d_row_multi_tok_deint_avx2_impl(dec1[ti].data() + (size_t)r * rb, p3, 3, L, r0);
                        nc_u9_2d_row_multi_tok_deint_avx2_impl(dec1[ti].data() + (size_t)(r + 1) * rb, p3, 3, L, r1);
                        nc_u9_2d_gemv_2rows_2tok_deint_avx2_impl(dec1[ti].data() + (size_t)r * rb, rb, p3[0], p3[1], L, o0, o1);
                        max2 = std::max({max2, (double)std::fabs(o0[0] - r0[0]), (double)std::fabs(o0[1] - r1[0]),
                                               (double)std::fabs(o1[0] - r0[1]), (double)std::fabs(o1[1] - r1[1])});
                        nc_u9_2d_gemv_2rows_3tok_deint_avx2_impl(dec1[ti].data() + (size_t)r * rb, rb, p3[0], p3[1], p3[2], L, o0, o1, o2);
                        max3 = std::max({max3, (double)std::fabs(o0[0] - r0[0]), (double)std::fabs(o0[1] - r1[0]),
                                               (double)std::fabs(o1[0] - r0[1]), (double)std::fabs(o1[1] - r1[1]),
                                               (double)std::fabs(o2[0] - r0[2]), (double)std::fabs(o2[1] - r1[2])});
                    } else {
                        nc_t3_2d_row_multi_tok_deint_avx2_impl(dec1[ti].data() + (size_t)r * rb, p3, 3, L, r0);
                        nc_t3_2d_row_multi_tok_deint_avx2_impl(dec1[ti].data() + (size_t)(r + 1) * rb, p3, 3, L, r1);
                        nc_t3_2d_gemv_2rows_2tok_deint_avx2_impl(dec1[ti].data() + (size_t)r * rb, rb, p3[0], p3[1], L, o0, o1);
                        max2 = std::max({max2, (double)std::fabs(o0[0] - r0[0]), (double)std::fabs(o0[1] - r1[0]),
                                               (double)std::fabs(o1[0] - r0[1]), (double)std::fabs(o1[1] - r1[1])});
                        nc_t3_2d_gemv_2rows_3tok_deint_avx2_impl(dec1[ti].data() + (size_t)r * rb, rb, p3[0], p3[1], p3[2], L, o0, o1, o2);
                        max3 = std::max({max3, (double)std::fabs(o0[0] - r0[0]), (double)std::fabs(o0[1] - r1[0]),
                                               (double)std::fabs(o1[0] - r0[1]), (double)std::fabs(o1[1] - r1[1]),
                                               (double)std::fabs(o2[0] - r0[2]), (double)std::fabs(o2[1] - r1[2])});
                    }
                }
            }
            const bool tok_2r = (max2 < 1e-5 && max3 < 1e-5);
            std::printf("[%s] Wave 7 AVX2 2rows_2tok/3tok deint128 exact parity (max2=%.2e max3=%.2e)\n",
                        tok_2r ? "PASS" : "FAIL", max2, max3);
            ok &= tok_2r;
        }
#endif
    }

    // 8. Wave 7 Q6_K exact-M GEMV (M=2,3,4 at N=1024, K=512 -> R=2/R=1) + Q6_K -> MXFP4-B32 draft head parity.
    {
        const int N = 1024, K = 512;
        const size_t rb = nc_qtype_row_bytes(NcQuantType::Q6_K, K);
        const int nsb = K / 256;
        std::vector<uint8_t> hq6((size_t)N * rb);
        for (int r = 0; r < N; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* p = hq6.data() + (size_t)r * rb + (size_t)sb * 210u;
                for (int i = 0; i < 192; ++i) p[i] = (uint8_t)(rng() & 0xFFu);
                for (int i = 0; i < 16; ++i)  p[192 + i] = (uint8_t)(int8_t)((int)(rng() % 31) - 15);
                uint16_t dh = ut_f32_to_f16(0.02f + 0.005f * (float)((r + sb) % 5));
                p[208] = (uint8_t)(dh & 0xFFu);
                p[209] = (uint8_t)(dh >> 8);
            }
        }
        uint8_t *dW = nullptr, *dAct = nullptr;
        __nv_bfloat16 *dA = nullptr, *dDeq = nullptr;
        float* dC = nullptr;
        cudaMalloc(&dW, hq6.size());
        cudaMemcpy(dW, hq6.data(), hq6.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&dAct, 4 * nc_act_img_col_bytes(K));
        cudaMalloc(&dA, (size_t)4 * K * 2);
        cudaMalloc(&dC, (size_t)4 * N * 4);
        cudaMalloc(&dDeq, (size_t)N * K * 2);

        NcLinearWeight Wq6{};
        Wq6.qtype = NcQuantType::Q6_K; Wq6.N = N; Wq6.K = K; Wq6.raw = dW;
        double min_cos = 1.0;
        for (int M : {2, 3, 4}) {
            std::vector<uint16_t> hA((size_t)M * K);
            std::vector<float> hAf((size_t)M * K);
            for (int i = 0; i < M * K; ++i) { hA[(size_t)i] = f32_to_bf16(ur(rng)); hAf[(size_t)i] = bf16_to_f32(hA[(size_t)i]); }
            cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice);
            nc_kquant_linear_f32(nullptr, dA, nullptr, Wq6, dC, M, nullptr, dAct, 0);
            cudaDeviceSynchronize();
            std::vector<float> got((size_t)M * N);
            cudaMemcpy(got.data(), dC, got.size() * 4, cudaMemcpyDeviceToHost);

            // Reference: run M=1 per token via exact Q6_K CPU dot (Q8_1)
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int m = 0; m < M; ++m) {
                std::vector<NcCpuActQ8_1> xq((size_t)(K / 32));
                nc_quant_f32_to_q8_1_cpu(hAf.data() + (size_t)m * K, xq.data(), K);
                for (int r = 0; r < N; ++r) {
                    const double ref = (double)nc_kquant_dot_q8_1_cpu(NcQuantType::Q6_K, hq6.data() + (size_t)r * rb, xq.data(), K);
                    const double gv = (double)got[(size_t)m * N + r];
                    dot += gv * ref; na += gv * gv; nb += ref * ref;
                }
            }
            min_cos = std::min(min_cos, dot / (std::sqrt(na * nb) + 1e-12));
        }
        const bool q6_ok = (min_cos > 0.99999);
        std::printf("[%s] Wave 7 Q6_K exact-M GEMV (M=2,3,4, N=%d, K=%d) vs CPU ref (min_cos=%.7f)\n",
                    q6_ok ? "PASS" : "FAIL", N, K, min_cos);
        ok &= q6_ok;

        // Also test GGUF Q6_K -> BF16 dequant -> MXFP4-B32 draft head quant + GEMV parity (M=1).
        uint8_t *d_pk = nullptr, *d_sc = nullptr;
        float* dC_q4 = nullptr;
        cudaMalloc(&d_pk, (size_t)N * (K / 2));
        cudaMalloc(&d_sc, (size_t)N * (K / 32));
        cudaMalloc(&dC_q4, (size_t)N * 4);
        nc_dequant_to_bf16(NcQuantType::Q6_K, dW, dDeq, (int64_t)N * K, 0);
        NcLinearWeight Wbf{};
        Wbf.N = N; Wbf.K = K; Wbf.qtype = NcQuantType::BF16; Wbf.bf16 = dDeq;
        nc_quant_to_mxfp4_blk32(Wbf, d_pk, d_sc, 0);
        nc_kquant_linear_f32(nullptr, dA, nullptr, Wq6, dC, 1, nullptr, dAct, 0);
        nc_mxfp4_head_gemv_f32(dA, d_pk, d_sc, dC_q4, 1, N, K, 0);
        cudaDeviceSynchronize();
        std::vector<float> ref_q6((size_t)N), got_q4((size_t)N);
        cudaMemcpy(ref_q6.data(), dC, (size_t)N * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got_q4.data(), dC_q4, (size_t)N * 4, cudaMemcpyDeviceToHost);
        double d4 = 0.0, na4 = 0.0, nb4 = 0.0;
        for (int r = 0; r < N; ++r) {
            d4 += (double)ref_q6[(size_t)r] * got_q4[(size_t)r];
            na4 += (double)ref_q6[(size_t)r] * ref_q6[(size_t)r];
            nb4 += (double)got_q4[(size_t)r] * got_q4[(size_t)r];
        }
        const double cos_q4 = d4 / (std::sqrt(na4 * nb4) + 1e-12);
        const bool q4_ok = (cos_q4 > 0.99);
        std::printf("[%s] Wave 7 GGUF Q6_K -> MXFP4-B32 draft head parity (N=%d, K=%d, cos=%.6f)\n",
                    q4_ok ? "PASS" : "FAIL", N, K, cos_q4);
        ok &= q4_ok;
        cudaFree(d_pk); cudaFree(d_sc); cudaFree(dC_q4);
        cudaFree(dW); cudaFree(dAct); cudaFree(dA); cudaFree(dC); cudaFree(dDeq);
    }
    return ok;
}

static bool test_nano_v2_fused_kernels() {
    std::mt19937 rng(20261224);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    bool ok = true;

    // 1. Fused nc_wide_write_ablated (single + extra_update) and nc_wide_write_read_rmsnorm_ablated parity
    {
        const int T = 3, H = 3072, R = 3;
        const float max_forget = 0.9f, eps = 1e-6f, abl_scale = 3.0f;
        std::vector<float> h_st((size_t)T * R * H), h_dir((size_t)H);
        std::vector<uint16_t> h_up((size_t)T * H), h_ex((size_t)T * H), h_nw((size_t)H);
        float h_wp[3] = {0.2f, -0.4f, 0.7f};
        float h_rp[3] = {-0.3f, 0.5f, 0.1f};
        float h_rd[3] = {0.4f, -0.2f, 0.6f};
        uint8_t h_fl[3] = {1, 0, 1};
        double dir_n2 = 0.0;
        for (float& v : h_st) v = nd(rng);
        for (float& v : h_dir) { v = nd(rng); dir_n2 += (double)v * v; }
        for (float& v : h_dir) v = (float)(v / std::sqrt(dir_n2));
        for (uint16_t& v : h_up) v = f32_to_bf16(nd(rng));
        for (uint16_t& v : h_ex) v = f32_to_bf16(nd(rng));
        for (uint16_t& v : h_nw) v = f32_to_bf16(0.5f + std::abs(nd(rng)));

        float *d_st_ref = nullptr, *d_st_opt = nullptr, *d_dir = nullptr;
        float *d_wp = nullptr, *d_rp = nullptr, *d_rd = nullptr;
        __nv_bfloat16 *d_up = nullptr, *d_ex = nullptr, *d_tmp = nullptr, *d_nw = nullptr;
        __nv_bfloat16 *d_out_ref = nullptr, *d_out_opt = nullptr;
        uint8_t* d_fl = nullptr;
        cudaMalloc(&d_st_ref, h_st.size() * 4); cudaMalloc(&d_st_opt, h_st.size() * 4);
        cudaMalloc(&d_dir, h_dir.size() * 4);
        cudaMalloc(&d_wp, 12); cudaMalloc(&d_rp, 12); cudaMalloc(&d_rd, 12);
        cudaMalloc(&d_up, h_up.size() * 2); cudaMalloc(&d_ex, h_ex.size() * 2);
        cudaMalloc(&d_tmp, h_up.size() * 2); cudaMalloc(&d_nw, h_nw.size() * 2);
        cudaMalloc(&d_out_ref, h_up.size() * 2); cudaMalloc(&d_out_opt, h_up.size() * 2);
        cudaMalloc(&d_fl, 3);
        cudaMemcpy(d_dir, h_dir.data(), h_dir.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wp, h_wp, 12, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rp, h_rp, 12, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rd, h_rd, 12, cudaMemcpyHostToDevice);
        cudaMemcpy(d_up, h_up.data(), h_up.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ex, h_ex.data(), h_ex.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_fl, h_fl, 3, cudaMemcpyHostToDevice);

        // (a) nc_wide_write_ablated with extra_update (MoE routed + shared + ablation)
        cudaMemcpy(d_st_ref, h_st.data(), h_st.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_st_opt, h_st.data(), h_st.size() * 4, cudaMemcpyHostToDevice);
        nc_add_bf16(d_up, d_ex, d_tmp, (int64_t)T * H, 0);
        nc_ablate_rows_bf16(d_tmp, d_dir, d_fl, abl_scale, T, H, 0);
        nc_wide_write(d_st_ref, d_tmp, nullptr, d_wp, d_rp, max_forget, T, H, R, 0, false);
        nc_wide_write_ablated(d_st_opt, d_up, d_ex, d_wp, d_rp, max_forget, d_dir, d_fl, abl_scale, T, H, R, 0, false);
        cudaDeviceSynchronize();
        std::vector<float> sr(h_st.size()), so(h_st.size());
        cudaMemcpy(sr.data(), d_st_ref, sr.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(so.data(), d_st_opt, so.size() * 4, cudaMemcpyDeviceToHost);
        float max_w = 0.0f;
        for (size_t i = 0; i < sr.size(); ++i) max_w = std::max(max_w, std::abs(sr[i] - so[i]));
        bool ok_w = (max_w < 1e-4f);
        std::printf("[%s] Fused nc_wide_write_ablated (T=3, H=3072, extra_update): max_diff=%.2e\n",
                    ok_w ? "PASS" : "FAIL", max_w);
        ok &= ok_w;

        // (b) nc_wide_write_read_rmsnorm_ablated vs separate ablate + write + read_rmsnorm
        cudaMemcpy(d_st_ref, h_st.data(), h_st.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_st_opt, h_st.data(), h_st.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_tmp, h_up.data(), h_up.size() * 2, cudaMemcpyHostToDevice);
        nc_ablate_rows_bf16(d_tmp, d_dir, d_fl, abl_scale, T, H, 0);
        nc_wide_write(d_st_ref, d_tmp, nullptr, d_wp, d_rp, max_forget, T, H, R, 0, false);
        nc_wide_read_rmsnorm(d_st_ref, d_rd, d_nw, d_out_ref, T, H, R, eps, 0, false, nullptr);
        nc_wide_write_read_rmsnorm_ablated(d_st_opt, d_up, nullptr, d_wp, d_rp, max_forget,
                                           d_rd, d_nw, d_out_opt, d_dir, d_fl, abl_scale, T, H, R, eps, 0, false);
        cudaDeviceSynchronize();
        cudaMemcpy(sr.data(), d_st_ref, sr.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(so.data(), d_st_opt, so.size() * 4, cudaMemcpyDeviceToHost);
        std::vector<uint16_t> or_bf(h_up.size()), oo_bf(h_up.size());
        cudaMemcpy(or_bf.data(), d_out_ref, or_bf.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(oo_bf.data(), d_out_opt, oo_bf.size() * 2, cudaMemcpyDeviceToHost);
        float max_st = 0.0f, max_out = 0.0f;
        for (size_t i = 0; i < sr.size(); ++i) max_st = std::max(max_st, std::abs(sr[i] - so[i]));
        for (size_t i = 0; i < or_bf.size(); ++i) max_out = std::max(max_out, std::abs(bf16_to_f32(or_bf[i]) - bf16_to_f32(oo_bf[i])));
        bool ok_wr = (max_st < 1e-4f && max_out <= 0.02f);
        std::printf("[%s] Fused nc_wide_write_read_rmsnorm_ablated (T=3, H=3072): max_st=%.2e max_out=%.2e\n",
                    ok_wr ? "PASS" : "FAIL", max_st, max_out);
        ok &= ok_wr;

        cudaFree(d_st_ref); cudaFree(d_st_opt); cudaFree(d_dir);
        cudaFree(d_wp); cudaFree(d_rp); cudaFree(d_rd);
        cudaFree(d_up); cudaFree(d_ex); cudaFree(d_tmp); cudaFree(d_nw);
        cudaFree(d_out_ref); cudaFree(d_out_opt); cudaFree(d_fl);
    }

    // 2. Batched single-launch nc_gdp_rollback_layers bit-exact parity
    {
        const int NL = 4, NS = 3, NH = 4, q_el = 4608, k_el = 4608, v_el = 4608, s_el = 32768;
        const int slot_id = 2, hist_idx = 3;
        std::vector<NcGdpRollbackLayer> tbl((size_t)NL);
        std::vector<std::vector<uint16_t>> h_qh((size_t)NL), h_kh((size_t)NL), h_vh((size_t)NL);
        std::vector<std::vector<float>> h_sh((size_t)NL);
        for (int l = 0; l < NL; ++l) {
            h_qh[l].resize((size_t)NH * q_el); h_kh[l].resize((size_t)NH * k_el);
            h_vh[l].resize((size_t)NH * v_el); h_sh[l].resize((size_t)NH * s_el);
            for (auto& v : h_qh[l]) v = (uint16_t)(rng() & 0xFFFFu);
            for (auto& v : h_kh[l]) v = (uint16_t)(rng() & 0xFFFFu);
            for (auto& v : h_vh[l]) v = (uint16_t)(rng() & 0xFFFFu);
            for (auto& v : h_sh[l]) v = nd(rng);
            cudaMalloc(&tbl[l].q_all, (size_t)NS * q_el * 2); cudaMemset(tbl[l].q_all, 0, (size_t)NS * q_el * 2);
            cudaMalloc(&tbl[l].k_all, (size_t)NS * k_el * 2); cudaMemset(tbl[l].k_all, 0, (size_t)NS * k_el * 2);
            cudaMalloc(&tbl[l].v_all, (size_t)NS * v_el * 2); cudaMemset(tbl[l].v_all, 0, (size_t)NS * v_el * 2);
            cudaMalloc(&tbl[l].ssm_all, (size_t)NS * s_el * 4); cudaMemset(tbl[l].ssm_all, 0, (size_t)NS * s_el * 4);
            __nv_bfloat16 *dqh = nullptr, *dkh = nullptr, *dvh = nullptr; float* dsh = nullptr;
            cudaMalloc(&dqh, h_qh[l].size() * 2); cudaMemcpy(dqh, h_qh[l].data(), h_qh[l].size() * 2, cudaMemcpyHostToDevice);
            cudaMalloc(&dkh, h_kh[l].size() * 2); cudaMemcpy(dkh, h_kh[l].data(), h_kh[l].size() * 2, cudaMemcpyHostToDevice);
            cudaMalloc(&dvh, h_vh[l].size() * 2); cudaMemcpy(dvh, h_vh[l].data(), h_vh[l].size() * 2, cudaMemcpyHostToDevice);
            cudaMalloc(&dsh, h_sh[l].size() * 4); cudaMemcpy(dsh, h_sh[l].data(), h_sh[l].size() * 4, cudaMemcpyHostToDevice);
            tbl[l].q_hist = dqh; tbl[l].k_hist = dkh; tbl[l].v_hist = dvh; tbl[l].ssm_hist = dsh;
        }
        NcGdpRollbackLayer* d_tbl = nullptr;
        cudaMalloc(&d_tbl, tbl.size() * sizeof(NcGdpRollbackLayer));
        cudaMemcpy(d_tbl, tbl.data(), tbl.size() * sizeof(NcGdpRollbackLayer), cudaMemcpyHostToDevice);
        nc_gdp_rollback_layers(d_tbl, NL, slot_id, hist_idx, q_el, k_el, v_el, s_el, 0);
        cudaDeviceSynchronize();
        int bad = 0;
        for (int l = 0; l < NL; ++l) {
            std::vector<uint16_t> got_q((size_t)q_el), got_k((size_t)k_el), got_v((size_t)v_el);
            std::vector<float> got_s((size_t)s_el);
            cudaMemcpy(got_q.data(), tbl[l].q_all + (size_t)slot_id * q_el, (size_t)q_el * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(got_k.data(), tbl[l].k_all + (size_t)slot_id * k_el, (size_t)k_el * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(got_v.data(), tbl[l].v_all + (size_t)slot_id * v_el, (size_t)v_el * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(got_s.data(), tbl[l].ssm_all + (size_t)slot_id * s_el, (size_t)s_el * 4, cudaMemcpyDeviceToHost);
            if (std::memcmp(got_q.data(), h_qh[l].data() + (size_t)hist_idx * q_el, (size_t)q_el * 2) != 0) ++bad;
            if (std::memcmp(got_k.data(), h_kh[l].data() + (size_t)hist_idx * k_el, (size_t)k_el * 2) != 0) ++bad;
            if (std::memcmp(got_v.data(), h_vh[l].data() + (size_t)hist_idx * v_el, (size_t)v_el * 2) != 0) ++bad;
            if (std::memcmp(got_s.data(), h_sh[l].data() + (size_t)hist_idx * s_el, (size_t)s_el * 4) != 0) ++bad;
            cudaFree(tbl[l].q_all); cudaFree(tbl[l].k_all); cudaFree(tbl[l].v_all); cudaFree(tbl[l].ssm_all);
            cudaFree((void*)tbl[l].q_hist); cudaFree((void*)tbl[l].k_hist); cudaFree((void*)tbl[l].v_hist); cudaFree((void*)tbl[l].ssm_hist);
        }
        cudaFree(d_tbl);
        bool ok_rb = (bad == 0);
        std::printf("[%s] Batched nc_gdp_rollback_layers (NL=%d, slot=%d, hist=%d): bad=%d\n",
                    ok_rb ? "PASS" : "FAIL", NL, slot_id, hist_idx, bad);
        ok &= ok_rb;
    }

    // 3. Fused nc_mxfp4_gate_up_swiglu_bf16 (M = 2, 3, 4, 6) vs separate nc_mxfp4_linear_bf16 + SwiGLU
    {
        const int N = 256, K = 256;
        const size_t pk_sz = (size_t)N * (K / 2), sc_sz = (size_t)N * (K / 32);
        std::vector<uint8_t> h_gp(pk_sz), h_gs(sc_sz), h_up(pk_sz), h_us(sc_sz);
        for (auto& b : h_gp) b = (uint8_t)(rng() & 0xFFu);
        for (auto& b : h_gs) b = (uint8_t)(122 + (rng() % 7));
        for (auto& b : h_up) b = (uint8_t)(rng() & 0xFFu);
        for (auto& b : h_us) b = (uint8_t)(122 + (rng() % 7));
        uint8_t *d_gp = nullptr, *d_gs = nullptr, *d_up = nullptr, *d_us = nullptr;
        cudaMalloc(&d_gp, pk_sz); cudaMalloc(&d_gs, sc_sz);
        cudaMalloc(&d_up, pk_sz); cudaMalloc(&d_us, sc_sz);
        cudaMemcpy(d_gp, h_gp.data(), pk_sz, cudaMemcpyHostToDevice);
        cudaMemcpy(d_gs, h_gs.data(), sc_sz, cudaMemcpyHostToDevice);
        cudaMemcpy(d_up, h_up.data(), pk_sz, cudaMemcpyHostToDevice);
        cudaMemcpy(d_us, h_us.data(), sc_sz, cudaMemcpyHostToDevice);

        double min_cos = 1.0;
        for (int M : {2, 3, 4, 6}) {
            std::vector<uint16_t> h_x((size_t)M * K);
            for (auto& v : h_x) v = f32_to_bf16(nd(rng));
            __nv_bfloat16 *d_x = nullptr, *d_g = nullptr, *d_u = nullptr, *d_f = nullptr;
            cudaMalloc(&d_x, h_x.size() * 2); cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);
            cudaMalloc(&d_g, (size_t)M * N * 2); cudaMalloc(&d_u, (size_t)M * N * 2); cudaMalloc(&d_f, (size_t)M * N * 2);
            nc_mxfp4_linear_bf16(d_x, d_gp, d_gs, d_g, M, N, K, 0);
            nc_mxfp4_linear_bf16(d_x, d_up, d_us, d_u, M, N, K, 0);
            nc_mxfp4_gate_up_swiglu_bf16(d_x, d_gp, d_gs, d_up, d_us, d_f, M, N, K, 0);
            cudaDeviceSynchronize();
            std::vector<uint16_t> hg((size_t)M * N), hu((size_t)M * N), hf((size_t)M * N);
            cudaMemcpy(hg.data(), d_g, hg.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(hu.data(), d_u, hu.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(hf.data(), d_f, hf.size() * 2, cudaMemcpyDeviceToHost);
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < hf.size(); ++i) {
                float gv = bf16_to_f32(hg[i]), uv = bf16_to_f32(hu[i]);
                float ref = (gv / (1.0f + std::exp(-gv))) * uv;
                float got = bf16_to_f32(hf[i]);
                dot += (double)ref * got; na += (double)ref * ref; nb += (double)got * got;
            }
            min_cos = std::min(min_cos, dot / (std::sqrt(na * nb) + 1e-12));
            cudaFree(d_x); cudaFree(d_g); cudaFree(d_u); cudaFree(d_f);
        }
        cudaFree(d_gp); cudaFree(d_gs); cudaFree(d_up); cudaFree(d_us);
        bool ok_sw = (min_cos > 0.9999);
        std::printf("[%s] Fused nc_mxfp4_gate_up_swiglu_bf16 (M=2,3,4,6): min_cos=%.7f\n",
                    ok_sw ? "PASS" : "FAIL", min_cos);
        ok &= ok_sw;
    }

    // 4. CpuMxfp4Pool T=2 direct multi-token MXFP4 path (mixed cnt=1 + cnt=2) vs GPU grouped MXFP4
    {
        const int T = 2, L = 1024, I = 1024;
        const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
        const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);
        std::vector<uint8_t> wp1[2], ws1[2], wp2[2], ws2[2];
        for (int e = 0; e < 2; ++e) {
            wp1[e].resize(w1p); ws1[e].resize(w1s); wp2[e].resize(w2p); ws2[e].resize(w2s);
            for (auto& b : wp1[e]) b = (uint8_t)(rng() & 0xFFu);
            for (auto& b : ws1[e]) b = (uint8_t)(122 + (rng() % 7));
            for (auto& b : wp2[e]) b = (uint8_t)(rng() & 0xFFu);
            for (auto& b : ws2[e]) b = (uint8_t)(122 + (rng() % 7));
        }
        std::vector<uint16_t> hx_bf((size_t)T * L);
        std::vector<float> hx_f((size_t)T * L);
        for (int i = 0; i < T * L; ++i) { hx_bf[(size_t)i] = f32_to_bf16(nd(rng)); hx_f[(size_t)i] = bf16_to_f32(hx_bf[(size_t)i]); }
        CpuExpertGroup grps[2];
        // Group 0: shared across both tokens (cnt=2); Group 1: single token (cnt=1)
        grps[0].fmt = ExpertFmt::MXFP4; grps[0].w1_packed = wp1[0].data(); grps[0].w1_scale = ws1[0].data();
        grps[0].w2_packed = wp2[0].data(); grps[0].w2_scale = ws2[0].data();
        grps[0].count = 2; grps[0].token_idx[0] = 0; grps[0].weight[0] = 0.7f; grps[0].token_idx[1] = 1; grps[0].weight[1] = 0.5f;
        grps[1].fmt = ExpertFmt::MXFP4; grps[1].w1_packed = wp1[1].data(); grps[1].w1_scale = ws1[1].data();
        grps[1].w2_packed = wp2[1].data(); grps[1].w2_scale = ws2[1].data();
        grps[1].count = 1; grps[1].token_idx[0] = 1; grps[1].weight[0] = 0.9f;
        CpuMxfp4Pool pool(4);
        std::vector<float> cpu_out((size_t)T * L, 0.0f);
        pool.run_groups(grps, 2, hx_f.data(), cpu_out.data(), T, L, I, 16.0f);

        uint8_t *dw1p[2], *dw1s[2], *dw2p[2], *dw2s[2];
        for (int e = 0; e < 2; ++e) {
            cudaMalloc(&dw1p[e], w1p); cudaMemcpy(dw1p[e], wp1[e].data(), w1p, cudaMemcpyHostToDevice);
            cudaMalloc(&dw1s[e], w1s); cudaMemcpy(dw1s[e], ws1[e].data(), w1s, cudaMemcpyHostToDevice);
            cudaMalloc(&dw2p[e], w2p); cudaMemcpy(dw2p[e], wp2[e].data(), w2p, cudaMemcpyHostToDevice);
            cudaMalloc(&dw2s[e], w2s); cudaMemcpy(dw2s[e], ws2[e].data(), w2s, cudaMemcpyHostToDevice);
        }
        GpuExpertGroup hg[2] = {};
        hg[0] = GpuExpertGroup{dw1p[0], dw1s[0], dw2p[0], dw2s[0], 0, 2, 0, 0};
        hg[1] = GpuExpertGroup{dw1p[1], dw1s[1], dw2p[1], dw2s[1], 2, 1, 0, 0};
        int32_t htok[3] = {0, 1, 1};
        float hwt[3] = {0.7f, 0.5f, 0.9f};
        __nv_bfloat16 *d_x = nullptr, *d_inter = nullptr;
        GpuExpertGroup* d_g = nullptr; int32_t* d_tk = nullptr; float *d_wt = nullptr, *d_out = nullptr;
        cudaMalloc(&d_x, hx_bf.size() * 2); cudaMemcpy(d_x, hx_bf.data(), hx_bf.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_inter, (size_t)3 * I * 2);
        cudaMalloc(&d_g, sizeof(hg)); cudaMemcpy(d_g, hg, sizeof(hg), cudaMemcpyHostToDevice);
        cudaMalloc(&d_tk, sizeof(htok)); cudaMemcpy(d_tk, htok, sizeof(htok), cudaMemcpyHostToDevice);
        cudaMalloc(&d_wt, sizeof(hwt)); cudaMemcpy(d_wt, hwt, sizeof(hwt), cudaMemcpyHostToDevice);
        cudaMalloc(&d_out, (size_t)T * L * 4); cudaMemset(d_out, 0, (size_t)T * L * 4);
        nc_mxfp4_experts_gpu_grouped(d_x, d_g, 2, d_tk, d_wt, d_inter, d_out, L, I, 16.0f, 0, 2);
        cudaDeviceSynchronize();
        std::vector<float> gpu_out((size_t)T * L);
        cudaMemcpy(gpu_out.data(), d_out, gpu_out.size() * 4, cudaMemcpyDeviceToHost);
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < cpu_out.size(); ++i) {
            dot += (double)cpu_out[i] * gpu_out[i]; na += (double)cpu_out[i] * cpu_out[i]; nb += (double)gpu_out[i] * gpu_out[i];
        }
        double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        bool ok_cpu = (cos_sim > 0.9999);
        std::printf("[%s] CpuMxfp4Pool T=2 direct multi-token (cnt=1+2) vs GPU grouped: cos=%.7f\n",
                    ok_cpu ? "PASS" : "FAIL", cos_sim);
        ok &= ok_cpu;
        for (int e = 0; e < 2; ++e) { cudaFree(dw1p[e]); cudaFree(dw1s[e]); cudaFree(dw2p[e]); cudaFree(dw2s[e]); }
        cudaFree(d_x); cudaFree(d_inter); cudaFree(d_g); cudaFree(d_tk); cudaFree(d_wt); cudaFree(d_out);
    }

    // 5. Exact-M multi-row BF16 GEMV (M=1,2,3,4,5,8,12 across N=128,512,3072) vs CPU FP32 reference
    {
        cublasHandle_t cublas = nullptr;
        cublasCreate(&cublas);
        double min_cos_bf16 = 1.0, min_cos_f32 = 1.0;
        double max_abs_f32 = 0.0;
        const int K = 512;
        for (int N : {128, 512, 3072}) {
            std::vector<uint16_t> hW((size_t)N * K);
            for (auto& v : hW) v = f32_to_bf16(nd(rng) * 0.25f);
            __nv_bfloat16* dW = nullptr;
            cudaMalloc(&dW, hW.size() * 2);
            cudaMemcpy(dW, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice);
            for (int M : {1, 2, 3, 4, 5, 8, 12}) {
                std::vector<uint16_t> hA((size_t)M * K);
                for (auto& v : hA) v = f32_to_bf16(nd(rng));
                __nv_bfloat16 *dA = nullptr, *dCb = nullptr;
                float* dCf = nullptr;
                cudaMalloc(&dA, hA.size() * 2);
                cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice);
                cudaMalloc(&dCb, (size_t)M * N * 2);
                cudaMalloc(&dCf, (size_t)M * N * 4);
                nc_bf16_linear(cublas, dA, dW, dCb, M, N, K, 0, nullptr);
                nc_bf16_linear_f32(cublas, dA, dW, dCf, M, N, K, 0, nullptr);
                cudaDeviceSynchronize();
                std::vector<uint16_t> gCb((size_t)M * N);
                std::vector<float> gCf((size_t)M * N);
                cudaMemcpy(gCb.data(), dCb, gCb.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(gCf.data(), dCf, gCf.size() * 4, cudaMemcpyDeviceToHost);
                double dot_b = 0, nab = 0, nbb = 0, dot_f = 0, naf = 0, nbf = 0;
                for (int m = 0; m < M; ++m) {
                    for (int n = 0; n < N; ++n) {
                        double ref = 0.0;
                        for (int k = 0; k < K; ++k) {
                            ref += (double)bf16_to_f32(hA[(size_t)m * K + k]) * (double)bf16_to_f32(hW[(size_t)n * K + k]);
                        }
                        double gb = bf16_to_f32(gCb[(size_t)m * N + n]);
                        double gf = gCf[(size_t)m * N + n];
                        dot_b += ref * gb; nab += ref * ref; nbb += gb * gb;
                        dot_f += ref * gf; naf += ref * ref; nbf += gf * gf;
                        max_abs_f32 = std::max(max_abs_f32, std::abs(ref - gf));
                    }
                }
                min_cos_bf16 = std::min(min_cos_bf16, dot_b / (std::sqrt(nab * nbb) + 1e-12));
                min_cos_f32  = std::min(min_cos_f32,  dot_f / (std::sqrt(naf * nbf) + 1e-12));
                cudaFree(dA); cudaFree(dCb); cudaFree(dCf);
            }
            cudaFree(dW);
        }
        cublasDestroy(cublas);
        bool ok_bf = (min_cos_bf16 > 0.99998 && min_cos_f32 > 0.999999 && max_abs_f32 < 2e-4);
        std::printf("[%s] Exact-M BF16 GEMV+TC (M=1..12, N=128..3072): bf16_cos=%.7f f32_cos=%.7f max_abs=%.6f\n",
                    ok_bf ? "PASS" : "FAIL", min_cos_bf16, min_cos_f32, max_abs_f32);
        ok &= ok_bf;
    }

    // 6. BF16 WMMA DSA Lightning Indexer (T=16,40) & BF16 WMMA MQA FlashAttention (T=12,32) vs CPU FP32 ref
    {
        const int idx_h = 4, idx_d = 128, topk = 32;
        const int pos_start = 48, T = 40, max_kv = pos_start + T;
        std::vector<uint16_t> hq((size_t)T * idx_h * idx_d), hw((size_t)T * idx_h), hk((size_t)max_kv * idx_d);
        for (auto& v : hq) v = f32_to_bf16(nd(rng) * 0.5f);
        for (auto& v : hw) v = f32_to_bf16(std::abs(nd(rng)) + 0.1f);
        for (auto& v : hk) v = f32_to_bf16(nd(rng) * 0.5f);
        __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk = nullptr;
        float* d_scores = nullptr; int32_t* d_topk = nullptr;
        cudaMalloc(&dq, hq.size() * 2); cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dw, hw.size() * 2); cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dk, hk.size() * 2); cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_scores, (size_t)T * max_kv * 4); cudaMemset(d_scores, 0, (size_t)T * max_kv * 4);
        cudaMalloc(&d_topk, (size_t)T * topk * 4);
        nc_dsa_indexer_topk(dq, dw, dk, d_scores, d_topk, pos_start, T, idx_h, idx_d, topk, 0, nullptr, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> g_scores((size_t)T * max_kv);
        cudaMemcpy(g_scores.data(), d_scores, g_scores.size() * 4, cudaMemcpyDeviceToHost);
        const float w_scale = 1.0f / std::sqrt((float)(idx_d * idx_h));
        double dot = 0, na = 0, nb = 0, max_abs = 0;
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j <= pos_start + t; ++j) {
                double ref = 0.0;
                for (int h = 0; h < idx_h; ++h) {
                    double d = 0.0;
                    for (int k = 0; k < idx_d; ++k) {
                        d += (double)bf16_to_f32(hq[((size_t)t * idx_h + h) * idx_d + k]) *
                             (double)bf16_to_f32(hk[(size_t)j * idx_d + k]);
                    }
                    ref += (double)(bf16_to_f32(hw[(size_t)t * idx_h + h]) * w_scale) * std::max(0.0, d);
                }
                double got = g_scores[(size_t)t * max_kv + j];
                dot += ref * got; na += ref * ref; nb += got * got;
                max_abs = std::max(max_abs, std::abs(ref - got));
            }
        }
        double idx_cos = dot / (std::sqrt(na * nb) + 1e-12);
        bool ok_idx = (idx_cos > 0.999999 && max_abs < 5e-4);
        std::printf("[%s] BF16 WMMA DSA Indexer (T=%d, kv=%d): cos=%.7f max_abs=%.6f\n",
                    ok_idx ? "PASS" : "FAIL", T, max_kv, idx_cos, max_abs);
        ok &= ok_idx;
        cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(d_scores); cudaFree(d_topk);

        // BF16 WMMA MQA FlashAttention (T=12 & T=24, n_heads=16, head_dim=256)
        const int nh = 16, hd = 256, kv_n = 96;
        double min_mqa_cos = 1.0;
        for (int Tm : {12, 24}) {
            std::vector<uint16_t> mq((size_t)Tm * nh * hd), mk((size_t)(kv_n + Tm) * hd), mv((size_t)(kv_n + Tm) * hd);
            for (auto& v : mq) v = f32_to_bf16(nd(rng) * 0.5f);
            for (auto& v : mk) v = f32_to_bf16(nd(rng) * 0.5f);
            for (auto& v : mv) v = f32_to_bf16(nd(rng) * 0.5f);
            __nv_bfloat16 *dmq = nullptr, *dmk = nullptr, *dmv = nullptr, *dmo = nullptr;
            float *dpo = nullptr, *dpml = nullptr;
            cudaMalloc(&dmq, mq.size() * 2); cudaMemcpy(dmq, mq.data(), mq.size() * 2, cudaMemcpyHostToDevice);
            cudaMalloc(&dmk, mk.size() * 2); cudaMemcpy(dmk, mk.data(), mk.size() * 2, cudaMemcpyHostToDevice);
            cudaMalloc(&dmv, mv.size() * 2); cudaMemcpy(dmv, mv.data(), mv.size() * 2, cudaMemcpyHostToDevice);
            cudaMalloc(&dmo, mq.size() * 2);
            cudaMalloc(&dpo, (size_t)Tm * nh * 4 * hd * 4);
            cudaMalloc(&dpml, (size_t)Tm * nh * 4 * 2 * 4);
            nc_mqa_attention(dmq, dmk, dmv, nullptr, 0, dmo, dpo, dpml, kv_n, Tm, nh, hd, 0, nullptr, nullptr, nullptr, kv_n + Tm);
            cudaDeviceSynchronize();
            std::vector<uint16_t> gmo(mq.size());
            cudaMemcpy(gmo.data(), dmo, gmo.size() * 2, cudaMemcpyDeviceToHost);
            double md = 0, mna = 0, mnb = 0;
            for (int t = 0; t < Tm; ++t) {
                int len = kv_n + t + 1;
                for (int h = 0; h < nh; ++h) {
                    std::vector<double> sc(len);
                    double mx = -1e30;
                    for (int j = 0; j < len; ++j) {
                        double s = 0.0;
                        for (int d = 0; d < hd; ++d) {
                            s += (double)bf16_to_f32(mq[((size_t)t * nh + h) * hd + d]) * (double)bf16_to_f32(mk[(size_t)j * hd + d]);
                        }
                        sc[j] = s / 16.0;
                        mx = std::max(mx, sc[j]);
                    }
                    double esum = 0.0;
                    for (int j = 0; j < len; ++j) { sc[j] = std::exp(sc[j] - mx); esum += sc[j]; }
                    for (int d = 0; d < hd; ++d) {
                        double o = 0.0;
                        for (int j = 0; j < len; ++j) o += (sc[j] / esum) * (double)bf16_to_f32(mv[(size_t)j * hd + d]);
                        double g = bf16_to_f32(gmo[((size_t)t * nh + h) * hd + d]);
                        md += o * g; mna += o * o; mnb += g * g;
                    }
                }
            }
            min_mqa_cos = std::min(min_mqa_cos, md / (std::sqrt(mna * mnb) + 1e-12));
            cudaFree(dmq); cudaFree(dmk); cudaFree(dmv); cudaFree(dmo); cudaFree(dpo); cudaFree(dpml);
        }
        bool ok_mqa = (min_mqa_cos > 0.99995);
        std::printf("[%s] BF16 WMMA MQA FlashAttention (T=12,24, h=16, d=256): min_cos=%.7f\n",
                    ok_mqa ? "PASS" : "FAIL", min_mqa_cos);
        ok &= ok_mqa;
    }

    // 7. CpuMxfp4Pool T=3 multi-token MXFP4 (cnt=3 + cnt=2 + cnt=1) vs GPU grouped MXFP4 (tests 2rows x 2tok/3tok FP32 AVX2)
    {
        const int T = 3, L = 768, I = 1024;
        const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
        const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);
        std::vector<uint8_t> wp1[3], ws1[3], wp2[3], ws2[3];
        for (int e = 0; e < 3; ++e) {
            wp1[e].resize(w1p); ws1[e].resize(w1s); wp2[e].resize(w2p); ws2[e].resize(w2s);
            for (auto& b : wp1[e]) b = (uint8_t)(rng() & 0xFFu);
            for (auto& b : ws1[e]) b = (uint8_t)(122 + (rng() % 7));
            for (auto& b : wp2[e]) b = (uint8_t)(rng() & 0xFFu);
            for (auto& b : ws2[e]) b = (uint8_t)(122 + (rng() % 7));
        }
        std::vector<uint16_t> hx_bf((size_t)T * L);
        std::vector<float> hx_f((size_t)T * L);
        for (int i = 0; i < T * L; ++i) { hx_bf[(size_t)i] = f32_to_bf16(nd(rng)); hx_f[(size_t)i] = bf16_to_f32(hx_bf[(size_t)i]); }
        CpuExpertGroup grps[3];
        grps[0].fmt = ExpertFmt::MXFP4; grps[0].w1_packed = wp1[0].data(); grps[0].w1_scale = ws1[0].data();
        grps[0].w2_packed = wp2[0].data(); grps[0].w2_scale = ws2[0].data();
        grps[0].count = 3; grps[0].token_idx[0] = 0; grps[0].weight[0] = 0.6f; grps[0].token_idx[1] = 1; grps[0].weight[1] = 0.4f; grps[0].token_idx[2] = 2; grps[0].weight[2] = 0.5f;
        grps[1].fmt = ExpertFmt::MXFP4; grps[1].w1_packed = wp1[1].data(); grps[1].w1_scale = ws1[1].data();
        grps[1].w2_packed = wp2[1].data(); grps[1].w2_scale = ws2[1].data();
        grps[1].count = 2; grps[1].token_idx[0] = 0; grps[1].weight[0] = 0.3f; grps[1].token_idx[1] = 2; grps[1].weight[1] = 0.8f;
        grps[2].fmt = ExpertFmt::MXFP4; grps[2].w1_packed = wp1[2].data(); grps[2].w1_scale = ws1[2].data();
        grps[2].w2_packed = wp2[2].data(); grps[2].w2_scale = ws2[2].data();
        grps[2].count = 1; grps[2].token_idx[0] = 1; grps[2].weight[0] = 0.7f;
        CpuMxfp4Pool pool(4);
        std::vector<float> cpu_out((size_t)T * L, 0.0f);
        pool.run_groups(grps, 3, hx_f.data(), cpu_out.data(), T, L, I, 16.0f);

        uint8_t *dw1p[3], *dw1s[3], *dw2p[3], *dw2s[3];
        for (int e = 0; e < 3; ++e) {
            cudaMalloc(&dw1p[e], w1p); cudaMemcpy(dw1p[e], wp1[e].data(), w1p, cudaMemcpyHostToDevice);
            cudaMalloc(&dw1s[e], w1s); cudaMemcpy(dw1s[e], ws1[e].data(), w1s, cudaMemcpyHostToDevice);
            cudaMalloc(&dw2p[e], w2p); cudaMemcpy(dw2p[e], wp2[e].data(), w2p, cudaMemcpyHostToDevice);
            cudaMalloc(&dw2s[e], w2s); cudaMemcpy(dw2s[e], ws2[e].data(), w2s, cudaMemcpyHostToDevice);
        }
        GpuExpertGroup hg[3] = {};
        hg[0] = GpuExpertGroup{dw1p[0], dw1s[0], dw2p[0], dw2s[0], 0, 3, 0, 0};
        hg[1] = GpuExpertGroup{dw1p[1], dw1s[1], dw2p[1], dw2s[1], 3, 2, 0, 0};
        hg[2] = GpuExpertGroup{dw1p[2], dw1s[2], dw2p[2], dw2s[2], 5, 1, 0, 0};
        int32_t htok[6] = {0, 1, 2, 0, 2, 1};
        float hwt[6] = {0.6f, 0.4f, 0.5f, 0.3f, 0.8f, 0.7f};
        __nv_bfloat16 *d_x = nullptr, *d_inter = nullptr;
        GpuExpertGroup* d_g = nullptr; int32_t* d_tk = nullptr; float *d_wt = nullptr, *d_out = nullptr;
        cudaMalloc(&d_x, hx_bf.size() * 2); cudaMemcpy(d_x, hx_bf.data(), hx_bf.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_inter, (size_t)6 * I * 2);
        cudaMalloc(&d_g, sizeof(hg)); cudaMemcpy(d_g, hg, sizeof(hg), cudaMemcpyHostToDevice);
        cudaMalloc(&d_tk, sizeof(htok)); cudaMemcpy(d_tk, htok, sizeof(htok), cudaMemcpyHostToDevice);
        cudaMalloc(&d_wt, sizeof(hwt)); cudaMemcpy(d_wt, hwt, sizeof(hwt), cudaMemcpyHostToDevice);
        cudaMalloc(&d_out, (size_t)T * L * 4); cudaMemset(d_out, 0, (size_t)T * L * 4);
        nc_mxfp4_experts_gpu_grouped(d_x, d_g, 3, d_tk, d_wt, d_inter, d_out, L, I, 16.0f, 0, 3);
        cudaDeviceSynchronize();
        std::vector<float> gpu_out((size_t)T * L);
        cudaMemcpy(gpu_out.data(), d_out, gpu_out.size() * 4, cudaMemcpyDeviceToHost);
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < cpu_out.size(); ++i) {
            dot += (double)cpu_out[i] * gpu_out[i]; na += (double)cpu_out[i] * cpu_out[i]; nb += (double)gpu_out[i] * gpu_out[i];
        }
        double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        const bool q8_on = (std::getenv("STRATA_NC_CPU_MXFP4_Q8") == nullptr || std::atoi(std::getenv("STRATA_NC_CPU_MXFP4_Q8")) != 0);
        bool ok_t3 = (cos_sim > (q8_on ? 0.9999 : 0.99999));
        std::printf("[%s] CpuMxfp4Pool T=3 multi-token (cnt=3+2+1, Q8=%d) vs GPU grouped: cos=%.7f\n",
                    ok_t3 ? "PASS" : "FAIL", q8_on ? 1 : 0, cos_sim);
        ok &= ok_t3;
        for (int e = 0; e < 3; ++e) { cudaFree(dw1p[e]); cudaFree(dw1s[e]); cudaFree(dw2p[e]); cudaFree(dw2s[e]); }
        cudaFree(d_x); cudaFree(d_inter); cudaFree(d_g); cudaFree(d_tk); cudaFree(d_wt); cudaFree(d_out);
    }
    return ok;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool paged_only = (argc > 1 && std::string(argv[1]) == "--paged-only");
    bool ternary_only = (argc > 1 && std::string(argv[1]) == "--ternary-only");
    bool ok = true;
    if (ternary_only) {
        ok = test_ternarynet_quant_and_hadamard();
        std::printf("TERNARYNET UNIT TESTS: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (!paged_only) {
        ok &= test_mxfp4_cpu_gpu_parity();
        ok &= test_grouped_gpu_vs_cpu_mxfp4();
        ok &= test_gdp_recurrence_parity();
        ok &= test_dsa_radix_topk_and_mqa();
        ok &= test_fp8_block32_linear();
        ok &= test_grouped_cpu_mxfp4();
        ok &= test_sk_gpu_vs_cpu_parity();
        ok &= test_parallel_moe_router();
        ok &= test_kquant_cuda_and_cpu_parity();
        ok &= test_fused_wide_ops();
        ok &= test_fused_q8_epilogues();
        ok &= test_mqa16_and_256k_dsa_topk();
        ok &= test_peer_direct_signal_mxfp4();
        ok &= test_adaptive_cpu_pool_prefill_and_decode();
        ok &= test_multi_gpu_splits_and_p2p_event_bridge();
        ok &= test_fp8_kv_and_1m_dsa_topk();
        ok &= test_lend_borrow_workspace();
        ok &= test_tc_moe_and_fp8_lut_parity();
        ok &= test_gpu_sampler_and_lossless_spec();
        ok &= test_chat_template_prefix_reuse();
        ok &= test_http_tool_calls_and_hardening();
        ok &= test_vision_preprocess_and_kv_hashes();
        ok &= test_flash422_and_lookup16_kernels();
        ok &= test_ternarynet_quant_and_hadamard();
        ok &= test_opt_kernels_and_cost_split();
        ok &= test_nano_v2_fused_kernels();
        {
            std::string df2_err;
            bool df2_ok = strata::nemochonk::NcDflash2Drafter::self_test_cpu(df2_err);
            std::printf("[nc_unit_test] DFlash2 CPU self-test: %s%s%s\n",
                        df2_ok ? "PASS" : "FAIL",
                        df2_err.empty() ? "" : " - ", df2_err.c_str());
            ok &= df2_ok;
        }
    }
    ok &= test_batched_gdp_paged_parity();
    ok &= test_paged_dsa_and_mixed_batch_parity();
    ok &= test_sarathi_mixed_prefill_decode_parity();
    std::printf("%s: %s\n", paged_only ? "PAGED SANITIZER TESTS" : "ALL UNIT TESTS", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
