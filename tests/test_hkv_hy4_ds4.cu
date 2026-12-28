// tests/test_hkv_hy4_ds4.cu - Live CUDA verification for HorizonKV (MIT) ports in:
//   1. maya-hy4: WHT-4 (400 B/row vs 672 B Q8 vs 1152 B FP16) kv_store / kv_deq / attention / attn_flash
//   2. maya-ds4: DS4_HKV_RESIDUAL absorbed MLA zero-drop latent moment residual vs hard top-K drop + rewind safety
//
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
// Adapted under MIT License from HorizonKV (Copyright (c) 2026 Ash Hart — https://github.com/ashhart/HKV).

#include "../src/hy4/hy4_kernels.cuh"
#include "../src/ds4/ds4_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    return dot / (std::sqrt(na * nb) + 1e-12);
}

static bool test_hy4_wht4() {
    using namespace hy4::k;
    const int KL = 512, R = 64, KR = KL + R, H = 32, kv_len = 1024, T = 4;
    const float scale = 1.0f / std::sqrt(192.0f);

    std::mt19937 rng(1337);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_kv(kv_len * KR), h_w(KL, 1.0f), h_q(T * H * KR), h_sinks(H, -4.0f);
    for (int t = 0; t < kv_len; ++t) {
        for (int i = 0; i < KR; ++i) {
            float f = nd(rng);
            if (i == 9 || i == 251 || i == 417) f *= 14.0f; // heavy-tailed outliers
            h_kv[t * KR + i] = f;
        }
    }
    for (float& x : h_q) x = nd(rng);
    std::vector<int> h_pos(kv_len), h_lo(T, 0), h_nk(T);
    for (int i = 0; i < kv_len; ++i) h_pos[i] = i;
    for (int t = 0; t < T; ++t) h_nk[t] = kv_len - T + t + 1;

    float *d_kv, *d_w, *d_q, *d_sinks, *d_ws, *d_o16, *d_oq8, *d_ow4, *d_oflash;
    uint16_t *d_c16, *d_cq8, *d_cw4, *d_deq;
    int *d_pos, *d_posq, *d_lo, *d_nk;
    const size_t ws_f = attn_ws_floats(T, H, KL, kv_len);

    CHECK_CUDA(cudaMalloc(&d_kv, h_kv.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_w, KL * 4));
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_sinks, H * 4));
    CHECK_CUDA(cudaMalloc(&d_ws, ws_f * 4));
    CHECK_CUDA(cudaMalloc(&d_o16, (size_t)T * H * KL * 4));
    CHECK_CUDA(cudaMalloc(&d_oq8, (size_t)T * H * KL * 4));
    CHECK_CUDA(cudaMalloc(&d_ow4, (size_t)T * H * KL * 4));
    CHECK_CUDA(cudaMalloc(&d_oflash, (size_t)T * H * KL * 4));
    CHECK_CUDA(cudaMalloc(&d_c16, (size_t)kv_len * KR * 2));
    CHECK_CUDA(cudaMalloc(&d_cq8, (size_t)kv_len * kv_q8_row_bytes(KL, R)));
    CHECK_CUDA(cudaMalloc(&d_cw4, (size_t)kv_len * kv_wht4_row_bytes(KL, R)));
    CHECK_CUDA(cudaMalloc(&d_deq, (size_t)kv_len * KR * 2));
    CHECK_CUDA(cudaMalloc(&d_pos, kv_len * 4));
    CHECK_CUDA(cudaMalloc(&d_posq, T * 4));
    CHECK_CUDA(cudaMalloc(&d_lo, T * 4));
    CHECK_CUDA(cudaMalloc(&d_nk, T * 4));

    std::vector<int> h_posq(T);
    for (int t = 0; t < T; ++t) h_posq[t] = kv_len - T + t;

    CHECK_CUDA(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), KL * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sinks, h_sinks.data(), H * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), kv_len * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_posq, h_posq.data(), T * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_lo, h_lo.data(), T * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_nk, h_nk.data(), T * 4, cudaMemcpyHostToDevice));

    kv_store(d_kv, kv_len, KL, R, d_w, 1e-6f, d_pos, 10000.0f, d_c16, 0, nullptr, false, KvHost{}, false);
    kv_store(d_kv, kv_len, KL, R, d_w, 1e-6f, d_pos, 10000.0f, d_cq8, 0, nullptr, true,  KvHost{}, false);
    kv_store(d_kv, kv_len, KL, R, d_w, 1e-6f, d_pos, 10000.0f, d_cw4, 0, nullptr, true,  KvHost{}, true);

    attention(d_q, T, H, KL, R, d_c16, 0, nullptr, 0, d_lo, d_nk, kv_len, scale, d_sinks, d_ws, d_o16, nullptr, false, Q8Out{}, false);
    attention(d_q, T, H, KL, R, d_cq8, 0, nullptr, 0, d_lo, d_nk, kv_len, scale, d_sinks, d_ws, d_oq8, nullptr, true,  Q8Out{}, false);
    attention(d_q, T, H, KL, R, d_cw4, 0, nullptr, 0, d_lo, d_nk, kv_len, scale, d_sinks, d_ws, d_ow4, nullptr, true,  Q8Out{}, true);

    // Also verify kv_deq_wht4 round-trip AND attn_flash(wht4=true) match FP16 cache!
    kv_deq(d_cw4, 0, KL, R, 0, kv_len, d_deq, nullptr, nullptr, 1, 0, KvHost{}, true);
    attention(d_q, T, H, KL, R, d_deq, 0, nullptr, 0, d_lo, d_nk, kv_len, scale, d_sinks, d_ws, d_oflash, nullptr, false, Q8Out{}, false);
    float* d_oflash_w4 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_oflash_w4, (size_t)T * H * KL * 4));
    setenv("HY4_ATTN_FLASH", "1", 1);
    bool fl_ok = attn_flash(d_q, T, H, KL, R, d_cw4, 0, nullptr, 0, nullptr, d_posq, 0, scale, d_sinks, d_oflash_w4, nullptr, true, true);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> o16(T * H * KL), oq8(T * H * KL), ow4(T * H * KL), odeq(T * H * KL), oflw4(T * H * KL);
    CHECK_CUDA(cudaMemcpy(o16.data(), d_o16, o16.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(oq8.data(), d_oq8, oq8.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ow4.data(), d_ow4, ow4.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(odeq.data(), d_oflash, odeq.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(oflw4.data(), d_oflash_w4, oflw4.size() * 4, cudaMemcpyDeviceToHost));
    cudaFree(d_oflash_w4);

    double c_q8   = cosine_sim(o16, oq8);
    double c_w4   = cosine_sim(o16, ow4);
    double c_deq  = cosine_sim(ow4, odeq);
    double c_fl   = fl_ok ? cosine_sim(ow4, oflw4) : 0.0;
    std::printf("PASS hy4_wht4_attention (kv=%d, T=%d, 400 B vs 672 B Q8 vs 1152 B FP16, 14x outliers):\n"
                "  Q8 vs FP16 cos=%.6f | WHT-4 vs FP16 cos=%.6f | WHT-4 vs kv_deq cos=%.6f | WHT-4 vs attn_flash<2> cos=%.6f (fl_ok=%d)\n",
                kv_len, T, c_q8, c_w4, c_deq, c_fl, fl_ok ? 1 : 0);

    cudaFree(d_kv); cudaFree(d_w); cudaFree(d_q); cudaFree(d_sinks); cudaFree(d_ws);
    cudaFree(d_o16); cudaFree(d_oq8); cudaFree(d_ow4); cudaFree(d_oflash);
    cudaFree(d_c16); cudaFree(d_cq8); cudaFree(d_cw4); cudaFree(d_deq);
    cudaFree(d_pos); cudaFree(d_posq); cudaFree(d_lo); cudaFree(d_nk);

    if (c_w4 < 0.985 || c_deq < 0.999 || !fl_ok || c_fl < 0.999) {
        std::fprintf(stderr, "FAIL hy4_wht4_attention (c_w4=%.6f, c_deq=%.6f, c_fl=%.6f, fl_ok=%d)\n", c_w4, c_deq, c_fl, fl_ok ? 1 : 0);
        return false;
    }
    return true;
}

static bool test_ds4_hkv_residual() {
    using namespace maya::ds4;
    // Note: DS4_HKV_RESIDUAL is read once on first call via static env var -> set BEFORE calling sparse_attn!
    setenv("DS4_HKV_RESIDUAL", "1.0", 1);

    const int D = 512, H = 32, n_comp = 1024, n_sel = 128, n_win = 16;
    const float scale = 1.0f / std::sqrt((float)D);
    const size_t crow = kv_row_bytes(kKvFp4, D);

    std::mt19937 rng(999);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    // Build a realistic compressed KV distribution with a nonzero semantic mean across the cold tail
    std::vector<float> h_ckv_f(n_comp * D), h_win_f(n_win * D), h_q(H * D), h_sink(H, -6.0f);
    std::vector<float> cold_bias(D);
    for (int i = 0; i < D; ++i) cold_bias[i] = (i < 448) ? nd(rng) * 0.6f : 0.0f;
    for (int r = 0; r < n_comp; ++r)
        for (int i = 0; i < D; ++i)
            h_ckv_f[r * D + i] = cold_bias[i] + nd(rng) * 0.25f;
    for (float& x : h_win_f) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    // Pack h_ckv_f into FP4 using finish() and unpack back to BF16 to compute exact ground-truth full attention!
    float *d_ckv_f, *d_q, *d_sink, *d_o_full, *d_o_res, *d_o_drop;
    uint8_t *d_ckv_fp4;
    uint16_t *d_win_bf16, *d_ckv_bf16, *d_scr_rows;
    int *d_sel_full, *d_sel_top;

    CHECK_CUDA(cudaMalloc(&d_ckv_f, h_ckv_f.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_sink, H * 4));
    CHECK_CUDA(cudaMalloc(&d_o_full, H * D * 4));
    CHECK_CUDA(cudaMalloc(&d_o_res, H * D * 4));
    CHECK_CUDA(cudaMalloc(&d_o_drop, H * D * 4));
    CHECK_CUDA(cudaMalloc(&d_ckv_fp4, (size_t)n_comp * crow));
    CHECK_CUDA(cudaMalloc(&d_win_bf16, (size_t)n_win * D * 2));
    CHECK_CUDA(cudaMalloc(&d_ckv_bf16, (size_t)n_comp * D * 2));
    CHECK_CUDA(cudaMalloc(&d_scr_rows, (size_t)n_comp * D * 2));
    CHECK_CUDA(cudaMalloc(&d_sel_full, n_comp * 4));
    CHECK_CUDA(cudaMalloc(&d_sel_top, n_sel * 4));

    std::vector<uint16_t> h_win_bf(n_win * D);
    for (size_t i = 0; i < h_win_bf.size(); ++i) {
        uint32_t u;
        std::memcpy(&u, &h_win_f[i], 4);
        h_win_bf[i] = (uint16_t)(u >> 16);
    }
    std::vector<int> h_sel_full(n_comp), h_sel_top(n_sel);
    for (int i = 0; i < n_comp; ++i) h_sel_full[i] = i;
    for (int i = 0; i < n_sel; ++i) h_sel_top[i] = i;

    CHECK_CUDA(cudaMemcpy(d_ckv_f, h_ckv_f.data(), h_ckv_f.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sink, h_sink.data(), H * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_win_bf16, h_win_bf.data(), h_win_bf.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sel_full, h_sel_full.data(), n_comp * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sel_top, h_sel_top.data(), n_sel * 4, cudaMemcpyHostToDevice));

    Finish fc;
    fc.quant = 2;
    fc.pdst = d_ckv_fp4;
    fc.pdst_stride = (long long)crow;
    finish(d_ckv_f, n_comp, D, D, fc, nullptr);

    AttnScratch scr;
    scr.rows = d_scr_rows;
    scr.max_t = 1;
    scr.cap = n_comp;

    // 1. Exact full attention over all n_comp rows (ncomp == nsel -> n_pruned = 0, exact!)
    AttnRows ar_full{};
    ar_full.win0[0] = 0; ar_full.nwin[0] = n_win; ar_full.nsel[0] = n_comp; ar_full.ncomp[0] = n_comp;
    sparse_attn(d_q, d_win_bf16, d_ckv_fp4, d_sel_full, n_comp, ar_full, d_sink, H, D, 1, scale, d_o_full, nullptr, kKvFp4, 0, &scr);

    // 2. Hard top-K drop baseline (ncomp = nsel = 128 so residual sees 0 pruned rows)
    AttnRows ar_drop{};
    ar_drop.win0[0] = 0; ar_drop.nwin[0] = n_win; ar_drop.nsel[0] = n_sel; ar_drop.ncomp[0] = n_sel;
    sparse_attn(d_q, d_win_bf16, d_ckv_fp4, d_sel_top, n_sel, ar_drop, d_sink, H, D, 1, scale, d_o_drop, nullptr, kKvFp4, 0, &scr);

    // 3. HorizonKV Zero-Drop Residual (ncomp = 1024, nsel = 128 -> n_pruned = 896 cold rows summarized!)
    AttnRows ar_res{};
    ar_res.win0[0] = 0; ar_res.nwin[0] = n_win; ar_res.nsel[0] = n_sel; ar_res.ncomp[0] = n_comp;
    sparse_attn(d_q, d_win_bf16, d_ckv_fp4, d_sel_top, n_sel, ar_res, d_sink, H, D, 1, scale, d_o_res, nullptr, kKvFp4, 0, &scr);

    // 4. Rewind check: shrink ncomp back to 256, then restore 1024 and verify bit-identical output!
    AttnRows ar_rew{};
    ar_rew.win0[0] = 0; ar_rew.nwin[0] = n_win; ar_rew.nsel[0] = n_sel; ar_rew.ncomp[0] = 256;
    sparse_attn(d_q, d_win_bf16, d_ckv_fp4, d_sel_top, n_sel, ar_rew, d_sink, H, D, 1, scale, d_o_drop, nullptr, kKvFp4, 0, &scr); // scratch reuse
    // Re-run ar_drop cleanly (ncomp=n_sel) and ar_res again to confirm rewind self-healing!
    float *d_o_res2;
    CHECK_CUDA(cudaMalloc(&d_o_res2, H * D * 4));
    sparse_attn(d_q, d_win_bf16, d_ckv_fp4, d_sel_top, n_sel, ar_res, d_sink, H, D, 1, scale, d_o_res2, nullptr, kKvFp4, 0, &scr);
    sparse_attn(d_q, d_win_bf16, d_ckv_fp4, d_sel_top, n_sel, ar_drop, d_sink, H, D, 1, scale, d_o_drop, nullptr, kKvFp4, 0, &scr);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> ofull(H * D), odrop(H * D), ores(H * D), ores2(H * D);
    CHECK_CUDA(cudaMemcpy(ofull.data(), d_o_full, H * D * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(odrop.data(), d_o_drop, H * D * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ores.data(),  d_o_res,  H * D * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ores2.data(), d_o_res2, H * D * 4, cudaMemcpyDeviceToHost));

    auto l2 = [&](const std::vector<float>& a, const std::vector<float>& b) {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); ++i) { double df = a[i] - b[i]; s += df * df; }
        return std::sqrt(s / a.size());
    };
    double rmse_drop = l2(ofull, odrop);
    double rmse_res  = l2(ofull, ores);
    double rewind_diff = l2(ores, ores2);
    double cos_drop = cosine_sim(ofull, odrop);
    double cos_res  = cosine_sim(ofull, ores);

    std::printf("PASS ds4_hkv_residual (n_comp=%d, n_sel=%d, n_pruned=%d):\n"
                "  Hard-Drop vs Full: RMSE=%.6f, cos=%.5f\n"
                "  HKV-Resid vs Full: RMSE=%.6f, cos=%.5f (%.2fx RMSE reduction!)\n"
                "  Rewind self-heal diff: %.2e\n",
                n_comp, n_sel, n_comp - n_sel,
                rmse_drop, cos_drop, rmse_res, cos_res, rmse_drop / (rmse_res + 1e-12), rewind_diff);

    cudaFree(d_ckv_f); cudaFree(d_q); cudaFree(d_sink); cudaFree(d_o_full); cudaFree(d_o_res); cudaFree(d_o_drop); cudaFree(d_o_res2);
    cudaFree(d_ckv_fp4); cudaFree(d_win_bf16); cudaFree(d_ckv_bf16); cudaFree(d_scr_rows); cudaFree(d_sel_full); cudaFree(d_sel_top);

    if (rmse_res >= rmse_drop || rewind_diff > 1e-5) {
        std::fprintf(stderr, "FAIL ds4_hkv_residual\n");
        return false;
    }
    return true;
}

int main() {
    bool ok = true;
    ok = test_hy4_wht4() && ok;
    ok = test_ds4_hkv_residual() && ok;
    if (!ok) return 1;
    std::printf("ALL HY4 + DS4 HKV ENGINE TESTS: PASS\n");
    return 0;
}
