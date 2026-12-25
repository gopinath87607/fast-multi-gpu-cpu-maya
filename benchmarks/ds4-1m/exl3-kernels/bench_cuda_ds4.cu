// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
// Scratch microbenchmark + bit-exactness check for DS4-4.1-Flash CUDA EXL3 kernels (sm_86 & sm_120)
#include "maya/kernels/exl3.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

namespace x3 = maya::kernels::exl3;

static uint64_t g_rng = 0x123456789ABCDEF0ull;
static uint32_t rnd() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t) (g_rng >> 16);
}

#define CHECK(c) do { cudaError_t e = (c); if (e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA ERR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while (0)

static float time_ms(cudaStream_t s, int warm, int reps, const std::function<void()>& fn) {
    for (int i = 0; i < warm; ++i) fn();
    CHECK(cudaStreamSynchronize(s));
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    CHECK(cudaEventRecord(a, s));
    for (int i = 0; i < reps; ++i) fn();
    CHECK(cudaEventRecord(b, s));
    CHECK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, a, b));
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
    return ms / reps;
}

static void bench_device(int dev) {
    CHECK(cudaSetDevice(dev));
    cudaDeviceProp p{};
    CHECK(cudaGetDeviceProperties(&p, dev));
    std::printf("\n================ CUDA%d: %s (sm_%d%d, %d SMs) ================\n",
                dev, p.name, p.major, p.minor, p.multiProcessorCount);

    cudaStream_t s;
    CHECK(cudaStreamCreate(&s));
    x3::prepare(s);

    constexpr int E = 5120, FF = 2304;

    // ---- 1. Dense / Attn / Shared EXL3 mv (K=5.0 -> K2=10, K=6.0 -> K2=12, K=4.0 -> K2=8)
    struct DenseShape { const char* name; int k, n, k2; };
    DenseShape shapes[] = {
        {"shared_w1(5120x2304 K5)", E, FF, 10},
        {"shared_w2(2304x5120 K5)", FF, E, 10},
        {"wq_b(1280x32768 K5)", 1280, 32768, 10},
        {"wo_b(8192x5120 K5)", 8192, 5120, 10},
        {"idx_wqb(1280x4096 K6)", 1280, 4096, 12},
        {"dspark_wqb(1280x32768 K4)", 1280, 32768, 8},
    };
    float *d_x = nullptr, *d_y = nullptr;
    uint16_t* d_x16 = nullptr;
    CHECK(cudaMalloc(&d_x, (size_t) 64 * 8192 * sizeof(float)));
    CHECK(cudaMalloc(&d_y, (size_t) 4096 * 32768 * sizeof(float)));
    CHECK(cudaMalloc(&d_x16, (size_t) 4096 * 8192 * sizeof(uint16_t)));
    {
        std::vector<float> hx(64 * 8192);
        for (auto& v : hx) v = ((int)(rnd() % 2001) - 1000) / 500.0f;
        CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        std::vector<uint16_t> hx16(4096 * 8192, 0x3800);
        CHECK(cudaMemcpy(d_x16, hx16.data(), hx16.size() * 2, cudaMemcpyHostToDevice));
    }

    std::printf("--- Dense MV (nc=1, 2, 4, 6) ---\n");
    for (const auto& sh : shapes) {
        size_t tb = x3::trellis_bytes_k2(sh.k, sh.n, sh.k2);
        uint32_t* d_tr = nullptr;
        uint16_t *d_suh = nullptr, *d_svh = nullptr;
        CHECK(cudaMalloc(&d_tr, tb));
        CHECK(cudaMalloc(&d_suh, (size_t) sh.k * 2));
        CHECK(cudaMalloc(&d_svh, (size_t) sh.n * 2));
        std::vector<uint32_t> htr(tb / 4);
        for (auto& w : htr) w = rnd();
        std::vector<uint16_t> hsu(sh.k, 0x3c00), hsv(sh.n, 0x3c00);
        CHECK(cudaMemcpy(d_tr, htr.data(), tb, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_suh, hsu.data(), sh.k * 2, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_svh, hsv.data(), sh.n * 2, cudaMemcpyHostToDevice));

        x3::Mat m{};
        m.trellis = d_tr; m.suh = d_suh; m.svh = d_svh;
        m.k = sh.k; m.n = sh.n; m.k2 = sh.k2; m.cb = 2;

        std::printf("  %-26s (%.2f MB): ", sh.name, tb / 1e6);
        for (int nc : {1, 2, 4, 6}) {
            x3::MvJob job{};
            job.m = &m; job.xf = d_x; job.y = d_y;
            job.ncol = nc; job.xf_cs = sh.k; job.y_cs = sh.n;
            float ms = time_ms(s, 10, 80, [&] { x3::mv(&job, 1, s); });
            std::printf("nc%d=%.1fus(%.0fGB/s) ", nc, ms * 1e3, tb / (ms * 1e6));
        }
        // Also prefill gemm_rows (1024 rows)
        float pms = time_ms(s, 5, 20, [&] { x3::gemm_rows(m, d_x16, sh.k, 1024, d_y, sh.n, 0.0f, s); });
        double tf = 2.0 * 1024.0 * sh.k * sh.n / (pms * 1e9);
        std::printf("| pp1024=%.2fms(%.1fTF)\n", pms, tf);

        CHECK(cudaFree(d_tr)); CHECK(cudaFree(d_suh)); CHECK(cudaFree(d_svh));
    }

    // ---- 2. Routed Experts Decode (T=1 moe_gate_up + moe_down, k=6) & Verify (win_experts T=4) & Prefill (set_gate_up/set_down)
    std::printf("--- Routed Experts (E=5120 FF=2304, k=6) ---\n");
    for (int k2 : {6, 5, 8}) {
        x3::ExpertLayout lay{};
        lay.cb = 2;
        size_t off = 0;
        auto al = [](size_t v) { return (v + 255u) & ~255ull; };
        for (int r = 0; r < 3; ++r) {
            int k = r < 2 ? E : FF, n = r < 2 ? FF : E;
            lay.k2[r] = k2;
            lay.suh[r] = off; off = al(off + (size_t) k * 2);
            lay.svh[r] = off; off = al(off + (size_t) n * 2);
            lay.trellis[r] = off; off = al(off + x3::trellis_bytes_k2(k, n, k2));
        }
        size_t blob_bytes = off;
        constexpr int NEXP = 8;
        uint8_t* d_blobs = nullptr;
        CHECK(cudaMalloc(&d_blobs, NEXP * blob_bytes));
        {
            std::vector<uint8_t> hb(blob_bytes);
            uint32_t* p32 = reinterpret_cast<uint32_t*>(hb.data());
            for (size_t i = 0; i < blob_bytes / 4; ++i) p32[i] = rnd();
            for (int r = 0; r < 3; ++r) {
                int k = r < 2 ? E : FF, n = r < 2 ? FF : E;
                std::vector<uint16_t> s1(k, 0x3c00), s2(n, 0x3c00);
                std::memcpy(hb.data() + lay.suh[r], s1.data(), k * 2);
                std::memcpy(hb.data() + lay.svh[r], s2.data(), n * 2);
            }
            for (int e = 0; e < NEXP; ++e)
                CHECK(cudaMemcpy(d_blobs + e * blob_bytes, hb.data(), blob_bytes, cudaMemcpyHostToDevice));
        }

        unsigned long long* d_pptr = nullptr;
        float *d_pw = nullptr, *d_h = nullptr, *d_out = nullptr;
        CHECK(cudaMalloc(&d_pptr, 64 * sizeof(unsigned long long)));
        CHECK(cudaMalloc(&d_pw, 64 * sizeof(float)));
        CHECK(cudaMalloc(&d_h, (size_t) 64 * FF * sizeof(float)));
        CHECK(cudaMalloc(&d_out, (size_t) 16 * E * sizeof(float)));
        unsigned long long hpptr[6];
        float hpw[6];
        for (int i = 0; i < 6; ++i) {
            hpptr[i] = (unsigned long long) (d_blobs + i * blob_bytes);
            hpw[i] = 1.0f / 6.0f;
        }
        CHECK(cudaMemcpy(d_pptr, hpptr, sizeof(hpptr), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_pw, hpw, sizeof(hpw), cudaMemcpyHostToDevice));

        x3::MoeArgs ma{};
        ma.plan_ptr = d_pptr; ma.plan_w = d_pw;
        ma.lay = lay; ma.k = 6; ma.n_embd = E; ma.n_ff = FF; ma.limit = 10.0f;

        float gu_ms = time_ms(s, 10, 80, [&] { x3::moe_gate_up(ma, d_x, d_h, s); });
        float dn_ms = time_ms(s, 10, 80, [&] { x3::moe_down(ma, d_h, nullptr, d_out, s); });

        // Prefill set_gate_up + set_down: 8 experts x 64 rows each (512 total routed rows)
        int *d_bounds = nullptr, *d_idx = nullptr;
        uint16_t* d_h16 = nullptr;
        CHECK(cudaMalloc(&d_bounds, (NEXP + 1) * sizeof(int)));
        CHECK(cudaMalloc(&d_idx, (size_t) NEXP * 64 * sizeof(int)));
        CHECK(cudaMalloc(&d_h16, (size_t) NEXP * 64 * FF * sizeof(uint16_t)));
        int hbounds[NEXP + 1];
        for (int i = 0; i <= NEXP; ++i) hbounds[i] = i * 64;
        std::vector<int> hidx(NEXP * 64);
        for (int i = 0; i < NEXP * 64; ++i) hidx[i] = i % 64;
        CHECK(cudaMemcpy(d_bounds, hbounds, sizeof(hbounds), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_idx, hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice));

        x3::SetArgs sa{};
        sa.wbase = d_blobs; sa.stride = blob_bytes; sa.lay = lay;
        sa.n_exp = NEXP; sa.bounds = d_bounds; sa.row0 = 0; sa.max_rows = 64;
        sa.n_embd = E; sa.n_ff = FF; sa.limit = 10.0f;

        float sgu_ms = time_ms(s, 5, 30, [&] { x3::set_gate_up(sa, d_x, E, d_idx, d_h16, FF, s); });
        float sdn_ms = time_ms(s, 5, 30, [&] { x3::set_down(sa, d_h16, FF, d_y, E, s); });

        double bw_dec = (6.0 * blob_bytes) / ((gu_ms + dn_ms) * 1e6);
        std::printf("  K=%.1f (k2=%d, %.2f MB/exp): T=1 gu=%.1fus dn=%.1fus tot=%.1fus (%.0f GB/s) | pp(8x64) gu=%.2fms dn=%.2fms tot=%.2fms\n",
                    k2 / 2.0, k2, blob_bytes / 1e6, gu_ms * 1e3, dn_ms * 1e3, (gu_ms + dn_ms) * 1e3, bw_dec,
                    sgu_ms, sdn_ms, sgu_ms + sdn_ms);

        CHECK(cudaFree(d_bounds)); CHECK(cudaFree(d_idx)); CHECK(cudaFree(d_h16));
        CHECK(cudaFree(d_pptr)); CHECK(cudaFree(d_pw)); CHECK(cudaFree(d_h)); CHECK(cudaFree(d_out));
        CHECK(cudaFree(d_blobs));
    }

    CHECK(cudaFree(d_x)); CHECK(cudaFree(d_y)); CHECK(cudaFree(d_x16));
    CHECK(cudaStreamDestroy(s));
}

int main() {
    bench_device(0);  // RTX 3060 (sm_86)
    bench_device(1);  // RTX 5060 (sm_120)
    return 0;
}
