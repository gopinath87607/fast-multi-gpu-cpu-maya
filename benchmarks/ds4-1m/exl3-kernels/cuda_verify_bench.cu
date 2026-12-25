// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
// Golden parity + microbenchmark harness for CUDA EXL3 kernels (sm_86 & sm_120)
// Usage: cuda_verify_bench --save <dir>   OR   cuda_verify_bench --check <dir>
#include "maya/kernels/exl3.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace x3 = maya::kernels::exl3;

#define CHECK(c) do { cudaError_t err_ = (c); if (err_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA ERR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); std::exit(1); } } while (0)

struct Rng {
    uint64_t s = 0x123456789ABCDEF0ull;
    uint32_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t) (s >> 16); }
};

static bool check_or_save(const std::string& path, bool save, const void* buf, size_t nbytes, const char* tag) {
    if (save) {
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f || std::fwrite(buf, 1, nbytes, f) != nbytes) {
            std::fprintf(stderr, "Failed to write %s\n", path.c_str()); std::exit(1);
        }
        std::fclose(f);
        return true;
    } else {
        std::vector<uint8_t> ref(nbytes);
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f || std::fread(ref.data(), 1, nbytes, f) != nbytes) {
            std::fprintf(stderr, "Failed to read %s\n", path.c_str()); std::exit(1);
        }
        std::fclose(f);
        if (std::memcmp(ref.data(), buf, nbytes) != 0) {
            size_t diffs = 0;
            for (size_t i = 0; i < nbytes; i += 4)
                if (std::memcmp(ref.data() + i, (const uint8_t*) buf + i, 4) != 0) ++diffs;
            std::fprintf(stderr, "PARITY FAIL [%s]: %zu / %zu dwords differ!\n", tag, diffs, nbytes / 4);
            return false;
        }
        return true;
    }
}

static float time_ms(cudaStream_t s, int warm, int reps, const std::function<void()>& fn) {
    for (int i = 0; i < warm; ++i) fn();
    CHECK(cudaStreamSynchronize(s));
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    CHECK(cudaEventRecord(a, s));
    for (int i = 0; i < reps; ++i) fn();
    CHECK(cudaEventRecord(b, s));
    CHECK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, a, b));
    CHECK(cudaEventDestroy(a)); CHECK(cudaEventDestroy(b));
    return ms / reps;
}

static bool run_device(int dev, bool save, const std::string& dir) {
    CHECK(cudaSetDevice(dev));
    cudaDeviceProp p{};
    CHECK(cudaGetDeviceProperties(&p, dev));
    std::printf("\n================ CUDA%d: %s (sm_%d%d, %d SMs) ================\n",
                dev, p.name, p.major, p.minor, p.multiProcessorCount);
    cudaStream_t s;
    CHECK(cudaStreamCreate(&s));
    x3::prepare(s);

    Rng rng;
    constexpr int E = 5120, FF = 2304;
    bool all_ok = true;

    // Allocate shared IO buffers
    float *d_x = nullptr, *d_y = nullptr;
    uint16_t *d_x16 = nullptr, *d_w16 = nullptr;
    CHECK(cudaMalloc(&d_x, (size_t) 64 * 8192 * sizeof(float)));
    CHECK(cudaMalloc(&d_y, (size_t) 1024 * 32768 * sizeof(float)));
    CHECK(cudaMalloc(&d_x16, (size_t) 1024 * 8192 * sizeof(uint16_t)));
    CHECK(cudaMalloc(&d_w16, (size_t) 8192 * 5120 * sizeof(uint16_t)));
    {
        std::vector<float> hx(64 * 8192);
        for (auto& v : hx) v = ((int)(rng.next() % 2001) - 1000) / 500.0f;
        CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        std::vector<uint16_t> hx16(1024 * 8192);
        for (auto& v : hx16) v = (uint16_t)(0x3800 | (rng.next() & 0x3ff) | ((rng.next() & 1u) << 15));
        CHECK(cudaMemcpy(d_x16, hx16.data(), hx16.size() * 2, cudaMemcpyHostToDevice));
    }

    // ---- 1. Dense MV + gemm_rows + reconstruct_inner_rows + reconstruct_rows
    struct DenseShape { const char* name; int k, n, k2; };
    DenseShape shapes[] = {
        {"shared_w1_K5", E, FF, 10},
        {"shared_w2_K5", FF, E, 10},
        {"wq_b_K5", 1280, 32768, 10},
        {"wo_b_K5", 8192, 5120, 10},
        {"idx_wqb_K6", 1280, 4096, 12},
        {"dspark_wqb_K4", 1280, 32768, 8},
        {"exp_w1_K3", E, FF, 6},
        {"exp_w1_K25", E, FF, 5},
    };
    std::printf("--- Dense MV / gemm_rows / recon_inner ---\n");
    for (const auto& sh : shapes) {
        size_t tb = x3::trellis_bytes_k2(sh.k, sh.n, sh.k2);
        uint32_t* d_tr = nullptr;
        uint16_t *d_suh = nullptr, *d_svh = nullptr;
        CHECK(cudaMalloc(&d_tr, tb));
        CHECK(cudaMalloc(&d_suh, (size_t) sh.k * 2));
        CHECK(cudaMalloc(&d_svh, (size_t) sh.n * 2));
        std::vector<uint32_t> htr(tb / 4);
        for (auto& w : htr) w = rng.next();
        std::vector<uint16_t> hsu(sh.k), hsv(sh.n);
        for (auto& v : hsu) v = (uint16_t)(0x3800 | (rng.next() & 0x3ff) | ((rng.next() & 1u) << 15));
        for (auto& v : hsv) v = (uint16_t)(0x3800 | (rng.next() & 0x3ff) | ((rng.next() & 1u) << 15));
        CHECK(cudaMemcpy(d_tr, htr.data(), tb, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_suh, hsu.data(), sh.k * 2, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_svh, hsv.data(), sh.n * 2, cudaMemcpyHostToDevice));

        x3::Mat m{};
        m.trellis = d_tr; m.suh = d_suh; m.svh = d_svh;
        m.k = sh.k; m.n = sh.n; m.k2 = sh.k2; m.cb = 2;

        std::printf("  %-15s (%5.2fMB): ", sh.name, tb / 1e6);
        for (int nc : {1, 2, 4, 6}) {
            x3::MvJob job{};
            job.m = &m; job.xf = d_x; job.y = d_y;
            job.ncol = nc; job.xf_cs = sh.k; job.y_cs = sh.n;
            CHECK(cudaMemsetAsync(d_y, 0, (size_t) nc * sh.n * 4, s));
            x3::mv(&job, 1, s);
            CHECK(cudaStreamSynchronize(s));
            std::vector<float> hy((size_t) nc * sh.n);
            CHECK(cudaMemcpy(hy.data(), d_y, hy.size() * 4, cudaMemcpyDeviceToHost));
            std::string f = dir + "/d" + std::to_string(dev) + "_mv_" + sh.name + "_nc" + std::to_string(nc) + ".bin";
            all_ok = check_or_save(f, save, hy.data(), hy.size() * 4, f.c_str()) && all_ok;

            float ms = time_ms(s, 10, 60, [&] { x3::mv(&job, 1, s); });
            std::printf("nc%d=%5.1fus(%3.0f) ", nc, ms * 1e3, tb / (ms * 1e6));
        }
        // gemm_rows (1024 rows) + parity on first 64 rows
        CHECK(cudaMemsetAsync(d_y, 0, (size_t) 64 * sh.n * 4, s));
        x3::gemm_rows(m, d_x16, sh.k, 64, d_y, sh.n, 0.0f, s);
        CHECK(cudaStreamSynchronize(s));
        std::vector<float> hgy((size_t) 64 * sh.n);
        CHECK(cudaMemcpy(hgy.data(), d_y, hgy.size() * 4, cudaMemcpyDeviceToHost));
        std::string fg = dir + "/d" + std::to_string(dev) + "_gemm_" + sh.name + ".bin";
        all_ok = check_or_save(fg, save, hgy.data(), hgy.size() * 4, fg.c_str()) && all_ok;

        float pms = time_ms(s, 5, 20, [&] { x3::gemm_rows(m, d_x16, sh.k, 1024, d_y, sh.n, 0.0f, s); });
        double tf = 2.0 * 1024.0 * sh.k * sh.n / (pms * 1e9);

        // reconstruct_inner_rows + reconstruct_rows (for shapes that fit in d_w16)
        float rms = 0.0f;
        if ((size_t) sh.k * sh.n <= (size_t) 8192 * 5120) {
            x3::reconstruct_inner_rows(m, d_w16, s);
            CHECK(cudaStreamSynchronize(s));
            std::vector<uint16_t> hw((size_t) sh.k * sh.n);
            CHECK(cudaMemcpy(hw.data(), d_w16, hw.size() * 2, cudaMemcpyDeviceToHost));
            std::string fr = dir + "/d" + std::to_string(dev) + "_inner_" + sh.name + ".bin";
            all_ok = check_or_save(fr, save, hw.data(), hw.size() * 2, fr.c_str()) && all_ok;
            rms = time_ms(s, 5, 30, [&] { x3::reconstruct_inner_rows(m, d_w16, s); });

            x3::reconstruct_rows(m, d_w16, false, s);
            CHECK(cudaStreamSynchronize(s));
            CHECK(cudaMemcpy(hw.data(), d_w16, hw.size() * 2, cudaMemcpyDeviceToHost));
            std::string fr2 = dir + "/d" + std::to_string(dev) + "_recon_" + sh.name + ".bin";
            all_ok = check_or_save(fr2, save, hw.data(), hw.size() * 2, fr2.c_str()) && all_ok;
        }
        std::printf("| pp1024=%4.2fms(%4.1fTF) | recIn=%.2fms\n", pms, tf, rms);
        CHECK(cudaFree(d_tr)); CHECK(cudaFree(d_suh)); CHECK(cudaFree(d_svh));
    }

    // ---- 2. Routed Experts: moe_gate_up + moe_down (T=1), win_experts (T=4), set_gate_up + set_down (pp 8x64)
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
        for (int ei = 0; ei < NEXP; ++ei) {
            std::vector<uint8_t> hb(blob_bytes);
            uint32_t* p32 = reinterpret_cast<uint32_t*>(hb.data());
            for (size_t i = 0; i < blob_bytes / 4; ++i) p32[i] = rng.next();
            for (int r = 0; r < 3; ++r) {
                int k = r < 2 ? E : FF, n = r < 2 ? FF : E;
                std::vector<uint16_t> s1(k), s2(n);
                for (auto& v : s1) v = (uint16_t)(0x3800 | (rng.next() & 0x3ff) | ((rng.next() & 1u) << 15));
                for (auto& v : s2) v = (uint16_t)(0x3800 | (rng.next() & 0x3ff) | ((rng.next() & 1u) << 15));
                std::memcpy(hb.data() + lay.suh[r], s1.data(), k * 2);
                std::memcpy(hb.data() + lay.svh[r], s2.data(), n * 2);
            }
            CHECK(cudaMemcpy(d_blobs + ei * blob_bytes, hb.data(), blob_bytes, cudaMemcpyHostToDevice));
        }

        unsigned long long* d_pptr = nullptr;
        float *d_pw = nullptr, *d_h = nullptr, *d_part = nullptr, *d_out = nullptr;
        CHECK(cudaMalloc(&d_pptr, 64 * sizeof(unsigned long long)));
        CHECK(cudaMalloc(&d_pw, 64 * sizeof(float)));
        CHECK(cudaMalloc(&d_h, (size_t) 64 * FF * sizeof(float)));
        CHECK(cudaMalloc(&d_part, (size_t) 64 * E * sizeof(float)));
        CHECK(cudaMalloc(&d_out, (size_t) 16 * E * sizeof(float)));
        unsigned long long hpptr[6];
        float hpw[6];
        for (int i = 0; i < 6; ++i) {
            hpptr[i] = (unsigned long long) (d_blobs + i * blob_bytes);
            hpw[i] = 0.1f + 0.03f * i;
        }
        CHECK(cudaMemcpy(d_pptr, hpptr, sizeof(hpptr), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_pw, hpw, sizeof(hpw), cudaMemcpyHostToDevice));

        x3::MoeArgs ma{};
        ma.plan_ptr = d_pptr; ma.plan_w = d_pw;
        ma.lay = lay; ma.k = 6; ma.n_embd = E; ma.n_ff = FF; ma.limit = 10.0f;

        CHECK(cudaMemsetAsync(d_out, 0, E * 4, s));
        x3::moe_gate_up(ma, d_x, d_h, s);
        x3::moe_down(ma, d_h, nullptr, d_out, s);
        CHECK(cudaStreamSynchronize(s));
        std::vector<float> hout(E);
        CHECK(cudaMemcpy(hout.data(), d_out, E * 4, cudaMemcpyDeviceToHost));
        std::string fm = dir + "/d" + std::to_string(dev) + "_moe_k" + std::to_string(k2) + ".bin";
        all_ok = check_or_save(fm, save, hout.data(), E * 4, fm.c_str()) && all_ok;

        float gu_ms = time_ms(s, 10, 60, [&] { x3::moe_gate_up(ma, d_x, d_h, s); });
        float dn_ms = time_ms(s, 10, 60, [&] { x3::moe_down(ma, d_h, nullptr, d_out, s); });

        // Prefill set_gate_up + set_down: 8 experts x 64 rows each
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

        x3::set_gate_up(sa, d_x, E, d_idx, d_h16, FF, s);
        x3::set_down(sa, d_h16, FF, d_y, E, s);
        CHECK(cudaStreamSynchronize(s));
        std::vector<float> hsy((size_t) 64 * E);
        CHECK(cudaMemcpy(hsy.data(), d_y, hsy.size() * 4, cudaMemcpyDeviceToHost));
        std::string fs = dir + "/d" + std::to_string(dev) + "_set_k" + std::to_string(k2) + ".bin";
        all_ok = check_or_save(fs, save, hsy.data(), hsy.size() * 4, fs.c_str()) && all_ok;

        float sgu_ms = time_ms(s, 5, 25, [&] { x3::set_gate_up(sa, d_x, E, d_idx, d_h16, FF, s); });
        float sdn_ms = time_ms(s, 5, 25, [&] { x3::set_down(sa, d_h16, FF, d_y, E, s); });

        double bw_dec = (6.0 * blob_bytes) / ((gu_ms + dn_ms) * 1e6);
        std::printf("  K=%.1f (k2=%d): T=1 gu=%5.1fus dn=%5.1fus tot=%5.1fus(%3.0fGB/s) | pp(8x64) gu=%4.2fms dn=%4.2fms tot=%4.2fms\n",
                    k2 / 2.0, k2, gu_ms * 1e3, dn_ms * 1e3, (gu_ms + dn_ms) * 1e3, bw_dec,
                    sgu_ms, sdn_ms, sgu_ms + sdn_ms);

        CHECK(cudaFree(d_bounds)); CHECK(cudaFree(d_idx)); CHECK(cudaFree(d_h16));
        CHECK(cudaFree(d_pptr)); CHECK(cudaFree(d_pw)); CHECK(cudaFree(d_h));
        CHECK(cudaFree(d_part)); CHECK(cudaFree(d_out)); CHECK(cudaFree(d_blobs));
    }

    CHECK(cudaFree(d_x)); CHECK(cudaFree(d_y)); CHECK(cudaFree(d_x16)); CHECK(cudaFree(d_w16));
    CHECK(cudaStreamDestroy(s));
    return all_ok;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s --save|--check <dir>\n", argv[0]); return 2; }
    bool save = std::strcmp(argv[1], "--save") == 0;
    std::string dir = argv[2];
    bool ok0 = run_device(0, save, dir);
    bool ok1 = run_device(1, save, dir);
    if (!save) std::printf("\nCUDA PARITY OVERALL: %s\n", (ok0 && ok1) ? "0 BIT DIFFS PASS" : "FAIL");
    return (ok0 && ok1) ? 0 : 1;
}
