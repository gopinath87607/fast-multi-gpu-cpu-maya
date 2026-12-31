// tests/test_maya_opt_suite.cpp - Pure-CPU unit tests for LocalMaxxer & NimbleChonk ported optimizations.
// Runs with ZERO GPU allocation so it is safe to run alongside live production GPU inference.
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya

#include "maya/head2_bf16.cuh"
#include "maya/route_pred.hpp"
#include "maya/topic_prior.hpp"
#include "nc_direct_io.hpp"
#include "nc_nvfp4.hpp"
#include "nc_radix_cache.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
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

void test_head2_bit_exact() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    const int V = 256;
    const int D = 128;
    std::vector<uint16_t> W((size_t)V * D);
    for (size_t i = 0; i < W.size(); ++i) W[i] = f32_to_bf16_rn(nd(rng));
    // Inject extreme outliers & exact zeros to trigger exception path and exponent corners
    W[3 * D + 17] = f32_to_bf16_rn(18.5f);
    W[3 * D + 18] = f32_to_bf16_rn(-22.25f);
    W[7 * D + 0]  = 0u;
    W[7 * D + 1]  = 0x8000u; // -0.0

    maya::head2::Head2HostPack pack;
    std::string err;
    CHECK(maya::head2::pack_bf16_host(W.data(), V, D, pack, &err), ("pack_bf16_host failed: " + err).c_str());
    CHECK(pack.rows == V && pack.cols == D, "pack dims mismatch");
    CHECK(pack.H.size() == (size_t)V * pack.hb, "H plane size");
    CHECK(pack.L.size() == (size_t)V * pack.lb, "L plane size");
    CHECK(pack.rowptr.size() == (size_t)V + 1, "rowptr size");

    // 0 ULP exact bit-for-bit roundtrip
    std::vector<uint16_t> unpacked(W.size(), 0u);
    maya::head2::unpack_bf16_host(pack, unpacked.data());
    for (size_t i = 0; i < W.size(); ++i) {
        float orig = bf16_to_f32(W[i]);
        float got  = bf16_to_f32(unpacked[i]);
        CHECK(orig == got, "head2 unpack value mismatch (not 0 ULP!)");
    }

    // Certified argmax vs exact full dot over 32 random probes
    std::vector<float> x(D);
    std::vector<float> logits(V);
    for (int p = 0; p < 32; ++p) {
        for (int d = 0; d < D; ++d) x[d] = nd(rng);
        maya::head2::cpu_full_dot_f32(pack, x.data(), logits.data());
        int ref_best = 0;
        float ref_val = -1e30f;
        for (int v = 0; v < V; ++v) {
            float s = 0.0f;
            for (int d = 0; d < D; ++d) s += bf16_to_f32(W[(size_t)v * D + d]) * x[d];
            CHECK(std::fabs(s - logits[v]) < 1e-4f, "cpu_full_dot_f32 drifted from BF16 dot");
            if (logits[v] > ref_val) { ref_val = logits[v]; ref_best = v; }
        }
        int cert_best = -1;
        float cert_val = 0.0f;
        int rescored = 0;
        CHECK(maya::head2::cpu_select_argmax(pack, x.data(), cert_best, cert_val, &rescored),
              "cpu_select_argmax failed");
        CHECK(cert_best == ref_best, "certified argmax mismatch");
        CHECK(std::fabs(cert_val - ref_val) < 1e-5f, "certified argmax score mismatch");
    }
    std::printf("PASS test_head2_bit_exact (0-ULP pack/unpack + certified argmax)\n");
}

void test_route_pred_online_and_wmp1() {
    // 1. Online Markov predictor (zero external file)
    maya::opt::RoutePred online;
    online.init(4, 32, 4);
    CHECK(online.ready() && !online.has_wmp(), "online RoutePred init failed");
    const int l0[4] = {1, 5, 9, 13};
    const int l1[4] = {2, 6, 10, 14};
    for (int step = 0; step < 8; ++step) {
        online.note(0, l0, 4, 0);
        online.note(1, l1, 4, 0);
    }
    online.note(0, l0, 4, 0);
    CHECK(online.predict_next(0, nullptr, 0) != nullptr, "predict_next returned null");
    int pred[8] = {};
    int n_pred = online.top_m(4, pred, 0);
    CHECK(n_pred == 4, "online top_m returned wrong count");
    int hits = 0;
    for (int i = 0; i < n_pred; ++i) {
        for (int j = 0; j < 4; ++j) if (pred[i] == l1[j]) ++hits;
    }
    CHECK(hits == 4, "online Markov predictor missed learned transition");

    // 2. Synthetic WMP1 binary file loader
    const std::string wmp_path = "/tmp/test_maya_opt_wmp1.bin";
    {
        const int L = 2, E = 16, R = 8, H = 4;
        std::ofstream ofs(wmp_path, std::ios::binary);
        CHECK((bool)ofs, "open temp WMP1 failed");
        const char magic[4] = {'W', 'M', 'P', '1'};
        int32_t rank = R;
        ofs.write(magic, 4);
        ofs.write(reinterpret_cast<const char*>(&rank), 4);
        std::vector<float> c0((size_t)E, 0.0f);
        std::vector<float> U((size_t)H * R, 0.0f);
        std::vector<float> P((size_t)R * E, 0.0f);
        U[0 * R + 0] = 2.0f;
        P[0 * E + 7] = 5.0f;
        P[0 * E + 3] = 3.0f;
        c0[11] = 1.5f;
        ofs.write(reinterpret_cast<const char*>(c0.data()), (std::streamsize)(c0.size() * 4));
        ofs.write(reinterpret_cast<const char*>(U.data()), (std::streamsize)(U.size() * 4));
        ofs.write(reinterpret_cast<const char*>(P.data()), (std::streamsize)(P.size() * 4));
        // L - 1 = 1 transition layer
        std::vector<float> wc((size_t)E, 0.0f);
        float wsc[3] = {1.0f, 1.0f, 1.0f};
        std::vector<int8_t> ww(3u * (size_t)E * (size_t)E, 0);
        ofs.write(reinterpret_cast<const char*>(wc.data()), (std::streamsize)(wc.size() * 4));
        ofs.write(reinterpret_cast<const char*>(wsc), sizeof(wsc));
        ofs.write(reinterpret_cast<const char*>(ww.data()), (std::streamsize)ww.size());
    }
    maya::opt::RoutePred wmp;
    wmp.init(2, 16, 4);
    std::string err;
    CHECK(wmp.load_wmp1(wmp_path, 4, &err), ("WMP1 load failed: " + err).c_str());
    CHECK(wmp.has_wmp(), "WMP1 flag should be true");
    float emb[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    CHECK(wmp.predict_first(42, emb, 0) != nullptr, "WMP1 predict_first failed");
    int wpred[4] = {};
    int wn = wmp.top_m(3, wpred, 0);
    CHECK(wn == 3 && wpred[0] == 7 && wpred[1] == 3 && wpred[2] == 11, "WMP1 top-3 mismatch");
    std::filesystem::remove(wmp_path);
    std::printf("PASS test_route_pred_online_and_wmp1\n");
}

void test_topic_prior_roundtrip() {
    const std::string tpath = "/tmp/test_maya_opt_topics.bin";
    maya::opt::topics::Library lib;
    lib.n_ord = 2;
    lib.n_exp = 16;
    lib.ident = 0x1122334455667788ULL;

    // Row 0: topic A strongly uses expert 5 in layer 0 and expert 12 in layer 1
    std::vector<uint32_t> counts_a(32, 0u);
    counts_a[0 * 16 + 5]  = 80u;
    counts_a[1 * 16 + 12] = 75u;
    maya::opt::topics::add_row(lib, counts_a.data(), 100u);

    // Row 1: topic B strongly uses expert 1 in layer 0 and expert 2 in layer 1
    std::vector<uint32_t> counts_b(32, 0u);
    counts_b[0 * 16 + 1] = 90u;
    counts_b[1 * 16 + 2] = 85u;
    maya::opt::topics::add_row(lib, counts_b.data(), 100u);

    std::string err;
    CHECK(maya::opt::topics::save(tpath, lib, &err), ("topics::save failed: " + err).c_str());
    auto lib2 = maya::opt::topics::load(tpath, 2, 16, lib.ident, &err);
    CHECK(lib2 != nullptr && lib2->rows == 2, ("topics::load failed: " + err).c_str());

    // Wrong checkpoint ident must be rejected
    CHECK(maya::opt::topics::load(tpath, 2, 16, lib.ident ^ 1ULL, &err) == nullptr,
          "wrong ident must fail topics::load");

    // Verify FNV-1a corruption detection
    {
        std::fstream fs(tpath, std::ios::in | std::ios::out | std::ios::binary);
        fs.seekp(-1, std::ios::end);
        char c = 0;
        fs.read(&c, 1);
        c ^= 0x55;
        fs.seekp(-1, std::ios::end);
        fs.write(&c, 1);
    }
    CHECK(maya::opt::topics::load(tpath, 2, 16, lib.ident, &err) == nullptr,
          "corrupted topic file should fail FNV-1a check");

    // Async Worker update & prior ranking
    maya::opt::topics::Worker worker(lib2);
    std::vector<float> hist(32, 0.0f);
    worker.post(counts_a, hist);
    std::vector<float> prior;
    for (int tries = 0; tries < 200 && !worker.take(prior); ++tries) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(prior.size() == 32, "worker failed to produce prior");
    CHECK(prior[0 * 16 + 5] > prior[0 * 16 + 1], "worker prior should rank topic A expert 5 above topic B expert 1");
    CHECK(prior[1 * 16 + 12] > prior[1 * 16 + 2], "worker prior should rank topic A expert 12 above topic B expert 2");

    std::filesystem::remove(tpath);
    std::printf("PASS test_topic_prior_roundtrip\n");
}

void test_nvfp4_rht128_accuracy() {
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const int N = 64, K = 256;
    std::vector<float> W((size_t)N * K);
    for (size_t i = 0; i < W.size(); ++i) W[i] = nd(rng);
    // Inject strong channel outliers (what RHT-128 specifically protects against!)
    for (int r = 0; r < N; ++r) {
        W[(size_t)r * K + 7]  *= 12.0f;
        W[(size_t)r * K + 19] *= 10.0f;
    }

    std::vector<uint8_t> packed, scales;
    float ts = 1.0f;
    CHECK(strata::nemochonk::nc_quantize_f32_to_nvfp4_rht128(W.data(), N, K, packed, scales, ts),
          "nc_quantize_f32_to_nvfp4_rht128 failed");
    CHECK(packed.size() == (size_t)N * (K / 2), "packed size mismatch");
    CHECK(scales.size() == (size_t)N * (K / 16), "scales size mismatch");

    std::vector<float> x(K);
    for (int c = 0; c < K; ++c) x[c] = nd(rng);
    std::vector<float> y_ref(N, 0.0f), y_q(N, 0.0f);
    for (int r = 0; r < N; ++r) {
        double acc = 0.0;
        for (int c = 0; c < K; ++c) acc += (double)W[(size_t)r * K + c] * (double)x[c];
        y_ref[r] = (float)acc;
    }
    strata::nemochonk::nc_nvfp4_rht128_matvec_cpu(packed.data(), scales.data(), ts, x.data(), N, K, y_q.data());

    double dot = 0.0, n_ref = 0.0, n_q = 0.0;
    for (int r = 0; r < N; ++r) {
        dot   += (double)y_ref[r] * (double)y_q[r];
        n_ref += (double)y_ref[r] * (double)y_ref[r];
        n_q   += (double)y_q[r]   * (double)y_q[r];
    }
    double cos_sim = dot / (std::sqrt(n_ref * n_q) + 1e-12);
    CHECK(cos_sim > 0.985, "NVFP4 RHT-128 cosine similarity too low");
    std::printf("PASS test_nvfp4_rht128_accuracy (cos_sim=%.5f with 12x channel outliers)\n", cos_sim);
}

void test_direct_io_and_crc32c() {
    const std::string fpath = "/tmp/test_maya_direct_io.ncrdx";
    std::vector<uint8_t> payload(131072 + 137); // intentionally non-page-aligned length!
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = (uint8_t)((i * 131u + 7u) & 0xFFu);

    std::string err;
    const uint64_t ckpt_id = 0xCAFEBABE12345679ULL;
    CHECK(strata::nemochonk::nc_direct_write_crc32c_file(fpath, payload.data(), payload.size(), ckpt_id, err, true),
          ("direct write failed: " + err).c_str());

    // Peek header without loading full payload
    strata::nemochonk::NcDirectDiskHeader hdr{};
    CHECK(strata::nemochonk::nc_direct_peek_crc32c_header(fpath, hdr, err, true),
          ("direct peek failed: " + err).c_str());
    CHECK(hdr.ckpt_id == ckpt_id && hdr.payload_bytes == payload.size(), "header fields mismatch");

    // Full read & exact verification
    std::vector<uint8_t> got;
    CHECK(strata::nemochonk::nc_direct_read_crc32c_file(fpath, ckpt_id, got, err, true),
          ("direct read failed: " + err).c_str());
    CHECK(got == payload, "direct I/O roundtrip bytes mismatch");

    // Wrong ckpt_id must be rejected cleanly
    std::vector<uint8_t> bad;
    CHECK(!strata::nemochonk::nc_direct_read_crc32c_file(fpath, ckpt_id ^ 2ULL, bad, err, true),
          "wrong ckpt_id must be rejected");

    // Corrupt a payload byte -> CRC32C must catch it!
    {
        std::fstream fs(fpath, std::ios::in | std::ios::out | std::ios::binary);
        fs.seekp(4096 + 500, std::ios::beg);
        char c = 0;
        fs.read(&c, 1);
        c ^= 0xFF;
        fs.seekp(4096 + 500, std::ios::beg);
        fs.write(&c, 1);
    }
    CHECK(!strata::nemochonk::nc_direct_read_crc32c_file(fpath, ckpt_id, bad, err, true),
          "corrupted payload must fail CRC32C");

    std::filesystem::remove(fpath);
    std::printf("PASS test_direct_io_and_crc32c\n");
}

void test_radix_cache_and_semantic_json() {
    // 1. Semantic JSON canonicalization
    std::string a = strata::nemochonk::nc_canonicalize_json_str(R"({ "z": 1, "a": { "d": [1, 2], "c": true } })");
    std::string b = strata::nemochonk::nc_canonicalize_json_str(R"({"a":{"c":true,"d":[1,2]},"z":1})");
    CHECK(a == b, "semantic JSON canonicalization mismatch");
    CHECK(strata::nemochonk::nc_canonicalize_json_str("") == "{}", "empty string -> {}");
    CHECK(strata::nemochonk::nc_canonicalize_json_str("   ") == "{}", "whitespace -> {}");

    // 2. 5-tier Radix Cache: turn-rewind, fork protection, ancestor superseding, NVMe Tier 5 lookup
    const std::string rdir = "/tmp/test_maya_radix_dir";
    std::filesystem::remove_all(rdir);
    strata::nemochonk::NcRadixCache cache;
    cache.configure_disk(rdir, 0.01, 256); // ~10 MiB budget
    CHECK(cache.disk_enabled(), "radix disk dir init failed");

    std::vector<uint64_t> turn1(500), turn2(900), branch2(950);
    for (int i = 0; i < 500; ++i) turn1[(size_t)i] = (uint64_t)(i + 1);
    for (int i = 0; i < 900; ++i) turn2[(size_t)i] = (uint64_t)(i + 1);
    for (int i = 0; i < 500; ++i) branch2[(size_t)i] = (uint64_t)(i + 1);
    for (int i = 500; i < 950; ++i) branch2[(size_t)i] = (uint64_t)(10000 + i);

    auto touch_file = [&](const std::string& p, size_t sz) {
        std::ofstream ofs(p, std::ios::binary);
        std::vector<char> z(sz, 0x42);
        ofs.write(z.data(), (std::streamsize)z.size());
    };

    // Save turn1 -> turn2 (linear growth -> turn1 disk file should be superseded!)
    std::string p1 = cache.make_disk_path(turn1, 0);
    touch_file(p1, 4096);
    cache.record_turn_anchor(turn1, 0, true);
    cache.register_disk_checkpoint(turn1, 0, p1, 4096);
    CHECK(cache.disk_entry_count() == 1, "expected 1 disk entry after turn1");

    std::string p2 = cache.make_disk_path(turn2, 0);
    touch_file(p2, 8192);
    cache.register_disk_checkpoint(turn2, 0, p2, 8192);
    CHECK(cache.stats().disk_superseded == 1, "linear ancestor turn1 should be superseded by turn2");
    CHECK(!std::filesystem::exists(p1), "superseded disk file should be removed");
    CHECK(cache.disk_entry_count() == 1, "expected 1 disk entry after linear supersede");

    // Tier 2: 1-turn radix-turn-rewind hit on turn1 anchor when prompt forks after turn1
    auto r_rewind = cache.resolve(branch2, 0, 500, false);
    CHECK(r_rewind.tier == strata::nemochonk::RadixTier::TURN_REWIND && r_rewind.matched_tokens == 500,
          "expected Tier 2 radix-turn-rewind hit");

    // Tier 5: NVMe Radix hit beats stale RAM reuse (0 tokens in RAM, 900 on NVMe)
    auto r_nvme = cache.resolve(turn2, 0, 0, false);
    CHECK(r_nvme.tier == strata::nemochonk::RadixTier::NVME_RADIX &&
          r_nvme.matched_tokens == 900 && r_nvme.disk_path == p2,
          "expected Tier 5 nvme-radix hit");

    std::filesystem::remove_all(rdir);
    std::printf("PASS test_radix_cache_and_semantic_json\n");
}

}  // namespace

int main() {
    test_head2_bit_exact();
    test_route_pred_online_and_wmp1();
    test_topic_prior_roundtrip();
    test_nvfp4_rht128_accuracy();
    test_direct_io_and_crc32c();
    test_radix_cache_and_semantic_json();
    if (g_fail > 0) {
        std::fprintf(stderr, "FAILED %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("ALL 6 CPU OPTIMIZATION UNIT TESTS PASSED!\n");
    return 0;
}
