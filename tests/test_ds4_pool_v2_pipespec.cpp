// tests/test_ds4_pool_v2_pipespec.cpp — Unit tests for Protocol v2 Wire-Trim, BF16 packing, and PipeSpec predictor.
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

static void pack_f32_to_bf16(uint16_t* dst, const float* src, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, src + i, 4);
        if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u)
            u |= 0x00400000u;
        else
            u += 0x7fffu + ((u >> 16) & 1u);
        dst[i] = (uint16_t) (u >> 16);
    }
}

static void unpack_bf16_to_f32(float* dst, const uint16_t* src, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t) src[i] << 16;
        std::memcpy(dst + i, &u, 4);
    }
}

static void test_bf16_inplace_and_rounding() {
    // Exact round-to-nearest-even edge cases + NaN + Inf + signed zeros
    const uint32_t cases[] = {
        0x00000000u, // +0
        0x80000000u, // -0
        0x3f800000u, // 1.0 -> 0x3f80
        0x3f808000u, // 1.0 + half-ULP (even mantissa LSB=0) -> ties to even 0x3f80
        0x3f818000u, // (1.0 + 1 ULP) + half-ULP (odd mantissa LSB=1) -> ties to even 0x3f82
        0x3f808001u, // strictly > half-ULP -> rounds up 0x3f81
        0x7f800000u, // +Inf -> 0x7f80
        0xff800000u, // -Inf -> 0xff80
        0x7f800001u, // signaling NaN -> quiet NaN (still NaN)
    };
    const uint16_t expect[] = {
        0x0000u, 0x8000u, 0x3f80u, 0x3f80u, 0x3f82u, 0x3f81u, 0x7f80u, 0xff80u, 0x7fc0u,
    };
    const size_t nc = sizeof(cases) / sizeof(cases[0]);
    std::vector<float> f(nc);
    for (size_t i = 0; i < nc; ++i) std::memcpy(&f[i], &cases[i], 4);
    std::vector<uint16_t> out(nc);
    pack_f32_to_bf16(out.data(), f.data(), nc);
    for (size_t i = 0; i < nc; ++i) {
        if (i == nc - 1) {
            assert((out[i] & 0x7f80u) == 0x7f80u && (out[i] & 0x007fu) != 0u);
        } else {
            assert(out[i] == expect[i]);
        }
    }

    // In-place compaction + tail memmove matching part_window_out / part_tx_loop (6 * 4 * 5120 floats + tail)
    constexpr size_t nf = 6u * 4u * 5120u;
    constexpr size_t tail = 6u * (32u + 2048u);
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    std::vector<uint8_t> buf(nf * 4 + tail);
    std::vector<float> orig(nf);
    for (size_t i = 0; i < nf; ++i) orig[i] = dist(rng);
    std::memcpy(buf.data(), orig.data(), nf * 4);
    std::vector<uint8_t> tail_orig(tail);
    for (size_t i = 0; i < tail; ++i) tail_orig[i] = (uint8_t) ((i * 131u + 17u) & 0xffu);
    std::memcpy(buf.data() + nf * 4, tail_orig.data(), tail);

    // Out-of-place reference
    std::vector<uint16_t> ref_bf16(nf);
    pack_f32_to_bf16(ref_bf16.data(), orig.data(), nf);

    // In-place compaction + memmove
    pack_f32_to_bf16((uint16_t*) buf.data(), (const float*) buf.data(), nf);
    std::memmove(buf.data() + nf * 2, buf.data() + nf * 4, tail);

    // Verify exact bit equality with out-of-place BF16 AND untouched tail bytes
    assert(std::memcmp(buf.data(), ref_bf16.data(), nf * 2) == 0);
    assert(std::memcmp(buf.data() + nf * 2, tail_orig.data(), tail) == 0);

    // Verify unpacked values are within 1 BF16 ULP (~0.4% relative error)
    std::vector<float> unpacked(nf);
    unpack_bf16_to_f32(unpacked.data(), (const uint16_t*) buf.data(), nf);
    double max_rel = 0.0;
    for (size_t i = 0; i < nf; ++i) {
        if (std::fabs(orig[i]) > 1e-4f)
            max_rel = std::max(max_rel, (double) std::fabs(unpacked[i] - orig[i]) / std::fabs(orig[i]));
    }
    assert(max_rel < 0.0041);
    std::printf("test_bf16_inplace_and_rounding: PASS (nf=%zu, max_rel=%.6f)\n", nf, max_rel);
}

static void test_wire_trim_sizes() {
    // DeepSeek-V4.1-Flash topology: nl=40, dim=5120, hc=4, ix_topk=512, cand_topk=2048, cand_blk=8
    // index_source_layer_ids = {2, 8, 14, 20, 24, 28, 32, 36}, cand_src = 20
    auto is_ix = [](int il) {
        return il == 2 || il == 8 || il == 14 || il == 20 || il == 24 || il == 28 || il == 32 || il == 36;
    };
    auto need_topk = [&](int K) {
        for (int il = K; il < 40; ++il) return !is_ix(il);
        return false;
    };
    auto need_cand = [&](int K) {
        for (int il = K; il < 40; ++il)
            if (is_ix(il) && il > 20) return true;
        return false;
    };
    auto need_ik = [&](int K) {
        for (int il = K; il < 40; ++il)
            if (is_ix(il)) return true;
        return false;
    };
    auto row_bytes = [&](int K, int64_t ctx, bool trim, bool bf16) -> size_t {
        size_t b = (size_t) 4 * 5120 * (bf16 ? 2u : 4u) + 32u;
        if (!trim || need_topk(K)) b += 512u * 4u;
        const bool cand_ctx = (ctx + 7) / 8 > 2048;
        if (!trim || (need_cand(K) && cand_ctx)) b += 2048u * 4u;
        return b;
    };

    // v1 baseline = 92,192 bytes/row everywhere
    assert(row_bytes(37, 32768, false, false) == 92192);
    // K=37, 39: no indexer >= 37 -> cand=0, ik=0, topk=2048
    assert(!need_cand(37) && !need_ik(37) && need_topk(37));
    assert(!need_cand(39) && !need_ik(39) && need_topk(39));
    assert(row_bytes(37, 32768, true, false) == 84000);   // -8,192 B (-8.9%) bit-exact
    assert(row_bytes(37, 32768, true, true) == 43040);    // -49,152 B (-53.3%) with BF16
    // K=36: L36 IS an indexer -> topk=0; cand=0 below 16K ctx, cand=8192 above 16K ctx
    assert(need_cand(36) && need_ik(36) && !need_topk(36));
    assert(row_bytes(36, 8192, true, false) == 81952);    // -10,240 B (-11.1%) below 16K ctx
    assert(row_bytes(36, 32768, true, false) == 90144);   // -2,048 B above 16K ctx
    assert(row_bytes(36, 8192, true, true) == 40992);     // -55.5% with BF16 below 16K ctx
    std::printf("test_wire_trim_sizes: PASS (K37: 92192->84000 trim / 43040 bf16; K36<16K: 92192->81952 trim / 40992 bf16)\n");
}

static bool pspec_guess_ref(const std::vector<int>& toks, int draft_y, const std::vector<int>& draft_full,
                            int y, int n_offered, int min_ng, int* tk_out, int& T_out, int& src_kind) {
    T_out = 0;
    src_kind = 0;
    const int64_t end = (int64_t) toks.size();
    const int max_T = 6;
    if (end < 2) return false;
    int best_ml = 0;
    int64_t best_j = -1;
    const int64_t lo = std::max<int64_t>(0, end - 32768);
    const int last_tok = toks[(size_t) (end - 1)];
    for (int64_t j = end - 2; j >= lo; --j) {
        if (toks[(size_t) j] != last_tok) continue;
        int ml = 1;
        const int cap = (int) std::min<int64_t>(16, j + 1);
        while (ml < cap && toks[(size_t) (j - ml)] == toks[(size_t) (end - 1 - ml)]) ++ml;
        if (ml > best_ml) {
            best_ml = ml;
            best_j = j;
            if (best_ml >= 8) break;
        }
    }
    const int n_left = (draft_y == y && (int) draft_full.size() > n_offered)
                           ? (int) draft_full.size() - n_offered
                           : 0;
    if (best_ml >= std::max(4, min_ng)) {
        const int take = (int) std::min<int64_t>(max_T, (end - 1) - best_j);
        for (int i = 0; i < take; ++i) tk_out[i] = toks[(size_t) (best_j + 1 + i)];
        T_out = take;
        src_kind = 1;
    } else if (n_left > 0) {
        const int take = std::min(max_T, n_left);
        for (int i = 0; i < take; ++i) tk_out[i] = draft_full[(size_t) (n_offered + i)];
        T_out = take;
        src_kind = 2;
    } else if (best_ml >= min_ng) {
        const int take = (int) std::min<int64_t>(max_T, (end - 1) - best_j);
        for (int i = 0; i < take; ++i) tk_out[i] = toks[(size_t) (best_j + 1 + i)];
        T_out = take;
        src_kind = 1;
    } else {
        return false;
    }
    return T_out > 0;
}

static void test_pspec_predictor() {
    int out[6] = {};
    int T = 0, src = 0;
    // Case 1: 4-gram suffix match beats DSpark leftover
    std::vector<int> toks = {10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30, 40};
    std::vector<int> dfull = {1, 2, 3, 88, 89};
    assert(pspec_guess_ref(toks, 100, dfull, 100, 3, 3, out, T, src));
    assert(src == 1 && T == 6 && out[0] == 50 && out[1] == 60 && out[2] == 70 && out[3] == 99);

    // Case 2: 3-gram match loses to DSpark leftover (leftover has higher precision than 3-gram)
    std::vector<int> toks2 = {1, 20, 30, 40, 50, 60, 99, 2, 20, 30, 40};
    assert(pspec_guess_ref(toks2, 100, dfull, 100, 3, 3, out, T, src));
    assert(src == 2 && T == 2 && out[0] == 88 && out[1] == 89);

    // Case 3: No leftover -> falls back to 3-gram suffix match
    assert(pspec_guess_ref(toks2, 100, dfull, 100, 5, 3, out, T, src));
    assert(src == 1 && T == 6 && out[0] == 50 && out[1] == 60 && out[2] == 99);

    // Case 4: No match & no leftover -> returns false
    std::vector<int> toks3 = {1, 2, 3, 4, 5, 6, 7, 8};
    assert(!pspec_guess_ref(toks3, 100, dfull, 100, 5, 3, out, T, src));
    std::printf("test_pspec_predictor: PASS\n");
}

static void test_part_image_spans() {
    const int part_img_tok = 129264;
    std::vector<int> toks(50, 42);
    for (int i = 5; i < 12; ++i) toks[(size_t) i] = part_img_tok;
    for (int i = 30; i < 34; ++i) toks[(size_t) i] = part_img_tok;
    toks[20] = part_img_tok; // stray image token outside mirrored spans -> must NOT trigger bias_vl
    std::vector<std::pair<int64_t, int64_t>> spans = {{5, 12}, {30, 34}};
    auto in_part_image = [&](int64_t p) -> bool {
        if (spans.empty() || part_img_tok < 0 || p < 0 || (size_t) p >= toks.size() || toks[(size_t) p] != part_img_tok)
            return false;
        auto it = std::upper_bound(spans.begin(), spans.end(), p,
                                   [](int64_t v, const std::pair<int64_t, int64_t>& s) { return v < s.first; });
        if (it == spans.begin()) return false;
        --it;
        return p >= it->first && p < it->second;
    };
    for (int64_t p = -1; p <= 52; ++p) {
        const bool expected = (p >= 5 && p < 12) || (p >= 30 && p < 34);
        assert(in_part_image(p) == expected);
    }
    std::printf("test_part_image_spans: PASS\n");
}

}  // namespace

int main() {
    test_bf16_inplace_and_rounding();
    test_wire_trim_sizes();
    test_pspec_predictor();
    test_part_image_spans();
    std::printf("test_ds4_pool_v2_pipespec: ALL PASSED\n");
    return 0;
}
