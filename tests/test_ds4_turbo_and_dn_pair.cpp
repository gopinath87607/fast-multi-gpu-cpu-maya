// tests/test_ds4_turbo_and_dn_pair.cpp - Pure-C++ unit tests for MAYA_IQ_DN_PAIR=2 (DOWN72) dispatch policy
// and Delta-style opt-in Turbo routing / phase-aware answer-exact scheduler (ds4_turbo.hpp).
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
#include "../src/ds4/ds4_iq_dn_pair.hpp"
#include "../src/ds4/ds4_turbo.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>

static bool near(float a, float b, float eps = 1e-5f) { return std::fabs(a - b) <= eps; }

// Reference CPU mirror of GPU route_keep() to verify off-VRAM-only skip never drops free VRAM experts.
static unsigned ref_route_keep(const float* sc, const int* pick, int k, float s, float rs_w, int rs_k,
                               const unsigned long long* vram, float off_w, float& s_keep) {
    unsigned m = (k >= 32) ? 0xffffffffu : ((1u << k) - 1u);
    s_keep = s;
    if ((rs_w <= 0.0f && rs_k <= 0 && off_w <= 0.0f) || k < 2) return m;
    m = 0u;
    float sk = 0.0f;
    for (int r = 0; r < k; ++r) {
        const float v = sc[pick[r]];
        int rank = 0;
        for (int q = 0; q < k; ++q) {
            const float u = sc[pick[q]];
            rank += (q != r) && (u > v || (u == v && q < r));
        }
        const bool drop_all = (rs_k > 0 && rank >= rs_k) || (rs_w > 0.0f && v < rs_w * s);
        const bool drop_off = (off_w > 0.0f && vram != nullptr && vram[pick[r]] == 0ull && v < off_w * s);
        const bool keep = rank == 0 || (!drop_all && !drop_off);
        if (keep) m |= 1u << r, sk += v;
    }
    s_keep = sk;
    return m;
}

int main() {
    using namespace maya::ds4::gguf::iq;
    using namespace maya::ds4::turbo;

    // 1. MAYA_IQ_DN_PAIR parser & extended 6-type eligibility (Delta STRATA_DOWN72 coverage)
    assert(parse_dn_pair_mode(nullptr) == 0);
    assert(parse_dn_pair_mode("") == 0);
    assert(parse_dn_pair_mode("0") == 0);
    assert(parse_dn_pair_mode("1") == 1);
    assert(parse_dn_pair_mode("2") == 2);
    assert(parse_dn_pair_mode("all") == 2);
    assert(parse_dn_pair_mode("ALL") == 2);
    assert(!parse_dn_pair_env("0"));
    assert(parse_dn_pair_env("1"));
    assert(parse_dn_pair_env("2"));

    constexpr int IQ2_XXS = 16, IQ2_XS = 17, IQ2_S = 22, IQ3_XXS = 18, IQ3_S = 21, Q2_K = 10, Q4_K = 12;
    assert(!dn_pair_type_ok(IQ2_XXS, 4, IQ3_XXS, IQ3_S));
    assert(dn_pair_type_ok(IQ3_XXS, 4, IQ3_XXS, IQ3_S));
    assert(!dn_pair_type_ok(IQ3_XXS, 1, IQ3_XXS, IQ3_S));
    assert(dn_pair_type_ok(IQ3_S, 8, IQ3_XXS, IQ3_S));

    for (int t : {IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_K}) {
        assert(dn_pair_type_ok_ext(t, 1, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_K));
        assert(dn_pair_type_ok_ext(t, 4, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_K));
        assert(dn_pair_type_ok_ext(t, 8, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_K));
        assert(!dn_pair_type_ok_ext(t, 16, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_K));
    }
    assert(!dn_pair_type_ok_ext(Q4_K, 4, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_K));
    assert(dn_pair_shape_ok(320u, 2304));    // DeepSeek-V4.1-Flash n_ff=2304 (72 sub-blocks)
    assert(!dn_pair_shape_ok(320u, 1536));   // Hy4 n_ff=1536 (48 sub-blocks divides 16)

    // 2. Row-bias parsing & linear ramp
    {
        auto r = parse_row_bias("0.05/0.25");
        assert(r.on && near(r.b0, 0.05f) && near(r.b1, 0.25f));
        auto r2 = parse_row_bias("0.0,0.20");
        assert(r2.on && near(r2.b0, 0.0f) && near(r2.b1, 0.20f));
        auto r3 = parse_row_bias("0.15");
        assert(r3.on && near(r3.b0, 0.15f) && near(r3.b1, 0.15f));
        auto r4 = parse_row_bias("0/0");
        assert(!r4.on && near(r4.b0, 0.0f) && near(r4.b1, 0.0f));
        assert(!parse_row_bias("bad").on);
        assert(!parse_row_bias("-0.1/0.2").on);

        assert(near(row_prior_at(0.05f, 0.25f, 0, 1), 0.05f));
        assert(near(row_prior_at(0.05f, 0.25f, 0, 5), 0.05f));
        assert(near(row_prior_at(0.05f, 0.25f, 2, 5), 0.15f));
        assert(near(row_prior_at(0.05f, 0.25f, 4, 5), 0.25f));
        assert(near(row_prior_at(0.15f, 0.15f, 3, 6), 0.15f));
    }

    // 3. Phase-aware scheduler (thinking -> exact answer after </think>, plus think_first & per-request override)
    {
        RouteTurbo base{0.10f, 0.25f, 0.08f, 0.12f};
        PhasePolicy pol;
        pol.answer_bias = 0.0f;
        pol.think_first = 32;
        pol.think_first_bias = 0.10f;

        // First 32 thinking tokens: capped from ref 0.25 -> 0.10 (preserving ratio 0.04/0.10)
        auto t0 = pol.eval(base, true, 5, -1.0f);
        assert(near(t0.prior0, 0.04f) && near(t0.prior1, 0.10f) && near(t0.off_skip_w, 0.08f));

        // Past first 32 thinking tokens: full base Turbo
        auto t1 = pol.eval(base, true, 40, -1.0f);
        assert(t1 == base);

        // After </think>: answer_bias=0.0 -> 100% exact routing & skips off!
        auto t2 = pol.eval(base, false, 120, -1.0f);
        assert(!t2.active() && t2.prior0 == 0.0f && t2.prior1 == 0.0f && t2.off_skip_w == 0.0f && t2.row_skip_w == 0.0f);

        // Per-request explicit override: route_bias=0.0 forces exact even during thinking!
        auto t3 = pol.eval(base, true, 40, 0.0f);
        assert(!t3.active());

        // Per-request explicit override: route_bias=0.20 overrides even in answer phase
        auto t4 = pol.eval(base, false, 120, 0.20f);
        assert(near(t4.prior0, 0.08f) && near(t4.prior1, 0.20f));
    }

    // 4. Off-VRAM-only skip keeps free VRAM experts intact while skipping light CPU experts
    {
        float sc[6] = {0.50f, 0.20f, 0.12f, 0.07f, 0.06f, 0.05f};
        int pick[6] = {0, 1, 2, 3, 4, 5};
        // Experts 0, 3, 5 are in VRAM; 1, 2, 4 are on CPU (vram == 0)
        unsigned long long vram[6] = {100ull, 0ull, 0ull, 200ull, 0ull, 300ull};
        float sk = 0.0f;
        // off_w = 0.10: experts 3 (0.07), 4 (0.06), 5 (0.05) are below 0.10,
        // but 3 & 5 are in VRAM so ONLY expert 4 (bit 4) is dropped!
        unsigned mask = ref_route_keep(sc, pick, 6, 1.0f, 0.0f, 0, vram, 0.10f, sk);
        assert(mask == (0b101111u));
        assert(near(sk, 0.94f));

        // Top-1 (rank 0) is NEVER dropped even if off-VRAM and below threshold
        unsigned long long all_cpu[6] = {0, 0, 0, 0, 0, 0};
        unsigned mask2 = ref_route_keep(sc, pick, 6, 1.0f, 0.0f, 0, all_cpu, 0.80f, sk);
        assert(mask2 == 1u && near(sk, 0.50f));
    }

    std::printf("test_ds4_turbo_and_dn_pair: ALL PASSED\n");
    return 0;
}
