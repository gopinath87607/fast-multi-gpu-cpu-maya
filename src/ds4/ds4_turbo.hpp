// src/ds4/ds4_turbo.hpp - Pure-C++ policy helpers for opt-in Delta-style Turbo routing & phase control
// (adapted from Delta 1.0 / Xolotl ds41_rowbias.hpp & ds41_think_phase.hpp, MIT license).
// All controls default to 0 (OFF) so 100% lossless exact routing is bit-for-bit untouched unless opted in.
//
// Env controls (MAYA_DS4_* aliases also supported where read through ds4_env):
//   DS4_ROUTE_BIAS / DS4_ROUTE_PRIOR=<f>       flat VRAM-resident selection bias on decode/verify (0 = off / exact)
//   DS4_ROUTE_BIAS_ROWS=<b0>/<b1>              per-row bias ramp: confirmed row 0 gets b0, draft rows 1..T-1 ramp -> b1
//   DS4_OFFVRAM_SKIP_W=<f>                     skip ONLY off-VRAM (CPU-lane) picks whose weight share < f (0 = off)
//   DS4_OFFVRAM_SKIP_ROWS=<f>                  keep row 0 exact; skip off-VRAM picks < f on draft rows t >= 1 (0 = off)
//   DS4_ANSWER_ROUTE_BIAS=<f>                  route bias after </think> closes (e.g. 0.0 = exact answers, fast thinking)
//   DS4_THINK_FIRST=<N>                        first N thinking tokens use gentler DS4_THINK_FIRST_BIAS (0 = off)
//   DS4_THINK_FIRST_BIAS=<f>                   bias for the first N thinking tokens (default 0.10, capped at base bias)
//   DS4_THINK_END_ID=<id>                      fallback </think> token ID when client omits think_end (default 128822)
//
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace maya::ds4::turbo {

// Active GPU routing turbo tuple (passed to route_publish / route_pair & mirrored over 5-GPU RPC kTurbo).
// When all fields are 0.0f, routing is 100% bit-exact lossless.
struct RouteTurbo {
    float prior0 = 0.0f;       // confirmed row 0 VRAM-resident selection bonus (0 = exact)
    float prior1 = 0.0f;       // max speculative draft row VRAM-resident bonus (== prior0 for flat bias)
    float off_skip_w = 0.0f;   // off-VRAM-only weight-share skip threshold on all decode rows (0 = off)
    float row_skip_w = 0.0f;   // off-VRAM-only weight-share skip threshold on draft rows t >= 1 only (0 = off)

    bool active() const {
        return prior0 > 0.0f || prior1 > 0.0f || off_skip_w > 0.0f || row_skip_w > 0.0f;
    }
    bool operator==(const RouteTurbo& o) const {
        return prior0 == o.prior0 && prior1 == o.prior1 && off_skip_w == o.off_skip_w && row_skip_w == o.row_skip_w;
    }
    bool operator!=(const RouteTurbo& o) const { return !(*this == o); }
};

struct RowBiasEnds {
    float b0 = 0.0f;
    float b1 = 0.0f;
    bool on = false;
};

// Parse "b0/b1", "b0,b1", or single "b" in [0, 4]. Invalid strings return {0, 0, false}.
inline RowBiasEnds parse_row_bias(const char* v) {
    RowBiasEnds r;
    if (v == nullptr || v[0] == '\0') return r;
    char* e = nullptr;
    const double x = std::strtod(v, &e);
    if (e == v || !std::isfinite(x)) return r;
    double y = x;
    if (*e == '/' || *e == ',') {
        const char* s = e + 1;
        y = std::strtod(s, &e);
        if (e == s || !std::isfinite(y)) return r;
    }
    if (*e != '\0' || x < 0.0 || x > 4.0 || y < 0.0 || y > 4.0) return r;
    r.b0 = (float) x;
    r.b1 = (float) y;
    r.on = (r.b0 > 0.0f || r.b1 > 0.0f);
    return r;
}

// Parse a non-negative clamped float env var; invalid or empty returns dflt.
inline float parse_clamped_float(const char* v, float lo, float hi, float dflt) {
    if (v == nullptr || v[0] == '\0') return dflt;
    char* e = nullptr;
    const double x = std::strtod(v, &e);
    if (e == v || *e != '\0' || !std::isfinite(x)) return dflt;
    return (float) (std::max)((double) lo, (std::min)((double) hi, x));
}

// Per-row selection bias formula mirrored in CUDA kernels:
//   - When T <= 1 or t == 0: prior0
//   - When prior1 == prior0: flat prior0
//   - Otherwise linear ramp from prior0 (t=0) to prior1 (t=T-1)
inline float row_prior_at(float prior0, float prior1, int t, int T) {
    if (T <= 1 || t <= 0 || prior1 == prior0) return prior0 > 0.0f ? prior0 : 0.0f;
    const float frac = (float) t / (float) (T - 1);
    const float p = prior0 + (prior1 - prior0) * frac;
    return p > 0.0f ? p : 0.0f;
}

// Phase-aware bias scheduler (Delta 1.0 ds41_think_phase + STRATA_ANSWER_ROUTE_BIAS):
//   - Base defaults come from Model::route_turbo_defaults() (env vars).
//   - If req_bias >= 0: request explicitly overrides bias (0.0 = exact routing & skips off for this request).
//   - Otherwise:
//       * In thinking phase (before </think>): if think_first > 0 and generated < think_first, caps bias to first_bias.
//       * In answer phase (after </think>): if answer_bias >= 0, switches bias to answer_bias (and if answer_bias == 0,
//         also clears off-VRAM skips so the final answer is 100% exact!).
struct PhasePolicy {
    float answer_bias = -1.0f;   // < 0: unchanged after </think>; >= 0 (e.g. 0.0): switch bias after </think>
    int think_first = 0;         // > 0: first N thinking tokens use gentler think_first_bias
    float think_first_bias = 0.10f;
    int default_think_end = 128822;   // DeepSeek-V4.1 </think> token ID

    bool active() const { return answer_bias >= 0.0f || think_first > 0; }

    static RouteTurbo scale_bias(const RouteTurbo& base, float target_bias) {
        RouteTurbo r = base;
        if (target_bias <= 0.0f) {
            r.prior0 = 0.0f;
            r.prior1 = 0.0f;
            r.off_skip_w = 0.0f;
            r.row_skip_w = 0.0f;
            return r;
        }
        const float ref = (std::max)(base.prior0, base.prior1);
        if (ref > 0.0f && base.prior0 != base.prior1) {
            const float sc = target_bias / ref;
            r.prior0 = base.prior0 * sc;
            r.prior1 = base.prior1 * sc;
        } else {
            r.prior0 = target_bias;
            r.prior1 = target_bias;
        }
        return r;
    }

    RouteTurbo eval(const RouteTurbo& base, bool in_think, long long generated, float req_bias) const {
        if (req_bias >= 0.0f) return scale_bias(base, req_bias);
        if (!in_think && answer_bias >= 0.0f) return scale_bias(base, answer_bias);
        if (in_think && think_first > 0 && generated < think_first) {
            const float ref = (std::max)(base.prior0, base.prior1);
            if (ref > think_first_bias) {
                RouteTurbo r = scale_bias(base, think_first_bias);
                // Preserve skip thresholds only if first_bias > 0 (scale_bias already zeroes when 0)
                return r;
            }
        }
        return base;
    }
};

}   // namespace maya::ds4::turbo
