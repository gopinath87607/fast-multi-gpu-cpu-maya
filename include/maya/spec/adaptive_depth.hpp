// include/maya/spec/adaptive_depth.hpp - deterministic hysteresis draft-depth controller.
//
// Ported into this tree from project-maya's glm_draft_adaptive.hpp (llama.cpp #27210,
// common/speculative-adaptive.h): the depth climbs one step after consecutive verifies that accept every
// drafted token (thresholds 2, 4, 10, 6, 3, 2) and drops one step when the accumulated miss pressure
// reaches max(5 * depth, 20).  Unlike the cost-aware window it keeps no timings: it learns only from
// full-accept / miss history and is deterministic for a given token stream.
//
// Opt-in through DS4_SPEC_ADAPTIVE / MAYA_DS4_SPEC_ADAPTIVE = floor (1..8; 0/unset off).
#pragma once

#include <algorithm>
#include <cstdint>

namespace maya::spec {

struct AdaptiveDepth {
    int n_cur = 0;     // current draft depth (drafts verified after the anchor token)
    int n_climb = 0;   // consecutive full accepts
    int n_drop = 0;    // accumulated miss pressure
    uint64_t climbs = 0, drops = 0, rounds = 0;

    static int climb_threshold(int depth) {
        switch (depth) {
            case 1: return 2;
            case 2: return 4;
            case 3: return 10;
            case 4: return 6;
            case 5: return 3;
            default: return 2;
        }
    }
    static int drop_pressure(int depth) { return std::max(depth * 5, 20); }

    void reset(int n_max, int floor) {
        n_cur = std::min(std::max(1, floor), std::max(1, n_max));
        n_climb = n_drop = 0;
    }

    // One verify round: n_draft drafted tokens, n_accepted of them accepted.
    void update(int n_draft, int n_accepted, int n_max, int floor) {
        if (n_draft <= 0) return;
        ++rounds;
        const int cap = std::max(1, n_max), lo = std::max(1, floor);
        if (n_accepted >= n_draft) {
            n_drop = 0;
            if (n_cur < cap && ++n_climb >= climb_threshold(n_cur)) {
                ++n_cur;
                ++climbs;
                n_climb = 0;
            }
        } else {
            n_climb = 0;
            if (n_cur > lo) {
                n_drop += n_draft - n_accepted;
                if (n_drop >= drop_pressure(n_cur)) {
                    --n_cur;
                    ++drops;
                    n_drop = 0;
                }
            }
        }
    }
    int depth() const { return n_cur; }
};

}  // namespace maya::spec
