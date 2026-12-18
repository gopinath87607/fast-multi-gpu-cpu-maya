// engine/src/nemochonk/nc_sampler.hpp - Exact filtered sampling & 100% lossless Leviathan speculative verification.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace strata::nemochonk {

struct NcCand {
    int32_t id = 0;
    float logit = 0.0f;
};

struct NcProbDist {
    std::vector<int> ids;
    std::vector<double> probs;
    int greedy_id = 0;
    float top_prob = 0.0f;
};

inline void nc_build_dist_from_cands(std::vector<NcCand>& cands, float max_l,
                                      float temp, float top_p, int top_k,
                                      NcProbDist& out) {
    out.ids.clear();
    out.probs.clear();
    if (cands.empty()) {
        out.ids.push_back(0);
        out.probs.push_back(1.0);
        out.greedy_id = 0;
        out.top_prob = 1.0f;
        return;
    }

    std::sort(cands.begin(), cands.end(), [](const NcCand& a, const NcCand& b) {
        return (a.logit != b.logit) ? (a.logit > b.logit) : (a.id < b.id);
    });
    out.greedy_id = cands[0].id;

    if (temp <= 0.0f) {
        out.ids.push_back(out.greedy_id);
        out.probs.push_back(1.0);
        out.top_prob = 1.0f;
        return;
    }

    if (top_k > 0 && (int)cands.size() > top_k) {
        cands.resize((size_t)top_k);
    }

    const float inv_t = 1.0f / temp;
    double sum = 0.0;
    out.ids.resize(cands.size());
    out.probs.resize(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        out.ids[i] = cands[i].id;
        double e = std::exp((double)((cands[i].logit - max_l) * inv_t));
        out.probs[i] = e;
        sum += e;
    }
    if (sum <= 0.0) {
        out.ids.resize(1);
        out.probs.assign(1, 1.0);
        out.top_prob = 1.0f;
        return;
    }
    double inv_sum = 1.0 / sum;
    for (double& p : out.probs) p *= inv_sum;

    size_t keep = out.probs.size();
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < out.probs.size(); ++i) {
            cum += out.probs[i];
            if (cum >= (double)top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    if (keep < out.probs.size()) {
        out.ids.resize(keep);
        out.probs.resize(keep);
        double ksum = 0.0;
        for (double p : out.probs) ksum += p;
        if (ksum > 0.0) {
            double inv_k = 1.0 / ksum;
            for (double& p : out.probs) p *= inv_k;
        }
    }
    out.top_prob = (float)out.probs[0];
}

inline void nc_build_dist_from_logits(const float* logits, int V,
                                      float temp, float top_p, float min_p, int top_k,
                                      NcProbDist& out) {
    if (V <= 0) {
        std::vector<NcCand> empty;
        nc_build_dist_from_cands(empty, 0.0f, temp, top_p, top_k, out);
        return;
    }
    float max_l = logits[0];
    int best_id = 0;
    for (int i = 1; i < V; ++i) {
        if (logits[i] > max_l) { max_l = logits[i]; best_id = i; }
    }
    if (temp <= 0.0f) {
        out.ids.assign(1, best_id);
        out.probs.assign(1, 1.0);
        out.greedy_id = best_id;
        out.top_prob = 1.0f;
        return;
    }
    float min_logit_cut = -1e30f;
    if (min_p > 0.0f && min_p < 1.0f) {
        min_logit_cut = max_l + temp * std::log(min_p);
    }
    std::vector<NcCand> cands;
    cands.reserve(256);
    for (int i = 0; i < V; ++i) {
        if (logits[i] >= min_logit_cut) cands.push_back({i, logits[i]});
    }
    if (cands.empty()) cands.push_back({best_id, max_l});
    nc_build_dist_from_cands(cands, max_l, temp, top_p, top_k, out);
}

inline int nc_sample_from_dist(const NcProbDist& d, std::mt19937_64& rng) {
    if (d.ids.empty()) return 0;
    if (d.ids.size() == 1) return d.ids[0];
    std::uniform_real_distribution<double> udist(0.0, 1.0);
    double r = udist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < d.probs.size(); ++i) {
        acc += d.probs[i];
        if (r <= acc) return d.ids[i];
    }
    return d.ids.back();
}

/// 100% lossless speculative token verification (Leviathan et al., 2023):
/// - If temp <= 0: exact greedy comparison against target argmax.
/// - If q == nullptr (deterministic Lookup/Suffix drafter): accept draft_id w.p. p(draft_id),
///   else sample exact residual p \ {draft_id} / (1 - p(draft_id)).
/// - If q != nullptr (stochastic MTP drafter): accept draft_id w.p. min(1, p(draft_id) / q(draft_id)),
///   else sample exact normalized residual max(0, p - q).
/// Output distribution is mathematically identical to sampling straight from target distribution `p`.
inline int nc_verify_dist_step(const NcProbDist& p, int draft_id, const NcProbDist* q,
                               float temp, std::mt19937_64& rng, bool& out_accepted) {
    if (temp <= 0.0f) {
        out_accepted = (draft_id == p.greedy_id);
        return p.greedy_id;
    }

    auto lookup_prob = [](const NcProbDist& dist, int tok) -> double {
        for (size_t i = 0; i < dist.ids.size(); ++i) {
            if (dist.ids[i] == tok) return dist.probs[i];
        }
        return 0.0;
    };

    const double pd = lookup_prob(p, draft_id);
    std::uniform_real_distribution<double> udist(0.0, 1.0);

    if (q == nullptr) {
        if (pd > 0.0 && udist(rng) < pd) {
            out_accepted = true;
            return draft_id;
        }
        out_accepted = false;
        double z = 0.0;
        for (size_t i = 0; i < p.ids.size(); ++i) {
            if (p.ids[i] != draft_id) z += p.probs[i];
        }
        if (z <= 0.0) return nc_sample_from_dist(p, rng);
        double r = udist(rng) * z;
        double acc = 0.0;
        int last = p.ids[0];
        for (size_t i = 0; i < p.ids.size(); ++i) {
            if (p.ids[i] == draft_id) continue;
            last = p.ids[i];
            acc += p.probs[i];
            if (r <= acc) return last;
        }
        return last;
    }

    const double qd = lookup_prob(*q, draft_id);
    if (qd <= 0.0) {
        int pick = nc_sample_from_dist(p, rng);
        out_accepted = (pick == draft_id);
        return pick;
    }
    const double alpha = (pd >= qd) ? 1.0 : (pd / qd);
    if (udist(rng) < alpha) {
        out_accepted = true;
        return draft_id;
    }
    out_accepted = false;
    std::vector<double> res(p.ids.size(), 0.0);
    double z = 0.0;
    for (size_t i = 0; i < p.ids.size(); ++i) {
        double qv = lookup_prob(*q, p.ids[i]);
        double diff = p.probs[i] - qv;
        if (diff > 0.0) { res[i] = diff; z += diff; }
    }
    if (z <= 0.0) return nc_sample_from_dist(p, rng);
    double r = udist(rng) * z;
    double acc = 0.0;
    int last = p.ids[0];
    for (size_t i = 0; i < p.ids.size(); ++i) {
        if (res[i] <= 0.0) continue;
        last = p.ids[i];
        acc += res[i];
        if (r <= acc) return last;
    }
    return last;
}

}  // namespace strata::nemochonk
