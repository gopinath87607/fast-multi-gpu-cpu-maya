// engine/src/nemochonk/nc_spec.hpp - Unified lossless speculative decoding session (Suffix Automaton + DraftPolicy + MTP + Leviathan sampling).
#pragma once

#include "maya/spec/draft_policy.hpp"
#include "maya/spec/suffix_drafter.hpp"
#include "nc_engine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct NcSpecStepInfo {
    bool used_spec = false;
    bool from_lookup = false;
    bool from_dflash2 = false;
    int drafted = 0;
    int accepted = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
};

// Optional per-request tuning via STRATA_NC_SPEC_TUNE_FILE (`key=value` lines).
// This lets one loaded model sweep speculation settings without a 5-minute reload.
struct NcSpecTune {
    std::string mode;
    int mtp_depth = 0;
    int max_draft = 0;
    int min_match = 0;
    int max_match = 0;
    double margin = -1.0;
    int lk_ema = -1;
};

inline NcSpecTune nc_read_spec_tune() {
    NcSpecTune t;
    const char* path = std::getenv("STRATA_NC_SPEC_TUNE_FILE");
    if (!path || !*path) return t;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        auto hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        auto trim = [](std::string s) {
            size_t a = 0, b = s.size();
            while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
            while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
            return s.substr(a, b - a);
        };
        const std::string k = trim(line.substr(0, eq));
        const std::string v = trim(line.substr(eq + 1));
        if (k == "mode") t.mode = v;
        else if (k == "mtp_depth") t.mtp_depth = std::atoi(v.c_str());
        else if (k == "max_draft") t.max_draft = std::atoi(v.c_str());
        else if (k == "min_match") t.min_match = std::atoi(v.c_str());
        else if (k == "max_match") t.max_match = std::atoi(v.c_str());
        else if (k == "margin") t.margin = std::atof(v.c_str());
        else if (k == "lk_ema") t.lk_ema = std::atoi(v.c_str());
    }
    return t;
}

class NcSpecSession {
public:
    NcSpecSession(const NcEngine& eng, const NcEngineOpts& opts)
        : mode_(opts.spec_mode),
          mtp_loaded_(eng.placement().mtp_loaded),
          dflash2_loaded_(eng.placement().dflash2_loaded),
          mtp_depth_(std::clamp(opts.mtp_depth, 1, 5)),
          dflash2_depth_(std::clamp(eng.placement().dflash2_depth > 0 ? eng.placement().dflash2_depth : opts.dflash2_depth, 1, 15)),
          max_draft_(eng.spec_verify_max()) {
        const NcSpecTune tune = nc_read_spec_tune();
        if (!tune.mode.empty()) mode_ = tune.mode;
        if (tune.mtp_depth > 0) mtp_depth_ = std::clamp(tune.mtp_depth, 1, 5);
        double margin = 0.03;
        if (const char* em = std::getenv("STRATA_NC_SPEC_MARGIN")) margin = std::atof(em);
        if (tune.margin >= 0.0) margin = tune.margin;
        margin_ = margin;
        if (tune.lk_ema >= 0) lk_ema_ = (tune.lk_ema != 0);
        if (tune.max_draft > 0) max_draft_ = std::min(max_draft_, tune.max_draft);
        const int min_match = std::max(3, tune.min_match > 0 ? tune.min_match : 3);
        const int max_match = std::max(min_match, tune.max_match > 0 ? tune.max_match : 64);
        const size_t capacity = std::min<size_t>(1u << 20, (size_t)std::max(4096, opts.max_ctx) + 4096);
        sfx_ = std::make_unique<maya::spec::SuffixDrafter>(min_match, max_match, capacity);
        policy_ = std::make_unique<maya::spec::DraftPolicy>(std::max(2, 1 + eng.spec_verify_max()), margin);
        if (mode_ != "auto" && mode_ != "suffix" && mode_ != "mtp" && mode_ != "dflash2" && mode_ != "none") {
            mode_ = "auto";
        }
        if (mode_ == "dflash2" && !dflash2_loaded_) mode_ = mtp_loaded_ ? "mtp" : "none";
        if (mode_ == "mtp" && !mtp_loaded_) mode_ = "none";
        if (mode_ == "mtp") max_draft_ = std::min(max_draft_, std::max(0, opts.spec_max_draft));
        if (mode_ == "dflash2") max_draft_ = std::min(max_draft_, dflash2_depth_);
        buf_.resize((size_t)std::max(1, max_draft_));
    }

    bool active() const { return mode_ != "none" && max_draft_ > 0 && (mode_ != "mtp" || mtp_loaded_) && (mode_ != "dflash2" || dflash2_loaded_); }
    bool suffix_enabled() const { return mode_ == "auto" || mode_ == "suffix"; }
    bool dflash2_enabled() const { return dflash2_loaded_ && (mode_ == "auto" || mode_ == "dflash2"); }
    bool mtp_enabled() const { return mtp_loaded_ && !dflash2_enabled() && (mode_ == "auto" || mode_ == "mtp"); }

    void seed_prompt(const std::vector<int>& prompt_ids, const NcConfig& cfg) {
        sfx_->reset();
        // Skip image grid control tokens so visual placeholder repeats don't pollute text suffix slots.
        std::vector<int32_t> clean;
        clean.reserve(prompt_ids.size());
        for (int tok : prompt_ids) {
            if (cfg.has_vision && (tok == cfg.vis_image_token_id ||
                                   tok == cfg.vis_image_break_token_id ||
                                   tok == cfg.vis_image_end_token_id)) {
                continue;
            }
            clean.push_back((int32_t)tok);
        }
        if (!clean.empty()) sfx_->append(clean.data(), clean.size());
    }

    void seed_token(int tok) {
        if (suffix_enabled()) sfx_->append((int32_t)tok);
    }

    bool step(NcEngine& eng, int last_token, int max_room,
              float temp, float top_p, float min_p, int top_k,
              std::mt19937_64& rng,
              std::vector<int>& out_tokens,
              std::string& err,
              NcSpecStepInfo* info = nullptr) {
        out_tokens.clear();
        if (info) *info = NcSpecStepInfo{};

        const int cap_d = std::min(max_draft_, std::min(eng.spec_verify_max(), std::max(0, max_room - 1)));
        if (!active() || cap_d <= 0) {
            int nxt = 0;
            if (!eng.step_plain_token(last_token, temp, top_p, min_p, top_k, rng, nxt, err)) return false;
            out_tokens.push_back(nxt);
            seed_token(nxt);
            return true;
        }

        const auto t0 = std::chrono::steady_clock::now();
        policy_->set_context((long long)eng.cur_pos());

        const bool use_sfx = suffix_enabled();
        const bool use_df2 = dflash2_enabled() && eng.dflash2_ready();
        const bool use_mtp = mtp_enabled();
        const int lk_k = use_sfx ? sfx_->propose(cap_d, buf_.data()) : 0;
        const int lk_match = use_sfx ? sfx_->last_match() : 0;

        auto commit_verify = [&](const std::vector<int>& drafts,
                                 const std::vector<NcProbDist>* dists,
                                 bool is_lookup,
                                 bool is_df2,
                                 double extra_ms,
                                 double draft_ms = 0.0) -> bool {
            int accepted = 0, bonus = 0;
            const auto tv0 = std::chrono::steady_clock::now();
            if (!eng.verify_drafts(last_token, drafts, dists, temp, top_p, min_p, top_k, rng, accepted, bonus, err, is_df2)) {
                return false;
            }
            const auto tv1 = std::chrono::steady_clock::now();
            const double v_ms = std::chrono::duration<double, std::milli>(tv1 - tv0).count();
            const double ms = std::chrono::duration<double, std::milli>(tv1 - t0).count() + extra_ms;
            const int rows = 1 + (int)drafts.size();
            policy_->observe(is_lookup, rows, accepted, is_lookup ? lk_match : 0, ms);
            if (is_lookup) {
                if (rows >= 2 && rows <= 16) {
                    const double got = (double)(accepted + 1);
                    lk_tok_ema_[(size_t)rows] = (lk_tok_n_[(size_t)rows] > 0.0)
                        ? (0.7 * lk_tok_ema_[(size_t)rows] + 0.3 * got) : got;
                    lk_tok_n_[(size_t)rows] += 1.0;
                }
            } else if (!is_df2) {
                const double got = (double)(accepted + 1);
                mtp_tok_ema_ = (mtp_step_n_ > 0.0) ? (0.7 * mtp_tok_ema_ + 0.3 * got) : got;
                mtp_step_ms_ema_ = (mtp_step_n_ > 0.0) ? (0.7 * mtp_step_ms_ema_ + 0.3 * ms) : ms;
                mtp_step_n_ += 1.0;
            }
            for (int i = 0; i < accepted; ++i) {
                out_tokens.push_back(drafts[(size_t)i]);
                seed_token(drafts[(size_t)i]);
            }
            out_tokens.push_back(bonus);
            seed_token(bonus);
            if (info) {
                info->used_spec = true;
                info->from_lookup = is_lookup;
                info->from_dflash2 = is_df2;
                info->drafted = (int)drafts.size();
                info->accepted = accepted;
                info->draft_ms = draft_ms;
                info->verify_ms = v_ms;
            }
            return true;
        };

        auto fallback_plain = [&]() -> bool {
            int nxt = 0;
            if (!eng.step_plain_token(last_token, temp, top_p, min_p, top_k, rng, nxt, err)) return false;
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            policy_->observe(false, 1, 0, 0, ms);
            out_tokens.push_back(nxt);
            seed_token(nxt);
            return true;
        };

        const double base_plain_rate = 1.0 / std::max(1e-9, policy_->cost_ms(1));
        auto suffix_ema_choice = [&](double threshold_rate) -> maya::spec::DraftPolicy::Pick {
            maya::spec::DraftPolicy::Pick best;
            const int max_rows = std::min({lk_k + 1, max_draft_ + 1, maya::spec::DraftPolicy::kMaxT});
            const double q = policy_->lookup_rate(lk_match);
            double e = 1.0, qi = 1.0;
            double best_rate = -1.0;
            for (int rows = 2; rows <= max_rows; ++rows) {
                qi *= q;
                e += qi;
                const double prior = e;
                const double n = lk_tok_n_[(size_t)rows];
                const double est = (n > 0.0)
                    ? ((std::min(n, 12.0) * lk_tok_ema_[(size_t)rows] + prior) / (std::min(n, 12.0) + 1.0))
                    : prior;
                const double rate = est / std::max(1e-9, policy_->cost_ms(rows));
                if (rate > best_rate) { best_rate = rate; best.lookup = true; best.t = rows; }
            }
            if (best.t >= 2 && best_rate > threshold_rate) return best;
            return maya::spec::DraftPolicy::Pick{};
        };

        // Mode 1: Suffix-only (Zero-VRAM lossless speculation when --mtp 0 and no DFlash2 or --spec suffix)
        if (!use_df2 && !use_mtp) {
            if (lk_k > 0) {
                const auto pk = lk_ema_
                    ? suffix_ema_choice(base_plain_rate * (1.0 + margin_))
                    : policy_->choose(1, lk_k, lk_match);
                if (pk.lookup && pk.t >= 2) {
                    const int d_cnt = std::min(lk_k, pk.t - 1);
                    std::vector<int> drafts(buf_.begin(), buf_.begin() + d_cnt);
                    return commit_verify(drafts, nullptr, true, false, 0.0);
                }
            }
            return fallback_plain();
        }

        // Mode 2: Trusted Suffix skips running drafter when long match has high empirical hold rate
        if (use_sfx && lk_k > 0 && mtp_draft_ms_ > 0.0 && policy_->trust(last_mtp_t_, lk_k, lk_match)) {
            const auto pk = lk_ema_
                ? suffix_ema_choice(std::max(base_plain_rate, (mtp_step_n_ > 0.0 ? mtp_tok_ema_ / mtp_step_ms_ema_ : base_plain_rate)) * (1.0 + margin_))
                : policy_->choose(last_mtp_t_, lk_k, lk_match);
            if (pk.lookup && pk.t >= 2) {
                const int d_cnt = std::min(lk_k, pk.t - 1);
                std::vector<int> drafts(buf_.begin(), buf_.begin() + d_cnt);
                return commit_verify(drafts, nullptr, true, false, mtp_draft_ms_);
            }
        }

        // Mode 2b: Direct expected-rate comparison prefers high-value suffix windows over MTP drafting.
        if (lk_ema_ && use_sfx && use_mtp && lk_k > 0) {
            const double mtp_rate = (mtp_step_n_ > 0.0)
                ? (mtp_tok_ema_ / std::max(1e-9, mtp_step_ms_ema_))
                : ((mtp_depth_ == 1 ? 1.08 : 1.0) * base_plain_rate);
            const auto pk = suffix_ema_choice(mtp_rate * (1.0 + margin_));
            if (pk.lookup && pk.t >= 2) {
                const int d_cnt = std::min(lk_k, pk.t - 1);
                std::vector<int> drafts(buf_.begin(), buf_.begin() + d_cnt);
                return commit_verify(drafts, nullptr, true, false, 0.0);
            }
        }

        // Mode 3A: TensorFold DFlash2 block-diffusion drafting (+ optional Suffix upgrade, zero rollback needed)
        if (use_df2) {
            const int want_d = std::min(cap_d, dflash2_depth_);
            std::vector<int> df2_ids;
            std::vector<NcProbDist> df2_dists;
            const auto td0 = std::chrono::steady_clock::now();
            if (!eng.draft_dflash2(last_token, want_d, temp, top_p, min_p, top_k, rng, df2_ids, df2_dists, err)) {
                return false;
            }
            const double d_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            mtp_draft_ms_ = (mtp_draft_ms_ > 0.0) ? (0.9 * mtp_draft_ms_ + 0.1 * d_ms) : d_ms;
            if (df2_ids.empty()) {
                return fallback_plain();
            }
            last_mtp_t_ = 1 + (int)df2_ids.size();
            if (use_sfx && lk_k > 0 && buf_[0] == df2_ids[0]) {
                const auto pk = policy_->choose(last_mtp_t_, lk_k, lk_match);
                if (pk.lookup && pk.t > last_mtp_t_) {
                    const int d_cnt = std::min(lk_k, pk.t - 1);
                    std::vector<int> drafts(buf_.begin(), buf_.begin() + d_cnt);
                    return commit_verify(drafts, nullptr, true, false, 0.0, d_ms);
                }
            }
            return commit_verify(df2_ids, &df2_dists, false, true, 0.0, d_ms);
        }

        // Mode 3B: Native MTP drafting (and optional Suffix upgrade when first token agrees)
        const int want_mtp = std::min(cap_d, mtp_depth_);
        std::vector<int> mtp_ids;
        std::vector<NcProbDist> mtp_dists;
        const auto td0 = std::chrono::steady_clock::now();
        if (!eng.draft_mtp(last_token, want_mtp, temp, top_p, min_p, top_k, rng, mtp_ids, mtp_dists, err)) {
            return false;
        }
        const double d_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        mtp_draft_ms_ = (mtp_draft_ms_ > 0.0) ? (0.9 * mtp_draft_ms_ + 0.1 * d_ms) : d_ms;

        if (mtp_ids.empty()) {
            return fallback_plain();
        }
        last_mtp_t_ = 1 + (int)mtp_ids.size();

        if (use_sfx && lk_k > 0 && buf_[0] == mtp_ids[0]) {
            const auto pk = policy_->choose(last_mtp_t_, lk_k, lk_match);
            if (pk.lookup && pk.t > last_mtp_t_) {
                // Rewind sl.mtp_pos advanced by draft_mtp() so Lookup verify keeps MTP KV contiguous.
                eng.rollback_mtp_draft((int)mtp_ids.size());
                const int d_cnt = std::min(lk_k, pk.t - 1);
                std::vector<int> drafts(buf_.begin(), buf_.begin() + d_cnt);
                return commit_verify(drafts, nullptr, true, false, 0.0, d_ms);
            }
        }

        return commit_verify(mtp_ids, &mtp_dists, false, false, 0.0, d_ms);
    }

private:
    std::unique_ptr<maya::spec::SuffixDrafter> sfx_;
    std::unique_ptr<maya::spec::DraftPolicy> policy_;
    std::string mode_;
    bool mtp_loaded_ = false;
    bool dflash2_loaded_ = false;
    int mtp_depth_ = 3;
    int dflash2_depth_ = 5;
    int max_draft_ = 5;
    int last_mtp_t_ = 1;
    double mtp_draft_ms_ = 0.0;
    bool lk_ema_ = true;   // direct observed tokens/window vs cost model (tuned for Flash streaming)
    double margin_ = 0.03;
    std::array<double, 17> lk_tok_ema_{};
    std::array<double, 17> lk_tok_n_{};
    double mtp_tok_ema_ = 0.0;
    double mtp_step_ms_ema_ = 0.0;
    double mtp_step_n_ = 0.0;
    std::vector<int32_t> buf_;
};

}  // namespace strata::nemochonk
