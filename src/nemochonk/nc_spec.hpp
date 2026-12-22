// engine/src/nemochonk/nc_spec.hpp - Unified lossless speculative decoding session (Suffix Automaton + DraftPolicy + MTP + Leviathan sampling).
#pragma once

#include "maya/spec/draft_policy.hpp"
#include "maya/spec/suffix_drafter.hpp"
#include "nc_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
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

class NcSpecSession {
public:
    NcSpecSession(const NcEngine& eng, const NcEngineOpts& opts)
        : sfx_(3, 64, std::min<size_t>(1u << 20, (size_t)std::max(4096, opts.max_ctx) + 4096)),
          policy_(std::max(2, 1 + eng.spec_verify_max())),
          mode_(opts.spec_mode),
          mtp_loaded_(eng.placement().mtp_loaded),
          dflash2_loaded_(eng.placement().dflash2_loaded),
          mtp_depth_(std::clamp(opts.mtp_depth, 1, 5)),
          dflash2_depth_(std::clamp(eng.placement().dflash2_depth > 0 ? eng.placement().dflash2_depth : opts.dflash2_depth, 1, 15)),
          max_draft_(eng.spec_verify_max()) {
        buf_.resize((size_t)std::max(1, max_draft_));
        if (mode_ != "auto" && mode_ != "suffix" && mode_ != "mtp" && mode_ != "dflash2" && mode_ != "none") {
            mode_ = "auto";
        }
        if (mode_ == "dflash2" && !dflash2_loaded_) mode_ = mtp_loaded_ ? "mtp" : "none";
        if (mode_ == "mtp" && !mtp_loaded_) mode_ = "none";
        if (mode_ == "mtp") max_draft_ = std::min(max_draft_, std::max(0, opts.spec_max_draft));
        if (mode_ == "dflash2") max_draft_ = std::min(max_draft_, dflash2_depth_);
    }

    bool active() const { return mode_ != "none" && max_draft_ > 0 && (mode_ != "mtp" || mtp_loaded_) && (mode_ != "dflash2" || dflash2_loaded_); }
    bool suffix_enabled() const { return mode_ == "auto" || mode_ == "suffix"; }
    bool dflash2_enabled() const { return dflash2_loaded_ && (mode_ == "auto" || mode_ == "dflash2"); }
    bool mtp_enabled() const { return mtp_loaded_ && !dflash2_enabled() && (mode_ == "auto" || mode_ == "mtp"); }

    void seed_prompt(const std::vector<int>& prompt_ids, const NcConfig& cfg) {
        sfx_.reset();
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
        if (!clean.empty()) sfx_.append(clean.data(), clean.size());
    }

    void seed_token(int tok) {
        if (suffix_enabled()) sfx_.append((int32_t)tok);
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
        policy_.set_context((long long)eng.cur_pos());

        const bool use_sfx = suffix_enabled();
        const bool use_df2 = dflash2_enabled() && eng.dflash2_ready();
        const bool use_mtp = mtp_enabled();
        const int lk_k = use_sfx ? sfx_.propose(cap_d, buf_.data()) : 0;
        const int lk_match = use_sfx ? sfx_.last_match() : 0;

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
            policy_.observe(is_lookup, 1 + (int)drafts.size(), accepted, is_lookup ? lk_match : 0, ms);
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
            policy_.observe(false, 1, 0, 0, ms);
            out_tokens.push_back(nxt);
            seed_token(nxt);
            return true;
        };

        // Mode 1: Suffix-only (Zero-VRAM lossless speculation when --mtp 0 and no DFlash2 or --spec suffix)
        if (!use_df2 && !use_mtp) {
            if (lk_k > 0) {
                const auto pk = policy_.choose(1, lk_k, lk_match);
                if (pk.lookup && pk.t >= 2) {
                    const int d_cnt = std::min(lk_k, pk.t - 1);
                    std::vector<int> drafts(buf_.begin(), buf_.begin() + d_cnt);
                    return commit_verify(drafts, nullptr, true, false, 0.0);
                }
            }
            return fallback_plain();
        }

        // Mode 2: Trusted Suffix skips running drafter when long match has high empirical hold rate
        if (use_sfx && lk_k > 0 && mtp_draft_ms_ > 0.0 && policy_.trust(last_mtp_t_, lk_k, lk_match)) {
            const auto pk = policy_.choose(last_mtp_t_, lk_k, lk_match);
            if (pk.lookup && pk.t >= 2) {
                const int d_cnt = std::min(lk_k, pk.t - 1);
                std::vector<int> drafts(buf_.begin(), buf_.begin() + d_cnt);
                return commit_verify(drafts, nullptr, true, false, mtp_draft_ms_);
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
                const auto pk = policy_.choose(last_mtp_t_, lk_k, lk_match);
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
            const auto pk = policy_.choose(last_mtp_t_, lk_k, lk_match);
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
    maya::spec::SuffixDrafter sfx_;
    maya::spec::DraftPolicy policy_;
    std::string mode_;
    bool mtp_loaded_ = false;
    bool dflash2_loaded_ = false;
    int mtp_depth_ = 3;
    int dflash2_depth_ = 5;
    int max_draft_ = 5;
    int last_mtp_t_ = 1;
    double mtp_draft_ms_ = 0.0;
    std::vector<int32_t> buf_;
};

}  // namespace strata::nemochonk
