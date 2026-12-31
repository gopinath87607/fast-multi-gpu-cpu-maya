// include/maya/route_pred.hpp - Cross-layer host-only MoE expert predictor (100% lossless prefetch hint).
// Supports BOTH:
//   1. Pre-fitted WMP1 linear transition tables (NimbleChonk format: int8 cross-layer maps + low-rank token embd map).
//   2. Zero-file Online Cross-Layer Markov + EMA Transition Predictor (works immediately for any (L, E, K) model,
//      including DeepSeek-V4.1 (40x384, k=6) and Mistral 5 NemoChonk (28..40x512, k=10), with zero offline setup).
//
// PLACEMENT / PREFETCH HINT ONLY: never alters router logits, gating weights, or output tokens.
// Inspired by NimbleChonk core/engine/routepred.h (BSD-3-Clause, hamb1y / Straull).
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__AVX2__) && !defined(__CUDA_ARCH__)
#include <immintrin.h>
#endif

namespace maya::opt {

class RoutePred {
public:
    static constexpr int kMaxTopK = 16;
    static constexpr int kOnlineFanout = 8;  // top co-occurring next-layer experts tracked per source expert

    RoutePred() = default;

    void init(int num_layers, int num_experts, int top_k) {
        L_ = std::max(1, num_layers);
        E_ = std::max(1, num_experts);
        K_ = std::clamp(top_k, 1, kMaxTopK);
        ew_.assign((size_t) L_ * (size_t) E_, 0.0f);
        prev_.assign((size_t) L_ * (size_t) E_, 0.0f);
        scores_[0].assign((size_t) E_, 0.0f);
        scores_[1].assign((size_t) E_, 0.0f);
        for (int r = 0; r < 2; ++r) {
            ids_[r].assign((size_t) L_ * (size_t) K_, 0);
            has_ids_[r].assign((size_t) L_, 0);
            token_[r] = -1;
        }
        seen_.clear();
        // Online compact sparse transition table: for each (layer l -> l+1, src expert e), track top-kOnlineFanout
        // (dst_expert, decaying_weight) pairs. Total memory for 40x384 = ~983 KB (fits comfortably in L3 cache!).
        online_trans_.assign((size_t) std::max(0, L_ - 1) * (size_t) E_, OnlineRow{});
        wmp_loaded_ = false;
        initialized_ = true;
    }

    bool ready() const { return initialized_; }
    bool has_wmp() const { return wmp_loaded_; }
    int num_layers() const { return L_; }
    int num_experts() const { return E_; }
    int top_k() const { return K_; }

    // Load an optional NimbleChonk-compatible WMP1 binary predictor file for (O, E, H).
    bool load_wmp1(const std::string& path, int expected_dim, std::string* err = nullptr) {
        if (!initialized_) {
            if (err) *err = "RoutePred::init must be called before load_wmp1";
            return false;
        }
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) {
            if (err) *err = "cannot open WMP1 file";
            return false;
        }
        char magic[4] = {};
        int32_t rank = 0;
        bool ok = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "WMP1", 4) == 0 &&
                  std::fread(&rank, 4, 1, f) == 1 && rank >= 8 && rank <= E_ && (rank % 8) == 0;
        if (!ok) {
            std::fclose(f);
            if (err) *err = "invalid WMP1 header";
            return false;
        }
        const size_t ord_bytes = (size_t) E_ * 4 + 3 * 4 + 3 * (size_t) E_ * (size_t) E_;
        const size_t head_bytes = 8 + 4 * ((size_t) E_ + (size_t) (expected_dim + E_) * (size_t) rank);
        const size_t want_size = head_bytes + ord_bytes * (size_t) std::max(0, L_ - 1);
        std::fseek(f, 0, SEEK_END);
        const long fsz = std::ftell(f);
        if (fsz < 0 || (size_t) fsz != want_size) {
            std::fclose(f);
            if (err) *err = "WMP1 size mismatch for model geometry";
            return false;
        }
        std::fseek(f, 8, SEEK_SET);
        wmp_rank_ = rank;
        wmp_dim_ = expected_dim;
        c0_.resize((size_t) E_);
        U_.resize((size_t) expected_dim * (size_t) rank);
        P_.resize((size_t) rank * (size_t) E_);
        wmp_c_.resize((size_t) std::max(0, L_ - 1) * (size_t) E_);
        wmp_sc_.resize((size_t) std::max(0, L_ - 1) * 3);
        wmp_w_.resize((size_t) std::max(0, L_ - 1) * 3 * (size_t) E_ * (size_t) E_);
        ok = std::fread(c0_.data(), 4, c0_.size(), f) == c0_.size() &&
             std::fread(U_.data(), 4, U_.size(), f) == U_.size() &&
             std::fread(P_.data(), 4, P_.size(), f) == P_.size();
        for (int o = 0; ok && o < L_ - 1; ++o) {
            ok = std::fread(&wmp_c_[(size_t) o * (size_t) E_], 4, (size_t) E_, f) == (size_t) E_ &&
                 std::fread(&wmp_sc_[(size_t) o * 3], 4, 3, f) == 3 &&
                 std::fread(&wmp_w_[(size_t) o * 3 * (size_t) E_ * (size_t) E_], 1, 3 * (size_t) E_ * (size_t) E_, f) ==
                     3 * (size_t) E_ * (size_t) E_;
        }
        std::fclose(f);
        if (!ok) {
            wmp_loaded_ = false;
            if (err) *err = "WMP1 read error";
            return false;
        }
        auto all_finite = [](const std::vector<float>& v) {
            for (float x : v)
                if (!std::isfinite(x)) return false;
            return true;
        };
        if (!all_finite(c0_) || !all_finite(U_) || !all_finite(P_) || !all_finite(wmp_c_) || !all_finite(wmp_sc_)) {
            wmp_loaded_ = false;
            if (err) *err = "WMP1 contains non-finite values";
            return false;
        }
        wmp_loaded_ = true;
        return true;
    }

    // Record the actual top-K routed experts of layer `layer` (0 <= layer < L) for row 0 (committed) or row 1 (trial).
    void note(int layer, const int* expert_ids, int k_actual, int row = 0) {
        if (!initialized_ || layer < 0 || layer >= L_ || !expert_ids || row < 0 || row > 1) return;
        const int kn = std::min(k_actual, K_);
        uint16_t* dst = &ids_[row][(size_t) layer * (size_t) K_];
        for (int i = 0; i < kn; ++i) {
            const int e = expert_ids[i];
            dst[i] = (e >= 0 && e < E_) ? (uint16_t) e : 0u;
        }
        for (int i = kn; i < K_; ++i) dst[i] = dst[std::max(0, kn - 1)];
        has_ids_[row][(size_t) layer] = 1;
        if (row == 0) commit_layer(layer, 0);
    }

    // Commit trial row 1 once speculative verification accepts it.
    void keep_trial() {
        if (!initialized_) return;
        for (int l = 0; l < L_; ++l) {
            if (has_ids_[1][(size_t) l]) commit_layer(l, 1);
        }
    }

    void reset_trial() {
        if (!initialized_) return;
        std::fill(has_ids_[1].begin(), has_ids_[1].end(), (uint8_t) 0);
        token_[1] = -1;
    }

    // Predict layer 0 expert scores from token ID (and optional embedding row if WMP1 is loaded).
    const float* predict_first(int tok, const float* emb = nullptr, int row = 0) {
        if (!initialized_ || row < 0 || row > 1) return nullptr;
        token_[row] = tok;
        float* s = scores_[row].data();
        if (wmp_loaded_ && emb != nullptr && wmp_dim_ > 0) {
            std::memcpy(s, c0_.data(), (size_t) E_ * sizeof(float));
            std::vector<float> z((size_t) wmp_rank_, 0.0f);
            for (int h = 0; h < wmp_dim_; ++h) {
                const float eh = emb[h];
                const float* u = &U_[(size_t) h * (size_t) wmp_rank_];
                for (int r = 0; r < wmp_rank_; ++r) z[(size_t) r] += eh * u[r];
            }
            for (int r = 0; r < wmp_rank_; ++r) {
                const float zr = z[(size_t) r];
                const float* p = &P_[(size_t) r * (size_t) E_];
                for (int e = 0; e < E_; ++e) s[e] += zr * p[e];
            }
        } else {
            std::memset(s, 0, (size_t) E_ * sizeof(float));
        }
        add_history(s, 0);
        auto it = seen_.find(tok);
        if (it != seen_.end()) {
            for (int i = 0; i < K_; ++i) {
                const uint16_t e = it->second[(size_t) i];
                if (e < (uint16_t) E_) s[e] += 0.35f;
            }
        }
        return s;
    }

    // Predict layer `layer + 1` expert scores from layer `layer`'s routing (optional router logits if WMP1 loaded).
    const float* predict_next(int layer, const float* logits = nullptr, int row = 0) {
        if (!initialized_ || layer < 0 || layer + 1 >= L_ || row < 0 || row > 1) return nullptr;
        float* s = scores_[row].data();
        if (wmp_loaded_) {
            const float* c = &wmp_c_[(size_t) layer * (size_t) E_];
            const float* sc = &wmp_sc_[(size_t) layer * 3];
            const int8_t* w0 = &wmp_w_[(size_t) layer * 3 * (size_t) E_ * (size_t) E_];
            std::memcpy(s, c, (size_t) E_ * sizeof(float));
            if (logits != nullptr) {
                // Top-48 logits above threshold (matching NimbleChonk RoutePred::next)
                const int nv = std::min(48, E_ - 1);
                float th = -1e30f;
                if (nv > 0) {
                    std::vector<float> tmp(logits, logits + E_);
                    std::nth_element(tmp.begin(), tmp.begin() + (E_ - nv - 1), tmp.end());
                    th = tmp[(size_t) (E_ - nv - 1)];
                }
                for (int e = 0; e < E_; ++e) {
                    if (logits[e] > th) add_i8_row(s, w0 + (size_t) e * (size_t) E_, sc[0] * (logits[e] - th), E_);
                }
            }
            for (int d = 1; d <= 2 && layer - d >= 0; ++d) {
                if (!has_ids_[row][(size_t) (layer - d)]) continue;
                const int8_t* wd = w0 + (size_t) d * (size_t) E_ * (size_t) E_;
                const uint16_t* prev_ids = &ids_[row][(size_t) (layer - d) * (size_t) K_];
                for (int i = 0; i < K_; ++i) {
                    if (prev_ids[i] < (uint16_t) E_) add_i8_row(s, wd + (size_t) prev_ids[i] * (size_t) E_, sc[d], E_);
                }
            }
        } else {
            std::memset(s, 0, (size_t) E_ * sizeof(float));
            if (has_ids_[row][(size_t) layer]) {
                const uint16_t* cur_ids = &ids_[row][(size_t) layer * (size_t) K_];
                const size_t base = (size_t) layer * (size_t) E_;
                for (int i = 0; i < K_; ++i) {
                    const uint16_t src = cur_ids[i];
                    if (src >= (uint16_t) E_) continue;
                    const OnlineRow& r = online_trans_[base + (size_t) src];
                    const float rank_w = 1.0f / (1.0f + 0.15f * (float) i);
                    for (int j = 0; j < r.n; ++j) {
                        if (r.dst[j] < (uint16_t) E_) s[r.dst[j]] += r.w[j] * rank_w;
                    }
                }
            }
        }
        add_history(s, layer + 1);
        return s;
    }

    // Convenience helper: extract top-M unique expert indices from the latest prediction vector for `row`.
    int top_m(int m, int* out_ids, int row = 0, const uint8_t* skip_mask = nullptr) const {
        if (!initialized_ || !out_ids || m <= 0 || row < 0 || row > 1) return 0;
        const float* s = scores_[row].data();
        const int take = std::min(m, E_);
        int got = 0;
        float best_v[32];
        int best_e[32];
        const int cap = std::min(take, 32);
        for (int e = 0; e < E_; ++e) {
            if (skip_mask && skip_mask[e]) continue;
            const float v = s[e];
            if (v <= 0.0f && got >= cap) continue;
            int pos = got;
            if (got < cap) {
                ++got;
            } else if (v <= best_v[cap - 1]) {
                continue;
            } else {
                pos = cap - 1;
            }
            while (pos > 0 && v > best_v[pos - 1]) {
                best_v[pos] = best_v[pos - 1];
                best_e[pos] = best_e[pos - 1];
                --pos;
            }
            best_v[pos] = v;
            best_e[pos] = e;
        }
        for (int i = 0; i < got; ++i) out_ids[i] = best_e[i];
        return got;
    }

    // Combine row 0 and row 1 predictions by elementwise max (for speculative B=2 steps).
    const float* either() {
        if (!initialized_) return nullptr;
        float* s0 = scores_[0].data();
        const float* s1 = scores_[1].data();
        for (int e = 0; e < E_; ++e) s0[e] = std::max(s0[e], s1[e]);
        return s0;
    }

private:
    struct OnlineRow {
        uint16_t dst[kOnlineFanout] = {};
        float w[kOnlineFanout] = {};
        uint8_t n = 0;

        void observe(uint16_t e, float gain) {
            for (int i = 0; i < n; ++i) w[i] *= 0.96f;
            for (int i = 0; i < n; ++i) {
                if (dst[i] == e) {
                    w[i] += gain;
                    return;
                }
            }
            if (n < kOnlineFanout) {
                dst[n] = e;
                w[n] = gain;
                ++n;
                return;
            }
            int min_i = 0;
            for (int i = 1; i < n; ++i)
                if (w[i] < w[min_i]) min_i = i;
            if (gain >= w[min_i] * 0.5f) {
                dst[min_i] = e;
                w[min_i] = gain;
            }
        }
    };

    static void add_i8_row(float* s, const int8_t* r, float w, int E) {
#if defined(__AVX2__) && !defined(__CUDA_ARCH__)
        const __m256 kw = _mm256_set1_ps(w);
        int e = 0;
        for (; e + 8 <= E; e += 8) {
            __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r + e));
            __m256 rf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
            _mm256_storeu_ps(s + e, _mm256_fmadd_ps(kw, rf, _mm256_loadu_ps(s + e)));
        }
        for (; e < E; ++e) s[e] += w * (float) r[e];
#else
        for (int e = 0; e < E; ++e) s[e] += w * (float) r[e];
#endif
    }

    void add_history(float* s, int layer) const {
        const float* p = &prev_[(size_t) layer * (size_t) E_];
        const float* w = &ew_[(size_t) layer * (size_t) E_];
#if defined(__AVX2__) && !defined(__CUDA_ARCH__)
        const __m256 ka = _mm256_set1_ps(0.15f), kb = _mm256_set1_ps(0.60f);
        int e = 0;
        for (; e + 8 <= E_; e += 8) {
            __m256 v = _mm256_fmadd_ps(kb, _mm256_loadu_ps(w + e), _mm256_loadu_ps(s + e));
            v = _mm256_fmadd_ps(ka, _mm256_loadu_ps(p + e), v);
            _mm256_storeu_ps(s + e, v);
        }
        for (; e < E_; ++e) s[e] += 0.60f * w[e] + 0.15f * p[e];
#else
        for (int e = 0; e < E_; ++e) s[e] += 0.60f * w[e] + 0.15f * p[e];
#endif
    }

    void commit_layer(int layer, int row) {
        const uint16_t* id = &ids_[row][(size_t) layer * (size_t) K_];
        float* w = &ew_[(size_t) layer * (size_t) E_];
        float* p = &prev_[(size_t) layer * (size_t) E_];
        for (int e = 0; e < E_; ++e) {
            w[e] *= 0.98f;
            p[e] = 0.0f;
        }
        for (int i = 0; i < K_; ++i) {
            if (id[i] < (uint16_t) E_) {
                w[id[i]] += 0.02f;
                p[id[i]] = 1.0f;
            }
        }
        if (layer == 0 && token_[row] >= 0) {
            if (seen_.size() >= 65536) seen_.clear();
            auto& arr = seen_[token_[row]];
            for (int i = 0; i < K_; ++i) arr[(size_t) i] = id[i];
        }
        // Update online cross-layer Markov transitions (layer - 1 -> layer)
        if (!wmp_loaded_ && layer > 0 && has_ids_[row][(size_t) (layer - 1)]) {
            const uint16_t* pid = &ids_[row][(size_t) (layer - 1) * (size_t) K_];
            const size_t base = (size_t) (layer - 1) * (size_t) E_;
            const int src_n = std::min(K_, 4);
            const int dst_n = std::min(K_, 6);
            for (int i = 0; i < src_n; ++i) {
                if (pid[i] >= (uint16_t) E_) continue;
                OnlineRow& orow = online_trans_[base + (size_t) pid[i]];
                for (int j = 0; j < dst_n; ++j) {
                    if (id[j] < (uint16_t) E_) orow.observe(id[j], 0.08f / (float) (1 + j));
                }
            }
        }
    }

    bool initialized_ = false;
    bool wmp_loaded_ = false;
    int L_ = 0, E_ = 0, K_ = 0;
    int wmp_rank_ = 0, wmp_dim_ = 0;
    std::vector<float> c0_, U_, P_;
    std::vector<float> wmp_c_, wmp_sc_;
    std::vector<int8_t> wmp_w_;
    std::vector<float> ew_, prev_;
    std::vector<float> scores_[2];
    std::vector<uint16_t> ids_[2];
    std::vector<uint8_t> has_ids_[2];
    int token_[2] = {-1, -1};
    std::unordered_map<int, std::array<uint16_t, kMaxTopK>> seen_;
    std::vector<OnlineRow> online_trans_;
};

}  // namespace maya::opt
