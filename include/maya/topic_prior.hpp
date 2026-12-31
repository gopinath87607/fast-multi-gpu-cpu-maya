// include/maya/topic_prior.hpp - Async EMA + IDF Expert Topic Clustering Prior (100% lossless placement only).
// Ported and generalized from NimbleChonk core/tier/topics.{h,cpp} (BSD-3-Clause, hamb1y / Straull) for both
// DeepSeek-V4.1 (ds4) and Mistral 5 NemoChonk (nemochonk), with optional automatic online library recording.
//
// PLACEMENT ONLY: adjusts expert warm/eviction priority, never alters routing or outputs.
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
#pragma once

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace maya::opt::topics {

inline constexpr int kMaxRows = 1024;
inline constexpr float kLibraryWeight = 16.0f;
inline constexpr uint64_t kLongPrompt = 1024;
inline constexpr int kUpdateAt[] = {12, 24, 48, 80, 140, 240, 400, 700};
inline constexpr int kNumUpdates = (int) (sizeof(kUpdateAt) / sizeof(kUpdateAt[0]));

struct Library {
    int n_ord = 0;
    int n_exp = 0;
    int rows = 0;
    uint64_t ident = 0;
    std::vector<uint8_t> q;  // [rows][n_ord * n_exp]: round(255 * sqrt(uses / tokens))
    size_t n() const { return (size_t) n_ord * (size_t) n_exp; }
};
using LibraryPtr = std::shared_ptr<const Library>;

inline uint64_t fnv1a_64(const void* data, size_t len, uint64_t seed = 14695981039346656037ULL) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline void add_row(Library& l, const uint32_t* counts, uint64_t tokens) {
    if (l.n_ord <= 0 || l.n_exp <= 0 || tokens == 0 || !counts || l.rows >= kMaxRows) return;
    const size_t n = l.n();
    const size_t off = l.q.size();
    l.q.resize(off + n);
    const double inv = 1.0 / (double) tokens;
    for (size_t i = 0; i < n; ++i) {
        const double f = std::clamp((double) counts[i] * inv, 0.0, 1.0);
        const int v = (int) std::llround(255.0 * std::sqrt(f));
        l.q[off + i] = (uint8_t) std::clamp(v, 0, 255);
    }
    ++l.rows;
}

struct FileHeader {
    char magic[8];
    uint32_t version;
    uint32_t n_ord;
    uint32_t n_exp;
    uint32_t rows;
    uint64_t ident;
    uint64_t hash;
    uint64_t zero;
};
static_assert(sizeof(FileHeader) == 48, "NCTOPIC1 header must be 48 bytes");

inline bool save(const std::string& path, const Library& l, std::string* err = nullptr) {
    if (l.n_ord <= 0 || l.n_exp <= 0 || l.rows <= 0 || l.q.size() != (size_t) l.rows * l.n()) {
        if (err) *err = "invalid topic library";
        return false;
    }
    FileHeader h{};
    std::memcpy(h.magic, "NCTOPIC1", 8);
    h.version = 1;
    h.n_ord = (uint32_t) l.n_ord;
    h.n_exp = (uint32_t) l.n_exp;
    h.rows = (uint32_t) l.rows;
    h.ident = l.ident;
    h.hash = 0;
    h.zero = 0;
    uint64_t hh = fnv1a_64(&h, sizeof(h));
    hh = fnv1a_64(l.q.data(), l.q.size(), hh);
    h.hash = hh;

    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        if (err) *err = "cannot write topic library";
        return false;
    }
    const bool ok = std::fwrite(&h, sizeof(h), 1, f) == 1 &&
                    std::fwrite(l.q.data(), 1, l.q.size(), f) == l.q.size();
    std::fclose(f);
    if (!ok && err) *err = "write error saving topic library";
    return ok;
}

inline LibraryPtr load(const std::string& path, int n_ord, int n_exp, uint64_t ident, std::string* err = nullptr) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (err) *err = "cannot open topic library";
        return nullptr;
    }
    FileHeader h{};
    if (std::fread(&h, sizeof(h), 1, f) != 1 || std::memcmp(h.magic, "NCTOPIC1", 8) != 0 || h.version != 1 ||
        h.zero != 0 || (int) h.n_ord != n_ord || (int) h.n_exp != n_exp || h.rows == 0 || (int) h.rows > kMaxRows) {
        std::fclose(f);
        if (err) *err = "topic library header mismatch";
        return nullptr;
    }
    if (ident != 0 && h.ident != 0 && h.ident != ident) {
        std::fclose(f);
        if (err) *err = "topic library checkpoint identity mismatch";
        return nullptr;
    }
    const size_t body_bytes = (size_t) h.rows * (size_t) n_ord * (size_t) n_exp;
    auto lib = std::make_shared<Library>();
    lib->n_ord = n_ord;
    lib->n_exp = n_exp;
    lib->rows = (int) h.rows;
    lib->ident = h.ident;
    lib->q.resize(body_bytes);
    if (std::fread(lib->q.data(), 1, body_bytes, f) != body_bytes) {
        std::fclose(f);
        if (err) *err = "topic library truncated";
        return nullptr;
    }
    std::fclose(f);
    const uint64_t stored_hash = h.hash;
    h.hash = 0;
    uint64_t calc = fnv1a_64(&h, sizeof(h));
    calc = fnv1a_64(lib->q.data(), lib->q.size(), calc);
    if (stored_hash != 0 && calc != stored_hash) {
        if (err) *err = "topic library hash mismatch";
        return nullptr;
    }
    return lib;
}

class Model {
public:
    explicit Model(LibraryPtr l) : l_(std::move(l)) {
        for (int b = 0; b < 256; ++b) {
            const double x = (double) b / 255.0;
            const double f = x * x;
            seen_[b] = (float) (1.0 - std::exp(-500.0 * f));
            logp_[b] = (float) std::log(std::max(1e-6, f));
        }
        if (!l_ || l_->rows <= 0) return;
        const size_t n = l_->n();
        idf_.assign(n, 1.0f);
        for (size_t g = 0; g < n; ++g) {
            int df = 0;
            for (int r = 0; r < l_->rows; ++r) {
                if (l_->q[(size_t) r * n + g] >= 20) ++df;
            }
            const float raw = std::log((1.0f + (float) l_->rows) / (1.0f + (float) df));
            idf_[g] = std::clamp(0.5f + raw * 0.5f, 0.5f, 2.0f);
        }
    }

    const Library& lib() const { return *l_; }

    std::vector<double> weights_weighted(const std::vector<float>& counts) const {
        const int R = l_ ? l_->rows : 0;
        if (R <= 0) return {};
        const size_t n = l_->n();
        double total = 0.0;
        for (size_t i = 0; i < std::min(n, counts.size()); ++i) total += (double) counts[i];
        if (total <= 1e-9) return std::vector<double>((size_t) R, 1.0 / (double) R);

        std::vector<double> ll((size_t) R, 0.0);
        double max_ll = -1e300;
        for (int r = 0; r < R; ++r) {
            const uint8_t* row = l_->q.data() + (size_t) r * n;
            double s = 0.0;
            for (size_t i = 0; i < std::min(n, counts.size()); ++i) {
                if (counts[i] > 0.0f) s += (double) counts[i] * (double) idf_[i] * (double) logp_[row[i]];
            }
            ll[(size_t) r] = s / std::max(1.0, total);
            if (ll[(size_t) r] > max_ll) max_ll = ll[(size_t) r];
        }
        double z = 0.0;
        for (int r = 0; r < R; ++r) {
            ll[(size_t) r] = std::exp(std::max(-60.0, (ll[(size_t) r] - max_ll) * 8.0));
            z += ll[(size_t) r];
        }
        const double inv = z > 0.0 ? 1.0 / z : 1.0 / (double) R;
        for (double& w : ll) w *= inv;
        return ll;
    }

    std::vector<float> predict(const std::vector<double>& w) const {
        const size_t n = l_ ? l_->n() : 0;
        std::vector<float> out(n, 0.0f);
        if (!l_ || w.size() != (size_t) l_->rows) return out;
        for (int r = 0; r < l_->rows; ++r) {
            const float wr = (float) w[(size_t) r];
            if (wr < 1e-5f) continue;
            const uint8_t* row = l_->q.data() + (size_t) r * n;
            for (size_t g = 0; g < n; ++g) out[g] += wr * seen_[row[g]];
        }
        return out;
    }

private:
    LibraryPtr l_;
    std::vector<float> idf_;
    float seen_[256] = {};
    float logp_[256] = {};
};

inline std::vector<float> prior_of(const std::vector<float>& score) {
    const size_t n = score.size();
    std::vector<float> out(n, 0.0f);
    if (n == 0) return out;
    std::vector<size_t> ord(n);
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return score[a] > score[b]; });
    const float inv = 1.0f / (float) n;
    for (size_t rank = 0; rank < n; ++rank) out[ord[rank]] = 0.5f * (1.0f - (float) rank * inv);
    return out;
}

class Worker {
public:
    explicit Worker(LibraryPtr l) : m_(std::move(l)) {
        th_ = std::thread([this] { run(); });
    }
    ~Worker() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_one();
        if (th_.joinable()) th_.join();
    }

    void post(std::vector<uint32_t> counts, std::vector<float> history) {
        std::lock_guard<std::mutex> lk(mu_);
        counts_ = std::move(counts);
        history_ = std::move(history);
        job_ = true;
        ++gen_;
        cv_.notify_one();
    }

    bool take(std::vector<float>& prior) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!ready_) return false;
        prior = std::move(out_);
        ready_ = false;
        return true;
    }

    void cancel() {
        std::lock_guard<std::mutex> lk(mu_);
        job_ = false;
        ready_ = false;
        ++gen_;
        prev_counts_.clear();
        ema_counts_.clear();
    }

private:
    void run() {
        for (;;) {
            std::vector<uint32_t> c;
            std::vector<float> h;
            uint64_t g = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || job_; });
                if (quit_) return;
                c = std::move(counts_);
                h = std::move(history_);
                g = gen_;
                job_ = false;
            }
            const size_t n = c.size();
            if (prev_counts_.size() != n) {
                prev_counts_.assign(n, 0);
                ema_counts_.assign(n, 0.0f);
            }
            // Online EMA delta focus for rapid mid-conversation topic shifts
            for (size_t i = 0; i < n; ++i) {
                const float delta = (c[i] >= prev_counts_[i]) ? (float) (c[i] - prev_counts_[i]) : (float) c[i];
                ema_counts_[i] = 0.70f * ema_counts_[i] + delta;
                prev_counts_[i] = c[i];
            }
            const auto w = m_.weights_weighted(ema_counts_);
            std::vector<float> pred = m_.predict(w);
            const size_t m = std::min(pred.size(), h.size());
            std::vector<float> comb(pred.size(), 0.0f);
            for (size_t i = 0; i < pred.size(); ++i) {
                comb[i] = (i < m ? h[i] : 0.0f) + kLibraryWeight * pred[i];
            }
            std::vector<float> pr = prior_of(comb);
            std::lock_guard<std::mutex> lk(mu_);
            if (g == gen_) {
                out_ = std::move(pr);
                ready_ = true;
            }
        }
    }

    Model m_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool quit_ = false, job_ = false, ready_ = false;
    uint64_t gen_ = 0;
    std::vector<uint32_t> counts_, prev_counts_;
    std::vector<float> ema_counts_, history_, out_;
    std::thread th_;
};

}  // namespace maya::opt::topics
