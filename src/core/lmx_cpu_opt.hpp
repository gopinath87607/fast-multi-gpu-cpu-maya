// src/core/lmx_cpu_opt.hpp - Shared CPU optimization primitives for FastMaya engines:
//   1. Atomic HUSH background-I/O priority gate (pauses background prefetches during foreground critical reads)
//   2. 4-way set-associative fixed-RAM sharded LRU cache for SSD-Engram hot rows (zero heap churn)
//   3. Fast AVX2+F16C FP32 <-> FP16 vector pack/unpack (+ additive accumulate)
//   4. Opt-in conservative SwiGLU gate-sparsity threshold helper (*_CPU_GATE_CUT; 0.0 = 100% lossless default)
//   5. Bandwidth-saturation CPU thread count auto-benchmark (hands()-style DDR4 sweep)
//   6. AVX-2 vpshufb LUT repacked IQ1_S GEMV (64-row WIDE blocks) & branchless IQ2_XXS N=1..4 multi-token dots
//
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
// Portions inspired by LocalMaxxer (Copyright (c) 2026 LocalMaxxer, MIT License —
// https://github.com/LocalMaxxer/LocalMaxxer): HUSH I/O gate, hands() thread sweep, lut.rs vpshufb IQ1_S
// repacking, dot_iq2xxs_masked branchless parity decode, and SwiGLU gate-cut threshold.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace maya::opt {

// ============================================================================
// 0. Portable runtime AVX2 / FMA / F16C detection
// ============================================================================
inline bool cpu_has_avx2_fma_f16c() noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool ok = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    }();
    return ok;
#elif defined(_M_X64) && defined(__AVX2__)
    return true;
#else
    return false;
#endif
}

// ============================================================================
// 1. Atomic HUSH I/O Priority Gate (LocalMaxxer MIT-inspired)
// Foreground latency-critical reads (active Engram / hot experts) increment the
// global HUSH counter; background prefetchers / drafter refill threads yield
// briefly (100 us) while HUSH > 0 so they never contend on QLC NVMe queues.
// ============================================================================
inline std::atomic<uint64_t>& hush_counter() noexcept {
    static std::atomic<uint64_t> g_hush{0};
    return g_hush;
}

inline bool hush_enabled() noexcept {
    static const bool on = [] {
        auto is_on = [](const char* k) {
            const char* v = std::getenv(k);
            return v != nullptr && *v != '\0' && std::atoi(v) != 0;
        };
        return is_on("MAYA_HUSH") || is_on("DS4_HUSH") || is_on("HY4_HUSH");
    }();
    return on;
}

struct HushGuard {
    bool active = false;
    explicit HushGuard(bool enable = true) noexcept {
        if (enable && hush_enabled()) {
            hush_counter().fetch_add(1, std::memory_order_acq_rel);
            active = true;
        }
    }
    ~HushGuard() noexcept {
        if (active) hush_counter().fetch_sub(1, std::memory_order_acq_rel);
    }
    HushGuard(const HushGuard&) = delete;
    HushGuard& operator=(const HushGuard&) = delete;
};

inline bool hush_active() noexcept {
    return hush_counter().load(std::memory_order_acquire) > 0;
}

inline void hush_yield_bg(const std::atomic<bool>* stop = nullptr, int max_yields = 500) noexcept {
    if (!hush_enabled()) return;
    for (int i = 0; i < max_yields && hush_counter().load(std::memory_order_acquire) > 0; ++i) {
        if (stop && stop->load(std::memory_order_relaxed)) return;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

// ============================================================================
// 2. Fast FP32 <-> FP16 Conversion (AVX2+F16C with portable fallback)
// Used for 2x lower PCIe bandwidth on CPU->GPU & peer->host expert writeback.
// ============================================================================
inline uint16_t f32_to_f16_scalar(float f) noexcept {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) return (uint16_t) (sign | 0x7C00u | (mant ? 0x0200u : 0u));
    const int e = (int) exp - 127 + 15;
    if (e >= 31) return (uint16_t) (sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        const uint32_t m = (mant | 0x800000u) >> (1 - e);
        return (uint16_t) (sign | ((m + 0x1000u) >> 13));
    }
    return (uint16_t) (sign | ((uint32_t) e << 10) | ((mant + 0x1000u) >> 13));
}

inline float f16_to_f32_scalar(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            out = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,f16c")))
inline void pack_f32_to_f16_avx2(const float* src, uint16_t* dst, size_t n) noexcept {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(src + i);
        __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i*) (dst + i), h);
    }
    for (; i < n; ++i) dst[i] = f32_to_f16_scalar(src[i]);
}

__attribute__((target("avx2,f16c")))
inline void unpack_f16_to_f32_avx2(const uint16_t* src, float* dst, size_t n) noexcept {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128((const __m128i*) (src + i));
        __m256 v = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst + i, v);
    }
    for (; i < n; ++i) dst[i] = f16_to_f32_scalar(src[i]);
}

__attribute__((target("avx2,f16c")))
inline void unpack_f16_add_f32_avx2(const uint16_t* src, float* dst, size_t n) noexcept {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128((const __m128i*) (src + i));
        __m256 v = _mm256_cvtph_ps(h);
        __m256 d = _mm256_loadu_ps(dst + i);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(d, v));
    }
    for (; i < n; ++i) dst[i] += f16_to_f32_scalar(src[i]);
}

__attribute__((target("avx2,f16c,fma")))
inline void unpack_f16_scaled_to_f32_avx2(const uint16_t* src, float* dst, size_t n, float scale) noexcept {
    const __m256 sv = _mm256_set1_ps(scale);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128((const __m128i*) (src + i));
        __m256 v = _mm256_mul_ps(_mm256_cvtph_ps(h), sv);
        _mm256_storeu_ps(dst + i, v);
    }
    for (; i < n; ++i) dst[i] = f16_to_f32_scalar(src[i]) * scale;
}

__attribute__((target("avx2,f16c,fma")))
inline void unpack_f16_scaled_add_f32_avx2(const uint16_t* src, float* dst, size_t n, float scale) noexcept {
    const __m256 sv = _mm256_set1_ps(scale);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128((const __m128i*) (src + i));
        __m256 v = _mm256_cvtph_ps(h);
        __m256 d = _mm256_loadu_ps(dst + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(v, sv, d));
    }
    for (; i < n; ++i) dst[i] += f16_to_f32_scalar(src[i]) * scale;
}
#endif

inline void pack_f32_to_f16(const float* src, uint16_t* dst, size_t n) noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx2_fma_f16c()) { pack_f32_to_f16_avx2(src, dst, n); return; }
#endif
    for (size_t i = 0; i < n; ++i) dst[i] = f32_to_f16_scalar(src[i]);
}

inline void unpack_f16_to_f32(const uint16_t* src, float* dst, size_t n) noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx2_fma_f16c()) { unpack_f16_to_f32_avx2(src, dst, n); return; }
#endif
    for (size_t i = 0; i < n; ++i) dst[i] = f16_to_f32_scalar(src[i]);
}

inline void unpack_f16_add_f32(const uint16_t* src, float* dst, size_t n) noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx2_fma_f16c()) { unpack_f16_add_f32_avx2(src, dst, n); return; }
#endif
    for (size_t i = 0; i < n; ++i) dst[i] += f16_to_f32_scalar(src[i]);
}

inline void unpack_f16_scaled_to_f32(const uint16_t* src, float* dst, size_t n, float scale) noexcept {
    if (scale == 1.0f) { unpack_f16_to_f32(src, dst, n); return; }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx2_fma_f16c()) { unpack_f16_scaled_to_f32_avx2(src, dst, n, scale); return; }
#endif
    for (size_t i = 0; i < n; ++i) dst[i] = f16_to_f32_scalar(src[i]) * scale;
}

inline void unpack_f16_scaled_add_f32(const uint16_t* src, float* dst, size_t n, float scale) noexcept {
    if (scale == 1.0f) { unpack_f16_add_f32(src, dst, n); return; }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx2_fma_f16c()) { unpack_f16_scaled_add_f32_avx2(src, dst, n, scale); return; }
#endif
    for (size_t i = 0; i < n; ++i) dst[i] += f16_to_f32_scalar(src[i]) * scale;
}

// ============================================================================
// 3. Sharded 4-Way Set-Associative Fixed-RAM Hot-Row LRU Cache (SSD-Engram)
// Zero per-lookup heap allocations, exact memory cap (e.g., HY4_EG_LRU_MB=256),
// 64 independent lock shards for near-zero contention across reader threads.
// ============================================================================
class EgRowLru {
public:
    static constexpr size_t kWays = 4;
    static constexpr size_t kShards = 64;

    EgRowLru() = default;

    bool init(size_t max_bytes, size_t row_bytes) {
        clear();
        if (max_bytes < 64 * 1024 || row_bytes == 0) return false;
        rb_ = row_bytes;
        const size_t entry_stride = sizeof(uint64_t) + sizeof(uint32_t) + row_bytes;
        size_t total_sets = max_bytes / (kWays * entry_stride);
        if (total_sets < kShards) total_sets = kShards;
        // Round down to power of 2 >= kShards
        size_t p2 = kShards;
        while ((p2 << 1) <= total_sets) p2 <<= 1;
        n_sets_ = p2;
        set_mask_ = n_sets_ - 1;
        const size_t n_slots = n_sets_ * kWays;
        keys_.assign(n_slots, kEmptyKey);
        ages_.assign(n_slots, 0u);
        data_.assign(n_slots * rb_, 0u);
        tick_.store(1u, std::memory_order_relaxed);
        hits_.store(0u, std::memory_order_relaxed);
        misses_.store(0u, std::memory_order_relaxed);
        ready_ = true;
        return true;
    }

    void clear() {
        ready_ = false;
        rb_ = 0;
        n_sets_ = 0;
        set_mask_ = 0;
        keys_.clear();
        ages_.clear();
        data_.clear();
    }

    bool init_mb(size_t mb, size_t row_bytes) {
        return init(mb * (1ull << 20), row_bytes);
    }

    bool ready() const noexcept { return ready_; }
    bool enabled() const noexcept { return ready_; }
    size_t row_bytes() const noexcept { return rb_; }
    size_t capacity_rows() const noexcept { return n_sets_ * kWays; }
    uint64_t hits() const noexcept { return hits_.load(std::memory_order_relaxed); }
    uint64_t misses() const noexcept { return misses_.load(std::memory_order_relaxed); }

    bool get(uint64_t key, uint8_t* dst) noexcept { return lookup(key, dst); }
    void put(uint64_t key, const uint8_t* src) noexcept { insert(key, src); }

    bool lookup(uint64_t key, uint8_t* dst) noexcept {
        if (!ready_) return false;
        const size_t set = hash_set(key);
        std::lock_guard<std::mutex> lk(shards_[set & (kShards - 1)]);
        const size_t base = set * kWays;
        for (size_t w = 0; w < kWays; ++w) {
            if (keys_[base + w] == key) {
                ages_[base + w] = tick_.fetch_add(1u, std::memory_order_relaxed);
                std::memcpy(dst, data_.data() + (base + w) * rb_, rb_);
                hits_.fetch_add(1u, std::memory_order_relaxed);
                return true;
            }
        }
        misses_.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    void insert(uint64_t key, const uint8_t* src) noexcept {
        if (!ready_) return;
        const size_t set = hash_set(key);
        std::lock_guard<std::mutex> lk(shards_[set & (kShards - 1)]);
        const size_t base = set * kWays;
        size_t victim = 0;
        uint32_t oldest = UINT32_MAX;
        for (size_t w = 0; w < kWays; ++w) {
            if (keys_[base + w] == key || keys_[base + w] == kEmptyKey) {
                victim = w;
                break;
            }
            if (ages_[base + w] < oldest) {
                oldest = ages_[base + w];
                victim = w;
            }
        }
        keys_[base + victim] = key;
        ages_[base + victim] = tick_.fetch_add(1u, std::memory_order_relaxed);
        std::memcpy(data_.data() + (base + victim) * rb_, src, rb_);
    }

private:
    static constexpr uint64_t kEmptyKey = ~0ull;
    size_t hash_set(uint64_t k) const noexcept {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        return (size_t) (k & set_mask_);
    }

    bool ready_ = false;
    size_t rb_ = 0;
    size_t n_sets_ = 0;
    size_t set_mask_ = 0;
    std::vector<uint64_t> keys_;
    std::vector<uint32_t> ages_;
    std::vector<uint8_t> data_;
    std::mutex shards_[kShards];
    std::atomic<uint32_t> tick_{1};
    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> misses_{0};
};

// ============================================================================
// 4. Opt-in Conservative SwiGLU Gate-Sparsity Pruning (*_CPU_GATE_CUT)
// Computes silu(gate[i]) in-place (with optional clamp) and its RMS bar = cut * rms.
// When cut <= 0.0f (default), 0 rows are pruned (100% lossless).
// When cut > 0.0f (e.g., 0.05..0.30), rows with |silu(gate[i])| < bar are zeroed
// and omitted from `active_rows` so the caller can skip computing `up` on them!
// ============================================================================
inline float silu_gate_and_prune(float* gate, int n, float limit, float cut_ratio,
                                 int* active_rows, int& n_active) noexcept {
    double sum_sq = 0.0;
    for (int i = 0; i < n; ++i) {
        float g = gate[i];
        if (limit > 0.0f && g > limit) g = limit;
        const float s = g / (1.0f + std::exp(-g));
        gate[i] = s;
        sum_sq += (double) s * (double) s;
    }
    if (cut_ratio <= 0.0f || n <= 0) {
        if (active_rows) {
            for (int i = 0; i < n; ++i) active_rows[i] = i;
        }
        n_active = n;
        return 0.0f;
    }
    const float rms = (float) std::sqrt(sum_sq / (double) n);
    const float bar = cut_ratio * rms;
    int kept = 0;
    for (int i = 0; i < n; ++i) {
        if (std::fabs(gate[i]) >= bar) {
            if (active_rows) active_rows[kept] = i;
            ++kept;
        } else {
            gate[i] = 0.0f;
        }
    }
    n_active = kept;
    return bar;
}

inline bool block_below_gate_cut(const float* h, int n, float abs_bar) noexcept {
    if (abs_bar <= 0.0f) return false;
    float mx = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float a = std::fabs(h[i]);
        if (a > mx) mx = a;
    }
    return mx < abs_bar;
}

// ============================================================================
// 5. Bandwidth-Saturation CPU Thread Count Auto-Benchmark (LocalMaxxer hands())
// Measures actual quantized dot-product streaming bandwidth across candidate
// thread counts on a ~32 MiB synthetic buffer and picks the smallest thread
// count within 5% of peak throughput (avoids hyperthread / QPI thrashing).
// ============================================================================
struct AutoBenchThreadsResult {
    int best_threads = 1;
    double best_gbps = 0.0;
    double peak_gbps = 0.0;
    operator int() const noexcept { return best_threads; }
};

inline AutoBenchThreadsResult auto_bench_cpu_threads(int max_threads = 0, size_t sweep_mb = 32) {
    const int hw = std::max(1, (int) std::thread::hardware_concurrency());
    const int cap = max_threads > 0 ? std::min(max_threads, hw) : hw;
    if (cap <= 2) return {cap, 0.0, 0.0};

    std::vector<int> cands;
    auto add = [&](int t) {
        t = std::max(2, std::min(cap, t));
        if (std::find(cands.begin(), cands.end(), t) == cands.end()) cands.push_back(t);
    };
    add(cap / 4);
    add(cap / 2);
    add((cap * 3) / 4);
    add(cap - 2);
    add(cap);
    std::sort(cands.begin(), cands.end());

    const size_t bytes = std::max<size_t>(4, sweep_mb) * (1ull << 20);
    std::vector<int8_t> buf(bytes);
    uint64_t seed = 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < bytes; i += 8) {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        std::memcpy(buf.data() + i, &seed, std::min<size_t>(8, bytes - i));
    }
    alignas(64) int8_t x[256];
    for (int i = 0; i < 256; ++i) x[i] = (int8_t) ((i % 127) - 63);

    int best_t = cands.front();
    double best_ms = 1e30;
    double best_gbps = 0.0;
    double peak_gbps = 0.0;
    constexpr double kWorth = 0.95;

    for (int nt : cands) {
        double min_ms = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            std::atomic<int64_t> sink{0};
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<std::thread> th;
            th.reserve((size_t) nt);
            const size_t n_blk = bytes / 256;
            const size_t per = (n_blk + (size_t) nt - 1) / (size_t) nt;
            for (int w = 0; w < nt; ++w) {
                const size_t b0 = (size_t) w * per;
                const size_t b1 = std::min(n_blk, b0 + per);
                th.emplace_back([&, b0, b1] {
                    int64_t acc = 0;
                    for (size_t b = b0; b < b1; ++b) {
                        const int8_t* p = buf.data() + b * 256;
                        int32_t s = 0;
                        for (int j = 0; j < 256; j += 4) {
                            s += (int32_t) p[j] * x[j] + (int32_t) p[j + 1] * x[j + 1] +
                                 (int32_t) p[j + 2] * x[j + 2] + (int32_t) p[j + 3] * x[j + 3];
                        }
                        acc += s;
                    }
                    sink.fetch_add(acc, std::memory_order_relaxed);
                });
            }
            for (auto& t : th) t.join();
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0).count();
            if (ms < min_ms) min_ms = ms;
            (void) sink.load(std::memory_order_relaxed);
        }
        const double gbps = (min_ms > 1e-6) ? ((double) bytes / 1e6 / min_ms) : 0.0;
        if (gbps > peak_gbps) peak_gbps = gbps;
        if (min_ms < best_ms * kWorth) {
            best_ms = min_ms;
            best_t = nt;
            best_gbps = gbps;
        }
    }
    return {best_t, best_gbps, peak_gbps};
}

// ============================================================================
// 6. AVX-2 vpshufb LUT Repacked Ternary / IQ1_S GEMV (LocalMaxxer lut.rs MIT port)
// Repacks 64 rows x cols of ternary {-1, 0, +1} 2-bit packed weights + per-32
// scale codes + FP16 super-block scales into cache-contiguous 64-row tiles.
// At runtime, builds a 16-entry LUT for every pair of int8-quantized activations
// and computes 64 output rows in parallel via _mm256_shuffle_epi8 (vpshufb).
// ============================================================================
struct alignas(32) LutQuad {
    uint8_t v[32];
};

struct LutActTable {
    static constexpr float kTop = 31.0f;
    static constexpr int kMid = 62;
    std::vector<LutQuad> t;   // [ng * 8]: 16 pairs per 32-element group, 16B each (2 pairs per 32B quad)
    std::vector<float> xs;    // [ng]: group scale (max_abs / 31.0 / 8.0)
    std::vector<int16_t> sum; // [ng]: sum of quantized int8 codes in group
};

// Build 16-entry pair lookup table for 2-bit ternary codes {0->-1, 1->0, 2->+1, 3->+1}
inline void build_pair_lut_scalar(int8_t a, int8_t b, uint8_t out[16]) noexcept {
    static constexpr int8_t kPA[16] = {-1, 0, 1, 1, -1, 0, 1, 1, -1, 0, 1, 1, -1, 0, 1, 1};
    static constexpr int8_t kPB[16] = {-1, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    for (int i = 0; i < 16; ++i) {
        out[i] = (uint8_t) ((int) a * kPA[i] + (int) b * kPB[i] + LutActTable::kMid);
    }
}

inline LutActTable build_lut_act_table(const float* x, size_t n) {
    const size_t ng = n / 32;
    LutActTable tbl;
    tbl.t.resize(ng * 8);
    tbl.xs.resize(ng);
    tbl.sum.resize(ng);
    for (size_t g = 0; g < ng; ++g) {
        const float* v = x + g * 32;
        float mx = 0.0f;
        for (int i = 0; i < 32; ++i) mx = std::max(mx, std::fabs(v[i]));
        if (mx < 1e-30f) mx = 1e-30f;
        tbl.xs[g] = mx / LutActTable::kTop;
        const float inv = LutActTable::kTop / mx;
        int8_t q[32];
        int32_t s = 0;
        for (int i = 0; i < 32; ++i) {
            int iv = (int) std::lrintf(v[i] * inv);
            iv = std::max(-31, std::min(31, iv));
            q[i] = (int8_t) iv;
            s += iv;
        }
        tbl.sum[g] = (int16_t) s;
        for (int p = 0; p < 8; ++p) {
            build_pair_lut_scalar(q[4 * p + 0], q[4 * p + 1], tbl.t[g * 8 + (size_t) p].v);
            build_pair_lut_scalar(q[4 * p + 2], q[4 * p + 3], tbl.t[g * 8 + (size_t) p].v + 16);
        }
    }
    return tbl;
}

// Wide 64-row ternary LUT tile layout per 256-column superblock:
//   - 8 groups x 8 pair-steps x 64 bytes (2 x 32B vectors: lo nibbles = rows 0..31, hi nibbles = rows 32..63)
//   - 64 floats (row superblock scale)
// Total per 256-col superblock: 8 * 8 * 64 + 64 * 4 = 4096 + 256 = 4352 bytes (exact 64-row alignment!).
inline constexpr size_t kLutWideSbBytes = 8 * 8 * 64 + 64 * 4;

// Pack 64 rows x cols of signed ternary weights w[r * cols + c] in {-1, 0, +1} with per-superblock scale d[r * nsb + sb]
inline void lut_pack_wide_64(const int8_t* w64, const float* d64, size_t cols, uint8_t* dst) noexcept {
    const size_t nsb = cols / 256;
    auto enc = [](int8_t v) -> uint8_t { return v < 0 ? 0u : (v == 0 ? 1u : 2u); };
    for (size_t sb = 0; sb < nsb; ++sb) {
        uint8_t* o = dst + sb * kLutWideSbBytes;
        for (size_t g = 0; g < 8; ++g) {
            for (size_t p = 0; p < 8; ++p) {
                uint8_t* q0 = o + (g * 8 + p) * 64;
                uint8_t* q1 = q0 + 32;
                const size_t c0 = sb * 256 + g * 32 + p * 4;
                for (size_t r = 0; r < 32; ++r) {
                    const uint8_t lo0 = enc(w64[r * cols + c0 + 0]) | (uint8_t) (enc(w64[r * cols + c0 + 1]) << 2);
                    const uint8_t hi0 = enc(w64[(r + 32) * cols + c0 + 0]) | (uint8_t) (enc(w64[(r + 32) * cols + c0 + 1]) << 2);
                    q0[r] = lo0 | (uint8_t) (hi0 << 4);
                    const uint8_t lo1 = enc(w64[r * cols + c0 + 2]) | (uint8_t) (enc(w64[r * cols + c0 + 3]) << 2);
                    const uint8_t hi1 = enc(w64[(r + 32) * cols + c0 + 2]) | (uint8_t) (enc(w64[(r + 32) * cols + c0 + 3]) << 2);
                    q1[r] = lo1 | (uint8_t) (hi1 << 4);
                }
            }
        }
        float* ds = (float*) (o + 4096);
        for (size_t r = 0; r < 64; ++r) ds[r] = d64[r * nsb + sb];
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
inline void lut_accum_even_odd_avx2(__m256i ev, __m256i od, __m256i bias, __m256 xs, float* dst) noexcept {
    ev = _mm256_sub_epi16(ev, bias);
    od = _mm256_sub_epi16(od, bias);
    const __m256i ilo = _mm256_unpacklo_epi16(ev, od); // lane0: r0..7, lane1: r16..23
    const __m256i ihi = _mm256_unpackhi_epi16(ev, od); // lane0: r8..15, lane1: r24..31
    const __m128i r0_7   = _mm256_castsi256_si128(ilo);
    const __m128i r8_15  = _mm256_castsi256_si128(ihi);
    const __m128i r16_23 = _mm256_extracti128_si256(ilo, 1);
    const __m128i r24_31 = _mm256_extracti128_si256(ihi, 1);
    _mm256_storeu_ps(dst + 0,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(r0_7)),   xs, _mm256_loadu_ps(dst + 0)));
    _mm256_storeu_ps(dst + 8,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(r8_15)),  xs, _mm256_loadu_ps(dst + 8)));
    _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(r16_23)), xs, _mm256_loadu_ps(dst + 16)));
    _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(r24_31)), xs, _mm256_loadu_ps(dst + 24)));
}

__attribute__((target("avx2,fma")))
inline void lut_gemv_wide_64_avx2(const uint8_t* packed, const LutActTable& x, float out[64]) noexcept {
    const size_t num_sb = x.xs.size() / 8;
    const __m256i nib = _mm256_set1_epi8(15);
    const __m256i low = _mm256_set1_epi16(255);
    const __m256i bias = _mm256_set1_epi16((int16_t) (16 * LutActTable::kMid));
    alignas(32) float acc[64] = {};
    for (size_t sb = 0; sb < num_sb; ++sb) {
        const uint8_t* b = packed + sb * kLutWideSbBytes;
        alignas(32) float part[64] = {};
        for (size_t g = 0; g < 8; ++g) {
            const size_t gi = sb * 8 + g;
            const uint8_t* q = b + g * 512;
            _mm_prefetch((const char*) (q + 1024), _MM_HINT_T0);
            _mm_prefetch((const char*) (q + 1088), _MM_HINT_T0);
            _mm_prefetch((const char*) (q + 1152), _MM_HINT_T0);
            _mm_prefetch((const char*) (q + 1216), _MM_HINT_T0);
            const __m256i* t = (const __m256i*) (x.t.data() + gi * 8);
            __m256i s0 = _mm256_setzero_si256();
            __m256i s1 = _mm256_setzero_si256();
            __m256i s2 = _mm256_setzero_si256();
            __m256i s3 = _mm256_setzero_si256();
            for (int p = 0; p < 8; ++p) {
                const __m256i tt = _mm256_load_si256(t + p);
                const __m256i t0 = _mm256_permute2x128_si256(tt, tt, 0x00);
                const __m256i t1 = _mm256_permute2x128_si256(tt, tt, 0x11);
                const __m256i v0 = _mm256_loadu_si256((const __m256i*) (q + p * 64));
                const __m256i v1 = _mm256_loadu_si256((const __m256i*) (q + p * 64 + 32));
                const __m256i lo = _mm256_add_epi8(
                    _mm256_shuffle_epi8(t0, _mm256_and_si256(v0, nib)),
                    _mm256_shuffle_epi8(t1, _mm256_and_si256(v1, nib)));
                const __m256i hi = _mm256_add_epi8(
                    _mm256_shuffle_epi8(t0, _mm256_and_si256(_mm256_srli_epi16(v0, 4), nib)),
                    _mm256_shuffle_epi8(t1, _mm256_and_si256(_mm256_srli_epi16(v1, 4), nib)));
                s0 = _mm256_add_epi16(s0, _mm256_and_si256(lo, low));
                s1 = _mm256_add_epi16(s1, _mm256_srli_epi16(lo, 8));
                s2 = _mm256_add_epi16(s2, _mm256_and_si256(hi, low));
                s3 = _mm256_add_epi16(s3, _mm256_srli_epi16(hi, 8));
            }
            const __m256 xs = _mm256_set1_ps(x.xs[gi]);
            lut_accum_even_odd_avx2(s0, s1, bias, xs, part);
            lut_accum_even_odd_avx2(s2, s3, bias, xs, part + 32);
        }
        const float* ds = (const float*) (b + 4096);
        for (int i = 0; i < 64; i += 8) {
            _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(_mm256_loadu_ps(ds + i), _mm256_loadu_ps(part + i), _mm256_loadu_ps(acc + i)));
        }
    }
    std::memcpy(out, acc, sizeof(acc));
}
#endif

inline void lut_gemv_wide_64(const uint8_t* packed, const LutActTable& x, float out[64]) noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx2_fma_f16c()) {
        lut_gemv_wide_64_avx2(packed, x, out);
        return;
    }
#endif
    const size_t num_sb = x.xs.size() / 8;
    std::memset(out, 0, sizeof(float) * 64);
    for (size_t sb = 0; sb < num_sb; ++sb) {
        const uint8_t* b = packed + sb * kLutWideSbBytes;
        float part[64] = {};
        for (size_t g = 0; g < 8; ++g) {
            const size_t gi = sb * 8 + g;
            const uint8_t* q = b + g * 512;
            int32_t s[64] = {};
            for (int p = 0; p < 8; ++p) {
                const uint8_t* t0 = x.t[gi * 8 + (size_t) p].v;
                const uint8_t* t1 = t0 + 16;
                for (int r = 0; r < 32; ++r) {
                    const uint8_t v0 = q[p * 64 + r];
                    const uint8_t v1 = q[p * 64 + 32 + r];
                    s[r] += (int32_t) t0[v0 & 15u] + (int32_t) t1[v1 & 15u] - 2 * LutActTable::kMid;
                    s[r + 32] += (int32_t) t0[v0 >> 4] + (int32_t) t1[v1 >> 4] - 2 * LutActTable::kMid;
                }
            }
            for (int r = 0; r < 64; ++r) part[r] += (float) s[r] * x.xs[gi];
        }
        const float* ds = (const float*) (b + 4096);
        for (int r = 0; r < 64; ++r) out[r] += ds[r] * part[r];
    }
}

// ============================================================================
// 7. Branchless AVX-2 IQ2_XXS Multi-Token N=1..4 Dot (LocalMaxxer kernels.rs MIT port)
// Evaluates N tokens (1..4) in a single pass over an IQ2_XXS weight row (66B / 256w),
// decoding odd-parity 7-bit sign masks branchlessly via vpshufb + vpsignb.
// ============================================================================
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
template <int N>
__attribute__((target("avx2,fma,f16c")))
inline void iq2xxs_dot_masked_n_avx2(const uint8_t* row, size_t n_sb, const uint64_t* grid256,
                                     const int8_t* const xq[N], const float* const xd[N],
                                     float out[N]) noexcept {
    static constexpr int kPlace[8] = {0, 1, 4, 5, 2, 3, 6, 7};
    __m256 acc[N];
    for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
    const __m256i odd = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
    const __m256i nib = _mm256_set1_epi8(15);
    const __m256i spread = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bits = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);
    const __m256i one = _mm256_set1_epi8(1);
    alignas(32) int32_t m[8];

    for (size_t sb = 0; sb < n_sb; ++sb) {
        const uint8_t* b = row + sb * 66;
        _mm_prefetch((const char*) (b + 512), _MM_HINT_T0);
        uint16_t dh;
        std::memcpy(&dh, b, 2);
        const float d = 0.125f * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) dh)));

        const __m256i s = _mm256_castps_si256(_mm256_shuffle_ps(
            _mm256_loadu_ps((const float*) (b + 2)), _mm256_loadu_ps((const float*) (b + 34)), 0xDD));
        const __m256i a = _mm256_or_si256(_mm256_and_si256(s, _mm256_set1_epi32(0x7F)),
                                          _mm256_and_si256(_mm256_slli_epi32(s, 1), _mm256_set1_epi32(0x7F00)));
        const __m256i c = _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(s, 2), _mm256_set1_epi32(0x7F0000)),
                                          _mm256_and_si256(_mm256_slli_epi32(s, 3), _mm256_set1_epi32(0x7F000000)));
        const __m256i x = _mm256_or_si256(a, c);
        const __m256i par = _mm256_xor_si256(
            _mm256_shuffle_epi8(odd, _mm256_and_si256(x, nib)),
            _mm256_shuffle_epi8(odd, _mm256_and_si256(_mm256_srli_epi16(x, 4), nib)));
        _mm256_storeu_si256((__m256i*) m, _mm256_or_si256(x, par));

        __m256i sumi[N];
        for (int t = 0; t < N; ++t) sumi[t] = _mm256_setzero_si256();
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* q = b + 2 + 8 * ib;
            const __m128d lo = _mm_loadh_pd(_mm_load_sd((const double*) (grid256 + q[0])),
                                            (const double*) (grid256 + q[1]));
            const __m128d hi = _mm_loadh_pd(_mm_load_sd((const double*) (grid256 + q[2])),
                                            (const double*) (grid256 + q[3]));
            const __m256i w = _mm256_castpd_si256(_mm256_insertf128_pd(_mm256_castpd128_pd256(lo), hi, 1));
            const __m256i kv = _mm256_set1_epi16((int16_t) (2 * (q[7] >> 4) + 1));
            const __m256i sm = _mm256_shuffle_epi8(_mm256_set1_epi32(m[kPlace[ib]]), spread);
            const __m256i sg = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sm, bits), bits), one);
            for (int t = 0; t < N; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i*) (xq[t] + sb * 256 + 32 * ib));
                const __m256i p16 = _mm256_maddubs_epi16(w, _mm256_sign_epi8(xv, sg));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(p16, kv));
            }
        }
        for (int t = 0; t < N; ++t) {
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * xd[t][sb]), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < N; ++t) {
        const __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
        const __m128 h2 = _mm_add_ps(h, _mm_movehl_ps(h, h));
        out[t] = _mm_cvtss_f32(_mm_add_ss(h2, _mm_shuffle_ps(h2, h2, 1)));
    }
}

// Direct zero-copy overload for ggml block_q8_K arrays (reads y[t][sb].qs and y[t][sb].d directly).
template <int N, typename Q8KBlock>
__attribute__((target("avx2,fma,f16c")))
inline void iq2xxs_dot_masked_q8k_n_avx2(const uint8_t* row, size_t n_sb, const uint64_t* grid256,
                                         const Q8KBlock* const y[N], float out[N]) noexcept {
    static constexpr int kPlace[8] = {0, 1, 4, 5, 2, 3, 6, 7};
    __m256 acc[N];
    for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
    const __m256i odd = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
    const __m256i nib = _mm256_set1_epi8(15);
    const __m256i spread = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bits = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);
    const __m256i one = _mm256_set1_epi8(1);
    alignas(32) int32_t m[8];

    for (size_t sb = 0; sb < n_sb; ++sb) {
        const uint8_t* b = row + sb * 66;
        _mm_prefetch((const char*) (b + 512), _MM_HINT_T0);
        uint16_t dh;
        std::memcpy(&dh, b, 2);
        const float d = 0.125f * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) dh)));

        const __m256i s = _mm256_castps_si256(_mm256_shuffle_ps(
            _mm256_loadu_ps((const float*) (b + 2)), _mm256_loadu_ps((const float*) (b + 34)), 0xDD));
        const __m256i a = _mm256_or_si256(_mm256_and_si256(s, _mm256_set1_epi32(0x7F)),
                                          _mm256_and_si256(_mm256_slli_epi32(s, 1), _mm256_set1_epi32(0x7F00)));
        const __m256i c = _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(s, 2), _mm256_set1_epi32(0x7F0000)),
                                          _mm256_and_si256(_mm256_slli_epi32(s, 3), _mm256_set1_epi32(0x7F000000)));
        const __m256i x = _mm256_or_si256(a, c);
        const __m256i par = _mm256_xor_si256(
            _mm256_shuffle_epi8(odd, _mm256_and_si256(x, nib)),
            _mm256_shuffle_epi8(odd, _mm256_and_si256(_mm256_srli_epi16(x, 4), nib)));
        _mm256_storeu_si256((__m256i*) m, _mm256_or_si256(x, par));

        __m256i sumi[N];
        for (int t = 0; t < N; ++t) sumi[t] = _mm256_setzero_si256();
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* q = b + 2 + 8 * ib;
            const __m128d lo = _mm_loadh_pd(_mm_load_sd((const double*) (grid256 + q[0])),
                                            (const double*) (grid256 + q[1]));
            const __m128d hi = _mm_loadh_pd(_mm_load_sd((const double*) (grid256 + q[2])),
                                            (const double*) (grid256 + q[3]));
            const __m256i w = _mm256_castpd_si256(_mm256_insertf128_pd(_mm256_castpd128_pd256(lo), hi, 1));
            const __m256i kv = _mm256_set1_epi16((int16_t) (2 * (q[7] >> 4) + 1));
            const __m256i sm = _mm256_shuffle_epi8(_mm256_set1_epi32(m[kPlace[ib]]), spread);
            const __m256i sg = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sm, bits), bits), one);
            for (int t = 0; t < N; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i*) (y[t][sb].qs + 32 * ib));
                const __m256i p16 = _mm256_maddubs_epi16(w, _mm256_sign_epi8(xv, sg));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(p16, kv));
            }
        }
        for (int t = 0; t < N; ++t) {
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * y[t][sb].d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < N; ++t) {
        const __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
        const __m128 h2 = _mm_add_ps(h, _mm_movehl_ps(h, h));
        out[t] = _mm_cvtss_f32(_mm_add_ss(h2, _mm_shuffle_ps(h2, h2, 1)));
    }
}
#endif

// ============================================================================
// 8. AVX-2 vpshufb 64-Row WIDE LUT Repacker & GEMV for GGUF IQ1_S
// Repacks 64 rows x cols of block_iq1_s (50B/256w) into cache-contiguous 64-row
// vpshufb tiles: 4096B ternary nibbles + 512B ls[8][64] + 512B sl[8][64] + 256B d[64]
// = 5376B per 256-col superblock. Zero iq1s_grid[2048] table lookups at decode!
// ============================================================================
inline constexpr size_t kIq1sLutSbBytes = 4096 + 512 + 512 + 256;

struct Iq1sLutAct {
    LutActTable lut;          // [nb * 8] groups of 32-elem LUT quads (xs already multiplied by q8k.d)
    std::vector<float> db;    // [nb * 8]: 0.125f * q8k.d * (bsums[2g] + bsums[2g+1])
};

template <typename Q8KBlock>
inline Iq1sLutAct build_iq1s_lut_act_from_q8k(const Q8KBlock* y, size_t n_sb) {
    Iq1sLutAct act;
    const size_t ng = n_sb * 8;
    act.lut.t.resize(ng * 8);
    act.lut.xs.resize(ng);
    act.lut.sum.resize(ng);
    act.db.resize(ng);
    for (size_t sb = 0; sb < n_sb; ++sb) {
        const float yd = y[sb].d;
        for (size_t g = 0; g < 8; ++g) {
            const size_t gi = sb * 8 + g;
            const int8_t* qs = y[sb].qs + g * 32;
            int mx = 0;
            for (int i = 0; i < 32; ++i) {
                int a = qs[i] < 0 ? -(int) qs[i] : (int) qs[i];
                if (a > mx) mx = a;
            }
            const float fmx = mx > 0 ? (float) mx : 1.0f;
            act.lut.xs[gi] = yd * (fmx / LutActTable::kTop);
            const float inv = LutActTable::kTop / fmx;
            int8_t q[32];
            int32_t s = 0;
            for (int i = 0; i < 32; ++i) {
                int iv = (int) std::lrintf((float) qs[i] * inv);
                iv = std::max(-31, std::min(31, iv));
                q[i] = (int8_t) iv;
                s += iv;
            }
            act.lut.sum[gi] = (int16_t) s;
            const int32_t bsum_g = (int32_t) y[sb].bsums[2 * g] + (int32_t) y[sb].bsums[2 * g + 1];
            act.db[gi] = 0.125f * yd * (float) bsum_g;
            for (int p = 0; p < 8; ++p) {
                build_pair_lut_scalar(q[4 * p + 0], q[4 * p + 1], act.lut.t[gi * 8 + (size_t) p].v);
                build_pair_lut_scalar(q[4 * p + 2], q[4 * p + 3], act.lut.t[gi * 8 + (size_t) p].v + 16);
            }
        }
    }
    return act;
}

// Pack 64 rows of raw GGUF IQ1_S blocks (row stride `rb`, `n_sb` superblocks of 50B each) into WIDE64 LUT layout.
inline void iq1s_pack_wide_64(const uint8_t* w_base, size_t rb, size_t n_sb,
                              const uint64_t* iq1s_grid2048, uint8_t* dst) noexcept {
    auto enc = [](int8_t v) -> uint8_t { return v < 0 ? 0u : (v == 0 ? 1u : 2u); };
    int8_t tmp_w[64][32];
    for (size_t sb = 0; sb < n_sb; ++sb) {
        uint8_t* o = dst + sb * kIq1sLutSbBytes;
        uint8_t* ls_out = o + 4096;
        int8_t* sl_out = (int8_t*) (o + 4096 + 512);
        float* d_out = (float*) (o + 4096 + 512 + 512);

        for (size_t r = 0; r < 64; ++r) {
            const uint8_t* blk = w_base + r * rb + sb * 50;
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            d_out[r] = f16_to_f32_scalar(dh);
        }
        for (size_t g = 0; g < 8; ++g) {
            for (size_t r = 0; r < 64; ++r) {
                const uint8_t* blk = w_base + r * rb + sb * 50;
                const uint8_t* qs = blk + 2;
                uint16_t qhg;
                std::memcpy(&qhg, blk + 34 + g * 2, 2);
                const uint8_t ls = (uint8_t) (2 * ((qhg >> 12) & 7u) + 1u);
                const int8_t sl = (qhg & 0x8000u) ? (int8_t) (-(int) ls) : (int8_t) ls;
                ls_out[g * 64 + r] = ls;
                sl_out[g * 64 + r] = sl;
                for (int sub = 0; sub < 4; ++sub) {
                    const uint16_t idx = (uint16_t) (qs[4 * g + sub] | (((qhg >> (3 * sub)) & 7u) << 8));
                    const uint64_t gw = iq1s_grid2048[idx];
                    for (int j = 0; j < 8; ++j) {
                        tmp_w[r][sub * 8 + j] = (int8_t) ((gw >> (8 * j)) & 0xFFu);
                    }
                }
            }
            for (size_t p = 0; p < 8; ++p) {
                uint8_t* q0 = o + (g * 8 + p) * 64;
                uint8_t* q1 = q0 + 32;
                for (size_t r = 0; r < 32; ++r) {
                    const uint8_t lo0 = enc(tmp_w[r][p * 4 + 0]) | (uint8_t) (enc(tmp_w[r][p * 4 + 1]) << 2);
                    const uint8_t hi0 = enc(tmp_w[r + 32][p * 4 + 0]) | (uint8_t) (enc(tmp_w[r + 32][p * 4 + 1]) << 2);
                    q0[r] = lo0 | (uint8_t) (hi0 << 4);
                    const uint8_t lo1 = enc(tmp_w[r][p * 4 + 2]) | (uint8_t) (enc(tmp_w[r][p * 4 + 3]) << 2);
                    const uint8_t hi1 = enc(tmp_w[r + 32][p * 4 + 2]) | (uint8_t) (enc(tmp_w[r + 32][p * 4 + 3]) << 2);
                    q1[r] = lo1 | (uint8_t) (hi1 << 4);
                }
            }
        }
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
inline void iq1s_accum_group_avx2(__m256i ev, __m256i od, __m256i bias, __m256 xs, __m256 db,
                                  const uint8_t* ls32, const int8_t* sl32, float* dst) noexcept {
    ev = _mm256_sub_epi16(ev, bias);
    od = _mm256_sub_epi16(od, bias);
    const __m256i ilo = _mm256_unpacklo_epi16(ev, od);
    const __m256i ihi = _mm256_unpackhi_epi16(ev, od);
    const __m128i r[4] = {
        _mm256_castsi256_si128(ilo),
        _mm256_castsi256_si128(ihi),
        _mm256_extracti128_si256(ilo, 1),
        _mm256_extracti128_si256(ihi, 1)
    };
    for (int k = 0; k < 4; ++k) {
        const __m256i v32 = _mm256_cvtepi16_epi32(r[k]);
        const __m256i ls = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (ls32 + k * 8)));
        const __m256i sl = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*) (sl32 + k * 8)));
        const __m256 prod = _mm256_cvtepi32_ps(_mm256_mullo_epi32(v32, ls));
        const __m256 term = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sl), db, _mm256_mul_ps(prod, xs));
        _mm256_storeu_ps(dst + k * 8, _mm256_add_ps(_mm256_loadu_ps(dst + k * 8), term));
    }
}

__attribute__((target("avx2,fma")))
inline void iq1s_gemv_wide_64_avx2(const uint8_t* packed, const Iq1sLutAct& x, float out[64]) noexcept {
    const size_t num_sb = x.lut.xs.size() / 8;
    const __m256i nib = _mm256_set1_epi8(15);
    const __m256i low = _mm256_set1_epi16(255);
    const __m256i bias = _mm256_set1_epi16((int16_t) (16 * LutActTable::kMid));
    alignas(32) float acc[64] = {};
    for (size_t sb = 0; sb < num_sb; ++sb) {
        const uint8_t* b = packed + sb * kIq1sLutSbBytes;
        const uint8_t* ls_base = b + 4096;
        const int8_t* sl_base = (const int8_t*) (b + 4096 + 512);
        alignas(32) float part[64] = {};
        for (size_t g = 0; g < 8; ++g) {
            const size_t gi = sb * 8 + g;
            const uint8_t* q = b + g * 512;
            _mm_prefetch((const char*) (q + 1024), _MM_HINT_T0);
            _mm_prefetch((const char*) (q + 1088), _MM_HINT_T0);
            const __m256i* t = (const __m256i*) (x.lut.t.data() + gi * 8);
            __m256i s0 = _mm256_setzero_si256();
            __m256i s1 = _mm256_setzero_si256();
            __m256i s2 = _mm256_setzero_si256();
            __m256i s3 = _mm256_setzero_si256();
            for (int p = 0; p < 8; ++p) {
                const __m256i tt = _mm256_load_si256(t + p);
                const __m256i t0 = _mm256_permute2x128_si256(tt, tt, 0x00);
                const __m256i t1 = _mm256_permute2x128_si256(tt, tt, 0x11);
                const __m256i v0 = _mm256_loadu_si256((const __m256i*) (q + p * 64));
                const __m256i v1 = _mm256_loadu_si256((const __m256i*) (q + p * 64 + 32));
                const __m256i lo = _mm256_add_epi8(
                    _mm256_shuffle_epi8(t0, _mm256_and_si256(v0, nib)),
                    _mm256_shuffle_epi8(t1, _mm256_and_si256(v1, nib)));
                const __m256i hi = _mm256_add_epi8(
                    _mm256_shuffle_epi8(t0, _mm256_and_si256(_mm256_srli_epi16(v0, 4), nib)),
                    _mm256_shuffle_epi8(t1, _mm256_and_si256(_mm256_srli_epi16(v1, 4), nib)));
                s0 = _mm256_add_epi16(s0, _mm256_and_si256(lo, low));
                s1 = _mm256_add_epi16(s1, _mm256_srli_epi16(lo, 8));
                s2 = _mm256_add_epi16(s2, _mm256_and_si256(hi, low));
                s3 = _mm256_add_epi16(s3, _mm256_srli_epi16(hi, 8));
            }
            const __m256 xs = _mm256_set1_ps(x.lut.xs[gi]);
            const __m256 db = _mm256_set1_ps(x.db[gi]);
            iq1s_accum_group_avx2(s0, s1, bias, xs, db, ls_base + g * 64, sl_base + g * 64, part);
            iq1s_accum_group_avx2(s2, s3, bias, xs, db, ls_base + g * 64 + 32, sl_base + g * 64 + 32, part + 32);
        }
        const float* ds = (const float*) (b + 4096 + 512 + 512);
        for (int i = 0; i < 64; i += 8) {
            _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(_mm256_loadu_ps(ds + i), _mm256_loadu_ps(part + i), _mm256_loadu_ps(acc + i)));
        }
    }
    std::memcpy(out, acc, sizeof(acc));
}
#endif

inline void iq1s_gemv_wide_64(const uint8_t* packed, const Iq1sLutAct& x, float out[64]) noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx2_fma_f16c()) {
        iq1s_gemv_wide_64_avx2(packed, x, out);
        return;
    }
#endif
    const size_t num_sb = x.lut.xs.size() / 8;
    std::memset(out, 0, sizeof(float) * 64);
    for (size_t sb = 0; sb < num_sb; ++sb) {
        const uint8_t* b = packed + sb * kIq1sLutSbBytes;
        const uint8_t* ls_base = b + 4096;
        const int8_t* sl_base = (const int8_t*) (b + 4096 + 512);
        float part[64] = {};
        for (size_t g = 0; g < 8; ++g) {
            const size_t gi = sb * 8 + g;
            const uint8_t* q = b + g * 512;
            int32_t s[64] = {};
            for (int p = 0; p < 8; ++p) {
                const uint8_t* t0 = x.lut.t[gi * 8 + (size_t) p].v;
                const uint8_t* t1 = t0 + 16;
                for (int r = 0; r < 32; ++r) {
                    const uint8_t v0 = q[p * 64 + r];
                    const uint8_t v1 = q[p * 64 + 32 + r];
                    s[r] += (int32_t) t0[v0 & 15u] + (int32_t) t1[v1 & 15u] - 2 * LutActTable::kMid;
                    s[r + 32] += (int32_t) t0[v0 >> 4] + (int32_t) t1[v1 >> 4] - 2 * LutActTable::kMid;
                }
            }
            for (int r = 0; r < 64; ++r) {
                part[r] += (float) (s[r] * (int32_t) ls_base[g * 64 + r]) * x.lut.xs[gi] +
                           (float) sl_base[g * 64 + r] * x.db[gi];
            }
        }
        const float* ds = (const float*) (b + 4096 + 512 + 512);
        for (int r = 0; r < 64; ++r) out[r] += ds[r] * part[r];
    }
}

}  // namespace maya::opt
