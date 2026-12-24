// engine/src/nemochonk/nc_cpu_mxfp4.hpp - Runtime-dispatched AVX2+FMA / ARM64 NEON / scalar MXFP4 + K-quant + Strata S_K CPU expert engine.
#pragma once

#include "nc_gguf.hpp"
#include "strata/quant/sk_codecs.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::nemochonk {

enum class ExpertFmt : uint8_t {
    MXFP4 = 0, // Official OCP MXFP4 (E2M1 nibbles + UE8M0/32w scales)
    S4_K  = 1, // Strata S4_K (134 B / 256w, fwht64)
    S3_K  = 2, // Strata S3_K (102 B / 256w, fwht64)
    S2_K  = 3, // Strata S2_K (70  B / 256w, fwht64)
    KQUANT = 4, // Native GGUF K-quant / Q8_0 (see w1_qtype / w2_qtype)
    BF16  = 5, // Raw BF16 expert weights (MTP GGUF BF16 variant)
};

// 40-byte CPU activation Q8_1 block (32 signed int8 quants + float scale d + exact float sum s = d * sum(qs))
struct NcCpuActQ8_1 {
    float d;
    float s;
    int8_t qs[32];
};

// 160-byte (32B-aligned) de-interleaved Q8_1 block for 128 activations with shared scale d and total sum s.
// Stride-4 layout (T3_2_D): qs[k*32 + b] = q[4*b + k] for k in 0..3, b in 0..31.
// Stride-2 layout (U9_2_D): qs[0..31]=q[2*b], qs[32..63]=q[2*b+1],
//                           qs[64..95]=q[64+2*b], qs[96..127]=q[64+2*b+1].
struct alignas(32) NcCpuActDeint128 {
    int8_t qs[128];
    float d;
    float s;
    float pad[6];
};

inline constexpr int NC_CPU_MAX_GROUP_TOKS = 16;
// A grouped CPU expert job: ONE expert evaluated across `count` (1..16) tokens in one pass over weight bytes!
struct CpuExpertGroup {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    NcQuantType w1_qtype = NcQuantType::MXFP4_OCP;
    NcQuantType w2_qtype = NcQuantType::MXFP4_OCP;
    const uint8_t* w1_packed = nullptr;  // MXFP4 w1, K-quant w1, or S_K w1 bytes
    const uint8_t* w1_scale  = nullptr;  // MXFP4 w1 UE8M0 scales (null for K-quant / S_K)
    const uint8_t* w2_packed = nullptr;  // MXFP4 w2, K-quant w2, or S_K w2 bytes
    const uint8_t* w2_scale  = nullptr;  // MXFP4 w2 UE8M0 scales (null for K-quant / S_K)
    const float*   w1_row_scale = nullptr; // TernaryNet expert per-output-row F32 scale (w1), null otherwise
    const float*   w2_row_scale = nullptr; // TernaryNet expert per-output-row F32 scale (w2), null otherwise
    const float*   w2_hadamard_signs = nullptr; // Prism folded expert down_proj signs [I]
    int            w2_hadamard_block = 0;       // Prism folded expert down_proj block size, 0 = identity
    int count = 0;                       // 1..16 tokens hitting this expert
    int token_idx[NC_CPU_MAX_GROUP_TOKS] = {};
    float weight[NC_CPU_MAX_GROUP_TOKS]  = {};
};

// Backwards-compatible single-token task helper (used by unit tests)
struct CpuExpertTask {
    const uint8_t* w1_packed = nullptr;
    const uint8_t* w1_scale  = nullptr;
    const uint8_t* w2_packed = nullptr;
    const uint8_t* w2_scale  = nullptr;
    const float*   latent_in = nullptr;
    float          weight    = 1.0f;
    int            token_idx = 0;
};

// Active CPU ISA name ("avx2-fma", "neon", or "scalar")
const char* active_mxfp4_cpu_isa() noexcept;
bool nc_cpu_has_avx2() noexcept;

// Runtime-dispatched K-quant CPU activation quantizer & dot products (used by CpuMxfp4Pool & unit tests)
void nc_quant_f32_to_q8_1_cpu(const float* x, NcCpuActQ8_1* out, int K) noexcept;
// Q8_1 with a single quantization scale d shared across each 128-value group (4 consecutive 32-value
// blocks); each block keeps its own exact s = d * sum(qs). Required by pre-decoded T3_2_D/U9_2_D kernels.
void nc_quant_f32_to_q8_1_blk128_cpu(const float* x, NcCpuActQ8_1* out, int K) noexcept;
// Same shared-scale layout but stores the total dequantized activation sum only in block0.s (other blocks 0).
void nc_quant_f32_to_q8_1_blk128_total_cpu(const float* x, NcCpuActQ8_1* out, int K) noexcept;
float nc_kquant_dot_q8_1_cpu(NcQuantType qt, const uint8_t* row, const NcCpuActQ8_1* act, int K) noexcept;
void nc_kquant_row_multi_tok_cpu(NcQuantType qt, const uint8_t* row,
                                 const NcCpuActQ8_1* const* act_ptrs, int cnt, int K, float* out_m,
                                 bool total_bias = false) noexcept;

// Convert raw TernaryNet T3_2/U9_2 expert rows into the pre-decoded host format (T3_2_D/U9_2_D)
// with per-output-row F32 scales folded into the per-128-weight fp32 block scales.
void nc_ternary_convert_rows_cpu(NcQuantType raw_qt, const uint8_t* raw_rows, const float* row_scales,
                                 uint8_t* dst_rows, int nrows, int K) noexcept;

class CpuMxfp4Pool {
public:
    explicit CpuMxfp4Pool(int num_threads = 0, int numa_node = -1,
                          int numa_part_idx = 0, int numa_part_count = 1);
    ~CpuMxfp4Pool();

    CpuMxfp4Pool(const CpuMxfp4Pool&) = delete;
    CpuMxfp4Pool& operator=(const CpuMxfp4Pool&) = delete;

    int num_threads() const { return num_threads_; }
    int prefill_threads() const { return prefill_threads_; }
    int numa_node() const { return numa_node_; }

    // Fast grouped execution (1..8 tokens per expert read): supports MXFP4 + K-quants + S4_K + S3_K + S2_K!
    void run_groups(const CpuExpertGroup* groups, int n_groups,
                    const float* latent_in_all, float* out_accum, int n_tokens,
                    int latent_dim, int inter_dim, float clamp_scale);

    // Zero-syscall async dispatch on persistent coordinator thread
    void start_groups_async(const CpuExpertGroup* groups, int n_groups,
                            const float* latent_in_all, float* out_accum, int n_tokens,
                            int latent_dim, int inter_dim, float clamp_scale);
    void wait_groups_async();

    // Single-task convenience wrapper (unit tests)
    void run_tasks(const CpuExpertTask* tasks, int n_tasks,
                   float* out_accum, int n_tokens,
                   int latent_dim, int inter_dim, float clamp_scale);

private:
    void worker_loop(int tid);
    void async_loop();
    void run_single_range(int tid);

    int num_threads_ = 1;
    int prefill_threads_ = 1;
    int numa_node_ = -1;
    std::vector<int> numa_bind_cpus_;
    bool ht_awake_ = true;
    std::atomic<bool> ht_want_sleep_{false};
    std::atomic<int> ht_ready_{0};
    bool ht_sleeping_ = false;
    std::mutex ht_mu_;
    std::condition_variable ht_cv_;
    std::mutex idle_mu_;
    std::condition_variable idle_cv_;
    std::atomic<int> idle_sleepers_{0};
    void wake_idle();
    int spin_us_ = 2000;
    bool use_avx2_ = false;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> epoch_{0};
    struct alignas(64) WorkerSlot {
        std::atomic<uint64_t> done_epoch{0};
    };
    std::vector<WorkerSlot> worker_done_;

    const CpuExpertGroup* cur_groups_ = nullptr;
    int cur_n_groups_ = 0;
    const float* cur_latent_all_ = nullptr;
    float* cur_out_ = nullptr;
    int cur_n_tokens_ = 0;
    int cur_latent_dim_ = 768;
    int cur_inter_dim_ = 4096;
    float cur_clamp_ = 16.0f;

    // Pre-transformed activation caches
    bool has_sk_groups_ = false;
    bool has_kq_groups_ = false;
    bool has_bf16_groups_ = false;
    bool use_mxfp4_q8_ = false;
    bool cur_blk128_q8_ = false;
    bool cur_total_bias_q8_ = false;
    bool cur_all_kq_ = false;
    bool cur_all_mxfp4_ = false;
    bool cur_all_decoded_ = false;
    bool cur_direct_t1_decoded_ = false;
    int  cur_phase2_chunk_ = 0;
    int  cur_total_group_toks_ = 0;
    std::vector<strata::quant::sk::BlockQ8_1_G64> sk_x_q8_;
    std::vector<NcCpuActQ8_1> kq_x_q8_;
    std::vector<NcCpuActQ8_1> kq_inter_q8_;
    std::vector<NcCpuActDeint128> deint_t3_x_;
    std::vector<NcCpuActDeint128> deint_u9_x_;
    std::vector<NcCpuActDeint128> deint_inter_;
    std::vector<int> grp_inter_off_;
    std::vector<int> grp_tok_owner_;
    std::vector<float> inter_buf_;
    std::vector<float> tls_out_;
    std::vector<uint8_t> tls_touched_;
    std::atomic<int> phase_{-1};
    std::atomic<int> next_work_{0};
    int cur_active_ = 1;
    bool cur_direct_t1_ = false;

    // Persistent async coordinator thread for GPU/CPU overlap
    std::thread async_thread_;
    std::mutex async_mu_;
    std::condition_variable async_cv_;
    std::atomic<int> async_sleeping_{0};
    std::atomic<uint64_t> async_epoch_{0};
    std::atomic<bool> async_done_{true};
    const CpuExpertGroup* async_groups_ = nullptr;
    int async_n_groups_ = 0;
    const float* async_latent_all_ = nullptr;
    float* async_out_ = nullptr;
    int async_n_tokens_ = 0;
    int async_latent_dim_ = 768;
    int async_inter_dim_ = 4096;
    float async_clamp_ = 16.0f;
};

// Runtime-dispatched single-row MXFP4 dot product (AVX2+FMA -> ARM64 NEON -> scalar)
float mxfp4_dot_f32_avx2(const uint8_t* packed_row, const uint8_t* scale_row,
                         const float* x, int K) noexcept;
// Runtime-dispatched vectorized clamped ReLU^2 activation
void nc_clamped_relu2_vec(float* y, int n, float clamp_scale) noexcept;

// Internal AVX2+FMA hooks (compiled in nc_cpu_mxfp4_avx2.cpp, called only when nc_cpu_has_avx2())
#if defined(NC_HAVE_AVX2_TU)
float nc_mxfp4_dot_f32_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                 const float* x, int K) noexcept;
void nc_mxfp4_gemv_4rows_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                   const uint8_t* scale_base,  size_t scale_stride,
                                   const float* x, int K, float out4[4]) noexcept;
void nc_mxfp4_gemv_2rows_2tok_f32_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                            const uint8_t* scale_base,  size_t scale_stride,
                                            const float* x0, const float* x1, int K,
                                            float out0[2], float out1[2]) noexcept;
void nc_mxfp4_gemv_2rows_3tok_f32_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                            const uint8_t* scale_base,  size_t scale_stride,
                                            const float* x0, const float* x1, const float* x2, int K,
                                            float out0[2], float out1[2], float out2[2]) noexcept;
void nc_mxfp4_row_multi_tok_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                      const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept;
void nc_mxfp4_gemv_4rows_q8_1_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                        const uint8_t* scale_base,  size_t scale_stride,
                                        const NcCpuActQ8_1* act, int K, float out4[4]) noexcept;
void nc_mxfp4_row_multi_tok_q8_1_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                           const NcCpuActQ8_1* const* act_ptrs, int cnt, int K,
                                           float* out_m) noexcept;

void nc_quant_f32_to_q8_1_avx2_impl(const float* x, NcCpuActQ8_1* out, int K) noexcept;
void nc_quant_f32_to_q8_1_blk128_avx2_impl(const float* x, NcCpuActQ8_1* out, int K, bool total_bias) noexcept;
void nc_q4k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q6k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q5k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q3k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q8_0_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                     int cnt, int K, float* out_m) noexcept;
void nc_t3_2_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                     int cnt, int K, float* out_m) noexcept;
void nc_u9_2_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                     int cnt, int K, float* out_m) noexcept;
void nc_t3_2d_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                      int cnt, int K, float* out_m, bool total_bias) noexcept;
void nc_u9_2d_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                      int cnt, int K, float* out_m, bool total_bias) noexcept;
void nc_quant_f32_to_deint128_s4_avx2_impl(const float* x, NcCpuActDeint128* out, int K) noexcept;
void nc_quant_f32_to_deint128_s2_avx2_impl(const float* x, NcCpuActDeint128* out, int K) noexcept;
void nc_t3_2d_gemv_4rows_deint_avx2_impl(const uint8_t* base, size_t row_stride,
                                         const NcCpuActDeint128* act, int K, float out4[4]) noexcept;
void nc_u9_2d_gemv_4rows_deint_avx2_impl(const uint8_t* base, size_t row_stride,
                                         const NcCpuActDeint128* act, int K, float out4[4]) noexcept;
void nc_t3_2d_gemv_2rows_2tok_deint_avx2_impl(const uint8_t* base, size_t row_stride,
                                              const NcCpuActDeint128* act0, const NcCpuActDeint128* act1,
                                              int K, float out0[2], float out1[2]) noexcept;
void nc_u9_2d_gemv_2rows_2tok_deint_avx2_impl(const uint8_t* base, size_t row_stride,
                                              const NcCpuActDeint128* act0, const NcCpuActDeint128* act1,
                                              int K, float out0[2], float out1[2]) noexcept;
void nc_t3_2d_gemv_2rows_3tok_deint_avx2_impl(const uint8_t* base, size_t row_stride,
                                              const NcCpuActDeint128* act0, const NcCpuActDeint128* act1,
                                              const NcCpuActDeint128* act2,
                                              int K, float out0[2], float out1[2], float out2[2]) noexcept;
void nc_u9_2d_gemv_2rows_3tok_deint_avx2_impl(const uint8_t* base, size_t row_stride,
                                              const NcCpuActDeint128* act0, const NcCpuActDeint128* act1,
                                              const NcCpuActDeint128* act2,
                                              int K, float out0[2], float out1[2], float out2[2]) noexcept;
void nc_t3_2d_row_multi_tok_deint_avx2_impl(const uint8_t* row, const NcCpuActDeint128* const* act_ptrs,
                                            int cnt, int K, float* out_m) noexcept;
void nc_u9_2d_row_multi_tok_deint_avx2_impl(const uint8_t* row, const NcCpuActDeint128* const* act_ptrs,
                                            int cnt, int K, float* out_m) noexcept;
void nc_hadamard_transform_f32_inplace_avx2_impl(float* x, int K, int block, const float* signs) noexcept;
void nc_ternary_convert_rows_avx2_impl(NcQuantType raw_qt, const uint8_t* raw_rows, const float* row_scales,
                                       uint8_t* dst_rows, int nrows, int K) noexcept;
void nc_clamped_relu2_vec_avx2_impl(float* y, int n, float clamp_scale) noexcept;
#endif

}  // namespace strata::nemochonk
