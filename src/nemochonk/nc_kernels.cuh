// engine/src/nemochonk/nc_kernels.cuh - Native multi-SM (sm_75..sm_120) CUDA kernel interface for Mistral 5 NemoChonk.
#pragma once

#include "nc_gguf.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace maya::head2 { struct Head2DeviceMat; }

namespace strata::nemochonk {

// Runtime SM capability query (cached per device): true on sm_80+ (Ampere/Ada/Hopper/Blackwell), false on sm_75 (Turing)
bool nc_device_has_bf16_tc(int dev_id);
int  nc_device_sm_version(int dev_id);

// Decode Q8_1 activation image geometry (16-byte aligned: int8 q[K], float d[K/32], float s[K/32])
inline size_t nc_act_img_dsz(int K) noexcept {
    return ((((size_t)(K >> 5)) * 4u) + 15u) & ~size_t(15);
}
inline size_t nc_act_img_col_bytes(int K) noexcept {
    return (size_t)K + 2u * nc_act_img_dsz(K);
}

// ---- Wide Residual (3 FP32 streams) ----
void nc_embed_to_wide_streams(const __nv_bfloat16* emb_rows, float* streams,
                              int T, int H, int R, cudaStream_t stream);

void nc_wide_read_rmsnorm(const float* streams, const float* d_read_param,
                          const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                          int T, int H, int R, float eps, cudaStream_t stream,
                          bool prebaked = false, uint8_t* out_act_q8 = nullptr);

// Fused dual wide-residual read+RMSNorm (mixer + shortcut MoE reads of the same streams).
// Reads the 3 FP32 streams once, matching two nc_wide_read_rmsnorm calls.
void nc_wide_read2_rmsnorm(const float* streams,
                           const float* d_read_param, const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                           const float* d_read_param2, const __nv_bfloat16* norm_w2, __nv_bfloat16* out2,
                           int T, int H, int R, float eps, cudaStream_t stream,
                           bool prebaked = false);

void nc_wide_write(float* streams, const __nv_bfloat16* update,
                   const __nv_bfloat16* extra_update,
                   const float* d_write_param, const float* d_ret_param,
                   float max_forget, int T, int H, int R, cudaStream_t stream,
                   bool prebaked = false);

// Fused (update + optional extra_update) -> optional in-place refusal-direction ablation -> wide write.
void nc_wide_write_ablated(float* streams, const __nv_bfloat16* update,
                           const __nv_bfloat16* extra_update,
                           const float* d_write_param, const float* d_ret_param,
                           float max_forget, const float* ablate_dir, const uint8_t* ablate_flags,
                           float ablate_scale, int T, int H, int R, cudaStream_t stream,
                           bool prebaked = false);

// Fused wide write + read+RMSNorm (mixer write followed by FFN read of the new streams).
// Matches nc_wide_write(...) followed by nc_wide_read_rmsnorm(...), reading/writing streams once.
void nc_wide_write_read_rmsnorm(float* streams, const __nv_bfloat16* update,
                                const __nv_bfloat16* extra_update,
                                const float* d_write_param, const float* d_ret_param, float max_forget,
                                const float* d_read_param, const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                                int T, int H, int R, float eps, cudaStream_t stream,
                                bool prebaked = false);

// Fused refusal-direction ablation on `update` + wide write + next-sublayer read+RMSNorm in 1 pass.
void nc_wide_write_read_rmsnorm_ablated(float* streams, const __nv_bfloat16* update,
                                        const __nv_bfloat16* extra_update,
                                        const float* d_write_param, const float* d_ret_param, float max_forget,
                                        const float* d_read_param, const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                                        const float* ablate_dir, const uint8_t* ablate_flags, float ablate_scale,
                                        int T, int H, int R, float eps, cudaStream_t stream,
                                        bool prebaked = false);

// Refusal-direction ablation: projects dir out of T bf16 rows of H in place (flags[r] per row).
void nc_ablate_rows_bf16(__nv_bfloat16* y, const float* dir, const uint8_t* flags, float scale,
                         int T, int H, cudaStream_t stream);

// NemoSand-style Engram graft injection into the R=3 FP32 wide residual streams.
// streams: [T, 3, H]; kv: [T, 4*H] layout [stream0 key, stream1 key, stream2 key, val];
// gate_w: [3, H]; alpha/tau/smooth/keep: [T] per-token arrays; stream_mask: [3].
void nc_engram_inject_f32(float* streams, const float* kv, const float* gate_w,
                          const float* alpha, const float* tau, const float* smooth,
                          const float* keep, const float stream_mask[3],
                          int T, int H, float eps, cudaStream_t stream);

// ---- Norms, Activations, Elementwise & Fused Projection Splitters ----
void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                     __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream);

void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w,
                            __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                            uint8_t* out_act_q8 = nullptr);

void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                       const __nv_bfloat16* b, __nv_bfloat16* out,
                       int T, int H, float eps, cudaStream_t stream,
                       uint8_t* out_act_q8 = nullptr);

void nc_clamped_relu2_inplace(__nv_bfloat16* x, int64_t n, float clamp_scale, cudaStream_t stream,
                              uint8_t* out_act_q8 = nullptr);

void nc_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                 __nv_bfloat16* out, int64_t n, cudaStream_t stream);

void nc_add_f32(float* dst, const float* src, int64_t n, cudaStream_t stream);

void nc_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n, cudaStream_t stream,
                    uint8_t* out_act_q8 = nullptr);

void nc_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                    __nv_bfloat16* out, int T, int H, cudaStream_t stream);

// Deinterleave fused [T, N_total] into contiguous output buffers (used for T>1 prefill; T=1 is zero-copy!)
void nc_split_6_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4,
                     __nv_bfloat16* o5, int d5,
                     int T, cudaStream_t stream);

void nc_split_5_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4,
                     int T, cudaStream_t stream);

void nc_split_4_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     int T, cudaStream_t stream);

void nc_split_3_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     int T, cudaStream_t stream);

void nc_split_2_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     int T, cudaStream_t stream);

// ---- BF16 Linear Projections (Vectorized GEMV for M<=4, cuBLAS BF16-TC on sm_80+ / FP16-TC on sm_75 for M>4) ----
void nc_bf16_linear(cublasHandle_t handle,
                    const __nv_bfloat16* A, const __nv_bfloat16* W,
                    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream,
                    __nv_bfloat16* sm75_scratch = nullptr);

void nc_bf16_linear_f32(cublasHandle_t handle,
                        const __nv_bfloat16* A, const __nv_bfloat16* W,
                        float* C, int M, int N, int K, cudaStream_t stream,
                        __nv_bfloat16* sm75_scratch = nullptr);

// Unified dense linear weight: supports BF16, FP8-E4M3 block-32, F16, F32, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K
struct NcLinearWeight {
    NcQuantType    qtype  = NcQuantType::BF16;
    __nv_bfloat16* bf16   = nullptr;      // [N, K] BF16 when qtype == BF16
    union {
        uint8_t*   raw    = nullptr;      // [N, row_bytes] for FP8_B32 / F16 / F32 / Q*_K / Q8_0
        uint8_t*   fp8;                   // alias for FP8_B32 callers
    };
    uint8_t*       e8m0   = nullptr;      // [N, K/32] UE8M0 block scales when qtype == FP8_B32
    int            N      = 0;
    int            K      = 0;
    bool           is_fp8 = false;        // kept in sync with qtype == FP8_B32 for unit tests
    // Optional certified lossless 12.25 bpw two-plane BF16 head (STRATA_NC_HEAD2=1)
    const maya::head2::Head2DeviceMat* head2 = nullptr;
    // RHT-128 NVFP4 block-16 global tensor scale (qtype == NVFP4_B16: raw = E2M1 [N,K/2], e8m0 = FP8 E4M3 [N,K/16])
    float          nvfp4_tensor_scale = 1.0f;
    // Prism Hadamard-folded weights (TernaryNet mistral-large5 GGUF): W*x == W_f * H_block(signs .* x).
    // All folded dense weights are U27_1; expert stacks are handled by the CPU/GPU expert paths.
    int            hadamard_block   = 0;      // 0 = not folded
    const float*   d_hadamard_signs = nullptr; // [K] +/-1 on device (same GPU as weight)
    __nv_bfloat16* had_scratch       = nullptr; // [max_M, K] per-GPU transform scratch (fallback/tests)
    __nv_bfloat16** had_scratch_pp   = nullptr; // indirect ptr to GpuCtx::d_had_scratch (supports borrow)
    // Optional pre-decoded GPU U27_1 weights (5-bit packed 80 B/128w + fp16 scales; 37.5% smaller than int8!):
    uint8_t*       u27_q             = nullptr; // [N, K/128 * 80]: 64B lo4 + 16B hi1 per 128w (u = code + 13)
    uint8_t*       u27_d             = nullptr; // fp16 block scales (2 bytes each), [N, K/128]
};

// Block-normalized Sylvester-Walsh-Hadamard input transform: y = H_block(signs .* x), F32 -> BF16 or in-place F32.
// M rows of width K; block divides K; signs has K entries (may be null for identity signs).
void nc_hadamard_transform_bf16(const __nv_bfloat16* x, __nv_bfloat16* out, int M, int K,
                                int block_size, const float* d_signs, cudaStream_t stream);
void nc_hadamard_transform_f32_inplace(float* x, int M, int K, int block_size,
                                       const float* d_signs, cudaStream_t stream);
// Fused BF16 Prism Hadamard transform + Q8_1 activation image quantization (zero global BF16 round-trip).
void nc_hadamard_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img, int M, int K,
                                 int block_size, const float* d_signs, cudaStream_t stream);
// Fused BF16 Prism Hadamard transform outputting BOTH F32 (for CPU router D2H) and Q8_1 ActImg (for GPU MoE).
void nc_hadamard_bf16_to_f32_and_act_img(const __nv_bfloat16* x, float* f32_out, uint8_t* act_img,
                                         int M, int K, int block_size, const float* d_signs, cudaStream_t stream);

// Dispatch ANY NcLinearWeight type (optional pre-quantized Q8_1 activation image A_act_img + scratch act_scratch)
void nc_linear(cublasHandle_t handle,
               const __nv_bfloat16* A, const NcLinearWeight& W,
               __nv_bfloat16* C, int M,
               __nv_bfloat16* scratch, cudaStream_t stream,
               const uint8_t* A_act_img = nullptr, uint8_t* act_scratch = nullptr);

void nc_linear_f32(cublasHandle_t handle,
                   const __nv_bfloat16* A, const NcLinearWeight& W,
                   float* C, int M,
                   __nv_bfloat16* scratch, cudaStream_t stream,
                   const uint8_t* A_act_img = nullptr, uint8_t* act_scratch = nullptr);

// ---- K-Quant DP4A / Prefill Dequant / MoE K-Quant CUDA API (nc_kquant_kernels.cu) ----
void nc_quant_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img,
                              int M, int K, cudaStream_t stream);

void nc_dequant_to_bf16(NcQuantType qt, const uint8_t* src, __nv_bfloat16* dst,
                        int64_t total_elems, cudaStream_t stream);

void nc_dequant_to_f16(NcQuantType qt, const uint8_t* src, __half* dst,
                       int64_t total_elems, cudaStream_t stream);
// Decode raw U27_1 blocks (80B / 128 weights) into packed 5-bit codes (80B/128w) + fp16 block scales on GPU.
void nc_u27_1_decode_to_i8(const uint8_t* raw, uint8_t* q, uint8_t* scale_half,
                           int64_t nblocks, cudaStream_t stream);
// Dequant pre-decoded 5-bit U27_1 codes + fp16 scales into BF16/F16 for prefill GEMM.
void nc_dequant_u27d_to_bf16(const uint8_t* q, const uint8_t* scale_half, __nv_bfloat16* dst,
                             int64_t total_elems, cudaStream_t stream);
void nc_dequant_u27d_to_f16(const uint8_t* q, const uint8_t* scale_half, __half* dst,
                            int64_t total_elems, cudaStream_t stream);

void nc_kquant_linear(cublasHandle_t handle,
                      const __nv_bfloat16* A, const uint8_t* A_act_img,
                      const NcLinearWeight& W, __nv_bfloat16* C, int M,
                      __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                      cudaStream_t stream);

void nc_kquant_linear_f32(cublasHandle_t handle,
                          const __nv_bfloat16* A, const uint8_t* A_act_img,
                          const NcLinearWeight& W, float* C, int M,
                          __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                          cudaStream_t stream);

// ---- GDP (Gated Delta Product, num_householder=3, conv_k=4, mamba2 output gate) ----
void nc_gdp_conv1d_silu(const __nv_bfloat16* in, __nv_bfloat16* out,
                        __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
                        int T, int C, cudaStream_t stream,
                        __nv_bfloat16* conv_hist = nullptr);

void nc_gdp_conv1d_silu_qkv(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                            const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                            const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                            int T, cudaStream_t stream,
                            __nv_bfloat16* q_hist = nullptr, __nv_bfloat16* k_hist = nullptr, __nv_bfloat16* v_hist = nullptr);

void nc_gdp_conv1d_silu_qkv_batch(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st_base, const __nv_bfloat16* q_w, int dq,
                                  const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st_base, const __nv_bfloat16* k_w, int dk,
                                  const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st_base, const __nv_bfloat16* v_w, int dv,
                                  const int32_t* d_batch_slots, int B, cudaStream_t stream,
                                  __nv_bfloat16* q_hist = nullptr, __nv_bfloat16* k_hist = nullptr, __nv_bfloat16* v_hist = nullptr);

void nc_gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound, cudaStream_t stream,
                       float* ssm_hist = nullptr, bool neg_exp_a_prebaked = false, bool hh_outer = false,
                       float* prep_scratch = nullptr);

void nc_gdp_recurrence_batch(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                             const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                             const float* A_log, const float* dt_bias,
                             float* ssm_base, int64_t slot_ssm_stride, __nv_bfloat16* out,
                             const int32_t* d_batch_slots, int B, int n_heads, int dk, int dv, int n_hh,
                             float decay_lower_bound, cudaStream_t stream,
                             bool neg_exp_a_prebaked = false, bool hh_outer = false,
                             float* ssm_hist = nullptr);

void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z,
                         const __nv_bfloat16* w, __nv_bfloat16* out,
                         int T, int n_heads, int head_v_dim, float eps, cudaStream_t stream,
                         uint8_t* out_act_q8 = nullptr);

struct NcGdpRollbackLayer {
    __nv_bfloat16* q_all;
    const __nv_bfloat16* q_hist;
    __nv_bfloat16* k_all;
    const __nv_bfloat16* k_hist;
    __nv_bfloat16* v_all;
    const __nv_bfloat16* v_hist;
    float* ssm_all;
    const float* ssm_hist;
};

// Single-launch batched GDP rollback across all GDP layers on one GPU (replaces 4*N_gdp cudaMemcpyAsync calls).
void nc_gdp_rollback_layers(const NcGdpRollbackLayer* d_layers, int n_layers,
                            int slot_id, int hist_idx,
                            int q_elems, int k_elems, int v_elems, int ssm_elems,
                            cudaStream_t stream);

// ---- DSA Lightning Indexer + Sparse/Full MQA Attention (NoPE, n_kv=1, d=256) ----
static constexpr int NC_KV_PAGE_SHIFT = 8;
static constexpr int NC_KV_PAGE_SIZE  = 1 << NC_KV_PAGE_SHIFT; // 256 tokens/page
static constexpr int NC_KV_PAGE_MASK  = NC_KV_PAGE_SIZE - 1;

void nc_kv_cache_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                        __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                        int pos_start, int T, int head_dim, cudaStream_t stream,
                        const int32_t* d_block_table = nullptr, const int32_t* d_phys_pos = nullptr);

void nc_idx_k_cache_append(const __nv_bfloat16* k_idx, __nv_bfloat16* idx_k_cache,
                           int pos_start, int T, int idx_dim, cudaStream_t stream,
                           const int32_t* d_block_table = nullptr, const int32_t* d_phys_pos = nullptr);

void nc_dsa_indexer_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                         const __nv_bfloat16* idx_k_cache,
                         float* score_scratch, int32_t* topk_out,
                         int pos_start, int T, int idx_heads, int idx_dim, int topk,
                         cudaStream_t stream, uint32_t* topk_scratch = nullptr,
                         const int32_t* d_block_table = nullptr);

void nc_dsa_indexer_topk_batch_paged(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                     const __nv_bfloat16* idx_k_cache,
                                     const int32_t* d_block_tables, int max_pages,
                                     const int32_t* d_batch_slots, const int32_t* d_batch_pos,
                                     int max_kv_all, int32_t* d_eff_kv_lens,
                                     float* score_scratch, int32_t* topk_out,
                                     int B, int idx_heads, int idx_dim, int topk,
                                     cudaStream_t stream, uint32_t* topk_scratch = nullptr);

void nc_mqa_attention(const __nv_bfloat16* q,
                      const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                      const int32_t* sparse_idx, int topk,
                      __nv_bfloat16* out,
                      float* split_out_scratch, float* split_ml_scratch,
                      int pos_start, int T, int n_heads, int head_dim,
                      cudaStream_t stream,
                      uint8_t* out_act_q8 = nullptr,
                      const int32_t* d_block_table = nullptr,
                      const int32_t* d_kv_lens = nullptr,
                      int max_kv_hint = 0);

// ---- Scaled FP8-E4M3 KV + Indexer Cache (2x smaller/faster @ 1M context!) ----
void nc_kv_cache_append_fp8(const __nv_bfloat16* k, const __nv_bfloat16* v,
                            uint8_t* k_cache, float* k_scale,
                            uint8_t* v_cache, float* v_scale,
                            int pos_start, int T, int head_dim, cudaStream_t stream,
                            const int32_t* d_block_table = nullptr, const int32_t* d_phys_pos = nullptr);

void nc_idx_k_cache_append_fp8(const __nv_bfloat16* k_idx,
                               uint8_t* idx_k_cache, float* idx_k_scale,
                               int pos_start, int T, int idx_dim, cudaStream_t stream,
                               const int32_t* d_block_table = nullptr, const int32_t* d_phys_pos = nullptr);

void nc_dsa_indexer_topk_fp8(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                             const uint8_t* idx_k_cache, const float* idx_k_scale,
                             float* score_scratch, int32_t* topk_out,
                             int pos_start, int T, int idx_heads, int idx_dim, int topk,
                             cudaStream_t stream, uint32_t* topk_scratch = nullptr,
                             const int32_t* d_block_table = nullptr);

void nc_dsa_indexer_topk_batch_paged_fp8(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                         const uint8_t* idx_k_cache, const float* idx_k_scale,
                                         const int32_t* d_block_tables, int max_pages,
                                         const int32_t* d_batch_slots, const int32_t* d_batch_pos,
                                         int max_kv_all, int32_t* d_eff_kv_lens,
                                         float* score_scratch, int32_t* topk_out,
                                         int B, int idx_heads, int idx_dim, int topk,
                                         cudaStream_t stream, uint32_t* topk_scratch = nullptr);

void nc_mqa_attention_fp8(const __nv_bfloat16* q,
                          const uint8_t* k_cache, const float* k_scale,
                          const uint8_t* v_cache, const float* v_scale,
                          const int32_t* sparse_idx, int topk,
                          __nv_bfloat16* out,
                          float* split_out_scratch, float* split_ml_scratch,
                          int pos_start, int T, int n_heads, int head_dim,
                          cudaStream_t stream,
                          uint8_t* out_act_q8 = nullptr,
                          const int32_t* d_block_table = nullptr,
                          const int32_t* d_kv_lens = nullptr,
                          int max_kv_hint = 0);

// ---- HorizonKV-inspired WHT-4 Lloyd-Max KV Cache (3.23x smaller than BF16, 1.65x smaller than FP8) ----
void nc_kv_cache_append_wht4(const __nv_bfloat16* k, const __nv_bfloat16* v,
                             uint8_t* k_cache, float* k_scale,
                             uint8_t* v_cache, float* v_scale,
                             int pos_start, int T, int head_dim, cudaStream_t stream,
                             const int32_t* d_block_table = nullptr, const int32_t* d_phys_pos = nullptr);

void nc_mqa_attention_wht4(const __nv_bfloat16* q,
                           const uint8_t* k_cache, const float* k_scale,
                           const uint8_t* v_cache, const float* v_scale,
                           const int32_t* sparse_idx, int topk,
                           __nv_bfloat16* out,
                           float* split_out_scratch, float* split_ml_scratch,
                           int pos_start, int T, int n_heads, int head_dim,
                           cudaStream_t stream,
                           uint8_t* out_act_q8 = nullptr,
                           const int32_t* d_block_table = nullptr,
                           const int32_t* d_kv_lens = nullptr,
                           int max_kv_hint = 0);

void nc_fp8_roundtrip_test(const float* d_in, float* d_out, int n, cudaStream_t stream);

// ---- Latent Shortcut MoE Router & Native CUDA MXFP4 / K-Quant / Strata S_K Routed Experts ----
void nc_moe_router_topk(const float* router_logits, const float* router_biases,
                        int32_t* topk_ids, float* topk_weights,
                        int T, int E, int K, float routed_scale,
                        bool bias_in_score_space, cudaStream_t stream);

void nc_mxfp4_experts_gpu_batched(
    const __nv_bfloat16* latent_in,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_s1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const uint8_t* const* d_s2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    bool single_tok = false,
    int w2_fused_override = -1);

void nc_bf16_experts_gpu_batched(
    const __nv_bfloat16* latent_in,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream);

struct GpuExpertGroup {
    const uint8_t* w1_packed;
    const uint8_t* w1_scale;
    const uint8_t* w2_packed;
    const uint8_t* w2_scale;
    int32_t tok_offset;
    int32_t count;        // 1..8 tokens in this group
    uint8_t q1 = 0;       // tiered TernaryNet host qtype selector: 0=T3_2_D, 1=U9_2_D
    uint8_t q2 = 0;
};

void nc_mxfp4_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    int max_group_cnt = 8,
    int grp_opt_override = -1);

struct GpuTcExpertDesc {
    const uint8_t* w1_packed;
    const uint8_t* w1_scale;
    const uint8_t* w2_packed;
    const uint8_t* w2_scale;
    int32_t tok_offset;
    int32_t count;
};

void nc_mxfp4_experts_gpu_tc(
    cublasHandle_t cublas,
    const __nv_bfloat16* latent_in,
    const GpuTcExpertDesc* h_exps, int n_exps,
    const int32_t* d_tok_idx, const float* d_weights, int total_tasks,
    __nv_bfloat16* d_gather_lat, __nv_bfloat16* d_inter,
    __nv_bfloat16* d_deq_w, size_t deq_w_elems,
    const uint8_t** h_w1_ptrs, const uint8_t** h_s1_ptrs,
    const uint8_t** h_w2_ptrs, const uint8_t** h_s2_ptrs,
    const uint8_t** d_w1_ptrs, const uint8_t** d_s1_ptrs,
    const uint8_t** d_w2_ptrs, const uint8_t** d_s2_ptrs,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    int tc_mode_override = -1);

// Tiered TernaryNet pre-decoded experts (T3_2_D / U9_2_D) batched GPU decode path.
void nc_tier_experts_gpu_batched(const __nv_bfloat16* latent_in, int n_tokens,
                                 const uint8_t* const* d_w1_ptrs,
                                 const uint8_t* const* d_w2_ptrs,
                                 const uint8_t* d_q1, const uint8_t* d_q2,
                                 const int32_t* d_tok_idx, const float* d_weights,
                                 __nv_bfloat16* inter_scratch,
                                 uint8_t* latent_act_scratch, uint8_t* inter_act_scratch,
                                 float* latent_accum,
                                 int n_tasks, int latent_dim, int inter_dim,
                                 float clamp_scale, cudaStream_t stream,
                                 int down_hadamard_block = 0,
                                 const float* d_down_hadamard_signs = nullptr,
                                 const uint8_t* latent_act_pre = nullptr);
void nc_tier_experts_gpu_grouped(const uint8_t* latent_act_img,
                                 const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
                                 const int32_t* d_task_tok, const float* d_task_wt,
                                 __nv_bfloat16* inter_scratch,
                                 uint8_t* grouped_latent_scratch, uint8_t* inter_act_scratch,
                                 float* latent_accum,
                                 int latent_dim, int inter_dim, float clamp_scale,
                                 int down_hadamard_block, const float* d_down_hadamard_signs,
                                 cudaStream_t stream, int max_group_cnt = 8);
// F32 -> Q8_1 activation image quantization (for tiered expert folded latent transform).
void nc_quant_f32_to_act_img(const float* x, uint8_t* act_img, int M, int K, cudaStream_t stream);

void nc_bf16_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream);

void nc_kquant_experts_gpu_batched(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    const uint8_t* latent_act_pre = nullptr);

void nc_kquant_experts_gpu_grouped(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* grouped_latent_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream);

// ---- Native CUDA Strata S_K (S4_K / S3_K / S2_K) fwht64 + Q8_1_G64 + DP4A GEMV ----
struct NcBlockQ8_1_G64 {
    int8_t qs[64];
    float d;
    float s;
};

void nc_fwht64_quant_q8_1_gpu(const float* x, NcBlockQ8_1_G64* out, int T, int K, cudaStream_t stream);

void nc_sk_gemv_gpu(const uint8_t* weights, int sk_bits,
                    const NcBlockQ8_1_G64* x_q8, float* out,
                    int nrows, int ncols, cudaStream_t stream);

// Fast GPU argmax for greedy decoding
void nc_argmax_f32(const float* logits, int V, int32_t* d_out_id, float* d_out_val, cudaStream_t stream);

// Fast GPU batched top-candidate extractor for lossless sampling / speculative verification
void nc_extract_candidates_f32(const float* logits, int rows, int V, float cut_delta, int max_cands,
                               int32_t* d_out_ids, float* d_out_vals, int32_t* d_out_cnt, float* d_out_max_l,
                               cudaStream_t stream);

// Asymmetric Peer Experts direct hardware signaling (mapped portable host flags, zero host sync)
// ---- Draft-only MXFP4 block-32 LM head (100% lossless when used only in MTP drafting) ----
void nc_quant_to_mxfp4_blk32(const NcLinearWeight& W, uint8_t* out_packed, uint8_t* out_scale,
                             cudaStream_t stream);

void nc_mxfp4_head_gemv_f32(const __nv_bfloat16* A,
                            const uint8_t* W_packed, const uint8_t* W_scale,
                            float* C, int M, int N, int K, cudaStream_t stream);

void nc_mxfp4_linear_bf16(const __nv_bfloat16* A,
                          const uint8_t* W_packed, const uint8_t* W_scale,
                          __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream);

// Fused MXFP4 gate+up+SwiGLU (out = silu(A @ W_gate^T) * (A @ W_up^T)) for M <= 6 (DFlash2 MLP).
void nc_mxfp4_gate_up_swiglu_bf16(const __nv_bfloat16* A,
                                  const uint8_t* Wg_packed, const uint8_t* Wg_scale,
                                  const uint8_t* Wu_packed, const uint8_t* Wu_scale,
                                  __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream);

void nc_peer_copy_and_signal(const float* src, float* dst_mapped, int n_floats,
                             int* d_blocks_finished, uint32_t* d_flag_dev, uint32_t val,
                             cudaStream_t stream);

void nc_wait_flag_ge(const volatile uint32_t* d_flag_dev, uint32_t want_val, cudaStream_t stream);

}  // namespace strata::nemochonk
