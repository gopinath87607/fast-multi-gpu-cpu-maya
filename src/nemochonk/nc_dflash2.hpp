// engine/src/nemochonk/nc_dflash2.hpp - Native CUDA DFlash2 speculative drafter for Mistral 5 NemoChonk.
#pragma once

#include "nc_config.hpp"
#include "nc_kernels.cuh"
#include "nc_sampler.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct NcDflash2Config {
    int hidden_size = 3072;
    int intermediate_size = 12288;
    int num_layers = 5;
    int num_q_heads = 24;
    int num_kv_heads = 8;
    int head_dim = 128;
    int vocab_size = 262144;
    int draft_vocab_size = 262144;
    int block_size = 16;
    int mask_token_id = 999;
    int conv_kernel_size = 4;
    int conv_group_size = 16;
    int selector_rank = 256;
    int selector_top_k = 32;
    int sliding_window = 4096;
    int num_target_layers = 40;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    std::string tap_mode = "block_readout";
    std::vector<int> target_layer_ids = {0, 10, 19, 29, 39};
    std::vector<bool> is_sliding;  // per drafter layer
    std::vector<bool> no_rope;     // per drafter layer

    bool load_json(const std::string& path, std::string& err);
};

// Tap readout modes for NemoChonk wide-residual target blocks (env STRATA_NC_DF2_TAP_MODE).
enum class NcDf2TapMode : int {
    READOUT             = 0,  // sigmoid(wide_residual_readout.read_logit) dot streams (no rmsnorm)
    READOUT_NORM        = 1,  // sigmoid(wide_residual_readout.read_logit) dot streams + norm.weight RMSNorm
    SOFTMAX             = 2,  // softmax(wide_residual_readout.read_logit) dot streams
    MEAN                = 3,  // uniform mean across residual streams
    NEXT_READ           = 4,  // next block's attention_connection.read_logit (last block uses readout_logit)
    NEXT_READ_NORM      = 5,  // NEXT_READ + final norm.weight RMSNorm
    NEXT_READ_ATTN_NORM = 6,  // NEXT_READ + next block's attention_norm (last block uses final norm.weight)
    NEXT_READ_RMS       = 7,  // NEXT_READ + unit RMSNorm (no gamma)
    SUM                 = 8,  // sum across residual streams
};

NcDf2TapMode nc_df2_tap_mode_from_env();
const char*  nc_df2_tap_mode_name(NcDf2TapMode m);

// Compute a post-block BF16 tap [T, H] from target wide-residual streams [T, R, H].
void nc_df2_tap_block_readout(const float* streams,
                              const float* d_read_param,
                              const __nv_bfloat16* norm_w,
                              __nv_bfloat16* out_bf16,
                              int T, int H, int R,
                              float eps,
                              NcDf2TapMode mode,
                              bool prebaked,
                              cudaStream_t stream);

// Estimate VRAM bytes reserved on the drafter GPU (for cost-aware block splitting).
size_t nc_df2_estimate_vram_bytes(const NcDflash2Config& cfg,
                                  bool fp8_weights,
                                  bool cb_q4,
                                  int l4_ctx_cap,
                                  int max_kv_slots = 1,
                                  int l4_batch_ctx_cap = 8192,
                                  bool w_q4 = false);

struct NcDflash2LoadOpts {
    std::string model_dir;
    int dev_id = 0;
    int max_ctx = 8192;
    int max_chunk = 4096;
    int l4_ctx_cap = 32768;       // full-attention layer 4 KV cap for KV slot 0 (sink + recent ring)
    int l4_batch_ctx_cap = 8192;  // full-attention layer 4 KV cap for extra concurrent KV slots 1..K-1
    int max_kv_slots = 1;         // number of resident per-slot DFlash2 KV rings (1 for CLI, up to 3 for batch)
    int sink_tokens = 128;
    int shortlist_k = -1;         // -1 = env STRATA_NC_DF2_SHORTLIST_K (default 65536), 0 = full vocab
    int fp8_mode = -1;            // -1 = follow target_dense_fp8, 0 = BF16, 1 = FP8_B32
    int cb_q4_mode = -1;          // -1 = auto (1 when fp8, 0 when BF16), 0 = BF16, 1 = MXFP4_B32
    int w_q4_mode = -1;           // -1 = env STRATA_NC_DF2_W_Q4 (default 0), 0 = FP8/BF16, 1 = MXFP4_B32 layers
    bool target_dense_fp8 = true;
    bool quiet = false;
};

struct NcDf2TapCommitItem {
    int slot_id = 0;
    int pos0 = 0;
    int n_rows = 0;
    int stride = 1;
    int row_off = 0;
};

class NcDflash2Drafter {
public:
    NcDflash2Drafter();
    ~NcDflash2Drafter();

    NcDflash2Drafter(const NcDflash2Drafter&) = delete;
    NcDflash2Drafter& operator=(const NcDflash2Drafter&) = delete;

    bool load(const NcDflash2LoadOpts& opts,
              cublasHandle_t cublas,
              cudaStream_t stream,
              int num_gpus,
              std::string& err);
    void unload();

    bool loaded() const { return loaded_; }
    const NcDflash2Config& cfg() const { return cfg_; }
    int num_taps() const { return (int)cfg_.target_layer_ids.size(); }
    int tap_index_for_block(int block_idx) const;
    int max_draft() const { return loaded_ ? std::max(0, cfg_.block_size - 1) : 0; }
    int max_kv_slots() const { return max_kv_slots_; }
    int kv_slot() const { return cur_slot_; }
    int kv_pos() const { return cur_pos_; }
    bool slot_ready(int slot_id, int expected_pos) const;
    int  slot_pos(int slot_id) const;
    void invalidate_slot(int slot_id);
    size_t vram_bytes() const { return vram_bytes_; }
    bool fp8_active() const { return fp8_active_; }
    bool cb_q4_active() const { return cb_q4_active_; }
    bool w_q4_active() const { return w_q4_active_; }
    int l4_ctx_cap() const { return l4_ctx_cap_; }
    int shortlist_k() const { return shortlist_k_; }
    NcDf2TapMode tap_mode() const { return tap_mode_; }

    // Ensure ring ownership for `slot_id` at `expected_pos`. Resets ring cleanly if slot changed or pos==0.
    // Returns false if DFlash2 KV cannot be used contiguously for this slot/pos.
    bool sync_slot_state(int slot_id, int expected_pos, std::string& err);
    void reset_slot(int slot_id);
    // Called when target KV prefix reuse moves `slot_id` to `new_pos`.
    void on_prefix_restore(int slot_id, int new_pos);

    // Pinned host destination buffer for tap `tap_idx` in ring slot `ring_slot` ([Tmax, H] BF16).
    uint16_t* host_tap_buf(int tap_idx, int ring_slot);
    // Optional on-device buffer for taps residing on the DFlash2 GPU (avoids D2H->H2D roundtrip for small chunks).
    __nv_bfloat16* local_tap_dev_buf(int tap_idx, int n_rows, int ring_slot = 0);
    void set_local_tap_used(int tap_idx, bool used);
    bool is_local_tap_used(int tap_idx) const;
    cudaEvent_t tap_done_event(int tap_idx, int ring_slot);
    bool init_tap_events(int tap_idx, int dev_id, std::string& err);
    int tap_ring_depth() const { return tap_ring_depth_; }

    // Pre-stage constant mask_token_id embedding [H] BF16 on DFlash2 GPU so single-slot draft() uploads only 1 row.
    bool set_mask_embedding(const uint16_t* h_mask_bf16, cudaStream_t stream, std::string& err);
    bool has_mask_embedding() const;

    // Record `n_rows` of pending target taps from `ring_slot` into DFlash2 KV rings starting at `pos0`.
    // Must be called after the GPU streams writing host_tap_buf(..., ring_slot) have completed.
    bool commit_taps(cublasHandle_t cublas,
                     cudaStream_t stream,
                     __nv_bfloat16* shared_deq,
                     size_t shared_deq_elems,
                     int slot_id,
                     int pos0,
                     int n_rows,
                     int ring_slot,
                     std::string& err);

    // Strided commit for k-major concurrent verify batches (row = (r * stride + row_off)).
    bool commit_taps_strided(cublasHandle_t cublas,
                             cudaStream_t stream,
                             __nv_bfloat16* shared_deq,
                             size_t shared_deq_elems,
                             int slot_id,
                             int pos0,
                             int n_rows,
                             int stride,
                             int row_off,
                             int ring_slot,
                             std::string& err);

    // Single-pass batched tap commit across multiple concurrent slots (reads fc_taps + wk/wv ONCE).
    bool commit_taps_multi(cublasHandle_t cublas,
                           cudaStream_t stream,
                           __nv_bfloat16* shared_deq,
                           size_t shared_deq_elems,
                           const NcDf2TapCommitItem* items,
                           int n_items,
                           int ring_slot,
                           std::string& err);

    // Draft up to `depth` tokens starting from anchor `last_token` (positioned at slot's DFlash2 pos).
    // `h_block_emb_bf16` must hold `[1 + depth, H]` BF16 rows on host (or `[1, H]` if `anchor_only && has_mask_embedding()`).
    // Uses target's LM head (`draft_head_packed/scale` if non-null, else `output_w`).
    // Does NOT advance slot pos (caller commits exact accepted+1 target taps after verify!).
    bool draft(cublasHandle_t cublas,
               cudaStream_t stream,
               __nv_bfloat16* shared_deq,
               size_t shared_deq_elems,
               uint8_t* act_q8,
               const NcLinearWeight& output_w,
               const uint8_t* draft_head_packed,
               const uint8_t* draft_head_scale,
               int draft_head_n,
               int draft_head_k,
               const uint16_t* h_block_emb_bf16,
               int last_token,
               int depth,
               float temp, float top_p, float min_p, int top_k,
               std::mt19937_64& rng,
               std::vector<int>& out_draft_ids,
               std::vector<NcProbDist>& out_draft_dists,
               std::string& err,
               int slot_id = -1,
               bool anchor_only = false);

    // Batched N-slot DFlash2 draft: runs all N concurrent slots through the 5 draft layers,
    // shortlisted LM head, top-32, and selector in a single weight pass (reads draft+head weights ONCE).
    // `h_block_embs_bf16` must hold `[N * (1 + depth), H]` BF16 rows on host.
    // Falls back internally to per-slot draft() when N == 1 or N*(1+depth) > 16 or N*depth > 15.
    bool draft_batch(cublasHandle_t cublas,
                     cudaStream_t stream,
                     __nv_bfloat16* shared_deq,
                     size_t shared_deq_elems,
                     uint8_t* act_q8,
                     const NcLinearWeight& output_w,
                     const uint8_t* draft_head_packed,
                     const uint8_t* draft_head_scale,
                     int draft_head_n,
                     int draft_head_k,
                     const std::vector<int>& slot_ids,
                     const std::vector<int>& last_tokens,
                     const uint16_t* h_block_embs_bf16,
                     int depth,
                     const std::vector<float>& temps,
                     const std::vector<float>& top_ps,
                     const std::vector<float>& min_ps,
                     const std::vector<int>& top_ks,
                     const std::vector<std::mt19937_64*>& rngs,
                     std::vector<std::vector<int>>& out_draft_ids,
                     std::vector<std::vector<NcProbDist>>& out_draft_dists,
                     std::string& err);

    // Pure CPU self-test of config parsing, 4-tap conv, selector bilinear scoring, and FP64 dist normalization.
    static bool self_test_cpu(std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    NcDflash2Config cfg_;
    bool loaded_ = false;
    bool fp8_active_ = false;
    bool cb_q4_active_ = false;
    bool w_q4_active_ = false;
    int l4_ctx_cap_ = 32768;
    int max_kv_slots_ = 1;
    int shortlist_k_ = 0;
    int tap_ring_depth_ = 1;
    int cur_slot_ = -1;
    int cur_pos_ = 0;
    size_t vram_bytes_ = 0;
    NcDf2TapMode tap_mode_ = NcDf2TapMode::NEXT_READ_ATTN_NORM;
};

}  // namespace strata::nemochonk
