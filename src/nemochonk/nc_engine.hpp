// engine/src/nemochonk/nc_engine.hpp - Native Strata multi-GPU + hybrid CPU/GPU engine for Mistral 5 NemoChonk-Nano-95B-A7B.
#pragma once

#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_engram.hpp"
#include "nc_kernels.cuh"
#include "nc_safetensors.hpp"
#include "nc_sampler.hpp"
#include "nc_vision.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct NcEngineOpts {
    std::string model_dir;
    std::vector<int> gpu_ids = {0};     // e.g. {0} for 1x3090, {0, 1} for 2x3090
    int peer_device = -1;               // >=0: asymmetric Peer Experts GPU (all dense/KV on gpu_ids[0], cold MoE tier on peer_device)
    int peer_direct_signal = -1;        // -1 = read STRATA_PEER_DIRECT_SIGNAL env (default 0), 0 = off, 1 = hardware mapped-flag handoff
    int split_block = -1;               // -1 = auto balanced split across gpu_ids (2 GPUs)
    std::vector<int> split_blocks;      // optional per-GPU block counts summing to n_blocks (e.g. {12,8,8,12})
    int max_ctx = 8192;                 // max KV context length
    int max_chunk = 4096;               // max prefill chunk size (TensorCore + H2D streaming)
    double vram_reserve_gib = 0.40;     // safety VRAM headroom per GPU (maximize VRAM expert pool)
    double vram_experts_cap_gib = -1.0; // <0 = use all remaining VRAM after dense+KV+scratch
    int cpu_threads = 0;                // 0 = auto
    int promote_thresh = 4;             // dynamic LRU promote threshold during decode (0 = off/static)
    bool eprof = true;                  // load/save NCEPROF1 hot-expert profile (.nc_eprof) for warm token-1 VRAM hits
    bool shortcut_overlap = true;       // overlap CPU cold experts with GPU mixer + shared + hot experts
    bool kv_fp8 = true;                 // per-token scaled FP8-E4M3 KV + indexer cache (2x smaller/faster @ 1M ctx)
    bool kv_wht4 = false;               // opt-in HKV WHT-4 Lloyd-Max K/V + FP8 indexer (3.23x smaller than BF16, frees +6.9 GiB VRAM)
    bool dense_fp8 = false;             // quantize BF16 dense linear weights -> FP8_B32 on load
    int  head_fp8 = -1;                 // LM head output.weight FP8_B32 (-1=auto/follow dense_fp8, 0=BF16, 1=FP8_B32)
    bool borrow = true;                 // borrow expert-pool tail slots for T>1 prefill workspace (keeps T=1 scratch tiny)
    bool load_mtp = false;              // load mtp_layers.0 + mtp_linear for speculative drafting
    bool load_dflash2 = false;          // load TensorFold DFlash2 block-diffusion drafter
    std::string dflash2_dir;            // directory containing DFlash2 config.json + model.safetensors
    int dflash2_depth = 5;              // 1..15 draft tokens per DFlash2 round
    int dflash2_fp8 = -1;               // -1=auto(follow dense_fp8), 0=BF16, 1=FP8_B32
    int dflash2_l4_ctx = 32768;         // full-attention layer 4 KV cap (sink + recent ring)
    int dflash2_cb_q4 = -1;             // -1=auto(1 when fp8), 0=BF16, 1=MXFP4_B32 codebooks
    std::string ablate_file;            // refusal-direction GGUF projected out of every layer's residual writes
    bool        ablate_default = true;  // on: every request projects it; off: only ablate=1
    int         ablate_layer = -1;      // which direction.N of the file (default: its only one)
    double      ablate_scale = 0.0;     // projection strength (default: file's maya.ablate.scale, else 1)
    // Optional NemoSand-style cross-model Engram sidecar graft (code-only integration; all off by default).
    std::string engram_ds_dir;          // DeepSeek-V4.1 donor dir (safetensors + maya-ds4/tokenizer)
    std::string engram_adapter_dir;     // NemoSand adapter bundle dir
    std::string engram_tokenizer_dir;   // DeepSeek tokenizer dir (vocab.json + merges.txt)
    std::string engram_file;            // optional pre-quantized Q8_0 flat sidecar
    std::string engram_tekken_json;     // NemoChonk tekken.json override
    std::string mtp_dir;                // optional Safetensors dir supplying MTP head for GGUF models
    int mtp_depth = 3;                  // 1..5 draft steps when load_mtp=true
    std::string spec_mode = "auto";     // "auto" (suffix + dflash2/mtp), "dflash2", "suffix", "mtp", "none"
    int spec_max_draft = 5;             // 1..15 max draft tokens for general spec
    int lookup_max_t = 12;              // 1..16 max verification window for Suffix Lookup (PR #4040 TensorCore verify)
    bool enable_vision = true;          // load multimodal vision encoder if checkpoint contains vision weights
    std::string dump_taps_dir;          // optional directory to dump FP32 layer taps for parity checks
    int parallel_slots = 0;             // 0=auto (1 for CLI, 8 for HTTP --port); clamped [1, 16]
    int kv_pool_tokens = 0;             // 0=max_ctx (shared paged KV pool across concurrent slots)
    bool quiet = false;
};

struct NcStats {
    uint64_t total_expert_lookups = 0;
    uint64_t vram_expert_hits = 0;
    uint64_t peer_expert_hits = 0;
    uint64_t cpu_expert_misses = 0;
    uint64_t lru_promotions = 0;
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint64_t mtp_steps = 0;
    double mtp_draft_ms = 0.0;
    double mtp_verify_ms = 0.0;

    void reset() {
        total_expert_lookups = vram_expert_hits = peer_expert_hits = cpu_expert_misses = lru_promotions = 0;
        mtp_drafted = mtp_accepted = mtp_steps = 0;
        mtp_draft_ms = mtp_verify_ms = 0.0;
    }
};

struct NcPlacementSummary {
    int num_gpus = 1;
    std::vector<int> gpu_ids;
    std::vector<int> block_start;      // per GPU
    std::vector<int> block_end;        // per GPU (exclusive)
    std::vector<double> dense_gib;     // per GPU (model weights only)
    std::vector<double> drafter_gib;   // per GPU (DFlash2 / MTP drafter weights + draft head)
    std::vector<double> kv_state_gib;  // per GPU (KV + indexer caches only)
    std::vector<double> act_gib;       // per GPU (activations, workspace, GDP states, page tables)
    std::vector<double> expert_vram_gib;
    std::vector<double> free_gib;      // per GPU free VRAM after load
    std::vector<int> vram_slots_per_moe;
    std::vector<int> vram_slots_total; // per GPU total VRAM expert slots across its MoE layers
    std::vector<double> borrow_gib;        // per GPU lent expert-pool tail during prefill
    std::vector<int> borrow_tail_slots;    // per GPU lent slots/MoE during prefill
    int trained_ctx = 1048576;
    int max_parallel_slots = 1;
    int kv_pool_tokens = 0;
    int kv_page_size = 256;
    bool kv_fp8 = false;
    bool kv_wht4 = false;
    bool dense_fp8 = false;
    bool borrow_enabled = false;
    double expert_ram_gib = 0.0;
    int total_vram_experts = 0;
    int total_moe_experts = 0;
    int peer_device = -1;
    double peer_expert_vram_gib = 0.0;
    int peer_slots_per_moe = 0;
    int total_peer_experts = 0;
    bool peer_direct_signal = false;
    bool mtp_loaded = false;
    bool dflash2_loaded = false;
    int dflash2_depth = 0;
    int dflash2_l4_ctx = 0;
    double dflash2_vram_gib = 0.0;
    bool vision_loaded = false;
    int vision_device = -1;
    double vision_ram_gib = 0.0;
    bool numa_interleaved = false;
    bool numa_bound = false;
    int numa_nodes = 1;
    std::vector<double> numa_ram_gib;
    std::vector<int> numa_pool_threads;
};

struct NcBatchStepItem {
    int slot_id = 0;
    int last_token = 0;
    float temp = 1.0f;
    float top_p = 1.0f;
    float min_p = 0.005f;
    int top_k = 0;
    std::mt19937_64* rng = nullptr;
    bool ablate = false;   // per-request refusal-direction toggle (row's own flag)
};

struct NcBatchMtpSlotStat {
    bool used_mtp = false;
    bool used_dflash2 = false;
    int drafted = 0;
    int accepted = 0;
    double draft_ms = 0.0;   // shared batch draft latency (ms)
    double verify_ms = 0.0;  // shared batch verify latency (ms)
};

struct NcMixedPrefillSlice {
    int slot_id = -1;
    const int* token_ids = nullptr;                  // length P
    int P = 0;
    bool need_logit = false;                         // sample final token logit when true
    float temp = 1.0f;
    float top_p = 1.0f;
    float min_p = 0.005f;
    int top_k = 0;
    std::mt19937_64* rng = nullptr;
    const uint64_t* token_hashes = nullptr;          // optional length P
    const uint16_t* const* emb_overrides = nullptr;  // optional length P
    bool ablate = false;
};

class NcEngine {
public:
    NcEngine();
    ~NcEngine();

    NcEngine(const NcEngine&) = delete;
    NcEngine& operator=(const NcEngine&) = delete;

    bool load(const NcEngineOpts& opts, std::string& err);
    void unload();

    // Reset sequence state (KV caches, indexer K caches, GDP conv+ssm states, pos=0)
    void reset_state();

    using PrefillProgressFn = std::function<void(int read_tokens, int total_tokens, double elapsed_ms)>;

    // Process a batch of tokens (prefill chunk or single decode token).
    // Returns host pointer to FP32 logits for the LAST token in the batch (size vocab_size) if need_logits=true,
    // or runs fast GPU argmax and returns greedy token ID in out_greedy_id.
    bool forward_tokens(const int* token_ids, int T,
                        bool need_full_logits,
                        std::vector<float>* out_last_logits,
                        int* out_greedy_id,
                        std::string& err,
                        const PrefillProgressFn& on_progress = {},
                        const std::vector<NcEncodedImage>* images = nullptr,
                        const uint64_t* token_hashes = nullptr);

    // Fast GPU sparse-candidate sampling on last forward logits (avoids 1MB D2H + 262k CPU scan).
    bool sample_last_logits_gpu(float temp, float top_p, float min_p, int top_k,
                                std::mt19937_64& rng, int& out_token, std::string& err);

    // Single-token decode step (keeps KV hashes + optional MTP cache consistent + GPU sparse sampler).
    bool step_plain_token(int tok_id, float temp, float top_p, float min_p, int top_k,
                          std::mt19937_64& rng, int& out_next_tok, std::string& err);

    // Encode preprocessed image using temporary borrowed tail room (0 persistent VRAM!).
    bool encode_image(const NcVisionImage& img, NcEncodedImage& out, std::string& err);

    // Prompt KV prefix cache: returns reused prefix token count (0ms on continuation, ~2ms on host GDP checkpoint restore).
    int prepare_kv_prefix(const int* token_ids, int len, const uint64_t* token_hashes = nullptr,
                          int kv_variant = 0);
    void save_kv_checkpoint();

    int spec_verify_max() const;

    // Draft up to `depth` tokens via MTP head (temp<=0 greedy; temp>0 lossless sampled draw + distributions q).
    bool draft_mtp(int last_token, int depth, float temp, float top_p, float min_p, int top_k,
                   std::mt19937_64& rng, std::vector<int>& out_draft_ids,
                   std::vector<NcProbDist>& out_draft_dists, std::string& err);

    // Draft up to `depth` tokens via DFlash2 block-diffusion drafter (does not mutate KV until verify commits).
    bool dflash2_ready() const;
    bool draft_dflash2(int last_token, int depth, float temp, float top_p, float min_p, int top_k,
                       std::mt19937_64& rng, std::vector<int>& out_draft_ids,
                       std::vector<NcProbDist>& out_draft_dists, std::string& err);

    // Roll back `sl.mtp_pos` after draft_mtp() when caller discards the MTP drafts (e.g. Suffix Lookup upgrade)
    // so sl.mtp_pos stays contiguous at sl.pos - 1 instead of poisoning this slot and later KV-prefix turns.
    void rollback_mtp_draft(int n);

    // Verify `draft_ids` (from Suffix Lookup, DFlash2, OR MTP) against trunk in ONE batched pass (Vlen = 1 + D <= perm_T),
    // performing 100% lossless greedy or Leviathan stochastic verification and exact GDP/DSA/KV/MTP/DFlash2 rollback.
    bool verify_drafts(int last_token, const std::vector<int>& draft_ids,
                       const std::vector<NcProbDist>* draft_dists,
                       float temp, float top_p, float min_p, int top_k,
                       std::mt19937_64& rng, int& out_accepted, int& out_bonus_tok, std::string& err,
                       bool from_dflash2 = false);

    // Backward-compatible greedy MTP helper (wraps draft_mtp + verify_drafts at temp=0).
    bool step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err);

    const NcConfig& config() const { return cfg_; }

    // Refusal-direction ablation: loads the controlvector GGUF, uploads the per-layer table to every GPU.
    // Weights stay untouched (runtime projection only). Returns false with err on a bad file.
    bool set_ablate(const std::string& file, int layer, double scale, bool default_on, std::string& err);
    bool ablate_active() const;   // a table is loaded (per-request toggles still switch it per request)
    bool engram_active() const;
    NcEngramStats engram_stats() const;
    void engram_set_alpha(float alpha0, float alpha1);
    void engram_set_tau(float tau0, float tau1);
    void engram_set_mode(bool shuffled, uint64_t shuffle_seed);
    void set_slot_ablate(int slot_id, bool on);
    const NcPlacementSummary& placement() const { return placement_; }
    const NcStats& stats() const { return stats_; }
    void reset_stats() { stats_.reset(); }
    void flush_expert_profile(bool force = false);
    int cur_pos() const;
    int max_ctx() const { return opts_.max_ctx; }

    // Multi-slot paged KV & continuous-batching API (slot 0 keeps T=1 CUDA graphs + Suffix spec)
    void set_active_slot(int slot_id);
    void set_hold_borrow(bool hold);
    bool release_held_borrow(std::string& err);
    int  active_slot() const { return cur_slot_; }
    int  max_slots() const;
    int  kv_pool_pages_total() const;
    int  kv_pool_pages_used() const;
    int  kv_swapped_slots() const;
    int  slot_cur_pos(int slot_id) const;
    bool slot_is_resident(int slot_id) const;
    void reset_slot_state(int slot_id);
    void release_slot_active(int slot_id);
    int  acquire_slot_for_prompt(const int* token_ids, int len, const uint64_t* token_hashes,
                                 const std::vector<bool>& slot_busy, std::string& err,
                                 int kv_variant = 0);
    void save_slot_kv_checkpoint(int slot_id);
    // 5-tier Hybrid Radix Cache NVMe spillover (O_DIRECT + CRC32C + model fingerprint safety)
    uint64_t model_ckpt_fingerprint() const;
    bool slot_kv_hashes(int slot_id, std::vector<uint64_t>& out_hashes) const;
    bool save_slot_to_disk(int slot_id, const std::string& path, uint64_t* out_file_bytes, std::string& err);
    bool load_slot_from_disk(int slot_id, const std::string& path,
                             const std::vector<bool>* busy_flags, std::string& err);
    bool forward_slot_tokens(int slot_id, const int* token_ids, int T,
                             bool need_full_logits,
                             std::vector<float>* out_last_logits,
                             int* out_greedy_id,
                             std::string& err,
                             const PrefillProgressFn& on_progress = {},
                             const std::vector<NcEncodedImage>* images = nullptr,
                             const uint64_t* token_hashes = nullptr);
    bool sample_slot_last_logits_gpu(int slot_id, float temp, float top_p, float min_p, int top_k,
                                     std::mt19937_64& rng, int& out_token, std::string& err);
    // Project a restored slot's saved hidden state through the LM head and sample the next
    // token. Used when a full-prompt KV checkpoint (pos == prompt length) is reused so no
    // tokens remain to prefill.
    bool sample_saved_h_logits(int slot_id, float temp, float top_p, float min_p, int top_k,
                               std::mt19937_64& rng, int& out_token, std::string& err);
    bool step_batch_slots(const std::vector<NcBatchStepItem>& items,
                          std::vector<int>& out_next_tokens,
                          std::string& err);
    // Concurrent-slot MTP speculative step (greedy and lossless Leviathan stochastic sampling):
    // drafts up to 2 tokens per slot in a batched MTP layer pass and verifies all slots in a single
    // base-model pass (k-major GDP sequential updates + per-slot GDP history rollback). Falls back
    // to step_batch_slots when MTP/slots/context/borrow/workspace conditions are unavailable.
    bool step_batch_slots_mtp(const std::vector<NcBatchStepItem>& items, int max_depth,
                              std::vector<std::vector<int>>& out_tokens,
                              std::string& err,
                              std::vector<NcBatchMtpSlotStat>* out_slot_stats = nullptr);
    bool step_mixed_batch(const std::vector<NcBatchStepItem>& decode_items,
                          const NcMixedPrefillSlice* prefill_slice,
                          std::vector<int>& out_decode_next_tokens,
                          int* out_prefill_next_token,
                          std::string& err);

    // Optional external stop flag polled between prefill chunks during shutdown.
    void set_stop_flag(const std::atomic<bool>* stop_flag);

    // Pure unit-test entry point exercising rollback_mtp_draft() state invariants.
    static bool self_test_rollback_mtp_draft(std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    NcConfig cfg_;
    NcEngineOpts opts_;
    NcPlacementSummary placement_;
    NcStats stats_;
    int cur_pos_ = 0;
    int cur_slot_ = 0;
};

// Pure helper for per-GPU contiguous block assignment (explicit counts, 2-GPU split, or net-VRAM auto-balance).
bool compute_block_splits(int n_blocks,
                          const std::vector<size_t>& free_vram,
                          double reserve_bytes,
                          double lm_head_reserve,
                          int split_block,
                          const std::vector<int>& explicit_counts,
                          bool is_gguf,
                          bool mtp_active,
                          std::vector<int>& out_start,
                          std::vector<int>& out_end,
                          std::string& err);

// Cost-aware minimax DP block splitter using per-GPU PCIe bandwidth (GB/s) and layer compute proxies.
bool compute_block_splits_cost_aware(const NcConfig& cfg,
                                     const std::vector<size_t>& free_vram,
                                     const std::vector<double>& pcie_bw_gbs,
                                     const std::vector<double>& compute_scale,
                                     double reserve_bytes,
                                     double lm_head_reserve,
                                     double scratch_est,
                                     double dsa_kv_bytes,
                                     double gdp_slot_bytes,
                                     double w_bytes,
                                     double exp_bytes,
                                     std::vector<int>& out_start,
                                     std::vector<int>& out_end,
                                     std::vector<int>& out_est_slots,
                                     std::vector<double>& out_stage_s,
                                     std::string& err,
                                     bool mtp_active = false,
                                     double prefill_ws_est = 0.0,
                                     double prefill_ws_last_est = -1.0,
                                     double scratch_last_est = -1.0);

}  // namespace strata::nemochonk
