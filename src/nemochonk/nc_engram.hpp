// engine/src/nemochonk/nc_engram.hpp - NemoSand-style cross-tokenizer Conditional Memory (Engram) sidecar
// graft for strata-nemochonk. Reads the original DeepSeek-V4.1 FP8/E8M0 Engram tables in place (mmap,
// emulating the Q8_0 row quantization NemoSand uses) and injects into NemoChonk's 3-stream wide residual
// at block 1 (slot 0) / block 14 (slot 1) without modifying any backbone weights.
#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::nemochonk {

// One token row's causal token source: positions [0, base_len) come from base_tokens, positions
// [base_len, base_len + ext_len) come from ext_tokens[0..ext_len). `pos` is the absolute position of the
// current token (inclusive); the suffix bridge only reads <= pos.
struct NcEngramRow {
    const int* base_tokens = nullptr;
    int base_len = 0;
    const int* ext_tokens = nullptr;
    int ext_len = 0;
    int pos = 0;
};

struct NcEngramConfig {
    bool enabled = false;

    std::string ds_model_dir;      // DeepSeek-V4.1 model dir (safetensors + maya-ds4/tokenizer)
    std::string ds_tokenizer_dir;  // dir containing vocab.json + merges.txt
    std::string engram_file;       // optional pre-quantized Q8_0 GGUF sidecar (else original safetensors)
    std::string adapter_dir;       // extracted nemosand-m4-sparse-adapter-v0.1.0 dir
    std::string meta_json;         // override NEMOSAND_META_JSON
    std::string token_map_bin;     // override NEMOSAND_TOKEN_MAP
    std::string kv_bin[2];         // slot0/slot1 F16 folded W_kv
    std::string gate_bin[2];       // slot0/slot1 F32 gate weights
    std::string tekken_json;       // NemoChonk tekken.json (default <nc_model_dir>/tekken.json)

    int window_tokens = 8;
    int think_bridge_mode = 0;     // 0=hard reset, 1=newline transparent, 2=prompt anchored
    bool phase_enable = false;
    float alpha[2] = {0.80f, 0.0f};
    float tau[2] = {0.05f, 0.0f};
    float smooth_temp[2] = {0.0f, 0.0f};
    float stream_mask[3] = {0.0f, 0.0f, 1.0f};
    float alpha_think = 0.30f;
    float tau_think = 0.07f;
    float alpha_ans = 0.80f;
    float tau_ans = 0.05f;
    bool prefill_only = false;
    bool shuffled = false;
    uint64_t shuffle_seed = 42;

    int block_index[2] = {1, 14};  // NemoChonk fused block indices matching DeepSeek engram layers 1 and 14
    int layer_index[2] = {0, 1};   // index into DeepSeek Engram layer metadata (layer 1 / layer 14)
};

struct NcEngramStats {
    uint64_t tokens_seen = 0;
    uint64_t dead_tokens = 0;
    uint64_t rows_fetched = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t active_tokens_slot0 = 0;
    uint64_t active_tokens_slot1 = 0;
    uint64_t ubatches = 0;
    double hash_us = 0.0;
    double dequant_us = 0.0;
    double inject_ms = 0.0;
};

// Resolve env + CLI config. Env vars follow NemoSand (NEMOSAND_ENGRAM_AUTO, NEMOSAND_ENGRAM_FILE,
// NEMOSAND_ADAPTER_DIR, NEMOSAND_META_JSON, NEMOSAND_TOKEN_MAP, NEMOSAND_KV_BIN, NEMOSAND_GATE_BIN,
// NEMOSAND_KV1_BIN, NEMOSAND_GATE1_BIN, NEMOSAND_ALPHA0/1, NEMOSAND_TAU0/1, NEMOSAND_SMASK,
// NEMOSAND_WINDOW, NEMOSAND_PREFILL_ONLY, NEMOSAND_PHASE_ENABLE, NEMOSAND_THINK_BRIDGE,
// NEMOSAND_SMOOTH_TEMP0/1, NEMOSAND_SHUFFLE_HASH/SEED, NEMOSAND_DS_DIR, NEMOSAND_DS_TOK_DIR,
// NEMOSAND_TEKKEN_JSON). Explicit CLI args override env.
NcEngramConfig nc_engram_config_from_env(const std::string& nc_model_dir,
                                         const std::string& opt_ds_dir,
                                         const std::string& opt_adapter_dir,
                                         const std::string& opt_tokenizer_dir,
                                         const std::string& opt_engram_file,
                                         const std::string& opt_tekken_json);

// CPU-only validation helper (loads tokenizers + metadata, reads a few table rows; no GPU, no server).
bool nc_engram_cpu_self_test(const NcEngramConfig& cfg,
                             const std::vector<std::string>& texts,
                             std::string& report,
                             std::string& err);

struct NcEngramBlockGpu {
    int block = -1;
    int gpu_dev = -1;
};

class NcEngram {
public:
    struct Impl;
    NcEngram();
    ~NcEngram();
    NcEngram(const NcEngram&) = delete;
    NcEngram& operator=(const NcEngram&) = delete;

    // Loads tokenizers/metadata/adapters and patches the original DeepSeek table (mmap). GPU weights are
    // allocated on the device owning each active slot's block.
    bool init(const NcEngramConfig& cfg,
              const std::vector<NcEngramBlockGpu>& block_gpus,
              std::string& err);

    bool active() const;
    bool active_for_block(int block) const;

    // Inject the causal Engram contribution into wide residual streams at `block`.
    // d_streams: [n_rows, R, H] FP32 on dev_id, written in place.
    bool inject_block(int block,
                      const NcEngramRow* rows, int n_rows,
                      int dev_id,
                      cudaStream_t stream,
                      cublasHandle_t cublas,
                      float* d_streams,
                      int H, int R, float norm_eps,
                      bool single_token_decode,
                      std::string& err);

    // Runtime tuning / diagnostics (thread-safe enough for single scheduler mutations).
    void set_alpha(float alpha0, float alpha1);
    void set_tau(float tau0, float tau1);
    void set_mode(bool shuffled, uint64_t shuffle_seed);
    const NcEngramConfig& config() const;
    NcEngramStats stats() const;
    void reset_stats();

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::nemochonk
