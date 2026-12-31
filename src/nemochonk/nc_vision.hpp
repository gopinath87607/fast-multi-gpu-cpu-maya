// engine/src/nemochonk/nc_vision.hpp - Native CUDA Pixtral/Mistral-5 Vision Encoder + PatchMerger for NemoChonk.
#pragma once

#include "nc_config.hpp"
#include "nc_safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct NcVisionImage {
    int width = 0;         // aligned target width (multiple of patch_size * merge_size)
    int height = 0;        // aligned target height
    int grid_w = 0;        // merged token columns = width / (patch_size * merge_size)
    int grid_h = 0;        // merged token rows    = height / (patch_size * merge_size)
    uint64_t content_hash = 0;
    std::vector<float> normalized_rgb;   // [height, width, 3] float32 OpenCLIP-normalized pixels
    std::vector<int> token_ids;          // ([IMG]*grid_w + [IMG_BREAK])*grid_h with trailing [IMG_END]
};

struct NcEncodedImage {
    int grid_w = 0;
    int grid_h = 0;
    int num_img_tokens() const { return grid_w * grid_h; }
    uint64_t content_hash = 0;
    std::vector<int> token_ids;
    std::vector<uint16_t> embeddings_bf16; // [grid_w * grid_h, text_dim] BF16 rows replacing ID_IMG
};

/// Native Mistral 5 NemoChonk Vision Encoder (30 ViT layers + Pre-MM Norm + 2x2 PatchMerger + Adapter).
/// Weights stay in host RAM (~3.1 GB) and stream double-buffered per block into a borrowed GPU workspace (~640 MB max).
class NcVisionEncoder {
public:
    NcVisionEncoder() = default;
    ~NcVisionEncoder();

    NcVisionEncoder(const NcVisionEncoder&) = delete;
    NcVisionEncoder& operator=(const NcVisionEncoder&) = delete;

    bool load(const NcConfig& cfg, const SafetensorsDir& st, int dev_id, std::string& err,
              bool cpu_only = false);
    void unload();

    bool loaded() const { return loaded_; }
    bool cpu_only() const { return cpu_only_; }
    int device() const { return dev_id_; }
    size_t host_bytes() const { return host_bytes_; }

    /// Exact workspace bytes required on `dev_id` to encode an image yielding `n_patches = gh * gw` (gh,gw <= 110).
    size_t room_bytes_for(int n_patches) const;
    size_t max_room_bytes() const;

    /// Decode base64 data URL (or raw PNG/JPG/BMP bytes) -> target grid + token_ids WITHOUT GPU work (fast /tokenize).
    static bool inspect_image_tokens(const std::string& data_or_url, const NcConfig& cfg,
                                     std::vector<int>& out_tokens, uint64_t* out_hash, std::string& err);

    /// Decode raw compressed image bytes (PNG/JPEG/BMP/GIF) or `data:image/...;base64,...` -> normalized RGB + tokens.
    static bool preprocess_image(const std::string& data_or_url, const NcConfig& cfg,
                                 NcVisionImage& out, std::string& err);

    /// Decode from compressed image bytes already extracted cleanly.
    static bool preprocess_image_bytes(const uint8_t* raw, size_t raw_len, const NcConfig& cfg,
                                       NcVisionImage& out, std::string& err);

    /// Load image file from disk (PNG/JPG/etc.) for CLI `--image`.
    static bool preprocess_image_file(const std::string& path, const NcConfig& cfg,
                                      NcVisionImage& out, std::string& err);

    /// Encode preprocessed image on `dev_id` inside caller-supplied 256-aligned `d_room` (`room_len >= room_bytes_for`).
    /// If `d_room == nullptr`, allocates temporary VRAM for the duration of this call only and frees it before returning.
    /// When `cpu_only()` is true (STRATA_NC_VISION_CPU=1), executes 100% on host CPU with zero GPU VRAM.
    bool encode(const NcVisionImage& img, uint8_t* d_room, size_t room_len,
                NcEncodedImage& out, std::string& err);

    /// Explicit Zero-VRAM host CPU Pixtral encoder (matches CUDA path numerically, 0 B GPU VRAM).
    bool encode_cpu(const NcVisionImage& img, NcEncodedImage& out, std::string& err);

private:
    bool loaded_ = false;
    bool cpu_only_ = false;
    NcConfig cfg_{};
    int dev_id_ = 0;
    int text_dim_ = 3072;
    size_t host_bytes_ = 0;

    // Host BF16 weights
    std::vector<uint16_t> h_patch_conv_;    // [vis_dim, 3 * P * P]
    std::vector<uint16_t> h_ln_pre_;        // [vis_dim]
    std::vector<uint16_t> h_small_norms_;   // 30 * 2 * vis_dim + pre_mm_norm (vis_dim)
    std::vector<uint16_t> h_blocks_;        // 30 blocks * block_elems_ (wq, wk, wv, wo, w1, w3, w2)
    std::vector<uint16_t> h_patch_merger_;  // [vis_dim, vis_dim * merge^2]
    std::vector<uint16_t> h_adapter_in_;    // [text_dim, vis_dim]
    std::vector<uint16_t> h_adapter_out_;   // [text_dim, text_dim]
    size_t block_elems_ = 0;

    // Pinned host staging pair for overlapped H2D streaming + CUDA handles
    uint16_t* h_stage_[2] = {nullptr, nullptr};
    size_t stage_bytes_ = 0;
    void* blas_ = nullptr;
    void* st_ = nullptr;
    void* cs_ = nullptr;
    void* ev_h2d_[2] = {nullptr, nullptr};
    void* ev_used_[2] = {nullptr, nullptr};
};

}  // namespace strata::nemochonk
