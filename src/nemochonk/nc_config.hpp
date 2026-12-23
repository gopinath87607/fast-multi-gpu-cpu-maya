// engine/src/nemochonk/nc_config.hpp - NemoChonk (Mistral Large 5 Nano) configuration and 72-sublayer -> 40-block spec.
#pragma once

#include "nc_gguf.hpp"

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::nemochonk {

enum class MixerKind : uint8_t {
    GDP = 0,       // Gated Delta Product linear attention (M)
    DSA_MQA = 1,   // Full/Sparse MQA NoPE attention with DSA lightning indexer (*)
};

enum class FfnKind : uint8_t {
    NONE = 0,      // Mixer-only block
    DENSE = 1,     // Clamped squared-ReLU dense FFN (-)
    MOE = 2,       // Shortcut Latent MXFP4 MoE + Shared Expert (E)
};

struct BlockSpec {
    int block_idx = 0;       // 0..39
    int mixer_sublayer = 0;  // sublayer index in consolidated checkpoint: layers.{mixer_sublayer}.*
    int ffn_sublayer = -1;   // for DENSE: layers.{ffn_sublayer}.*; for MOE: stored under layers.{mixer_sublayer}.*
    MixerKind mixer = MixerKind::GDP;
    FfnKind ffn = FfnKind::NONE;
    bool has_dsa_indexer = false;
    int gdp_idx = -1;        // 0..31 index into GDP recurrent/conv state pool
    int dsa_idx = -1;        // 0..7  index into DSA KV & indexer-K cache pool
    int moe_idx = -1;        // 0..27 index into MoE expert table
};

struct NcConfig {
    // Core dimensions
    int dim = 3072;
    int n_sublayers = 72;
    int hidden_dim = 12288;
    int vocab_size = 262144;
    int max_position_embeddings = 1048576;
    float norm_eps = 1e-5f;
    bool tied_embeddings = false;
    bool unemb_logits_in_fp32 = true;

    // Full Attention + DSA
    int n_heads = 16;
    int n_kv_heads = 1;
    int head_dim = 256;
    int dsa_topk = 2048;
    int dsa_n_heads = 4;
    int dsa_head_dim = 128;
    float dsa_norm_eps = 1e-6f;
    std::string dsa_sharing;

    // GDP linear attention
    int gdp_n_qk_heads = 24;
    int gdp_n_v_heads = 24;
    int gdp_qk_head_dim = 128;
    int gdp_v_head_dim = 64;
    int gdp_conv_kernel = 4;
    int gdp_num_householder = 3;
    bool has_gdp_decay_lower_bound = false;
    float gdp_decay_lower_bound = -1e30f;
    bool gdp_hh_outer = false;  // false: Safetensors/ML5 [H, n_hh, dim]; true: upstream nemochonk GGUF [n_hh, H, dim]
    bool is_gguf = false;
    bool wide_residual_prebaked = false;  // true only for upstream "nemochonk" GGUF (sigmoid gains + retention matrix baked); raw logits for safetensors & mistral-large5 GGUF
    bool is_mistral_large5_gguf = false;  // TernaryNet / lab-style "mistral-large5" GGUF tensor naming & raw wide-residual semantics
    bool tiered_experts_cpu_only = false; // TernaryNet tiered T3_2/U9_2 expert stacks live in host arena (no GPU expert pool)

    // Prism Hadamard-folded weights (TernaryNet mistral-large5 GGUF). Each listed weight is stored as
    // W_f = W * diag(signs_width) * H_block; matmul inputs are transformed by H_block(signs_width * x).
    bool hadamard_present = false;
    int  hadamard_version = 0;
    int  hadamard_default_block = 512;
    int  hadamard_max_k = 0;
    std::unordered_map<std::string, int> hadamard_weight_block;
    std::unordered_map<int, std::vector<float>> hadamard_signs;

    int hadamard_block_for_weight(const std::string& name) const {
        if (!hadamard_present) return 0;
        auto it = hadamard_weight_block.find(name);
        return (it == hadamard_weight_block.end()) ? 0 : it->second;
    }
    const float* hadamard_signs_for(int width) const {
        if (!hadamard_present) return nullptr;
        auto it = hadamard_signs.find(width);
        return (it == hadamard_signs.end() || it->second.empty()) ? nullptr : it->second.data();
    }

    // Wide residual
    int num_residuals = 3;
    float wide_max_forget = 0.1f;

    // Latent Shortcut MoE + activation
    int num_experts = 512;
    int num_experts_per_tok = 10;
    float routed_scale = 3.16f;
    int expert_hidden_dim = 4096;
    int expert_latent_dim = 768;
    int num_shared_experts = 1;
    bool shortcut_moe_pos1 = true;
    bool use_load_balancing_bias = true;
    bool router_bias_in_score_space = true; // true: sigmoid(logits)+bias, false: logits+bias
    float clamp_scale = 16.0f;

    // MTP
    bool has_mtp = true;
    int mtp_depth = 3;
    int mtp_n_layers = 1;
    bool mtp_is_moe = true;
    bool mtp_shortcut_moe = false;
    int mtp_dsa_topk = 2048;
    int mtp_dsa_n_heads = 4;
    int mtp_dsa_head_dim = 128;
    float mtp_dsa_norm_eps = 1e-6f;

    // Vision encoder + patch_merge projector (Pixtral / Mistral 5 NemoChonk multimodal)
    bool has_vision = false;
    int vis_image_token_id = 10;
    int vis_image_break_token_id = 12;
    int vis_image_end_token_id = 13;
    int vis_dim = 2048;
    int vis_inter = 6144;
    int vis_layers = 30;
    int vis_heads = 16;
    int vis_patch_size = 14;
    int vis_merge_size = 2;
    int vis_max_image_size = 1540;
    float vis_rope_theta = 10000.0f;
    bool vis_pre_mm_norm = true;
    bool vis_gelu_tanh = true;

    // Hybrid pattern & derived 40/52 blocks
    std::string hybrid_layer_pattern;
    std::vector<BlockSpec> blocks;
    std::vector<int> block_expert_hidden_dim;  // optional per-block routed expert width (ml5_mxfp4_pruned_v1)
    int num_gdp_layers = 0;
    int num_dsa_layers = 0;
    int num_moe_layers = 0;
    int num_dense_layers = 0;

    int block_moe_inter(int block_idx) const {
        if (block_idx >= 0 && block_idx < (int)block_expert_hidden_dim.size() &&
            block_expert_hidden_dim[(size_t)block_idx] > 0) {
            return block_expert_hidden_dim[(size_t)block_idx];
        }
        return expert_hidden_dim;
    }

    int gdp_q_dim() const { return gdp_n_qk_heads * gdp_qk_head_dim; }
    int gdp_k_dim() const { return gdp_n_qk_heads * gdp_num_householder * gdp_qk_head_dim; }
    int gdp_v_dim() const { return gdp_n_v_heads * gdp_num_householder * gdp_v_head_dim; }
    int gdp_o_dim() const { return gdp_n_v_heads * gdp_v_head_dim; }
    int gdp_conv_dim() const { return gdp_q_dim() + gdp_k_dim() + gdp_v_dim(); }
    int num_blocks() const { return (int)blocks.size(); }
};

namespace detail {

inline bool read_file_text(const std::string& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

// Tiny scoped JSON extractor for params.json (zero external dependencies)
struct JsonCursor {
    const std::string& s;
    size_t i = 0;
    void ws() { while (i < s.size() && std::isspace((unsigned char)s[i])) ++i; }
    bool match(char c) { ws(); if (i < s.size() && s[i] == c) { ++i; return true; } return false; }
    bool parse_string(std::string& out) {
        ws();
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                char c = s[++i];
                if (c == 'n') out.push_back('\n');
                else if (c == 't') out.push_back('\t');
                else if (c == 'r') out.push_back('\r');
                else out.push_back(c);
                ++i;
            } else {
                out.push_back(s[i++]);
            }
        }
        if (i >= s.size()) return false;
        ++i;
        return true;
    }
    bool parse_number(double& out) {
        ws();
        size_t start = i;
        if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
        while (i < s.size() && (std::isdigit((unsigned char)s[i]) || s[i] == '.' || s[i] == 'e' || s[i] == 'E' || s[i] == '+' || s[i] == '-')) {
            if ((s[i] == '+' || s[i] == '-') && i > start && s[i - 1] != 'e' && s[i - 1] != 'E') break;
            ++i;
        }
        if (i == start) return false;
        out = std::strtod(s.substr(start, i - start).c_str(), nullptr);
        return true;
    }
    bool parse_bool(bool& out) {
        ws();
        if (s.compare(i, 4, "true") == 0) { i += 4; out = true; return true; }
        if (s.compare(i, 5, "false") == 0) { i += 5; out = false; return true; }
        return false;
    }
    bool skip_value() {
        ws();
        if (i >= s.size()) return false;
        char c = s[i];
        if (c == '"') { std::string tmp; return parse_string(tmp); }
        if (c == '{' || c == '[') {
            char open = c, close = (c == '{') ? '}' : ']';
            int depth = 0;
            bool in_str = false;
            while (i < s.size()) {
                char ch = s[i++];
                if (in_str) {
                    if (ch == '\\' && i < s.size()) { ++i; continue; }
                    if (ch == '"') in_str = false;
                } else {
                    if (ch == '"') in_str = true;
                    else if (ch == open) ++depth;
                    else if (ch == close && --depth == 0) return true;
                }
            }
            return false;
        }
        if (s.compare(i, 4, "true") == 0) { i += 4; return true; }
        if (s.compare(i, 5, "false") == 0) { i += 5; return true; }
        if (s.compare(i, 4, "null") == 0) { i += 4; return true; }
        double d = 0;
        return parse_number(d);
    }
    bool extract_raw_object(std::string& out) {
        ws();
        if (i >= s.size() || s[i] != '{') return false;
        size_t start = i;
        if (!skip_value()) return false;
        out = s.substr(start, i - start);
        return true;
    }
};

template <typename Fn>
inline bool walk_object(const std::string& json_obj, Fn&& fn) {
    JsonCursor cur{json_obj, 0};
    if (!cur.match('{')) return false;
    if (cur.match('}')) return true;
    while (true) {
        std::string key;
        if (!cur.parse_string(key) || !cur.match(':')) return false;
        size_t before = cur.i;
        if (!fn(key, cur)) {
            cur.i = before;
            if (!cur.skip_value()) return false;
        }
        if (cur.match(',')) continue;
        return cur.match('}');
    }
}

}  // namespace detail

inline bool parse_nc_config(const std::string& params_json_path, NcConfig& cfg, std::string& err) {
    std::string text;
    if (!detail::read_file_text(params_json_path, text)) {
        err = "cannot read params.json at " + params_json_path;
        return false;
    }
    std::string dsa_obj, moe_obj, gdp_obj, resid_obj, mtp_obj, vis_obj, pruned_obj;
    bool ok = detail::walk_object(text, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
        double v = 0;
        bool b = false;
        std::string sv;
        if (k == "dim" && cur.parse_number(v)) { cfg.dim = (int)v; return true; }
        if (k == "n_layers" && cur.parse_number(v)) { cfg.n_sublayers = (int)v; return true; }
        if (k == "head_dim" && cur.parse_number(v)) { cfg.head_dim = (int)v; return true; }
        if (k == "hidden_dim" && cur.parse_number(v)) { cfg.hidden_dim = (int)v; return true; }
        if (k == "n_heads" && cur.parse_number(v)) { cfg.n_heads = (int)v; return true; }
        if (k == "n_kv_heads" && cur.parse_number(v)) { cfg.n_kv_heads = (int)v; return true; }
        if (k == "norm_eps" && cur.parse_number(v)) { cfg.norm_eps = (float)v; return true; }
        if (k == "vocab_size" && cur.parse_number(v)) { cfg.vocab_size = (int)v; return true; }
        if (k == "tied_embeddings" && cur.parse_bool(b)) { cfg.tied_embeddings = b; return true; }
        if (k == "max_position_embeddings" && cur.parse_number(v)) { cfg.max_position_embeddings = (int)v; return true; }
        if (k == "hybrid_layer_pattern" && cur.parse_string(sv)) { cfg.hybrid_layer_pattern = sv; return true; }
        if (k == "squared_relu_tanh_clamp_scale" && cur.parse_number(v)) { cfg.clamp_scale = (float)v; return true; }
        if (k == "unemb_logits_in_fp32" && cur.parse_bool(b)) { cfg.unemb_logits_in_fp32 = b; return true; }
        if (k == "dsa" && cur.extract_raw_object(dsa_obj)) return true;
        if (k == "moe" && cur.extract_raw_object(moe_obj)) return true;
        if (k == "gdp" && cur.extract_raw_object(gdp_obj)) return true;
        if (k == "residual" && cur.extract_raw_object(resid_obj)) return true;
        if (k == "mtp" && cur.extract_raw_object(mtp_obj)) return true;
        if (k == "vision_encoder" && cur.extract_raw_object(vis_obj)) return true;
        if (k == "mxfp4_pruned_experts" && cur.extract_raw_object(pruned_obj)) return true;
        return false;
    });
    if (!ok) {
        err = "failed to parse params.json";
        return false;
    }

    if (!dsa_obj.empty()) {
        detail::walk_object(dsa_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
            double v = 0; std::string sv;
            if (k == "topk" && cur.parse_number(v)) { cfg.dsa_topk = (int)v; return true; }
            if (k == "n_heads" && cur.parse_number(v)) { cfg.dsa_n_heads = (int)v; return true; }
            if (k == "head_dim" && cur.parse_number(v)) { cfg.dsa_head_dim = (int)v; return true; }
            if (k == "norm_eps" && cur.parse_number(v)) { cfg.dsa_norm_eps = (float)v; return true; }
            if (k == "sharing" && cur.parse_string(sv)) { cfg.dsa_sharing = sv; return true; }
            return false;
        });
    }
    if (!moe_obj.empty()) {
        detail::walk_object(moe_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
            double v = 0; bool b = false; std::string sv;
            if (k == "num_experts" && cur.parse_number(v)) { cfg.num_experts = (int)v; return true; }
            if (k == "num_experts_per_tok" && cur.parse_number(v)) { cfg.num_experts_per_tok = (int)v; return true; }
            if (k == "routed_scale" && cur.parse_number(v)) { cfg.routed_scale = (float)v; return true; }
            if (k == "expert_hidden_dim" && cur.parse_number(v)) { cfg.expert_hidden_dim = (int)v; return true; }
            if (k == "expert_latent_dim" && cur.parse_number(v)) { cfg.expert_latent_dim = (int)v; return true; }
            if (k == "num_shared_experts" && cur.parse_number(v)) { cfg.num_shared_experts = (int)v; return true; }
            if (k == "shortcut_moe_pos1" && cur.parse_bool(b)) { cfg.shortcut_moe_pos1 = b; return true; }
            if (k == "use_load_balancing_bias" && cur.parse_bool(b)) { cfg.use_load_balancing_bias = b; return true; }
            if (k == "router_bias_space" && cur.parse_string(sv)) { cfg.router_bias_in_score_space = (sv == "score"); return true; }
            return false;
        });
    }
    if (!gdp_obj.empty()) {
        std::string decay_obj;
        detail::walk_object(gdp_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
            double v = 0;
            if (k == "n_qk_heads" && cur.parse_number(v)) { cfg.gdp_n_qk_heads = (int)v; return true; }
            if (k == "n_v_heads" && cur.parse_number(v)) { cfg.gdp_n_v_heads = (int)v; return true; }
            if (k == "qk_head_dim" && cur.parse_number(v)) { cfg.gdp_qk_head_dim = (int)v; return true; }
            if (k == "v_head_dim" && cur.parse_number(v)) { cfg.gdp_v_head_dim = (int)v; return true; }
            if (k == "conv_kernel_size" && cur.parse_number(v)) { cfg.gdp_conv_kernel = (int)v; return true; }
            if (k == "num_householder" && cur.parse_number(v)) { cfg.gdp_num_householder = (int)v; return true; }
            if (k == "decay" && cur.extract_raw_object(decay_obj)) return true;
            return false;
        });
        if (!decay_obj.empty()) {
            detail::walk_object(decay_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
                double v = 0;
                if (k == "lower_bound" && cur.parse_number(v)) {
                    cfg.has_gdp_decay_lower_bound = true;
                    cfg.gdp_decay_lower_bound = (float)v;
                    return true;
                }
                return false;
            });
        }
    }
    if (!resid_obj.empty()) {
        std::string wr_obj, ret_obj;
        detail::walk_object(resid_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
            if (k == "wide_residual" && cur.extract_raw_object(wr_obj)) return true;
            return false;
        });
        if (!wr_obj.empty()) {
            detail::walk_object(wr_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
                double v = 0;
                if (k == "num_residuals" && cur.parse_number(v)) { cfg.num_residuals = (int)v; return true; }
                if (k == "retention" && cur.extract_raw_object(ret_obj)) return true;
                return false;
            });
        }
        if (!ret_obj.empty()) {
            detail::walk_object(ret_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
                double v = 0;
                if (k == "max_forget" && cur.parse_number(v)) { cfg.wide_max_forget = (float)v; return true; }
                return false;
            });
        }
    }
    if (!mtp_obj.empty()) {
        cfg.has_mtp = true;
        std::string mtp_dsa;
        detail::walk_object(mtp_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
            double v = 0; bool b = false;
            if (k == "n_layers" && cur.parse_number(v)) { cfg.mtp_n_layers = (int)v; return true; }
            if (k == "depth" && cur.parse_number(v)) { cfg.mtp_depth = (int)v; return true; }
            if (k == "is_moe" && cur.parse_bool(b)) { cfg.mtp_is_moe = b; return true; }
            if (k == "shortcut_moe" && cur.parse_bool(b)) { cfg.mtp_shortcut_moe = b; return true; }
            if (k == "dsa" && cur.extract_raw_object(mtp_dsa)) return true;
            return false;
        });
        if (!mtp_dsa.empty()) {
            detail::walk_object(mtp_dsa, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
                double v = 0;
                if (k == "topk" && cur.parse_number(v)) { cfg.mtp_dsa_topk = (int)v; return true; }
                if (k == "n_heads" && cur.parse_number(v)) { cfg.mtp_dsa_n_heads = (int)v; return true; }
                if (k == "head_dim" && cur.parse_number(v)) { cfg.mtp_dsa_head_dim = (int)v; return true; }
                if (k == "norm_eps" && cur.parse_number(v)) { cfg.mtp_dsa_norm_eps = (float)v; return true; }
                return false;
            });
        }
    }
    if (!vis_obj.empty()) {
        cfg.has_vision = true;
        detail::walk_object(vis_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
            double v = 0; bool b = false;
            if (k == "image_token_id" && cur.parse_number(v)) { cfg.vis_image_token_id = (int)v; return true; }
            if (k == "image_break_token_id" && cur.parse_number(v)) { cfg.vis_image_break_token_id = (int)v; return true; }
            if (k == "image_end_token_id" && cur.parse_number(v)) { cfg.vis_image_end_token_id = (int)v; return true; }
            if (k == "hidden_size" && cur.parse_number(v)) { cfg.vis_dim = (int)v; return true; }
            if (k == "intermediate_size" && cur.parse_number(v)) { cfg.vis_inter = (int)v; return true; }
            if (k == "num_hidden_layers" && cur.parse_number(v)) { cfg.vis_layers = (int)v; return true; }
            if (k == "num_attention_heads" && cur.parse_number(v)) { cfg.vis_heads = (int)v; return true; }
            if (k == "patch_size" && cur.parse_number(v)) { cfg.vis_patch_size = (int)v; return true; }
            if (k == "spatial_merge_size" && cur.parse_number(v)) { cfg.vis_merge_size = (int)v; return true; }
            if (k == "max_image_size" && cur.parse_number(v)) { cfg.vis_max_image_size = (int)v; return true; }
            if (k == "rope_theta" && cur.parse_number(v)) { cfg.vis_rope_theta = (float)v; return true; }
            if (k == "add_pre_mm_projector_layer_norm" && cur.parse_bool(b)) { cfg.vis_pre_mm_norm = b; return true; }
            if (k == "projector_gelu_tanh_approximate" && cur.parse_bool(b)) { cfg.vis_gelu_tanh = b; return true; }
            return false;
        });
    }

    std::vector<std::string> share_modes;
    if (!cfg.dsa_sharing.empty()) {
        std::stringstream ss(cfg.dsa_sharing);
        std::string item;
        while (std::getline(ss, item, ',')) share_modes.push_back(item);
    }

    if (cfg.hybrid_layer_pattern.empty()) {
        err = "missing hybrid_layer_pattern in params.json";
        return false;
    }
    cfg.blocks.clear();
    cfg.num_gdp_layers = 0;
    cfg.num_dsa_layers = 0;
    cfg.num_moe_layers = 0;
    cfg.num_dense_layers = 0;

    for (int i = 0; i < (int)cfg.hybrid_layer_pattern.size(); ++i) {
        char ch = cfg.hybrid_layer_pattern[(size_t)i];
        if (ch == 'M' || ch == '*') {
            BlockSpec b;
            b.block_idx = (int)cfg.blocks.size();
            b.mixer_sublayer = i;
            if (ch == 'M') {
                b.mixer = MixerKind::GDP;
                b.gdp_idx = cfg.num_gdp_layers++;
            } else {
                b.mixer = MixerKind::DSA_MQA;
                b.dsa_idx = cfg.num_dsa_layers++;
                b.has_dsa_indexer = (i < (int)share_modes.size()) ? (share_modes[(size_t)i] == "full") : true;
            }
            cfg.blocks.push_back(b);
        } else if (ch == '-' || ch == 'E') {
            if (cfg.blocks.empty() || cfg.blocks.back().ffn != FfnKind::NONE) {
                err = "invalid hybrid_layer_pattern at pos " + std::to_string(i);
                return false;
            }
            auto& b = cfg.blocks.back();
            if (ch == '-') {
                b.ffn = FfnKind::DENSE;
                b.ffn_sublayer = i;
                cfg.num_dense_layers++;
            } else {
                b.ffn = FfnKind::MOE;
                b.ffn_sublayer = b.mixer_sublayer;
                b.moe_idx = cfg.num_moe_layers++;
            }
        } else {
            err = std::string("unknown symbol in hybrid_layer_pattern: ") + ch;
            return false;
        }
    }

    cfg.block_expert_hidden_dim.assign(cfg.blocks.size(), cfg.expert_hidden_dim);
    if (!pruned_obj.empty()) {
        std::string fmt, blocks_obj;
        detail::walk_object(pruned_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
            if (k == "format" && cur.parse_string(fmt)) return true;
            if (k == "blocks" && cur.extract_raw_object(blocks_obj)) return true;
            return false;
        });
        if (fmt != "ml5_mxfp4_pruned_v1") {
            err = "unsupported mxfp4_pruned_experts.format: " + fmt;
            return false;
        }
        if (!blocks_obj.empty()) {
            std::string perr;
            bool pok = detail::walk_object(blocks_obj, [&](const std::string& bk, detail::JsonCursor& cur) -> bool {
                char* ep = nullptr;
                long bidx = std::strtol(bk.c_str(), &ep, 10);
                if (!ep || *ep != '\0' || bidx < 0 || bidx >= (long)cfg.blocks.size()) {
                    perr = "invalid mxfp4_pruned_experts block id: " + bk;
                    return false;
                }
                double n_exp = 0.0, width = 0.0;
                if (!cur.match('[') || !cur.match('[') ||
                    !cur.parse_number(n_exp) || !cur.match(',') ||
                    !cur.parse_number(width) || !cur.match(']') || !cur.match(']')) {
                    perr = "unsupported multi-bucket mxfp4_pruned_experts spec for block " + bk;
                    return false;
                }
                const int iw = (int)width;
                if ((int)n_exp != cfg.num_experts || iw <= 0 || (iw & 127) != 0) {
                    perr = "invalid mxfp4_pruned_experts dims for block " + bk;
                    return false;
                }
                cfg.block_expert_hidden_dim[(size_t)bidx] = iw;
                return true;
            });
            if (!pok || !perr.empty()) {
                err = perr.empty() ? "failed parsing mxfp4_pruned_experts.blocks" : perr;
                return false;
            }
        }
    }
    return true;
}


inline bool parse_nc_config_from_gguf(const NcGgufDir& gguf, NcConfig& cfg, std::string& err) {
    cfg = NcConfig();
    cfg.is_gguf = true;
    cfg.has_mtp = false;
    cfg.has_vision = false;

    const auto* arch = gguf.get_meta("general.architecture");
    const std::string arch_s = arch ? arch->str : "";
    if (arch_s != "nemochonk" && arch_s != "mistral-large5") {
        err = "GGUF general.architecture is not nemochonk or mistral-large5 (got: " +
              (arch ? arch->str : "<missing>") + ")";
        return false;
    }
    const bool ml5 = (arch_s == "mistral-large5");
    const std::string pfx = ml5 ? "mistral-large5." : "nemochonk.";
    cfg.is_mistral_large5_gguf = ml5;
    // Upstream "nemochonk" GGUF bakes sigmoid gains and the retention diagonal, and lays GDP
    // updates out before heads. Lab/TernaryNet "mistral-large5" GGUF keeps raw logits and a
    // retention vector, and uses the safetensors head-before-updates layout.
    cfg.wide_residual_prebaked = !ml5;
    cfg.gdp_hh_outer = !ml5;

    auto get_i = [&](const std::string& k, int def) -> int {
        const auto* v = gguf.get_meta(k);
        return v ? (int)v->as_i64(def) : def;
    };
    auto get_f = [&](const std::string& k, float def) -> float {
        const auto* v = gguf.get_meta(k);
        return v ? (float)v->as_f64(def) : def;
    };
    auto pref = [&](const char* suffix) -> std::string { return pfx + suffix; };

    const int n_blocks = get_i(pref("block_count"), 0);
    if (n_blocks <= 0) {
        err = "missing or invalid " + pfx + "block_count in GGUF metadata";
        return false;
    }

    cfg.dim = get_i(pref("embedding_length"), ml5 ? 5632 : 3072);
    cfg.max_position_embeddings = get_i(pref("context_length"), 1048576);
    cfg.norm_eps = get_f(pref("attention.layer_norm_rms_epsilon"), 1e-5f);
    cfg.n_heads = get_i(pref("attention.head_count"), ml5 ? 32 : 16);
    cfg.head_dim = get_i(pref("attention.key_length"), 256);
    cfg.dsa_n_heads = get_i(pref("attention.indexer.head_count"), ml5 ? 8 : 4);
    cfg.dsa_head_dim = get_i(pref("attention.indexer.key_length"), 128);
    cfg.dsa_topk = get_i(pref("attention.indexer.top_k"), 2048);
    cfg.dsa_norm_eps = get_f(pref("attention.layer_norm_epsilon"), 1e-6f);

    cfg.gdp_conv_kernel = get_i(pref("ssm.conv_kernel"), 4);
    cfg.gdp_n_qk_heads = get_i(pref("ssm.group_count"), ml5 ? 40 : 24);
    cfg.gdp_qk_head_dim = get_i(pref("ssm.state_size"), 128);
    cfg.gdp_n_v_heads = get_i(pref("ssm.time_step_rank"), ml5 ? 40 : 24);
    const int ssm_inner = get_i(pref("ssm.inner_size"), ml5 ? 2560 : 1536);
    cfg.gdp_v_head_dim = (cfg.gdp_n_v_heads > 0) ? (ssm_inner / cfg.gdp_n_v_heads) : 64;
    if (const auto* lb = gguf.get_meta(pref("ssm.decay_lower_bound"))) {
        cfg.has_gdp_decay_lower_bound = true;
        cfg.gdp_decay_lower_bound = (float)lb->as_f64(-20.0);
    }

    cfg.num_residuals = get_i(pref(ml5 ? "wide_residual.count" : "hyper_connection.count"), 3);
    cfg.num_experts = get_i(pref("expert_count"), 512);
    cfg.num_experts_per_tok = get_i(pref("expert_used_count"), 10);
    cfg.num_shared_experts = get_i(pref("expert_shared_count"), 1);
    cfg.routed_scale = get_f(pref("expert_weights_scale"), 3.16f);
    cfg.expert_latent_dim = get_i(pref(ml5 ? "expert_latent_length" : "moe_latent_size"), ml5 ? 1536 : 768);
    cfg.clamp_scale = get_f(pref(ml5 ? "activation_tanh_clamp" : "squared_relu_clamp_scale"), 16.0f);
    cfg.use_load_balancing_bias = true;
    if (ml5) {
        cfg.wide_max_forget = get_f(pref("wide_residual.max_forget"), 0.1f);
        if (const auto* bol = gguf.get_meta(pref("expert_bias_on_logits"))) {
            // bias_on_logits=true -> selection key = logits + bias; weights stay sigmoid(logits)
            cfg.router_bias_in_score_space = !bol->as_bool(false);
        } else {
            cfg.router_bias_in_score_space = true;
        }
    } else {
        if (const auto* rbs = gguf.get_meta(pref("router_bias_space"))) {
            cfg.router_bias_in_score_space = (rbs->str == "score");
        }
    }

    if (const auto* vs = gguf.get_meta(pref("vocab_size"))) {
        cfg.vocab_size = (int)vs->as_i64(262144);
    } else if (const auto* toks = gguf.get_meta("tokenizer.ggml.tokens")) {
        cfg.vocab_size = (int)toks->arr_str.size();
    }

    const auto* ffn_lens = gguf.get_meta(pref("feed_forward_length"));
    const auto* kv_heads = gguf.get_meta(pref("attention.head_count_kv"));
    const auto* exp_lens = gguf.get_meta(pref("expert_feed_forward_length"));

    cfg.hidden_dim = 0;
    if (ffn_lens) {
        if (!ffn_lens->arr_i64.empty()) {
            for (int64_t v : ffn_lens->arr_i64) {
                if (v > 0) {
                    if (ml5) cfg.hidden_dim = std::max(cfg.hidden_dim, (int)v);
                    else { cfg.hidden_dim = (int)v; break; }
                }
            }
        } else {
            cfg.hidden_dim = (int)ffn_lens->as_i64(12288);
        }
    }
    if (cfg.hidden_dim <= 0) cfg.hidden_dim = 12288;

    cfg.expert_hidden_dim = 0;
    if (exp_lens) {
        if (!exp_lens->arr_i64.empty()) {
            for (int64_t v : exp_lens->arr_i64) if (v > 0) { cfg.expert_hidden_dim = (int)v; break; }
        } else {
            cfg.expert_hidden_dim = (int)exp_lens->as_i64(ml5 ? 7168 : 4096);
        }
    }
    if (cfg.expert_hidden_dim <= 0) cfg.expert_hidden_dim = ml5 ? 7168 : 4096;

    cfg.n_kv_heads = 1;
    if (kv_heads && !kv_heads->arr_i64.empty()) {
        for (int64_t v : kv_heads->arr_i64) if (v > 0) { cfg.n_kv_heads = (int)v; break; }
    }

    cfg.gdp_num_householder = get_i(pref("ssm.householder_count"), 0);
    if (cfg.gdp_num_householder <= 0) {
        cfg.gdp_num_householder = 3;
        for (int b = 0; b < n_blocks; ++b) {
            const auto* tk = gguf.find("blk." + std::to_string(b) + ".attn_k.weight");
            const auto* tc = gguf.find("blk." + std::to_string(b) + ".ssm_conv1d.weight");
            if (tk && tc && tk->dims.size() >= 2) {
                const int64_t k_out = tk->dims[1];
                const int64_t base = (int64_t)cfg.gdp_n_qk_heads * cfg.gdp_qk_head_dim;
                if (base > 0 && (k_out % base) == 0) {
                    cfg.gdp_num_householder = (int)(k_out / base);
                    break;
                }
            }
        }
    }

    cfg.blocks.clear();
    cfg.blocks.reserve((size_t)n_blocks);
    cfg.num_gdp_layers = 0;
    cfg.num_dsa_layers = 0;
    cfg.num_moe_layers = 0;
    cfg.num_dense_layers = 0;
    cfg.hybrid_layer_pattern.clear();

    if (ml5) {
        const auto* pat_meta = gguf.get_meta(pref("hybrid_layer_pattern"));
        if (!pat_meta || pat_meta->str.empty()) {
            err = "missing " + pfx + "hybrid_layer_pattern in GGUF metadata";
            return false;
        }
        const std::string& pat = pat_meta->str;
        for (char c : pat) {
            if (c == 'M' || c == '*') {
                BlockSpec bs;
                bs.block_idx = (int)cfg.blocks.size();
                bs.mixer_sublayer = bs.block_idx;
                bs.ffn_sublayer = bs.block_idx;
                bs.mixer = (c == 'M') ? MixerKind::GDP : MixerKind::DSA_MQA;
                cfg.blocks.push_back(bs);
            } else if (c == '-' || c == 'E') {
                if (cfg.blocks.empty() || cfg.blocks.back().ffn != FfnKind::NONE) {
                    err = "invalid hybrid_layer_pattern at block " + std::to_string(cfg.blocks.size());
                    return false;
                }
                cfg.blocks.back().ffn = (c == '-') ? FfnKind::DENSE : FfnKind::MOE;
            } else {
                err = std::string("unknown symbol in hybrid_layer_pattern: ") + c;
                return false;
            }
        }
        if ((int)cfg.blocks.size() != n_blocks) {
            err = "hybrid_layer_pattern has " + std::to_string(cfg.blocks.size()) +
                  " blocks, metadata declares " + std::to_string(n_blocks);
            return false;
        }
        for (auto& bs : cfg.blocks) {
            if (bs.mixer == MixerKind::DSA_MQA) {
                bs.dsa_idx = cfg.num_dsa_layers++;
                bs.has_dsa_indexer = gguf.has("blk." + std::to_string(bs.block_idx) + ".indexer.attn_k.weight");
            } else {
                bs.gdp_idx = cfg.num_gdp_layers++;
            }
            if (bs.ffn == FfnKind::MOE) bs.moe_idx = cfg.num_moe_layers++;
            else if (bs.ffn == FfnKind::DENSE) cfg.num_dense_layers++;
        }
        cfg.hybrid_layer_pattern = pat;
        cfg.n_sublayers = (int)pat.size();
    } else {
        for (int b = 0; b < n_blocks; ++b) {
            BlockSpec bs;
            bs.block_idx = b;
            bs.mixer_sublayer = b;
            bs.ffn_sublayer = b;

            const int64_t kv_b = (kv_heads && b < (int)kv_heads->arr_i64.size()) ? kv_heads->arr_i64[(size_t)b] : 0;
            if (kv_b > 0) {
                bs.mixer = MixerKind::DSA_MQA;
                bs.dsa_idx = cfg.num_dsa_layers++;
                bs.has_dsa_indexer = gguf.has("blk." + std::to_string(b) + ".indexer.attn_k.weight");
                cfg.hybrid_layer_pattern.push_back('*');
            } else {
                bs.mixer = MixerKind::GDP;
                bs.gdp_idx = cfg.num_gdp_layers++;
                cfg.hybrid_layer_pattern.push_back('M');
            }

            const int64_t exp_b = (exp_lens && b < (int)exp_lens->arr_i64.size()) ? exp_lens->arr_i64[(size_t)b] : 0;
            const int64_t ffn_b = (ffn_lens && b < (int)ffn_lens->arr_i64.size()) ? ffn_lens->arr_i64[(size_t)b] : 0;
            if (exp_b > 0) {
                bs.ffn = FfnKind::MOE;
                bs.moe_idx = cfg.num_moe_layers++;
                cfg.hybrid_layer_pattern.push_back('E');
            } else if (ffn_b > 0) {
                bs.ffn = FfnKind::DENSE;
                cfg.num_dense_layers++;
                cfg.hybrid_layer_pattern.push_back('-');
            } else {
                bs.ffn = FfnKind::NONE;
            }
            cfg.blocks.push_back(bs);
        }
        cfg.n_sublayers = (int)cfg.hybrid_layer_pattern.size();
    }
    cfg.block_expert_hidden_dim.assign(cfg.blocks.size(), cfg.expert_hidden_dim);

    // ---- Prism Hadamard-folded weights metadata (TernaryNet mistral-large5 GGUF) ----
    cfg.hadamard_present = false;
    cfg.hadamard_version = 0;
    cfg.hadamard_default_block = 512;
    cfg.hadamard_max_k = 0;
    cfg.hadamard_weight_block.clear();
    cfg.hadamard_signs.clear();
    if (const auto* hv = gguf.get_meta("prism.hadamard.version")) {
        const int version = (int)hv->as_i64(0);
        if (version < 1 || version > 3) {
            err = "unsupported prism.hadamard.version: " + std::to_string(version);
            return false;
        }
        const auto* bsm = gguf.get_meta("prism.hadamard.block_size");
        const int default_block = bsm ? (int)bsm->as_i64(0) : 0;
        if (default_block <= 0 || (default_block & (default_block - 1)) != 0) {
            err = "invalid prism.hadamard.block_size";
            return false;
        }
        const auto* tr = gguf.get_meta("prism.hadamard.transform");
        const auto* ax = gguf.get_meta("prism.hadamard.axis");
        const auto* sm = gguf.get_meta("prism.hadamard.sign_mode");
        const auto* wn = gguf.get_meta("prism.hadamard.weight_names");
        if (!tr || tr->str != "normalized-sylvester-walsh-hadamard") {
            err = "unsupported prism.hadamard.transform";
            return false;
        }
        if (!ax || ax->str != "input-last-dimension") {
            err = "unsupported prism.hadamard.axis";
            return false;
        }
        if (!sm || (sm->str != "explicit" && sm->str != "identity")) {
            err = "unsupported prism.hadamard.sign_mode";
            return false;
        }
        if (!wn || wn->arr_str.empty()) {
            err = "missing prism.hadamard.weight_names";
            return false;
        }
        std::vector<int> block_sizes(wn->arr_str.size(), default_block);
        if (const auto* bsarr = gguf.get_meta("prism.hadamard.block_sizes")) {
            if (bsarr->arr_i64.size() != wn->arr_str.size()) {
                err = "prism.hadamard.block_sizes length mismatch";
                return false;
            }
            for (size_t i = 0; i < wn->arr_str.size(); ++i) {
                const int b = (int)bsarr->arr_i64[i];
                if (b != 0) block_sizes[i] = b;
            }
        }
        if (sm->str == "explicit") {
            const auto* sw = gguf.get_meta("prism.hadamard.sign_widths");
            const auto* sv = gguf.get_meta("prism.hadamard.sign_values");
            if (!sw || sw->arr_i64.empty() || !sv || sv->arr_i64.empty()) {
                err = "missing prism.hadamard sign widths/values";
                return false;
            }
            size_t off = 0;
            for (int64_t width64 : sw->arr_i64) {
                const int width = (int)width64;
                if (width <= 0 || off + (size_t)width > sv->arr_i64.size()) {
                    err = "invalid prism.hadamard sign width";
                    return false;
                }
                std::vector<float> vec((size_t)width);
                for (int i = 0; i < width; ++i) {
                    const int64_t v = sv->arr_i64[off + (size_t)i];
                    if (v != 1 && v != -1) {
                        err = "prism.hadamard sign values must be +/-1";
                        return false;
                    }
                    vec[(size_t)i] = (float)v;
                }
                if (!cfg.hadamard_signs.emplace(width, std::move(vec)).second) {
                    err = "duplicate prism.hadamard sign width";
                    return false;
                }
                off += (size_t)width;
            }
            if (off != sv->arr_i64.size()) {
                err = "prism.hadamard.sign_values length mismatch";
                return false;
            }
        }
        for (size_t i = 0; i < wn->arr_str.size(); ++i) {
            const std::string& name = wn->arr_str[i];
            const int block = block_sizes[i];
            if (block <= 0 || (block & (block - 1)) != 0) {
                err = "invalid prism.hadamard block size for " + name;
                return false;
            }
            const auto* ti = gguf.find(name);
            if (!ti || ti->dims.empty()) {
                err = "prism.hadamard weight not found: " + name;
                return false;
            }
            const int width = (int)ti->dims[0];
            if (width <= 0 || (width % block) != 0) {
                err = "prism.hadamard block size does not divide input width for " + name;
                return false;
            }
            if (sm->str == "explicit" && cfg.hadamard_signs.find(width) == cfg.hadamard_signs.end()) {
                err = "prism.hadamard has no sign vector for width " + std::to_string(width) + " (" + name + ")";
                return false;
            }
            if (!cfg.hadamard_weight_block.emplace(name, block).second) {
                err = "duplicate prism.hadamard weight: " + name;
                return false;
            }
            cfg.hadamard_max_k = std::max(cfg.hadamard_max_k, width);
        }
        cfg.hadamard_present = true;
        cfg.hadamard_version = version;
        cfg.hadamard_default_block = default_block;
    }

    // Detect tiered cached-quant routed expert stacks (465 T3_2 + 47 U9_2 in the TernaryNet Flash file).
    cfg.tiered_experts_cpu_only = false;
    if (ml5) {
        for (int b = 0; b < n_blocks; ++b) {
            const std::string bp = "blk." + std::to_string(b) + ".";
            if (gguf.has(bp + "ffn_up_exps_hi.weight") || gguf.has(bp + "ffn_down_exps_hi.weight")) {
                cfg.tiered_experts_cpu_only = true;
                break;
            }
        }
    }

    if (ml5) {
        cfg.has_mtp = false;
        cfg.has_vision = false;
    } else {
        cfg.has_mtp = gguf.has("mtp.0.attn_norm.weight") || gguf.has("mtp_layers.0.attention_norm.weight");
    }
    return true;
}

}  // namespace strata::nemochonk
