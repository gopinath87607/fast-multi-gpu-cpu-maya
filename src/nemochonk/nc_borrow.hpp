// src/nemochonk/nc_borrow.hpp - Expert-Pool Tail Lend & Borrow workspace layout and slot arithmetic for NemoChonk.
#pragma once

#include "nc_config.hpp"
#include "nc_kernels.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::nemochonk {

inline constexpr size_t NC_TIER_GPU_TASK_CAP = 8192;

inline size_t align256_sz(size_t x) {
    return (x + 255u) & ~size_t(255);
}

inline uint8_t* align256_ptr(uint8_t* p) {
    return reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(p) + 255u) & ~uintptr_t(255));
}

// Compute contiguous tail slot count k (each slot spans slot_stride bytes across all MoE layers on one GPU)
// such that the lent tail holds aligned need_bytes (+256 B slack) while leaving >= 1 permanent live slot.
// Returns 0 when borrowing is not needed or cannot keep at least 1 permanent live slot.
inline int compute_borrow_tail_k(size_t need_bytes, size_t slot_stride, int vram_slots) {
    if (need_bytes == 0 || slot_stride == 0 || vram_slots < 2) return 0;
    const size_t aligned_need = need_bytes + 256u;
    const size_t k = (aligned_need + slot_stride - 1u) / slot_stride;
    if (k >= (size_t)vram_slots) return 0;
    return (int)k;
}

// Byte offsets (all 256-byte aligned) for one T-sized GPU activation + optional prefill dequant arena.
struct NcWorkspaceLayout {
    size_t streams = 0;
    size_t emb_in = 0, normed = 0, shortcut = 0, mixer_out = 0;
    size_t ffn_in = 0, ffn_out = 0, shared_out = 0, routed_out = 0;

    size_t gdp_fused = 0, dsa_fused = 0;
    size_t gdp_q = 0, gdp_k = 0, gdp_v = 0;
    size_t gdp_q_c = 0, gdp_k_c = 0, gdp_v_c = 0;
    size_t gdp_gate = 0, gdp_decay = 0, gdp_beta = 0, gdp_o = 0, gdp_onorm = 0, gdp_prep = 0;

    size_t dsa_q = 0, dsa_k = 0, dsa_v = 0, dsa_o = 0;
    size_t idx_qin = 0, idx_q = 0, idx_k = 0, idx_kn = 0, idx_w = 0;
    size_t idx_scores = 0, idx_topk = 0;
    size_t attn_split_o = 0, attn_split_ml = 0;

    size_t dense_inter = 0, shared_inter = 0;
    size_t router_logits = 0, topk_ids = 0, topk_wts = 0;
    size_t latent_in = 0, latent_in_f32 = 0, latent_accum = 0, latent_cpu_in = 0, latent_normed = 0;
    size_t moe_inter = 0, moe_gather = 0, exp_stream = 0;

    size_t w1_ptrs = 0, s1_ptrs = 0, w2_ptrs = 0, s2_ptrs = 0;
    size_t task_tok = 0, task_wt = 0, groups = 0;

    size_t moe_lat_q8 = 0, moe_glat_q8 = 0, moe_inter_q8 = 0;
    size_t final_h = 0, mtp_concat = 0, mtp_x = 0, mtp_res = 0;
    size_t fp8_deq = 0;
    size_t had_scratch = 0;

    size_t moe_task_cap = 0;
    size_t total_bytes = 0;
};

inline NcWorkspaceLayout compute_nc_workspace_layout(const NcConfig& cfg,
                                                     int T,
                                                     int max_ctx,
                                                     bool is_gguf,
                                                     bool is_last_gpu,
                                                     bool with_mtp,
                                                     size_t deq_elems,
                                                     size_t stream_bytes = 0,
                                                     size_t had_elems = 0) {
    NcWorkspaceLayout l;
    size_t off = 0;
    auto take = [&](size_t bytes) -> size_t {
        size_t res = off;
        off += align256_sz(bytes);
        return res;
    };

    const size_t t = (size_t)std::max(1, T);
    const size_t H = (size_t)cfg.dim;
    const size_t R = (size_t)cfg.num_residuals;
    const size_t L = (size_t)cfg.expert_latent_dim;
    const size_t I = (size_t)cfg.expert_hidden_dim;
    const size_t K = (size_t)cfg.num_experts_per_tok;

    l.streams    = take(t * R * H * sizeof(float));
    l.emb_in     = take(t * H * 2);
    l.normed     = take(t * H * 2);
    l.shortcut   = take(t * H * 2);
    l.mixer_out  = take(t * H * 2);
    l.ffn_in     = take(t * H * 2);
    l.ffn_out    = take(t * H * 2);
    l.shared_out = take(t * H * 2);
    l.routed_out = take(t * H * 2);

    const size_t gdp_fused_dim = (size_t)(cfg.gdp_q_dim() + cfg.gdp_k_dim() + cfg.gdp_v_dim() + cfg.gdp_o_dim() +
                                          cfg.gdp_n_v_heads + cfg.gdp_n_v_heads * cfg.gdp_num_householder);
    const size_t dsa_fused_dim = (size_t)(cfg.n_heads * cfg.head_dim + 2 * cfg.n_kv_heads * cfg.head_dim +
                                          cfg.dsa_head_dim + cfg.dsa_n_heads);

    // Keep lightweight / potentially overlapped routing + shared FFN scratch separate outside the phase union.
    l.shared_inter  = take(t * I * 2);
    l.router_logits = take(t * (size_t)cfg.num_experts * sizeof(float));
    l.topk_ids      = take(t * K * sizeof(int32_t));
    l.topk_wts      = take(t * K * sizeof(float));
    l.latent_in     = take(t * L * 2);
    l.latent_in_f32 = take(t * L * sizeof(float));
    l.latent_accum  = take(t * L * sizeof(float));
    l.latent_cpu_in = take(t * L * sizeof(float));
    l.latent_normed = take(t * L * 2);
    if (is_gguf) {
        // Folded MoE latent Q8_1 is produced by the router BEFORE the mixer runs; keep it
        // outside the phase-aliased arena so mixer scratch cannot overwrite it.
        l.moe_lat_q8   = take(t * nc_act_img_col_bytes((int)L));
    }

    l.w1_ptrs  = take(t * K * sizeof(void*));
    l.s1_ptrs  = take(t * K * sizeof(void*));
    l.w2_ptrs  = take(t * K * sizeof(void*));
    l.s2_ptrs  = take(t * K * sizeof(void*));
    l.task_tok = take(t * K * sizeof(int32_t));
    l.task_wt  = take(t * K * sizeof(float));
    l.groups   = take(t * K * sizeof(GpuExpertGroup));

    // Mutually-exclusive heavyweight phase arena (GDP mixer vs DSA mixer vs Dense FFN vs Routed MoE):
    // aliases ~700-1000 MiB during chunked prefill so GPUs retain much higher VRAM expert cache!
    const size_t phase_base = off;
    size_t phase_peak = phase_base;

    // Phase 1: GDP mixer
    off = phase_base;
    l.gdp_fused = take(t * gdp_fused_dim * 2);
    l.gdp_q     = take(t * (size_t)cfg.gdp_q_dim() * 2);
    l.gdp_k     = take(t * (size_t)cfg.gdp_k_dim() * 2);
    l.gdp_v     = take(t * (size_t)cfg.gdp_v_dim() * 2);
    l.gdp_q_c   = take(t * (size_t)cfg.gdp_q_dim() * 2);
    l.gdp_k_c   = take(t * (size_t)cfg.gdp_k_dim() * 2);
    l.gdp_v_c   = take(t * (size_t)cfg.gdp_v_dim() * 2);
    l.gdp_gate  = take(t * (size_t)cfg.gdp_o_dim() * 2);
    l.gdp_decay = take(t * (size_t)cfg.gdp_n_v_heads * 2);
    l.gdp_beta  = take(t * (size_t)cfg.gdp_n_v_heads * (size_t)cfg.gdp_num_householder * 2);
    l.gdp_o     = take(t * (size_t)cfg.gdp_o_dim() * 2);
    l.gdp_onorm = take(t * (size_t)cfg.gdp_o_dim() * 2);
    l.gdp_prep  = take(t * (size_t)cfg.gdp_n_v_heads * (size_t)(2 + 2 * cfg.gdp_num_householder) * sizeof(float));
    phase_peak = std::max(phase_peak, off);

    // Phase 2: DSA mixer
    off = phase_base;
    l.dsa_fused = take(t * dsa_fused_dim * 2);
    l.dsa_q   = take(t * (size_t)cfg.n_heads * (size_t)cfg.head_dim * 2);
    l.dsa_k   = take(t * (size_t)cfg.head_dim * 2);
    l.dsa_v   = take(t * (size_t)cfg.head_dim * 2);
    l.dsa_o   = take(t * (size_t)cfg.n_heads * (size_t)cfg.head_dim * 2);
    l.idx_qin = take(t * H * 2);
    l.idx_q   = take(t * (size_t)cfg.dsa_n_heads * (size_t)cfg.dsa_head_dim * 2);
    l.idx_k   = take(t * (size_t)cfg.dsa_head_dim * 2);
    l.idx_kn  = take(t * (size_t)cfg.dsa_head_dim * 2);
    l.idx_w   = take(t * (size_t)cfg.dsa_n_heads * 2);

    const size_t idx_tile_cap = 32u;
    const size_t idx_tile_rows = (t == 1u) ? 1u : std::min(t, idx_tile_cap);
    l.idx_scores = take(idx_tile_rows * (size_t)std::max(1, max_ctx) * sizeof(float));
    l.idx_topk   = take(t * (size_t)cfg.dsa_topk * sizeof(int32_t));

    const size_t split_slots = (cfg.head_dim == 256 && (cfg.n_heads & 15) == 0) ? 64u : std::max<size_t>(t, 64u);
    l.attn_split_o  = take(split_slots * (size_t)cfg.n_heads * (size_t)cfg.head_dim * sizeof(float));
    l.attn_split_ml = take(split_slots * (size_t)cfg.n_heads * 2u * sizeof(float));
    phase_peak = std::max(phase_peak, off);

    // Phase 3: Dense FFN
    off = phase_base;
    l.dense_inter = take(t * (size_t)cfg.hidden_dim * 2);
    phase_peak = std::max(phase_peak, off);

    // Phase 4: Routed MoE FFN heavy scratch (larger task cap reduces sliced weight re-reads 3x!)
    off = phase_base;
    static const size_t moe_task_cap_env = []() -> size_t {
        const char* e = std::getenv("STRATA_NC_MOE_TASK_CAP");
        if (!e) return 32768u;
        long v = std::atol(e);
        return (v >= 2048) ? (size_t)v : 32768u;
    }();
    const bool tiered_experts = cfg.tiered_experts_cpu_only;
    const size_t task_cap = tiered_experts
        ? std::min<size_t>((size_t)K * std::max<size_t>(1u, t), NC_TIER_GPU_TASK_CAP)
        : ((t <= 1u || is_gguf) ? (t * K) : std::min<size_t>(t * K, std::max<size_t>(t, moe_task_cap_env)));
    l.moe_task_cap  = task_cap;
    l.moe_inter     = task_cap > 0 ? take(task_cap * I * 2) : off;
    if (!tiered_experts && t > 1u && task_cap > 0) {
        l.moe_gather = take(task_cap * L * 2);
    }
    if (stream_bytes > 0) {
        l.exp_stream = take(stream_bytes);
    }
    if (is_gguf) {
        if (tiered_experts) {
            // Tiered TernaryNet hot experts: grouped prefill/verify + T=1 batched decode.
            l.moe_glat_q8  = take(task_cap * nc_act_img_col_bytes((int)L));
            l.moe_inter_q8 = take(task_cap * nc_act_img_col_bytes((int)I));
        } else {
            l.moe_glat_q8  = take(t * K * nc_act_img_col_bytes((int)L));
            l.moe_inter_q8 = take(t * K * nc_act_img_col_bytes((int)I));
        }
    }
    phase_peak = std::max(phase_peak, off);

    off = phase_peak;
    if (is_last_gpu) {
        l.final_h = take(t * H * 2);
        if (with_mtp) {
            l.mtp_concat = take(t * 2u * H * 2);
            l.mtp_x      = take(t * H * 2);
            l.mtp_res    = take(t * H * 2);
        }
    }
    if (deq_elems > 0) {
        l.fp8_deq = take(deq_elems * 2u);
    }
    if (had_elems > 0) {
        l.had_scratch = take(had_elems * 2u);
    }

    l.total_bytes = off;
    return l;
}

}  // namespace strata::nemochonk
