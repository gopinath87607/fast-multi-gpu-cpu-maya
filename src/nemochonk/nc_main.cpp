// engine/src/nemochonk/nc_main.cpp - `strata-nemochonk` native Strata CLI, benchmark runner, and --serve protocol.
#include "nc_config.hpp"
#include "nc_engine.hpp"
#include "nc_spec.hpp"
#include "nc_tekken.hpp"
#include "nc_http_server.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifndef NEMOCHONK_VERSION
#define NEMOCHONK_VERSION "0.1.83"
#endif

using namespace strata::nemochonk;

namespace {

std::atomic<bool> g_stop_http{false};

void nc_signal_handler(int) {
    g_stop_http.store(true, std::memory_order_release);
}

void install_shutdown_signals() {
#if !defined(_WIN32)
    struct sigaction sa{};
    sa.sa_handler = nc_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // no SA_RESTART so accept/poll wakes immediately
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);
#else
    std::signal(SIGINT, nc_signal_handler);
    std::signal(SIGTERM, nc_signal_handler);
#endif
}

std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

int sample_logits(const std::vector<float>& logits, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    NcProbDist dist;
    nc_build_dist_from_logits(logits.data(), (int)logits.size(), temp, top_p, min_p, top_k, dist);
    return (temp <= 0.0f) ? dist.greedy_id : nc_sample_from_dist(dist, rng);
}

void print_usage() {
    std::fprintf(stderr,
        "strata-nemochonk %s - Native Strata engine for Mistral 5 NemoChonk (Nano-95B & Flash-422B)\n\n"
        "Usage:\n"
        "  strata-nemochonk --info --model DIR\n"
        "  strata-nemochonk --model DIR (--chat TEXT | --prompt TEXT | --ids 1,2,3) [--gen N] [options]\n"
        "  strata-nemochonk --model DIR --bench [--pp 512,2048,4096] [--tg 128] [--repeats 1] [options]\n"
        "  strata-nemochonk --model DIR --serve [options]\n"
        "  strata-nemochonk --model DIR --port 8080 [--host 127.0.0.1] [options]\n\n"
        "Options:\n"
        "  --model PATH           HF safetensors directory OR GGUF file/directory (auto-detected, native Strata)\n"
        "  --chat TEXT            User message formatted with Mistral v15 chat + reasoning template\n"
        "  --system TEXT          Optional system prompt for --chat\n"
        "  --reasoning EFFORT     low | high | max | none (default: max)\n"
        "  --prompt TEXT          Raw text prompt (BOS + BPE, no chat tags)\n"
        "  --ids CSV              Comma-separated token IDs\n"
        "  --gen N                Max output tokens (--chat default: 4096; --port default: 0 = unlimited up to ctx)\n"
        "  --gpus N               Number of GPUs (1..8, default: 1)\n"
        "  --gpu-ids CSV          Explicit CUDA device IDs (e.g. 0 or 0,1,2,3)\n"
        "  --peer-device ID       Asymmetric Peer Experts GPU (requires --gpus 1)\n"
        "  --peer-direct 0|1      Direct hardware PCIe flag signaling for --peer-device (or STRATA_PEER_DIRECT_SIGNAL=1)\n"
        "  --split B              Block split index for 2-GPU pipeline (default: auto=21)\n"
        "  --splits CSV           Per-GPU block counts summing to total blocks (e.g. 12,8,8,12)\n"
        "  --ctx N                Max KV context length (default: 8192; 1048576 for 1M)\n"
        "  --chunk N              Prefill chunk size (default: 4096)\n"
        "  --vram-experts-gb F    Cap VRAM expert cache per GPU in GiB (-1 = auto fill)\n"
        "  --vram-reserve-gb F    VRAM headroom per GPU in GiB (default: 0.40)\n"
        "  --promote N            Dynamic LRU expert promotion threshold in decode (default: 4, 0 = off)\n"
        "  --eprof 0|1            Load/save .nc_eprof hot-expert cache placement profile (default: 1)\n"
        "  --overlap 0|1          Shortcut MoE CPU/GPU overlap (default: 1)\n"
        "  --parallel N           Max concurrent paged-KV slots 1..16 (default: 1 CLI, 8 HTTP --port)\n"
        "  --kv-pool-tokens N     Shared VRAM paged-KV capacity in tokens (default: --ctx; excess swaps to RAM)\n"
        "  --kv-fp8 0|1           Scaled FP8-E4M3 KV + indexer cache (default: 1 = 2x smaller/faster @ 1M ctx)\n"
        "  --dense-fp8 0|1        Quantize BF16 dense linear weights -> FP8 block-32 on load (default: 0)\n"
        "  --head-fp8 -1|0|1      Quantize BF16 LM-head output.weight -> FP8 block-32 (-1=follow --dense-fp8, default: -1)\n"
        "  --borrow 0|1           Lend expert-pool tail slots for T>1 prefill workspace (default: 1)\n"
        "  --cpu-threads N        AVX2 CPU cold-expert threads (default: auto)\n"
        "  --temp F               Sampling temperature (default: 1.0; 0.0 greedy)\n"
        "  --top-p F              Top-p nucleus sampling (default: 1.0)\n"
        "  --min-p F              Min-p threshold (default: 0.005)\n"
        "  --top-k N              Top-k cutoff (default: 0 = off)\n"
        "  --spec MODE            Lossless speculative decoding: auto | suffix | mtp | none (default: auto)\n"
        "  --spec-max N           Max draft tokens per verify step 1..15 (default: 5)\n"
        "  --lookup-max-t N       Max Suffix lookup verify window 1..16 (default: 12; TensorCore verify)\n"
        "  --vision 0|1           Load Pixtral/Mistral-5 vision encoder if present (default: 1)\n"
        "  --ablate F             a refusal direction GGUF projected out of every layer's residual writes;\n"
        "                           requests switch it (ablate=1 / ablate=0)\n"
        "  --ablate-default on|off on (default when --ablate is given): every request projects it; off: only ablate=1\n"
        "  --ablate-layer N         which direction.N of the file (default: its only one)\n"
        "  --ablate-scale F         projection strength (default: file's maya.ablate.scale, else 1)\n"
        "  --engram-ds-dir DIR    NemoSand Engram donor dir (DeepSeek-V4.1 safetensors + maya-ds4/tokenizer)\n"
        "  --engram-adapter DIR   NemoSand adapter bundle dir (adapter_m4mx_slot0_kv_f16.bin, gate, meta, token_map)\n"
        "  --engram-tokenizer DIR DeepSeek tokenizer dir override (vocab.json + merges.txt)\n"
        "  --engram-file PATH     Optional pre-quantized Q8_0 flat Engram sidecar (else original FP8 tables)\n"
        "  --engram-tekken PATH   NemoChonk tekken.json override (default <model>/tekken.json)\n"
        "  --engram-self-test     CPU-only Engram config/tokenizer/table check (no GPU, no server)\n"
        "  --image PATH           Attach image file (PNG/JPG/BMP/GIF) for --chat (repeatable)\n"
        "  --seed N               RNG seed (default: 42)\n"
        "  --mtp 0|1              Enable MTP speculative head (default: 0)\n"
        "  --mtp-dir PATH         External Safetensors dir supplying MTP head (e.g. for GGUF)\n"
        "  --mtp-depth K          MTP draft depth 1..5 (default: 3)\n"
        "  --dump-taps DIR        Dump FP32 layer taps & top-32 logits for parity verification\n"
        "  --bench                Run official pp/tg benchmark sweep\n"
        "  --pp CSV               Prefill lengths for --bench (default: 512,2048)\n"
        "  --tg N                 Decode tokens for --bench (default: 128)\n"
        "  --repeats N            Benchmark repeats (default: 1)\n"
        "  --serve                Run Strata engine line protocol (stdin/stdout)\n"
        "  --port N               Run OpenAI-compatible HTTP+SSE & Web UI server on port N\n"
        "  --host ADDR            Bind address for --port server (default: 127.0.0.1)\n"
        "  --web-dir PATH         Directory holding Strata Web UI static assets (auto-detect serve/web)\n"
        "  --open                 Open the Web UI URL in the default browser on startup\n"
        "  --served-model-name S  Model ID advertised by /v1/models (default: basename of --model)\n"
        "  --version              Print version\n",
        NEMOCHONK_VERSION);
}

int run_info(const std::string& model_dir) {
    NcConfig cfg;
    std::string err;
    size_t n_shards = 0, n_tensors = 0;
    const bool is_gguf = NcGgufDir::is_gguf_path(model_dir);
    if (is_gguf) {
        NcGgufDir gguf;
        if (!gguf.open(model_dir, err) || !parse_nc_config_from_gguf(gguf, cfg, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        n_shards = gguf.shard_paths().size();
        n_tensors = gguf.tensors().size();
    } else {
        if (!parse_nc_config(model_dir + "/params.json", cfg, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        SafetensorsDir st;
        if (!st.open(model_dir, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        n_shards = st.shard_paths.size();
        n_tensors = st.tensors.size();
    }
    std::printf("architecture:       MistralLarge5 / NemoChonk\n");
    std::printf("format:             %s (%zu shard(s), %zu tensors)\n",
                is_gguf ? "Native GGUF (native Strata)" : "Safetensors", n_shards, n_tensors);
    std::printf("sublayers:          %d -> %d fused blocks (%d GDP, %d DSA, %d MoE, %d Dense)\n",
                cfg.n_sublayers, cfg.num_blocks(), cfg.num_gdp_layers, cfg.num_dsa_layers,
                cfg.num_moe_layers, cfg.num_dense_layers);
    std::printf("hidden_dim:         %d (dense_ffn=%d, vocab=%d)\n", cfg.dim, cfg.hidden_dim, cfg.vocab_size);
    std::printf("wide_residual:      %d streams (max_forget=%.3f)\n", cfg.num_residuals, cfg.wide_max_forget);
    std::printf("gdp:                heads=%d, qk_dim=%d, v_dim=%d, conv_k=%d, householder=%d\n",
                cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim, cfg.gdp_conv_kernel, cfg.gdp_num_householder);
    std::printf("dsa_mqa:            q_heads=%d, kv_heads=%d, head_dim=%d, NoPE, topk=%d, idx_heads=%d, idx_dim=%d\n",
                cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.dsa_topk, cfg.dsa_n_heads, cfg.dsa_head_dim);
    std::printf("latent_shortcut_moe: experts=%d, topk=%d, latent=%d, inter=%d, scale=%.2f, clamp=%.1f\n",
                cfg.num_experts, cfg.num_experts_per_tok, cfg.expert_latent_dim, cfg.expert_hidden_dim,
                cfg.routed_scale, cfg.clamp_scale);
    std::printf("mtp:                %s (depth=%d, layers=%d, is_moe=%d, shortcut=%d)\n",
                cfg.has_mtp ? "present" : "none", cfg.mtp_depth, cfg.mtp_n_layers, (int)cfg.mtp_is_moe, (int)cfg.mtp_shortcut_moe);
    if (cfg.has_vision) {
        std::printf("vision:             present (layers=%d, dim=%d, inter=%d, heads=%d, patch=%d, merge=%d, max=%d)\n",
                    cfg.vis_layers, cfg.vis_dim, cfg.vis_inter, cfg.vis_heads,
                    cfg.vis_patch_size, cfg.vis_merge_size, cfg.vis_max_image_size);
    } else {
        std::printf("vision:             none\n");
    }
    return 0;
}

int run_serve(NcEngine& eng, const NcEngineOpts& opts) {
    const auto& cfg = eng.config();
    const auto& pl  = eng.placement();
    std::printf("INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=cuda gpus=%d blocks=%d vocab=%d chunk=%d vram_experts=%d/%d mtp=%d\n",
                pl.num_gpus, cfg.num_blocks(), cfg.vocab_size, opts.max_chunk,
                pl.total_vram_experts, pl.total_moe_experts, (int)pl.mtp_loaded);
    if (eng.ablate_active()) {
        std::printf("INFO ablate=1 ablate_default=%d\n", opts.ablate_default ? 1 : 0);
    }
    std::printf("READY %d 2\n", opts.max_ctx);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        if (line == "QUIT" || line == "EXIT") break;
        if (line.rfind("GEN ", 0) == 0) {
            std::istringstream iss(line.substr(4));
            int max_new = 128;
            iss >> max_new;
            float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
            int top_k = 0;
            uint64_t seed = 42;
            bool gen_ablate = false, gen_ablate_set = false;
            std::string tok_csv;
            std::string tok;
            while (iss >> tok) {
                if (tok.rfind("temperature=", 0) == 0) temp = std::stof(tok.substr(12));
                else if (tok.rfind("top_p=", 0) == 0) top_p = std::stof(tok.substr(6));
                else if (tok.rfind("min_p=", 0) == 0) min_p = std::stof(tok.substr(6));
                else if (tok.rfind("top_k=", 0) == 0) top_k = std::stoi(tok.substr(6));
                else if (tok.rfind("seed=", 0) == 0) seed = std::stoull(tok.substr(5));
                else if (tok.rfind("ablate=", 0) == 0) gen_ablate_set = true, gen_ablate = (std::stoi(tok.substr(7)) != 0);
                else if (tok.find('=') == std::string::npos) tok_csv = tok;
            }
            auto ids = parse_csv_ints(tok_csv);
            if (ids.empty()) { std::printf("ERR empty_prompt\n"); std::fflush(stdout); continue; }

            std::vector<uint64_t> hashes(ids.size());
            for (size_t hi = 0; hi < ids.size(); ++hi) hashes[hi] = (uint64_t)(uint32_t)ids[hi];
            int reused = eng.prepare_kv_prefix(ids.data(), (int)ids.size(), hashes.data());
            int rem = (int)ids.size() - reused;
            if (gen_ablate_set) eng.set_slot_ablate(0, gen_ablate);
            std::mt19937_64 rng(seed);
            int next_id = 0;
            std::string err;
            auto t0 = std::chrono::steady_clock::now();
            auto on_pp_prog = [&](int read_tok, int /*total_tok*/, double el_ms) {
                double tps = el_ms > 0.0 ? (1000.0 * (double)read_tok / el_ms) : 0.0;
                std::printf("PP %d %zu %.1f %.1f %d\n", reused + read_tok, ids.size(), el_ms, tps, reused);
                std::fflush(stdout);
            };
            if (!eng.forward_tokens(ids.data() + reused, rem, false, nullptr, &next_id, err,
                                    on_pp_prog, nullptr, hashes.data() + reused)) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
            if (temp > 0.0f) {
                if (!eng.sample_last_logits_gpu(temp, top_p, min_p, top_k, rng, next_id, err)) {
                    std::printf("ERR %s\n", err.c_str());
                    std::fflush(stdout);
                    continue;
                }
            }
            eng.save_kv_checkpoint();
            auto t1 = std::chrono::steady_clock::now();
            double pp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            double pp_tps = pp_ms > 0.0 ? (1000.0 * (double)rem / pp_ms) : 0.0;
            std::printf("PP %zu %zu %.1f %.1f %d\n", ids.size(), ids.size(), pp_ms, pp_tps, reused);
            std::fflush(stdout);

            NcSpecSession spec(eng, opts);
            spec.seed_prompt(ids, cfg);
            spec.seed_token(next_id);

            int gen_cnt = 0;
            auto tg0 = std::chrono::steady_clock::now();
            bool eos_hit = false;
            while (gen_cnt < max_new) {
                std::printf("T %d\n", next_id);
                std::fflush(stdout);
                gen_cnt++;
                if (next_id == TekkenTokenizer::ID_EOS) { eos_hit = true; break; }
                if (gen_cnt >= max_new) break;
                std::vector<int> step_toks;
                if (!spec.step(eng, next_id, max_new - gen_cnt, temp, top_p, min_p, top_k, rng, step_toks, err)) {
                    std::printf("ERR %s\n", err.c_str());
                    std::fflush(stdout);
                    break;
                }
                bool stop = false;
                for (size_t si = 0; si < step_toks.size(); ++si) {
                    int tid = step_toks[si];
                    if (si + 1 < step_toks.size()) {
                        std::printf("T %d\n", tid);
                        std::fflush(stdout);
                        gen_cnt++;
                        if (tid == TekkenTokenizer::ID_EOS || gen_cnt >= max_new) { eos_hit = eos_hit || tid == TekkenTokenizer::ID_EOS; stop = true; break; }
                    } else {
                        next_id = tid;
                    }
                }
                if (stop) break;
            }
            eng.save_kv_checkpoint();
            auto tg1 = std::chrono::steady_clock::now();
            double tg_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
            std::printf("DONE %d %zu %.1f %.1f %s 0 0 %d 0 0\n", gen_cnt, ids.size(), pp_ms, tg_ms,
                        eos_hit ? "stop" : "length", reused);
            std::fflush(stdout);
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    NcEngineOpts opts;
    std::string chat_msg, system_msg, prompt_txt, ids_csv;
    std::vector<std::string> chat_images;
    std::string reasoning_effort = "max";
    std::string pp_csv = "512,2048";
    int gen_n = 4096;
    bool gen_set = false;
    int bench_tg = 128;
    int bench_repeats = 1;
    int num_gpus_flag = -1;
    float temp = 1.0f, top_p = 1.0f, min_p = 0.005f;
    int top_k = 0;
    uint64_t seed = 42;
    bool do_info = false, do_bench = false, do_serve = false, do_engram_self_test = false;
    NcHttpServerConfig http_cfg;
    int http_port = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--version") { std::printf("strata-nemochonk %s\n", NEMOCHONK_VERSION); return 0; }
        else if (a == "--info") do_info = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--engram-self-test") do_engram_self_test = true;
        else if (a == "--serve") do_serve = true;
        else if (a == "--port") http_port = std::atoi(nx().c_str());
        else if (a == "--host") http_cfg.host = nx();
        else if (a == "--web-dir") http_cfg.web_dir = nx();
        else if (a == "--open") http_cfg.open_browser = true;
        else if (a == "--served-model-name") http_cfg.served_model_name = nx();
        else if (a == "--model") opts.model_dir = nx();
        else if (a == "--chat") chat_msg = nx();
        else if (a == "--system") system_msg = nx();
        else if (a == "--reasoning") reasoning_effort = nx();
        else if (a == "--prompt") prompt_txt = nx();
        else if (a == "--ids") ids_csv = nx();
        else if (a == "--gen") { gen_n = std::atoi(nx().c_str()); gen_set = true; }
        else if (a == "--gpus") num_gpus_flag = std::atoi(nx().c_str());
        else if (a == "--gpu-ids") opts.gpu_ids = parse_csv_ints(nx());
        else if (a == "--peer-device") opts.peer_device = std::atoi(nx().c_str());
        else if (a == "--peer-direct") opts.peer_direct_signal = std::atoi(nx().c_str());
        else if (a == "--split") opts.split_block = std::atoi(nx().c_str());
        else if (a == "--splits") opts.split_blocks = parse_csv_ints(nx());
        else if (a == "--ctx") opts.max_ctx = std::atoi(nx().c_str());
        else if (a == "--chunk") opts.max_chunk = std::atoi(nx().c_str());
        else if (a == "--vram-experts-gb") opts.vram_experts_cap_gib = std::atof(nx().c_str());
        else if (a == "--vram-reserve-gb") opts.vram_reserve_gib = std::atof(nx().c_str());
        else if (a == "--promote") opts.promote_thresh = std::atoi(nx().c_str());
        else if (a == "--eprof") opts.eprof = (std::atoi(nx().c_str()) != 0);
        else if (a == "--overlap") opts.shortcut_overlap = (std::atoi(nx().c_str()) != 0);
        else if (a == "--parallel") opts.parallel_slots = std::max(1, std::min(16, std::atoi(nx().c_str())));
        else if (a == "--kv-pool-tokens") opts.kv_pool_tokens = std::max(256, std::atoi(nx().c_str()));
        else if (a == "--kv-fp8") opts.kv_fp8 = (std::atoi(nx().c_str()) != 0);
        else if (a == "--kv-wht4") opts.kv_wht4 = (std::atoi(nx().c_str()) != 0);
        else if (a == "--dense-fp8") opts.dense_fp8 = (std::atoi(nx().c_str()) != 0);
        else if (a == "--head-fp8") { int v = std::atoi(nx().c_str()); opts.head_fp8 = (v < 0) ? -1 : (v ? 1 : 0); }
        else if (a == "--borrow") opts.borrow = (std::atoi(nx().c_str()) != 0);
        else if (a == "--cpu-threads") opts.cpu_threads = std::atoi(nx().c_str());
        else if (a == "--temp") temp = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-p") top_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--min-p") min_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-k") top_k = std::atoi(nx().c_str());
        else if (a == "--seed") seed = std::stoull(nx().c_str());
        else if (a == "--mtp") opts.load_mtp = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mtp-dir") { opts.mtp_dir = nx(); opts.load_mtp = true; }
        else if (a == "--mtp-depth") opts.mtp_depth = std::atoi(nx().c_str());
        else if (a == "--dflash2") { opts.dflash2_dir = nx(); opts.load_dflash2 = !opts.dflash2_dir.empty(); }
        else if (a == "--dflash2-depth") opts.dflash2_depth = std::max(1, std::min(15, std::atoi(nx().c_str())));
        else if (a == "--dflash2-fp8") { int v = std::atoi(nx().c_str()); opts.dflash2_fp8 = (v < 0) ? -1 : (v ? 1 : 0); }
        else if (a == "--dflash2-l4-ctx") opts.dflash2_l4_ctx = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--dflash2-cb-q4") { int v = std::atoi(nx().c_str()); opts.dflash2_cb_q4 = (v < 0) ? -1 : (v ? 1 : 0); }
        else if (a == "--spec") opts.spec_mode = nx();
        else if (a == "--spec-max") opts.spec_max_draft = std::max(0, std::min(15, std::atoi(nx().c_str())));
        else if (a == "--lookup-max-t") opts.lookup_max_t = std::max(1, std::min(16, std::atoi(nx().c_str())));
        else if (a == "--vision") opts.enable_vision = (std::atoi(nx().c_str()) != 0);
        else if (a == "--ablate") opts.ablate_file = nx();
        else if (a == "--ablate-default") { std::string v = nx(); opts.ablate_default = (v == "on"); if (v != "on" && v != "off") { std::fprintf(stderr, "--ablate-default needs on or off\n"); return 2; } }
        else if (a == "--ablate-layer") opts.ablate_layer = std::atoi(nx().c_str());
        else if (a == "--ablate-scale") opts.ablate_scale = std::atof(nx().c_str());
        else if (a == "--engram-ds-dir") opts.engram_ds_dir = nx();
        else if (a == "--engram-adapter") opts.engram_adapter_dir = nx();
        else if (a == "--engram-tokenizer") opts.engram_tokenizer_dir = nx();
        else if (a == "--engram-file") opts.engram_file = nx();
        else if (a == "--engram-tekken") opts.engram_tekken_json = nx();
        else if (a == "--image") chat_images.push_back(nx());
        else if (a == "--dump-taps") opts.dump_taps_dir = nx();
        else if (a == "--pp") pp_csv = nx();
        else if (a == "--tg") bench_tg = std::atoi(nx().c_str());
        else if (a == "--repeats") bench_repeats = std::atoi(nx().c_str());
        else { std::fprintf(stderr, "Unknown argument: %s\n", a.c_str()); print_usage(); return 2; }
    }

    if (do_engram_self_test) {
        NcEngramConfig ecfg = nc_engram_config_from_env(opts.model_dir,
                                                        opts.engram_ds_dir,
                                                        opts.engram_adapter_dir,
                                                        opts.engram_tokenizer_dir,
                                                        opts.engram_file,
                                                        opts.engram_tekken_json);
        ecfg.enabled = true;
        std::vector<std::string> _texts;
        std::string rep, eerr;
        if (!nc_engram_cpu_self_test(ecfg, _texts, rep, eerr)) {
            std::fprintf(stderr, "ENGRAM SELF-TEST FAILED: %s\n", eerr.c_str());
            return 1;
        }
        std::fputs(rep.c_str(), stdout);
        return 0;
    }

    if (opts.model_dir.empty()) {
        std::fprintf(stderr, "ERROR: --model DIR is required\n");
        print_usage();
        return 2;
    }
    if (do_info) return run_info(opts.model_dir);

    if (num_gpus_flag > 0) {
        opts.gpu_ids.clear();
        for (int g = 0; g < num_gpus_flag; ++g) opts.gpu_ids.push_back(g);
    }

    // Load tokenizer when needed
    TekkenTokenizer tok;
    std::string err;
    if (!do_serve && (http_port > 0 || do_bench || !chat_msg.empty() || !prompt_txt.empty() || gen_n > 0)) {
        auto tt0 = std::chrono::steady_clock::now();
        if (!tok.load_auto(opts.model_dir, err)) {
            std::fprintf(stderr, "ERROR loading tokenizer: %s\n", err.c_str());
            return 1;
        }
        double ts = std::chrono::duration<double>(std::chrono::steady_clock::now() - tt0).count();
        std::fprintf(stderr, "[nc] Tekken v15 tokenizer loaded (%d vocab) in %.2fs\n", tok.vocab_size, ts);
    }

    if (opts.parallel_slots <= 0) {
        opts.parallel_slots = (http_port > 0) ? 8 : 1;
    }

    NcEngine eng;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "ERROR loading engine: %s\n", err.c_str());
        return 1;
    }

    if (!opts.ablate_file.empty()) {
        if (!eng.set_ablate(opts.ablate_file, opts.ablate_layer, opts.ablate_scale, opts.ablate_default, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
    }

    if (do_serve) return run_serve(eng, opts);
    if (http_port > 0) {
        http_cfg.port = http_port;
        if (http_cfg.web_dir.empty()) {
            for (const char* cand : {"serve/web", "./serve/web", "../serve/web"}) {
                if (std::filesystem::exists(std::filesystem::path(cand) / "index.html")) {
                    http_cfg.web_dir = cand;
                    break;
                }
            }
        }
        http_cfg.default_reasoning_effort = reasoning_effort;
        http_cfg.default_temp = temp;
        http_cfg.default_top_p = top_p;
        http_cfg.default_min_p = min_p;
        http_cfg.default_top_k = top_k;
        http_cfg.default_seed = seed;
        http_cfg.default_max_tokens = gen_set ? gen_n : 0;
        g_stop_http.store(false, std::memory_order_release);
        install_shutdown_signals();
        int rc = run_openai_http_server(eng, tok, opts, http_cfg, sample_logits, &g_stop_http);
        eng.flush_expert_profile(true);
        return rc;
    }

    if (do_bench) {
        auto pp_lens = parse_csv_ints(pp_csv);
        std::printf("\n| Mode | GPUs | Prompt (tok) | Gen (tok) | pp (tok/s) | tg (tok/s) | VRAM Hit%% | Promotes |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");

        // Build deterministic realistic English+code token sequence so MoE routing & MTP acceptance match real workloads
                std::string seed_text =
            "A hybrid Mixture-of-Experts language model combines linear-time Gated Delta Product recurrence layers "
            "with periodic DeepSeek Sparse Attention layers and latent routed experts quantized in OCP MXFP4. "
            "During inference on multi-GPU workstations, hot experts stay pinned in GPU VRAM while cold experts "
            "execute on multi-threaded AVX2 CPU cores overlapped with the mixer block. "
            "def fibonacci(n: int) -> int:\n"
            "    a, b = 0, 1\n"
            "    for _ in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a\n\n";
        std::vector<int> unit = tok.encode_plain(seed_text);
        if (unit.empty()) unit = {1500, 1600, 1700, 1800};
        std::vector<int> tail = tok.encode_plain(
            "Summarize the architecture and write a concise Python implementation of binary search.");
        auto make_prompt = [&](int pp_n) {
            std::vector<int> pr;
            pr.reserve((size_t)pp_n + 64);
            pr.push_back(TekkenTokenizer::ID_BOS);
            pr.push_back(TekkenTokenizer::ID_INST);
            while ((int)pr.size() + (int)tail.size() + 1 < pp_n) {
                pr.insert(pr.end(), unit.begin(), unit.end());
            }
            pr.resize((size_t)std::max(2, pp_n - (int)tail.size() - 1));
            pr.insert(pr.end(), tail.begin(), tail.end());
            pr.push_back(TekkenTokenizer::ID_INST_END);
            if ((int)pr.size() > pp_n) pr.resize((size_t)pp_n);
            return pr;
        };

        for (int pp_n : pp_lens) {
            if (pp_n + bench_tg > opts.max_ctx) {
                std::fprintf(stderr, "[bench] skipping pp=%d + tg=%d > ctx=%d\n", pp_n, bench_tg, opts.max_ctx);
                continue;
            }
            auto cur_prompt = make_prompt(pp_n);
            for (int rep = 0; rep < bench_repeats; ++rep) {
                eng.reset_state();
                eng.reset_stats();
                int next_id = 0;
                auto t0 = std::chrono::steady_clock::now();
                if (!eng.forward_tokens(cur_prompt.data(), pp_n, false, nullptr, &next_id, err)) {
                    std::fprintf(stderr, "BENCH ERROR (pp): %s\n", err.c_str());
                    return 1;
                }
                auto t1 = std::chrono::steady_clock::now();
                double pp_s = std::chrono::duration<double>(t1 - t0).count();
                double pp_tps = (double)pp_n / pp_s;

                eng.reset_stats();
                NcSpecSession spec(eng, opts);
                spec.seed_prompt(cur_prompt, eng.config());
                spec.seed_token(next_id);
                std::mt19937_64 bench_rng(seed + (uint64_t)rep);
                uint64_t spec_drafted = 0, spec_accepted = 0, spec_steps = 0;
                auto tg0 = std::chrono::steady_clock::now();
                int generated = 0;
                while (generated < bench_tg) {
                    if (next_id == TekkenTokenizer::ID_EOS) next_id = 1500 + (generated % 5000);
                    std::vector<int> step_toks;
                    NcSpecStepInfo si{};
                    if (!spec.step(eng, next_id, bench_tg - generated, 0.0f, 1.0f, 0.005f, 0,
                                   bench_rng, step_toks, err, &si)) {
                        std::fprintf(stderr, "BENCH ERROR (tg): %s\n", err.c_str());
                        return 1;
                    }
                    if (si.used_spec) {
                        spec_steps++;
                        spec_drafted += (uint64_t)si.drafted;
                        spec_accepted += (uint64_t)si.accepted;
                    }
                    generated += (int)step_toks.size();
                    next_id = step_toks.back();
                }
                auto tg1 = std::chrono::steady_clock::now();
                double tg_s = std::chrono::duration<double>(tg1 - tg0).count();
                double tg_tps = (double)generated / tg_s;

                const auto& st = eng.stats();
                double hit_pct = st.total_expert_lookups > 0
                    ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
                const char* mode_lbl = "Base";
                if (spec.active()) {
                    if (spec.suffix_enabled() && spec.mtp_enabled()) mode_lbl = "Suffix+MTP";
                    else if (spec.mtp_enabled()) mode_lbl = "MTP";
                    else mode_lbl = "Suffix";
                }
                std::printf("| %s | %d | %d | %d | %.2f | %.2f | %.1f%% | %llu |\n",
                            mode_lbl,
                            eng.placement().num_gpus, pp_n, generated, pp_tps, tg_tps, hit_pct,
                            (unsigned long long)st.lru_promotions);
                if (spec_steps > 0) {
                    std::fprintf(stderr, "[nc] Spec: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                                 (unsigned long long)spec_accepted, (unsigned long long)spec_drafted,
                                 100.0 * (double)spec_accepted / std::max<double>(1.0, (double)spec_drafted),
                                 (double)(spec_accepted + spec_steps) / (double)spec_steps);
                }
                std::fflush(stdout);
            }
            if (opts.parallel_slots > 1 && (int64_t)opts.parallel_slots * (pp_n + bench_tg) <= opts.max_ctx * 16LL) {
                const int B = opts.parallel_slots;
                eng.reset_state();
                eng.reset_stats();
                std::vector<int> cur_toks((size_t)B, 0);
                std::vector<std::mt19937_64> rngs((size_t)B);
                for (int s = 0; s < B; ++s) rngs[(size_t)s].seed(seed + (uint64_t)s);
                auto bp0 = std::chrono::steady_clock::now();
                for (int s = 0; s < B; ++s) {
                    if (!eng.forward_slot_tokens(s, cur_prompt.data(), pp_n, false, nullptr, &cur_toks[(size_t)s], err)) {
                        std::fprintf(stderr, "BENCH ERROR (batch pp slot %d): %s\n", s, err.c_str());
                        return 1;
                    }
                }
                auto bp1 = std::chrono::steady_clock::now();
                double bpp_tps = (double)(B * pp_n) / std::max(1e-9, std::chrono::duration<double>(bp1 - bp0).count());

                eng.reset_stats();
                std::vector<NcBatchStepItem> items((size_t)B);
                auto btg0 = std::chrono::steady_clock::now();
                for (int g = 0; g < bench_tg; ++g) {
                    for (int s = 0; s < B; ++s) {
                        if (cur_toks[(size_t)s] == TekkenTokenizer::ID_EOS) cur_toks[(size_t)s] = 1500 + ((s + g) % 5000);
                        items[(size_t)s] = {s, cur_toks[(size_t)s], 0.0f, 1.0f, 0.005f, 0, &rngs[(size_t)s]};
                    }
                    std::vector<int> nxts;
                    if (!eng.step_batch_slots(items, nxts, err)) {
                        std::fprintf(stderr, "BENCH ERROR (batch tg step %d): %s\n", g, err.c_str());
                        return 1;
                    }
                    cur_toks = std::move(nxts);
                }
                auto btg1 = std::chrono::steady_clock::now();
                double btg_s = std::chrono::duration<double>(btg1 - btg0).count();
                double btg_tps = (double)(B * bench_tg) / std::max(1e-9, btg_s);
                const auto& bst = eng.stats();
                double bhit = bst.total_expert_lookups > 0
                    ? (100.0 * (double)(bst.vram_expert_hits + bst.peer_expert_hits) / (double)bst.total_expert_lookups) : 0.0;
                std::printf("| Batch x%d | %d | %d | %d | %.2f | %.2f (%.2f/req) | %.1f%% | %llu |\n",
                            B, eng.placement().num_gpus, pp_n, B * bench_tg, bpp_tps,
                            btg_tps, btg_tps / B, bhit, (unsigned long long)bst.lru_promotions);
                std::fflush(stdout);
            }
        }
        return 0;
    }

    // Build prompt token IDs (+ optional multimodal image embeddings)
    std::vector<int> prompt_ids;
    std::vector<uint64_t> prompt_hashes;
    std::vector<NcEncodedImage> enc_images;
    if (!ids_csv.empty()) {
        prompt_ids = parse_csv_ints(ids_csv);
    } else if (!chat_msg.empty() || !chat_images.empty()) {
        std::vector<TekkenTokenizer::ChatMessage> msgs;
        if (!system_msg.empty()) {
            TekkenTokenizer::ChatMessage sm;
            sm.role = "system";
            sm.content = system_msg;
            msgs.push_back(std::move(sm));
        }
        TekkenTokenizer::ChatMessage um;
        um.role = "user";
        um.content = chat_msg;
        for (const auto& img_path : chat_images) {
            if (!eng.placement().vision_loaded) {
                std::fprintf(stderr, "ERROR: --image passed but vision encoder is not loaded (--vision 0 or text-only model)\n");
                return 2;
            }
            NcVisionImage vimg;
            if (!NcVisionEncoder::preprocess_image_file(img_path, eng.config(), vimg, err)) {
                std::fprintf(stderr, "ERROR preprocessing image %s: %s\n", img_path.c_str(), err.c_str());
                return 1;
            }
            NcEncodedImage eimg;
            if (!eng.encode_image(vimg, eimg, err)) {
                std::fprintf(stderr, "ERROR encoding image %s: %s\n", img_path.c_str(), err.c_str());
                return 1;
            }
            TekkenTokenizer::ContentPart pt;
            pt.is_image = true;
            pt.image_tokens = eimg.token_ids;
            pt.image_hash = eimg.content_hash;
            um.parts.push_back(std::move(pt));
            enc_images.push_back(std::move(eimg));
        }
        if (!um.parts.empty() && !chat_msg.empty()) {
            TekkenTokenizer::ContentPart tp;
            tp.is_image = false;
            tp.text = chat_msg;
            um.parts.push_back(std::move(tp));
        }
        msgs.push_back(std::move(um));
        prompt_ids = tok.encode_chat_v15_messages(msgs, reasoning_effort, &prompt_hashes);
    } else if (!prompt_txt.empty()) {
        prompt_ids.push_back(TekkenTokenizer::ID_BOS);
        auto e = tok.encode_plain(prompt_txt);
        prompt_ids.insert(prompt_ids.end(), e.begin(), e.end());
    } else {
        std::fprintf(stderr, "ERROR: provide --chat, --prompt, --ids, --bench, or --serve\n");
        return 2;
    }

    std::fprintf(stderr, "[nc] Prompt tokens (%zu%s):", prompt_ids.size(),
                 enc_images.empty() ? "" : ", multimodal");
    for (size_t i = 0; i < std::min<size_t>(24, prompt_ids.size()); ++i) std::fprintf(stderr, " %d", prompt_ids[i]);
    if (prompt_ids.size() > 24) std::fprintf(stderr, " ...");
    std::fprintf(stderr, "\n");

    std::mt19937_64 rng(seed);
    std::vector<float> logits;
    int next_id = 0;
    const bool need_full_logits = !opts.dump_taps_dir.empty();

    auto t_pp0 = std::chrono::steady_clock::now();
    if (!eng.forward_tokens(prompt_ids.data(), (int)prompt_ids.size(), need_full_logits,
                            need_full_logits ? &logits : nullptr, &next_id, err,
                            {}, enc_images.empty() ? nullptr : &enc_images,
                            prompt_hashes.empty() ? nullptr : prompt_hashes.data())) {
        std::fprintf(stderr, "ERROR in prefill: %s\n", err.c_str());
        return 1;
    }
    auto t_pp1 = std::chrono::steady_clock::now();
    double pp_s = std::chrono::duration<double>(t_pp1 - t_pp0).count();

    if (!opts.dump_taps_dir.empty() && !logits.empty()) {
        std::vector<std::pair<float, int>> top;
        top.reserve(logits.size());
        for (int i = 0; i < (int)logits.size(); ++i) top.push_back({logits[(size_t)i], i});
        std::partial_sort(top.begin(), top.begin() + 32, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::ofstream ofs(opts.dump_taps_dir + "/logits_top32.txt");
        for (int i = 0; i < 32; ++i) {
            ofs << i << "\t" << top[(size_t)i].second << "\t" << top[(size_t)i].first
                << "\t" << tok.decode_token(top[(size_t)i].second, true) << "\n";
        }
        std::ofstream lbin(opts.dump_taps_dir + "/last_logits.bin", std::ios::binary);
        lbin.write(reinterpret_cast<const char*>(logits.data()), (std::streamsize)(logits.size() * sizeof(float)));
        std::fprintf(stderr, "[nc] Dumped parity taps + top-32 logits to %s\n", opts.dump_taps_dir.c_str());
    }

    if (temp > 0.0f) {
        if (need_full_logits) {
            next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);
        } else if (!eng.sample_last_logits_gpu(temp, top_p, min_p, top_k, rng, next_id, err)) {
            std::fprintf(stderr, "ERROR in prefill sampling: %s\n", err.c_str());
            return 1;
        }
    }

    NcSpecSession spec(eng, opts);
    spec.seed_prompt(prompt_ids, eng.config());
    spec.seed_token(next_id);

    eng.reset_stats();
    uint64_t spec_drafted = 0, spec_accepted = 0, spec_steps = 0;
    auto t_tg0 = std::chrono::steady_clock::now();
    int gen_cnt = 0;
    std::vector<int> gen_ids;
    while (gen_cnt < gen_n) {
        gen_ids.push_back(next_id);
        std::string piece = tok.decode_token(next_id, false);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
        gen_cnt++;
        if (next_id == TekkenTokenizer::ID_EOS) break;
        if (gen_cnt >= gen_n) break;

        std::vector<int> step_toks;
        NcSpecStepInfo si{};
        if (!spec.step(eng, next_id, gen_n - gen_cnt, temp, top_p, min_p, top_k, rng, step_toks, err, &si)) {
            std::fprintf(stderr, "\nERROR in decode: %s\n", err.c_str());
            return 1;
        }
        if (si.used_spec) {
            spec_steps++;
            spec_drafted += (uint64_t)si.drafted;
            spec_accepted += (uint64_t)si.accepted;
        }
        for (size_t si_i = 0; si_i + 1 < step_toks.size() && gen_cnt < gen_n; ++si_i) {
            int tid = step_toks[si_i];
            gen_ids.push_back(tid);
            std::string sp = tok.decode_token(tid, false);
            std::fwrite(sp.data(), 1, sp.size(), stdout);
            std::fflush(stdout);
            gen_cnt++;
            if (tid == TekkenTokenizer::ID_EOS) { next_id = tid; break; }
        }
        if (next_id == TekkenTokenizer::ID_EOS || gen_cnt >= gen_n) break;
        next_id = step_toks.back();
    }
    auto t_tg1 = std::chrono::steady_clock::now();
    double tg_s = std::chrono::duration<double>(t_tg1 - t_tg0).count();

    const auto& st = eng.stats();
    double hit_pct = st.total_expert_lookups > 0
        ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
    std::fprintf(stderr, "\n[nc] pp: %zu tok in %.3fs (%.2f tok/s) | tg: %d tok in %.3fs (%.2f tok/s) | VRAM expert hits: %.1f%% (%llu/%llu, promos=%llu)\n",
                 prompt_ids.size(), pp_s, (double)prompt_ids.size() / std::max(pp_s, 1e-9),
                 gen_cnt, tg_s, (double)std::max(0, gen_cnt - 1) / std::max(tg_s, 1e-9),
                 hit_pct, (unsigned long long)(st.vram_expert_hits + st.peer_expert_hits),
                 (unsigned long long)st.total_expert_lookups,
                 (unsigned long long)st.lru_promotions);
    if (spec_steps > 0) {
        std::fprintf(stderr, "[nc] Spec: accepted=%llu/%llu (%.1f%%, %.2f tok/step) | draft=%.2f ms/st verify=%.2f ms/st\n",
                     (unsigned long long)spec_accepted, (unsigned long long)spec_drafted,
                     100.0 * (double)spec_accepted / std::max<double>(1.0, (double)spec_drafted),
                     (double)(spec_accepted + spec_steps) / (double)spec_steps,
                     st.mtp_draft_ms / (double)std::max<uint64_t>(1, st.mtp_steps),
                     st.mtp_verify_ms / (double)std::max<uint64_t>(1, st.mtp_steps));
    }
    return 0;
}
