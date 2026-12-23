# NemoChonk-Flash-422B-A24B 1M — Architecture, Placement, Tuning & Research Progress

> **Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607))** — [`gopinath87607/fast-multi-gpu-cpu-maya`](https://github.com/gopinath87607/fast-multi-gpu-cpu-maya). All measurements, harnesses and tuning experiments in this document were produced by Gopi (`@gopinath87607`).

Chart: [`nemochonk-flash-progress.svg`](nemochonk-flash-progress.svg) (open in a browser).

Verified on `2× RTX 3060 12 GB (PCIe Gen3 x16) + 2× RTX 5060 8 GB (PCIe Gen3 x8)` + dual Xeon E5-2680 v4 (28 physical / 56 logical CPUs across NUMA nodes 0–1), `1M` context (`--ctx 1048576 --kv-fp8 1 --dense-fp8 1 --borrow 1`), 8 HTTP slots, `kv_pool_tokens=1048576`. Repo-code prompts, `temperature=0`, `seed=1`, `reasoning_effort=none`, 64 generated tokens unless noted. DeepSeek config/code remain frozen at `c1aa1b19e`.

Checkpoint: `TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300` (`196 GB`, derived from `mistralai/NemoChonk-Flash-422B-A24B-Preview`, base revision `418b84aa0a1f4c912fe220f544f515a44b259389`). Upstream attribution: Mistral 5 NemoChonk Preview / Mistral 5 Ecosystem Open-Weight License, and the TTGAI checkpoint build (`ml5_mxfp4_pruned_v1`).

## Final config and code changes

`nemochonk-flash-422b-1m.json`:
- **Architecture-aware GPU order**: `gpu: [2, 1, 0, 3]` with explicit `--splits 11,10,14,17`:
  - GPU 2 (5060 8 GB) blocks 0–10 (6 MoE, 2 DSA, 2 Dense, 2 NONE)
  - GPU 1 (5060 8 GB) blocks 11–20 (8 MoE, 3 DSA, 2 NONE)
  - GPU 0 (3060 12 GB) blocks 21–34 (11 MoE, 3 DSA, 3 NONE)
  - GPU 3 (3060 12 GB) blocks 35–51 (11 MoE, 4 DSA, 2 Dense, 4 NONE; last GPU + LM head)
  Both 8 GB 5060 cards carry only the pruned early layers; both 12 GB 3060 cards carry the heavy late layers and last-GPU head.
- `--chunk 4096`, **`STRATA_NC_PIPE_CHUNK=4096`** (avoids the default 2048-token wavefront duplication for 2K–4K prompts), `--vram-reserve-gb 0.25`, `--promote 0` (static warm `.nc_eprof` placement; zero duplicate host copy), `--borrow 1`, `--kv-fp8 1 --dense-fp8 1 --head-fp8 -1`, `--vision 1` (lazy ViT load), `--mtp 0`, `--spec auto --lookup-max-t 16 --spec-max 15`, unlimited reasoning/sampling defaults.
- **Scheduler**: `STRATA_NC_SCHED=mix`, `STRATA_NC_MIX_T=4096` (cached decode overlaps a full 4K prefill).
- **CPU/NUMA**: `STRATA_NC_NUMA_INTERLEAVE=2` (both-socket interleaved host arenas + global 54-thread CPU pool; `numa_bind=0, numa_il=1`; 26 prefill physical threads), `STRATA_NC_PIN_HOST=0`, `STRATA_NC_MOE_TASK_CAP=8192`, `STRATA_NC_BATCH_MTP=0`. Idle stays at `0.10–0.38%` system busy / `~0.3–0.4%` of one engine core despite fast active decode.
- `nemochonk-flash-422b-1m-lowcpu.json`: same config without `STRATA_NC_NUMA_INTERLEAVE=2` (per-NUMA local pools); ~1.5× lower active CPU, ~7–14% slower decode/mixed walls.

Code changes:
- **Fused wide-residual kernels** (`src/nemochonk/nc_kernels.cu`, inspired by Mistral vLLM's `wide_reads`):
  - `nc_wide_read2_rmsnorm`: single pass over the 3 FP32 residual streams computes both mixer and MoE-shortcut RMSNorm reads (used on all 36 MoE blocks; eliminates one full stream read and kernel launch per MoE block).
  - `nc_wide_write_read_rmsnorm`: combines a sublayer wide write + FFN RMSNorm read (eliminates a stream read/launch on 40 Dense/MoE blocks; used in T=1 CUDA graph, prefill, batched and mixed paths).
  - `nc_unit_test` verifies both are **bit-exact** vs separate calls; `ptxas`: 64 / 48 registers, 0 spills, 32–64 B smem.
- **Cost-aware DP splitter fix** (`compute_block_splits_cost_aware`): passes per-last-GPU prefill/scratch workspace estimates (`is_last_gpu=true`, MTP scratch) instead of assuming a non-last GPU; prevents auto-split from assigning a block count that falls back to full prefill workspace and leaves 0 expert slots on a tight 8/12 GB last GPU.
- Explicit split + GPU order give all 4 GPUs active `borrow` (52/36/16/16 tail slots) and **1,450 / 18,432 (7.9%)** VRAM expert slots (baseline 1,178 = 6.4%, **+23%**).
- **Global wavefront prefill subpools**: in `STRATA_NC_NUMA_INTERLEAVE=2` global mode, `sync_and_dispatch_moe` now uses disjoint per-GPU prefill subpools only when `lock_cpu_pool` (concurrent wavefront stages) is active; sequential short/mixed prefill and decode keep the full 54-thread global pool. This restores concurrent CPU cold-expert offload across all 4 GPU stages during long wavefront prefill without sacrificing decode speed.
- **Suffix lookup token-EMA windowing** (`src/nemochonk/nc_spec.hpp`): in addition to `SuffixDrafter` (trigram index, 4 ways, min match 3, up to 15 drafts / 16-row verify) + `DraftPolicy`, `NcSpecSession` now tracks each window size's observed committed tokens `(accepted + 1)` and picks the window maximizing measured tokens/ms vs plain decode. The old geometric-survival estimate underestimated correlated copy acceptance and picked conservative 5–8-row windows; the EMA policy finds better windows while keeping low-acceptance windows off. Lossless (only verification window sizing changes), zero extra RAM/VRAM. Optional `STRATA_NC_SPEC_MARGIN` / `STRATA_NC_SPEC_TUNE_FILE` override policy constants during tuning; canonical config sets neither.
- **MTP KV-only prefill catch-up**: `run_mtp_batch(..., out_h=nullptr)` now skips the MTP router/routed+shared MoE/FFN/residual work and only fills the MTP DSA KV cache, preserving exact draft predictions while removing unnecessary MTP expert work from prompt prefill and suffix-verify catch-up. (Canonical Flash config keeps `--mtp 0`; useful when testing/enabling optional MTP.)

## Architecture & layer map

Model (`params.json`): MistralLarge5 / NemoChonk Flash, hidden 5632, 92 sublayers fused into **52 blocks** by `hybrid_layer_pattern`, vocab 262,144, `max_position_embeddings=1048576`, 32 Q / 1 KV heads, DSA head_dim 256 NoPE top-2048 with **8 indexer heads**, wide residual 3 streams (`max_forget=0.1`), GDP (`40` qk/v heads, 3 Householder steps, conv kernel 4, decay lower bound `-20.0`, softplus + `-exp(A_log)`), MoE (`512` experts, top-10 + 1 shared expert, `latent=1536`, `inter=7168` full / pruned early widths, Clamped-ReLU²(tanh clamp `16.0`), `NORMALIZED_SIGMOID` routing in **logit bias space**, `routed_scale=3.16`), 30-layer BF16 Pixtral vision encoder, and a 6.1 GiB MTP `k=3` head (`1` layer, 512 untrimmed routed experts).

| Blocks | Type | Notes |
|---|---|---|
| 0, 1, 50, 51 | GDP + Dense FFN | outer blocks; block 51 on last GPU |
| 2, 6, 10, 14, 18, 22, 26, 31, 35, 39, 43, 47 | GDP, FFN NONE | 12 mixer-only blocks |
| 3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48 | DSA MQA + MoE | all 12 DSA layers have `sharing=full` indexer; FP8 KV |
| other 20 blocks | GDP + MoE | 36 MoE blocks total (12 DSA MoE + 24 GDP MoE) |

`mxfp4_pruned_experts` (`ml5_mxfp4_pruned_v1`, single 128-aligned bucket) pruned widths on 16 early blocks: blocks `3:2560, 4:5248, 5:6144, 7:1920, 8:5760, 9:1792, 11:4224, 12:2304, 13:3712, 15:3328, 16:3072, 17:4224, 19:6656, 20:6656, 21:6272, 23:7040`; all late blocks and MTP experts stay `512×7168`. Shared expert always uses full `7168`.

## Final validation tables

### Prefill — fresh prompts, single request

| Prompt tokens | Baseline prefill | Final prefill | Gain | Final tok/s |
|---:|---:|---:|---:|---:|
| 567 | 12.45 s | **6.16 s** | **−50.5%** | **92.1** |
| 1,168 | 11.34 s | **10.02 s** | **−11.7%** | **117.9** |
| 3,225 | 16.27 s | 17.13 s | +5.3% (flat / noise) | 189.5 |
| 10,582 | 33.16 s | **33.32 s** | +0.5% (parity) | **318.7** |

Baseline = `burst PREFILL_Q=1024`, auto split `11/18/15/8` on order `[2,3,0,1]`, reserve 0.35 GB, no fused wide ops. Final = `mix MIX_T=4096`, `PIPE_CHUNK=4096`, split `11,10,14,17` on `[2,1,0,3]`, reserve 0.25 GB, `NUMA_INTERLEAVE=2` + global wavefront prefill subpools, fused wide ops. `PIPE_CHUNK=4096` avoids the baseline regression for 2,049–4,096-token prompts (baseline 3,225-token prompt takes 16.27 s because default pipe chunk 2048 duplicates expert streaming). Note: without the global wavefront prefill subpool fix, 10,582-token prefill regressed to 38.92 s (`271.9 tok/s`) because all wavefront GPU stages shared one global CPU pool; the fix restored 33.32 s (`318.7 tok/s`) while preserving the decode/mixed gains.

### Decode and mixed concurrency suite (64 generated tokens)

| Case | Baseline wall | Final wall | Baseline key t/s | Final key t/s |
|---|---:|---:|---|---|
| cold512 (fresh prefill + decode) | 18.48 s | **10.50 s** | pp 45.5 / tg 10.58 | pp 92.1 / tg 14.53 |
| warm512 (cached prefix) | 5.29 s | **4.31 s** | tg 11.96 | tg 14.69 |
| fresh1024 prefill + decode | 19.06 s | **14.31 s** | pp 86.7 / tg 10.78 | pp 117.7 / tg 13.71 |
| mix2 (cached 1143 decode + fresh 1634 prefill) | 29.54 s | **19.47 s** | cached 2.18 / pp 82.3 / fresh tg 7.07 | cached 3.26 / pp 147.9 / fresh tg 7.54 |
| mix2warm (both cached) | 9.18 s | **7.46 s** | 6.93 each | 8.55–8.56 each |
| mix3 (2 cached decodes + fresh 2300 prefill) | 36.10 s | **22.82 s** | cached 1.81 / pp 100.9 / fresh tg 5.82 | cached 2.79 / pp 188.9 / fresh tg 6.00 |
| mix3warm (3 cached) | 11.85 s | **9.70 s** | 5.38 each | 6.59–6.60 each |

Walls improve **−43% cold512, −18% warm512, −25% fresh1024, −34% mix2, −37% mix3, −19% mix2warm, −18% mix3warm** vs baseline. Cached-decode overlap during fresh prefill rises **+50% (mix2) / +54% (mix3)**; fresh prefill during mix rises **+80% (mix2) / +87% (mix3)**; fresh decode during mix also rises `7.07→7.54` / `5.82→6.00` tok/s. Single-slot suffix lookup remains active (`spec=40–80%` across runs; run-to-run decode variance is ±5–8%; the token-EMA policy improved cold/warm512 decode and copy acceleration vs the earlier geometric policy).

### Concurrent warm-decode scaling (final config)

Eight distinct 1,151-token cached prompts warmed sequentially, then N at a time for 64 generated tokens (all `cached_tokens == prompt_tokens`, no KV swap):

| Slots | Aggregate tok/s | Per-slot tok/s | Engine CPU sec | System busy % |
|---:|---:|---|---:|---:|
| 1 | 14.19 | 14.19 | 123.8 | 49.3 |
| 2 | 18.15 | 9.07–9.11 | 263.9 | 67.6 |
| 3 | 20.47 | 6.82–6.87 | 365.2 | 70.5 |
| 4 | 20.74 | 5.19–5.23 | 261.3 | 38.5 |
| 6 | **27.52** | 4.59–4.66 | 277.3 | 36.1 |
| 8 | 25.79 | 3.55–3.63 | 367.2 | 37.3 |

Warm 2/3-slot aggregate rises from baseline `13.9/16.1` to **`18.15/20.47 tok/s` (+31%/+27%)**; 6 slots gives the best aggregate `27.52 tok/s`, 8 slots `25.79 tok/s` (slot scheduling/run variance is noticeable on this shared CPU/GPU path: a prior clean run measured N3 `23.04`, N4 `18.51`, N6 `22.73`, N8 `26.23`).

### Resources

- Load: **~318 s** (baseline 343.18 s); `CPU=54 thr (pf=26)`, `numa_bind=0, numa_il=1` (plus disjoint global wavefront prefill subpools when `lock_cpu_pool` is active).
- Host RAM experts **162.25 GiB** (interleaved 81.13 GiB / 81.13 GiB across NUMA nodes); engine `VmRSS=173.26 GiB` after workload, `VmSwap: 0 kB`, `Threads=93` (main pool + 4 wavefront prefill subpools).
- VRAM resident experts **1,450 / 18,432 (7.9%)** across GPUs: GPU2 69/512 (`13.5%`), GPU1 47/512 (`9.2%`), GPU0 42/512 (`8.2%`), GPU3 18/512 (`3.5%`); all 4 borrow tails active (`52/36/16/16` slots).
- Idle after workload: **0.12% system busy**, **0.003 engine cores (0.3% of one core)**, 0% GPU utilization; active CPU is intentionally high for bandwidth speed (≈16–28 cores during single/mixed decode, up to ~38 cores at 8-slot batched decode) — use `nemochonk-flash-422b-1m-lowcpu.json` if lower active CPU matters more than peak speed.
- MTP disabled by default (suffix lookup is zero extra RAM; MTP depth-1 best-case adds ~6.6 GiB host experts + 0.64 GiB MTP KV and loses ~5.5% VRAM slots for only +1–6% warm single-stream decode — see speculative search below); vision lazy-loaded (text-only serving avoids ~3.1 GiB ViT host weights until first image).

## Speculative decoding search (suffix vs MTP depths 1–3 vs DFlash2)

Goal: find the fastest lossless speculative path for Flash-422B where ~92% of routed experts stream from host RAM/SATA/PCIe per token.

### What limits model-based speculation on this model

Verification of `D` draft tokens runs `1 + D` trunk rows (`last_token` + drafts). On this CPU-offload MoE, each extra row streams its own routed experts from host RAM, so verify cost grows nearly linearly with rows while accepted tokens grow slower. Paired tokens/step:
- MTP depth 1: **1.70–1.81 tok/step**, draft **~8.1–8.4 ms**, verify (2 rows) **~102–110 ms** (~1.5× one plain token).
- MTP depth 2: **2.14–2.31 tok/step**, draft **~15–17 ms**, verify (3 rows) **~137–148 ms** (~2.0× one plain token).
- MTP depth 3: **2.50–2.96 tok/step**, draft **~22–24 ms**, verify (4 rows) **~193–205 ms** (~2.8× one plain token).
Suffix lookup is different: repeated/copy rows often reuse the same experts and benefit from grouped multi-token CPU/GPU reuse; with a long suffix match even 6–15-row windows cost far less per committed token than plain decode.

### Suffix lookup tuning (default winner)

Implemented in `src/nemochonk/nc_spec.hpp`:
- `SuffixDrafter`: trigram index, 4 most-recent ways, min match 3, max match 64, proposals capped by `--lookup-max-t 16 --spec-max 15` (up to 15 drafts, 16-row verify).
- `DraftPolicy` tracks online round cost/acceptance by match-length bucket; new token-EMA suffix chooser tracks each window's observed committed tokens `(accepted+1)` and its measured ms, choosing the window with best expected tokens/ms vs plain decode. This fixed the old geometric `q^k` model underestimating correlated copy acceptance on repetitive text.
- Lossless: verification/sampling semantics unchanged (exact greedy + Leviathan stochastic); only the verify window length changes.
- `min_match` sweep 3/6/9/12/16: all caught the repeated copy prompt; 12/16 stopped matching short code/repo trigrams; 3 with the token-EMA policy kept the best repo/copy gains while low-match requests naturally fall back to plain decode.

Controlled warm 96-token prompt matrix (`temp=0`, cached prompts, MTP-loaded test server with identical slot/placement for all modes):
| Prompt | Plain | Suffix old geometric | Suffix token-EMA | Gain vs plain |
|---|---:|---:|---:|---:|
| chat/prose 128 tok | 14.39 t/s | 14.62 | 14.66 | neutral (no suffix matches) |
| verbatim copy/repeat 96 tok | 15.45 t/s | 21.89 t/s | **22.33 t/s** | **+45%** (`75/85` drafts accepted) |
| repo code 64 tok | 14.68 t/s | 15.26 t/s | **16.11 t/s** | **+10%** (`12/15` accepted) |
| C++ continuation 96 tok | 14.78 t/s | 14.73 t/s | 14.50 t/s | neutral / within noise |

Final canonical config (MTP off, clean server): warm512 **14.69 tok/s** (`spec=58.8%`), cold512 **14.53 tok/s** (`spec=80.0%`), copy/repeat ~**21.8–22.3 tok/s**; at `temp=1.0`, suffix lookup still lifts copy from 13.6 → 18.5 tok/s while ordinary prose is unchanged. This is the default because it adds zero RAM/VRAM and preserves placement/prefill/concurrency.

### MTP depth sweep (`--mtp 1 --mtp-depth K`)

Loaded MTP cleanly on Flash with `--splits 11,10,16,15`, order `[2,1,0,3]`, reserve 0.25 GB: `MTP=1`, **1,370 / 18,944 (7.2%)** VRAM expert slots across 37 MoE layers (36 trunk + MTP), host experts **168.85 GiB** (+6.6 GiB), MTP DSA KV +0.64 GiB, load **325.6 s**; all 4 GPUs borrowing active. A cold `--mtp` run on the earlier baseline layout reproduced the same scaling.

Greedy `temp=0` sequential sweep on the same MTP-loaded server (decode timing excludes prefill; run-to-run variance is ±5%; 64/96/128 generated tokens):
| Mode | chat 128 | code 96 | repo 64 | copy 96 | tok/step (general) | draft ms/step | verify ms/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain (`--spec none`) | 13.48 t/s | 13.37 | 13.37 | 14.59 | — | — | — |
| MTP depth 1 | **13.94** | **14.29** | **14.86** | 16.99 | 1.76–1.80 | 7.4–8.3 | 109–118 |
| MTP depth 2 | 13.87 | 13.70 | **15.65** | **18.89** | 2.24–2.31 | 15–17 | 139–148 |
| MTP depth 3 | 11.20 | 11.15 | 12.76 | 18.13 | 2.50–2.96 | 22–24 | 193–205 |

Warm paired rerun on the final code/tuned MTP server (`mode` selected per request via tuning file): plain 14.39/14.78/14.68/15.45 → MTP depth 1 **15.21** (+5.7%) / **15.02** (+1.6%) / **15.50** (+5.6%) / 17.90; auto MTP+suffix **14.96 / 14.48 / 15.83 / 20.56**; suffix token-EMA **14.66 / 14.50 / 16.11 / 22.33** (copy/repo/code/chats respectively). At `temp=1.0`, MTP depth 1 remains ~+4–9% on ordinary prose/repo, but suffix remains far ahead on copied text.

**Why MTP is optional, not default**:
- Depth 1 is the best model-based drafter and is faster than depth 2/3 on ordinary text, but only adds ~1–6% single-stream decode; depth 2 is roughly flat/mixed and depth 3 consistently regresses because 4-row verification streams nearly 4× the cold experts.
- Adding MTP costs +6.6 GiB host RAM, 0.64 GiB MTP KV, and 5.5% of VRAM expert slots (1,450 → 1,370; 7.9% → 7.2%), and the required MTP layout was ~5% slower on fresh 1K prefill (15.02 s vs 14.31 s wall) with mix2 essentially tied (19.49 s vs 19.47 s).
- MTP KV-only catch-up optimization (skipping MTP MoE/FFN when only DSA KV is needed) was implemented and kept; draft acceptance is unchanged.
- To opt in experimentally: `--mtp 1 --mtp-depth 1 --spec auto` (prefer the tested MTP layout `[2,1,0,3]`, `--splits 11,10,16,15`; keep `STRATA_NC_BATCH_MTP=0` for single-stream/suffix benefit).

### DFlash2 / external suffix reference

- DFlash2 requires a trained target-specific drafter. Only `/mnt/nvme/NemoChonk-Nano-95B-A7B-DFlash2` exists locally (Nano hidden 3072 / 40 target blocks); Flash is hidden 5632 / 52 blocks with a different tap geometry, so no Flash DFlash2 drafter is available in this environment. `nc_dflash2` support is present if a compatible Flash checkpoint is trained/released.
- Mistral reference vLLM (`Mistral5-NemoChonk-Preview`) suffix speculator additionally supports cross-request corpus matching and frequency voting across candidate matches. Our `SuffixDrafter` uses the request's prompt+output history (stateless chat sends the full conversation each turn); cross-request corpus/frequency voting are future upgrades if shared-span workloads justify them.

## External implementation research & cross-checks

Sources read:
- Mistral reference vLLM fork: `https://github.com/mistral/Mistral5-NemoChonk-Preview` (`vllm/models/mistral/mistral_large5/nvidia/{model.py,moe.py,mlp.py,gdp.py,indexer.py,sparse_mqa.py,sparse_mqa_fp8_cache.py,mtp.py,wide_residual.py,flashinfer_cutedsl_mxfp4_moe.py}`, `vllm/transformers_utils/configs/mistral.py`).
- TTGAI checkpoint card + `vllm_patch/ml5_pruned_mxfp4.patch` + `benchmarks/` metadata.
- Base model card `mistralai/NemoChonk-Flash-422B-A24B-Preview`.

Findings and actions:
1. **Wide residual** — Mistral's `WideResidualConnection` + `wide_reads()` fuses write + next reads and dual reads in one kernel (`_fused_wide_read_rms_norm_kernel`). Ported the same two optimizations as `nc_wide_read2_rmsnorm` + `nc_wide_write_read_rmsnorm` (bit-exact unit test; used across all forward paths). Our 3-stream FP32 representation matches the reference formula (`write = 2*sigmoid(write_logit)`, `retention = 1 - max_forget*sigmoid(-retention_logit)`, read `sigmoid(read_logit)`, BF16 rounding of mixed readout before RMSNorm).
2. **Latent shortcut MoE** — Confirmed reference runs router + routed down-proj from the pre-attention wide-residual read (`shortcut_moe_reader` + `shortcut_moe_pre_norm`), and shared expert from the post-attention FFN wide read. Our `queue_moe_router(shortcut_in)` / `queue_moe_shared(ffn_in)` wiring matches; `shortcut_moe_pos1` is a training metadata flag (runtime uses the shortcut path unconditionally when present).
3. **MoE router/activation** — Reference `sigmoid_bias_topk`: select top-k by `logits + bias` when `router_bias_space="logit"` (Flash), weights = `sigmoid(logits)` renormalized × `3.16`; matches our `nc_moe_router_topk` (`bias_in_score_space` parsed false). Reference `ClampedReLU2`: `clamp_scale=16`, `relu(scale*tanh(x/scale))²`; our GPU/AVX2 kernel matches the routed fallback's BF16 rounding point.
4. **GDP (Gated DeltaProduct)** — Reference: `log_decay = max(-exp(A_log)*softplus(decay+dt_bias), -20.0)` (softplus threshold 20), 3 Householder updates, conv4+SiLU, mamba2 output gate, FP32 state; matches our `k_gdp_recurrence` implementation and decay clamp.
5. **DSA indexer/FP8 cache** — Reference: 8 indexer heads padded for DeepGEMM on Blackwell, LayerNorm q_input_norm/k_norm eps 1e-6, `weights_scale = 1/sqrt(128*8)`, top-2048 NoPE, FP8 indexer cache (128 + 4 scale bytes/token) and FP8 sparse-MQA rows (`528 B` = K/V FP8 + 4 fp32 per-128 scales). Our implementation uses LayerNorm eps 1e-6, same `1/sqrt(dim*heads)` scaling and `652 B/token` effective KV+indexer budget (512 K/V + 8 per-token scales + 132 indexer), verified coherent and with `cos=1.0000000` unit tests; retained per-token scales for compatibility with existing prefix/page-swap code.
6. **Pruned expert widths** — TTGAI patch reads one 128-aligned uniform bucket per early block from `mxfp4_pruned_experts.blocks`; our `nc_config.hpp`/`load_moe_dense_only` already parses/applies per-block width and keeps shared experts at full width; verified block map above.
7. **Vision / MTP** — Reference Pixtral uses `pre_mm_projector_norm` RMSNorm + `projector_gelu_tanh_approximate`; our `nc_config` parses both and `nc_vision.cu` implements them. MTP reference uses Megatron `norm_e`/`norm_h`, `eagle_linear(concat(embed,hidden))`, single SparseMQA+MoE layer, depth 3; our MTP implementation loaded and ran; depths 1–3 were measured and MTP remains optional/off by default (see speculative search).
8. **FFN/dense precision** — TTGAI keeps `w_beta`/`w_decay`, router gates, indexer projections, embeddings/LM head in BF16/FP8 per metadata; our loader auto-detects per-tensor dtype/scale tensors and produced identical placement and coherent generation.

## Rejected / optional experiments

- **MTP (`--mtp 1`, depths 1–3)**: loaded cleanly (`MTP=1`). Depth 3 reproduced **59% draft acceptance / 2.86 tokens/step**, draft ~24 ms/step, but 4-token verification cost **~299 ms/step** on the baseline layout (or ~193–205 ms on the tuned MTP layout) because verification streams cold experts per row; decode fell to **~11.2–12.8 t/s** vs plain ~13.4–14.8. Depths 1 and 2 were newly swept: depth 1 is the best model-based variant at 1.70–1.81 tok/step with 2-row verify ~102–110 ms and gives only +1–6% warm single-stream decode; depth 2 is roughly flat/mixed. All add ~6.6 GiB host experts, +0.64 GiB MTP KV, 5.5% fewer VRAM slots, and a ~5% slower tuned-layout fresh prefill. Default stays **MTP off + suffix token-EMA lookup**; see speculative search section for full tables.
- **Auto split / wrong last GPU**: baseline auto split `11/18/15/8` put the last 8 GB 5060 on blocks 44–51 + LM head, yielding **0/512** expert slots on that GPU; candidate with MTP + GPU order `[2,3,1,0]` also gave last GPU 0 slots until reserve/order fix. Fixed with explicit architecture-aware split + GPU order `[2,1,0,3]` and cost-model last-GPU workspace correction.
- **Reserve 0.10 with cost-aware split**: reserve reduction changed auto-split to put DSA block 11 (KV 0.64 GiB) on the first 8 GB card, collapsing it to 0 expert slots; rejected in favor of explicit split + 0.25 GB reserve.
- **Local NUMA per-node pools (lowcpu)**: c3 (`NUMA_INTERLEAVE` unset) had lower CPU/thread footprint (`~17 cores` active vs `~27 cores`) but slower decode (`12.79` vs `13.0–13.8 tok/s` warm512) and mixed walls (`9.04` vs `7.97 s` mix2warm; `11.94` vs `9.92 s` mix3warm). Kept fastest default with `NUMA_INTERLEAVE=2`; lowcpu preset documented.
- **Global pool without wavefront subpools**: initially lowered 10,582-token wavefront prefill from baseline `33.16 s` to `38.92 s` (`271.9 tok/s`) because only one GPU stage at a time could use the single global CPU pool; adding disjoint per-GPU global subpools for `lock_cpu_pool` wavefront stages restored `33.32 s` (`318.7 tok/s`) while keeping the fast global pool for decode/mixed/short prompts.
- **MTP/large auto-split on 8 GB cards**: any split/layout that places >2 DSA layers or heavy dense+LM+MTP fixed buffers on an 8 GB card loses borrow/workspace eligibility; final layout keeps 8 GB cards on small pruned stages.

## Files / launchers / OpenCode

- `nemochonk-flash-422b-1m.json` — fastest validated default (this file).
- `nemochonk-flash-422b-1m-lowcpu.json` — same with local per-NUMA pools (~1.5× lower active CPU, ~7–14% slower).
- `tools/nc/start-nemochonk-flash-fast.sh` — direct launcher (`lowcpu` accepted).
- `tools/nc/restart-nemochonk-flash-clean.sh` / `tools/nc/restart-nemochonk-flash.sh` — clean stop + wait + optional memory cleanup + start (same pattern as `tools/ds4/restart-ds4-1m-clean.sh`); Flash load is ~5.3 min.
- OpenCode V2 provider added live as `nemochonk-flash/nemochonk-flash-422b` (`modelID=NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300`, 1M ctx, tools/vision/reasoning `#low/#high/#max`), alongside `nemochonk/nemochonk-nano-1m` and `deepseek-local/deepseek-v4.1-flash`.

---

**Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607))** — [`fast-multi-gpu-cpu-maya`](https://github.com/gopinath87607/fast-multi-gpu-cpu-maya). See [`CREDITS.md`](../CREDITS.md), [`CITATION.cff`](../CITATION.cff), and [`AGENTS.md`](../AGENTS.md).
