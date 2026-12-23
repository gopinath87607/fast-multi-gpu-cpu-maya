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
| 567 | 12.45 s | **6.29 s** | **−49.5%** | **90.2** |
| 1,168 | 11.34 s | **9.74 s** | **−14.1%** | **119.9** |
| 3,225 | 16.27 s | 16.89 s | +3.8% (flat / noise) | 190.9 |
| 10,582 | 33.16 s | **33.28 s** | +0.4% (parity) | **318.0** |

Baseline = `burst PREFILL_Q=1024`, auto split `11/18/15/8` on order `[2,3,0,1]`, reserve 0.35 GB, no fused wide ops. Final = `mix MIX_T=4096`, `PIPE_CHUNK=4096`, split `11,10,14,17` on `[2,1,0,3]`, reserve 0.25 GB, `NUMA_INTERLEAVE=2` + global wavefront prefill subpools, fused wide ops. `PIPE_CHUNK=4096` avoids the baseline regression for 2,049–4,096-token prompts (baseline 3,225-token prompt takes 16.27 s because default pipe chunk 2048 duplicates expert streaming). Note: without the global wavefront prefill subpool fix, 10,582-token prefill regressed to 38.92 s (`271.9 tok/s`) because all wavefront GPU stages shared one global CPU pool; the fix restored 33.28 s (`318.0 tok/s`) while preserving the decode/mixed gains.

### Decode and mixed concurrency suite (64 generated tokens)

| Case | Baseline wall | Final wall | Baseline key t/s | Final key t/s |
|---|---:|---:|---|---|
| cold512 (fresh prefill + decode) | 18.48 s | **11.28 s** | pp 45.5 / tg 10.58 | pp 90.2 / tg 12.63 |
| warm512 (cached prefix) | 5.29 s | **4.88 s** | tg 11.96 | tg 12.98 |
| fresh1024 prefill + decode | 19.06 s | **14.49 s** | pp 86.7 / tg 10.78 | pp 118.4 / tg 13.03 |
| mix2 (cached 1143 decode + fresh 1634 prefill) | 29.54 s | **19.24 s** | cached 2.18 / pp 82.3 / fresh tg 7.07 | cached 3.31 / pp 147.7 / fresh tg 7.78 |
| mix2warm (both cached) | 9.18 s | **7.97 s** | 6.93 each | 8.01 each |
| mix3 (2 cached decodes + fresh 2300 prefill) | 36.10 s | **22.20 s** | cached 1.81 / pp 100.9 / fresh tg 5.82 | cached 2.87 / pp 188.2 / fresh tg 6.41 |
| mix3warm (3 cached) | 11.85 s | **9.92 s** | 5.38 each | 6.44–6.46 each |

Walls improve **−39% cold512, −8% warm512, −24% fresh1024, −35% mix2, −38% mix3, −13% mix2warm, −16% mix3warm** vs baseline. Cached-decode overlap during fresh prefill rises **+52% (mix2) / +59% (mix3)**; fresh prefill during mix rises **+80% (mix2) / +87% (mix3)**; fresh decode during mix also rises `7.07→7.78` / `5.82→6.41` tok/s. Single-slot suffix lookup remains active (`spec=40–61%` across runs; run-to-run decode variance is ±5–8%).

### Concurrent warm-decode scaling (final config)

Eight distinct 1,151-token cached prompts warmed sequentially, then N at a time for 64 generated tokens (all `cached_tokens == prompt_tokens`, no KV swap):

| Slots | Aggregate tok/s | Per-slot tok/s | Engine CPU sec | System busy % |
|---:|---:|---|---:|---:|
| 1 | 13.91 | 13.91 | 102.5 | 50.4 |
| 2 | 17.41 | 8.70–8.74 | 281.7 | 69.3 |
| 3 | **23.04** | 7.68–7.74 | 309.5 | 67.2 |
| 4 | 18.51 | 4.63–4.66 | 301.5 | 39.6 |
| 6 | 22.73 | 4.06–4.21 | 330.8 | 38.1 |
| 8 | **26.23** | 3.28–3.33 | 404.6 | 37.6 |

Warm 2/3-slot aggregate rises from baseline `13.9/16.1` to **`17.41/23.04 tok/s` (+25%/+43%)**; 8 slots gives `26.23 tok/s` (a prior run peaked at 27.64 tok/s at 6 slots; slot scheduling/run variance is noticeable on this CPU/GPU shared path).

### Resources

- Load: **~311 s** (baseline 343.18 s); `CPU=54 thr (pf=26)`, `numa_bind=0, numa_il=1` (plus disjoint global wavefront prefill subpools when `lock_cpu_pool` is active).
- Host RAM experts **162.25 GiB** (interleaved 81.13 GiB / 81.13 GiB across NUMA nodes); engine `VmRSS=173.25 GiB` after workload, `VmSwap: 0 kB`, `Threads=93` (main pool + 4 wavefront prefill subpools).
- VRAM resident experts **1,450 / 18,432 (7.9%)** across GPUs: GPU2 69/512 (`13.5%`), GPU1 47/512 (`9.2%`), GPU0 42/512 (`8.2%`), GPU3 18/512 (`3.5%`); all 4 borrow tails active (`52/36/16/16` slots).
- Idle after workload: **0.10–0.38% system busy**, **~0.3–0.4% of one engine core**, 0% GPU utilization; active CPU is intentionally high for bandwidth speed (≈16–28 cores during single/mixed decode, up to ~38 cores at 8-slot batched decode) — use `nemochonk-flash-422b-1m-lowcpu.json` if lower active CPU matters more than peak speed.
- MTP disabled; vision lazy-loaded (text-only serving avoids ~3.1 GiB ViT host weights until first image).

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
7. **Vision / MTP** — Reference Pixtral uses `pre_mm_projector_norm` RMSNorm + `projector_gelu_tanh_approximate`; our `nc_config` parses both and `nc_vision.cu` implements them. MTP reference uses Megatron `norm_e`/`norm_h`, `eagle_linear(concat(embed,hidden))`, single SparseMQA+MoE layer, depth 3; our MTP implementation loaded and ran but was rejected on performance (below).
8. **FFN/dense precision** — TTGAI keeps `w_beta`/`w_decay`, router gates, indexer projections, embeddings/LM head in BF16/FP8 per metadata; our loader auto-detects per-tensor dtype/scale tensors and produced identical placement and coherent generation.

## Rejected / optional experiments

- **MTP depth 3 (`--mtp 1`)**: loaded cleanly (`MTP=1`), single-stream suffix+MTP achieved **59% draft acceptance**, **2.86 tokens/step**, draft ~110–119 tok/s (`24 ms/step`), but 4-token verification cost **~299 ms/verify step** (vs ~83 ms plain token) because 4-token verify multiplies cold-expert streaming; decode fell to **~8.6–9.1 tok/s** (vs baseline 10.6–12.0) while adding ~6.8 GiB host experts, +0.64 GiB MTP KV and full-vocab draft head. Rejected; suffix lookup alone is faster and cheaper.
- **Auto split / wrong last GPU**: baseline auto split `11/18/15/8` put the last 8 GB 5060 on blocks 44–51 + LM head, yielding **0/512** expert slots on that GPU; candidate with MTP + GPU order `[2,3,1,0]` also gave last GPU 0 slots until reserve/order fix. Fixed with explicit architecture-aware split + GPU order `[2,1,0,3]` and cost-model last-GPU workspace correction.
- **Reserve 0.10 with cost-aware split**: reserve reduction changed auto-split to put DSA block 11 (KV 0.64 GiB) on the first 8 GB card, collapsing it to 0 expert slots; rejected in favor of explicit split + 0.25 GB reserve.
- **Local NUMA per-node pools (lowcpu)**: c3 (`NUMA_INTERLEAVE` unset) had lower CPU/thread footprint (`~17 cores` active vs `~27 cores`) but slower decode (`12.79` vs `13.0–13.8 tok/s` warm512) and mixed walls (`9.04` vs `7.97 s` mix2warm; `11.94` vs `9.92 s` mix3warm). Kept fastest default with `NUMA_INTERLEAVE=2`; lowcpu preset documented.
- **Global pool without wavefront subpools**: initially lowered 10,582-token wavefront prefill from baseline `33.16 s` to `38.92 s` (`271.9 tok/s`) because only one GPU stage at a time could use the single global CPU pool; adding disjoint per-GPU global subpools for `lock_cpu_pool` wavefront stages restored `33.28 s` (`318.0 tok/s`) while keeping the fast global pool for decode/mixed/short prompts.
- **MTP/large auto-split on 8 GB cards**: any split/layout that places >2 DSA layers or heavy dense+LM+MTP fixed buffers on an 8 GB card loses borrow/workspace eligibility; final layout keeps 8 GB cards on small pruned stages.

## Files / launchers / OpenCode

- `nemochonk-flash-422b-1m.json` — fastest validated default (this file).
- `nemochonk-flash-422b-1m-lowcpu.json` — same with local per-NUMA pools (~1.5× lower active CPU, ~7–14% slower).
- `tools/nc/start-nemochonk-flash-fast.sh` — direct launcher (`lowcpu` accepted).
- `tools/nc/restart-nemochonk-flash-clean.sh` / `tools/nc/restart-nemochonk-flash.sh` — clean stop + wait + optional memory cleanup + start (same pattern as `tools/ds4/restart-ds4-1m-clean.sh`); Flash load is ~5.3 min.
- OpenCode V2 provider added live as `nemochonk-flash/nemochonk-flash-422b` (`modelID=NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300`, 1M ctx, tools/vision/reasoning `#low/#high/#max`), alongside `nemochonk/nemochonk-nano-1m` and `deepseek-local/deepseek-v4.1-flash`.

---

**Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607))** — [`fast-multi-gpu-cpu-maya`](https://github.com/gopinath87607/fast-multi-gpu-cpu-maya). See [`CREDITS.md`](../CREDITS.md), [`CITATION.cff`](../CITATION.cff), and [`AGENTS.md`](../AGENTS.md).
