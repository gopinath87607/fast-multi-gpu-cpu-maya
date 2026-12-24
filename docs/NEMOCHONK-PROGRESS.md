# NemoChonk-Nano-95B-A7B 1M — Prefill, Concurrency, MTP & Resource Progress Map

> **Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607))** — [`gopinath87607/fast-multi-gpu-cpu-maya`](https://github.com/gopinath87607/fast-multi-gpu-cpu-maya). All measurements and tuning experiments in this document were produced and credited to Gopi (`@gopinath87607`).

Chart: [`nemochonk-progress.svg`](nemochonk-progress.svg) (open in a browser).

Verified on `2× RTX 3060 12 GB (PCIe Gen3 x16) + 2× RTX 5060 8 GB (PCIe Gen3 x8)` + dual Xeon E5-2680 v4 (28 physical / 56 logical CPUs across NUMA nodes 0–1), `1M` context (`--ctx 1048576 --kv-fp8 1 --dense-fp8 1 --borrow 1`), DFlash2 (`--mtp 0`), 8 HTTP slots, `kv_pool_tokens=1048576`. Repo-code prompts, `temperature=0`, `seed=1`, `reasoning_effort=none`, 64 generated tokens unless noted.

## Final config and code changes

`nemochonk-nano-1m.json` / `nemochonk-nano-1m-dflash2.json`:
- `STRATA_NC_SCHED=mix`, `STRATA_NC_MIX_T=4096` (mix clamp raised from 1024 to 4096 in `nc_http_server.hpp`)
- `STRATA_NC_CPU_HT=0`, `STRATA_NC_CPU_SPIN_US=0`
- `--dflash2-depth 1`, `STRATA_NC_BATCH_DF2_DEPTH=1`, `STRATA_NC_BATCH_DF2_MAX_N=3`, `STRATA_NC_BATCH_DF2_ADAPT=1`
- `STRATA_NC_DF2_TAP_MODE=next_read_rms` (unit-RMS post-block tap; raises greedy draft acceptance from ~54% to **60%**, warm 512 decode 50.7 → **53.8 tok/s**)
- `--splits 9,11,11,9` (balanced block split: max 11 blocks/GPU, avoids both the 12-block pipeline bottleneck and the 5060 cold-stream bottleneck)
- `--vram-reserve-gb 0.25` (more VRAM experts: `7,948/14,336`; ~550 MiB free per GPU after load)
- Lazy vision loading (`nc_engine.cu`, default on; `STRATA_NC_VISION_LAZY=0` restores eager load): text-only serving skips the ~4.6 GiB ViT host footprint at startup and loads it on the first image request.
- Retained `--lookup-max-t 16 --spec-max 15` so long repeated-suffix verification remains available.

`nemochonk-nano-1m-lowram.json`: same config with `--promote 0` (static eprof placement; no host duplicate of VRAM-resident experts). Saves ~20 GiB RAM at a modest speed/CPU cost (see §5).

DeepSeek config/code remain frozen at `c1aa1b19e`.

## Architecture & layer map

Model (`params.json`): MistralLarge5 / NemoChonk, hidden 3072, 72 sublayers fused into **40 blocks** by
`hybrid_layer_pattern`, vocab 262,144, `max_position_embeddings=1048576`, 16 Q / 1 KV heads, head_dim 256,
wide residual 3 streams, GDP (24 heads, qk128/v64, conv_k4, householder3), DSA MQA top-2048 + 4-head indexer,
28 MoE blocks (512 experts, top-10, latent768, inter4096, shared1, MXFP4) + 4 dense blocks, plus 30-layer BF16
Pixtral/Mistral-5 vision encoder and optional 1-layer MoE MTP head (depth 3 in params; tested as alternative).

| Blocks | Type | Notes |
|---|---|---|
| 0, 1, 38, 39 | GDP + Dense FFN | outer blocks; last GPU holds final dense/head + DFlash2 |
| 2, 6, 11, 16, 21, 26, 31, 35 | GDP, FFN NONE | mixer-only blocks (8) |
| 3, 7, 12, 17, 22, 27, 32, 36 | DSA MQA + MoE | all 8 DSA layers have `dsa.sharing=full` indexer; FP8 KV cache |
| other 20 blocks | GDP + MoE | 12 GDP MoE + 8 listed DSA MoE = 28 MoE total |

Final split `9,11,11,9` maps to the architecture exactly:
- GPU0 (CUDA2, 5060 8GB): blocks 0–8 → 5 MoE, 2 Dense, 2 NONE, 2 DSA
- GPU1 (CUDA3, 3060 12GB): blocks 9–19 → 9 MoE, 2 NONE, 2 DSA
- GPU2 (CUDA0, 3060 12GB): blocks 20–30 → 9 MoE, 2 NONE, 2 DSA
- GPU3 (CUDA1, 5060 8GB): blocks 31–39 → 5 MoE, 2 Dense, 2 NONE, 2 DSA (+ LM head/DFlash2)
Each GPU holds exactly 2 DSA KV caches (`kv=1.27 GiB` at 1M FP8) and the two 8GB cards carry the dense outer
blocks; MoE layers are 5/9/9/5. Other splits either put 3 DSA caches on one GPU (`7,13,11,9`: kv 1.91 GiB) or create
a 12-block pipeline stage (`8,12,11,9`: −10% long prefill). GPU order `[2,3,0,1]` vs `[2,0,3,1]` gave identical
slots/throughput (kept `[2,3,0,1]`).

DFlash2 (`config.json`): 5-layer 921.7M drafter (4× SWA 4096 + 1× full attention, L4 cap 32768), block size 16,
selector rank 256/top-32, target taps `[0,10,19,29,39]` mapped across all four GPUs, 64K Tekken draft-head shortlist
(102 MiB MXFP4-B32). For wide-residual target blocks, `next_read_rms` (unit-RMS next-block readout, no gamma)
outperformed the previous `next_read_attn_norm`: warm 512 greedy acceptance **60.0% vs 53.7%**, warm 512 decode
**54.5 vs 51.3 tok/s**, cold 512 **51.5 vs 47.6 tok/s**, with lower decode CPU. `next_read_norm`, `next_read`,
`readout_norm` all stayed ~53.7%; `readout` dropped to 37.8%.

## 1. Prefill curve (fresh repo-code prompts, single request)

Measured after a warmup pair on `repo-code-512-H`, then once each on fresh prompts (`reused=0`).
Times are prefill seconds (`prompt_tokens / pp_tok_s`) from `[nc-http] ... JSON` logs.
Baseline = previous burst scheduler (`10/11/10/9`, d=2, reserve 0.35 GB).

| Prompt tokens | Baseline prefill | New prefill | Gain | New tok/s | Wall (8 gen) | New engine CPU s |
|---:|---:|---:|---:|---:|---:|---:|
| 129 | 0.504 s | **0.411 s** | −18.5% | 314.1 | 0.666 s | 2.88 |
| 500 | 1.062 s | **0.943 s** | −11.2% | 530.1 | 1.204 s | 3.93 |
| 1,168 | 1.806 s | **1.672 s** | −7.4% | 698.5 | 1.937 s | 8.64 |
| 1,613 | 2.122 s | **2.024 s** | −4.6% | 797.1 | 2.285 s | 7.66 |
| 2,170 | 2.645 s | **2.503 s** | −5.4% | 867.0 | 2.810 s | 14.35 |
| 3,141 | 2.913 s | **2.789 s** | −4.3% | 1,126.4 | 3.001 s | 15.37 |
| 10,582 | 6.125 s | **5.904 s** | −3.6% | 1,792.3 | 6.159 s | 43.51 |
| 106,031 | 34.101 s | **32.448 s** | −4.8% | 3,267.7 | 32.779 s | 379.45 |

The split change (`9/11/11/9`) specifically fixed the long-prompt regression seen with an 8/12/11/9 split:
10K prefill `1,634 → 1,792 tok/s` (+9.7%) and 100K `2,980 → 3,268 tok/s` (+9.6%) while keeping short-prompt wins.
A fresh recheck on the tap `next_read_rms` binary measured 100K `32.44 s` (`3,269 tok/s`) and 10K `5.89 s`
(`1,796 tok/s`); short prompts vary ±5% with GPU clock/eprof state (129 tok `0.41–0.43 s`, 500 tok `0.94–1.00 s`).

## 2. Mixed prefill + cached decode concurrency (the big win)

Scenarios: `mix2` = cached 1,143-token decode + fresh 1,634-token prefill; `mix3` = two cached decodes
(1,143 + 1,634) + fresh 2,300-token prefill. All generate 64 tokens.

| Scheduler / config | mix2 wall | mix2 cached decode | mix2 fresh prefill | mix2 fresh decode | mix3 wall | mix3 cached decode | mix3 fresh prefill | mix3 fresh decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| burst `PREFILL_Q=1024` (old config) | 5.125 s | 12.85 tok/s | 568.4 tok/s | 33.41 tok/s | 6.363 s | 9.97–10.43 tok/s | 655.8 tok/s | 27.93 tok/s |
| previous final: mix `MIX_T=1024` | 4.868 s | 13.09 tok/s | 586.7 tok/s | 31.42 tok/s | 6.152 s | 10.43–10.63 tok/s | 666.7 tok/s | 24.49 tok/s |
| **final: mix `MIX_T=4096` + split 9/11/11/9 + d=1 + tap next_read_rms + reserve 0.25** | **4.052 s** | **15.77 tok/s** | **817.5 tok/s** | **31.84 tok/s** | **4.915 s** | **12.97–13.03 tok/s** | **983.5 tok/s** | **26.74 tok/s** |

Versus baseline: mixed2 wall **−20.9%**, cached decode **+23%**, fresh prefill **+44%**; mixed3 wall **−22.8%**,
cached decode **+27%**, fresh prefill **+50%**. Versus the previous mix-1024 config: wall **−16.8% / −20.1%**,
fresh prefill **+39% / +48%**, cached decode **+20% / +23%**.

Why `MIX_T=4096`: smaller mixed slabs paid a large per-step penalty because each `step_mixed_batch` call re-streams
host experts and repeats stage overhead. `MIX_T=4096` fits up to 4,095 prefill tokens + decode token in one forward,
matching standalone prefill efficiency while overlapping a cached decode token. Measured rejected values:
- burst `PREFILL_Q=128/256`: walls `7.0–9.0 s` (prefill chunks fall to 305–433 tok/s)
- mix `MIX_T=512/256/128`: walls `5.7–9.0 s` (fresh prefill falls to 450/355/305 tok/s)
- `STRATA_NC_CPU_BUDGET_DIV=1 / CPU_BUDGET_MAX=10000` (CPU takes all cold experts): prefill collapses to
  `198–321 tok/s` and walls rise to 8–10 s; default GPU-stream/CPU split is much faster.
- `STRATA_NC_PIPE_CHUNK=4096`: long prefill 10K `1,637` vs `1,634` tok/s, 100K `2,960` vs `2,980` tok/s (neutral/slightly worse).

## 3. Concurrent warm-decode scaling (1–8 slots, cached prompts)

Eight distinct 1,151-token repo-code prompts warmed sequentially, then N at a time for 64 tokens each
(`cached_tokens == prompt_tokens` for every request; no KV swap).

| Slots | Aggregate tok/s baseline | Aggregate tok/s final | Per-slot tok/s (final) | Engine CPU cores base → final | System busy % base → final |
|---:|---:|---:|---|---|---|
| 1 | 38.10 | **45.29** | 45.3 | 5.82 → **3.64** | 10.55 → 6.97 |
| 2 | 69.95 | **71.95** | 36.0–36.4 | 6.30 → **3.85** | 12.83 → 7.10 |
| 3 | 89.64 | **92.40** | 30.8–31.4 | 6.00 → **3.37** | 12.48 → 6.78 |
| 4 | 104.62 | 104.83 | 26.2–26.8 | 3.36 → **2.91** | 7.48 → 6.05 |
| 6 | 119.66 | 118.12 | 19.7–20.4 | 2.74 → **2.36** | 5.92 → 5.06 |
| 8 | 132.03 | 129.00 | 16.1–16.8 | 2.29 → **2.05** | 5.21 → 4.28 |

Pure warm-decode scaling is roughly at parity with the previous burst baseline (±2–3%) while engine CPU per
aggregate token drops 24–43%. At 8 slots: **129.0 tok/s** aggregate using **2.05 engine CPU cores**. Mixed
prefill+decode concurrency (§2) is where the scheduler/step changes deliver the double-digit gain.

`STRATA_NC_BATCH_DF2_MAX_N` tuning: `=8` costs 150 VRAM expert slots (`7,947 → 7,797`) and drops N=8 decode
`132 → 121 tok/s`; `=1` frees ~60 slots but loses 3-slot batch speculation (`92.9 → 90.5 tok/s`); kept at `3`.
Batch depth `=1` matches single-stream d=1 and improves 3-slot warm decode from `~26.7` to `~28.3 tok/s/slot`.
Single-stream depth `2` was similar, depth `3` was worse (`44.9 tok/s` warm512 vs `51.8`, spec `29.9% vs 50–54%`).

## 4. Native MTP (`--mtp 1 --mtp-depth 2`) validation

MTP-only means removing `--dflash2` flags, enabling `--spec auto --mtp 1 --mtp-depth 2`,
`STRATA_NC_BATCH_MTP=1`, `STRATA_NC_BATCH_MTP_MAX_N=3`, `STRATA_NC_DRAFT_HEAD_Q4=1`.

| Config | Scheduler | warm 512 decode | cold 512 wall | warm 1024 fresh decode | mix2 wall / cached / fresh | mix3 wall / cached / fresh | Host RAM experts | Notes |
|---|---|---:|---:|---|---|---|---:|---|
| DFlash2 (old final) | mix 1024 | 51.33 tok/s | 3.030 s | 42.23 tok/s | 4.868 s / 13.09 / 31.42 | 6.152 s / 10.53 / 24.49 | 44.62 GiB | spec works in mixed concurrency |
| MTP-only | burst 1024 | **57.27 tok/s** | 2.950 s | 39.23 tok/s | 5.275 s / 11.99 / 29.49 | 6.973 s / 9.82 / 23.37 | 46.22 GiB | single-stream 56.9% accept |
| MTP-only | mix 1024 | 52.82 tok/s | 2.929 s | 44.68 tok/s | 4.850 s / 13.24 / 31.71 | 5.878 s / 11.03 / 26.44 | 46.22 GiB | mixed step invalidates `mtp_pos` → spec=0 |

MTP is attractive for single-stream decode (56.9% accept) but remains optional rather than default:
1. `step_mixed_batch` writes main-layer DSA KV but not MTP DSA cache, so it sets `mtp_pos=-1` for prefill/decode
   slots in mixed steps; mixed-scheduler MTP falls back to plain decode (`spec=0%`). Burst keeps MTP spec but had
   worse mixed walls than DFlash2 mix.
2. Costs +1.60 GiB Host RAM experts (`46.22 vs 44.62 GiB`), full-vocab 408 MiB draft head (vs 102 MiB 64K shortlist),
   and extra MTP DSA KV (`kv=1.91 vs 1.27 GiB` on owning GPU; `14,848` total experts vs `14,336`).
3. DFlash2's 64K shortlist + d=1 batched drafter keeps concurrent mixed decode speculative with lower memory.

## 5. Resource use and low-RAM option

- **Lazy vision** (default): fresh text-only startup RSS **49.4 GiB** vs 54.4 GiB eager (saves ~4.6 GiB host RAM
  including staging), startup **~28.3 s load vs ~31.8 s**; first image request loads ViT transparently (~4 s) and
  RSS rises to ~53.3 GiB only when an image is actually used. Verified with a PNG chat request (`images:true`).
- **Idle after suite/sweep/conc**: sys busy **0.4%**, engine **~1% of one core**, GPU util **0%**, RSS **51.1 GiB**,
  `VmSwap: 0 kB`, VRAM **37.6 GiB used / 39.9 GiB total**. Active warm decode: **2.6–4.7 engine CPU cores**;
  8-slot batch: **2.05 cores** for 129.0 tok/s aggregate.
- **CPU pooling**: `CPU_HT=0` parks HT sibling workers; `CPU_SPIN_US=0` removes worker spin. Final engine CPU:
  warm512 `2.59` cores (baseline 5.00), warm1024 `4.66` (5.79), mix2 `4.24` (5.26), mix2warm `3.72` (5.52),
  mix3 `4.53` (5.15). Warm 512 decode reaches **53.8–54.5 tok/s** with 60% DFlash2 acceptance.
- **Low-RAM config** (`nemochonk-nano-1m-lowram.json`, `--promote 0`, static eprof placement): Host RAM experts
  `44.62 → 23.75 GiB`, idle RSS **29.5 GiB** (saves ~20 GiB), load 30.3 s. Tradeoff (measured before the tap-mode
  switch; config now also uses `next_read_rms`): warm512 decode `48.8` vs `50.7 tok/s` (−3.8%), mix2 wall `4.192`
  vs `4.070 s` (+3%), mix3 wall `4.967` vs `4.882 s` (+1.7%), cached-decode
  hit `~76–77%` and CPU cores ~1.5–1.9× higher during cached decode (`mix2warm 13.2 s` vs `7.0 s` CPU-seconds).
  Use when host RAM is tight; default config remains fastest.

## 6. Rejected experiments (summary)

- Small mixed slabs (`MIX_T=512/256/128`) and burst small quanta (`PREFILL_Q=128/256`): large per-step/cold-stream
  penalties; walls 5.7–9.0 s. Fixed by raising the mix clamp to 4096.
- `STRATA_NC_BATCH_DF2_MAX_N=8` / `=1`: net losses in VRAM slots or 3-slot speculation; kept `3`.
- DFlash2 depth `3` (worse spec `29.9%`, `44.9 tok/s` warm512); depth `2` slight regression vs `1`; kept `1`.
- `STRATA_NC_DRAFT_HEAD_Q4=0` (exact FP8 draft head): saves 102 MiB VRAM but slightly slower decode (`49.7 vs
  51.3 tok/s` warm512, lower spec); kept MXFP4-B32 64K shortlist head.
- `STRATA_NC_CPU_BUDGET_DIV=1` all-CPU cold experts: prefill collapses to 198–321 tok/s; rejected.
- `STRATA_NC_PROMO_PER_LAYER=0`, `PROMO_BUDGET=2`: hit drops (warm512 `94% → 86%`), CPU rises, no speed win.
- `--promote 2` threshold: mixed/neutral; kept threshold `4` for default, `--promote 0` as low-RAM option.
- `STRATA_NC_PIPE_CHUNK=4096`: no long-prompt gain; kept default 2048 wavefront chunking.
- `STRATA_NC_DF2_SHORTLIST_K`/`DRAFT_HEAD_Q4` unchanged from prior validated values; `STRATA_NC_CPU_SPIN_US=0`
  alone was neutral (small additive win with HT0).
- MTP default: see §4; documented alternative.
- DFlash2 tap modes: `next_read_norm`/`next_read`/`readout_norm` ~53.7% acceptance and `readout` 37.8%;
  `next_read_rms` raised acceptance to 60% and was adopted. Depth 2/3 with `next_read_rms` fell to 43.9%/29.3%
  acceptance and slower decode; depth 1 kept.
- `--dflash2-cb-q4 0` (BF16 CandidateSelector codebooks): same 60% acceptance, +188 MiB VRAM (−60 expert slots),
  no speed gain; kept MXFP4 codebooks. `STRATA_NC_DF2_SHORTLIST_K=32768`: +15 slots but warm1024 spec dropped
  45.5% → 36.2%; kept 64K. `--dflash2-l4-ctx 8192`: +30 slots / neutral short/10K decode, but truncates >8K
  drafter context on a 1M model; kept 32768. GPU order `[2,0,3,1]`: identical slots/perf; kept `[2,3,0,1]`.

## 7. Waves 1–6 Kernel, Graph & DFlash2 Decode Optimizations

All changes verified with **0 register spills / 0 stack** across `sm_75;80;86;89;90;120`, exact numerical parity (`nc_unit_test` PASS on both RTX 3060 `sm_86` and RTX 5060 `sm_120`), and exact `nemochonk-nano-1m.json` `1M` config (`--ablate on`, `--dflash2-depth 1`, `STRATA_NC_GRP_OPT=1` default):

- **Kernel ALU & memory bandwidth**:
  - Zero-smem bit-exact FP8-E4M3FN decode on `sm < 89` (`d_fp8x2_e4m3_to_f32x2_div256`): eliminates `s_lut[256]` shared-memory bank conflicts (`0` errs across all 254 non-NaN bytes; RTX 3060 FP8 GEMV `273.7 -> 328.1 GB/s`, +20%).
  - Bit-exact shift-to-FP16 E2M1x8 decode (`d_e2m1x8_decode_div16384`): 4× fewer IALU ops across all 9 MXFP4 kernels (`0` errs across all 16×8 nibbles; grouped W1/W2 `222/237 -> 301/299 GB/s` on RTX 3060, `372/391 -> 625/692 GB/s` on RTX 5060).
  - Zero-barrier `k_gdp_recurrence_warp` extended to all `T>=1`, speculative `ssm_hist`, and batched multi-slot GDP (`2.4×` faster: `0.0227 -> 0.0093 ms` on 3060, `0.0139 -> 0.0058 ms` on 5060).
- **Engine, graphs & DFlash2**:
  - Fused `nc_wide_write_ablated` / `nc_wide_write_read_rmsnorm_ablated` (restoring `fuse_wide_wr` with `--ablate on`), 1-launch/GPU `nc_gdp_rollback_layers`, packed 8-slot `GpuGroupPacket` H2D ring (1 DMA/MoE layer), packed single-DMA router D2H (`T<=4`), verify CUDA graphs extended to **`T=2, 3, 4`** (`graph_*_tv[3]`), hoisted `cnt == 2` grouped MXFP4 path, and direct multi-token CPU MXFP4 (`cur_all_mxfp4_`).
  - Fused `nc_mxfp4_gate_up_swiglu_bf16`, on-device `d_local_taps` + CUDA-graphed `commit_taps` (`n_rows <= 4`), deferred remote tap syncs past LM head, single-sync stochastic `step 0`, and pre-staged `d_mask_emb`.

### CLI Before/After (`1M` ctx, `--ablate on`, `--gen 256`)

| Mode (`nemochonk-nano-1m.json` env) | Baseline | Waves 1–6 | Verify / Draft | Gain |
|---|---:|---:|---|---:|
| Greedy code (`d=1, temp=0, reasoning=none`, 37-tok prompt) | 54.47 tok/s | **65.38 tok/s** | `22.60 / 2.02 ms/st` | **+20.0%** |
| Greedy code (`d=1, temp=0, reasoning=none`, LRU prompt, post-merge) | — | **74.94 tok/s** | `21.54 / 2.02 ms/st` (`1.78 tok/st`) | — |
| Greedy code (`d=2, temp=0, reasoning=none`, 37-tok prompt) | 57.89 tok/s | **65.69–67.70 tok/s** | `25.79 / 2.24 ms/st` | **+13.5–17.0%** |
| Prod default (`d=1, temp=1.0, reasoning=max`) | — | **61.81 tok/s** | `22.04 / 2.03 ms/st` (`93.8%` hit) | — |
| Plain `T=1` (`--spec none, temp=0, gen=192`) | 48.89 tok/s | **53.97 tok/s** | no drafter | **+10.4%** |

### Live HTTP Server Concurrency (`serve/server.py`, `numactl --interleave=0,1`, `0.50%` idle CPU, `VmSwap: 0 kB`)

| Concurrency | Params | Aggregate tok/s | Per-stream tok/s | Notes |
|---:|---|---:|---:|---|
| `N=1` | `temp=0, reasoning=none`, 256 tok | **62.67** | 62.67 | peaked `69.6 tok/s` live (`step=24.6 ms`) |
| `N=1` | `temp=1.0, reasoning=max`, 256 tok | **61.66** | 61.66 | `ttft=0.36 s` |
| `N=2` | `temp=0`, 192 tok | **92.17** | 48.11 | `step=30.3 ms` |
| `N=3` | `temp=1.0`, 192 tok | **101.18** | 35.31 | peaked `115.7 tok/s` live (`step=27.1 ms`) |
| `N=4` | `temp=0`, 192 tok | **124.03** | 32.18 | `ttft=0.19 s` |
| `N=8` | `temp=0`, 128 tok | **126.63** | 17.77 | 0 CUDA errors, `0.50%` idle CPU |

Benchmarks & optimization by Gopi (`@gopinath87607`) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya

---

**Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607))** — [`fast-multi-gpu-cpu-maya`](https://github.com/gopinath87607/fast-multi-gpu-cpu-maya). See [`CREDITS.md`](../CREDITS.md), [`CITATION.cff`](../CITATION.cff), and [`AGENTS.md`](../AGENTS.md).
