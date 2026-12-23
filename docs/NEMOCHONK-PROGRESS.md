# NemoChonk-Nano-95B-A7B 1M — Prefill, Concurrency, MTP & Resource Progress Map

Chart: [`nemochonk-progress.svg`](nemochonk-progress.svg) (open in a browser).

Verified on `2× RTX 3060 12 GB (PCIe Gen3 x16) + 2× RTX 5060 8 GB (PCIe Gen3 x8)` + dual Xeon E5-2680 v4 (28 physical / 56 logical CPUs across NUMA nodes 0–1), `1M` context (`--ctx 1048576 --kv-fp8 1 --dense-fp8 1 --borrow 1`), DFlash2 (`--mtp 0`), 8 HTTP slots, `kv_pool_tokens=1048576`. Repo-code prompts, `temperature=0`, `seed=1`, `reasoning_effort=none`, 64 generated tokens unless noted.

## Final config and code changes

`nemochonk-nano-1m.json` / `nemochonk-nano-1m-dflash2.json`:
- `STRATA_NC_SCHED=mix`, `STRATA_NC_MIX_T=4096` (mix clamp raised from 1024 to 4096 in `nc_http_server.hpp`)
- `STRATA_NC_CPU_HT=0`, `STRATA_NC_CPU_SPIN_US=0`
- `--dflash2-depth 1`, `STRATA_NC_BATCH_DF2_DEPTH=1`, `STRATA_NC_BATCH_DF2_MAX_N=3`, `STRATA_NC_BATCH_DF2_ADAPT=1`
- `--splits 9,11,11,9` (balanced block split: max 11 blocks/GPU, avoids both the 12-block pipeline bottleneck and the 5060 cold-stream bottleneck)
- `--vram-reserve-gb 0.25` (more VRAM experts: `7,948/14,336`; ~550 MiB free per GPU after load)
- Lazy vision loading (`nc_engine.cu`, default on; `STRATA_NC_VISION_LAZY=0` restores eager load): text-only serving skips the ~4.6 GiB ViT host footprint at startup and loads it on the first image request.
- Retained `--lookup-max-t 16 --spec-max 15` so long repeated-suffix verification remains available.

`nemochonk-nano-1m-lowram.json`: same config with `--promote 0` (static eprof placement; no host duplicate of VRAM-resident experts). Saves ~20 GiB RAM at a modest speed/CPU cost (see §5).

DeepSeek config/code remain frozen at `c1aa1b19e`.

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

## 2. Mixed prefill + cached decode concurrency (the big win)

Scenarios: `mix2` = cached 1,143-token decode + fresh 1,634-token prefill; `mix3` = two cached decodes
(1,143 + 1,634) + fresh 2,300-token prefill. All generate 64 tokens.

| Scheduler / config | mix2 wall | mix2 cached decode | mix2 fresh prefill | mix2 fresh decode | mix3 wall | mix3 cached decode | mix3 fresh prefill | mix3 fresh decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| burst `PREFILL_Q=1024` (old config) | 5.125 s | 12.85 tok/s | 568.4 tok/s | 33.41 tok/s | 6.363 s | 9.97–10.43 tok/s | 655.8 tok/s | 27.93 tok/s |
| previous final: mix `MIX_T=1024` | 4.868 s | 13.09 tok/s | 586.7 tok/s | 31.42 tok/s | 6.152 s | 10.43–10.63 tok/s | 666.7 tok/s | 24.49 tok/s |
| **new final: mix `MIX_T=4096` + split 9/11/11/9 + d=1 + reserve 0.25** | **4.070 s** | **15.57 tok/s** | **809.7 tok/s** | **32.73 tok/s** | **4.882 s** | **12.97–13.06 tok/s** | **991.7 tok/s** | **25.93 tok/s** |

Versus baseline: mixed2 wall **−20.6%**, cached decode **+21%**, fresh prefill **+42%**; mixed3 wall **−23.3%**,
cached decode **+28%**, fresh prefill **+51%**. Versus the previous mix-1024 config: wall **−16.4% / −20.6%**,
fresh prefill **+38% / +49%**, cached decode **+19% / +25%**.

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

| Slots | Aggregate tok/s baseline | Aggregate tok/s new final | Per-slot tok/s (final) | Engine CPU cores base → final | System busy % base → final |
|---:|---:|---:|---|---|---|
| 1 | 38.10 | **44.11** | 44.1 | 5.82 → **3.95** | 10.55 → 7.72 |
| 2 | 69.95 | **71.99** | 35.6–36.4 | 6.30 → **3.53** | 12.83 → 7.23 |
| 3 | 89.64 | **92.35** | 30.8–31.4 | 6.00 → **3.04** | 12.48 → 6.18 |
| 4 | 104.62 | 102.81 | 25.7–26.3 | 3.36 → **2.72** | 7.48 → 5.70 |
| 6 | 119.66 | 116.33 | 19.4–20.0 | 2.74 → **2.33** | 5.92 → 4.70 |
| 8 | 132.03 | 129.72 | 16.2–16.8 | 2.29 → **1.85** | 5.21 → 4.11 |

Pure warm-decode scaling is roughly at parity with the previous burst baseline (±2–3%) while engine CPU per
aggregate token drops 16–49%. At 8 slots: **129.7 tok/s** aggregate using **1.85 engine CPU cores**. Mixed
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
  `VmSwap: 0 kB`, VRAM **37.6 GiB used / 39.9 GiB total**. Active warm decode: **3.0–4.4 engine CPU cores**;
  8-slot batch: **1.85 cores** for 129.7 tok/s aggregate.
- **CPU pooling**: `CPU_HT=0` parks HT sibling workers (warm512 `5.00 → 3.42` cores in earlier A/B; new split
  further reduces to `2.97` cores); `CPU_SPIN_US=0` adds ~6% CPU-second savings with no throughput loss.
- **Low-RAM config** (`nemochonk-nano-1m-lowram.json`, `--promote 0`, static eprof placement): Host RAM experts
  `44.62 → 23.75 GiB`, idle RSS **29.5 GiB** (saves ~20 GiB), load 30.3 s. Tradeoff: warm512 decode `48.8` vs
  `50.7 tok/s` (−3.8%), mix2 wall `4.192` vs `4.070 s` (+3%), mix3 wall `4.967` vs `4.882 s` (+1.7%), cached-decode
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
