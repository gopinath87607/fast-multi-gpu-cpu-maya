# NemoChonk-Nano-95B-A7B 1M — Concurrency, MTP & Resource Progress Map

Chart: [`nemochonk-progress.svg`](nemochonk-progress.svg) (open in a browser).

Verified on `2× RTX 3060 12 GB (PCIe Gen3 x16) + 2× RTX 5060 8 GB (PCIe Gen3 x8)` + dual Xeon E5-2680 v4 (28 physical / 56 logical CPUs across NUMA nodes 0–1), `1M` context (`--ctx 1048576 --kv-fp8 1 --dense-fp8 1 --borrow 1 --promote 4`), DFlash2 `d=2` (`--mtp 0`), 8 HTTP slots, `kv_pool_tokens=1048576`. Repo-code prompts, `temperature=0`, `seed=1`, `reasoning_effort=none`, 64 generated tokens unless noted.

**Final config (`nemochonk-nano-1m.json` / `nemochonk-nano-1m-dflash2.json`):**
`STRATA_NC_SCHED=mix`, `STRATA_NC_MIX_T=1024`, `STRATA_NC_CPU_HT=0`, `STRATA_NC_CPU_SPIN_US=0`, DFlash2 `d=2`, `STRATA_NC_BATCH_DF2=1` / `MAX_N=3` / `DEPTH=2` / `ADAPT=1`, `--mtp 0`.
DeepSeek config remains frozen at `c1aa1b19e`; these changes touch only NemoChonk config/docs/graph.

## 1. Prefill curve (fresh repo-code prompts, single request)

Measured after a warmup pair on `repo-code-512-H`, then once each on fresh prompts (`reused=0`).
Times are prefill seconds (`prompt_tokens / pp_tok_s`) from `[nc-http] ... JSON` logs.

```text
seconds
 34 |                                             ● 106,031 tok 34.09s (3,110 t/s)
    |                                             
  6 |                              ● 10,582 tok 6.14s (1,724 t/s)
  3 |                          ● 3,141 tok 2.92s (1,076 t/s)
    |                    ● 2,170 tok 2.65s (818 t/s)
    |                 ● 1,613 tok 2.13s (759 t/s)
  1 |        ● 1,168 tok 1.80s (647 t/s)
    |    ● 500 tok 1.04s (479 t/s)
    | ● 129 tok 0.51s (253 t/s)
  0 +---------------------------------------------> prompt tokens (log)
     128  256 512 1K   2K   4K    10K          100K
```

| Prompt tokens | Prefill | Prefill tok/s | Wall (8 gen) | Engine CPU s | VRAM hit |
|---:|---:|---:|---:|---:|---:|
| 129 | 0.510 s | 253.1 | 0.755 s | 3.39 | 89.1% |
| 500 | 1.044 s | 478.8 | 1.340 s | 4.86 | 90.1% |
| 1,168 | 1.804 s | 647.4 | 2.056 s | 9.34 | 79.5% |
| 1,613 | 2.125 s | 759.0 | 2.419 s | 8.96 | 89.3% |
| 2,170 | 2.653 s | 818.0 | 3.020 s | 14.96 | 85.0% |
| 3,141 | 2.919 s | 1,076.1 | 3.153 s | 16.59 | 88.2% |
| 10,582 | 6.138 s | 1,724.1 | 6.399 s | 43.42 | 84.3% |
| 106,031 | 34.090 s | 3,110.3 | 34.449 s | 371.83 | 84.7% |

Single-request prefill throughput/time is unchanged vs baseline burst (`±2%` across all points), while engine CPU seconds
drop 2–19% on short/medium prompts (bit-exact prompt path, fewer HT workers + no worker spin). See chart left panel.

## 2. Concurrent warm-decode scaling (1–8 slots, cached prompts)

Eight distinct 1,151-token repo-code prompts were warmed sequentially, then N at a time for 64 tokens each
(`cached_tokens == prompt_tokens` for every request).

| Slots | Aggregate tok/s baseline burst | Aggregate tok/s final | Per-slot tok/s (final) | System busy % base → final | Engine CPU cores@1/2/3/8 slots (base → final) |
|---:|---:|---:|---|---:|---|
| 1 | 38.10 | **44.23** | 44.23 | 10.55 → 8.53 | 5.8 → 4.2 |
| 2 | 69.95 | **71.27** | 35.6 / 36.0 | 12.83 → 7.94 | 6.3 → 3.7 |
| 3 | 89.64 | 87.95 | 29.3–29.8 | 12.48 → 7.88 | 6.0 → 3.5 |
| 4 | 104.62 | 103.02 | 25.8–26.3 | 7.48 → 6.33 | 3.4 → 3.2 |
| 6 | 119.66 | 117.11 | 19.5–20.1 | 5.92 → 6.14 | 2.0 → 1.7 |
| 8 | 132.03 | **131.69** | 16.5–17.1 | 5.21 → 4.77 | 2.3 → 2.1 |

- Baseline = `STRATA_NC_SCHED=burst`, default CPU HT/spin.
- Final = `mix` / `MIX_T=1024` / `CPU_HT=0` / `CPU_SPIN_US=0`.
- 4–8 concurrent slots run plain batched decode beyond DFlash2's `BATCH_DF2_MAX_N=3`; all slots remain cached,
  no KV swap, aggregate decode scales ~3× from 1 to 8 slots while CPU cores per token fall ~6×.
- 8-slot aggregate **131.7 tok/s** uses only **2.1 engine CPU cores** (~4.8% of 56 logical CPUs).

## 3. Mixed prefill + cached decode (the real concurrency slowdown)

Scenarios: `mix2` = cached 1,143-token decode + fresh 1,634-token prefill; `mix3` = two cached decodes
(1,143 + 1,634) + fresh 2,300-token prefill. All generate 64 tokens.

| Scheduler / config | mix2 wall | mix2 cached decode | mix2 fresh prefill | mix3 wall | mix3 cached decode | mix3 fresh prefill |
|---|---:|---:|---:|---:|---:|---:|
| burst, `PREFILL_Q=1024`, `DECODE_BURST=8` (old) | 5.125 s | 12.85 tok/s | 568.4 tok/s | 6.363 s | 9.97–10.43 tok/s | 655.8 tok/s |
| burst `PREFILL_Q=256` (rejected) | 7.446 s | 12.70 tok/s | 360.3 tok/s | 8.964 s | 9.40–9.45 tok/s | 433.6 tok/s |
| burst `PREFILL_Q=128` (rejected) | 7.020 s | 16.34 tok/s | 408.9 tok/s | 8.236 s | 13.41–13.48 tok/s | 506.3 tok/s |
| mix `MIX_T=1024` | **4.838 s** | **13.17 tok/s** | **587.1 tok/s** | 6.179 s | 10.36–10.55 tok/s | 668.3 tok/s |
| mix `MIX_T=512` (rejected) | 5.704 s | 11.19 tok/s | 449.8 tok/s | 7.189 s | 8.95–9.17 tok/s | 519.9 tok/s |
| mix `MIX_T=256` (rejected) | 6.764 s | 9.68 tok/s | 355.0 tok/s | 8.076 s | 8.22–8.32 tok/s | 422.9 tok/s |
| mix `MIX_T=128` (rejected) | 7.518 s | 8.75 tok/s | 305.5 tok/s | 9.028 s | 7.57–7.63 tok/s | 362.8 tok/s |
| **final** mix 1024 + `CPU_HT=0` + `CPU_SPIN_US=0` | 4.868 s | 13.09 tok/s | 586.7 tok/s | **6.152 s** | 10.43–10.63 tok/s | 666.7 tok/s |

Why small chunks lose: per-chunk/per-step fixed overhead dominates below ~1K tokens; 128/256-token burst chunks drop
prefill efficiency to ~220–406 tok/s (vs 620 tok/s at 1024), so cached decode gets more tokens only by making total
latency 37–45% worse. `MIX_T=1024` is the default and clamp maximum: it overlaps the cached decode token with a
large 1,023-token mixed forward step, giving the lowest total wall and best fresh-prefill throughput while keeping
cached decode moving. Mixed2 wall improves 5.0% (5.125→4.868 s); mix3 wall improves 3.3% (6.363→6.152 s).

## 4. Native MTP (`--mtp 1 --mtp-depth 2`) validation

MTP-only means removing the `--dflash2` flags and enabling `--spec auto --mtp 1 --mtp-depth 2` with
`STRATA_NC_BATCH_MTP=1`, `STRATA_NC_BATCH_MTP_MAX_N=3`, `STRATA_NC_DRAFT_HEAD_Q4=1` (full 262,144-row MXFP4 draft head, 408 MiB).

| Config | Scheduler | warm 512 decode | cold 512 wall | warm 1024 fresh decode | mix2 wall / cached / fresh | mix3 wall / cached / fresh | Host RAM experts | Notes |
|---|---|---:|---:|---:|---|---|---:|---|
| DFlash2 final | mix 1024 | 51.33 tok/s | 3.030 s | 42.23 tok/s | 4.868 s / 13.09 / 31.42 | 6.152 s / 10.53 / 24.49 | 44.62 GiB | spec works in mixed concurrency |
| MTP-only | burst 1024 | **57.27 tok/s** | 2.950 s | 39.23 tok/s | 5.275 s / 11.99 / 29.49 | 6.973 s / 9.82 / 23.37 | 46.22 GiB | single-stream spec 56.9% accept |
| MTP-only | mix 1024 | 52.82 tok/s | 2.929 s | 44.68 tok/s | 4.850 s / 13.24 / 31.71 | 5.878 s / 11.03 / 26.44 | 46.22 GiB | mixed step invalidates `mtp_pos` → spec=0 |

MTP is real and attractive for single-stream decode (`52.8–57.3` warm tok/s vs `51.3` final DFlash2; `56.9%` draft
accept), and under `mix` its total concurrency walls are comparable/slightly better on the single-sample mix3 run.
It is **not enabled by default** because:
1. `step_mixed_batch` writes main-layer DSA KV but not the separate MTP DSA cache, so it sets `mtp_pos = -1` for the
   prefill slot (and decode slots during a mixed step); mixed-scheduler requests fall back to plain decode (`spec=0.0%`).
   Burst retains MTP speculation but had worse mixed walls than DFlash2 mix.
2. It costs +1.60 GiB Host RAM experts (46.22 vs 44.62 GiB), an extra 512-expert MTP MoE layer (`14,848` total
   experts vs `14,336`), plus MTP DSA KV (`kv=1.91 GiB` on the owning GPU vs `1.27 GiB`) and a 408 MiB full-vocab
   MXFP4 draft head (vs 102 MiB 64K shortlist for DFlash2).
3. DFlash2's 64K shortlist + 5-layer batched drafter keeps concurrent mixed decode speculative with lower memory.

To opt into MTP as an alternative, remove the `--dflash2*` flags and add `--mtp 1 --mtp-depth 2`,
`STRATA_NC_BATCH_MTP=1`; use `burst` if you need MTP speculation preserved during prefills.

## 5. CPU/resource tuning (`CPU_HT=0`, `CPU_SPIN_US=0`)

Engine CPU cores = `engine_cpu_sec / wall_s` from `/proc/<pid>/stat`; full-system busy is `/proc/stat` across all 56
logical CPUs. Same `mix MIX_T=1024` config for all rows.

| Config | warm 512 cores / wall | cold 512 cores | mix2 cores | mix3 warm cores | warm 512 decode |
|---|---:|---:|---:|---:|---:|
| baseline (HT on, spin 800 µs) | 5.00 / 1.269 s | 4.35 | 5.26 | 5.96 | 50.41 tok/s |
| `CPU_HT=0` only | 3.63 / 1.245 s | 3.71 | 4.39 | 4.08 | 51.39 tok/s |
| `CPU_SPIN_US=0` only | 4.97 / 1.309 s | 4.60 | 5.08 | 5.61 | 48.87 tok/s |
| **`CPU_HT=0` + `CPU_SPIN_US=0` (final)** | **3.42 / 1.247 s** | **3.55** | **4.26** | **3.74** | **51.33 tok/s** |

Parking HT siblings (`CPU_HT=0`) removes the 26 logical sibling workers during decode, cutting engine CPU ~25–30%
with no throughput loss (slightly faster due less L1/FMA contention). `CPU_SPIN_US=0` alone is neutral; combined
with HT0 it trims another ~6% CPU seconds without measurable wall/throughput cost. Final load log: `CPU=26 thr
(pf=26, ... numa node0=13t node1=13t)`.

Idle after validation (two 5 s samples): **0.4% system busy, 0.6–0.8% engine CPU, 0–3% GPU util (0% steady),
54.4 GiB RSS, 0 swap, 37.2 GiB VRAM used** (11.6 / 7.5 / 7.4 / 11.6 GiB across the four GPUs;
`7,808/14,336` VRAM experts resident, `44.62 GiB` Host RAM experts).

## 6. Rejected experiments (summary)

- **Burst small prefill quanta** `PREFILL_Q=128/256`: lowers prefill chunk efficiency to 305–433 tok/s and raises
  mix2/mix3 walls to 7.0–9.0 s; rejected.
- **Smaller mix slabs** `MIX_T=512/256/128`: per-step overhead drops fresh prefill to 450/355/305 tok/s and worsens
  walls monotonically; `MIX_T=1024` kept.
- **`CPU_SPIN_US=0` alone**: no active-CPU reduction (4.60 vs 4.35 cores cold; 4.97 vs 5.00 warm), slightly slower
  warm decode; kept only as the small additive win on top of `CPU_HT=0`.
- **MTP as default** (`--mtp 1 --mtp-depth 2`, DFlash2 off): +1.6 GiB host experts / full-vocab draft head, mixed-mode
  MTP history invalidation (`spec=0`), and no concurrency wall win over DFlash2 `mix`; documented alternative above.
- **Burst scheduler** (original config): mixed2 wall 5.125 s vs 4.868 s final, mixed3 6.363 vs 6.152 s; replaced by `mix`.
