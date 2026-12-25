# DeepSeek-V4.1-Flash 2.9bpw · 1M context · decode/prefill audit

Hardware: 2× RTX 3060 12 GB + 2× RTX 5060 8 GB, 2× Xeon E5-2680 v4 (28 physical cores,
AVX2), 247 GiB RAM, 1M context, page-cache EXL3 2.9bpw pack (196 GB experts), 4 GPUs.
Engine: `build-check/maya-ds4` (Project Maya v1.2.16 + local DS4 work), 28 CPU-lane threads.

## Final configuration

`maya-ds4-1214-1m.json` (also `maya-ds4-1214-1m-fast.json`) is the measured best 1M setup:

- `--max-context 1048576 --reserve-mib 350 --mmap-experts on --cpu-threads 38` (28 lane threads)
- `MAYA_DS4_RESTORE_TAIL=0` (drops only the 512-row tail restore point; system/turn marks kept)
- `DS4_RECENT_FIT=2` (enables the dynamic recent-slot half of the expert cache; 28/layer)
- `DS4_ENGRAM_CACHE_MB=8192` (8 GB Engram row cache; large prefill-agentic baselines thrash at 1.5 GB)
- target expert files (199 GB) pinned in RAM with `tools/ds4/pin_experts` under
  `numactl --interleave=0,1`; launch via `tools/ds4/start-ds4-1m-fast.sh`
- `--expert-profile data/expert-profile-1214-2.9bpw-workload.bin` (blended workload profile;
  historical backup `data/expert-profile-1214-2.9bpw-historical.bin`)
- default cache swap policy (1.25 / 1.0 / 0.90), DSpark on GPU0 with `DRAFT_VRAM=32`, 4 GPUs,
  `--dspark-conf 0.60`, `prompt_lookup` on.

Launch (same as the server command):

```bash
cd /home/gopi/strata-deepseek4 && exec /usr/bin/numactl --interleave=0,1 \
  "/home/gopi/project-maya/.venv/bin/python" "/home/gopi/strata-deepseek4/serve/server.py" \
  --engine maya --config "/home/gopi/strata-deepseek4/maya-ds4-1214-1m.json" --port 8080 --open
```

## Headline results (warm, 512-token raii/ocean prompts)

| Config | Code | Ocean | Mean | VRAM hit | CPU-lane share |
|---|---|---|---|---|---|
| 1M base (page-cache, static profile only, no recent slots) | 19.67 | 17.53 | 18.60 | 69.9% | 30.1% |
| `DS4_RECENT_FIT=2` | 19.99 | 17.99 | 18.99 | 71.6% | 28.5% |
| `RECENT_FIT=2` + workload-refreshed profile | **20.24** | **18.02** | **19.13** | 70.6% | 29.5% |
| best single code run (profile refresh) | 20.51 | — | — | 74–76% | 24–27% |

Run-to-run variance is ±0.5–1.0 tok/s; cold first answers are lower. 20+ is reached on code
(best 20.2–20.5); the two-prompt mean is ~18.8–19.1 (target 20+ mean not reached).

Prefill (warm, tail restore off): 1,840 tokens 8.78–8.93 s (~206–210 tok/s); 9,840 tokens
14.85–15.60 s; 58,840 tokens 37.9–39.4 s; 117,640 tokens 68.0 s (1,730 tok/s).
Prefix reuse 1,839/1,840 reused in 76 ms.

## Expert-cache audit

- 15,360 trunk experts; ~1,800 VRAM slots (~12%). Default split kept **0 recent slots** per layer
  (`37 slots - 36 statics, 0 recent`), so only static profile-hot slots were active.
- `DS4_RECENT_FIT=2` gives each layer its recent set (`8 statics, 28 recent, 1 spare`); 40 layers.
  Hit 69.9→71.6%, CPU lane 30.1→28.5%, mean 18.60→18.99.
- Tuning results (ocean or code): `RECENT=24/32` 19.83/19.88 (code); `FILLS=1` 18.80 mean;
  `NEED=1` 15.76 code; `NEED=3` 19.46; `WIN=16` 19.18; `DECAY=0.8` 17.59 ocean;
  eager swap (1.0/0.5/0.85) ocean 18.4–18.9 but code 18.4–19.3, mean no gain; reverted.
- VRAM reclaim: slab/W16/AI_RUN lowering raised hit to 74.9% but decode flat (19.81);
  reserve250/late160 hit 75.0% but decode 19.33; chunk4096 neutral. Base buffers kept.

## Workload-refreshed profile

4 calibration prompts (page cache, asyncio limiter, B-tree, SPSC ring buffer; 512 output tokens
each) added 614,850 picks to the 1.137-billion historical profile. `tools/refresh_ds4_profile.py
--layers 43 --experts 384 --recent-weight 0.8`. Held-out code 20.04→20.24, ocean 17.77→18.02,
mean +1.2%; adopted.

## DSpark / GPU experiments

| Change | Result |
|---|---|
| base DSpark GPU0, 32 VRAM experts/block | best (~20.2 code) |
| `--dspark off` | 16.36 |
| `DRAFT_VRAM=0,0,0` (experts on CPU) | 17.52 |
| `DRAFT_VRAM=16/48/64/96` | 19.85 / 20.07 / 19.27 / 18.21 |
| `DRAFT_VRAM=48,32,24` | 19.12 |
| drafter spread `3,1,2` | 18.87 |
| drafter on CUDA3 (`3,3,3`) | 19.87 |
| `--gpus 0,1,2` (3 GPUs) / `0,3` (2 GPUs) | 15.16 / 15.96 |

Drafter must stay on GPU0 with 32 slots/block; all four GPUs are required.

## CPU-lane experiments

- 22 ordered workers 16.76, 24 ≈17.2, SMT 56 threads 11.63; 28 physical cores best.
- 28-worker socket-interleaved order 18.25 vs natural 28 (~20.0); natural order best.
- `CPU_SPLIT_COLS=0` 19.86; lane spin 5 ms 19.06; defaults best.

## RAM-pin / alternative engines / splits

- RAM-pinned streaming (`--mmap-experts off`, `STREAM=2`, fit2): mean 18.45, RSS 200 GB, 0 swap;
  slower than page-cache. RAM-pin + `DRAFT_VRAM=64` with drop-cache=0: 192 GB RSS, 6.4 GB swap,
  stuck >7 min; aborted.
- Project Maya v1.2.30 engine (`/home/gopi/project-maya/build/maya-ds4`, auto split) loaded the
  pack but was much slower: code 16.98, ocean 13.81, mean 15.39, hit 56.5%, CPU lane 43.5%;
  rejected. v1.2.16 + tuned split retained.
- Balanced split (10/10/10/10 layers, `DS4_SPLIT=5,5,5,5,5@0,5@1,5@2,5@3`): code 18.66,
  ocean 17.74, mean 18.20; rejected; original 10/8/8/14 split kept.

## N-gram / Engram side by side

| Side | Capacity | Measured | Result |
|---|---|---|---|
| Expert cache | ~1,800 VRAM slots / 15,360 experts | hit 70–72%, CPU lane 28–31% | decode bottleneck |
| Engram row cache | 1.5 GB, 6.10M rows, 64 threads | 9.8K prompt: 472,752 lookups, 99.3% hits, 3,104 row reads; code256: 96.7% hits; `engram_ms` 0.8–1.9 ms/token | healthy, not bottleneck; 4 GB cache gave no gain (620 vs 616 tok/s prefill) |
| Prompt-lookup drafter | suffix-draft 3 | normal code: 0–2 offers vs DSpark 117–140; repetitive prompt: lookup 100/117 kept vs DSpark 67/79, total 167/196, 23.33 tok/s | works on repeats only |

## Files

- `multi_decode.py` — warm code/ocean decode + hit/CPU-lane benchmark.
- `long_decode.py` — 512 warmup + 512 measured steady-state probe (uses `PERF_LOG`).
- `engram_bench.py` — Engram row-cache vs expert-cache side-by-side + lookup stats.
- `restart_cfg.sh` — stop old engine, start config via numactl, wait for `/health`.
- `results/` — raw sweep outputs captured on the host.
- `expert-cache-prefetch/` — 2026-12-25 1M RAM-pin multi-GPU expert-cache, GPU-NUMA binding, and back-to-back Copy Engine prefetch A/B suite (`bench_ds4.py`, `bench_ds4_live.py`, 12 raw `.result.json` runs, and `MAYA_DS4_LOAD_CHECKS=1` verification log; active winner `20.52 tok/s` mean).
- `exl3-kernels/` — standalone AVX2 CPU & CUDA (`sm_86`/`sm_120`) EXL3 microbenchmark and golden-parity harnesses (`bench_cpu_ds4.cpp`, `bench_cuda_ds4.cu`, `cuda_verify_bench.cu`).

Raw results from earlier sweeps that predate the 08:53 host reboot were summarized into this
README and `docs/DS4-SPEED-OPT.md`; the saved `.out` files here are the post-reboot runs.
