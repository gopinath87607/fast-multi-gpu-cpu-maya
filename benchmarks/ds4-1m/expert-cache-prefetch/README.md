# DeepSeek-V4.1-Flash 2.9bpw · 1M RAM-pin Multi-GPU Expert Cache & Back-to-Back Prefetch Benchmarks

> Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya

Controlled cold-page-cache A/B benchmarks (`temperature=0`) evaluating the multi-GPU expert-cache, GPU-NUMA binding, and back-to-back Copy Engine decode prefetch optimizations in `src/ds4/ds4_model.cu` and `src/ds4/ds4_exl3_stream.cuh` on `maya-ds4-1214-1m-rampin.json`.

- **Hardware**: 2× RTX 3060 12 GB + 2× RTX 5060 8 GB (40 GB VRAM total), 2× Xeon E5-2680 v4 (28 physical cores, AVX2), 247 GiB DDR4 RAM.
- **Model**: `DeepSeek-V4.1-Flash-1214-2.9bpw` (196 GB EXL3 experts RAM-pinned via `--mmap-experts off`, 6 GB Engram scale tables locked via `pin_scales`, 1M context).
- **Full research & architecture report**: `docs/DS4-EXPERT-CACHE-PREFETCH.md` and `docs/DS4-SPEED-OPT.md`.

## A/B Sweep Summary (All 12 Runs)

Each run drops page cache for all 43 model shards, launches `build-check/maya-ds4` on port `18080`, and runs 6 deterministic greedy prompts (`code_cold` 557→512, `code_warm` 1→512, `ocean` 330→512, `math_long` 145→1024, `prefill_2k` 2230→16, `prefill_10k` 11315→16):

| Run | Config | VRAM slots | Pin (s) | `code_cold` | `code_warm` | `ocean` | `math_long` | **4-Prompt Mean** | `pp 557 / 2K / 10K` | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `run1_baseline` | Baseline (`INT=2, STREAM=2, CE=0`) | 1,781 | 22.2 | 17.81 (73.0%) | 18.65 (73.5%) | 18.04 (73.7%) | 21.60 (76.4%) | **19.03** | 111.7 / 296.5 / 679.9 | `21/43` GPU-local (prior serial pin was 152.5 s) |
| `run2_p2_numa_probe` | P2 (`INT=3, DIRECT_PP, IDLE_HEAD, NUMA_PEER`) + `AHEAD_RAM=1` probe | 1,781 | 21.0 | 17.61 (73.5%) | 18.54 (74.2%) | 17.92 (74.4%) | 21.92 (77.4%) | **19.00** | 127.1 / 295.5 / 682.1 | `43/43` GPU-local; probe: 64–66% miss recall |
| `run3_p3_p4_ce_prefetch` | P2 + `EAGER, CE=1, OVERLAP=1, PF=2,1,1,2` (no backpressure) | 1,694 | 21.6 | 19.25 (77.5%) | 16.45 (80.3%) | 16.66 (81.1%) | 22.16 (82.7%) | **18.63** | 131.8 / 295.6 / 674.1 | `OD.cst` FIFO pileup (`ready=16–33%`); fixed in later runs |
| `run4_smart_pf1_ce_lazy` | `LAZY=1 + CE=2` (diagnostic) | 1,779 | 21.8 | 11.45 (71.0%) | 20.26 (68.8%) | 17.85 (71.1%) | 21.70 (74.3%) | **17.82** | 108.7 / 275.2 / 670.2 | Proved `x3s_ce_th` + `LAZY` deadlock (now guarded in code) |
| `run5_lazy_pf_only` | `LAZY=1 + SMART` tail wait (diagnostic) | 1,776 | 23.6 | 11.72 (70.4%) | 18.30 (71.9%) | 17.99 (72.5%) | 21.71 (74.1%) | **17.43** | 130.0 / 293.0 / 682.3 | Proved tail wait requires `EAGER`; `LAZY` needs `READY_ONLY=1` |
| `run6_lazy_ro_pf1111` | P2 + `STREAM=1, MAX=0, LAZY=1, PF=1,1,1,1, RO=1` | 1,782 | 21.6 | 17.77 (73.1%) | 20.44 (71.8%) | 17.72 (73.3%) | 22.07 (77.0%) | **19.50** | 127.1 / 299.1 / 688.4 | 0 timeouts; prefetch alone +2.5% |
| `run7_lazy_ro_pf2112_smpeer` | P2 + `STREAM=2, MAX=0, CE=0, LAZY=1, NUMA_PEER=1, PF=2,1,1,2, RO=1` | 1,782 | 21.8 | 18.41 (74.3%) | 20.00 (74.0%) | 19.17 (76.2%) | 23.42 (78.9%) | **20.25** | 130.1 / 287.1 / 684.0 | 0 timeouts; 311–343 MiB free/GPU |
| `run8_nostream_p2` | P2 + `DS4_EXL3_STREAM=0` (no-stream reference) | 1,782 | 21.5 | 17.51 (69.9%) | 18.79 (72.3%) | 17.68 (69.9%) | 22.22 (73.4%) | **19.05** | 131.4 / 295.4 / 684.0 | Zero-streaming reference with P2 NUMA |
| `run9_lazy_ro_pf_tuned` | Run 7 + `T2=4, PEER_MAX=2,1,1,2, OVH=0.05, AHEAD_EXTRA=4` | 1,784 | 21.7 | 17.92 (73.6%) | 19.41 (77.0%) | 20.32 (78.4%) | 22.79 (78.0%) | **20.11** | 128.6 / 297.1 / 686.3 | `AHEAD_EXTRA=4` diluted precision (`51%→40%`) |
| `run10_eager_ce2_pf_smart` | P2 + `EAGER, CE=2, MAX=0, PF=2,1,1,2, SMART, T2=4, AHEAD_EXTRA=4` | 1,700 | 22.4 | 18.28 (75.2%) | 21.23 (75.1%) | 18.04 (76.1%) | 23.39 (79.0%) | **20.24** | 130.2 / 291.2 / 680.0 | -82 VRAM slots (`CUDA0` 273 MiB free) |
| `run11_lazy_ro_pf_pp2` | P2 + `LAZY=1, CE=0, MAX=0, PF=2,1,1,2, RO=1, T2=4, BP=2, PEER_MAX=2,1,1,2, OVH=0.15` | 1,782 | 21.2 | 17.84 (75.0%) | 21.28 (75.2%) | 19.47 (77.3%) | 23.47 (79.6%) | **20.52** (20.87 wgt) | 131.5 / 295.5 / 684.2 | `88.90 ms/rnd`, `1.289 ms` CPU/call |
| `run12_eager_ce2_pf_pp2` | P2 + `EAGER, CE=2, MAX=0, PF=2,1,1,2, SMART, T2=4, BP=2, PEER_MAX=1` | 1,698 | 22.2 | 18.54 (75.2%) | 19.43 (76.7%) | 18.03 (76.2%) | 23.18 (80.0%) | **19.80** | 125.8 / 293.2 / 674.0 | Outperformed by `LAZY` across decode & prefill |
| `run13_lend3_all` | Run 11 + **`DS4_EXL3_LEND=3`** (`c.ring` + fixed part-1 lent in `Dev::tail`), `RECENT=28` | **2,031** | 21.6 | **20.10** (75.5%) | 19.44 (78.7%) | 18.42 (75.5%) | **23.89** (80.0%) | **20.46** (**20.90 wgt**) | 120.0 / 293.4 / 680.9 | **+249 slots** (`868` static); `87.29 ms/rnd` (`1r: 65.7 ms`, `2r: 92.9 ms`) |
| `run14_lend3_draft48` | Run 13 + `MAYA_DS4_DRAFT_VRAM=48` | 2,009 | 21.3 | 18.82 (76.2%) | 19.22 (78.0%) | 18.94 (78.3%) | 23.62 (79.7%) | **20.15** (20.61 wgt) | 120.1 / 286.6 / 672.2 | Traded 22 CUDA0 trunk slots; keep `DRAFT_VRAM=32` |
| **`run15_lend3_rec32`** | **Winner (active): Run 11 + `DS4_EXL3_LEND=3` + `DS4_RECENT=32`** | **2,031** | **21.5** | **18.72** (76.7%) | **19.61** (79.1%) | **19.20** (78.4%) | **23.88** (80.2%) | **20.35** (20.81 wgt) | 119.8 / 288.6 / 680.5 | **Active in `maya-ds4-1214-1m-rampin.json`! `78.60%` mean hit, `1.187 ms` CPU/call (-9.5%), `81.68 ms/rnd` (`2r: 90.8 ms`, `3r: 110.9 ms`, `4r: 125.6 ms`, `5r: 129.7 ms`); `DS4_CHECK_LEND=1` verified bit-exact** |

## Reproducing

Stop any live `maya-ds4` server first (keep `pin_scales` running), then run:

```bash
python3 benchmarks/ds4-1m/expert-cache-prefetch/bench_ds4.py \
  --tag verify_winner \
  --out-dir /tmp/ds4-bench \
  --port 18080
```

## Files

- `bench_ds4.py` — controlled cold-page-cache A/B benchmark runner.
- `bench_ds4_live.py` — quick live-server benchmark against `http://127.0.0.1:8080`.
- `results/summary.txt` — compact table of all 15 runs.
- `results/run{1..15}_*.result.json` — raw structured metrics, slot allocations, and `x3s` telemetry for all 15 runs.
- `results/final_verify_checks.txt` — full `MAYA_DS4_LOAD_CHECKS=1` bit-exact verification log on Run 11 (`LEND=1`).
- `results/final_verify_lend3.txt` — full `MAYA_DS4_LOAD_CHECKS=1` + `DS4_CHECK_LEND=1` byte-for-byte lend/restore verification log on `DS4_EXL3_LEND=3`.
