# DeepSeek-V4.1-Flash 2.9bpw 1M — Prefill Progress Map

> **Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607))** — [`gopinath87607/fast-multi-gpu-cpu-maya`](https://github.com/gopinath87607/fast-multi-gpu-cpu-maya). All measurements and optimization experiments in this document were produced and credited to Gopi (`@gopinath87607`).

Chart: [`prefill-progress.svg`](prefill-progress.svg) (open in a browser).

Repo-code prompts from random source files in this repo; times are prefill seconds unless noted.
Cold/warm differences are noted where disk/Engram cache matters.

## Curve (prompt length vs prefill time)

```text
seconds
 75 |                                                    ● baseline 04a3 (100K cold)
    |                                                    ● sort/hybrid (100K warm)
 22 |                              ● 10K (19.5 warm / 22 cold)
 14 |                  ● 3K (14.1)
    |              ● 1.5K 9.18  ◇ cut_rows 10.37 (rejected for >=1152)
 13 |        ● 1028 baseline 13.50 (no skip)
    |        ○ 1028 hybrid 9.23   <-- skip+intra-chunk cut win
  9 |     ● 516 sort 8.63
    |     ○ 516 hybrid 6.67       <-- ~23% faster
  6 |   ● 451 sort 6.49 / ○ hybrid 5.57–6.18
  3 | ● 132 sort 3.38 / ○ hybrid 3.28
    +------------------------------------------------------------> prompt tokens (log)
      128  256  512  1K   1.5K 2K   3K       10K             100K
```

## Milestones

| Stage | 132 tok | 516 tok | 1028 tok | 1.5K | 3K | 10K warm | 100K |
|---|---:|---:|---:|---:|---:|---:|---:|
| Before CPU+GPU share | 4.74 | 12.15 | 16.86 | — | 15.47 | 22.06 | 80.78 s / 1237 tok/s |
| `47c584712` EXL3 CPU+GPU share | — | 9.29 | 14.14 | — | 13.68 | 19.63 | 74.60 s / 1340 tok/s |
| `04a3e86b2` + `CHUNK_MIN=64` | 3.53 | 8.95 | 13.50 | — | 14.39 (cold) | 19.6 (warm) | 75.45 s / 1325 tok/s (cold) |
| + profile-sorted CPU share | 3.38 | 8.63 | 12.55 | 9.18 | 14.11 | 19.52 | 74.20 s / 1347 tok/s (warm) |
| + hybrid YOCO cut (`<1152` tok) | **3.28** | **6.56–6.72** | **8.71–9.18** | 9.18 (baseline kept) | 14.11 (baseline kept) | 19.52 (baseline kept) | 74.20 (baseline kept) |

## Key structural notes

- `kYocoMin=1024` means prompt skip activates only when `n-128 >= 1024`, i.e. **n >= 1152**.
  Prompts below 1152 run decoder layers 20–39 over all rows, causing the 1024-token cliff.
- Intra-chunk cut (`DS4_YOCO_CUT_ROWS=1`) with a lower threshold wins where skip was previously disabled
  (451/516/1028 tokens), because it avoids a separate tail chunk re-streaming encoder experts.
- For prompts >=1152 tokens the original split-chunk skip pipeline overlap is faster, so the hybrid
  keeps the original path there.
- 1–3K single-chunk prompts are PCIe-bandwidth/pipeline limited: only one GPU streams experts at a
  time during sequential layer stages; multi-chunk prompts reach ~9–10 GB/s aggregate vs ~6 GB/s.

## Note on measurement noise

The 10:43–10:48 clean-config validation overlapped concurrent external `ptxas`/`cc1plus` builds and regular
UI/CPU work (~2+ cores busy), which inflated short-prompt times ~2–12% (e.g. 1028 tok 9.18 s vs 8.71 s
clean-ish; 132 tok 3.68 s vs 3.28 s).  Keep external builds idle when recording final numbers; the relative
hybrid gains were reproduced across both runs, and the long-prompt paths are identical to profile-sort.

## Cleaner short recheck (same hybrid config, external compilers idle)

| Prompt tokens | Prefill |
|---:|---:|
| 516 | **5.94 s** |
| 1028 | **8.47 s** |
| 1540 | **9.18 s** |
| 2052 | **10.00 s** |
| 3004 | **12.33 s** |

`MAYA_DS4_CPU_LANE=smt` was tested and rejected: it was 4–16% slower on prefill across these prompts.


## Cheapest-row CPU selection (`DS4_PREFILL_CPU_CHEAP=1`, H-seed prompts)

| Prompt tokens | Profile-sort hybrid | + cheapest-row CPU | Gain |
|---:|---:|---:|---:|
| 132 | 3.28 s | **2.07 s** | −37% |
| 260 | 5.02 s | **3.53 s** | −30% |
| 516 | 5.94 s | **4.63 s** | −22% |
| 1028 | 8.47 s | **6.24 s** | −26% |
| 1540 | 9.18 s | **7.44 s** | −19% |
| 2052 | 10.00 s | **7.37 s** | −26% |
| 3004 | 12.33 s | **9.17 s** | −26% |
| 10K cold/warm | 21.77 / 19.58 s | **20.23 / 19.17 s** | −7% / −2% |
| 100K cold/warm | 75.45 / 74.20 s | **75.74 / 73.22 s** | ~same / −1.3% |


## Final research pass (Dec 23, 2026)

No further wins beyond `c1aa1b19e`; all experimental code/config was reverted and the server restored
to the locked cheap-CPU configuration.  Rejected: decode draft-VRAM=40 (main expert slots lost),
Engram zone sorting=4096 (no cold gain), peer-GPU prompt sharing prototype (hung on first peer H2D
copy; documented in `docs/PREFILL-FIX.md`).
