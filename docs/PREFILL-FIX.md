# 1M prefill regression: cause and fix

## 2026-12-22 update: the persisted expert profile poisoned placement

The engine writes every run's learned routing counts back into the `--expert-profile` file.
After repeated runs, `data/expert-profile-1214-2.9bpw-workload.bin` had grown from the committed
19.2M-count workload seed to 79.5M counts.  That changed which experts occupy the static VRAM
slots and, measured with the same pinned experts and same ~25 GB Engram reads:

| profile | 150K diverse prefill (cold Engram cache) | tok/s |
| --- | --- | --- |
| committed workload seed (19.2M) | 157.4 s | 953 |
| mutated live profile (79.5M) | 256.6–308.8 s | 486–615 |

**Fix:** restore `data/expert-profile-1214-2.9bpw-workload.bin` to the committed seed and pass
`--profile-readonly` in the 1M configs so live runs cannot overwrite it.  Keep a seed copy before
any deliberate profile-refresh experiment.

Also fixed in `tools/ds4/start-ds4-1m-fast.sh`: a stale `pin_experts.log` containing `all locked`
from a previous launch could satisfy the wait before the new pin had locked the pages.  The current
launcher uses RAM-pinned experts + `pin_scales`, stops any old `pin_experts`, and waits for the scale
lock (`Mlocked` ≥ 5.5M kB) before starting the engine.

Tested and rejected for prefill: `MAYA_DS4_EG_RANDOM=1` (295 s),
`DS4_ENGRAM_PREFETCH=1` with fixed chunk lookahead (serializes the tables) and deeper engine-side
Engram read-ahead (variable/slower on the fluctuating NVMe).  Leave them off.

### Engram scale-table pinning (GPU hiccups on cold 60K+ prompts)

On a cold Engram table every lookup reads two 4 KB pages: the 256-byte weight row plus the
8-byte FP8 scale row.  Keeping the two small scale tensors (**6.0 GB total**, from
`maya-ds4/tensors.txt`) resident removes half of the random SSD reads and stops GPU0/GPU2 (the
Engram layers 1 and 14) from stalling the other GPUs.

- `tools/ds4/pin_scales.c` / `pin_scales`: maps, touches and `mlock`s the two `.engram.embed.scale`
  ranges under `numactl --interleave=0,1`; stays alive and checks `mincore` every 5 s, re-faulting
  and re-locking the ranges if memory pressure ever reclaims pages.
- `tools/ds4/start-ds4-1m-fast.sh` now launches the **RAM-pinned expert** config
  (`maya-ds4-1214-1m-rampin.json`, `--mmap-experts off`), stops any page-cache `pin_experts`,
  checks the scale pin is alive with `Mlocked` ≥ 5.5M kB, drops clean page-cache copies of the
  model files to avoid double-residency swap, and then execs the server.

Measured 62,055-token cold prompt (stock engine, direct/ordered prefetch off):

| setup | wall | disk read | GPU stalls |
| --- | --- | --- | --- |
| experts only (page cache) | 131.2 s | 13.78 GB | GPU0/GPU2 stall on Engram chunks |
| experts + scales pinned (page cache) | **60.6 s (1,024 tok/s)** | **8.35 GB** | only first-chunk startup; all GPUs busy after |
| **RAM-pinned experts + scales** | **55.2 s (1,125 tok/s)** | **8.34 GB** | **only 2–4 s startup; 4 GPUs busy after** |

Note: the NVMe here shows large run-to-run random-read variance (fio 4K QD64/QD256 from ~8k to
~65k IOPS); compare timings with the disk state in mind.

### RAM-pinned experts + scale pin (current fast launcher)

`maya-ds4-1214-1m-rampin.json` uses the old RAM-resident expert copy (`--mmap-experts off`,
`DS4_EXL3_STREAM=2`, `AUTO=1`, `DS4_PACKED_INTERLEAVE=2`) with the clean seed profile
(`--profile-readonly`), the 8 GB Engram row cache and 64 reader threads.  `pin_scales` keeps the
6 GB scale tables resident; no `pin_experts` page-cache daemon is used, so experts no longer
compete with Engram page cache.

Verified on the 4-GPU FastMaya rig (no engine swap, no engine swap-out):

| workload | page-cache experts + scales | **RAM-pinned experts + scales** |
| --- | --- | --- |
| short decode 512 tok, mean code/ocean | 18.91 tok/s | **18.86 tok/s** (code 19.97, ocean 17.75) |
| short decode hit / CPU lane | 70.8% / 29.3% | **75.2% / 24.9%** |
| cold **62,055** tok prefill | 60.7 s = 1,023 tok/s | **55.2 s = 1,125 tok/s** |
| decode at 62K context, 64 tok | — | **21.22 tok/s** (3.02 s) |
| cold **450,004** tok prefill | 498.1 s = 903 tok/s | **384.6 s = 1,170 tok/s** |
| decode at 450K context, 64 tok | 12.66 tok/s (5.05 s) | **24.91 tok/s** (2.57 s) |
| disk read 450K | 45.5 GB | 45.7 GB |
| engine `VmSwap` | 0 kB | **0 kB** |

GPU checks (`nvidia-smi dmon -s pucm -d 1`): a full cold 60K run (53.0 s = 1,171 tok/s, 32 decode
tokens = 28.93 tok/s) had **only the first startup sample idle on all GPUs, then all four GPUs at
100% for every sample during prefill**; a 450K tail capture (26 s) had **zero** idle samples on
any GPU.  The previous 131 s / 498 s runs stalled for tens of seconds per chunk.  The `pin_scales`
watchdog also logged restoring 44 reclaimed pages on map 0 during the 450K run, keeping the scale
pin intact.  RAM-pin load is cold (~200 GB anonymous copy, ~430 s from this NVMe at ~0.5 GB/s); the
launcher drops file page cache first so load uses **0 kB swap** (verified `SwapFree` delta 0).  The
450K run had only ~3.7 MB of system swap-out from desktop apps; engine `VmSwap` stayed 0 kB.

### Repo code-context sweep and remaining cold-Engram stalls

Random source chunks from this repo (fresh prompts, 256 decode tokens, engine `VmSwap` 0 kB):

| Context | Prompt tokens | Prefill | Decode | Disk read |
|---|---:|---:|---:|---:|
| 3K | 3,003 | 16.18 s = 185.6 tok/s | 14.66 s = 17.46 tok/s | 0.37 GB |
| 10K | 10,001 | 22.13 s = 451.9 tok/s | 14.35 s = 17.84 tok/s | 0.98 GB |
| 60K | 59,646 | 82.68 s = 721.4 tok/s | 13.98 s = 18.31 tok/s | 5.51 GB |
| 100K | 99,970 | 137.85 s = 725.2 tok/s | 14.85 s = 17.24 tok/s | 7.49 GB |
| 400K | 399,862 | 345.61 s = 1,157.0 tok/s | 13.26 s = 19.31 tok/s | 23.63 GB |

Per-chunk progress logs show the 60K/100K averages are dominated by intermittent ~10–20 s slow
chunks: 60K took ~56 s for its first 22K tokens then ~27 s for the remaining 37K (1,380 tok/s);
100K had 11–20 s chunks around 33K–83K, then 4–5 s chunks; 400K had the same ~50 s slow-chunk
penalty (66K–108K + one 14 s chunk at 383K) but amortized over 4× more tokens. A monitored fresh
100K prompt (99,981 tokens, 4.81 GB disk) ran 92.39 s = **1,082.2 tok/s** with slow chunks of
11/8/11 s, and `nvidia-smi dmon` showed **GPU0/GPU2 idle in 21/19 of 95 samples** (~20%) versus
4/3 for GPU1/GPU3: still cold Engram row I/O blocking the Engram GPUs. The scale pin + RAM-pin
cut the peak penalty by more than half (60K cold 131 s → 55–83 s; 450K 498 s → 385 s), but
first-touch Engram rows remain the next bottleneck; increasing the row cache alone does not
avoid first reads on fresh prompts.

### Multi-GPU Engram prefetch (Dec 23, 2026)

The engine's `EgPrefetch` path was gated to `devs.size() == 1` and used one worker looping over
`(engram layer, chunk)` units, which serializes the two tables on a 4-GPU split (layer 1 on CUDA0,
layer 14 on CUDA2).  Changed `EgPrefetch` to spawn **one worker per Engram layer** (both read into
the shared row cache through the 64-thread `EgReader`), removed the single-GPU gate, and set
`DS4_ENGRAM_PREFETCH=1` in `maya-ds4-1214-1m-rampin.json`.

A/B on the **identical** fresh 99,973-token repo-code prompt (old vs new binary, cold row cache):

| run | prefill | disk read | first chunk | GPU0/GPU2 zero-util samples |
|---|---:|---:|---:|---:|
| baseline | 106.93 s = 935.0 tok/s | 9.67 GB | 48 s | 14 / 19 of 109 |
| **prefetch** | **80.78 s = 1,237.5 tok/s (+32%)** | **9.66 GB** | **22 s** | **3 / 4 of 83** |

Prefetch log confirmed whole-prompt mode: `Engram prefetch: auto whole, chunk-major, 26 units,
chunk 8384, ahead 13 (99973 tokens max), live <= 4798704 / 32537631 rows`.  The same read volume
is now overlapped with compute instead of stalling GPU0/GPU2; remaining chunks run 4–5 s each.

400K verification on a fresh 399,897-token repo-code prompt: **337.18 s = 1,186.0 tok/s**,
disk 28.5 GB, `Engram prefetch: auto whole, 98 units, ahead 49, live <= 19,195,056 / 32,537,631
rows`, engine `VmSwap: 0 kB`.  The 400K case is mostly disk-throughput bound (28.5 GB read) and
showed GPU0/GPU2 idle 32/22 of 337 samples (vs GPU1/GPU3 5/0), so its gain over the older 345.6 s
run is modest; the row cache already holds the whole 400K prompt rows, so a 20 GB row cache would
not reduce the cold first-touch reads.

## Cause

The active 1M config (`maya-ds4-1214-1m.json`) was tuned for decode: expert weights are
**file-backed (mmap / page cache)** and `DS4_EXL3_STREAM=0`.  On a real prefill-agentic workspace
baseline (~450K tokens of diverse source files), both target expert pages and Engram rows compete
for the 247 GB of RAM:

- target expert files: **199 GB** (41 files)
- Engram table: **203 GB** (2 files); the row cache was only **1.5 GB (6.1M rows)**

Prefill is read-heavy: NVMe ~8k IOPS / 35 MB/s / 69–91% util / ~91 ms await, 64 blocked Engram
reader threads, 42–45% iowait.  Chunks stalled at 18–24 s per 8K tokens.  Repeated-text prompts
stayed fast (~1.6K tok/s), which is why it looked like "context length"; it is working-set I/O.
The historical 450K/537K runs at **1,115 / 1,188 tok/s** used the old RAM-pinned experts config
(`--mmap-experts off`, `DS4_EXL3_STREAM=2`), in which experts did not compete with Engram.

Retrying the old RAM-pin config alone did **not** fix the diverse prompt: the 203 GB Engram table
still cannot fit in RAM with the experts, and its 1.5 GB row cache thrashed (stuck at 8,298
tokens / ~30 s).  So both sources must be addressed:

1. pin the target expert files in RAM so Engram reads cannot evict them;
2. enlarge the Engram row cache to hold a prompt's working set (`DS4_ENGRAM_CACHE_MB=8192`,
   32.5M rows).

## Fix

- `maya-ds4-1214-1m.json` (and `-fast.json`): `DS4_ENGRAM_CACHE_MB=8192`.
- `tools/ds4/pin_experts.c` / `tools/ds4/pin_experts`: mlock the 41 target expert files
  (199 GB) under `numactl --interleave=0,1`; the pin process stays alive to keep the pages locked.
- `tools/ds4/start-ds4-1m-fast.sh`: starts the pin helper if needed (waits for `all locked`), then
  execs the fast 1M server with `numactl --interleave=0,1`.

## Result (2.9bpw 1M, pinned + 8 GB Engram cache)

- **Prefill 150K diverse snapshot: 145.4 s = 1,031 tok/s** (previously stalled; extrapolates near
  the 1,115–1,188 tok/s old baseline for a huge baseline).
- Decode greedy code/ocean samples: **18.41** and **18.84** mean tok/s (18.69/18.13 and
  20.13/17.55), matching the untuned baseline 18.7–18.9.
- Swap stayed at 1.0 GB (no growth); RAM: ~216 GB used, Mlocked ~208 GB.
- NUMA: node0 128.5 GB / node1 124.9 GB; used ~113.4 / 115.4 GB, Mlocked ~101.5 / 101.5 GB —
  balanced across both sockets, not filling one node first.

## Notes

- `tools/ds4/start-ds4-1m-fast.sh` now launches `maya-ds4-1214-1m-rampin.json` with
  `--mmap-experts off`: the engine copies the ~200 GB expert set into anonymous RAM at startup
  (~430 s when file page cache is cold, ~0.5 GB/s on this NVMe), while `pin_scales` locks the
  6 GB Engram scale tables.  File page cache is dropped before the copy so the old 213 GB expert
  page-cache pin cannot coexist with the 200 GB anonymous copy (the earlier double-residency
  attempt pushed ~9 GB into swap).  Verified load with zero swap growth and engine `VmSwap: 0 kB`.
- The previous page-cache configs (`maya-ds4-1214-1m.json`, `-fast.json`) remain available for
  comparison: they need `pin_experts` + scales pinned and keep the 8 GB Engram row cache, but
  measured 903 tok/s prefill / 12.66 tok/s decode at 450K versus **1,170 tok/s / 24.91 tok/s** with
  the RAM-pinned config.
- `drop_caches` alone does not remove the 208 GB of mlocked pages; for a true cold page-cache start
  kill `pin_experts` first (`pkill -x pin_experts`) and then drop caches.  For the RAM-pinned
  launcher the script stops `pin_experts` automatically and uses `POSIX_FADV_DONTNEED` on the
  model files before starting the engine.


### Short-prompt + lending audit, mapped scales and 20 GiB cache (Dec 23, 2026)

- **Borrowing/lending audit:** with `DS4_TURN_TRACE=1`, 3K/10K prompts show `before the run`
  **8.5–20.7 ms** and `hand-back` **0.17–0.42 s** (the 100K hand-back was 0.17 s).  Borrowing is
  already adaptive: `borrow_begin(C)` sizes the lent room from the actual prompt's widest chunk, so
  short prompts borrow only small space and restore few experts.  It is not the short-prompt bottleneck.
- **Short-prompt bottleneck:** `DS4_PREFILL_STATS=1` on 100K showed each GPU streamed **282–296 GB**
  of expert weights over PCIe (about **1.16 TB total** in 12 chunks); short prompts are dominated by
  the same per-chunk expert streaming and the 4-GPU pipeline fill.  `MAYA_DS4_PREFILL_CPU=1` is only
  wired into the GGUF/MXFP4 `flow` path; the EXL3 `Streamer` path leaves the CPU lane idle during
  prefill.  Enabling an adaptive CPU expert share for EXL3 is the next short-prompt speed lever.
- **Rejected experiments:** `DS4_ENGRAM_THREADS=128` (raw NVMe QD128 fell to ~8k IOPS; keep 64);
  forcing larger YOCO skip-off for short prompts (slower: 3K 15.5→22.1 s, 10K 23.5→43.7 s in the
  slow-disk run; keep `MAYA_DS4_PROMPT_SKIP=2`); `--prefill-chunk 16384` (CUDA0/1/2 fail the
  half-the-room lending rule, allocate permanent prompt arenas and collapse decode slots: static
  experts 632→528, decode mean 18.86→18.34; keep 8,384).
- **Engram scales mapped:** `EgReader::map_range` maps both FP8 scale tables (6.14 GB total) into
  the engine; a sampled scale range is copied from the pinned page cache with `memcpy` instead of
  an 8-byte `pread` syscall per row (one syscall removed per sampled row on the NVMe path).
- **20 GiB row cache:** `maya-ds4-1214-1m-rampin.json` now uses `DS4_ENGRAM_CACHE_MB=20480`
  (81,344,077 rows, allocated lazily).  This preserves rows across many short prompts/multi-turn
  sessions and lets auto-whole prefetch cover up to 1M context (48M lookups < 61M 75%-budget), while
  a single cold prompt still reads each unique row once.  Verified load: `MemAvailable` 38 GB,
  `VmSwap` 0 kB, scale tables mapped, all four GPUs lending up to 8,384-token chunks.
- **NVMe note:** run-to-run random-read variance on this drive was large during validation (fio
  QD64 from ~8k to ~65k IOPS), so cold prefill timings should be compared alongside disk state.


### EXL3 CPU+GPU prefill share (implemented Dec 23, 2026)

The earlier CPU prefill planner only ran in the MXFP4 `flow` path; EXL3 packs use the `Streamer`
path.  Added `pcpu_plan_suffix` for the non-flow path: on chunks whose batches wait for routing
(`S.skips`), it chooses a suffix of `host_list` (virtual slots stay contiguous), starts the CPU
lane on those experts from RAM, zeroes their bounds/copies so the GPU skips them, and combines the
CPU outputs in `pcpu_finish`.  The planner minimizes the max of CPU share time and remaining GPU
stream time using the measured CPU call/row costs and per-GPU link times.

Measured (same server rig, engine `VmSwap: 0 kB`; warm rows where noted):

| Prompt | Before | With CPU+GPU share | Gain |
|---|---:|---:|---:|
| 512 tok | 12.15 s (warm) | **9.29 s (cold; 0.085 GB disk)** | ~24% |
| 1,024 tok | 16.86 s (warm) | **14.14 s (cold; 0.161 GB disk)** | ~16% |
| 3K | 15.47 s warm / 17.41 s cold | **13.68 s warm / 14.34 s cold** | **−12% / −18%** |
| 10K | 22.06 s warm / 24.69 s cold | **19.63 s warm / 21.87 s cold** | **−11%** |
| 100K | 80.78 s = 1,237.5 tok/s | **74.60 s = 1,340.2 tok/s** | **+8.3%** |

CPU stats showed e.g. for 3K: 956/743/849/1196 experts and 10.9–15.1K rows per GPU computed on the
CPU lane (`cpu_ms` 1.6–2.3 s per GPU, lane_busy=0–2), and for 100K the 128-row tail chunk shared
619–1062 experts per GPU.  `DS4_PREFILL_CPU_MAX_T=4096` (default) leaves 10K/100K prefix chunks
GPU-only.

### Short-prompt chunk threshold + rejected larger CPU share (Dec 23, 2026)

- **`DS4_CHUNK_MIN=64` (kept):** small prompts (64–511 tokens, e.g. 132-token repo-code prompts) now
  take the chunked CPU+GPU path instead of the windows path.  Same 132-token code prompts:
  **4.74 s (B) / 4.18 s (D) → 3.27–3.53 s** (about **−25–30%**; clean-config validation 3.52 s
  both), with CPU share active on ~500–1,400 experts per GPU (`cpu_ms` 0.4–0.9 s).  Prompts below
  64 tokens still use windows.
- **`DS4_PREFILL_CPU_MAX_T=8192` (tested, rejected):** raising the CPU-share limit to 8192 activated
  CPU sharing on the 10K prefix chunks (chunks of ~4.9K tokens; layers 18–24 per GPU, 29–41K rows
  per GPU).  Streamed weight bytes fell ~13% (189 GB → 164 GB across four GPUs), but four GPUs
  contend for the single process-wide CPU lane (`lane_mu`): `lane_busy` jumped from 0–3 to 39–78
  and `wait_ms` exceeded `cpu_ms` (6.3–11.1 s vs 4.4–6.1 s per GPU).  Result: 10K warm
  **19.63 → 23.82 s**, cold **21.87 → 26.42 s** (slower).  Reverted to default 4096; 100K chunks are
  ~8.3K rows and were unaffected (warm 73.85 s / 1,353.7 tok/s).

Clean-config validation after reverting `DS4_PREFILL_CPU_MAX_T` (chunk 8,384, default CPU max T
4,096, `DS4_CHUNK_MIN=64`, engine `VmSwap: 0 kB`, `MemAvailable` 37.4 GB): 132 tok 3.52 s;
512 tok 8.95 s; 1,024 tok 13.50 s; 3K 14.39 s cold; 10K 21.88 s cold (1.11 GB disk);
100K 75.45 s / 1,325.0 tok/s cold (9.15 GB disk).


### Profile-ordered CPU share + short-prompt intra-chunk YOCO cut (Dec 23, 2026)

- **`DS4_PREFILL_CPU_SORT=1` (kept):** `plan_streams()` sorts each layer's `host_list` by the shipped
  seed profile's pick count (hottest first, `prof_load`, deterministic) and assigns virtual slots in that
  order, so the non-flow CPU-share suffix takes the least-picked / cheapest experts instead of arbitrary
  indices.  Short prompts: 132 tok 3.53→3.38 s; 516 tok 8.95→8.63 s; 1028 tok 13.50→12.55 s;
  3K 14.39→14.11 s.  10K warm 19.52 s, 100K warm 74.20 s / 1,347 tok/s (no long-prompt gain/loss).
- **1K skip cliff:** prompt skip turns on only when `skip = n - 128 >= kYocoMin (1024)`, i.e. `n >= 1152`.
  A 1028-token prompt had no skip (12.55 s), while 1540 tokens took 9.18 s.
- **`DS4_YOCO_MIN=1` + `DS4_YOCO_CUT_ROWS=1` (hybrid, kept):** for whole prompts below the old threshold
  (`skip < kYocoMin`, `after == 0`), enable the cut inside one chunk: encoder layers 0–20 run over all rows,
  layer 20 does KV-only on the prefix + full work on the last 128 rows, decoder layers 20–39 run only on
  the last 128 rows.  This avoids re-streaming encoder experts in a separate tail chunk.  Measured same-rig:
  132 tok 3.28 s; 260 tok 5.02 s; 388 tok 5.98 s; 451 tok 5.57–6.18 s; 516 tok 6.56–6.72 s;
  1028 tok **8.71–9.18 s** (from 12.55 s baseline, ~26–31% faster).  Reference-answer check stayed coherent.
- **Rejected for >=1152 tok:** intra-chunk cut on prompts whose split-chunk skip was already active
  (1540 tok 9.18→10.37 s, 2052 10.81→11.89 s; 3K/10K slightly slower) because the single chunk loses the
  two-chunk pipeline overlap.  The hybrid keeps the original split-chunk path for `skip >= kYocoMin`.
- **Rejected CPU-share penalty:** `DS4_PREFILL_CPU_MAX_T=8192` + CPU-cost penalty=2 removed most of the
  10K CPU-lane queueing (lane_busy 39–78→12–28) and returned 10K warm to 19.76 s, but streamed bytes saved
  only ~7% and there was no speedup (baseline 19.63 s); code removed.
- **Validation note:** final 10:43–10:48 window had concurrent external `ptxas`/`cc1plus` builds and UI/CPU
  load (2+ cores busy), inflating short-prompt timings ~2–12%; the hybrid A/B was also repeated clean-ish
  before the external build started.  Long-prompt code path is identical to profile-sort baseline.

### CPU lane SMT test + clean short-prompt recheck (Dec 23, 2026)

- **Cleaner short recheck** once external `ptxas`/`cc1plus` stopped (only ~0.3 core UI/background):
  fresh 13000-seed repo-code prompts with the hybrid config: 516 tok **5.94 s**; 1028 tok **8.47 s**;
  1540 tok **9.18 s**; 2052 tok **10.00 s**; 3004 tok **12.33 s**.  The 1.5K point matches the earlier
  split-chunk baseline (9.18 s), confirming the >=1152 path is unchanged.
- **`MAYA_DS4_CPU_LANE=smt` (28 physical → 38 reported lane threads; rejected):** slower prefill on every
  tested prompt under the same load: 516 5.94→6.54 s, 1028 8.47→9.38 s, 1540 9.18→10.64 s,
  2052 10.00→11.10 s, 3004 12.33→12.81 s (some runs also had higher disk reads).  128-token decode
  was 19.05 tok/s, not enough to offset the prefill loss.  Keep the default 28-thread `cores` lane.


### Exact cheapest-row CPU expert selection (Dec 23, 2026)

`DS4_PREFILL_CPU_CHEAP=1` (kept): on non-flow EXL3 `S.skips` chunks (all short/cut prompts and
their tail chunks), rank the layer's picked host experts by the CPU lane's estimated cost
(a call + rows), take the cheapest set while the lane's time stays under the remaining stream time,
move those experts to the end of `host_list` / virtual slots, re-sort the chunk and run the existing
contiguous CPU-lane + combine path.  This replaces the index/profile-ordered suffix with the actual
lowest-row experts and offloads more expert weight bytes for the same CPU time budget.

Measured (same H-seed repo-code prompts; CPU stats showed e.g. 1028 tok: 5,483 CPU experts and
21.5K CPU rows vs profile-sort's 4,692 experts / 58.6K rows):

| Prompt tokens | Profile-sort hybrid | Cheapest-row CPU | Gain |
|---:|---:|---:|---:|
| 132 | 3.28 s | **2.07 s** | **−37%** |
| 260 | 5.02 s | **3.53 s** | **−30%** |
| 516 | 5.94 s | **4.63 s** | **−22%** |
| 1028 | 8.47 s | **6.24 s** | **−26%** |
| 1540 | 9.18 s | **7.44 s** | **−19%** |
| 2052 | 10.00 s | **7.37 s** | **−26%** |
| 3004 | 12.33 s | **9.17 s** | **−26%** |
| 10K cold / warm | 21.77 / 19.58 s | **20.23 / 19.17 s** | −7% / −2% |
| 100K cold / warm | 75.45 / 74.20 s | **75.74 / 73.22 s** (1,365 tok/s warm) | ~same / −1.3% |

Reference-answer checks on 1024 and 3K code prompts stayed semantically correct/coherent; routing
and picks are unchanged, only the CPU-selected expert subset/order moves floating-point sums as in
the existing CPU-share path.  Long-prompt prefix chunks >4096 tokens remain GPU-only; the 10K gain
comes from its 128-row tail chunk + cheaper CPU share where eligible.


### Final decode/cold-NVMe and peer-GPU prompt-sharing pass (Dec 23, 2026)

- **Decode / cold-NVMe knobs tested together (rejected):** `MAYA_DS4_DRAFT_VRAM=40` raised DSpark
  VRAM experts 32→40 per block: drafter CPU misses fell (18.5%→14.6% and 13.3%→8.5%) but CUDA0 main
  expert slots fell 281→270. 128-token decode was 16.67 / 18.76 tok/s vs baseline 18.88 / 18.39 (no
  reliable gain).  `DS4_EXL3_STREAM_PEER_MAX=2` was neutral; `DS4_EG_ZONE_KB=4096` did not improve a
  fresh cold 10K prompt (22.93 s, 0.993 GB disk vs 20.23 s, 1.095 GB baseline).  Reverted to `c1aa1b19e`.
- **Peer-GPU single-chunk prompt sharing (prototype, abandoned/reverted):** implemented behind
  `DS4_PREFILL_PEER=1`: partition a single-chunk prompt layer's GPU-streamed experts across owner +
  3 peers weighted by measured PCIe link (`owner=50, peers=34/34/54` on layer 0 of 516 tokens), reuse
  peer idle prompt chunk buffers and x3s peer weight slot, run EXL3 gate/up/down on separate peer
  streams, combine peer y rows in `pcpu_finish`.  Compiled cleanly but the first runtime test hung at
  the first H2D copy into the peer chunk buffer (`devset peer=1` printed, `xcopy start` never finished;
  both `cudaMemcpyAsync` and synchronous `cudaMemcpy` stalled).  Standalone CUDA tests (pinned host,
  cross-thread device sync, blocked peer streams) worked, so the hang is specific to the engine's peer
  buffer/stream state and was not resolved within this pass.  Prototype removed; server/config locked
  back to `c1aa1b19e` (`DS4_PREFILL_CPU_CHEAP=1`, `DS4_PREFILL_CPU_SORT=1`, `DS4_YOCO_CUT_ROWS=1`,
  `DS4_YOCO_MIN=1`).

- **`MAYA_DS4_SETTLE_MS=300` cache-settle experiment (rejected):** after each chunked prompt the
  session moved 72–93 experts into VRAM in ~300 ms (204–221 rounds), but 128-token decode was
  15.77 / 17.72 tok/s (hit 67.3 / 68.9%) vs SETTLE_MS=0 baseline 18.88 / 18.39 tok/s, and the
  1024-token prompt took 6.32 s prefill / 12.95 tok/s decode.  The 300 ms settle cost and cache churn
  outweighed any hit-rate gain; `VmSwap` also reached 125 MB during the run.  Reverted to
  `MAYA_DS4_SETTLE_MS=0`; server left stopped for manual restart.
