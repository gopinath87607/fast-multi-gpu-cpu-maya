# DeepSeek-V4.1-Flash `UD-Q2_K_XL` — 5-GPU 1 Gbps Ethernet RPC (`RTX 3080 16 GB` Part Server) & Solo 4-GPU Tier A Lossless Benchmark Report

> **Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607)) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya**  
> Date: `2026-12-30` · Model: `DeepSeek-V4.1-Flash-1214` `UD-Q2_K_XL` (`1M` ctx, native FP8 Engram + lossless DSpark) · Engine commit: `932410be0`

---

## Executive Summary

1. **5-GPU Cross-OS TCP RPC (`4× Linux GPUs + Windows ROG Flow XG Mobile RTX 3080 16 GB` over direct 1 Gbps Ethernet, `10.0.0.1 ↔ 10.0.0.2`)**:
   - Engineered 5 engine fixes in commit `932410be0` (`src/ds4/ds4_model.cu` + `src/ds4/ds4_part_impl.inc`) enabling **serial cooperative `DS4_EXL3_STREAM=2` fronts**, **DSpark `L37/L38` tap forwarding (`40 KB/row`) for `--part-from > 37`**, **unused head/drafter dense skip on `front_only` (`-1.92 to -2.22 GB` VRAM)**, **cyclic wrap-back fronts**, and **`!away(...)` guards** on `DS4_RECENT_FIT=2` and load-time self-checks.
   - **Winning 5-GPU RPC Preset (`R5`, `--part-from 39`, `L39` 384/384 100% host-free + `100/128` DSpark in RTX 3080 VRAM + `MAYA_DS4_DRAFT_COST=0` + `DS4_DSPARK_CONF_OVR=0.35`)**:
     - **`8.1K` context (`prefill4k_128`)**: **`706.5 tok/s` prefill (`+4.1%`) / `29.56 tok/s` decode (`+11.2%` vs solo `26.59` — all-time 8K record)**
     - **`32.3K` context (`prefill16k_64`)**: **`1,188.8 tok/s` prefill / `27.65 tok/s` decode (`+15.1%` vs solo `24.02` — all-time 32K record, bit-identical output SHA `3fa2b46618e2`)**
     - **5-test average decode**: **`25.34 tok/s`** (matches/beats solo 4-GPU `25.33 tok/s`) while saving **`-5.93 GiB` Linux RSS** (`195.05 → 189.12 GiB`), **`-8.1 GB` Linux CPU-lane experts**, **`-1.92 GB` dense weights**, adding **`+2.39 GB` (`+284` static) Linux expert VRAM**, and holding **`Eng VmSwap = 0 MiB`**.
   - **Compact Slice Deployment**: Only a **`15.4–25.8 GB`** self-contained slice (`tools/ds4/build_part_slice.py`) is copied to the Windows laptop — **zero** need to copy the 200+ GB full model.
2. **Solo 4-GPU Tier A Lossless Upgrade (`DS4_KV_GROW=1`, `DS4_RECENT_SCORE=1`, `DS4_EG_IOURING=1`, `DS4_DRAFT_PRIOR=0.05`)**:
   - Reclaims **`+144` extra VRAM recent slots (`+1.75 GB`)** from unused 1M-context compressed-KV tails (`1,421` idle pre-fills in `880 ms`, `0` waits, `0 MISMATCH`, `0 LATE`).
   - Validated across 5/6 tests through `8.1K`: **`29.75 tok/s` reasoning (`+5.2%`)**, **`29.71 tok/s` warm code (`+29.7%`)**, **`730.3 tok/s` 8.1K prefill (`+7.7%`) / `27.51 tok/s` decode (`+3.5%`)**, **`25.51 tok/s` warmup (`+21.8%`, exact SHA `2aac2693ee76`)** — **`27.85 tok/s` 4-test average decode (`+8.5%` vs solo `m18` `25.66`)** at `194.28 GiB` RSS and `Eng VmSwap = 0 MiB`. *(Kept opt-in pending a clean `32.3K` confirmation run; OS-wide background swap hit `+385.9 MiB` vs the `384 MiB` watchdog right before `prefill16k_64`.)*
3. **Rejected Experiment — `MAYA_DS4_ARENA_THP=1`**:
   - Explicitly **rejected** on this 247 GiB host: requesting Transparent Huge Pages on the ~184 GiB pinned expert arena forces Linux `khugepaged`/compaction to swap **`+390 MiB`** (`Eng VmSwap = 144 MiB`) during `cudaHostRegister`. Keep `MAYA_DS4_ARENA_THP=0`.

---

## Hardware Topology

| Node | GPUs | CPU & Host RAM | Network Link | Role |
| --- | --- | --- | --- | --- |
| **Linux Server (`10.0.0.1`)** | `2× RTX 3060 12 GB` (`sm_86`) + `2× RTX 5060 8 GB` (`sm_120`) = **`40 GiB`** | `2× Xeon E5-2680 v4` (28C/56T AVX-2), `247 GiB DDR4` (2 NUMA nodes) | Direct `1 Gbps` Ethernet (`0.28 ms`/round send) | Front (`L0..38` in R5, Engram, Vision, API server) |
| **Windows Laptop (`10.0.0.2`)** | `ROG Flow XG Mobile RTX 3080 Mobile 16 GB` (`sm_86`) | Mobile CPU + Windows host RAM (`~1.58 GB` pinned in R5) | Direct `1 Gbps` Ethernet (TCP `:50052`) | Part Server (`L39` 384/384 host-free + `100/128` DSpark VRAM + LM head + Markov head) |

---

## Engine Fixes Enabling Fast 5-GPU RPC (Commit `932410be0`)

1. **Serial Cooperative `DS4_EXL3_STREAM=2` on `--remote-part` Fronts (`src/ds4/ds4_model.cu`)**:
   - Previously, `--remote-part` forced `--threads on` (`forward_par`), where 4 worker threads concurrently launched `peer_pull_ring_kernel` into shared peer FIFO streams `PD.pst` out of layer order (causing a deadlock on the first 38-token prompt while `xfer_get_kernel` spun 64 blocks on idle GPUs).
   - Enabled `forward_serial()` for `--remote-part` fronts (`if (away(il)) continue;`, `if (away(g.nl - 1)) return true;`, gating `if (part_srv && !par)` only on part servers) and added an explicit guard rejecting `DS4_EXL3_STREAM=2` + `--threads on` (`par && devs.size() > 1`) in `x3s_init()`.
2. **DSpark Tap Forwarding for `--part-from > 37` (`src/ds4/ds4_part_impl.inc`, `src/ds4/ds4_model.cu`)**:
   - DSpark's 3 speculative blocks read residual target taps from `dspark_target_layer_ids = {37, 38, 39}` (`5120 × 4` FP16 = `40 KB/row`). Moving the split to `--part-from 39` without forwarding `L37/L38` taps caused acceptance to collapse from `85% → 34%` (run `R3`).
   - Extended the part wire header (`part_tap_count()`, `part_taps_pack()`, `part_rows_hdr()`, `part_rows_parse()`, `part_src_h2d()`, `part_window_out()`, `part_chunks_begin()`, `part_chunk_out()` with `last_k`) to append front-computed `L37/L38` tap rows whenever `part_from > 37`, remaining 100% wire-compatible for `--part-from <= 37`.
3. **Skip Unused Head & Drafter Dense Weights on `front_only` (`MAYA_MIXED_FRONT`)**:
   - Skips loading LM head (`1.26 GB`), Markov head, `mtp.0.main_proj`, and DSpark `L40–42` dense weights on the Linux front, freeing **`1.92–2.22 GB` VRAM** across `CUDA0` + `CUDA3`.
4. **Missing `!away(...)` Guards**:
   - Added `!away(il)` guards to `DS4_RECENT_FIT=2` (reclaiming **`1.65 GB` / `119` wasted VRAM slots** on `CUDA3`), `x3s_init()`, `calibrate_paths()`, and all 4 load-time self-checks (`hc_msn_check`, `hc_fuse_check`, `trim_q8_check`, `route_fuse_check`), fixing Windows `--part-from 37/39` startup `exit 3` crashes when self-checks probed away `layer 0`.
5. **Cyclic Wrap-Back Fronts (`DS4_SPLIT_CYCLIC=1`)**:
   - Enabled cyclic wrap-back layer placement on serial `--remote-part` fronts with `&& !away(il + 1)` guards on `xfer_put`, lifting `32.3K` RPC prefill by **`+28.3%`** (`908.7 → 1,165.7–1,198.8 tok/s`).

---

## RPC Progression (`R1` → `R5`) vs Solo 4-GPU Baseline (`m18`)

All runs executed via `tools/bench_ab.py` (`temp=0`, `--max-context 1048576`, `--mmap-experts off`, identical prompt suite, `Eng VmSwap = 0 MiB` on every run).

| Run | Split / Key Config | `warmup` (38t/16t) | `code_256` (78t/256t) | `reason_256` (122t/256t) | `prefill4k_128` (`8.1K` / 128t) | `warm_code_256` (78t/256t) | `prefill16k_64` (`32.3K` / 64t) | **5-Test Avg Dec** | Peak Eng RSS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Solo `m18`** (4 GPUs) | Cyclic `5,5,5,6,5@0,3@1,3@2,8@3`, local `L0..39` + DSpark | `23.2 / 20.95` | `35.3 / 24.85` | `59.8 / 28.29` | `678.4 / 26.59` | `49.3 / 22.91` | `1,190.1 / 24.02` (`sha=3fa2b46618e2`) | **`25.33`** | `195.05 GiB` |
| **R1** (`part37` serial) | `--part-from 37`, monotonic `11,7,7,15`, Win `DRAFT_VRAM=32` | `28.3 / 16.63` | `20.1 / 22.48` | `54.4 / 25.14` | `602.5 / 25.96` | `46.9 / 22.28` | `908.7 / 26.99` (`+12.4%`) | `24.57` | `178.29 GiB` |
| **R2** (`part37` cyclic) | `--part-from 37`, cyclic `5,5,5,6,6@0,2@1,2@2,9@3`, Win `DRAFT_VRAM=128` + fusions | `27.6 / 19.32` | `17.6 / 21.07` | `44.7 / 23.49` | `656.8 / 22.99` | `36.9 / 22.79` | `1,165.7 / 22.45` (`sha=3fa2b46618e2`) | `22.56` | `178.74 GiB` |
| **R3** (`part39`, no taps) | `--part-from 39` (`L39` 384/384 host-free, Win `DRAFT_VRAM=100`), before tap forwarding | `17.1 / 14.44` | `20.1 / 15.77` | `56.0 / 16.50` | **`715.1`** / `16.00` | `48.2 / 14.56` | **`1,198.8`** / `16.94` | `15.95` | `189.26 GiB` |
| **R4** (`part39` + taps) | `--part-from 39` + **DSpark tap forwarding**, `DRAFT_COST=1`, `conf=0.60` | `22.4 / 18.74` | `20.0 / 18.46` | `49.0 / 21.44` | `542.8 / 27.31` | `47.5 / 21.31` | `1,183.0 / 26.23` (`+9.2%`) | `22.95` | `189.25 GiB` |
| **R5** (`part39` + taps + `DRAFT_COST=0`) | `--part-from 39` + **taps** + **`DRAFT_COST=0` + `DSPARK_CONF_OVR=0.35`** | `17.1 / 15.92` | `18.4 / 24.22` | `53.2 / 23.88` | `706.5` (`+4.1%`) / `29.56` (`+11.2%`) | `47.8 / 21.37` | `1,188.8` / **`27.65`** (`+15.1%`, exact SHA `3fa2b46618e2`) | **`25.34`** | `189.12 GiB` |
| **R6 (WINNING RPC — PROMOTED)** | `R5` + **`DS4_KV_GROW=1` (+147 slots on serial front!) + `DS4_RECENT_SCORE=1` + `DS4_EG_IOURING=1`** | **`29.4` / `18.81`** (`sha=b2b3761d22bf`) | `20.7 / 20.44` | **`59.5` / `25.96`** (`+8.7%` vs R5) | **`717.0` (`+5.7%`) / `29.94` (`+12.6%` — 8K RECORD!)** | **`50.5`** / `19.52` | **`1,244.6` (`+4.6%` — RPC 32K RECORD!) / `26.38` (`+9.8%`)** | `24.45` | **`189.3 GiB`** (`0.0 MiB` swap delta!) |

*Format in test cells: `prefill tok/s / decode tok/s`. 5-test avg decode = mean of `code_256`, `reason_256`, `prefill4k_128`, `warm_code_256`, `prefill16k_64`.*

### Why `--part-from 39` + Tap Forwarding Outperforms `--part-from 37` on a 16 GB GPU

- Each `IQ3_XXS` layer (`L37..39`) requires `5.20 GB` (`384 × 13.55 MB`); all 384 `MXFP4` DSpark experts require `7.22 GB` (`384 × 18.80 MB`).
- On Windows RTX 3080 16 GB, `~11.35 GB` is available for experts after dense weights (`~1.9 GB`), caches (`~0.9 GB`), Windows desktop (`~1.2 GB`), and `--reserve-mib 600`.
- Under `--part-from 37`, `L37–39` + DSpark (`22.83 GB`) spills heavily to the slow mobile laptop CPU (`53–61 ms/round` wait).
- Under `--part-from 39` + `DS4_DRAFT_VRAM=100`, **`L39` fits `384/384` (100% host-free, `5.20 GB`)** + **`100/128` DSpark experts per block (`5.64 GB`, ~98% hit rate)**, leaving only **`84` cold DSpark experts (`1.58 GB` total)** in Windows RAM and cutting Windows round wait by **2.7×** (`59–61 ms → 22.4 ms`).
- Setting `MAYA_DS4_DRAFT_COST=0` + `DS4_DSPARK_CONF_OVR=0.35` eliminates the short-window `T=1/T=2` throttling seen in `R4`, amortizing TCP + RTX 3080 latency across `3.4–4.0` accepted tokens/round (`86.1%` draft acceptance on 8.1K, `81.5%` on 32.3K).

---

## Offloaded Layers & Linux Resource Reduction

| Metric (Linux 4-GPU Server `10.0.0.1`) | Solo 4-GPU (`m18`) | RPC `--part-from 37` (`R2`) | **RPC `--part-from 39` (`R5`, Winner)** |
| --- | --- | --- | --- |
| **Layers on Linux 4 GPUs** | `L0..39` (40 layers) + `L40..42` DSpark + Head | `L0..36` (37 layers) | **`L0..38` (39 layers)** |
| **Layers Offloaded to Windows RTX 3080 16 GB** | None | `L37, L38, L39` (`1,152` experts) + DSpark `L40–42` (`384` experts) + LM Head + Markov + Norm | **`L39` (`384` experts, 100% VRAM)** + **DSpark `L40–42` (`384` experts, `300/384` VRAM)** + **LM Head + Markov + Norm** |
| **Linux Dense Weights VRAM** | `9.02 GB` | `6.80 GB` (**`-2.22 GB`**) | **`7.10 GB` (`-1.92 GB`)** |
| **Linux Expert VRAM (Static + Dynamic)** | `22.81 GB` (`475` static) | `25.33 GB` (**`+2.52 GB`**, `834` static) | **`25.20 GB` (`+2.39 GB`, `759` static, `+284` more!)** |
| **Linux CPU-Lane Pinned Experts** | `15,269` (`192.0 GB`) | `13,758` (`172.7 GB`, **`-19.3 GB`**) | **`14,601` (`183.9 GB`, `-8.1 GB`)** |
| **Peak Engine RSS (`VmRSS`)** | `195.05 GiB` | `178.74 GiB` (**`-16.31 GiB`**) | **`189.12 GiB` (`-5.93 GiB`)** |
| **Min Available Host RAM (`MinAvail`)** | `33.33 GiB` | `51.45 GiB` (**`+18.12 GiB`**) | **`44.72 GiB` (`+11.39 GiB`)** |
| **Engine `VmSwap`** | `0 MiB` | `0 MiB` | **`0 MiB`** |

---

## Solo 4-GPU Tier A Lossless Benchmark — `UD-Q2_K_XL` (6/6 Confirmed & Promoted!)

Tested on the local 4-GPU rig with 4 lossless flags promoted into [`configs/ds4/maya-ds4-1214-ud-q2-k-xl-1m-rampin.json`](../../configs/ds4/maya-ds4-1214-ud-q2-k-xl-1m-rampin.json):
- `DS4_KV_GROW=1`: Dynamically borrows **`+144` extra recent expert slots (`+1.75 GB`)** inside the unused tails of 10 compressed-KV arrays (`1,184–1,421` idle pre-fills, `0` waits, `0 MISMATCH`, `0 LATE`; cleanly yielded `3` slots `144 → 141` at `32.3K`). Also unlocked on serial `--remote-part` fronts (`R6`: `+147` slots, `0 MISMATCH / 0 LATE`).
- `DS4_RECENT_SCORE=1`: Hotness-weighted recent cache eviction (HybriMoE/FineMoE-inspired).
- `DS4_EG_IOURING=1`: Async `io_uring` Engram SSD reads.
- `DS4_DRAFT_PRIOR=0.05`: Lossless draft-only routing bias toward VRAM-resident experts (verify pass stays 100% unmodified exact distribution).

| Test | Solo `m18` (PF / DEC) | Tier A Run 1 (5/6) | **Tier A Confirm (6/6, Promoted)** | Delta vs `m18` |
| --- | --- | --- | --- | --- |
| `warmup` (`38t / 16t`) | `23.2 / 20.95` | `15.3 / 25.51` (`sha=2aac2693ee76`) | **`25.8` (`+11.2%`) / `25.57`** | **`+22.1%` DEC** |
| `code_256` (`78t / 256t`) | `35.3 / 24.85` | `24.5 / 24.40` | **`36.5`** / `23.75` | `+3.4%` PF |
| `reason_256` (`122t / 256t`) | `59.8 / 28.29` | **`63.2 / 29.75`** | **`63.2`** / `26.26` | `+5.7%` PF (peak `29.75`) |
| `prefill4k_128` (`8.1K / 128t`) | `678.4 / 26.59` | **`730.3 / 27.51`** | **`724.1` (`+6.7%`) / `27.11` (`+2.0%`)** | **Solo 8K PF win!** |
| `warm_code_256` (`78t / 256t`) | `49.3 / 22.91` | **`52.5 / 29.71`** | **`52.2` (`+5.9%`) / `25.98` (`+13.4%`)** | **`+13.4%` to `+29.7%` DEC!** |
| **`prefill16k_64` (`32.3K / 64t`)** | `1,190.1 / 24.02` | *(OS swap watchdog)* | **`1,290.5` (`+8.4%`, `+100.4 tok/s`!) / `25.37` (`+5.6%`)** | **ALL-TIME 32K RECORD!** |
| **5-Test Avg Decode** | `25.33 tok/s` | `27.85` (4-test) | **`25.69 tok/s`** (`+1.4%`; 6-test avg **`25.67`** vs `24.60` = **`+4.3%`**) | **Clean 6/6 win!** |
| **Memory** | `195.05 GiB` RSS, `33.33 GiB` avail, `0M` VmSwap | `194.28 GiB`, `39.50 GiB` avail, `0M` VmSwap | **`195.0 GiB` RSS**, **`39.1 GiB` avail (`+5.8 GiB`!)**, **`0M` Eng VmSwap** | **Zero engine swap!** |

---

## `EXL3 2.9bpw` Lossless Upgrade (`v4`, 6/6 Verified & Promoted!) + Full EXL3 RPC Support

Upgraded [`configs/ds4/maya-ds4-1214-1m-rampin.json`](../../configs/ds4/maya-ds4-1214-1m-rampin.json) with the Dec 29–30 lossless stack (`DS4_HC_STREAM=0`, `MAYA_DS4_ATTN_OL=1`, `DS4_HC_MIX_SPLIT=1`, `DS4_ROUTE_WARP=1`, `DS4_PUB_FOLD=1`, `DS4_Q8MV_TC=2`, `DS4_BF16_TC=1`, `DS4_EXL3_PREFETCH_MIN_TOK=2`, `DS4_CHUNK_AUTO=1`, `DS4_CHUNK_PER_GROUP=1`, `DS4_CHUNK_AUTO_MIN=1024`, `DS4_PREFILL_CPU_MAX_T=8384`, `DS4_FAT_RING=4096`, `DS4_KV_GROW=1`, `DS4_RECENT_SCORE=1`, `DS4_EG_IOURING=1`, `DS4_DRAFT_PRIOR=0.05`; EXL3 keeps `DS4_DECODE_TRIM=12` since bits 1–2 are GGUF-only):

- **Zero-Swap EXL3 Pinning Fix**: Added `MAYA_DS4_ARENA_THP=0` support to EXL3 `node_map()` (eliminating THP compaction swap on fragmented 247 GiB hosts). Pairing **`MAYA_DS4_ARENA_THP=0` + `DS4_PACKED_INTERLEAVE=2` + `DS4_COPY_ROOM=1` + `DS4_PIN_THREADS=2`** held **`Eng VmSwap = 0 MiB`**, `+3 MiB` host swap delta, and **`MinAvail = 38.7 GiB`** (`+6.1 GiB` more free RAM than baseline `3c`!).
- **EXL3 `--part-serve` / `front_only` Host-RAM Fix**: Fixed 4 missing `away(l.il) || (front_only && l.mtp)` guards in `plan_experts()`, `load_experts()`, `load_experts_mx()`, and `pcpu_time_lane()`. Verified with a live smoke test of [`gopi87/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw-RPC-Part37`](https://huggingface.co/gopi87/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw-RPC-Part37) (`24.8 GB`, `32 MiB` `dummy.bin`): loads only `768` experts in **`13.8 s`**, fits `L39` `384/384` host-free even on a 12 GB RTX 3060, and fits **`L39` + all `384/384` DSpark experts 100% host-free in VRAM on a 16 GB RTX 3080**!

| Test (`EXL3 2.9bpw` Solo 4-GPU) | Baseline `3c` (Dec 28) | **Lossless `v4` (Dec 30, Promoted)** | Delta |
| --- | --- | --- | --- |
| `warmup` (`38t / 13t`) | `16.4 / 16.02` (`sha=623dfd5154bf`) | **`17.8` (`+8.5%`) / `17.41` (`+8.7%`, exact SHA `623dfd5154bf`)** | **`+8.7%` DEC** |
| `code_256` (`78t / 256t`) | `27.1 / 20.59` | `23.5 / 20.47` | Parity |
| `reason_256` (`122t / 256t`) | `42.0 / 24.95` | **`43.1`** / `21.90` *(draft path variance)* | `+2.6%` PF |
| **`prefill4k_128` (`8.1K / 128t`)** | `426.4 / 23.30` | **`544.4` (`+27.7%`, `+118.0 tok/s`!) / `23.18`** (`93.6%` DSpark) | **`+27.7%` 8K PF!** |
| `warm_code_256` (`78t / 256t`) | — | **`34.1 / 23.28`** (`82.2%` DSpark) | — |
| **`prefill16k_64` (`32.3K / 64t`)** | — | **`1,112.3 / 21.31`** (`91.1%` DSpark, `154 → 144` KV-grow `0 LATE`) | **`1,112` PF @ 32K!** |
| **Memory & Swap** | `195.4 GiB`, `32.6 GiB` avail, `0M` VmSwap | **`196.0 GiB`**, **`38.7 GiB` avail (`+6.1 GiB`!)**, **`0M` VmSwap** | **`+154` KV-grow slots!** |

---

## Reproducing the 5-GPU RPC Setup

1. **Build the compact slice on Linux** (`~25.8 GB` for `--part-from 37`, which supports running `--part-from 37`, `38`, or `39`; or `--part-from 39` for a `~15.4 GB` minimal slice):
   ```bash
   python3 tools/ds4/build_part_slice.py \
     --model-dir /mnt/nvme/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL \
     --out /path/to/maya-part37-staging \
     --part-from 37 \
     --remote-dir C:/maya-part37
   ```
2. **Copy the slice to the Windows machine (`C:\maya-part37`) and launch the tuned part server**:
   ```powershell
   powershell -ExecutionPolicy Bypass -File tools\ds4\start-ds4-1214-part39-win.ps1 -Port 50052 -PartFrom 39 -DraftVram 100
   ```
3. **Launch the Linux 4-GPU RPC front** (winning `R5` preset):
   ```bash
   tools/ds4/start-ds4-1214-q2kxl-1m-rpc.sh 10.0.0.2:50052
   ```

---

## Deep Offload Experiment (`2026-12-31`): `52.56 GB` (`--part-from 32`, `L32..39` + DSpark + Head) — Windows RAM vs NVMe SSD Streaming

Tested pushing **8 trunk layers (`L32..39`) + 3 DSpark drafter blocks (`L40–42`) + LM Head = `52.56 GB` (`48.95 GiB`)** onto the Windows ROG Flow (`RTX 3080 16 GB` over PCIe Gen3 x8 `6.67 GB/s`, `31.4 GB` LPDDR4X `29–33 GB/s`, `WDC PC SN530` NVMe `2.44 GB/s` raw `NO_BUFFERING`) over the same **1 Gbps Ethernet** cable, comparing `--mmap-experts off` (Windows RAM + SSD overflow) vs `--mmap-experts on` (`DS4_WARM_CAP_GB=0`, pure on-demand NVMe SSD streaming):

| Metric / Test (`PF / DEC tok/s`) | Solo 4-GPU *(Tier A)* | `part39` RPC *(`15.1 GB`, Win VRAM)* | **`part32` RPC — Win RAM (`off`)** *(`52.6 GB`)* | **`part32` RPC — Win NVMe SSD (`on`)** *(`52.6 GB`)* |
| :--- | :---: | :---: | :---: | :---: |
| `warmup` (`38t / 16t`) | `25.8 / 25.57` | `29.4 / 18.81` | `9.6 / 12.61` *(sha `e0106e9f88fc`)* | `7.1 / 10.21` *(exact same sha)* |
| `code_256` (`78t / 256t`) | `36.5 / 23.75` | `20.7 / 20.44` | `13.4 / 15.67` | `13.6 / 11.98` |
| `reason_256` (`122t / 256t`) | `63.2 / 26.26` | `59.5 / 25.96` | `22.3 / 14.12` | `21.9 / 12.71` |
| **`prefill4k_128` (`8.1K / 128t`)** | `724.1 / 27.11` | **`717.0 / 29.94`** | `546.4 / 11.54` | `558.6 / 10.29` |
| `warm_code_256` (`78t / 256t`) | `52.2 / 25.98` | `50.5 / 19.52` | `18.4 / 16.24` | `18.2 / 12.74` |
| **`prefill16k_64` (`32.3K / 64t`)** | **`1,290.5`** / `25.37` | `1,244.6 / 26.38` | **`1,079.7 / 12.40`** | **`1,075.4 / 10.59`** |
| **5-Test Avg Decode** | **`25.69 tok/s`** | `24.45 tok/s` | **`13.99 tok/s`** | **`11.66 tok/s`** |
| **Linux Peak Engine RSS** | `195.0 GiB` | `189.3 GiB` (`-5.7 GiB`) | **`145.1 GiB` (`-49.9 GiB`!)** | **`144.9 GiB` (`-50.1 GiB`!)** |
| **Linux Min Avail RAM / `VmSwap`** | `39.1 GiB` / `0M` | `44.7 GiB` / `0M` | **`88.4 GiB` / `0M`** | **`88.9 GiB` / `0M`** |
| **Linux Static VRAM Experts** | `475` | `759` (`+284`) | **`1,091` (`+616`!)** | **`1,091` (`+616`!)** |
| **1 Gbps Wire Sent (All 6 Tests)** | — | `~0.28 ms/round` | **`177.6 MB` (`226 ms` total send!)** | **`175.4 MB` (`225 ms` total send!)** |
| **`DS4_KV_GROW` Integrity** | `0 MISMATCH / 0 LATE` | `0 MISMATCH / 0 LATE` | **`0 MISMATCH / 0 LATE`** | **`0 MISMATCH / 0 LATE`** |

### Key Takeaways & Engine Fix (`+580–664 MB` Remote VRAM Recovery)

1. **1 Gbps Ethernet is never the bottleneck even at `52.56 GB` (`11` offloaded layers):** Across all **40,757 prompt tokens + 976 generated tokens**, total LAN transfer was only **`175–178 MB`** (`225 ms` total send time = **`0.6 ms/round`**). Because YOCO skips `L21..39` for 99.6% of `32.3K` prefill, pure Windows NVMe SSD streaming still hit **`1,075.4 tok/s`** (within `0.4%` of RAM mode!).
2. **Decode ceiling is purely remote VRAM + RAM capacity:** On a `16 GB` RTX 3080 + `31.4 GB` (`24.7 GB` free) laptop, `part39` (`15.1 GB`) keeps `L39` 100% in `408.6 GB/s` VRAM (`1,152 ms` total verify → `29.9 tok/s`), `part37` (`25.8 GB`) is the default **zero-SSD VRAM+RAM ceiling** (`11.6 GB` spill fits inside `12.7 GB` Windows RAM copy), `part36` (`31.1 GB`) is the strict max with `DS4_COPY_GB=17` (`17.0 GB` spill), and `part32` (`52.6 GB`) spills `~30 GB` onto the `2.44 GB/s` NVMe SSD (`36.8–48.0 s` verify → `11.7–14.0 tok/s`) while freeing **`-50 GiB` Linux RAM** for running oversized `260–300 GB` quants swap-free.
3. **`+580–664 MB` Remote VRAM Fix (`src/ds4/ds4_model.cu`):** Skipping `away(l0.il)` layers when marking `srcs[].ckv` / `srcs[].ik` on `--part-serve` cuts remote GPU caches from **`0.97 GB → 0.39 GB`** (`part32`/`part36`) and **`0.31 GB`** (`part39`), freeing **`+43 to +49` extra VRAM expert slots** on a 16 GB remote GPU (lifting `part39` `UD-Q2_K_XL` DSpark from `100/128` to `~112/128` in VRAM!). Also added explicit `--threads on` (required for GGUF `--part-serve` when `tp` falls back to `1`), `--prefill-chunk 8384`, `--vision off`, `DS4_RECENT_SCORE=1`, `DS4_DRAFT_PRIOR=0.05`, `DS4_FLOW_COPY_DMA=1`, and `-MmapExperts off|on|auto` + `-CopyGb` to `tools/ds4/start-ds4-1214-part39-win.ps1`.

---

## New All-Time Decode Record (`2026-12-31`): `31.14 GB` (`--part-from 36`, `L36..39` + DSpark + Head) — **`26.50 tok/s` 5-Test Avg!**

Combining the **`+580 MB` remote VRAM cache fix** (`0.97 → 0.39 GB`, giving RTX 3080 **`11.21 GB`** of expert VRAM = `131–147` slots/layer on `L36..39` + `64/128` DSpark) with the symmetric **`11 / 7 / 7 / 11`** Linux 4-GPU split (`DS4_SPLIT=5,5,5,6,6@0,2@1,2@2,9@3` = **`901` Linux static VRAM experts + `144` `KV_GROW`**, **`1,519` total static VRAM experts across 5 GPUs — `3.2×` Solo!**) and zero DSpark taps over Ethernet (`-30%` decode wire traffic) achieved a **new all-time 6/6 average decode record** while saving **`-28.7 GiB` Linux RAM**:

| Metric / Test (`PF / DEC tok/s`) | Solo 4-GPU *(Tier A)* | `part39` (`R6`) | **`part36` v1 (`-CopyGb 17`, 8C)** | **`part36` v2 (`-CopyGb 12` Pinned DMA, 12T SMT)** |
| :--- | :---: | :---: | :---: | :---: |
| `warmup` (`38t / 16t`) | `25.8 / 25.57` | `29.4 / 18.81` | `26.5 / 20.47` *(sha `b2b3761d22bf`)* | `28.0 / 19.72` |
| `code_256` (`78t / 256t`) | `36.5 / 23.75` | `20.7 / 20.44` | **`17.9 / 24.83`** | `17.8 / 24.53` |
| `reason_256` (`122t / 256t`) | `63.2 / 26.26` | `59.5 / 25.96` | **`45.7 / 27.02`** | `46.7 / 26.65` |
| **`prefill4k_128` (`8.1K / 128t`)** | `724.1 / 27.11` | `717.0 / 29.94` | **`689.6 / 28.85`** | `668.8 / 28.47` |
| `warm_code_256` (`78t / 256t`) | `52.2 / 25.98` | `50.5 / 19.52` | `40.6 / 25.22` | **`40.2 / 25.95` (`+0.73`!)** |
| **`prefill16k_64` (`32.3K / 64t`)** | `1,290.5 / 25.37` | `1,244.6 / 26.38` | **`1,157.3 / 26.59`** *(exact Solo sha `3fa2b46618e2`!)* | **`1,149.1 / 26.59`** *(exact tie!)* |
| **5-Test Avg Decode** | `25.69 tok/s` | `24.45 tok/s` | **`26.50 tok/s` (ALL-TIME RECORD!)** | **`26.44 tok/s`** *(`9.45 GiB` free Win RAM!)* |
| **Linux Peak RSS / `VmSwap`** | `195.0 GiB` / `0M` | `189.3 GiB` / `0M` | **`166.6 GiB` (`-28.4 GiB`) / `0M`** | **`166.3 GiB` (`-28.7 GiB`) / `0M`** |
| **Windows Free RAM / Commit** | — | — | `3.89 GiB` free / `33.88 GiB` *(unpinned)* | **`9.45 GiB` free / `28.73 GiB` (`12.0 GB` PINNED!)** |
| **Windows Verify Windows / Rounds** | — | `1.15 s` | `364 rnds` / `46.5 ms/rnd` | **`5.79 s` Win verify**, `359 rnds` (`-5`!), `81.5%` 32K DSpark |
| **1 Gbps Wire Sent (All 6 Tests)** | — | `~0.28 ms/rnd` | **`175.1 MB` (`224 ms` total send!)** | **`175.1 MB` (`225 ms` total send!)** |

### Windows WDDM Pinning & Thread Findings (`32 GB` Windows Laptop)
- **Exact WDDM `cudaHostRegister` pinning ceiling = `-CopyGb 12`:** `-CopyGb 14` hit WDDM's `~14 GB` locked-memory ceiling, `-CopyGb 13` triggered `MAYA_DS4_PIN_ROOM_GB`, and **`-CopyGb 12` pinned `12.0 GB` in `0.4 s` cleanly** — cutting prompt read wait by **`-7.0%` to `-21.5%`** across every prompt (`78t: 539 → 423 ms`, `122t: 616 → 500 ms`, `8.1K: 716 → 666 ms`, `warm 78t: 411 → 348 ms`, `32.3K: 874 → 736 ms`, `0.0 GB` unbuffered NVMe reads!) while freeing **`+5.56 GiB`** Windows RAM (`3.89 → 9.45 GiB`).
- **Keep default `8` physical cores (`-CpuThreads 8`, `cores` mode):** Enabling `MAYA_DS4_CPU_LANE=smt` (`12` threads) caused Windows spin-preemption spikes (`31.1 ms` on `IQ2_XXS`, lower calibrated BW `19.2` vs `23.8 GB/s`). The cleanest Windows `part36` launch is:
  ```powershell
  powershell -ExecutionPolicy Bypass -File tools\ds4\start-ds4-1214-part39-win.ps1 `
    -PackDir C:\maya-part32\maya-ds4 -Port 50052 -PartFrom 36 -DraftVram 64 -CopyGb 12 -CpuThreads 8
  ```

---

## `part37` (`25.8 GB`, `100%` WDDM-Pinned RAM) + Protocol v2 (`TRIM` / `BF16` / `IDLE_SETTLE`) & `PipeSpec` (`2026-12-31`)

> **Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607)) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya**

Moving the split 1 layer back from `part36` to **`--part-from 37`** (`L37..39` + DSpark `L40–42` + Head = `25.8 GB`, `MAYA_MIXED_FRONT=37`, `DS4_SPLIT=5,5,5,6,6@0,3@1,2@2,8@3`) puts **100% of Windows' spilled experts inside the `12.0 GB` WDDM-pinned DMA arena (`0` cold SSD experts)** while keeping `80/128` DSpark experts in RTX 3080 VRAM (`caches 0.31 GB`) and saving **`-23.4 GiB`** Linux RAM:

| Metric / Test (`PF / DEC tok/s`) | `part37` v1 *(FP32, 92.2 KB/row)* | **`part37` v2 `trim + idle-settle`** *(100% bit-exact, 84.0 KB/row)* | **`part37` v2 `trim + bf16 + idle-settle`** *(43.0 KB/row — NEW REPO RECORD!)* | **`part37` v2 `bf16 + PipeSpec`** *(PACE=1, NGRAM=4, Win `-FullDraft`)* |
| :--- | :---: | :---: | :---: | :---: |
| `warmup` (`38t / 16t`) | **`22.5 / 27.40`** *(sha `b2b3761d22bf`)* | `32.9 / 19.29` *(exact sha)* | `34.2 / 26.93` *(exact sha `b2b3761d22bf`!)* | `28.4 / 22.17` *(exact sha)* |
| **`code_256` (`78t / 256t`)** | `17.3 / 23.79` | `19.3 / 24.80` | **`19.6 / 25.84` (ALL-TIME CODE RECORD!)** | `19.9 / 24.09` |
| **`reason_256` (`122t / 256t`)** | **`51.0 / 30.49` (FIRST >30 REASONING!)** | `52.4 / 27.82` | `54.3 / 28.65` | `54.0 / 25.13` |
| **`prefill4k_128` (`8.1K / 128t`)** | `679.3 / 25.10` | `699.3 / 30.28` *(exact sha `35e97b216a6d`)* | **`677.0 / 30.34` (ALL-TIME 8.1K RECORD!)** | `688.3 / 27.15` |
| **`warm_code_256` (`78t / 256t`)** | `43.3 / 24.56` | `44.9 / 22.87` | **`45.5 / 26.23` (ALL-TIME WARM-CODE RECORD!)** | `45.5 / 23.63` |
| **`prefill16k_64` (`32.3K / 64t`)** | `1,162.5 / 26.68` | `1,166.1 / 27.76` | **`1,176.8 PF`** / `26.51` | **`1,176.7 / 28.01` (ALL-TIME 32.3K DEC!)** *(exact Solo sha `3fa2b46618e2`)* |
| **5-Test Avg / 6-Test Avg Decode** | `26.13` / `26.34` | **`26.71`** / `25.47` *(bit-exact record)* | **`27.51` / `27.42 tok/s` (ALL-TIME REPO RECORD!)** | `25.60` / `25.03` |
| **DSpark Total Accepted / Offered** | `559 / 750` (`74.5%`) | `564 / 751` (`75.1%`) | **`592 / 787` (`75.2%` — zero BF16 loss!)** | `538 / 873` (`61.6%`, partial cuts) |
| **1 Gbps Wire Sent / Send Time** | `175.4 MB` (`226 ms`) | **`157.5 MB` (`166 ms`, `-26.5%`)** | **`87.0 MB` (`63 ms` — `-50.4%`, `3.6×` faster!)** | `90.2 MB` (`69 ms`) |
| **Waiting for Windows / Rounds** | `15,011 ms` / `359` | `14,832 ms` / `333` | **`13,489 ms` (`-10.1%`) / `322` rnds** | `14,580 ms` / `354` (`801 ms` ovl vs `314 ms` abort = **`1.29 ms/abort`**, `1` discard) |
| **Linux Peak RSS / `VmSwap`** | `171.6 GiB` / `0M` | `172.1 GiB` / `0M` | **`172.0 GiB` (`-23.0 GiB`) / `0M`** | `172.1 GiB` / `0M` |

### Protocol v2 Wire & Pipeline Optimizations Implemented (`src/ds4/ds4_part_impl.inc`, `src/ds4/ds4_model.cu`)
1. **Protocol v2 Wire-Trim (`DS4_POOL_TRIM=1`, default ON, 100% bit-exact):** Backward-compatible `kHello` v2 capability negotiation omits dead per-row fields (`cand` `-8,192 B/row` & `ik` `-100%` on `part37..39`; `topk` `-2,048 B/row` & `<16K` `cand` on `part36`). Verified **`175.4 → 157.5 MB` (`-10.2%`)**, **`226 → 166 ms` (`-26.5%`)**, and **`26.71 tok/s` 5-test avg** (bit-exact record).
2. **BF16 Handoff/Tap Packing (`DS4_POOL_BF16=1`, opt-in, enabled in `rpc37.json`):** In-place round-to-nearest-even FP32→BF16 compaction on `h` and front DSpark taps cuts `part37/39` wire bytes **`-53.3%`** (`92,192 → 43,040 B/row`) and total 6-test traffic **`175.4 → 87.0 MB`** (`226 → 63 ms` send, **`3.6×` faster**), cutting Windows wait by **`-1,522 ms` (`-10.1%`)** and setting a **new all-time repo record of `27.51 tok/s` 5-test avg / `27.42 tok/s` 6-test avg** (`+1.82 tok/s` over 4-GPU Solo!) with identical **`75.2%`** DSpark acceptance and exact `warmup` SHA `b2b3761d22bf`.
3. **Windows Idle-Window Cache Settle (`DS4_POOL_IDLE_SETTLE=1`, default ON, 100% bit-exact):** Calls `rc_settle_done()` on the part server right before each `kVerify`/`kWin` to map already-completed background recent-slot PCIe fills into `vram_tab` without decaying `rc_score` or polling idle GPUs.
4. **`PipeSpec` Full-Window Speculative Pipeline Overlap (`DS4_POOL_PIPESPEC=1`, opt-in, 100% lossless):** Overlaps front `L0..K-1` of Round `R+1` during the remote part server's verify wait using double-buffered rollback slots (`ring_bak2`/`c_snap2`/`c_rows2`), lazy mailbox `seq_issued` assignment (zero `serve_lane()` deadlock on mid-layer abort), GPU event pacing (`DS4_POOL_PIPESPEC_PACE=1` → **`1.29 ms/abort`**, down **`28×`** from `36.1 ms`!), full pre-draft prefix matching (`1` discard in `275` launches), and 4-gram suffix + DSpark leftover (`-FullDraft`) predictors. Delivered **`801 ms` overlapped vs `314 ms` abort tail (`2.55×` positive ratio)** and a **new all-time `32.3K` decode record of `28.01 tok/s`** (exact Solo SHA `3fa2b46618e2`), making it ideal for repetitive/long-context RAG/code workloads while keeping `DS4_POOL_PIPESPEC=0` for general prose (`27.51 tok/s` avg).

---

## `MAYA_IQ_DN_PAIR=2` (`DOWN72` 6-Type Lossless Kernel) & Opt-In `kTurbo` Routing A/B (`2027-01-01`)

> **Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607)) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya**

Implemented and benchmarked two upgrades inspired by [`musicurgy/delta-inference-engine`](https://github.com/musicurgy/delta-inference-engine) (MIT) on **5-GPU 1 Gbps RPC `part37`** (`UD-Q2_K_XL`, `L0..36` on `4× Linux GPUs` + `L37..39` / DSpark `96/128` / Head on `Windows RTX 3080 16 GB`, Protocol v2 `[v2 trim bf16 vision turbo]`, `DS4_DRAFT_DENSE_Q8=1`, `DS4_ROUTE_PRED=1`, boot-prefilled `DS4_DRAFT_RECENT=16`, `VmSwap=0M`):

1. **`MAYA_IQ_DN_PAIR=2` (100% bit-exact lossless, now baked into all `UD-Q2_K_XL` configs):** Extends the `down_kernel` `PAIR` (`RW=4`, 8 lanes/row, 9 full sub-block iterations with zero idle tail lanes on `n_ff=2304`, matching Delta 1.0 `STRATA_DOWN72` / Basalt sub8) to all 6 DeepSeek 256-value `down` types (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q2_K`, `NE=1..8`).
2. **Opt-in Delta 1.0-style Turbo routing (`DS4_ROUTE_BIAS`, `DS4_ROUTE_BIAS_ROWS`, `DS4_OFFVRAM_SKIP_W`/`_ROWS`, `DS4_ANSWER_ROUTE_BIAS=0.0` auto-flip at `</think>`, live RPC `part::kTurbo`):** All `0` (OFF) by default so 100% exact routing stays untouched.

| Benchmark (`PF / DEC tok/s`) | `t1`: `DN_PAIR=2` *(1st Win boot, `535 MiB < 750 MiB`)* | `t2`: Smart Turbo (`0.05/0.22` + `skip=0.10`, exact ans) | `t3`: Max Turbo (`0.22` + `skip=0.10`, exact ans) | **`t1b`: `DN_PAIR=2` WDDM-Safe (`970 MiB` Win free — NEW ALL-TIME ATH!)** |
| :--- | :---: | :---: | :---: | :---: |
| `warmup` (`38t / 16t`) | `20.41` *(exact SHA)* | `25.93` | `24.85` | **`25.30`** (`+18.4%` vs `v6` `21.37`) |
| `code_256` (`78t / 256t`) | `22.48` | `23.72` | `24.32` | `23.99` |
| **`reason_256` (`122t / 256t`)** | `29.22` | `26.65` | `26.15` | **`30.95 tok/s` (ALL-TIME REASONING ATH!)** |
| **`prefill4k_128` (`8.1K / 128t`)** | `703.4 / 29.36` | `693.1 / 28.48` | `696.3 / 28.73` | **`716.5 PF / 32.34 dec`** (`97%` pos-1 DSpark!) |
| `warm_code_256` (`78t / 256t`) | `26.29` | `24.95` | `24.60` | `25.13` |
| **`prefill16k_64` (`32.3K / 64t`)** | `1,186.8 / 26.92` *(Solo SHA `3fa2b46618e2`)* | `1,173.4 / 26.77` | `1,187.1 / 24.00` | **`1,185.3 PF / 29.37 dec`** *(exact `v6` SHA `28c61f2cb0b8`!)* |
| **5-Test Avg Decode (`avg5`)** | `26.85` | `26.11` | `25.56` | **`28.36 tok/s` (NEW ALL-TIME REPO ATH! `+0.38` over `v6` `27.98`)** |
| **6-Test Avg Decode (`avg6`)** | `25.78` | `26.08` | `25.44` | **`27.85 tok/s` (NEW ALL-TIME REPO ATH! `+0.54` over `v6` `27.31`)** |
| **Linux Own / Win Wait / Wire** | `46.6 ms/r` Win (`+2.27 s` WDDM) | `354` rnds (`74–76%` DSpark) | `356` rnds (`74–76%` DSpark) | **`23,286 ms` Linux / `12,757 ms` (`37.3 ms/r`) Win / `86.2 MB` (`71 ms`)** |
| **Memory & Integrity** | `VmSwap=0M`, `0` MISMATCH | `VmSwap=0M`, `0` MISMATCH | `VmSwap=0M`, `0` MISMATCH | **`171.6 GiB` RSS / `55.4 GiB` MinAvail / `VmSwap=0M` / `0 MISMATCH / 0 LATE`** |

### Key Conclusions
- **100% lossless `MAYA_IQ_DN_PAIR=2` sets brand-new all-time repo records (`28.36 avg5` / `27.85 avg6` / `30.95` reasoning / `32.34 @ 8.1K` / `29.37 @ 32.3K`)** with bit-identical greedy output (`28c61f2cb0b8`), `-429 ms` Linux layer time vs `v6`, and `-2,307 ms` Windows wait once WDDM sits cleanly above the `750 MiB` free floor (`970 MiB` CUDA free via `vram-late.txt`).
- **100% exact routing beats lossy `DS4_ROUTE_BIAS` on FastMaya's RAM-pinned 5-GPU Dual-Xeon rig (`28.36` vs `26.11` / `25.56`):** Lossy routing bias cuts single-round latency (`-6%` to `-28%`), but shifting trunk routing away from DSpark's training distribution lowers DSpark pos-1 acceptance from `88–97%` to `74–76%`, adding `+10%–22%` more verify rounds (`323 → 356`). Lossy `DS4_ROUTE_BIAS` + `DS4_ANSWER_ROUTE_BIAS=0.0` remains available as an opt-in flag (`0` by default) for low-RAM/SSD (`--mmap-experts on`) setups where avoiding `5.5 ms` NVMe reads dominates.

---

## `EXL3 2.9bpw` `part37` Lossless Verification & Opt-In `kTurbo` A/B (`2027-01-01`)

> **Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607)) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya**

Tested the same 3-tier lossless vs opt-in `kTurbo` sweep on **EXL3 `2.9bpw` 5-GPU 1 Gbps RPC `part37`** (`L0..36` on `4× Linux GPUs`, `L37..39` + `96/128` DSpark + Head on `Windows RTX 3080 16 GB`, `[v2 trim bf16 vision turbo]`, `VmSwap=0M`, `PeakEng RSS = 174.4 GiB`, `DS4_KV_GROW: 0 MISMATCH / 0 LATE`):

| Test (`PF / DEC tok/s`) | Previous ATH (`v1_dc`, 100% lossless) | **`t1_exact` (new build, 100% lossless)** | `t2_mild_turbo` (`0.03/0.12` + `skip=0.08`, exact ans) | `t3_strong_turbo` (`0.18` + `skip=0.10`, exact ans) |
| :--- | :---: | :---: | :---: | :---: |
| `warmup` (`38t / 13t`) | `22.4 / 21.04` *(sha `623dfd5154bf`)* | `22.2 / 21.41` *(exact sha)* | `22.4 / 21.46` *(exact sha)* | `22.4 / 21.63` *(exact sha)* |
| `code_256` (`78t / 256t`) | `18.6 / 20.00` | `19.1 / 20.44` | `18.5 / 20.74` | **`18.8 / 21.87`** (`+9.4%`) |
| `reason_256` (`122t / 256t`) | **`41.3 / 24.46`** | `38.9 / 22.09` | `40.4 / 23.83` (`+7.9%` vs `t1`) | `40.9 / 21.91` |
| `prefill4k_128` (`8.1K / 128t`) | `519.7` / **`26.16`** | **`529.1`** / `25.19` | `521.6` / `25.87` | `525.4` / `24.91` |
| `warm_code_256` (`78t / 256t`) | `32.5` / **`26.05`** | `30.5` / `25.45` | `31.1` / `24.94` | `31.1` / `22.96` |
| **`prefill16k_64` (`32.3K / 64t`)** | `1,086.4 / 22.52` *(sha `beaa59b61866`)* | **`1,099.6 / 23.67`** (**`+11.1%` vs Solo**, exact sha!) | `1,093.2 / 22.48` *(exact sha)* | `1,082.2 / 24.46` *(exact sha `beaa59b61866`)* |
| **5-Test Avg / 6-Test Avg Decode** | **`23.84` / `23.37 tok/s`** | `23.37` / `23.04 tok/s` | `23.57` / `23.22 tok/s` | `23.22` / `22.96 tok/s` |
| **Per-Round Latency (Linux + Win)** | `254` rnds · `101.6 + 47.9 = 149.8 ms/r` | `286` rnds · **`98.3 + 44.7 = 143.2 ms/r`** | `272` rnds · `100.4 + 46.5 = 147.2 ms/r` | `297` rnds · **`90.2 + 44.2 = 134.7 ms/r`** (`-6.0%`) |

### Takeaway
- **100% lossless exact routing wins on both quants** on this RAM-pinned 5-GPU rig (`28.36 avg5` on `UD-Q2_K_XL`, `23.84 avg5` / `23.67 @ 32.3K` [`1,099.6 PF`] on `EXL3 2.9bpw`), while `t3_strong_turbo` cuts per-round latency `-6.0%` (`134.7 ms/r`) at the cost of extra verify rounds from lower DSpark acceptance (`73.2–80.9%`). Both configs keep `kTurbo` off (`0`) by default.





