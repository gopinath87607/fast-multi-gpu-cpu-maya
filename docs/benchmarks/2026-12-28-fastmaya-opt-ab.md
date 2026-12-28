# FastMaya Production A/B Benchmark Research Report (2026-12-28)

> **Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607)) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya**
>
> MIT Licensed. Upstream optimization concepts adapted under MIT License from [LocalMaxxer](https://github.com/LocalMaxxer/LocalMaxxer); see [CREDITS.md](../../CREDITS.md).

## 1. Test Methodology & Memory Safety Controls

All three production models were benchmarked **one at a time** over the live HTTP `/v1/chat/completions` streaming API (`port 8080`, `temperature=0.0`, `top_p=1.0` requested; server config defaults applied where applicable) using [`tools/bench_ab.py`](../../tools/bench_ab.py):

- **Reference Hardware Rig:** `2× RTX 3060 12 GB` (`sm_86`, PCIe Gen3 x16, `10.6 GB/s` live H2D) + `2× RTX 5060 8 GB` (`sm_120`, PCIe Gen3 x8, `6.6–6.7 GB/s` live H2D) · `2× Intel Xeon E5-2680 v4` (28 cores / 56 threads, AVX-2) · `247 GiB DDR4` (2 NUMA nodes) · Crucial P3 Plus NVMe SSD.
- **Page-Cache Hygiene:** Between every run, all inference servers/helpers were stopped and Linux page cache across **70 model shard files (`881.2 GiB`)** was evicted via `posix_fadvise(POSIX_FADV_DONTNEED)` + `sync`.
- **Live RAM & Swap Watchdog:** Sampled `/proc/meminfo` and engine `/proc/<pid>/status` (`VmRSS`, `VmLck`, `VmSwap`) every `1.5 s`. Every passing run below verified **`Engine VmSwap = 0 MiB`**.
- **Standardized Prompt Suite:**
  1. `warmup`: short 16-token warmup (`Reply with just the word READY.`)
  2. `code_256`: C++20 lock-free SPSC ring buffer implementation (`max_tokens=256`)
  3. `reason_256`: 4-GPU PCIe MoE makespan derivation (`max_tokens=256`)
  4. `prefill_8k_128`: structured 64-module C++ specification (`7,742–8,245` prompt tokens depending on tokenizer) + targeted 4-field recall & code generation (`max_tokens=128`)

---

## 2. Executive Summary — Verified Production Winners

| Model & Preset | Recommended Opt-In Flags | Biggest Measured Gains vs Baseline | Engine `VmSwap` |
| --- | --- | --- | ---: |
| **Mistral 5 NemoChonk-Nano-95B** (`configs/nemochonk/nemochonk-nano-1m.json`) | `STRATA_NC_AUTO_THREADS=1` *(100% lossless)* | `code_256`: **`43.57 → 45.17 tok/s` (`+3.7%`)**<br>`8.2K` prefill: **`1,112.5 → 1,152.4 tok/s` (`+3.6%`)**<br>`warmup` TTFT: **`1,666 → 995 ms` (`1.67×`)** | **`0 MiB`** |
| **Hy4.1-Flash Mix-256G SSD-Engram** (`tools/hy4/restart-hy4-1m-ssd-engram.sh`) | `HY4_EG_LRU_MB=2048` + `HY4_HUSH=1` *(100% lossless; full vocab)* | `code_256`: **`20.06 → 21.48 tok/s` (`+7.1%`)**, TTFT **`1,456 → 1,267 ms` (`+14.9%`)**<br>Post-`7.7K` decode: **`19.09 → 21.62 tok/s` (`+13.3%`)**<br>`7.7K` prefill: **`557.8 → 564.4 tok/s` (`+1.2%`)** | **`0 MiB`** |
| **DeepSeek-V4.1-Flash `2.9bpw` RAM-Pin** (`tools/ds4/restart-ds4-1m-clean.sh`, `DS4_MBIND_BIND=0`) | `DS4_MARKOV_MARGIN=12.0` + `DS4_EXL3_STREAM_FP16=1` + `DS4_EXL3_STREAM_SAIL=1` + `DS4_HUSH=1` *(full vocab)* | `reason_256`: **`23.43 → 24.95 tok/s` (`+6.5%`)**<br>Post-`8.1K` decode (bit-identical SHA `c1cb2d8eae7f`): **`22.72 → 23.30 tok/s` (`+2.6%`)**<br>`code_256` TTFT: **`10,359 → 2,880 ms` (`3.60×`)**, decode **`20.44 → 20.59 tok/s`**<br>Cold load time: **`361.6s → 304.6s` (`-15.8%`)** | **`0 MiB`** |

---

## 3. Detailed Model-by-Model A/B Results

### Model 1 — Mistral 5 NemoChonk-Nano-95B (Full Native BF16 + DFlash-2, `1M`)

- **Command:** `numactl --interleave=0,1 serve/server.py --engine nemochonk --config configs/nemochonk/nemochonk-nano-1m.json --port 8080`
- **Memory Profile:** `MinAvail = 182.4 GiB`, `SwapDelta = +0 MiB`, `VmSwap = 0 MiB`, `KV VRAM = 10.00 GiB`, `VRAM experts = 5,117 / 14,336 (35.7%)`.
- **Auto-Threads Selection:** `STRATA_NC_AUTO_THREADS=1` swept per-node DDR4 bandwidth (`17.59 GB/s` per socket) and auto-picked `node0: prefill=13 / pool=13`, `node1: prefill=13 / pool=13`.

| Variant | Load | `warmup` TTFT / Dec | `code_256` TTFT / Dec | `reason_256` TTFT / Dec | `8.2K` Prefill / Dec | `8.2K` Output SHA |
| --- | ---: | --- | --- | --- | --- | --- |
| **1A Baseline** | `120.1s` | `1,666 ms` / `44.67 tok/s` | `695.4 ms` / `43.57 tok/s` | `898.3 ms` / `47.92 tok/s` | `1,112.5 pf` / `52.96 tok/s` | `3be054cd2f6b` |
| **1B `STRATA_NC_AUTO_THREADS=1`** | **`117.1s`** | **`995 ms` / `55.67 tok/s`** | **`677.7 ms` / `45.17 tok/s` (`+3.7%`)** | **`869.5 ms` / `48.14 tok/s` (`+0.5%`)** | **`1,152.4 pf` (`+3.6%`)** / `52.35 tok/s` | `3be054cd2f6b` *(exact)* |

---

### Model 2 — Hy4.1-Flash Mix-256G SSD-Engram (`1M`, DFly2.1)

- **Command:** `tools/hy4/restart-hy4-1m-ssd-engram.sh` (`configs/hy4/hy41-flash-abliterated-mix256g-1m-ssd-engram.json`)
- **Memory Profile:** `PeakEng RSS = 171.8–173.1 GiB`, `VmLck = 164.6 GiB`, `MinAvail = 57.1–65.0 GiB`, `SwapDelta = 0 MiB`, **`VmSwap = 0 MiB`**, `2,609` VRAM expert slots.

| Variant | Load | `warmup` TTFT / Dec | `code_256` TTFT / Dec | `reason_256` TTFT / Dec | `7.7K` Prefill / Dec | DFly2 Kept (`code` / `reason` / `7.7K`) |
| --- | ---: | --- | --- | --- | --- | --- |
| **2A Baseline** | `349.6s` | `1,030 ms` / `15.10 tok/s` | `1,456 ms` / `20.06 tok/s` | `2,076 ms` / `21.63 tok/s` | `557.8 pf` / `19.09 tok/s` | `178/250` · `179/241` · `60/90` |
| **2B `SHORTLIST=65536` + `EG_LRU=2048` + `HUSH=1`** | `390.2s` | `955 ms` / **`16.87 tok/s`** | `1,318 ms` / `19.73 tok/s` *(-1.6%)* | `2,012 ms` / `20.64 tok/s` *(-4.6%)* | `562.1 pf` / **`22.02 tok/s` (`+15.3%`)** | `167/256` · `169/265` · `65/94` |
| **2C `EG_LRU=2048` + `HUSH=1` *(no shortlist)*** | **`321.1s`** | **`947 ms` / `16.41 tok/s`** | **`1,267 ms` (`+14.9%`) / `21.48 tok/s` (`+7.1%`)** | **`2,006 ms`** / `21.20 tok/s` | **`564.4 pf` (`+1.2%`) / `21.62 tok/s` (`+13.3%`)** | Full 120,832 vocab |

---

### Model 3 — DeepSeek-V4.1-Flash `2.9bpw` RAM-Pin (`1M`, DSpark + EXL3 Stream)

- **Command:** `tools/ds4/restart-ds4-1m-clean.sh` (`configs/ds4/maya-ds4-1214-1m-rampin.json` with `DS4_MBIND_BIND=0` for NUMA safety alongside a running VM; `pin_scales` locked `5.3–5.7 GiB`).
- **Memory Profile:** `PeakEng RSS = 195.4–195.5 GiB`, `MinAvail = 32.6–35.1 GiB`, **`Engine VmSwap = 0 MiB`** across all 4 variants!
- **Live `sail()` PCIe H2D Measurements:** `CUDA0 RTX 3060 = 10.64 GB/s`, `CUDA1 RTX 5060 = 6.62 GB/s`, `CUDA2 RTX 5060 = 6.74 GB/s`, `CUDA3 RTX 3060 = 10.65 GB/s`.

| Variant | Load | `warmup` TTFT / Dec | `code_256` TTFT / Dec | `reason_256` TTFT / Dec | `8.1K` Prefill / Dec | DSpark Kept (`code` / `reason` / `8.1K`) |
| --- | ---: | --- | --- | --- | --- | --- |
| **3A Baseline (`DS4_MBIND_BIND=0`)** | `361.6s` | `5,231 ms` / `12.74 tok/s` | `10,359 ms` / `20.44 tok/s` | `2,835 ms` / `23.43 tok/s` | `426.8 pf` / `22.72 tok/s` | `122/160` · `140/166` · `93/102` |
| **3B `SHORTLIST=65536` + `MARKOV=12` + `FP16` + `SAIL` + `HUSH`** | `306.1s` | `2,326 ms` / `16.09 tok/s` | `2,831 ms` / `19.66 tok/s` *(-3.8%)* | `2,827 ms` / `21.72 tok/s` *(-7.3%)* | `426.8 pf` / `20.23 tok/s` *(-11.0%)* | `89/113` · `121/150` · `81/99` *(blinded >65K!)* |
| **3C `MARKOV=12` + `FP16` + `SAIL` + `HUSH` *(WINNER)*** | **`304.6s`** | **`2,312 ms` (`2.26×`) / `16.02 tok/s` (`+25.7%`)** | **`2,880 ms` (`3.60×`) / `20.59 tok/s` (`+0.7%`)** | `2,906 ms` / **`24.95 tok/s` (`+6.5%`)** | `426.4 pf` / **`23.30 tok/s` (`+2.6%`, exact SHA)** | Full 129,280 vocab |
| **3D `3C` + `DS4_MAILBOX=1`** | `306.1s` | `2,367 ms` / **`17.77 tok/s`** | **`2,678 ms`** / `19.27 tok/s` *(-5.7%)* | **`2,777 ms`** / `22.07 tok/s` *(-5.8%)* | **`431.5 pf` (`+1.1%`)** / `20.01 tok/s` *(-11.9%)* | Non-graph spin-wait overhead |

---

## 4. Key Empirical Research Findings

1. **NUMA `DS4_MBIND_BIND=1` (`MPOL_BIND`) Swap Trap under Uneven Layer Splits:**
   - On dual-socket Xeons (`GPU0+GPU1` on Node 0, `GPU2+GPU3` on Node 1), `DS4_SPLIT="5,5,5,6,5@0,3@1,3@2,8@3"` assigns **22 layers to Node 1** vs **18 layers to Node 0**.
   - When a VM (`VirtualBoxVM`, `6.6 GiB`) or desktop apps share the host, hard `MPOL_BIND` (`DS4_MBIND_BIND=1`) exhausts Node 1's `113 GiB` free RAM at `Eng RSS=189 GiB` and forces `maya-ds4` into swap (`VmSwap=367 MiB`, `+414 MiB` in 2s) **even while `34 GiB` of free RAM sits unused on Node 0**.
   - Switching to **`DS4_MBIND_BIND=0` (`MPOL_PREFERRED`)** kept ~97% of experts NUMA-local while safely spilling the last few GiB onto Node 0, eliminating engine swap completely (**`VmSwap = 0 MiB`**, `MinAvail = 32.6–35.1 GiB`).

2. **Prefix Vocab Shortlist (`*_DRAFT_SHORTLIST=65536`) Trap on Non-Frequency-Sorted BPE Tokenizers:**
   - Although `*_DRAFT_SHORTLIST=65536` sped up draft LM-head rounds (`8.8 → 6.1 ms` on Hy4 DFly2.1; `1-row: 66.3 → 60.9 ms`, `6-row: 252.2 → 173.7 ms` on DS4), both **DeepSeek-V4.1 (`129,280` vocab)** and **Hy4.1 (`120,832` vocab)** place common C++/math tokens above ID `65536`.
   - As a result, naive prefix truncation at `65536` dropped accepted drafts by `6–27%` (`122→89` & `140→121` on DS4; `178→167` & `179→169` on Hy4), erasing the draft-head speedup.
   - Dropping `*_DRAFT_SHORTLIST` (keeping full vocab) while retaining the other new flags delivered **net wins on both models** (`+6.5%` on DS4 `reason_256`, `+7.1%` on Hy4 `code_256`, `+13.3%` on Hy4 post-`7.7K` decode). *(By contrast, `NemoChonk` DFlash-2 uses an explicit frequency-remapped `draft_vocab` table, so its `65536` shortlist does not lose common tokens.)*

3. **`DS4_MAILBOX=1` Tradeoff (Non-Graph vs CUDA-Graph Decode):**
   - `DS4_MAILBOX=1` slightly improved `8.1K` prefill (`426.8 → 431.5 tok/s`, `+1.1%`) and TTFT (`2,678 ms`), and confirmed zero hangs/correctness with scaled FP16 + PDL split.
   - However, on non-CUDA-graph RAM-pinned decode (`3D`), the extra spin-wait kernel + FP16 round-trip slowed decode by `~6–12%` vs `3C` (`24.95 → 22.07 tok/s`). Keep `DS4_MAILBOX=0` for non-graph configs; reserve `DS4_MAILBOX=1` for CUDA-Graph-captured single-submission decode paths.

---

## 5. HorizonKV (`ashhart/HKV`, MIT License) Port & 3-Way `WHT-4` vs `FP8` vs `BF16` Benchmark

Audited [`ashhart/HKV`](https://github.com/ashhart/HKV) (**HorizonKV v0.7.0**, **MIT License**, Copyright © 2026 Ash Hart) and ported its core mathematical & GPU primitives into [`src/core/hkv_kv_opt.hpp`](../../src/core/hkv_kv_opt.hpp) + live CUDA wiring in `strata-nemochonk` (`--kv-wht4 1` / `STRATA_NC_KV_WHT4=1`):

- **Randomized Fast Walsh-Hadamard Transform (`RHT-256`) + Optimal Gaussian Lloyd-Max 4-bit KV Compression (`20.22 dB` SNR, `MSE = 0.0095`):**
  - 100% in-register warp-shuffle butterfly (`__shfl_xor_sync`, zero shared memory, zero butterfly multiplications) for `head_dim = 256` (`NemoChonk-Nano-95B` & `NemoChonk-Flash-422B`).
  - Uses exact orthogonality ($Q^T Q = I_{256}$): rotates $Q$ once before the KV loop, scores & accumulates $V$ directly in WHT space at **4× lower bandwidth than BF16 (2× lower than FP8)** across both decode split-K (`k_mqa_attn_mqa16_wht4`) and BF16 WMMA Tensor Core prefill (`k_mqa_attn_mqa16_wht4_tc`), and applies $Q^T$ once at the end.
  - Keeps `idx_k` in `FP8` so all DSA Lightning Indexer kernels run untouched with zero recall loss.
- **Additional Reusable Primitives in [`src/core/hkv_kv_opt.hpp`](../../src/core/hkv_kv_opt.hpp):** Theorem 2b Certified Moment-Box Zero-Drop Value Residuals (`pack_moment_box`, `score_moment_box`) and 4-part sign-split `QBox` interval bounds (`qbox_ub_dot`), all verified by [`tests/test_hkv_kv_opt.cu`](../../tests/test_hkv_kv_opt.cu) (`0.00e+00` CPU–GPU RHT-256 parity, `0.991` cosine across `T=1/4/16`, 100% sound Theorem 2b & QBox certificates) + `nc_unit_test` (`ALL UNIT TESTS: PASS`).

### Live 4-GPU 3-Way Comparison on `NemoChonk-Nano-95B` (`1M` Context Pool, `STRATA_NC_AUTO_THREADS=1`, `VmSwap = 0 MiB`)

| Metric | `kv=BF16` (`1B`) | `kv=FP8` (`--kv-fp8 1`) | **`kv=WHT4` (HKV MIT, `STRATA_NC_KV_WHT4=1`)** | WHT-4 vs BF16 | WHT-4 vs FP8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **1M KV Cache VRAM (8 DSA layers)** | `10.00 GiB` | `5.09 GiB` | **`3.09 GiB`** | **`-6.91 GiB` (`3.23×` smaller)** | **`-2.00 GiB` (`1.65×` smaller)** |
| **VRAM MoE Experts (auto-filled)** | `5,117 / 14,336` (`35.7%`) | `6,785 / 14,336` (`47.3%`) | **`7,423 / 14,336` (`51.8%`)** | **`+2,306` slots (`+45.1%`)** | **`+638` slots (`+9.4%`)** |
| **GPU 0 Bottleneck Experts (RTX 3060)** | `147 / 512` (`28.7%`) | `216 / 512` (`42.2%`) | **`240 / 512` (`46.9%`)** | **`+93` slots/layer** | **`+24` slots/layer** |
| **`warmup` TTFT / Decode** | `995 ms` / `55.67 tok/s` | `909 ms` / `59.11 tok/s` | **`866 ms` / `59.32 tok/s`** | **`+14.9%` TTFT · `+6.6%` dec** | **`+5.0%` TTFT · `+0.4%` dec** |
| **`code_256` TTFT** | `677.7 ms` (`97.4 pf`) | `582.1 ms` (`113.4 pf`) | **`521.9 ms` (`126.5 pf`)** | **`+29.9%` faster TTFT** | **`+11.5%` faster TTFT** |
| **`reason_256` TTFT / Decode** | `869.5 ms` / `48.14 tok/s` | `702.7 ms` / **`53.57 tok/s`** | **`630.9 ms`** / `51.90 tok/s` | **`+37.8%` TTFT · `+7.8%` dec** | **`+11.4%` TTFT** / `-3.1%` |
| **`8.2K` Engine Prefill (Client PF)** | `1,134.8` (`1,152.4`) | `1,294.5` (`1,268.2`) | **`1,392.7` (`1,362.2 tok/s`)** | **`+22.7%` (`+18.2%` client)** | **`+7.6%` (`+7.4%` client)** |
| **`8.2K` Post-Prefill Decode** | `52.35 tok/s` | `56.16 tok/s` | **`58.08 tok/s`** | **`+10.9%` faster decode** | **`+3.4%` faster decode** |
| **`8.2K` 128-Token Output SHA** | `3be054cd2f6b` | `3be054cd2f6b` | **`3be054cd2f6b`** | **128/128 bit-identical!** | **128/128 bit-identical!** |
| **Engine `VmSwap` / `MinAvail`** | `0 MiB` / `182.4 GiB` | `0 MiB` / `190.2 GiB` | **`0 MiB` / `190.2 GiB`** | **`+7.8 GiB` more free RAM** | **`0 MiB` swap** |

> **Why HKV `WHT-4` outperforms even `FP8` on mixed 4-GPU rigs:** Shrinking 1M KV from `10.00 GiB` (BF16) or `5.09 GiB` (FP8) down to **`3.09 GiB`** unlocks **`+2,306` extra VRAM MoE expert slots vs BF16 (`+638` vs FP8)**, pushing live VRAM expert hit rate to **`92.3%–96.0%`** while keeping 128/128 exact token parity after `8,245` tokens of context!

