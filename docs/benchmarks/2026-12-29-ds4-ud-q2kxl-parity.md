# DeepSeek-V4.1-Flash-1214 `UD-Q2_K_XL` — Full Lossless EXL3-Parity Support & A/B Benchmarks

> **Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607)) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya**

## Summary

This report documents bringing **Unsloth `DeepSeek-V4.1-Flash-1214-GGUF` (`UD-Q2_K_XL`, shards 1–6 + zero-copy reused native `FP8+E8M0` Engram + lossless DSpark drafter + reused `BF16` vision)** in `maya-ds4` (`src/ds4/ds4_model.cu`, `src/ds4/ds4_exl3_stream.cuh`, `src/ds4/ds4_iq_cpu.cpp`, `src/kernels/cpu/iq2v_*`, `src/kernels/cpu/iq3v_*`) to **full strictly-lossless feature, kernel, and speed parity with — and well ahead of — our fastest `EXL3 2.9 bpw` preset**.

All measurements were collected on the same heterogeneous 4-GPU + dual-socket CPU server using `tools/bench_ab.py` (greedy `temperature=0.0`, `top_p=1.0`, full page-cache eviction between runs, live RAM/swap watchdog):

- **GPUs (`40 GiB` total VRAM)**: `CUDA0` RTX 3060 12 GB (`sm_86`, PCIe Gen3 x16, `11.0 GB/s`), `CUDA1` RTX 5060 8 GB (`sm_120`, PCIe Gen3 x8, `6.9 GB/s`), `CUDA2` RTX 5060 8 GB (`sm_120`, PCIe Gen3 x8, `6.9 GB/s`), `CUDA3` RTX 3060 12 GB (`sm_86`, PCIe Gen3 x16, `10.0–11.0 GB/s`)
- **CPUs**: `2× Intel Xeon E5-2680 v4` (28 physical cores / 56 logical threads, Broadwell AVX-2 + FMA + F16C)
- **Host RAM**: `247 GiB DDR4` across 2 NUMA nodes (`Node 0: 128.6 GB`, `Node 1: 124.9 GB`), `VmSwap = 0 MiB` on every passing run
- **Config**: [`configs/ds4/maya-ds4-1214-ud-q2-k-xl-1m-rampin.json`](../../configs/ds4/maya-ds4-1214-ud-q2-k-xl-1m-rampin.json)
- **Launchers**: [`tools/ds4/restart-ds4-1214-q2kxl-1m-clean.sh`](../../tools/ds4/restart-ds4-1214-q2kxl-1m-clean.sh) · [`tools/ds4/start-ds4-1214-q2kxl-1m-fast.sh`](../../tools/ds4/start-ds4-1214-q2kxl-1m-fast.sh)

---

## Strictly Lossless Features Ported & Built for RAM-Pinned GGUF

### Phase 1 (`M1`–`M7`): VRAM Capacity, Lending, Recent Cache, and `NH=2` CE Prefetch
1. **Full 4-GPU VRAM Tail Lending (`DS4_EXL3_LEND=3` / `DS4_GGUF_LEND=3` + `DS4_EXL3_LEND_AUTO=1`)**:
   - Reclaims prompt chunk buffers (`own_lend`), staging rings (`ring_lend`), and dynamic buffers (~2.66–2.73 GB per GPU) into decode VRAM slots between chunked prefills.
   - Adjusted the pre-check threshold under `DS4_EXL3_LEND_AUTO=1` so all 4 GPUs (including `8 GB` `CUDA1` and `CUDA2` carrying larger `IQ3_XXS`/`IQ3_S` layers) lend cleanly, doubling total VRAM capacity from **949 slots → 1,856–1,864 slots** (`533–541` static + `1,280` dynamic recent + `43` spare).
   - Restores lent tail slots straight from pinned RAM via `stream_expert()` in **130–387 ms** (zero NVMe reads). Verified **100% bit-exact** via `DS4_CHECK_LEND=1` (`650 lent slot parts, 0 not as before` across 78-, 122-, 8,136-, and 32,305-token prompts).
2. **Two-Tier Dynamic Recent Expert Cache (`DS4_RECENT=32` + `DS4_RECENT_FIT=2`)**:
   - Enabled `recent_n=32` and `DS4_RECENT_FIT=2` for RAM-pinned GGUF (`--mmap-experts off`), guaranteeing all 40 trunk layers keep 32 dynamic LRU recent slots + 1 spare + static slots without starving larger `MXFP4`/`IQ3_S` layers.
3. **GPU-NUMA-Local Layer Binding (`DS4_PACKED_INTERLEAVE=3`, `DS4_NUMA_GUARD_GB=24`) & `NH=2` Asynchronous Next-Layer Copy Engine Prefetch (`x3s_enqueue_h2d()`)**:
   - Key dual-socket architectural breakthrough: unlike compute-bound `EXL3 2.9 bpw` (`~0.38 ms/unit`), GGUF AVX-2 `IQ2`/`IQ3` CPU kernels are **~2× faster and memory-bandwidth-bound** (`~0.20 ms/unit`). Running `DS4_COPY_NUMA=1` (`NH=1`) forced all 28 cores onto one socket's DDR4 + QPI link and slowed CPU experts from `0.214 ms/unit` → `0.344 ms/unit`.
   - `x3s_enqueue_h2d()` assembles `NH=2` pinned row halves directly into contiguous VRAM prefetch buffers on `OD.cst` (6 async H2D DMAs), preserving **100% of dual-socket local DDR4 CPU bandwidth** *and* adding **11.6–14.2% free CPU-unit elimination** via next-layer CE prefetch (`READY_ONLY=1`, `100.0% ready`, `0 tail stalls`, `LAZY=1`).

### Phase 2 (`M8`–`M10`): Closing the Final 3 Lossless Parity Gaps + GPU `PAIR` Down Kernel
4. **Broadwell AVX-2 + F16C Fast IQ CPU Kernels (`src/kernels/cpu/iq2v_*`, `src/kernels/cpu/iq3v_*`, `src/ds4/ds4_iq_cpu.cpp`)**:
   - Every new form is verified **bit-for-bit exact (`std::memcmp == 0`)** against `ggml-cpu`'s reference dot via `own_check()` before auto-selection:
     - **`IQ3_S` `v2` (`rows3s_a2`, 19.5 GB = 10.5% of model)**: previously had no AVX-2 second-gen form (`v1 -`). Added `8 KB` L1 `qh256` 9-bit mask table + `vpgatherdd` + `vbroadcastss/vpaddb(0x7F)` signs + `512 B` fused L1 `sc32` scale table + hardware F16C `vcvtph2ps` + `_mm_prefetch(+1024)`. Drops 1-token from `182 us` native / `158 us` gather → **`131 us` (`123 us` standalone)** and 4-token from `270 us` → **`210 us` (-22.2%)**.
     - **`IQ3_XXS` `v6` (`rows3g_opt`, 86.7 GB = 46.6% of model)**: eliminates stack store-forwarding on scales (`512 B` fused L1 `sc32` operand in `vpmaddwd`), adds hardware F16C scale decode and 4 KB page-crossing `_mm_prefetch(+512)`. Cuts 28-thread `IQ3_XXS/IQ3_XXS/IQ3_XXS` expert time from `0.211 ms` → **`0.169 ms` (-19.9%, `80.2 GB/s`)** and `IQ3_XXS/IQ3_XXS/IQ3_S` from `0.231 ms` → **`0.173 ms` (-25.1%, `81.5 GB/s`)**.
     - **`IQ2_XXS` `v4` (`rows2_sc32`, 33.9 GB = 18.2% of model)**: replaces stack scale store-forwarding with `512 B` fused `sc32` + hardware F16C + `_mm_prefetch(+768)`. Drops 1-token from `122 us` native / `115 us` `DS4_IQ2XXS_FAST=1` / `103 us` `v1` → **`91 us` (-11.7% vs `v1`, -20.9% vs `DS4_IQ2XXS_FAST=1`)**; switched config to `DS4_IQ2XXS_FAST=0`.
     - **`IQ2_S` `v4` (`rows2s` F16C, 29.0 GB = 15.6% of model)**: keeps zero-L1D-pressure register scales `Z` + adds hardware F16C + `_mm_prefetch(+768)`. Drops 1-token `100 us` → **`95 us`**, and 28-thread `IQ2_S/IQ2_S/MXFP4` hits **`0.117 ms/expert` (`118 GB/s`)**.
     - **`IQ2_XS` `v1` (`rows2xs`, 5.2 GB = 2.8% of model)**: added full AVX-2 + F16C `own()` path (`+25.7%` standalone at `nt=4`), auto-timed against `iq_avx2.cpp`.
   - Overall live decode CPU lane dropped from `0.214–0.222 ms/unit` → **`0.194–0.205 ms/unit` (-9.5%)**.
5. **`NH=2` Direct Zero-Copy Static Swaps (`DS4_EXL3_DIRECT_SWAPS=1`, `src/ds4/ds4_model.cu`)**:
   - Extended `swap_in_mx()` to `NH > 1` via `x3s_enqueue_h2d()` and new `x3s_enqueue_d2h()` (`3 × NH` direct async H2D/D2H transfers between pinned NUMA RAM and VRAM, eliminating CPU `ram_to_blob` / `blob_to_ram` staging copies). Also converted `DS4_CHECK_SWAPS=1` readback to non-blocking `copy_st[x.dev]` (`8/8` verified `matches the model file` byte-for-byte on both H2D and D2H).
6. **`NH=2` Segmented SM-Pull Cooperative All-GPU Peer Streaming (`DS4_EXL3_STREAM=2`, `CE=0`, `LAZY=1`, `FP16=1`) + GPU `down_kernel` PAIR (`MAYA_IQ_DN_PAIR=1`)**:
   - Extended `x3s::PeerPull` and `x3s::peer_pull_ring_kernel` in `src/ds4/ds4_exl3_stream.cuh` with `kPeerSegs = 12` so idle peer GPUs assemble `3 matrices × NH` NUMA host halves directly into contiguous peer VRAM via 4-in-flight `uint4` SM loads, **without** `CE!=0` or `CUDA_MODULE_LOADING=EAGER` (avoiding M6's driver-lock deadlock and `-64` VRAM slot loss).
   - Achieved **`6.99–7.19 GB/s`** effective end-to-end (pull + compute + FP16 push) on `CUDA0` (`wait = 0.018 ms/job`), **`6.18–6.19 GB/s`** on `CUDA3` (`wait = 0.047 ms/job`), and **`4.71–5.02 GB/s`** on `CUDA1/CUDA2`, pushing total GPU offload from `9%` → **`12–13%`** while cutting heavy `T=5..6` verify rounds by **-8% to -12%** and `T=16` rounds by **-19.7%**.
   - Enabled `MAYA_IQ_DN_PAIR=1` (`RW=4` GPU `down_kernel` for `IQ3_XXS` & `IQ3_S` on `DeepSeek-V4.1-Flash` `n_ff = 2304`), boosting 8.1K prefill `+6.0%` (`455.5 → 482.6 tok/s`) and decode across all prompts.
   - Set `DS4_EXL3_STREAM_PEER_MAX=1,1,1,1` and `MAYA_VRAM_LATE_MB=420` so every GPU retains **`~250–320 MiB`** free VRAM (`419–445 MiB` at startup) even after all peer quant modules lazy-load.

---

## Apples-to-Apples Comparison vs `EXL3 2.9 bpw` (`tools/bench_ab.py`, Greedy `temp=0`)

| Benchmark (`bench_ab.py`) | `EXL3 2.9 bpw` (best `ds4_3c`) | `UD-Q2_K_XL` Baseline (`M0`) | `UD-Q2_K_XL` Phase 1 (`M4`) | **`UD-Q2_K_XL` Final (`M10`)** | `M10` vs `M0` | `M10` vs `EXL3 2.9 bpw` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `warmup` (`38` in / `16` out) | `16.02 tok/s` | `17.23 tok/s` | `18.57 tok/s` | **`21.21 tok/s`** | **+23.1%** | **+32.4%** |
| `code_256` (`78` in / `256` out) | `20.59 tok/s` (`27.1` pf) | `20.57 tok/s` (`42.4` pf) | `23.90 tok/s` (`36.9` pf) | **`23.79 tok/s`** (`35.8` pf) | **+15.7%** | **+15.5%** (`+32.1%` pf) |
| `reason_256` (`122` in / `256` out) | `24.95 tok/s` (`42.0` pf) | `21.11 tok/s` (`62.8` pf) | `26.14 tok/s` (`59.6` pf) | **`26.65 tok/s`** (`58.6` pf) | **+26.2%** | **+6.8%** (`+39.5%` pf) |
| `prefill4k_128` (`8,136` in / `128` out) | `23.30 tok/s` (`426.4` pf) | `21.90 tok/s` (`491.7` pf) | `25.04 tok/s` (`455.5` pf) | **`27.69 tok/s`** (**`482.6`** pf) | **+26.4%** | **+18.8%** (**+13.2%** pf) |
| `warm_code_256` (`78` in / `256` out) | — | `20.54 tok/s` | `24.64 tok/s` | **`24.03 tok/s`** | **+17.0%** | — |
| `prefill16k_64` (`32,305` in / `64` out) | — | `20.87 tok/s` (`1,190.8` pf) | `25.23 tok/s` (`1,160.5` pf) | **`26.29 tok/s`** (**`1,166.6`** pf) | **+26.0%** | — |
| **5-test mean decode** | — | `21.00 tok/s` | `24.99 tok/s` | **`25.69 tok/s`** | **+22.3%** | — |

---

## Full Milestone Ablation Progression (`M0` → `M10`)

| Milestone | Key Configuration | VRAM Slots | CPU Lane / Offload | `code_256` | `reason_256` | `pf8k` Dec (PF) | `warm_code` | `pf32k` Dec (PF) | Mean5 | `VmSwap` |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M0 Baseline** | `NH=2`, no lend, `recent=0`, `IQ2XXS_FAST=1` | `949` (`0` rc) | `41.4%` (`7.23` ex/call) | `20.57` | `21.11` | `21.90` (`491.7`) | `20.54` | `20.87` (`1190.8`) | `21.00` | `0 MiB` |
| **M1 Lend+Recent** | `NH=2`, `LEND=3` (3/4 GPUs), `RECENT=32`, `CHECK_LEND=1` (`0/650` err) | `1,634` (`1,134` rc) | `26.5%` (`5.38` ex/call) | `21.85` | `24.80` | `23.49` (`317.2`*) | `23.03` | `21.80` (`876.7`*) | `22.99` | `0 MiB` |
| **M2 NH=1 Full Parity** | `NH=1` + `INTERLEAVE=3` + `STREAM=2` + `PREFETCH=2,1,1,2` | `1,864` (`1,280` rc) | `20.1%` (`0.344 ms/u` — QPI/DDR4 bottleneck) | `18.62` | `22.86` | `20.30` (`469.7`) | `19.72` | `18.45` (`1133.4`) | `19.99` | `0 MiB` |
| **M3 NH=2 + 4-GPU Lend** | `NH=2` + all 4 GPUs `LEND=3` + `RECENT=32` + `RECENT_FIT=2` | `1,864` (`1,280` rc) | `20.1–23.2%` (full 2-socket DDR4) | `23.69` | `26.99` | `27.29` (`484.0`) | `22.85` | `22.77` (`1164.3`) | `24.72` | `0 MiB` |
| **M4 NH=2 + CE Prefetch** | M3 + `NH=2` CE Prefetch `2,1,1,2` (`READY_ONLY=1`, `T2=4`, `LAZY=1`, `SAIL=1`) | `1,864` (`1,280` rc) | `0.214–0.222 ms/u`, `9–11%` GPU pf | `23.90` | `26.14` | `25.04` (`455.5`) | `24.64` | `25.23` (`1160.5`) | `24.99` | `0 MiB` |
| **M5 IQ2v + T2=2** | M4 with `DS4_IQ2XXS_FAST=0`, `PREFETCH_T2=2` | `1,864` | `0.217–0.224 ms/u`, `2.5×` busy-skips | `22.45` | `26.05` | `27.17` (`456.8`) | `23.04` | `22.51` (`1164.3`) | `24.24` | `0 MiB` |
| **M6 NH=2 CE Peer (`CE=2`)** | M4 + `DS4_EXL3_STREAM=2`, `DS4_EXL3_STREAM_CE=2` (`EAGER`) | `1,800` (`-64`) | CUDA driver-lock stall (`EAGER` + `CE!=0`) | aborted | — | — | — | — | — | `0 MiB` |
| **M7 Deeper Fills/PF** | M4 + `DS4_RECENT_FILLS=4`, `PREFETCH=3,2,2,3` | `1,864` | `41.8` fills/tick vs `30.8` (PCIe contention) | `22.04` | `24.62` | `23.69` (`455.6`) | `25.63` | `21.61` (`1162.4`) | `23.52` | `0 MiB` |
| **M8 AVX-2 F16C + Direct Swaps** | M4 + new `IQ3_XXS v6`, `IQ3_S v2`, `IQ2_XXS v4`, `IQ2_S v4` (`IQ2XXS_FAST=0`) + `NH=2` direct swaps | `1,863` (`1,280` rc) | **`0.194–0.204 ms/u`** (**-9.5%**) | `23.92` | `26.68` | `27.62` (`431.2`) | `23.59` | `23.13` (`1158.3`) | `24.99` | `0 MiB` |
| **M9 + NH=2 SM-Pull Peers + DN_PAIR** | M8 + `STREAM=2` (`CE=0`, `LAZY=1`, `FP16=1`, `PEER_MAX=2,1,1,2`) + `MAYA_IQ_DN_PAIR=1` | `1,893` (`1,280` rc) | `0.201 ms/u`, `12–13%` GPU (`7.2 GB/s` peer), `0.1–0.2G` free | `23.09` | **`27.41`** | `26.63` (`483.9`) | `24.23` | `23.88` (`1168.9`) | `25.05` | `0 MiB` |
| **M10 Final Winner (`PEER=1,1,1,1` + `LATE=420`)** | **M9 with `PEER_MAX=1,1,1,1` + `MAYA_VRAM_LATE_MB=420` (safe headroom)** | **`1,856` (`1,280` rc)** | **`0.201 ms/u`, `12–13%` GPU (`7.19 GB/s` peer), `0.2–0.3G` free** | **`23.79`** | **`26.65`** | **`27.69`** (**`482.6`**) | **`24.03`** | **`26.29`** (**`1166.6`**) | **`25.69`** | **`0 MiB`** |

*\*M1 prefill timings include `DS4_CHECK_LEND=1` (~8–10 s per prompt of full D2H before/after byte-by-byte verification of all 650 lent VRAM slot parts).*

### Broadwell AVX-2 + F16C 28-Thread CPU Expert Latency (`M4` → `M8`/`M10`)

| Expert Quant Tuple (Gate / Up / Down) | Expert Size | M4 (`ms/exp`) | M8/M10 (`ms/exp`) | Speedup | Effective BW |
| --- | ---: | ---: | ---: | ---: | ---: |
| `IQ2_XXS / IQ2_XXS / IQ2_XXS` | `9.12 MB` | `0.119 ms` | **`0.110 ms`** | **-7.6%** | `82.9 GB/s` |
| `IQ2_XXS / IQ2_XXS / IQ3_XXS` | `10.60 MB` | `0.137 ms` | **`0.131 ms`** | **-4.4%** | `80.9 GB/s` |
| `IQ2_S / IQ2_S / MXFP4` | `13.82 MB` | `0.132 ms` | **`0.117 ms`** | **-11.4%** | **`118.1 GB/s`** |
| `IQ2_S / IQ2_S / IQ3_S` | `12.63 MB` | `0.173 ms` | **`0.145 ms`** | **-16.2%** | `87.1 GB/s` |
| `IQ3_XXS / IQ3_XXS / IQ3_XXS` | `13.55 MB` | `0.211 ms` | **`0.169 ms`** | **-19.9%** | `80.2 GB/s` |
| `IQ3_XXS / IQ3_XXS / IQ3_S` | `14.10 MB` | `0.231 ms` | **`0.173 ms`** | **-25.1%** | `81.5 GB/s` |

### Verify Round Latency (`DS4_DRAFT_COST`, `ctx < 8K` & `ctx < 64K`)

| Window Size | M0 (`ctx<8K`) | M4 (`ctx<8K`) | **M10 (`ctx<8K`)** | Reduction (`M0→M10`) | M4 (`ctx<64K`) | **M10 (`ctx<64K`)** | Reduction (`M4→M10`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 row | `65.7 ms` | `57.9 ms` | **`58.8 ms`** | **-10.5%** | `68.3 ms` | **`66.6 ms`** | **-2.5%** |
| 2 rows | `88.7 ms` | `71.6 ms` | **`72.1 ms`** | **-18.7%** | `87.5 ms` | **`83.8 ms`** | **-4.2%** |
| 3 rows | `121.1 ms` | `95.6 ms` | **`95.7 ms`** | **-21.0%** | `112.0 ms` | **`110.9 ms`** | **-1.0%** |
| 4 rows | `154.4 ms` | `117.9 ms` | `133.7 ms` | **-13.4%** | `135.7 ms` | **`132.7 ms`** | **-2.2%** |
| 5 rows | `175.5 ms` | `143.3 ms` | **`134.3 ms`** | **-23.5%** | `155.8 ms` | **`150.3 ms`** | **-3.5%** |
| 6 rows | `204.1 ms` | `168.4 ms` | **`153.4 ms`** | **-24.8%** | `178.4 ms` | **`164.4 ms`** | **-7.8%** |
| 16 rows | — | — | **`299.1 ms`** | — | `382.0 ms` | **`306.9 ms`** | **-19.7%** |

---

## Verification & Attribution

- **Bit-Exactness**:
  - CPU kernels: every new AVX-2+F16C form (`IQ3_XXS v6`, `IQ3_S v2`, `IQ2_XXS v4`, `IQ2_S v4`, `IQ2_XS v1`) passes exact `std::memcmp == 0` parity against `ggml-cpu` via `own_check()`.
  - `NH=2` direct zero-copy static swaps: `DS4_CHECK_SWAPS=1` verified `8/8` (`matches the model file` byte-for-byte on both H2D into VRAM and D2H into `ram_part` NUMA halves).
  - 4-GPU VRAM tail lending: `DS4_CHECK_LEND=1` verified `650 lent slot parts, 0 not as before` across short, 8.1K, and 32.3K chunked prefills.
- **UI Label**: Added `"family": "deepseek", "ds4_quant": "gguf-q2_k_xl"` in `installer` so `tools/maya_quants.py` reports **`DeepSeek V4.1 · UD-Q2_K_XL`**.
- **Memory Safety**: Peak RSS `194.0 GiB`, `MinAvail = 40.1 GiB`, `VmSwap = 0 MiB`, `419–445 MiB` startup / `~250–320 MiB` steady-state free VRAM across all 4 GPUs.
- **Credit**: Benchmarks & optimization by Gopi (`@gopinath87607`) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
