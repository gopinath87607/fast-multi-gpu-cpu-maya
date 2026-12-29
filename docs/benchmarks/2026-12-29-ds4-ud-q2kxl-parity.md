# DeepSeek-V4.1-Flash-1214 `UD-Q2_K_XL` — Full Lossless EXL3-Parity Support & A/B Benchmarks

> **Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607)) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya**

## Summary

This report documents bringing **Unsloth `DeepSeek-V4.1-Flash-1214-GGUF` (`UD-Q2_K_XL`, shards 1–6 + zero-copy reused native `FP8+E8M0` Engram + lossless DSpark drafter + reused `BF16` vision)** in `maya-ds4` (`src/ds4/ds4_model.cu`) to **full strictly-lossless feature and speed parity with — and ahead of — our fastest `EXL3 2.9 bpw` preset**.

All measurements were collected on the same heterogeneous 4-GPU + dual-socket CPU server using `tools/bench_ab.py` (greedy `temperature=0.0`, `top_p=1.0`, full page-cache eviction between runs, live RAM/swap watchdog):

- **GPUs (`40 GiB` total VRAM)**: `CUDA0` RTX 3060 12 GB (`sm_86`, PCIe Gen3 x16, `10.8 GB/s`), `CUDA1` RTX 5060 8 GB (`sm_120`, PCIe Gen3 x8, `6.9 GB/s`), `CUDA2` RTX 5060 8 GB (`sm_120`, PCIe Gen3 x8, `6.9 GB/s`), `CUDA3` RTX 3060 12 GB (`sm_86`, PCIe Gen3 x16, `11.0 GB/s`)
- **CPUs**: `2× Intel Xeon E5-2680 v4` (28 physical cores / 56 logical threads, Broadwell AVX-2 + FMA + F16C)
- **Host RAM**: `247 GiB DDR4` across 2 NUMA nodes (`Node 0: 128.6 GB`, `Node 1: 124.9 GB`), `VmSwap = 0 MiB` on every passing run
- **Config**: [`configs/ds4/maya-ds4-1214-ud-q2-k-xl-1m-rampin.json`](../../configs/ds4/maya-ds4-1214-ud-q2-k-xl-1m-rampin.json)
- **Launchers**: [`tools/ds4/restart-ds4-1214-q2kxl-1m-clean.sh`](../../tools/ds4/restart-ds4-1214-q2kxl-1m-clean.sh) · [`tools/ds4/start-ds4-1214-q2kxl-1m-fast.sh`](../../tools/ds4/start-ds4-1214-q2kxl-1m-fast.sh)

---

## Strictly Lossless Features Ported to RAM-Pinned GGUF (`src/ds4/ds4_model.cu`)

1. **Full 4-GPU VRAM Tail Lending (`DS4_EXL3_LEND=3` / `DS4_GGUF_LEND=3` + `DS4_EXL3_LEND_AUTO=1`)**:
   - Reclaims prompt chunk buffers (`own_lend`), staging rings (`ring_lend`), and dynamic buffers (~2.66–2.73 GB per GPU) into decode VRAM slots between chunked prefills.
   - Adjusted the pre-check threshold under `DS4_EXL3_LEND_AUTO=1` so all 4 GPUs (including `8 GB` `CUDA1` and `CUDA2` carrying larger `IQ3_XXS`/`IQ3_S` layers) lend cleanly, doubling total VRAM capacity from **949 slots → 1,864 slots** (`541` static + `1,280` dynamic recent + `43` spare).
   - Restores lent tail slots straight from pinned RAM via `stream_expert()` in **130–387 ms** (zero NVMe reads). Verified **100% bit-exact** via `DS4_CHECK_LEND=1` (`650 lent slot parts, 0 not as before` across 78-, 122-, 8,136-, and 32,305-token prompts).
2. **Two-Tier Dynamic Recent Expert Cache (`DS4_RECENT=32` + `DS4_RECENT_FIT=2`) + Direct/Coalesced RAM↔VRAM Swaps (`DS4_EXL3_DIRECT_SWAPS=1`)**:
   - Enabled `recent_n=32` and `DS4_RECENT_FIT=2` for RAM-pinned GGUF (`--mmap-experts off`), guaranteeing all 40 trunk layers keep 32 dynamic LRU recent slots + 1 spare + 1–21 static slots without starving larger `MXFP4`/`IQ3_S` layers.
   - Added single-op coalesced `cudaMemcpyAsync` in `stream_expert()` and direct zero-copy RAM↔VRAM DMA in `swap_in_mx()` for `NH=1`.
3. **GPU-NUMA-Local Layer Binding (`DS4_PACKED_INTERLEAVE=3`, `DS4_NUMA_GUARD_GB=24`) & Full Cooperative GGUF Streaming (`DS4_EXL3_STREAM=1|2` / `DS4_GGUF_STREAM`)**:
   - Generalized `x3s_init()`, `x3s_take()`, `ahead_layer()`, and peer GPU dispatch (`gg::prepare` + `gg::win_experts`) to support RAM-pinned GGUF experts (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `MXFP4`, etc.).
4. **`NH=2` Asynchronous Next-Layer Copy Engine Prefetch (`x3s_enqueue_h2d()`)**:
   - Key dual-socket architectural breakthrough: unlike compute-bound `EXL3 2.9 bpw` (`~0.38 ms/unit`), GGUF AVX-2 `IQ2`/`IQ3` CPU kernels are **2× faster and memory-bandwidth-bound** (`~0.21 ms/unit`). Running `DS4_COPY_NUMA=1` (`NH=1`) forced all 28 cores onto one socket's DDR4 + QPI link and slowed CPU experts from `0.214 ms/unit` → `0.344 ms/unit`.
   - `x3s_enqueue_h2d()` assembles `NH=2` pinned row halves directly into contiguous VRAM prefetch buffers on `OD.cst` (6 async H2D DMAs), preserving **100% of dual-socket local DDR4 CPU bandwidth** *and* adding **11.6–14.2% free CPU-unit elimination** via next-layer CE prefetch (`READY_ONLY=1`, `100.0% ready`, `0 tail stalls`, `LAZY=1`, zero timeouts).

---

## Apples-to-Apples Comparison vs `EXL3 2.9 bpw` (`tools/bench_ab.py`, Greedy `temp=0`)

| Benchmark (`bench_ab.py`) | `EXL3 2.9 bpw` (best `ds4_3c`) | `UD-Q2_K_XL` Baseline (`M0`) | `UD-Q2_K_XL` Final (`M4`) | `M4` vs `M0` | `M4` vs `EXL3 2.9 bpw` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `warmup` (`38` in / `16` out) | `16.02 tok/s` | `17.23 tok/s` | **`18.57 tok/s`** | **+7.8%** | **+15.9%** |
| `code_256` (`78` in / `256` out) | `20.59 tok/s` (`27.1` pf) | `20.57 tok/s` (`42.4` pf) | **`23.90 tok/s`** (`36.9` pf) | **+16.2%** | **+16.1%** (`+36.2%` pf) |
| `reason_256` (`122` in / `256` out) | `24.95 tok/s` (`42.0` pf) | `21.11 tok/s` (`62.8` pf) | **`26.14 tok/s`** (`59.6` pf) | **+23.8%** | **+4.8%** (`+41.9%` pf) |
| `prefill4k_128` (`8,136` in / `128` out) | `23.30 tok/s` (`426.4` pf) | `21.90 tok/s` (`491.7` pf) | **`25.04 tok/s`** (`455.5` pf) | **+14.3%** | **+7.5%** (`+6.8%` pf) |
| `warm_code_256` (`78` in / `256` out) | — | `20.54 tok/s` | **`24.64 tok/s`** | **+20.0%** | — |
| `prefill16k_64` (`32,305` in / `64` out) | — | `20.87 tok/s` (`1,190.8` pf) | **`25.23 tok/s`** (`1,160.5` pf) | **+20.9%** | — |
| **5-test mean decode** | — | `21.00 tok/s` | **`24.99 tok/s`** | **+19.0%** | — |

---

## Full Milestone Ablation Progression (`M0` → `M7`)

| Milestone | Key Configuration | VRAM Slots | CPU Share / `ms/unit` | `code_256` | `reason_256` | `pf8k` Dec (PF) | `warm_code` | `pf32k` Dec (PF) | Mean5 | `VmSwap` |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M0 Baseline** | `NH=2`, no lend, `recent=0`, `IQ2XXS_FAST=1` | `949` (`0` rc) | `41.4%` (`7.23` ex/call) | `20.57` | `21.11` | `21.90` (`491.7`) | `20.54` | `20.87` (`1190.8`) | `21.00` | `0 MiB` |
| **M1 Lend+Recent** | `NH=2`, `LEND=3` (3/4 GPUs), `RECENT=32`, `CHECK_LEND=1` (`0/650` err) | `1,634` (`1,134` rc) | `26.5%` (`5.38` ex/call) | `21.85` | `24.80` | `23.49` (`317.2`*) | `23.03` | `21.80` (`876.7`*) | `22.99` | `0 MiB` |
| **M2 NH=1 Full Parity** | `NH=1` + `INTERLEAVE=3` + `STREAM=2` + `PREFETCH=2,1,1,2` | `1,864` (`1,280` rc) | `20.1%` (`0.344 ms/u` — QPI/DDR4 bottleneck) | `18.62` | `22.86` | `20.30` (`469.7`) | `19.72` | `18.45` (`1133.4`) | `19.99` | `0 MiB` |
| **M3 NH=2 + 4-GPU Lend** | `NH=2` + all 4 GPUs `LEND=3` + `RECENT=32` + `RECENT_FIT=2` | `1,864` (`1,280` rc) | `20.1–23.2%` (full 2-socket DDR4) | `23.69` | **`26.99`** | **`27.29`** (`484.0`) | `22.85` | `22.77` (`1164.3`) | `24.72` | `0 MiB` |
| **M4 NH=2 + CE Prefetch (Winner)** | **M3 + `NH=2` CE Prefetch `2,1,1,2` (`READY_ONLY=1`, `T2=4`, `LAZY=1`, `SAIL=1`)** | **`1,864` (`1,280` rc)** | **`18.7–20.2%`, `0.214 ms/u`, `12–14%` pf saved** | **`23.90`** | `26.14` | `25.04` (`455.5`) | **`24.64`** | **`25.23`** (`1160.5`) | **`24.99`** | **`0 MiB`** |
| **M5 IQ2v + T2=2** | M4 with `DS4_IQ2XXS_FAST=0`, `PREFETCH_T2=2` | `1,864` | `0.217–0.224 ms/u`, `2.5×` busy-skips | `22.45` | `26.05` | `27.17` (`456.8`) | `23.04` | `22.51` (`1164.3`) | `24.24` | `0 MiB` |
| **M6 NH=2 CE Peer (`CE=2`)** | M4 + `DS4_EXL3_STREAM=2`, `DS4_EXL3_STREAM_CE=2` (`EAGER`) | `1,800` (`-64`) | CUDA driver-lock stall (`EAGER` + `CE!=0`) | aborted | — | — | — | — | — | `0 MiB` |
| **M7 Deeper Fills/PF** | M4 + `DS4_RECENT_FILLS=4`, `PREFETCH=3,2,2,3` | `1,864` | `41.8` fills/tick vs `30.8` (PCIe contention) | `22.04` | `24.62` | `23.69` (`455.6`) | **`25.63`** | `21.61` (`1162.4`) | `23.52` | `0 MiB` |

*\*M1 prefill timings include `DS4_CHECK_LEND=1` (~8–10 s per prompt of full D2H before/after byte-by-byte verification of all 650 lent VRAM slot parts).*

### Verify Round Latency (`DS4_DRAFT_COST`, `ctx < 8K`)

| Window Size | M0 Baseline | M3 (`NH=2` + 4-GPU `LEND=3`) | **M4 (`NH=2` + CE Prefetch)** | Reduction (M0 → M4) |
| --- | ---: | ---: | ---: | ---: |
| 1 row | `65.7 ms` | `57.3 ms` | **`57.9 ms`** | **-11.9%** |
| 2 rows | `88.7 ms` | `74.1 ms` | **`71.6 ms`** | **-19.3%** |
| 3 rows | `121.1 ms` | `112.7 ms` | **`95.6 ms`** | **-21.1%** |
| 4 rows | `154.4 ms` | `122.3 ms` | **`117.9 ms`** | **-23.6%** |
| 5 rows | `175.5 ms` | `140.4 ms` | **`143.3 ms`** | **-18.3%** |
| 6 rows | `204.1 ms` | `170.0 ms` | **`168.4 ms`** | **-17.5%** |

---

## Verification & Attribution

- **Bit-Exactness**: `DS4_CHECK_LEND=1` verified `650 lent slot parts, 0 not as before` across short, 8.1K, and 32.3K chunked prefills.
- **UI Label**: Added `"family": "deepseek", "ds4_quant": "gguf-q2_k_xl"` in `installer` so `tools/maya_quants.py` reports **`DeepSeek V4.1 · UD-Q2_K_XL`**.
- **Memory Safety**: Peak RSS `194.0 GiB`, `MinAvail = 36.9 GiB`, `VmSwap = 0 MiB`, `411–447 MiB` free VRAM per GPU across all 4 GPUs.
- **Credit**: Benchmarks & optimization by Gopi (`@gopinath87607`) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
