# fast-multi-gpu-cpu-maya

Standalone, fast **multi-GPU + CPU** inference engine for **DeepSeek-V4.1-Flash** (formerly `Strata-DeepSeek`) —
built on [Project Maya](https://github.com/mw00/project-maya) and [Strata](https://github.com/Niko1221/Strata),
carrying all of our cooperative multi-GPU + CPU decode streaming, NUMA balancing, AVX-2 EXL3 folding, and
long-context work **merged in one ready-to-build repository** without waiting on upstream PR reviews.

It runs **EXL3** packs (`1.60bpw`, `2.25bpw`, `2.9bpw`, `3.5bpw` …) and **GGUF** packs (`IQ2_XS`, `IQ3_XXS`,
`MXFP4`, K-quants, BF16, Q8_0 …) across **mixed NVIDIA GPUs + dual-socket CPUs** up to the model's full
**1,048,576-token** context, with **DSpark** speculative decoding, **Engram** n-gram tables, vision input,
and an OpenAI-/Anthropic-compatible HTTP server with a live Monitor dashboard.

MIT licensed. Copyright © 2026 Gopi (`gopinath87607`), Peasant Smith / Project Maya, and Niko1221 / Strata —
see [Credits & License](#credits--license).

---

## Verified Speeds (Mixed 4× GPU + 2× CPU Rig)

**Hardware:** 2× RTX 3060 12 GB (PCIe Gen3 x16) + 2× RTX 5060 8 GB (PCIe Gen3 x8), 2× Xeon E5-2680 v4
(28 physical cores / 56 threads, **AVX-2 only**), 247 GiB DDR4 across 2 NUMA nodes, 1M (`1,048,576`) context,
`temperature=1.0`, `top_p=0.95`, `reasoning_effort=max`, DSpark + Engram + vision enabled, `VmSwap: 0 kB`,
`>= 300 MiB` free VRAM per card.

| Model | Config highlights | Code | Prose | 21.2K PF / Decode | Vision | Overall Decode |
| --- | --- | --- | --- | --- | --- | --- |
| **DeepSeek-V4.1-Flash-1214 EXL3 1.60bpw** | `STREAM=2`, `AUTO=1`, `PEER_MAX=2`, `OVH=0.0`, `dspark-conf=0.60`, `DRAFT_VRAM=64`, `AVX2_SHUF=1` | **31.04 tok/s** | **23.48 tok/s** | **897.8 / 26.91 tok/s** | **28.86 tok/s** | **27.50 tok/s** (+11.3% vs baseline `24.71`) |
| **DeepSeek-V4.1-Flash-1214 EXL3 2.9bpw** | `STREAM=2`, `AUTO=1`, `PEER_MAX=1`, `OVH=0.0`, `PACKED_INTERLEAVE=2`, `dspark-conf=0.60`, `AVX2_SHUF=1` | **20.7 tok/s** | **18.49 tok/s** | **700.0 / 17.31 tok/s** | **19.64 tok/s** | **19.58 tok/s** (+8.7% vs `AUTO=0` `18.01`) |
| **DeepSeek-V4.1-Flash-1017 UD-IQ3_XXS** | `DS4_SPLIT=5,5,6,24`, `DS4_TAIL_PREFILL=1`, `DS4_COPY_NUMA=1`, `--mmap-experts off` | — | — | 248K prompt **832.8 tok/s** | — | **17.8 tok/s** (474K–888K ctx: 14.2–15.0 tok/s) |

> `DS4_EXL3_STREAM_AUTO=1` replaced static GB/s guesses with measured per-GPU EMA feedback, cutting peer waits
> **3×** on `1.60bpw` (`0.198–0.334 → 0.080–0.176 ms/job`) and **6–8×** on `2.9bpw` (`0.306–1.074 → 0.046–0.140 ms/job`).
> On `2.9bpw`, `T=4` decode latency dropped **-30%** (`236.0 → 165.0 ms`) and `T=5` dropped **-15%**.

---

## Merged Features & Optimizations (All Included Here)

Every optimization below is **opt-in behind its own env var / flag** and preserves upstream Maya defaults when off:

| Feature | Env / Flag | Upstream PR | Summary |
| --- | --- | --- | --- |
| Cooperative EXL3 decode streaming | `DS4_EXL3_STREAM=1\|2` | [`#1780`](https://github.com/mw00/project-maya/pull/1780) | Idle peer GPUs & owning GPU pull missed EXL3 experts from pinned RAM over PCIe in parallel with the CPU lane (lock-free `PeerPull` ring, `kPeerSlots=4` locally with comma-list per-GPU `PEER_MAX`) |
| Copy-Engine DMA EXL3 streaming | `DS4_EXL3_STREAM_CE=1` | local opt | Async `cudaMemcpyAsync` H2D + event poller (`WaitClock` monotonic timer guard, `CUDA_MODULE_LOADING=EAGER`), freeing SMs on owner & peer pulls |
| Measured-time auto scheduler | `DS4_EXL3_STREAM_AUTO=1` | [`#1780`](https://github.com/mw00/project-maya/pull/1780) | Uses GPU `%globaltimer` `t_beg`/`t_end` EMA feedback per card (`sm_gbps` / `dma_gbps`) to balance owner, peer, and CPU shares automatically |
| Byte-balanced NUMA interleaving | `DS4_PACKED_INTERLEAVE=1\|2` | [`#1780`](https://github.com/mw00/project-maya/pull/1780) | `1`: multi-node `MPOL_INTERLEAVE` across dual-socket PCIe/CPU channels; `2`: strict per-layer `MPOL_BIND` across NUMA nodes |
| AVX-2 `half_span` fold & Broadwell W16 tile | `MAYA_EXL3_AVX2_SHUF=1` | [`#1799`](https://github.com/mw00/project-maya/pull/1799) + local | Bit-exact port-5 fold, `tune=broadwell`, `xp` anti-hoist (-90% stack spills), and `W16`-buffered decode+FMA for `N >= 6` (`-20%` to `-24%` microbench) |
| Cyclic wrap-back layer split | `DS4_SPLIT_CYCLIC=1` | [`#1739`](https://github.com/mw00/project-maya/pull/1739) | Wraps layers cyclically across GPUs with an 8-slot `Src` ring |
| Per-GPU recent lending floor | `DS4_EXL3_LEND_AUTO=1` | [`#1736`](https://github.com/mw00/project-maya/pull/1736) | Auto per-GPU recent floor for skewed prefill-balanced EXL3 splits |
| Strict NUMA `MPOL_BIND` | `DS4_MBIND_BIND=1` | [`#1738`](https://github.com/mw00/project-maya/pull/1738) | Prevents NUMA page-cache spill during expert allocation |
| Mixed EXL3 + dense `mv_any()` split | built-in | [`#1766`](https://github.com/mw00/project-maya/pull/1766) (in v1.2.20) | Splits mixed EXL3 and BF16/GGUF jobs in `mv_any()` |
| Uneven EXL3 TP & TPS support | `DS4_TP_SHARES`, `DS4_TP_MIXED`, `DS4_LANE_ALL_NODES`, `MAYA_DS4_TPS` | branch commits | 128-aligned EXL3 slicing for uneven `shared_experts`, `packed_off[4]`, `TP=4` TPS, `MAYA_DS4_TPS_VRAM_OVERLAP` |
| Growable KV cache | `MAYA_DS4_KV_GROW=1` | port `#1615` | Starts small and grows KV allocation dynamically |
| Decoder tail / prefill lending / RAM residency | `DS4_TAIL_PREFILL=1`, `DS4_ENGRAM_RAM=1`, `DS4_REQUIRE_ALL_RAM=1`, `--reserve-pct`, `--prefill-chunk-max`, `--ram-resident` | upstream + prior syncs | Full 1M prompt lending, two-pass encoder/decoder prefill, Engram caching, Monitor dashboard, OpenAI/Anthropic/Responses API |

### Key `DS4_EXL3_STREAM` Tuning Knobs

| Env | Typical Value (`1.60bpw` / `2.9bpw`) | Purpose |
| --- | --- | --- |
| `DS4_EXL3_STREAM` | `2` / `2` | `1`: owner pull only; `2`: owner + lock-free peer GPU streaming |
| `DS4_EXL3_STREAM_CE` | `1` / `0` | `0`: SM pull (preserves lazy VRAM headroom on tight `2.9bpw`); `1`: async Copy Engine DMA (`CUDA_MODULE_LOADING=EAGER` recommended) |
| `DS4_EXL3_STREAM_AUTO` | `1` / `1` | Dynamically update per-GPU `sm_gbps`/`dma_gbps` via GPU timestamps |
| `DS4_EXL3_STREAM_PEER_MAX` | `2,2,2,2` / `1` | Max experts per peer GPU per layer window (scalar or comma-list, up to `kPeerSlots=4`) |
| `DS4_EXL3_STREAM_OWNER_OVH_MS` | `0.25` / `0.25` | Fixed per-owner dispatch overhead bias in ms |
| `DS4_EXL3_STREAM_PEER_OVH_MS` | `0.10` / `0.10` | Fixed per-peer dispatch overhead bias in ms |
| `DS4_EXL3_STREAM_CPU_MS` | auto / `0.41` | Initial CPU cost hint per expert unit before EMA warms up |
| `DS4_PACKED_INTERLEAVE` | `1` / `1` | `1`: interleave layers across NUMA nodes for PCIe bandwidth; `2`: strict per-layer `MPOL_BIND` |
| `MAYA_EXL3_AVX2_SHUF` | `1` / `1` | Enables bit-exact AVX-2 `half_span` 16-bit fold for odd `K2` |
| `MAYA_DS4_DRAFT_VRAM` | `64` / `32` | Drafter VRAM reserve tuning |
| `thinking_budget` (config) | `0` (default for DeepSeek) | `0` = unlimited thinking (model closes `</think>` itself, matching official DeepSeek) |
| `--dspark-conf` | `0.45` / `0.60` | DSpark speculative confidence threshold |
| `--reserve-mib` | `300` / `450` | Free VRAM margin kept on every card (`>= 300 MiB` free) |

---

## Repository Layout

| Path | Contents |
| --- | --- |
| `src/ds4/` | DeepSeek-V4.1-Flash engine (`ds4_model.cu`, `ds4_exl3_stream.cuh`, GGUF/IQ/EXL3/Engram/vision/TP/lend) |
| `src/kernels/` | CUDA kernels (`exl3.cu`, `glm_fast.cu`, …) and CPU lane (`exl3_cpu.cpp`, AVX-512/AVX-2/ggml-cpu dots) |
| `src/core/`, `src/platform/`, `src/ngram/`, `src/spec/` | Runtime, memory pinning, n-gram reader, suffix drafter & speculation policy |
| `serve/` | HTTP server (OpenAI, Anthropic, Responses API), chat templates, MCP tools, telemetry & web dashboard |
| `tools/ds4/` | Packers (`pack.py`, `pack_gguf.py`, `drafter_pack.py`, `vision_pack.py`), profiler, reference checkers |
| `third_party/ggml/` | Pinned ggml metadata/patches (`CMakeLists.txt` builds static `ggml-cpu`/`ggml-base` from llama.cpp) |
| `docs/` | Work logs, EXL3/CPU lane guides, prompt format & Responses API docs (see [docs/README.md](docs/README.md)) |

---

## Build

Requires CMake >= 3.24, Ninja, CUDA Toolkit (with GCC <= 13 as host compiler when using CUDA 13.x on Ubuntu 25+),
and Python 3.10+.

```bash
# Optional: point MAYA_GGML_DIR at an existing llama.cpp checkout to skip FetchContent
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-13 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
  -DMAYA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="86;120" \
  -DMAYA_GGML_DIR=/path/to/llama.cpp

cmake --build build --target maya-ds4 -j
```

Adjust `CMAKE_CUDA_ARCHITECTURES` for your GPUs (e.g. `86` for RTX 3060, `89` for RTX 40xx, `120` for RTX 50xx).
On POSIX, CMake also creates a `strata-ds4` compatibility symlink next to `build/maya-ds4`.

Python server dependencies:

```bash
pip install -r requirements.txt
```

---

## Run

Copy [strata-ds4.example.json](strata-ds4.example.json) to `strata-ds4.json` and update the binary, pack, and
tokenizer paths, then launch with NUMA interleaving on dual-socket hosts:

```bash
exec /usr/bin/numactl --interleave=0,1 \
  python3 -m serve.server --engine maya --config strata-ds4.json --port 8080 --open
```

Or use the helper script:

```bash
./run.sh                    # uses strata-ds4.json on port 8080
./run.sh my-1.60bpw.json    # custom config
PORT=9000 ./run.sh          # custom port
```

> **Note:** On `2.9bpw` (~198 GB trunk + Engram), keep ~240+ GiB RAM free (avoid heavy VMs running alongside it)
> so the engine holds `VmSwap: 0 kB`.

---

## Next High-Impact Speedup Roadmap

1. **Replace SM `uint4` single-element copy loops in `ds4_exl3_stream.cuh` with unrolled streaming loads or CE DMA (`cudaMemcpyAsync`).**
   Live `2.9bpw` telemetry shows `CUDA0`/`CUDA3` (PCIe Gen3 x16, ~12 GB/s theoretical) achieving only `4.80`/`3.73 GB/s`
   and `CUDA1`/`CUDA2` (x8, ~6.2 GB/s) achieving `3.93`/`3.17 GB/s` because `fetch_win_kernel` and
   `peer_pull_ring_kernel` run a 1×-unrolled `d4[j] = s4[j]` loop over mapped host memory.
2. **Keep DSpark drafter experts in VRAM (`DS4_DRAFT_VRAM`).** Live `2.9bpw` logs show `13,090 / 71,280` (18.4%)
   drafter expert picks falling onto the CPU lane before verification even starts.
3. **Lossless layer compression prototype.** Measure entropy / `zstd` / `lz4` compression ratios on `1.60bpw` and
   `2.9bpw` expert blobs to store more experts in VRAM and cut PCIe bytes transferred per miss.
4. **Upstream `v1.2.21` cherry-picks** (`c3ca271b` cache `DS4_IQ_AVX2` once, `1e5b51f9` multi-indexer key rows,
   `cbf1f90f` per-layer `ExpertStore` size classes / `DS4_STORE_PIN`).

---

## Credits & License

MIT License — see [LICENSE](LICENSE).
Built on [Project Maya](https://github.com/mw00/project-maya) (Peasant Smith and contributors) and
[Strata](https://github.com/Niko1221/Strata) (Niko1221 and contributors).
EXL3 CPU vector kernels follow [exllamav3](https://github.com/turboderp-org/exllamav3) (MIT, turboderp).
GGUF/IQ/MMQ support builds on [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT).
