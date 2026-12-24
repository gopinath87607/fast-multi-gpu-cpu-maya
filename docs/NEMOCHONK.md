# Mistral 5 NemoChonk (`strata-nemochonk`)

> **Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607))** — [`gopinath87607/fast-multi-gpu-cpu-maya`](https://github.com/gopinath87607/fast-multi-gpu-cpu-maya). All NemoChonk optimization/benchmark results are credited to Gopi (`@gopinath87607`).

![Arch](https://img.shields.io/badge/Arch-Mistral_5_NemoChonk-F97316?style=for-the-badge)
![Context](https://img.shields.io/badge/Context-1M_(1%2C048%2C576)-7C3AED?style=for-the-badge)
![300K Prefill](https://img.shields.io/badge/300K_Prefill-3%2C342.49_tok%2Fs-059669?style=for-the-badge)
![Decode](https://img.shields.io/badge/Decode_(300K--310K)-43.76_tok%2Fs-2563EB?style=for-the-badge)
![NUMA](https://img.shields.io/badge/NUMA-22.31_%2B_22.31_GiB-0891B2?style=for-the-badge)
![Tests](https://img.shields.io/badge/nc__unit__test-PASS-16A34A?style=for-the-badge)

Native Strata multi-SM CUDA + cross-ISA CPU inference engine for the Mistral 5 NemoChonk architecture, loading both Hugging Face sharded safetensors (`params.json`, `tekken.json`, `consolidated-*.safetensors`) and multi-shard native GGUF (`Q4_K`, `Q6_K`, `Q5_K`, `Q3_K`, `Q8_0`, `MXFP4`, `F16`, `BF16`, `F32`, plus TernaryNet `mistral-large5` `U27_1` / `T3_2` / `U9_2` with Prism Hadamard-folded weights) directly with zero external runtime dependencies.

Supports both preview scales natively from `params.json` or GGUF metadata:
- **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (95.2B total, 6.7B active, 63.33 GB native BF16 + MXFP4 safetensors, or 55.00 GiB `Q4_K_M` GGUF)
- **`mistralai/NemoChonk-Flash-422B-A24B-Preview`** (422B total, 24B active, including mixed-precision FP8-block32 + MXFP4 + Strata `S4_K`/`S3_K`/`S2_K` checkpoints)

Author: Ruben Torney

Full `512 -> 256K` RTX 3090 (`PL 280W`) benchmark report: [2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md](benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md).

---

## Multi-GPU, Multi-SM CUDA & Cross-CPU Compatibility Matrix

`strata-nemochonk` builds a unified 6-SM release fatbin matching Strata's conventions with **0 bytes stack, 0 bytes local memory, and 0 register spills across all 137 kernels x 6 architectures (822 device functions)**:

| GPU Family | SM Arch | Tensor Core Path | CUDA Toolkit | Status |
|---|---|---|---|---|
| RTX 2060 / 2070 / 2080 / 2080 Ti / T4 (Turing) | `sm_75` | Auto FP16-TC (`CUDA_R_16F` + FP32 acc) + bit-exact BF16 ALU | 11.8, 12.x, 13.x | Verified fatbin (0 spills) |
| A100 / A30 (Ampere DC) | `sm_80` | Native BF16-TC (`CUDA_R_16BF` + FP32 acc) | 11.8, 12.x, 13.x | Verified fatbin (0 spills) |
| RTX 3060 / 3080 / 3090 / A6000 (Ampere) | `sm_86` | Native BF16-TC (`CUDA_R_16BF` + FP32 acc) | 11.8, 12.x, 13.x | Silicon verified (1x & 2x RTX 3090, PL 280W) |
| RTX 4060 Ti / 4070 / 4080 / 4090 / L4 / L40S (Ada) | `sm_89` | Native BF16-TC (`CUDA_R_16BF` + FP32 acc) | 11.8, 12.x, 13.x | Silicon verified (RTX 5080 + 4060 Ti peer) |
| H100 / H200 (Hopper) | `sm_90` | Native BF16-TC (`CUDA_R_16BF` + FP32 acc) | 12.x, 13.x | Verified fatbin (0 spills) |
| RTX 5070 / 5080 / 5090 / RTX PRO 6000 (Blackwell) | `sm_120` | Native BF16-TC (`CUDA_R_16BF` + FP32 acc) | 12.8+, 13.x | Silicon verified (RTX 5080, 0 spills) |

Additional platform and topology compatibility:
- **CUDA 11.8 / 12.x / 13.x auto-selection**: standalone CMake auto-selects `75;80;86;89;90;120` on CUDA >= 12.8, `75;80;86;89;90` on CUDA 12.0-12.7, and `75;80;86;89` on CUDA 11.8 unless overridden via `-DCMAKE_CUDA_ARCHITECTURES` or `CUDAARCHS`.
- **Windows / MSVC**: links `CUDA_RUNTIME_LIBRARY Shared` (matching Strata `#585`), links `ws2_32` for the built-in HTTP+SSE server, applies `/arch:AVX2` per-TU with MSVC FMA guard (`defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))`), and invokes `strata_utf8_manifest`.
- **Three Multi-GPU Topologies**:
  - **1 GPU (`--gpus 1`)**: full trunk + KV + hot LRU VRAM experts on GPU 0, cold experts on multi-threaded CPU AVX2/NEON.
  - **Symmetric Pipeline (`--gpus 2`)**: block-split pipeline across GPUs (`20/20` Base or `21/19` MTP) with 100% dynamic LRU VRAM experts across both GPUs and 50/50 split KV cache for 256K+ context.
  - **Asymmetric 3-Way Parallel Peer-Direct (`--gpus 1 --peer-device 1 --peer-direct 1`)**: all dense layers, KV cache, and dynamic LRU experts on Primary GPU 0; a static second VRAM expert tier on Peer GPU 1 joined via hardware mapped-flag signaling (`nc_peer_copy_and_signal` + `nc_wait_flag_ge`, zero per-layer `cudaStreamSynchronize`); cold experts overlapped on CPU AVX2. Cuts Host RAM expert usage by ~45% (`29.90 GiB` vs `51.89 GiB` on `Q4_K_M`).
- **Cross-CPU cold-expert ISA**: baseline-ISA coordinator (`nc_cpu_mxfp4.cpp`) with zero-SIGILL runtime CPUID dispatch to isolated `nc_cpu_mxfp4_avx2.cpp` (`AVX2+FMA+F16C`, zero static initializers), native **ARM64 NEON**, and portable scalar fallback.

---

## Architecture Coverage

| Component | Nano-95B | Flash-422B | Native Strata Implementation |
|---|---:|---:|---|
| Hybrid Layer Pattern | 72 sublayers (40 fused blocks: 32 GDP, 8 DSA, 28 MoE, 4 Dense) | 92 sublayers (52 fused blocks) | Parsed dynamically from `params.json` or GGUF `nemochonk.*` metadata |
| Wide Residual | 3 streams, `max_forget=0.1` | 3 streams, `max_forget=0.1` | Single-pass `float4` register-cached read+RMSNorm (with fused Q8_1 epilogue) & vectorized `float4` discounted write |
| Gated Delta Product (GDP) | 24 heads, `dk=128`, `dv=64`, `conv_k=4`, `num_householder=3` | 40 heads, `dk=128`, `dv=64`, `decay_lower_bound=-20.0` | Fused 6-in-1 stacked input projection, 3-in-1 fused `conv1d+SiLU` QKV, high-occupancy `128x8` Householder-3 recurrence, `RMSNormGated(norm_before_gate=False)`, on-device 4-slot MTP rollback history |
| DeepSeek Sparse Attention (DSA) | 16 Q / 1 KV (MQA, NoPE, `d=256`), 4 indexer heads, top-2048 | 32 Q / 1 KV (MQA, NoPE, `d=256`), 8 indexer heads, top-2048 | Fused 5-in-1 stacked input projection, 128-bit vectorized Lightning Indexer, 256-thread parallel 11-bit radix top-2048 (supports 256K+ context cleanly), 16-warp Shared-KV MQA decode + Split-KV prefill |
| Latent Shortcut MoE | 512 experts, top-10, `latent=768`, `inter=4096`, `scale=3.16`, bias in `score` space | 512 experts, top-10, `latent=1536`, `inter=7168`, bias in `logit` space | 256-thread parallel `NORMALIZED_SIGMOID` top-10 router, exact `ClampedReLU2(16.0)`, 0B-smem `uint4` MXFP4 and 8-warp smem-grouped DP4A K-quant (`Q4_K`/`Q6_K`/`Q5_K`/`Q3_K`/`Q8_0`) GPU kernels, async pinned-ring `copy_stream` LRU (6 experts/prefill chunk), zero-syscall persistent CPU overlap pool |
| Dense Linear Precision | Native BF16 or quantized GGUF (`Q4_K`/`Q6_K`/`Q5_K`/`Q3_K`/`Q8_0`/`F16`) kept quantized in VRAM | Native BF16 or FP8-E4M3 block-32 UE8M0 | Unified `NcLinearWeight`: `M<=6` DP4A / `uint4` decode GEMV + Tensor Core prefill GEMM |
| MTP & Lossless Speculative Decoding | Depth 1..5 (`--spec auto\|suffix\|mtp\|none`, `--spec-max 1..5`) | Depth 1..5 | Unified greedy + **100%-lossless Leviathan stochastic verification** (`temp >= 0`, including `1.0`) combining zero-VRAM `SuffixDrafter` + `DraftPolicy` AND native `--mtp` (`--mtp-dir` for GGUF), with `M <= 6` zero-scratch FP8/MXFP4/K-quant verification |
| Native Multimodal Vision | 30 ViT layers (`dim=2048, inter=6144, heads=16, patch=14, merge=2, max=1540`) | Supported dynamically from config | Host-RAM streaming ViT (~3.1 GiB RAM, **0 persistent VRAM** via temporary borrow), `stb_image` + Keys bicubic (`a=-0.75`), 2D interleaved axial RoPE + tiled FlashAttention + 2x2 PatchMerger + `gelu_tanh` adapter (`--image` CLI & OpenAI `image_url`/Anthropic `image`), image content-hash KV tagging & LRU cache |
| Tokenizer & Serving | Tekken v15 (262,144 vocab) | Tekken v15 (262,144 vocab) | Native `tekken.json` AND embedded GGUF metadata tokenizer; Strata `--serve` line protocol (`terminal/serve/nemochonk_kind.py`) + built-in OpenAI HTTP+SSE `--port` server with live LCP + host GDP KV prefix reuse & `NcAssistantTokenCache` |

---

## Build

Standalone build (auto-selects multi-SM architectures for CUDA 11.8 / 12.x / 13.x):

```sh
cmake -S src/nemochonk -B build-nemochonk -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-nemochonk -j
./build-nemochonk/nc_unit_test
```

Explicit 6-SM fatbin with `ptxas` register/spill verification:

```sh
cmake -S src/nemochonk -B build-nemochonk -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;90;120" -DNEMOCHONK_PTXAS_VERBOSE=ON
cmake --build build-nemochonk -j
```

Or integrated into the main Strata engine build (`-DMAYA_BUILD_NEMOCHONK=ON`).

---

## Quick Usage

### 1. Native GGUF (`Q4_K_M`, 55 GiB) with 2x RTX 3090 Peer-Direct or Pipeline

```sh
# 2x GPU Asymmetric Peer-Direct (lowest Host RAM: 29.9 GiB, fastest prefill up to 1,097 tok/s)
./build-nemochonk/strata-nemochonk \
  --model /path/to/NemoChonk-Nano-95B-Uncensored-Q4_K_M \
  --gpus 1 --peer-device 1 --peer-direct 1 --ctx 262272 --promote 3 \
  --chat "Explain Gated Delta Product recurrence in three bullets." --gen 256

# 2x GPU Symmetric Pipeline + external lossless MTP (d=2, up to 130-145 tok/s sustained)
./build-nemochonk/strata-nemochonk \
  --model /path/to/NemoChonk-Nano-95B-Uncensored-Q4_K_M \
  --mtp-dir /path/to/NemoChonk-Nano-95B-A7B-Preview --mtp-depth 2 \
  --gpus 2 --ctx 16384 --promote 3 \
  --chat "Write a Python LRU cache." --gen 512
```

### 2. Built-In OpenAI HTTP+SSE Server & Strata Web UI

`strata-nemochonk --port` serves `/v1/chat/completions` (streaming SSE with `[THINK]...[/THINK]` parsed into `reasoning_content` + `content`, UTF-8 boundary buffering, `usage`, and `timings`), `/v1/models`, `/props`, and `/health` with zero third-party dependencies:

```sh
./build-nemochonk/strata-nemochonk \
  --model /path/to/NemoChonk-Nano-95B-Uncensored-Q4_K_M \
  --mtp-dir /path/to/NemoChonk-Nano-95B-A7B-Preview --mtp-depth 2 \
  --gpus 1 --peer-device 1 --peer-direct 1 --ctx 32768 --promote 3 \
  --port 8081 --host 127.0.0.1 --served-model-name nemochonk-nano-95b-q4km
```

In **Strata Web UI**, add an OpenAI-compatible connection pointing to `http://127.0.0.1:8081/v1` (or launch via Strata TUI / `strata serve`, which speaks the native `--serve` stdin/stdout protocol wired in `terminal/serve/nemochonk_kind.py`).

---

## Verification & Quality Gates

- **Unit tests (`nc_unit_test`)**: ALL PASS across MXFP4, GDP Householder-3, DSA 256K parallel radix top-2048 (`bad=0` over 65,536 scores), FP8-E4M3 block-32 (`M=1/5/6/8` including `scratch=nullptr` zero-scratch `M=5/6`, `cos=1.0000000`), Strata `S4_K`/`S3_K`/`S2_K` CUDA DP4A (`cos=1.0000000`), all 5 GGUF K-quant formats (`Q4_K`/`Q6_K`/`Q5_K`/`Q3_K`/`Q8_0`, `cos=0.999983-1.000000`), fused Q8_1 epilogues (`0` byte diff), MQA-16 Shared-KV (`cos=0.9999987`), Peer Direct Signal (`GPU1 -> GPU0`, `cos=0.9999999`), GPU sparse 262k candidate sampler (`0.00e+00` prob diff + overflow detection), 100%-lossless Leviathan verify (`TV<=0.00592` over 40k draws for Suffix & stochastic MTP), `SuffixDrafter + DraftPolicy`, and Keys bicubic vision preprocessing + bit-63 KV image hashes.
- **TUI & serve unit tests**: `PYTHONPATH=terminal python3 -m unittest tests.test_setup_nemochonk -v` -> 7/7 PASS.
- **FP32 NumPy parity**: `block_00..04` real-weight taps verified at `cos = 0.9999943 - 0.9999951`.
- **Bit-exact greedy parity**: `diff -u` verified **0 diff** between `1x GPU` vs `2x GPU Peer-Direct` (64 tokens), `BF16 Base` vs `BF16 MTP` (80 tokens), and `Q4_K_M Base` vs `Q4_K_M + --mtp-dir` (64 tokens).
- **Long-context DSA verification (> 2,048 tokens)**: exact needle recall at `7,073` prompt tokens (`STRATA-NEMOCHONK-7391-ALPHA`, `722.24 tok/s` pp, `91.35 tok/s` tg).
- **Strata CI gates**: `check_no_ggml.py` (sources + binaries), `check_no_mmq.py` (822 device functions), `check_isa_guard.py` (0 wide-ISA violations), `check_links.py`, and 0 register spills across `sm_75;80;86;89;90;120`.

---

## Benchmarks Summary (2x RTX 3090, PL 280W)

All measurements on 2x NVIDIA GeForce RTX 3090 (`sm_86`, **enforced power limit `PL 280W` per GPU**), AMD Ryzen Threadripper PRO 3945WX (22 AVX2 threads), 125 GiB DDR4, CUDA 13.2.86, driver `595.112.07`. Full context tables (`512 -> 262,144`) and commands are in [docs/benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md](benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md).

### `Q4_K_M` GGUF (`AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF`, `--ctx 262272`)

| Configuration (2x RTX 3090, PL 280W) | Host RAM | pp 2K | pp 16K | pp 64K | pp 256K | tg 2K | tg 64K | tg 256K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Peer-Direct Base (`--gpus 1 --peer-device 1 --peer-direct 1`) | 29.90 GiB | 1,008.1 | **1,097.3** | 977.9 | **661.8** | 95.38 | 93.24 | 89.54 |
| Peer-Direct MTP `d=2` (`--mtp-dir`) | 31.55 GiB | 863.6 | 953.9 | 873.9 | 609.3 | 111.22 | 102.70 | 69.80 |
| Pipeline Base (`--gpus 2`) | 51.89 GiB | 921.3 | 885.8 | 807.1 | 585.7 | 104.59 | 98.38 | **94.70** |
| Pipeline MTP `d=2` (`--gpus 2 --mtp-dir`) | 53.48 GiB | 823.7 | 799.9 | 737.1 | 551.4 | **130.84** | 100.02 | 73.35 |

Peak short/long-form highlights (`PL 280W`):
- `Q4_K_M` Pipeline MTP `d=2` (`--ctx 16384`, 10,831 tokens real code): **`144.97 tok/s` sustained** (`98.7%` VRAM hit, `81.4%` MTP accept).
- `Q4_K_M` Peer-Direct MTP `d=2` (`--ctx 8192`, 4K prompt): **`133.13 tok/s`** (`980.62 tok/s` pp, `96.3%` VRAM hit).
- Official `BF16 + MXFP4` Peer-Direct MTP `d=2` (`--ctx 16384`, 11,600 tokens real code, `24.28 GiB` Host RAM): **`109.32 tok/s` sustained** (`98.0%` VRAM hit, `82.2%` MTP accept).

---

## Mixed 4x GPU + Dual-Xeon `1M` (`1,048,576`) Tuning, NUMA & Web UI Notes

Verified on `2× RTX 5060 8 GB (PCIe Gen3 x8) + 2× RTX 3060 12 GB (PCIe Gen3 x16)` + Dual Xeon E5-2680 v4 (`28` physical / `56` logical cores across NUMA nodes `0` and `1`, CUDA `13.x`):

### Architecture & Speed Optimizations
- **Zero-Wait Decode Graphs, Aged-LFU Pinned-DMA Promo & Project-Maya `v1.2.24` Speedups (`nc_engine.cu`, `nc_cpu_mxfp4*.cpp`, `nc_kernels.cu`)**:
  - **`T=1` CUDA Graphs (`STRATA_NC_GRAPHS=1`)**: Captures per-block sub-graphs (`graph_router_t1`, `graph_gdp_shared_t1`, `graph_dense_t1`, `graph_moe_up_t1`) across all 40 blocks, trimming host kernel-launch overhead between CPU/GPU waits.
  - **Pinned Direct-DMA + Aged-LFU + `T<32` Rate Limit**: Skips the 4.8 MB `memcpy` staging ring whenever `host_arena.cuda_pinned` is active, applies periodic `>>= 1` Aged-LFU decay (`token_tick >> 8`), and caps decode/verify promotions (`STRATA_NC_PROMO_BUDGET`, default `2/step` for `T < 32`) so PCIe Gen3 x8 links never choke `ev_router` / `bridge` traffic (raising Base `--promote 4` from `33.47` -> `47.19 tok/s`).
  - **Disjoint Static AVX2 + SIMD `clamped_relu2` + Zero-Spin**: Separated `async_cv_` / `idle_cv_` removes thundering-herd futex wakes on `start_groups_async`; `cur_direct_t1_` statically partitions `W1` and assigns disjoint output rows per thread on `W2` (`0` atomics, `0` `tls_out_` reduction); `nc_clamped_relu2_vec_avx2_impl` vectorizes `clamped_relu2` with bit-exact BF16 rounding (`max_rel=0.00e+00`); and `STRATA_NC_CPU_SPIN_US=800` drops idle `%CPU` to **`0.0%`**.
  - **`.nc_eprof` Hot-Expert Preloading (`--eprof 1`, Project-Maya `NCEPROF1` format)**: Automatically saves and reloads per-layer `NCEPROF1` hit counts (`80% recent / 20% historical` blend atomic write), preloading the hottest ~59% experts straight into VRAM from token #1 (`92.0%` hit -> **`49.86 tok/s`** Base `--promote 4`, `139.89 tok/s` `pp256`, **`55.13 tok/s`** Spec code chat).
  - **Lookup-16 TensorCore Verify & `Flash-422B` Readiness**: Templated `k_bf16_gemv_vec<8/16>` + `k_fp8_block32_gemv_vec<8/16>` support zero-scratch verification up to `--lookup-max-t 16` (`min_cos=1.0000000`), `--head-fp8 -1|0|1` cuts RTX 3060 LM-head time `4.80 -> 2.50 ms`, `k_mqa_attn_mqa16_fp8_tc` passes `compute-sanitizer --tool racecheck` with `0` hazards after adding `__syncwarp()`, and `nc_safetensors.hpp` + `nc_kernels.cu` handle `NemoChonk-Flash-422B` (`52` blocks, 12 `FfnKind::NONE` blocks, `idx_heads=8`, `ml5_mxfp4_pruned_v1` widths, `POSIX_FADV_DONTNEED` streaming load).
  - **Fused Wide-Residual Kernels (Mistral vLLM `wide_reads`-inspired)**: `nc_wide_read2_rmsnorm` fuses mixer + MoE-shortcut reads of the 3 FP32 streams into one pass (36 MoE blocks); `nc_wide_write_read_rmsnorm` fuses a wide write with the following FFN RMSNorm read (40 Dense/MoE blocks). Both are bit-exact vs separate calls (`nc_unit_test`), 0 spills, and used in T=1 CUDA graph, prefill, batch and mixed paths. Cost-aware splitter now uses last-GPU-specific workspace estimates so tight 8/12 GB last GPUs do not fall back to full prefill workspace and lose all expert slots.
- **Lend & Borrow 4-phase Union Workspace (`nc_borrow.hpp`)**: Aliases non-overlapping Phase 1 (GDP), Phase 2 (DSA + Indexer), Phase 3 (Dense), and Phase 4 (MoE) scratch into a single union arena (`~0.97–1.00 GiB/GPU` borrowed from slot-major MoE tail only during multi-token prefill), restoring hot tail experts sorted descending by `expert_hits` (`borrow_end_all()`) and holding **`8,451/14,336` (`58.9%`)** experts resident in VRAM for decode at `1M` context (`--ctx 1048576`).
- **TensorCore MXFP4 + BF16-TC DSA Indexer (`nc_kernels.cu`)**: `M_tile=64` WMMA MXFP4 prefill (`cos=1.0000000`), `M_Q=32` BF16 WMMA Lightning Indexer + batched 8-bit radix Top-2048 (`k_dsa_hist8_batch`, zero spills), 128-thread parallel softmax in `k_mqa_attn_mqa16_fp8_tc`, and `N>=2048` 4-row FP8 decode GEMV (`k_fp8_block32_gemv_m1_4r`).
- **Heterogeneous 4-GPU Auto-Balancer (`{10, 9, 10, 11}`)**: Balances 40 blocks cleanly across mixed 8 GB + 12 GB cards (accounting for DSA KV cache + `output.weight` on GPU 3 and synchronizing `ev_mixer_done` before `copy_stream` prefill expert staging).
- **Per-NUMA-Node RAM Split & Zero-Spin CPU Pools (`nc_engine.cu`, `nc_cpu_mxfp4.cpp`)**: Binds each MoE layer's `HostArena` (`MPOL_BIND` with 85% node-avail headroom guard) and per-GPU `cudaMallocHost` staging buffers (`ScopedNumaBind`) to each GPU's local PCIe NUMA node (`CUDA 0, 2 -> node 0`; `CUDA 1, 3 -> node 1`), paired with core-pinned `CpuMxfp4Pool` per-socket pools (`node0=22.31 GiB/13t`, `node1=22.31 GiB/13t`, reserving Core 0 (`CPU 0,28` & `CPU 14,42`) for CUDA dispatch + HTTP, and parking HT sibling workers when `STRATA_NC_CPU_HT=0` (checked-in Nano config; unset wakes them for `T<=3` small-batch decode)). Removing the 8M-iteration spin + `sched_yield()` burn dropped host CPU usage from `95.7% usr + 4.3% sys` (`0%` idle) to **`0.13%` usr (`99.80%` idle)** idle and **`4.3%–8.4%` usr (`91.3%–95.5%` idle)** during live multi-GPU decode (`VmSwap: 0 kB`).
- **GPU Sparse Logit Extraction & 100%-Lossless Speculative Decoding (`nc_kernels.cu`, `nc_sampler.hpp`, `nc_spec.hpp`)**: `nc_extract_candidates_f32` extracts exact `min_p` candidates on GPU (`0.00e+00` prob diff across 262k vocab, zero 1 MB D2H copy). `NcSpecSession` unifies zero-VRAM `SuffixDrafter`+`DraftPolicy` (`--spec auto|suffix`, `~62 MB/GPU`) and optional `--mtp 1` (`+0.72 GiB` on GPU 3 at `1M` ctx with `M <= 6` zero-scratch `k_fp8_block32_gemv_vec` and `borrow_deq`), performing exact greedy (`0` diff) and Leviathan rejection sampling across all temperatures (`temp=1.0`, `top_p=1.0`, `min_p=0.005`): **`46.50 tok/s` (`93.6%` accept)** greedy and **`49.17 tok/s` (`59.29 tok/s` peak, `68.9%` accept)** at `temp=1.0` with `--mtp 0 --spec auto`; **`40.76 tok/s` (`80.0%` accept, `2.60 tok/step`)** vs `35.56 tok/s` baseline on cold 80-token warmup with `--mtp 1 --spec auto` at `1M` ctx.
- **Native Multimodal Vision & Prefix KV Cache (`nc_vision.cu`, `nc_http_server.hpp`, `nc_tekken.hpp`)**: Streams the 30-layer BF16 ViT (`3.1 GiB` host RAM, **0 persistent VRAM** via temporary borrow) with OpenCV Keys bicubic resize, 2D interleaved RoPE, and 2x2 PatchMerger (`--image` CLI and OpenAI `image_url`/`input_image`/Anthropic `image`). Multi-turn KV prefix reuse (`prepare_kv_prefix` live LCP + `~26.6 MB` host GDP checkpoints + `NcAssistantTokenCache` + bit-63 image hash tags + `dsa_resident_hashes`) reports `cached_tokens`, `cache_n`, `prompt_reused`, and `reused`, verified across continuation (`439/476` & `247/256` multimodal tokens reused) and branch-restore turns (`439/453` restored).
- **Unlimited Max Thinking, MTP & Built-In Monitor**: `nc_main.cpp`, `nc_http_server.hpp`, `nc_tekken.hpp`, `serve/web/state.js`, and `serve/web/settings.js` default to `--reasoning max`, `temperature=1.0`, `top_p=1.0`, `min_p=0.005`, `--spec auto`, `--vision 1`, and `default_max_tokens=0` (unlimited thinking/output up to context), with live NVML + `borrow` + stabilized `tok/s` + per-slot concurrent MTP telemetry (`draft_tok_s`, `draft_ms`, `verify_ms`, `spec_avg_len`) on `/health` and `/metrics`. The checked-in `nemochonk-nano-1m.json` config runs **full native BF16 precision** (`--kv-fp8 0 --dense-fp8 0 --head-fp8 0`, `STRATA_NC_CPU_MXFP4_Q8=0` exact FP32 CPU dots) with rebalanced `--splits 9,12,13,6` on `gpu=[2,3,0,1]` (`2/2/3/1` DSA BF16 KV so 8 GB RTX 5060 GPU 1 fits 1 DSA KV + `1.50 GiB` BF16 LM head + DFlash2 + `209/512` MoE slots + `0.98 GiB` borrow; `5,147/14,336` = `35.9%` 8-slot VRAM experts), DFlash2 `d=2` (`--mtp 0`, lossless against exact BF16 target logits, amortizing the `6.56 GiB` BF16 dense+head verify read across `~2.2–2.5` accepted tokens/step), `--vram-reserve-gb 0.25`, `STRATA_NC_SCHED=mix`, `STRATA_NC_MIX_T=4096` (mix clamp raised to 4096), `STRATA_NC_CPU_HT=0`, `STRATA_NC_CPU_SPIN_US=0`, `STRATA_NC_BATCH_DF2=1`, `STRATA_NC_BATCH_DF2_DEPTH=1`, `STRATA_NC_DF2_TAP_MODE=next_read_rms`, and MTP-aware cost splitting (`STRATA_NC_SPLIT_MODE=cost`). Vision weights load lazily on the first image request (`STRATA_NC_VISION_LAZY=0` forces eager startup loading), saving ~4.6 GiB host RSS for text-only serving. Native MTP (`--mtp 1 --mtp-depth 2`, `STRATA_NC_BATCH_MTP=1`) was validated as an alternative: faster single-stream decode (~53–57 tok/s), but +1.60 GiB host RAM experts, a full-vocab 408 MiB draft head, and mixed-batch MTP history invalidation (`mtp_pos=-1`, spec disabled after mixed prefills); see [NEMOCHONK-PROGRESS.md](NEMOCHONK-PROGRESS.md). For memory-constrained hosts, `nemochonk-nano-1m-lowram.json` (`--promote 0`) drops idle RSS to ~29.5 GiB at ~3–10% lower decode speed / higher cached-decode CPU; switching `--kv-fp8 1 --dense-fp8 1 --head-fp8 -1 --dflash2-depth 1 --splits 9,11,11,9` and `STRATA_NC_CPU_MXFP4_Q8=1` restores the faster FP8 preset (`~62–65+ tok/s`).

### Prefill, Concurrency, MTP & Resource Validation (Dec 2026)

Chart: [`nemochonk-progress.svg`](nemochonk-progress.svg) · full tables/rejected experiments: [`NEMOCHONK-PROGRESS.md`](NEMOCHONK-PROGRESS.md).

- **Architecture-aware placement**: model is 40 fused blocks (32 GDP, 8 DSA, 28 MoE, 4 Dense) from a 72-sublayer `hybrid_layer_pattern`; DSA blocks are at 3,7,12,17,22,27,32,36 (all with full indexers), dense at 0,1,38,39, with 8 mixer-only NONE blocks. Split `9,11,11,9` gives every GPU exactly 2 DSA KV caches (`kv=1.27 GiB` @1M FP8) and MoE counts 5/9/9/5 across the two 5060s/3060s. Full map in [NEMOCHONK-PROGRESS.md](NEMOCHONK-PROGRESS.md).
- **DFlash2 tap research**: for wide-residual blocks, `next_read_rms` (unit-RMS post-block read) raised greedy acceptance from **53.7% → 60.0%**, warm 512 decode **50.7 → 53.8–54.5 tok/s**, cold 512 **47.6 → 51.5 tok/s**, with lower CPU. `readout`/`readout_norm`/`next_read_norm`/`next_read` were all ≤53.7%; `STRATA_NC_DF2_TAP_MODE=next_read_rms` is now configured. Depth 2/3, cb-BF16, 32K shortlist and L4=8192 were tested and rejected/kept at prior values.
- **Scheduler / mixed concurrency**: `MIX_T` clamp raised from 1024 to 4096 so a 1.6–2.3K prefill runs in one mixed forward with cached decode instead of multiple slow slabs. Mixed2 wall (cached 1,143 + fresh 1,634 tok) `5.125 -> 4.052 s` (**−20.9%**), cached decode `12.85 -> 15.77 tok/s` (+23%), fresh prefill `568 -> 817.5 tok/s` (+44%); mixed3 wall `6.363 -> 4.915 s` (**−22.8%**), cached decode `~10.2 -> ~13.0 tok/s` (+27%), fresh prefill `656 -> 983.5 tok/s` (+50%). Versus the earlier mix-1024 config, walls drop another 17–20%.
- **Pipeline split / d=1 / reserve**: `--splits 9,11,11,9` balances short-prompt/MoE pipeline (no 12-block stage) while keeping long prefill fast: 10K prefill `1,792 tok/s` (+3.8% vs baseline burst), 100K `32.45 s` / `3,268 tok/s` (−4.8%). DFlash2 `d=1` with batch depth 1 beats `d=2/3` on this workload (3-slot warm decode ~28.3 tok/s/slot, spec 50–75%). `--vram-reserve-gb 0.25` holds `7,948/14,336` VRAM experts (55.4%).
- **Low CPU**: `CPU_HT=0` + `CPU_SPIN_US=0` park HT siblings and remove worker spin: warm512 engine CPU `5.00 -> 2.59 cores`, warm1024 `5.79 -> 4.66`, mix2 `5.26 -> 4.24`, mix2warm `5.52 -> 3.72`, mix3 `5.15 -> 4.53`; warm512 decode `53.8–54.5 tok/s`. 8-slot cached decode: **129.0 tok/s aggregate** using **2.05 engine CPU cores** (all 8 slots cached, no KV swap).
- **Resources**: lazy vision cuts fresh text-only startup RSS from 54.4 → **49.4 GiB** and load from ~31.8 → ~28.3 s (first image lazy-loads ~4.6 GiB in ~4 s; tested PNG request). Idle after workload: 0.4% system busy, ~1% of one engine core, 0% GPU, **51.1 GiB RSS**, 0 swap, 37.6 GiB VRAM used. `--promote 0` low-RAM config (`nemochonk-nano-1m-lowram.json`): Host RAM experts `44.62 -> 23.75 GiB`, idle RSS **29.5 GiB**, warm512 `48.8 tok/s`, mix2 `4.192 s`, mix3 `4.967 s` (slightly slower; cached-decode CPU ~1.5×).
- **Single-request prefill curve** (fresh repo-code prompts, final config): `129` tok `0.41 s` (`314 t/s`), `500` `0.94 s` (`530`), `1,168` `1.67 s` (`699`), `1,613` `2.02 s` (`797`), `2,170` `2.50 s` (`867`), `3,141` `2.79 s` (`1,126`), `10,582` `5.90 s` (`1,792`), `106,031` `32.45 s` (`3,268`). That is 4–19% faster prefill than baseline burst across the curve.
- **MTP**: §4 in progress doc — on **Nano**, `mtp=1, d=2` single-stream warm decode ~57.3 tok/s (burst) / 52.8 (mix), but +1.6 GiB host experts and mixed-step history invalidation leave it optional. On **Flash-422B**, depths 1–3 were swept: depth 1 is best model-based (1.70–1.81 tok/step, 2-row verify ~102–110 ms, only +1–6% warm single-stream decode), depth 2 is flat/mixed, depth 3 drops to ~11.2–12.8 t/s (4-row verify ~193–205 ms) because cold-expert streaming scales with verify rows. All add +6.6 GiB host experts, +0.64 GiB MTP KV and lose 5.5% VRAM slots; default stays **MTP off + suffix token-EMA lookup** (copy/repeat ~22 t/s, zero extra RAM; see [NEMOCHONK-FLASH-PROGRESS.md](NEMOCHONK-FLASH-PROGRESS.md)).
- **Rejected**: `MIX_T<=1024`, burst `PREFILL_Q<=256`, `BATCH_DF2_MAX_N=8/1`, depth `2/3`, draft head FP8, `CPU_BUDGET_DIV=1`, `PROMO_PER_LAYER=0`, `PIPE_CHUNK=4096` on Nano (kept `4096` for **Flash** where it fixes the 2K–4K streaming cliff), `promote 0` as Nano default (kept as low-RAM preset; Flash uses `--promote 0` as default).
- **Waves 1–6 Kernel, Graph & DFlash2 Decode Optimizations (`nc_kernels.cu`, `nc_engine.cu`, `nc_dflash2.cu`, `nc_cpu_mxfp4.cpp`)**:
  - **Bit-exact register-ALU FP8 & MXFP4 decode**: zero-smem FP8-E4M3FN decode on `sm < 89` (`d_fp8x2_e4m3_to_f32x2_div256`, RTX 3060 FP8 GEMV `273.7 -> 328.1 GB/s`, +20%), bit-exact shift-to-FP16 E2M1x8 decode (`d_e2m1x8_decode_div16384`, 4× fewer IALU ops across all 9 MXFP4 kernels; grouped W1/W2 `222/237 -> 301/299 GB/s` on RTX 3060 and `372/391 -> 625/692 GB/s` on RTX 5060), and `STRATA_NC_GRP_OPT=1` enabled by default with hoisted `cnt == 2` fast paths.
  - **Zero-barrier GDP & fused wide+ablate + verify graphs (`T=2..4`)**: extended zero-barrier `k_gdp_recurrence_warp` to all `T>=1` + speculative `ssm_hist` + batched multi-slot GDP (`2.4×` faster), fused `nc_wide_write[_read_rmsnorm]_ablated` (restoring `fuse_wide_wr` with `--ablate on`), 1-launch/GPU `nc_gdp_rollback_layers`, packed 8-slot `GpuGroupPacket` H2D ring, packed single-DMA router D2H (`T<=4`), verify CUDA graphs extended to **`T=2, 3, 4`** (`graph_*_tv[3]`), and direct multi-token CPU MXFP4 (`cur_all_mxfp4_`).
  - **DFlash2 hot-path**: fused `nc_mxfp4_gate_up_swiglu_bf16`, on-device `d_local_taps` + CUDA-graphed `commit_taps` (`n_rows <= 4`), deferred remote tap syncs past LM head, single-sync stochastic `step 0`, and pre-staged `d_mask_emb` (`draft` `2.12 -> 2.02 ms/st`).
  - **Verified unprofiled `1M` results (FP8 preset `--kv-fp8 1 --dense-fp8 1 --head-fp8 -1 --splits 9,11,11,9`, `--ablate on`, `0` register spills across `sm_75;80;86;89;90;120`, `nc_unit_test` PASS on `sm_86` + `sm_120`)**:
    - CLI greedy code (`--gen 256`, `temp=0`, `reasoning=none`): `d=1` `54.47 ->` **`65.38 tok/s`** (`+20.0%`, `verify 26.31 -> 22.60 ms/st`; LRU prompt post-merge **`74.94 tok/s`**, `verify 21.54 ms/st`), `d=2` `57.89 ->` **`65.69–67.70 tok/s`**, plain `T=1` (`--spec none`) `48.89 ->` **`53.97 tok/s`** (`+10.4%`); prod `d=1, temp=1.0, reasoning=max`: **`61.81 tok/s`** (`verify 22.04 ms/st`, `draft 2.03 ms/st`, `93.8%` hit).
    - Live HTTP server (`serve/server.py`, `numactl --interleave=0,1`, `0.50%` idle CPU, `VmSwap: 0 kB`): `N=1` **`62.67 tok/s`** (`temp=0`, peak `69.6`) / **`61.66 tok/s`** (`temp=1.0, reasoning=max`), `N=2` **`92.17 tok/s`**, `N=3` **`101.18 tok/s`**, `N=4` **`124.03 tok/s`**, `N=8` **`126.63 tok/s`** aggregate.
  - **Verified full-precision BF16 `1M` optimizations & results (checked-in `nemochonk-nano-1m.json`: `--kv-fp8 0 --dense-fp8 0 --head-fp8 0 --dflash2-depth 2`, `STRATA_NC_CPU_MXFP4_Q8=0`, `--splits 9,12,13,6` on `gpu=[2,3,0,1]`, `5,147/14,336` = `35.9%` 8-slot VRAM experts / `5,266` CLI, `kv=BF16 dense=BF16 head=BF16`, `mxfp4=avx2-fma`, `0` stack / `0` spills across all 6 SMs `75;80;86;89;90;120`, `nc_unit_test` PASS on `sm_86` + `sm_120`)**:
    - **Lossless full-BF16 kernels (`nc_kernels.cu`, `nc_cpu_mxfp4*.cpp`)**: exact-`M` multi-row BF16 GEMV (`k_bf16_gemv_exact_m<M=2,3,4, R=2/4>`, hitting **`425.0 GB/s`** = `94.9%` peak on RTX 5060 and **`335.5 GB/s`** = `93.2%` peak on RTX 3060, `14–26%` faster than cuBLAS at `M=2..4`), lowered `cublasGemmEx` BF16-TC crossover to `M >= 5` (`1.4–1.9×` faster at `M=8`), hoisted `cnt == 3` grouped MXFP4 (`k_mxfp4_w1/w2_grouped_sm<3,2>`), native BF16 WMMA TensorCore DSA Lightning Indexer (`k_dsa_indexer_scores_bf16_tc<16/32>`) & MQA FlashAttention (`k_mqa_attn_mqa16_bf16_tc`), and exact-FP32 `2rows × 2tok / 3tok` AVX2 CPU MXFP4 kernels with `b+4` prefetch & hoisted block scales.
    - **CLI `1M` BF16**: greedy code (`--gen 256`, `temp=0`, `reasoning=none`) `47.43 ->` **`51.48 tok/s`** (`d=1`, kernel-only `+8.5%`) and **`59.90–60.01 tok/s`** (`d=2`, **`+26.3%`**, `2.51 tok/step`, `verify 39.46 ms/st`, `84.2%` hit); stochastic math reasoning (`temp=1.0, reasoning=max`) **`52.27–52.45 tok/s`** (`d=2`, exact `\boxed{2500}`); BF16 WMMA prefill `--bench`: **`766.28 tok/s`** (`pp 4K`) and **`1,810.52 tok/s`** (`pp 16K`).
    - **Live 8-slot HTTP+SSE (`serve/server.py`, `numactl --interleave=0,1`, `swap=0`, `2.67s` clean `SIGTERM`)**: `N=1` greedy code **`52.98 tok/s`** (`53.89` SSE, live peak **`59.5 tok/s`**, vs `48.46` prior), `N=1` stochastic reasoning **`47.47 tok/s`** (`48.70` SSE, live peak **`49.3 tok/s`**, vs `45.26` prior), `N=4` concurrent **`88.1 tok/s`** steady (`79.81` wall), `N=8` concurrent **`126.6 tok/s`** steady (`106.23` wall, `step=61.4 ms`, matching the FP8 `N=8` record at 100% full native BF16!). Benchmarks & optimization by **Gopi (`@gopinath87607`)** — `https://github.com/gopinath87607/fast-multi-gpu-cpu-maya`.

### Verified `1M` Context Benchmarks (`--ctx 1048576 --kv-fp8 1 --dense-fp8 1 --borrow 1 --chunk 4096 --promote 4 --mtp 0`)

| Benchmark (`--vram-reserve-gb 0.35`) | Prompt (tok) | Gen (tok) | Prefill (`pp`) | Decode (`tg`) | VRAM Hit% | Host / Swap |
|---|---:|---:|---:|---:|---:|---|
| Base `STRATA_NC_GRAPHS` + `.nc_eprof` warm (`--promote 4 --spec none`) | 256 / 2K / 4K | 128 | **139.89 / 674.29 / 869.25 tok/s** | **49.86 / 48.21 / 47.91 tok/s** | **92.0% / 91.7% / 90.2%** | `2.75 ms` `cpu_wait` (`0.0%` idle CPU) |
| Speculative code chat (`--promote 4 --eprof 1 --spec auto --lookup-max-t 12`) | 535 | 256 | **209.10 tok/s** | **55.13 tok/s** (`58.0%` accept, `2.95 tok/step`) | **87.5%** | `358` promos (`T<32` rate limit) |
| Short Warmup (`--repeats 2`, pre-eprof) | 512 | 256 | 189.96 / 280.51 tok/s | 36.64 / 37.79 tok/s | 90.5% / 91.7% | `44.62 GiB` (`22.31+22.31`) |
| Medium Context (`10K + 3K`) | 10,000 | 3,000 | **1,403.04 tok/s** | **42.05 tok/s** | 95.5% | `VmSwap: 0 kB`, `25.3 / 25.0 GB` |
| Long Prompt (`64K`) | 65,536 | 16 | **2,999.80 tok/s** | 32.51 tok/s | 82.3% | `borrow=0.97–1.00 GiB/GPU` |
| Stress Test (`300K + 10K`) | 300,000 | 10,000 | **3,342.49 tok/s** | **43.76 tok/s** | **98.7%** | `VmSwap: 0 kB`, `26.6 / 23.7 GB` |
| Lossless Suffix (`temp=1.0`, continuation `439/476` cached) | 476 (`37` new) | 350 | 89.54 tok/s (tail) | **49.17 tok/s** (`59.29` peak, `68.9%` accept) | **94.0%** | `4.3–8.4%` CPU usr (`91–95%` idle) |
| Lossless `Suffix+MTP` (`1M` ctx, cold `80`-tok vs `35.56` base) | 21 | 80 | 24.58 tok/s | **40.76 tok/s** (`80.0%` accept, `2.60 tok/step`) | 79.3% | `46.22 GiB` (`+0.72 GiB` GPU 3) |
| Multimodal PNG Vision (`420x280`, 160 vis tok) | 205 | 42 | 278.38 tok/s | 31.38 tok/s | 92.4% | `0 B` persistent VRAM |

> [!TIP]
> `nvidia-smi dmon -s pu` power during `300K + 10K` active prefill / peak:
> - **RTX 3060 (`nv-smi 0`, 170W TDP):** `156W` peak (**91.8%** TDP), `142.0W` prefill avg (**83.5%**), `100%` peak SM
> - **RTX 5060 (`nv-smi 1`, 145W TDP):** `96W` peak (`66.2%` TDP), `85.6W` prefill avg, `100%` peak SM
> - **RTX 5060 (`nv-smi 2`, 145W TDP):** `100W` peak (`69.0%` TDP), `84.0W` prefill avg, `100%` peak SM
> - **RTX 3060 (`nv-smi 3`, 145W TDP):** `144W` peak (**99.3%** TDP), `138.5W` prefill avg (**95.5%**), `100%` peak SM

Recommended launch command (with integrated FastMaya Web UI + live NVML Monitor + Vision + DFlash2/Suffix + KV Prefix Reuse on `:8080`, matching `nemochonk-nano-1m.json`; historical table rows above explicitly note `--mtp 0` where measured without MTP):

```sh
# Persistent restart/launch scripts (same pattern as tools/ds4):
#   tools/nc/restart-nemochonk-1m-clean.sh   (foreground or setsid nohup; default validated 1M config)
#   tools/nc/restart-nemochonk-1m.sh         (symlink)
#   tools/nc/start-nemochonk-1m-fast.sh [lowram|config.json]
#   NC_CLEAN_MEMORY=1 tools/nc/restart-nemochonk-1m-clean.sh  (optional drop_caches/swapoff reset)

# Via serve/server.py + checked-in config (full-precision BF16 KV/dense/head + FP32 CPU MXFP4 dots, DFlash2 d=2 tap=next_read_rms, splits 9,12,13,6, mix MIX_T=4096, CPU_HT=0, CPU_SPIN_US=0, lazy vision):
cd /path/to/fast-multi-gpu-cpu-maya && exec /usr/bin/numactl --interleave=0,1 \
  "/path/to/project-maya/.venv/bin/python" \
  "/path/to/fast-multi-gpu-cpu-maya/serve/server.py" \
  --engine nemochonk \
  --config "/path/to/fast-multi-gpu-cpu-maya/nemochonk-nano-1m.json" \
  --port 8080 --open

# Or direct binary with native MTP alternative (omit --dflash2 flags; keep --mtp 0 for DFlash2/Suffix-only):
cd /path/to/fast-multi-gpu-cpu-maya && STRATA_NC_BATCH_MTP=1 exec /usr/bin/numactl --interleave=0,1 \
  "/path/to/fast-multi-gpu-cpu-maya/build-nemochonk/strata-nemochonk" \
  --model "/path/to/NemoChonk-Nano-95B-A7B-Preview" \
  --gpu-ids 0,1,2,3 --ctx 1048576 --chunk 4096 --vram-reserve-gb 0.35 \
  --promote 4 --eprof 1 --kv-fp8 1 --dense-fp8 1 --head-fp8 -1 --borrow 1 \
  --mtp 1 --mtp-depth 2 --spec auto --lookup-max-t 12 --vision 1 \
  --reasoning max --temp 1.0 --top-p 1.0 --min-p 0.005 --top-k 0 \
  --host 0.0.0.0 --port 8080 --web-dir "/path/to/fast-multi-gpu-cpu-maya/serve/web" --open
```

And for `TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300` (`196 GB`, `52` blocks: 40 GDP, 12 DSA, 36 MoE, 4 Dense, 12 NONE, `idx_heads=8`, `ml5_mxfp4_pruned_v1` pruned MXFP4 widths `1792..7040` on 16 early blocks, `7.64 GiB` FP8 KV @ `1M`, `POSIX_FADV_DONTNEED` streaming load) or native `NemoChonk-Flash-422B-A24B-Preview` (`258.31 GB`; use `--promote 0` on 256 GiB host RAM to avoid duplicate host/VRAM expert copies):

```sh
# Verified fastest 1M config (nemochonk-flash-422b-1m.json):
#   GPU order 2,1,0,3; explicit split 11,10,14,17 (8GB 5060s on pruned early blocks,
#   12GB 3060s on heavy late blocks); mix MIX_T=4096; PIPE_CHUNK=4096;
#   reserve 0.25GB; NUMA_INTERLEAVE=2; MTP off after MTP depth-3 benchmark loss;
#   fused wide-residual dual-read and write+read kernels.
cd /path/to/fast-multi-gpu-cpu-maya && exec /usr/bin/numactl --interleave=0,1 \
  "/path/to/project-maya/.venv/bin/python" \
  "/path/to/fast-multi-gpu-cpu-maya/serve/server.py" \
  --engine nemochonk \
  --config "/path/to/fast-multi-gpu-cpu-maya/nemochonk-flash-422b-1m.json" \
  --port 8080 --open

# Or direct binary:
cd /path/to/fast-multi-gpu-cpu-maya && \
  STRATA_NC_SCHED=mix STRATA_NC_MIX_T=4096 STRATA_NC_PIPE_CHUNK=4096 \
  STRATA_NC_NUMA_INTERLEAVE=2 STRATA_NC_PIN_HOST=0 STRATA_NC_MOE_TASK_CAP=8192 \
  exec /usr/bin/numactl --interleave=0,1 \
  "/path/to/fast-multi-gpu-cpu-maya/build-nemochonk/strata-nemochonk" \
  --model "/path/to/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300" \
  --gpu-ids 2,1,0,3 --splits 11,10,14,17 --ctx 1048576 --chunk 4096 --vram-reserve-gb 0.25 \
  --promote 0 --kv-fp8 1 --dense-fp8 1 --head-fp8 -1 --borrow 1 \
  --mtp 0 --spec auto --lookup-max-t 16 --spec-max 15 --vision 1 \
  --reasoning max --temp 1.0 --top-p 1.0 --min-p 0.005 --top-k 0 \
  --host 0.0.0.0 --port 8080 --web-dir "/path/to/fast-multi-gpu-cpu-maya/serve/web" --open
```

`nemochonk-flash-422b-1m-lowcpu.json` omits `STRATA_NC_NUMA_INTERLEAVE` (local per-NUMA pools): ~1.5× lower active CPU, ~7–14% slower decode/mixed walls. Full architecture/layer map, external Mistral vLLM research, placement/tuning tables and rejected experiments: [NEMOCHONK-FLASH-PROGRESS.md](NEMOCHONK-FLASH-PROGRESS.md).

Verified `TTGAI` Flash-422B @ `1M` on `2x RTX 5060 8GB (PCIe 3.0 x8) + 2x RTX 3060 12GB (x16)` + `247 GiB` DDR4-2400 dual-NUMA:

| Config | Split | VRAM exp | Host RAM (`VmRSS` / `VmSwap`) | Load / `SIGTERM` | Plain decode | Verbatim Suffix copy | Prefill `9K` / `18K` |
|---|---|---|---|---|---|---|---|
| `--chunk 2048`, pinned | `10/17/17/8` (manual) | `1,359/18,432 (7.4%)` | `178.5 GB` / `0 kB` | `353.3s` / `8.08s` | `11.37 tok/s` | `16.39 tok/s` (`98.6%`) | `362.9` / `443.3 tok/s` |
| `--chunk 4096`, `PIN_HOST=0` (baseline) | `11/18/15/8` (auto) | `1,189/18,432 (6.5%)` | `181.7 GB` / `0 kB` | `327.9s` / `2.77s` | `11.77 tok/s` | `14.35 tok/s` (`85.4%`) | `406.1` / `560.4 tok/s` |
| **Final** (`mix4096`, `PIPE_CHUNK=4096`, `NUMA_IL=2`, fused wide ops, wavefront prefill subpools, suffix token-EMA) | `11,10,14,17` on `2,1,0,3` | **`1,450/18,432 (7.9%)`** | `173.26 GiB RSS` / `0 kB` | `~318s` / `~2.7s` | **`14.69 tok/s`** warm512 (`14.53` cold512; copy/repeat `~22 t/s`) | `59–80%` suffix accept | **`188.9 tok/s` mix3 fresh / `147.9` mix2 fresh** (`92.1` cold512, 10K `318.7 tok/s`) |

### TernaryNet T-NemoChonk-Flash-422B-A24B-Preview-GGUF (`mistral-large5`, 105 GB)

Native GGUF support for the ternary-compressed checkpoint
[`TernaryNet/T-NemoChonk-Flash-422B-A24B-Preview-GGUF`](https://huggingface.co/TernaryNet/T-NemoChonk-Flash-422B-A24B-Preview-GGUF)
(105.17 GB, 3 shards, 1.99 bpw, text-only, 52 blocks / 40 GDP / 12 DSA / 36 MoE / 4 Dense,
1M context, 512 routed experts top-10 + 1 shared, latent 1536, routed inter 7168). The derived file and its
quantized weights are by **TernaryNet**, based on
`mistralai/NemoChonk-Flash-422B-A24B-Preview` by **Mistral AI**, under the Mistral 5 Ecosystem Open-Weight
License (see the checkpoint's `LICENSE.md`); this repo's native loader/kernels are by
**Gopi ([@gopinath87607](https://github.com/gopinath87607))** —
[`fast-multi-gpu-cpu-maya`](https://github.com/gopinath87607/fast-multi-gpu-cpu-maya).

Implemented format features:
- **GGUF metadata/dtype**: accepts `general.architecture="mistral-large5"` and all `mistral-large5.*` keys, plus
  `prism.hadamard.*` folded-weight metadata; decodes GGUF ids `66` (`U27_1`, 128w/80B, 27-level with fp16 block
  scale), `67` (`T3_2`, 512w/108B ternary expert stack with exact 256-entry fixed scale grid) and `73` (`U9_2`,
  256w/106B nine-level expert stack) alongside existing `Q6_K` embeddings/LM head and BF16/F32 small weights.
- **Wide residual & GDP semantics**: raw `wres_*` logits/retention vectors (`wide_residual_prebaked=false`),
  safetensors-style head-before-updates GDP layout (`gdp_hh_outer=false`), and prebaked negative
  `ssm_a = -exp(A_log)` without a `.weight` suffix; tensor names `wres_shortcut_read`, `ffn_shortcut_norm`,
  `ffn_routed_down/up`, `output_wres_read` are mapped automatically. Vision weights are absent in this file; the text MTP head is
  supported as a separate `--mtp-dir` artifact (see below).
- **Prism Hadamard folding & kernel fusion**: all 544 folded dense/expert weights (`W_f = W * diag(signs) * H_block`)
  receive the matching activation-side transform `H_block(signs .* x)`. Per-weight block sizes (`512`/`1024`) and
  the six explicit sign vectors (`1536..22528`) come from `prism.hadamard.*`.
  - GPU FWHT (`k_hadamard_transform`) uses warp-shuffle butterflies for the first 5 stages (`len = 1..16`), and
    fused `nc_hadamard_bf16_to_act_img` / `nc_hadamard_bf16_to_f32_and_act_img` kernels fuse `bf16_to_f32` +
    sign-folded FWHT + Q8 activation quantization directly (eliminating 72 launches/tok and BF16 scratch round-trips).
  - GDP (`[q,k,v,g]`) and DSA (`[q,k,v]`) input projections use folded stacking; redundant Q8 epilogues are skipped
    whenever the downstream linear applies Hadamard folding; `graph_dsa_shared_t1` captures all 12 DSA+MoE shared
    blocks in CUDA Graphs (eliminating another 72 ungraphed launches/tok).
- **Coalesced 5-bit `U27_5` dense linears & exact-M `Q6_K` GEMV**: at load, dense `U27_1` linears (`(K & 255) == 0`) are pre-decoded into
  coalesced 256-weight 5-bit blocks (**`U27_5`**, `160 B / 256w` = `128 B` lo4 `[uint32×32]` + `32 B` hi1 `[uint8×32]`,
  exact 32 B sector aligned, `u = code + 13 ∈ [0..26]`) with `fp16` block scales, saving **4.61 GiB VRAM** across the
  4 GPUs and **37.5% dense bandwidth** vs int8 pre-decode. DP4A GEMV (`M <= 16`, `IMUL 0x02040810u` bit-5 expansion,
  `int2`/`__byte_perm` activation reuse, `R=2, WPB=4` for `M=1, N>=512`, plus **Wave 7 compile-time exact-M `k_u27d_gemv_exact<2|3|4, 2>`**
  and **`k_q6k_gemv_exact<2|3|4, 2|1>`** with activation-first loads and factored superblock scale) sustains **87–94% peak GDDR bandwidth**
  at `M=1..3` (`U27_5` GDP `w_fused_in`: `M=2` `0.660 → 0.341 ms` / `324.9 GB/s` 1.94× and `M=3` `0.824 → 0.353 ms` / `314.4 GB/s` 2.33× on RTX 3060, `416.9 GB/s` on RTX 5060; `Q6_K` `[262144, 5632]` LM head: `M=2` `4.651 → 3.604 ms` / `336.0 GB/s` and `M=3` `6.216 → 3.623 ms` / `334.3 GB/s` 1.72× on RTX 3060, `421.7 GB/s` on RTX 5060); `M > 16` uses dequant-GEMM while `Q6_K`/`F16`/`F32`
  keep tiled GEMV (`M <= 16`) so `borrow_deq` works without a permanent `deq_scratch` buffer.
- **Tiered routed experts & Two-Pool Size-Classed VRAM Expert Cache**: 36 MoE layers each store 465 `T3_2` + 47 `U9_2`
  experts per projection with separate `*_map_lo/hi` `[512]` bijections and per-output-row F32 `.scale` tensors
  (`[7168,465]`, `[1536,465]`, ...).
  - **Pre-decoded host formats (`T3_2_D` / `U9_2_D`)**: at load, raw expert rows are converted with per-row scales
    folded in into **`T3_2_D`** (`144 B / 512` weights = `16 B` fp32 folded block scales + `128 B` 2-bit codes,
    `6.2 MiB/expert`) and **`U9_2_D`** (`136 B / 256` weights = `8 B` fp32 folded block scales + `128 B` 4-bit codes,
    `11.7 MiB/expert`), stored in a **`114.99 GiB`** NUMA-interleaved host arena (`57.49 + 57.49 GiB`).
  - **Two-Pool Size-Classed VRAM Expert Cache, `.nc_eprof`, Aged-LFU & Lend/Borrow**: instead of reserving `11.7 MiB`
    per slot for every expert, each MoE layer partitions VRAM into a permanent **`U9_2_D`** pool + a larger
    borrowable-tail **`T3_2_D`** pool (`STRATA_NC_TIER_U9_FRAC`, default `0.30`, automatically capped to preserve
    borrow + keep slots), with class-aware `.nc_eprof` hot preloading (`--eprof 1`) and class-aware Aged-LFU promotion
    (`--promote 4`). Together with `U27_5` (`+4.61 GiB`), borrowable `d_had_scratch` (`+0.72 GiB`), and `borrow_deq` at
    `spec_T <= 16` (`+0.78 GiB`), this **more than doubles** resident VRAM slots (`1,901 → 3,876/18,432` = **21.0%**
    at 8K plain; `1,017 → 2,626/18,432` = **14.2%** at `1M`!). `--borrow 1` lends `2.01–2.06 GiB/GPU` (`58/29/32/51`
    T3 tail slots) for prefill workspace and restores asynchronously (`57.3 ms` pinned vs `86.1 ms` unpinned, **-33%**).
  - **128 B-coalesced Tiered GPU MoE kernels**: `T = 1` batched DP4A (`k_tier_moe_w1_batched` `R=4`,
    `k_tier_moe_w2_batched` `R=2`, fused `nc_hadamard_bf16_to_act_img` between `w1` and `w2`, `d_moe_lat_q8` kept
    outside the phase-aliased workspace arena) and `T > 1` grouped DP4A (`NC_TIER_GPU_TASK_CAP = 8192`), plus **Wave 7
    multi-row small-count grouped kernels (`k_tier_moe_w1/w2_grouped_mr<R, MAX_C>` for `max_group_cnt <= 2, 4`)** that
    read `latent_act_img` directly via `d_task_tok` (eliminating `k_gather_act_img` + unrolling `m=0..7` for 0 local stack
    across all 6 SMs) cut `T=2` grouped GPU MoE **2.1–2.5×** (`0.572 → 0.258 ms` on RTX 3060; `0.410 → 0.165 ms` on RTX 5060)
    and sustain **84–89% peak GDDR bandwidth** (`375–398 GB/s` on RTX 5060, `258–301 GB/s` on RTX 3060).
  - **Zero-Shuffle De-Interleaved AVX2 CPU path**: `NcCpuActDeint128` (stride-4 for `T3_2_D`, stride-2 for `U9_2_D`)
    replaces Port-5 shuffle-heavy unpacking with 1 AVX2 load + 3 shifts + 4 ANDs per 128 weights and 4-row-at-a-time
    GEMV (`T=1`) plus **Wave 7 2-row × 2/3-token deint128 AVX2 kernels (`nc_{t3,u9}_2d_gemv_2rows_{2,3}tok_deint_avx2_impl`)**
    with static zero-atomic Phase 0 partitioning and full 52-thread HT wake (`want_ht=true` for decoded experts),
    paired with AVX2 FWHT (`nc_hadamard_transform_f32_inplace_avx2_impl`), always-parallel block-1024 Phase 2, 1-to-1
    52-thread hardware pinning (`26` phys + `26` HT, reserving cores `0,28` and `14,42` for CUDA/OS), cacheline-padded
    barrier, and active-phase spin fix (eliminating mid-call futex sleeps). Cuts single-expert `T3_2_D` CPU latency
    **2.1×** (`303 → 126–147 µs`), cuts `T=2` 10-expert verify CPU MoE **1.46×** (`1.135 → 0.777 ms/layer`, **`79.7–80.6 GB/s`**
    dual-Xeon DDR4), and reduces `T=1` decode `cpu_wait` to **`6.54 ms`** (`T=2` verify `cpu` `44.5 → 11.8–21.9 ms`).
  - **Wave 7 MTP verify & draft acceleration (0 spills across `sm_75;80;86;89;90;120`)**:
    - **Tiered `T > 1` Aged-LFU promotion fix + per-GPU budget**: enabled dynamic Aged-LFU promotions during `T < 32`
      speculative verify (previously disabled when `tiered_experts && T > 1`), with a per-GPU budget (`2/GPU/step`
      when `PIN_HOST=1`, `1/GPU/step` unpinned) and 4-step per-layer cooldown to prevent PCIe/DDR4 contention with
      52-thread CPU MoE workers.
    - **FP8-B32 safetensors MTP dense weights (`STRATA_NC_MTP_DENSE_FP8=1` default on GGUF)**: quantizes BF16 MTP dense
      weights on GPU 0 to `FP8_B32` (halving ~530 MiB to `+265 MiB` free VRAM + 2× faster MTP dense GEMV; target verify
      stays exact).
    - **Full-vocab 262K MXFP4-B32 draft head (`STRATA_NC_DRAFT_HEAD_Q4=1`, `STRATA_NC_MTP_SHORTLIST_K=0` default)**:
      dequants GGUF `Q6_K` `output.weight` in 16K-row strips to `MXFP4-B32` (`748.0 MiB` on GPU 0) for lossless full-vocab
      Tekken v15 drafting (Tekken v15 distributes ASCII/code tokens evenly across 0..229K, so full 262K preserves exact
      acceptance while cutting `d=1` draft `6.85 → 4.42 ms/st` and `d=2` draft `13.54 → 9.19 ms/st`).
    - **Rebalanced `1M` MTP split (`2,3,1,0` / `13,15,11,13`)**: moves 2 late skewed blocks off GPU 0 onto RTX 5060 GPU 2,
      raising GPU 0 slots (`48 → 66` w/ `Q4=0`, `51` w/ `Q4=1`) and MTP slots (`38 → 52` / `41`) while balancing GDP layers
      across `448 GB/s` 5060s and `360 GB/s` 3060s.
  - **Text-only checkpoint + native external MTP head**: vision weights are absent in this GGUF (`--vision 0`). The text MTP
    head is extracted from `mlx-community/NemoChonk-Flash-422B-A24B-Preview-oQ4e-mtp@c01ffa8780a21de45346f751bc9891bbb5cd7842`
    (Mistral's original draft head) with `tools/nc/convert_mlx_mtp.py`: only 40 MTP source tensors are range-fetched, dense
    affine-8 group-64 weights are dequantized to BF16, and `switch_mlp` native MXFP4 is split into 512 per-expert raw tensors
    (`mtp_layers.0.experts.{e}.w1/w2.weight[_scale]`), producing a standalone `6.52 GB` / `2,072`-tensor `--mtp-dir` directory
    at `/mnt/nvme/T-NemoChonk-Flash-422B-MTP` (reproduce with `python3 tools/nc/convert_mlx_mtp.py
    /mnt/nvme/T-NemoChonk-Flash-422B-MTP`, needing `requests` + `numpy`). Run with `--mtp 1 --mtp-dir
    /mnt/nvme/T-NemoChonk-Flash-422B-MTP --mtp-depth 1 --spec auto` (or `--spec mtp`); without it keep `--mtp 0`.
  - **MTP experts share the tiered T3 lend/borrow arena**: on the last GPU, the MTP head's 512 MXFP4 experts are treated as one
    extra per-slot layer in that GPU's tiered T3 slot-major arena (`stride = sum_t3 + 11,698,176 B`, `t3_per_layer` slots). They
    receive the same `.nc_eprof` hot preload and `--promote 4` Aged-LFU promotion as MXFP4 experts, keep host copies for
    overflow/restore, and their tail slots are lent alongside T3 tail slots for the prefill workspace (`compute_borrow_tail_k`
    and pool sizing use the extended stride); `borrow_end_all` restores both T3 and MTP tail experts asynchronously afterward.
    Because the MTP head runs on the last GPU and `1M` prefill needs the workspace there, use topology **`2,3,1,0` /
    `10,16,11,15`** (12 GB RTX 3060 GPU 0 last): the old `2,3,0,1` order puts 8 GB RTX 5060 last and OOMs at `1M` MTP
    (`cudaMalloc(2260 MiB) failed on GPU 1`). MTP adds **`+5.58 GiB`** host experts (`120.57 GiB` total), and its per-slot
    footprint trades some target T3 slots on the MTP GPU (`16 U9 + 62 T3 + 62 MTP` at 8K `spec_T=16` vs `16 U9 + 74 T3` with
    MTP host-resident only).
  - **Standalone GGUF MTP variants (`BF16` / `Q8_0` / `Q4_K`)**: `tools/nc/convert_mtp_gguf.py` converts the safetensors
    MTP head into standalone GGUF files (`general.type=mtp`, non-expert tensor names preserved, routed experts stacked as
    `mtp_layers.0.ffn_up_exps.weight` `ne=(1536,7168,512)` and `mtp_layers.0.ffn_down_exps.weight` `ne=(7168,1536,512)`;
    Q8_0/Q4_K quantized with `ggml_quantize_chunk`). `--mtp-dir` auto-detects a `.gguf` file/directory and preserves
    safetensors directory loading; BF16 routed experts have native CPU AVX2 and GPU batched/grouped kernels
    (`ExpertFmt::BF16`), while Q8_0/Q4_K use the K-quant expert paths. All three share the last GPU's tiered T3 borrow arena
    with their format-specific per-slot stride (`BF16 44,040,192 B`, `Q8_0 23,396,352 B`, `Q4_K 12,386,304 B`, plus target T3
    layers). Artifacts: `T-NemoChonk-Flash-422B-MTP-{BF16,Q8_0,Q4_K}.gguf` in HF repo `gopi87/T-NemoChonk-Flash-422B-MTP`
    (sizes `23.08 / 12.26 / 6.49 GB`; SHA-256 in `SHA256SUMS`).
  - **GGUF MTP validation (`--ctx 8192 --chunk 4096 --promote 4 --borrow 1 --kv-fp8 1 --dense-fp8 0 --head-fp8 0
    --vision 0 --reasoning none --temp 0 --mtp 1 --mtp-depth 1 --spec mtp --gen 32`, `2,3,1,0` / `10,16,11,15`,
    `PIN_HOST=0`)**: all three variants accepted `15/16` (`93.8%`, `1.94 tok/step`) with coherent identical greedy output
    `"Here's a short Python function that adds two numbers: ..."`:
    - `BF16`: GPU 0 `17 U9 + 44 T3` (`2.27 GiB / 23 tail`), `3,490/18,944` (18.4%), host `135.99 GiB`,
      `draft=20.85 ms`, `verify=77.17 ms`, `pp 19.27`, `tg 17.15 tok/s`.
    - `Q8_0`: GPU 0 `17 U9 + 58 T3` (`2.23 GiB / 28 tail`), `3,644/18,944` (19.2%), host `126.14 GiB`,
      `draft=8.93 ms`, `verify=77.11 ms`, `pp 16.64`, `tg 21.34 tok/s`.
    - `Q4_K`: GPU 0 `18 U9 + 67 T3` (`2.21 GiB / 32 tail`), `3,753/18,944` (19.8%), host `120.89 GiB`,
      `draft=8.91 ms`, `verify=78.94 ms`, `pp 14.04`, `tg 21.12 tok/s`.
    - Post-fix plain `--spec none` checks were also coherent for all three variants (Q4_K/Q8_0 had exposed the
      `gl.d_act_q8` head re-quantize bug fixed in `ac0e87a2b`).

Config/launcher: `nemochonk-ternary-flash-422b-1m.json` (model path
`/mnt/nvme/T-NemoChonk-Flash-422B-A24B-Preview-GGUF`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, topology-aware GPU order
**`2,3,0,1`** with split **`10,16,15,11`** — keeping PHB NUMA pairs adjacent so cross-socket hops drop from 2 to **1**
(`3→0`) and placing the `1.13 GiB` `Q6_K` LM head on the `448 GB/s` RTX 5060 GPU 1 for `-0.72 ms/tok` (`3.63 → 2.91 ms`),
`--kv-fp8 1`, `--chunk 4096`, `--promote 4`, `--borrow 1`, `--eprof 1`, `--vision 0 --mtp 0`, suffix lookup enabled,
and **`STRATA_NC_PIN_HOST=1`** for zero-copy pinned promo DMA; set `STRATA_NC_PIN_HOST=0` for faster `~27–30s` CLI
starts). Optional MTP profile: `nemochonk-ternary-flash-422b-1m-mtp.json` (same model/env + **`STRATA_NC_DRAFT_HEAD_Q4=1`**, **`--mtp 1 --mtp-dir
/mnt/nvme/T-NemoChonk-Flash-422B-MTP --mtp-depth 1`**, topology **`2,3,1,0`** / rebalanced split **`13,15,11,13`** so the 12 GB RTX 3060
is last, host experts **`120.57 GiB`**); the default config stays MTP off for faster startup and lower RAM. Measured
post-optimization validation on the 4-GPU rig (`2x RTX 5060 8 GB + 2x RTX 3060 12 GB`, 247 GiB RAM, all three shards
SHA-256 verified):

- **Load/footprint (`2,3,0,1` / `10,16,15,11`)**: loads in **`27–30 s`** (`PIN_HOST=0`) or **`54–68 s`** (`PIN_HOST=1`,
  direct pinned PCIe DMA); host expert arena **`114.99 GiB`** (`57.49 + 57.49 GiB` NUMA-interleaved), dense/head weights
  **`1.83 / 2.59 / 2.40 / 3.16 GiB`** (`U27_5` + `Q6_K`), FP8 KV @ `1M` **`1.27 / 2.55 / 2.55 / 1.27 GiB`**. Two-pool
  VRAM expert slots (`[U9 + T3]`):
  - `--ctx 8192`, `--spec none`: `130 / 106 / 113 / 83` = **`3,876 / 18,432` (21.0%)** unpinned (`3,844` / `20.9%` pinned)
  - `--ctx 8192`, `--spec auto` (`spec_T=16`): `126 / 102 / 110 / 79` = **`3,743 / 18,432` (20.3%)** unpinned (`3,716` / `20.2%` pinned)
  - `--ctx 1048576` (`1M`), `--spec auto` (`spec_T=16`): `93 / 70 / 76 / 56` = **`2,626 / 18,432` (14.2%)** unpinned (`2,602` / `14.1%` pinned — **2.58×** the prior `1,017` slots!)
  Full `nc_unit_test` passes (`ALL UNIT TESTS: PASS`), including `T3_2_D`/`U9_2_D` conversion, zero-shuffle `deint128`
  AVX2 + AVX2 FWHT pool (`cos=1.0000000`), GPU Hadamard (`B=512,1024`), `U27_5` 5-bit DP4A GEMV (`M=1,4,16`) and
  dequant-GEMM (`M=17`), and tiered GPU batched/grouped MoE + down Hadamard (`B=1024`).
- **Generation smoke, verbatim suffix, & 1M fit**:
  - Plain greedy (`--ctx 8192 --spec none --temp 0 --gen 68`, Python-function prompt): coherent code output at
    **`23.55 tok/s`** unpinned (`90.9%` VRAM hit `21,929/24,120`, 11 promos; steady-state `[prof-64]`: `42.35 ms/tok` =
    **`23.61 tok/s`**, `gpu=(6.14,12.20,11.37,7.70)ms`, `cpu_wait=6.54ms`, `bridge=2.03ms`, `head=2.91ms`,
    `borrow=86.1ms`) and **`23.37 tok/s`** pinned (`88.3%` hit, 57 promos, **`borrow=57.3ms`** `-33%`) — **+62%** over
    prior VRAM cache (`14.54 tok/s`) and **8.0×** over the initial `2.95 tok/s` CPU-only port. (Exact `T=1` decode reads
    `~12.24 GiB/tok` across `2×448 + 2×360 GB/s` GDDR, giving a `~32.0 tok/s` theoretical / `~28.8 tok/s` 90%-sustained
    hardware ceiling on this 4-GPU rig.)
  - Verbatim suffix copy (`--ctx 8192 --spec auto --lookup-max-t 16 --spec-max 15 --temp 0`, `PIN_HOST=1`): exact
    verbatim 3× paragraph repeat at **`30.16 tok/s`** (`94 tok in 3.083s`, `89.0%` accept, **`5.87 tok/step`**,
    `66.6%` VRAM hit, `31.02 tok/s` prefill); short 31-tok repeat smoke hits **`23.70 tok/s`** (`4.00 tok/step`).
  - Full `1M`-context production config (`nemochonk-ternary-flash-422b-1m.json`, `--ctx 1048576 --reasoning max
    --spec auto`): coherent `[THINK]` generation at **`16.75 tok/s`** (`PIN_HOST=0`, `2,626` slots, `27.19s` load) and
    **`19.59 tok/s`** (`PIN_HOST=1`, `2,602` slots, `54.41s` load, **+81.6%** over prior `10.79 tok/s`).
  - **Native MTP + shared lend/borrow validation (`--mtp 1 --mtp-dir ... --mtp-depth 1`)**:
    - Greedy losslessness: `823`-token prompt prefill (exercising tail lending/restore) + greedy `--temp 0` output
      (`53` bytes / `18` tokens, EOS-terminated) produced **0-byte diff** vs MTP-off (`--spec none`) on the same
      `2,3,1,0` / `10,16,11,15` topology; `--spec mtp` accepted `8/9` (`88.9%`, `1.89 tok/step`, `tg 21.28` vs `17.90`
      plain) with `17 U9 + 66 T3 + 66 MTP` slots on GPU 0 and `borrow=2.26 GiB / 33 tail`.
    - 8K bench (`--ctx 8192 --spec auto --lookup-max-t 16 --spec-max 15 --bench --pp 128,512 --tg 16`, `PIN_HOST=1`,
      `2,3,1,0` / `10,16,11,15`): load `171.92s` (`PIN_HOST=0` `62.81s`), **`3,586/18,944` (18.9%)** VRAM experts
      (includes 62 MTP slots on GPU 0), host `120.57 GiB`, `pp 56.30 / 116.78 tok/s`, `tg 19.40 / 19.55 tok/s`, VRAM hit
      `53.9% / 52.4%`, promos `0 / 6`, speculation `7/9` (`77.8%`, `1.78 tok/step`).
    - `1M` MTP (**Wave 7 validated**, `nemochonk-ternary-flash-422b-1m-mtp.json`, `2,3,1,0` / `13,15,11,13`, `PIN_HOST=1`,
      `STRATA_NC_DRAFT_HEAD_Q4=1`, `--spec auto --lookup-max-t 16 --spec-max 15`, `120.57 GiB` host, `2,276/18,944` CLI /
      `2,221/18,944` 8-slot HTTP VRAM experts, 0 register spills across all 6 SMs `75;80;86;89;90;120`, `nc_unit_test` PASS
      on both `sm_86` and `sm_120`):
      - **CLI `1M` greedy code (`--gen 128`, Python LRU)**: `d=1` (`Q4=0`): **`29.02 tok/s`** (`+37.4%` vs `21.12` baseline;
        `draft=5.99 ms`, `verify=57.98 ms` vs `79.59`, `92.4%` accept = `1.92 tok/step`, `pp 16.83` vs `9.16`); `d=2` (`Q4=1`):
        **`30.97 tok/s`** (`+46.3%` vs `21.17` baseline; `draft=9.19 ms`, `verify=72.58 ms` vs `102.03`, `79.6%` accept = `2.59 tok/step`).
      - **CLI `1M` production stochastic reasoning (`--temp 1.0 --min-p 0.005 --reasoning max --gen 128`)**: `d=1` (`Q4=1`):
        **`28.43 tok/s`** (`+43.2%` vs prior `19.86 tok/s`; `draft=4.42 ms`, `verify=61.30 ms`, `82.4%` accept = `1.92 tok/step`;
        beats `d=2` stochastic `21.00 tok/s` by **+35.4%**, so production config keeps `--mtp-depth 1`).
      - **Live HTTP+SSE (`serve/server.py`, `slots=8`, `kv_pool=1048576`, `swap=0`, `7.60s` clean `SIGTERM`)**:
        - Cold greedy code (`256` tok, `temp=0`, `reasoning=none`): **`29.92 tok/s`** (`hit=52.0%`, `spec=92.5%`, `1.95 tok/step`)
        - Warm greedy code (`256` tok, `temp=0`, `reasoning=none`): **`31.38 tok/s`** (`hit=63.4%`, `spec=89.4%`, `1.97 tok/step`)
        - Production stochastic reasoning (`256` tok, `temp=1.0`, `min_p=0.005`, `reasoning=max`): **`25.47 tok/s`** (`25.94 tok/s` client, `spec=70.6%`)
        - Verbatim suffix repeat (`31` tok, `temp=0`, `finish=stop`): **`30.67 tok/s`** server / **`34.34 tok/s`** client (`100.0%` accept).
- **Production benchmark (`--ctx 8192 --bench --pp 128,512 --tg 16`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)**:

| Config / Mode | VRAM slots | `pp 128` | `pp 512` | `tg 16` (`pp 128` / `pp 512`) | VRAM Hit% (`pp 128` / `pp 512`) | Promos |
|---|---:|---:|---:|---:|---:|---:|
| Initial CPU-only (`--promote 0 --borrow 0`, suffix) | `0 / 18,432` (0%) | `17.32 tok/s` | `21.20 tok/s` | `2.95 tok/s` | `0%` | `0` |
| Prior VRAM cache (`79fb31737`, `2,1,0,3`, `PIN_HOST=0`) Plain | `1,901 / 18,432` (10.3%) | `37.36 tok/s` | `79.67 tok/s` | `9.30` / `11.41 tok/s` | `58.6%` / `69.4%` | `404` / `272` |
| Prior VRAM cache (`79fb31737`, `2,1,0,3`, `PIN_HOST=0`) Suffix | `1,739 / 18,432` (9.4%) | `43.20 tok/s` | `79.65 tok/s` | `9.33` / `10.93 tok/s` | `56.9%` / `67.4%` | `405` / `264` |
| **New (`2,3,0,1`, `PIN_HOST=0`) Plain (`--spec none`)** | **`3,876 / 18,432` (21.0%)** | **`58.21 tok/s`** | **`125.14 tok/s`** | `12.41` / `13.35 tok/s` | **`70.1%` / `79.1%`** | `360` / `320` |
| **New (`2,3,0,1`, `PIN_HOST=0`) Suffix (`--spec auto`)** | **`3,743 / 18,432` (20.3%)** | **`58.36 tok/s`** | **`123.77 tok/s`** | `12.16` / `13.60 tok/s` | **`69.2%` / `79.0%`** | `371` / `313` |
| **New (`2,3,0,1`, `PIN_HOST=1` RAM-pinned) Plain** | **`3,844 / 18,432` (20.9%)** | `40.82 tok/s` | **`125.92 tok/s`** | **`19.34` / `20.24 tok/s`** | `69.6%` / `78.9%` | `363` / `320` |
| **New (`2,3,0,1`, `PIN_HOST=1` RAM-pinned) Suffix** | **`3,716 / 18,432` (20.2%)** | `51.45 tok/s` | **`124.61 tok/s`** | **`19.44` / `20.27 tok/s`** | `68.5%` / `78.9%` | `372` / `308` |

  (RAM-pinning eliminates synchronous `6–11 MB` `std::memcpy` staging during heavy Aged-LFU promotions, giving
  **+52–60%** faster cold/promo decode and **-33%** faster borrow restore; do not assume the TTGAI MXFP4 Flash
  timings above apply directly to this 2-bit ternary checkpoint.)

Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
