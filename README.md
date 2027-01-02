# FastMaya (`fast-multi-gpu-cpu-maya`)

[![CUDA](https://img.shields.io/badge/NVIDIA_CUDA-sm__75%E2%80%93sm__120-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](#supported-models)
[![DeepSeek-V4.1](https://img.shields.io/badge/DeepSeek--V4.1--Flash-EXL3_%26_GGUF-2563EB?style=for-the-badge)](#1-deepseek-v41-flash-maya-ds4)
[![Hy4.1-Flash](https://img.shields.io/badge/Hy4.1--Flash-Mix--256G_DFly2.1-0D9488?style=for-the-badge)](#2-hy41-flash--hy4-flash-maya-hy4)
[![Mistral 5 NemoChonk](https://img.shields.io/badge/Mistral_5_NemoChonk-95B_%7C_422B_%7C_Ternary-F97316?style=for-the-badge)](#3-mistral-5-nemochonk-strata-nemochonk)
[![Muse-Glimmer 1.5](https://img.shields.io/badge/Muse--Glimmer_1.5-30B_1--8_GPU_%7C_DFlash--2-6366F1?style=for-the-badge)](#4-meta-muse-glimmer-15-30b-strata-glimmer)
[![Context 1M](https://img.shields.io/badge/Context-1M_(1%2C048%2C576)-7C3AED?style=for-the-badge)](#benchmarks)
[![Prefill Peak](https://img.shields.io/badge/300K_Prefill-3%2C342.5_tok%2Fs-059669?style=for-the-badge)](#benchmarks)
[![NUMA Dual-Socket](https://img.shields.io/badge/NUMA-Dual--Socket_Bind-0891B2?style=for-the-badge)](#quick-start--launch-commands)
[![License: MIT](https://img.shields.io/badge/License-MIT-D97706?style=for-the-badge)](LICENSE)

Independent, high-throughput **heterogeneous multi-GPU + dual-socket CPU** inference engine suite (**FastMaya**) for **DeepSeek-V4.1-Flash**, **Hy4.1-Flash-Abliterated (`Mix-256G`)**, **Mistral 5 NemoChonk (`Nano-95B` / `Flash-422B` / `TernaryNet T-NemoChonk-422B`)**, and **Meta Muse-Glimmer 1.5 (`30B`)**, engineered to maximize prefill throughput, decode stability, and `VmSwap: 0 kB` RAM residency on mixed consumer GPUs and multi-NUMA Xeon servers.

Runs **EXL3** (`1.60bpw`–`3.5bpw`+), native **Safetensors** (`BF16`, `FP8`, `MXFP4`), and **GGUF** (`IQ1`–`IQ4`, `Q2_K`–`Q8_0`, `MXFP4`, `NVFP4`, `TernaryNet U27/T3/U9`, `Strata S2_K–S4_K`) across **1–8 mixed NVIDIA GPUs + dual-socket AVX-2/AVX-512 CPUs** up to **1,048,576-token (`1M`)** context, with speculative decoding (**DSpark**, **DFly2 / DFly2.1**, **DFlash2**, **MTP**, **Suffix Lookup**), **Engram** n-gram tables (RAM-pinned or `io_uring` NVMe SSD), multimodal vision, structured OpenAI/Anthropic/Responses APIs, refusal-direction ablation, unlimited max thinking, and the **FastMaya** multi-chat Web UI (**Aurora** / **Ember** / **Midnight** themes) with live Monitor telemetry.

> **Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607)) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya**
>
> MIT Licensed. Copyright © 2026 **Gopi ([@gopinath87607](https://github.com/gopinath87607))**. All engine optimizations, heterogeneous scheduling, benchmark harnesses, measurements, and progress graphs in this repository were produced by Gopi (`@gopinath87607`). See [CREDITS.md](CREDITS.md), [CITATION.cff](CITATION.cff), [AGENTS.md](AGENTS.md), and [Credits, Attribution & License](#credits-attribution--license).

---

## Contents

- [Supported Models](#supported-models)
- [Tool Calling, Parallel Tools & API Support](#tool-calling-parallel-tools--api-support)
- [GGUF, Model & Quantization Support by Engine & Area](#gguf-model--quantization-support-by-engine--area)
- [Benchmarks](#benchmarks)
- [Flags & Environment Variables](#flags--environment-variables)
- [Experimental Features (NemoSand: Nano-95B + DeepSeek Engram N-Gram Graft)](#experimental-features-nemosand-nano-95b--deepseek-engram-n-gram-graft)
- [Key Optimizations & Advantages](#key-optimizations--advantages)
- [Repository Layout](#repository-layout)
- [Build](#build)
- [Quick Start & Launch Commands](#quick-start--launch-commands)
- [Roadmap](#roadmap)
- [Credits, Attribution & License](#credits-attribution--license)

---

## Supported Models

Four native C++/CUDA/AVX-2 inference engines are built and served from this repository:

| Model Family | Engine Binary | Source Area | Architecture | Max Context | Speculative Decoding | Multimodal Vision | Preset Configs |
| --- | --- | --- | --- | ---: | --- | --- | --- |
| **DeepSeek-V4.1-Flash** (`1214` EXL3 / `1017` GGUF) | `maya-ds4` (`strata-ds4`) | [`src/ds4/`](src/ds4/) | YOCO MLA + MoE + Engram | **1M** (`1,048,576`) | **DSpark**, **DFly2**, Suffix | Built-in `BF16` ViT (`--vision on`) | [`configs/ds4/`](configs/ds4/) |
| **Hy4.1-Flash / Hy4-Flash** (`Mix-256G`, `Q4_K_M`, `IQ*`) | `maya-hy4` | [`src/hy4/`](src/hy4/) | 42L (12 DSA + 30 SWA) + 512-exp MoE + Engram | **1M** (`1,048,576`) | **DFly2.1**, **MTP**, Suffix | GGUF `mmproj` (`4.19M` px, `0 B` perm VRAM) | [`configs/hy4/`](configs/hy4/) |
| **Mistral 5 NemoChonk-Nano-95B** (`A7B-Preview`) | `strata-nemochonk` | [`src/nemochonk/`](src/nemochonk/) | 40 blocks (32 GDP, 8 DSA, 28 MoE, 4 Dense) + *exp.* **NemoSand** DS4 Engram | **1M** (`1,048,576`) | **DFlash2**, **MTP**, Suffix | Built-in 30L Pixtral ViT (lazy, `0 B` perm VRAM) | [`configs/nemochonk/`](configs/nemochonk/) |
| **Mistral 5 NemoChonk-Flash-422B** (`Preview` / `TTGAI` pruned) | `strata-nemochonk` | [`src/nemochonk/`](src/nemochonk/) | 52 blocks (40 GDP, 12 DSA, 36 MoE, 4 Dense, 12 NONE) | **1M** (`1,048,576`) | **Suffix** (token-EMA), optional **MTP** | Built-in 30L Pixtral ViT (lazy, `0 B` perm VRAM) | [`configs/nemochonk/`](configs/nemochonk/) |
| **TernaryNet T-NemoChonk-Flash-422B** (`mistral-large5`, 1.99 bpw) | `strata-nemochonk` | [`src/nemochonk/`](src/nemochonk/) | 52 blocks Prism Hadamard-folded ternary GGUF | **1M** (`1,048,576`) | External **MTP** (Safetensors or GGUF), **Suffix** | Text-only (`--vision 0`) | [`configs/nemochonk/`](configs/nemochonk/) |
| **Meta Muse-Glimmer 1.5 30B** (`UD-Q6_K_XL` & GGUF) | `strata-glimmer` | [`src/glimmer/`](src/glimmer/) | 52 layers (39 SWA + 13 Global NoPE, `n_kv=2`) | **512K** (`524,288`) | **DFlash-2** GGUF, **Suffix** | GGUF `--mmproj` (`auto` / `cpu` / `gpu`) | CLI / `--serve` |

```mermaid
flowchart LR
    subgraph N0["NUMA Node 0 (128 GiB DDR4, Cores 0-13)"]
        G0["CUDA 0: RTX 5060 8GB / RTX 3060 12GB"]
        G2["CUDA 2: Local PCIe Peer"]
        P0["Socket-0 HostArena + AVX-2 CPU Pool"]
        G0 <-->|"Local PCIe DMA + Borrow"| P0
        G2 <-->|"Local PCIe DMA + Borrow"| P0
    end
    subgraph N1["NUMA Node 1 (125 GiB DDR4, Cores 14-27)"]
        G1["CUDA 1: Local PCIe Peer"]
        G3["CUDA 3: Main / Tail GPU + LM Head"]
        P1["Socket-1 HostArena + AVX-2 CPU Pool"]
        G1 <-->|"Local PCIe DMA + Borrow"| P1
        G3 <-->|"Local PCIe DMA + Borrow"| P1
    end
    G0 -->|"Wavefront / Pipeline Bridge"| G1
    G1 -->|"Wavefront / Pipeline Bridge"| G2
    G2 -->|"Wavefront / Pipeline Bridge"| G3

    style N0 fill:#0f172a,stroke:#38bdf8,color:#e0f2fe
    style N1 fill:#1e1b4b,stroke:#a78bfa,color:#ede9fe
    style G0 fill:#166534,stroke:#4ade80,color:#ffffff
    style G1 fill:#166534,stroke:#4ade80,color:#ffffff
    style G2 fill:#1d4ed8,stroke:#60a5fa,color:#ffffff
    style G3 fill:#1d4ed8,stroke:#60a5fa,color:#ffffff
    style P0 fill:#0e7490,stroke:#22d3ee,color:#ffffff
    style P1 fill:#7c2d12,stroke:#fb923c,color:#ffffff
```

---

## Tool Calling, Parallel Tools & API Support

All four engines support **single and parallel tool calling**, **`tool_choice`** (`none`, `auto`, `required`, and named function forcing), **`parallel_tool_calls: false`** (and Anthropic `disable_parallel_tool_use: true`), and **parallel `tool_call_id` result alignment** (verified by [`tests/test_tool_calls_all_models.py`](tests/test_tool_calls_all_models.py) and native C++ unit checks):

| Feature / Capability | DeepSeek-V4.1-Flash (`maya-ds4`) | Hy4.1-Flash (`maya-hy4`) | Mistral 5 NemoChonk (`strata-nemochonk`) | Meta Muse-Glimmer 1.5 (`strata-glimmer`) |
| --- | --- | --- | --- | --- |
| **Native Tool Wire Format** | DSML (`<｜DSML｜ calls>` / `invoke` + `namespace::name`) | `<tool_calls:opensource>` / `<tool_call:opensource>` / `<arg_key/value>` | Tekken v15 `[AVAILABLE_TOOLS]` / `[TOOL_CALLS]name[ARGS]{...}` | Muse `<atem:function_calls>` / `<atem:invoke>` (`serve/muse_dialect.py`) |
| **Single & Parallel Tool Calls** | **Yes** (live streaming deltas, `index: 0..N-1`) | **Yes** (live streaming deltas, `index: 0..N-1`) | **Yes** (multi-call `[TOOL_CALLS]` extraction + lossless KV prefix cache) | **Yes** (wired via `MuseRewriter` + `OutputParser` when served via `serve/server.py`) |
| **Parallel `tool_call_id` Reordering** | **Yes** (`sort_tool_results_by_call_order` across Chat, Anthropic & Responses) | **Yes** (preserves `id` / `tool_call_id` for Jinja `render_tool_responses`) | **Yes** (`TekkenTokenizer::encode_chat_v15_messages` aligns out-of-order clusters) | **Yes** (preserves `id`, `tool_call_id`, and `name` for Muse tool turns) |
| **`tool_choice` (`none`/`auto`/`required`/named)** | **Yes** | **Yes** (forced `<tool_calls:opensource><tool_call:opensource><name>`) | **Yes** (`none` strips tools; `required`/named prefills `[TOOL_CALLS]` / `[ARGS]`) | **Yes** (forced prefill via `muse_dialect.force_text`) |
| **`parallel_tool_calls: false` / `disable_parallel_tool_use`** | **Yes** (OpenAI Chat, Responses & Anthropic) | **Yes** (OpenAI Chat, Responses & Anthropic) | **Yes** (early-stops after 1st complete tool call) | **Yes** (OpenAI Chat, Responses & Anthropic) |
| **APIs Exposed** | OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, OpenAI `/v1/responses`, Ollama `/api/chat` | OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, OpenAI `/v1/responses`, Ollama `/api/chat` | Standalone: OpenAI `/v1/chat/completions`, `/v1/models`, `/api/tokens`, `/metrics`, Web UI *(Anthropic & Responses via `serve/server.py`)* | Via `serve/server.py --engine maya`: OpenAI Chat, Anthropic `/v1/messages`, OpenAI `/v1/responses`, Ollama `/api/chat` |
| **Reasoning Effort Levels** | `none`, `low`, `high`, `max` (`reasoning_content`) | `none`, `high` (`reasoning_content`) | `none`, `low`, `high`, `max` (`reasoning_content`) | `low`, `medium`, `high`, `xhigh` (`to=self` -> `reasoning_content`) |
| **Vision & Refusal Ablation** | Built-in `BF16` ViT (`--vision on`), per-request `--ablate` | GGUF `mmproj` (`0 B` perm VRAM), abliterated `Mix-256G` | Lazy 30L Pixtral ViT (`--vision 1`), fused `--ablate` | GGUF `--mmproj` (`auto` / `cpu` / `gpu`) |
| **OpenCode / Coding Agent Ready** | **Yes** (`deepseek-local/deepseek-v4.1-flash`) | **Yes** (`hy4-local/hy4.1-flash-abliterated-mix256g`) | **Yes** (`nemochonk/nemochonk-nano-1m`, `nemochonk-flash/nemochonk-flash-422b`) | **Yes** (OpenAI-compatible via `serve/server.py`) |

> **Streaming note for standalone `strata-nemochonk`:** When served directly via `strata-nemochonk --port 8080`, prose before `[TOOL_CALLS]` streams live token-by-token, and once `[TOOL_CALLS]` begins, all single or parallel tool calls are buffered and emitted together in a valid OpenAI SSE `tool_calls` chunk at turn completion.

---

## GGUF, Model & Quantization Support by Engine & Area

Each engine uses specialized GPU + CPU kernels tuned to specific tensor areas. The tables below map **exact GGUF / EXL3 / Safetensors quantization support** by engine and model area (verified against engine source code).

### Cross-Engine Format Summary

| Engine | Input Format | Packer Needed? | Routed MoE / FFN Quants | Dense / Attention Quants | KV Cache Formats | Drafter Formats | Vision Format |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`maya-ds4`** | EXL3 Safetensors or GGUF | Yes (`tools/ds4/pack*.py`, zero-copy index) | EXL3 (`1..8`, `1.5/2.5/3.5` bpw), GGUF `MXFP4`, `Q2_K–Q8_0`, `IQ1–IQ4` | `BF16`, `F16`, `F32`, EXL3, GGUF `Q2_K–Q8_0`, `IQ1–IQ4` | `FP4`/`BF16` MLA latent (`1M`) + opt-in **HKV Zero-Drop Residual** (`DS4_HKV_RESIDUAL`) | DSpark (EXL3/BF16/GGUF), DFly2, Suffix | `BF16` ViT (`shard 1` / `vision_pack.py`) |
| **`maya-hy4`** | Multi-shard GGUF (`hy_v4_flash`) | Yes (`tools/hy4/pack_gguf.py`, zero-copy index) | `BF16`, `Q8_0`, mixed `BF16+Q8_0` (`Mix-256G`), `Q2_K–Q6_K`, `IQ1–IQ4` | `BF16`, `F16`, `F32`, `F8_E4M3`, `Q5_0`, `Q5_1`, `Q2_K–Q8_0`, `IQ1–IQ4` | **`q8`** (`672 B/row`), **`f16`** (`1,152 B/row`), or **HKV `wht4`** (`400 B/row`, `--kv wht4` / `HY4_KV_WHT4=1`, `1.68×` smaller than `q8`) | **DFly2.1** (`Q8_0`/`BF16`), **MTP** (GGUF), Suffix | GGUF `mmproj` (`BF16`/`F16`) |
| **`strata-nemochonk`** | Direct Safetensors **or** Direct GGUF | **No** (reads directly) | `MXFP4` (OCP/BLK/pruned), `FP8_B32`, `BF16`, `Q3_K–Q8_0`, `S2_K–S4_K`, `T3_2`/`U9_2` | `BF16`, `F16`, `F32`, `FP8_B32`, `Q3_K–Q8_0`, `S2_K–S4_K`, `U27_1`→`U27_5` | **`BF16`** (`--kv-fp8 0`), **scaled `FP8-E4M3`** (`--kv-fp8 1`), or **HKV `WHT-4`** (`--kv-wht4 1`, `3.23×` smaller than BF16) | **DFlash2** (Safetensors `BF16`/`FP8`/`MXFP4`), **MTP** (Safetensors or GGUF `BF16`/`Q8_0`/`Q4_K`), Suffix | Built-in 30L `BF16` Pixtral ViT |
| **`strata-glimmer`** | Direct GGUF (`muse-glimmer`) | **No** (reads directly) | Dense FFN: `F32/F16/BF16`, `Q2_0`, `Q4_0/1`, `Q5_0/1`, `Q8_0/1`, `Q2_K–Q6_K`, `IQ1–IQ4`, `MXFP4`, `NVFP4` | Same full 26-type GGUF matrix + Blackwell `NVFP4` / `RepackR4Block` `IQ*` | Global: `fp16`, `q8_0`, `q5_0`, `q4_0`, `q4_1`, `nvfp4`, **HKV `wht4`** (`272 B/layer/tok`, `3.76×` smaller than FP16); SWA: `fp16`, `q8_0` | **DFlash-2** GGUF (`dflash`, e.g. `Q4_K_M`), Suffix | GGUF `--mmproj` |

---

### 1. DeepSeek-V4.1-Flash (`maya-ds4`)

- **Engine & Packer Code**: [`src/ds4/`](src/ds4/) (`ds4_model.cu`, `ds4_gguf.cu`, `ds4_iq.cu`, `ds4_iq_cpu.cpp`, `ds4_gguf_cpu.hpp`), [`src/kernels/cuda/exl3.cu`](src/kernels/cuda/exl3.cu), [`src/kernels/cpu/exl3_cpu.cpp`](src/kernels/cpu/exl3_cpu.cpp), [`tools/ds4/pack.py`](tools/ds4/pack.py), [`tools/ds4/pack_gguf.py`](tools/ds4/pack_gguf.py).
- **Verified Checkpoints**: `DeepSeek-V4.1-Flash-1214` EXL3 (`1.60bpw`, `2.25bpw`, `2.9bpw`, `3.5bpw`), Unsloth `DeepSeek-V4.1-Flash-1214` GGUF (`UD-Q2_K_XL` with reused native `FP8+E8M0` Engram, lossless DSpark & `BF16` vision), Unsloth `DeepSeek-V4.1-Flash-1017` GGUF (`UD-IQ3_XXS`, `UD-IQ2_XS`, `UD-Q8_K_XL`).

| Component Area | Supported Formats & Quantization Types | Implementation / Notes |
| --- | --- | --- |
| **Pack / Loader** | Safetensors EXL3 pack (`tools/ds4/pack.py`) or GGUF pack (`tools/ds4/pack_gguf.py`) | Zero-copy index `<model>/maya-ds4/{ds4.txt,tensors.txt,engram.bin,tokenizer/}` |
| **Dense, Attention & Shared Experts** | `BF16`, `F16`, `F32`, EXL3 (`mul1` `K ∈ {1..8, 1.5, 2.5, 3.5}`), GGUF `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, `Q2_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M` | Mixed EXL3 + dense `mv_any()` split (`ds4_iq::mv_supported`) |
| **Routed MoE Experts (GPU + CPU)** | EXL3 (`K ∈ {1..8, 1.5, 2.5, 3.5}` `mul1` codebook), GGUF `MXFP4`, `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, `Q2_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M` | Full lossless EXL3 & RAM-pinned GGUF parity: 4-GPU `LEND=3` + `DS4_RECENT=32` + `DS4_RECENT_FIT=2`, `NH=1/2` direct zero-copy swaps (`DS4_EXL3_DIRECT_SWAPS=1`), `NH=1/2` segmented SM-pull peers + async CE prefetch (`DS4_EXL3_STREAM=2` + `DS4_EXL3_PREFETCH`), `MAYA_IQ_DN_PAIR=2` (6-type `DOWN72` `RW=4` GPU kernel), Broadwell AVX-2+F16C IQ kernels (`IQ3_XXS v6`, `IQ3_S v2`, `IQ2_XXS v4`, `IQ2_S v4`, `IQ2_XS v1`), `DS4_PACKED_INTERLEAVE=3`, AVX-2 `half_span` + Broadwell `W16` CPU lane |
| **Embeddings & LM Head** | `BF16`, `F16`, `F32`, plus `ds4_iq` GGUF quant types above | Held on lead/tail GPU |
| **KV Cache (MLA / YOCO)** | `FP16` / `BF16` compressed latent KV up to `1M` | Optional growable KV (`MAYA_DS4_KV_GROW=1`) & YOCO 2-pass prefill |
| **Engram N-Gram Tables** | Safetensors `FP8` + `scale_inv` (optional `tools/ds4/pin_scales` direct mmap) **or** GGUF `MXFP8`, `F8_E4M3`, `Q6_K`, `Q5_K`, `IQ4_NL` | Multi-GPU async prefetch (`DS4_ENGRAM_PREFETCH=1`) + lazy RAM row cache (`DS4_ENGRAM_CACHE_MB=20480`) |
| **Speculative Drafters** | **DSpark** (`tools/ds4/drafter_pack.py` / `drafter_from_gguf.py`), **DFly2** (`tools/ds4/dfly2_pack.py`), **Suffix Lookup** | `--drafter dspark\|dfly2\|off`, `--dspark-conf`, `--suffix-draft N` |
| **Vision Encoder** | `BF16` only (`vision.` + `aligner.` from DeepSeek shard 1 or `tools/ds4/vision_pack.py`) | EXL3/F16 vision copies auto-replaced by BF16 shard 1 during packing |
| **Refusal Ablation** | Direction / adapter GGUF (`--ablate FILE.gguf`) | Per-request `ablate=0\|1` toggle in `--serve` / Web UI |

---

### 2. Hy4.1-Flash / Hy4-Flash (`maya-hy4`)

- **Engine & Packer Code**: [`src/hy4/`](src/hy4/) (`hy4_model.cu`, `hy4_kernels.cu`, `hy4_lane.cpp`, `hy4_lane_bf16.cpp`, `hy4_engram_io.hpp`, `hy4_vision.hpp`), [`tools/hy4/pack_gguf.py`](tools/hy4/pack_gguf.py), [`tools/hy4/dfly21_to_gguf.py`](tools/hy4/dfly21_to_gguf.py).
- **Verified Checkpoints**: `orcarouter/Hy4.1-flash-abliterated-GGUF` (`Mix-256G`, 7 shards, `221.86 GiB`, 100% lossless `HY4_Q4X=0`), AngelSlim `Hy4-Flash` `Q4_K_M` / `Q3_K` / `IQ2` GGUFs (`general.architecture="hy_v4_flash"`).

| Component Area | Supported Formats & Quantization Types | Implementation / Notes |
| --- | --- | --- |
| **Pack / Loader** | Multi-shard GGUF (`hy_v4_flash`) indexed in-place by `tools/hy4/pack_gguf.py` | Zero-copy index `<model>/maya-hy4/{hy4.txt,tensors.txt,engram.bin,tokenizer/}` |
| **Dense, Attention & Shared Experts** | `BF16`, `F16`, `F32`, `F8_E4M3`, `Q5_0`, `Q5_1`, plus all `ds4_iq` types (`Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, `Q2_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M`) | Shape-aware `gemv8_bf16` + `cuBLAS` BF16 decode; overlapped `sh_down` behind CPU lane |
| **Routed MoE Experts (GPU + CPU)** | Pure **`BF16`**, pure **`Q8_0`**, mixed per-projection **`BF16 + Q8_0`** (`Mix-256G`: 25 layers pure `Q8_0` + 16 layers mixed `BF16` gate/up + `Q8_0`), plus all `ds4_iq` expert types (`Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, `Q2_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M`) | Direct anon 2 MiB THP RAM-pin (`--mmap-experts off`, 100% NUMA-local) + 2-barrier AVX-2 CPU lane (`hy4_lane.cpp` / `hy4_lane_bf16.cpp`) + 100% unified GPU lend/borrow (`2,750–2,850` VRAM slots) |
| **Embeddings & LM Head** | `F32` (narrowed to `BF16` on main GPU), `BF16`, or any `ds4_iq::mv_supported` GGUF type | `output.weight` hosted on `--main-gpu 3` |
| **KV Cache & DSA Indexer** | **`--kv q8`** (8-bit quantized latent KV, `9.04 GiB` @ `1M`, `HY4_ATTN_TC=1` + `HY4_ATTN_FLASH=1`) or **`--kv f16`** (`--kv auto` selects per VRAM) | 12 indexed full-context DSA layers + 30 SWA layers; `HY4_KV_GROW=1` lends all 12 unused KV + `l.pooled` tails (incl. Layer 0) |
| **Engram N-Gram Tables** | GGUF `Q5_1` (`Mix-256G`, `47.52 GB`), `Q5_0`, `F8_E4M3`, `Q8_0`, `Q6_K`, `Q4_K`, etc. | Two modes: **100% RAM-pinned** (`--ram-engram`, 0 NVMe I/O) or **SSD `io_uring` pipeline** (`HY4_RAM_ENGRAM=0`, `HY4_EG_FAST=1`, `HY4_EG_QD=64`, saves `44.3 GiB` RAM) |
| **Speculative Drafters** | **DragonFly 2.1 (`DFly2.1`)** via `tools/hy4/dfly21_to_gguf.py` (`Q8_0` / `BF16`, `--dfly2`), **MTP** GGUF (`--mtp`), **Suffix Lookup** (`--lookup on`) | Optimal-stopping multi-GPU DFly2.1 (`HY4_DRAFT_OPT=1`); contiguous lendable `w_arena` (`+100` VRAM slots when `spec=0`) |
| **Vision Encoder** | GGUF `mmproj` (`mmproj-Hy4.1-Flash.gguf`, `815 MB` host-resident) | **`0 B` permanent VRAM** (borrows GPU 3 prompt arena), up to `4,194,304` pixels (`4,160` tokens) |

---

### 3. Mistral 5 NemoChonk (`strata-nemochonk`)

- **Engine & Conversion Code**: [`src/nemochonk/`](src/nemochonk/) (`nc_engine.cu`, `nc_kernels.cu`, `nc_kquant_kernels.cu`, `nc_gguf.hpp`, `nc_safetensors.hpp`, `nc_cpu_mxfp4*.cpp`, `nc_dflash2.cu`, `nc_vision.cu`, `nc_engram.cpp`), [`tools/nc/convert_mlx_mtp.py`](tools/nc/convert_mlx_mtp.py), [`tools/nc/convert_mtp_gguf.py`](tools/nc/convert_mtp_gguf.py).
- **Verified Checkpoints**:
  - `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Safetensors `BF16` + `MXFP4`, `63.33 GB`) & `AtomicChat` `Q4_K_M` GGUF (`55.00 GiB`)
  - `mistralai/NemoChonk-Flash-422B-A24B-Preview` & `TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300` (`196 GB`, `ml5_mxfp4_pruned_v1`)
  - `TernaryNet/T-NemoChonk-Flash-422B-A24B-Preview-GGUF` (`105.17 GB`, `1.99 bpw`, `general.architecture="mistral-large5"`)

| Component Area | Supported Formats & Quantization Types | Implementation / Notes |
| --- | --- | --- |
| **Pack / Loader** | **Direct** HF sharded Safetensors (`params.json` + `tekken.json`) **OR** **Direct** multi-shard GGUF (`nemochonk` / `mistral-large5`) | Zero conversion or external runtime dependencies |
| **Dense, GDP, DSA & Shared FFN** | Safetensors: `BF16`, `FP8_B32` (optional load-time `--dense-fp8 1` converts `BF16 → FP8_B32`).<br>GGUF: `F32`, `F16`, `BF16`, `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, Strata `S4_K`/`S3_K`/`S2_K`, and TernaryNet **`U27_1`** (id `66`, pre-decoded at load to coalesced 5-bit **`U27_5`** with Prism Hadamard FWHT folding) | `U27_5` saves `4.61 GiB` VRAM & `-37.5%` BW (`87–94%` peak GDDR); exact-M `BF16`/`FP8`/`U27_5` GEMV + `cublasGemmEx` TC |
| **Routed MoE Experts (GPU + CPU)** | Safetensors: **`MXFP4_OCP`** (incl. Flash-422B `ml5_mxfp4_pruned_v1` pruned widths), `FP8_B32`, `BF16`.<br>GGUF: **`MXFP4_BLK`**, `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, Strata `S4_K`/`S3_K`/`S2_K`, and TernaryNet tiered **`T3_2`** (id `67` → `T3_2_D` 2-bit) + **`U9_2`** (id `73` → `U9_2_D` 4-bit) | Two-pool size-classed VRAM cache (`U9_2_D` + borrowable-tail `T3_2_D`), `.nc_eprof` hot preloading, Aged-LFU promo, AVX-2 / ARM64 NEON / deint128 CPU pools |
| **Embeddings & LM Head** | `BF16`, `F16`, `F32`, `FP8_B32` (`--head-fp8 -1\|0\|1`), GGUF `Q6_K`/`Q4_K`/`Q5_K`/`Q3_K`/`Q8_0` | Optional `64K`-shortlist `MXFP4-B32` draft head (`STRATA_NC_DRAFT_HEAD_Q4=1`, `102 MiB`) |
| **KV Cache & DSA Indexer** | **`--kv-fp8 0`** (full native `BF16`, Nano default) or **`--kv-fp8 1`** (scaled `FP8-E4M3` KV + indexer, 2× smaller/faster @ `1M`, `7.64 GiB` on Flash-422B) | Paged KV up to 16 concurrent slots (`--parallel`), live LCP + host GDP checkpoints |
| **Speculative Drafters** | **DFlash2** (`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`: `BF16`/`FP8` or `MXFP4_OCP` via `STRATA_NC_DF2_W_Q4=1`), **MTP** (built-in Safetensors, external `--mtp-dir` via `convert_mlx_mtp.py`, or standalone GGUF `BF16`/`Q8_0`/`Q4_K` via `convert_mtp_gguf.py`), **Suffix Lookup** | 100%-lossless greedy + Leviathan stochastic verification at all temperatures (`temp=1.0`) |
| **Vision Encoder** | Built-in 30-layer `BF16` Pixtral / Mistral-5 ViT (`--vision 1`) | Lazy host-RAM loading (`STRATA_NC_VISION_LAZY=1`, `0 B` permanent VRAM); `--vision 0` for text-only GGUFs |
| **Engram Graft *(Experimental)*** | **NemoSand** (`NemoChonk-Nano-95B` + DeepSeek-V4.1 196.6B Engram n-gram graft): mmaps original DeepSeek Safetensors `FP8` + `E8M0` tables in place with on-the-fly `Q8_0` row emulation (no 208.9 GB sidecar needed) **or** optional `Q8_0` flat sidecar (`--engram-file`), plus `F16` `W_kv` (`144 MiB`) + gate adapter (`36 KiB`) | Off by default (`0 B` VRAM); hooks block 1/14 wide residual across prefill/decode/speculative verify — see [Experimental Features](#experimental-features-nemosand-nano-95b--deepseek-engram-n-gram-graft) & [`docs/NEMOSAND.md`](docs/NEMOSAND.md) |
| **Refusal Ablation** | Direction GGUF (`--ablate FILE.gguf`, `--ablate-layer`, `--ablate-scale`, `--ablate-default`) | Fused into wide-residual writes (`0` extra launches) |

---

### 4. Meta Muse-Glimmer 1.5 30B (`strata-glimmer`)

- **Engine Code**: [`src/glimmer/`](src/glimmer/) (`glimmer_engine.cu`, `glimmer_gguf.hpp`, `glimmer_model.hpp`, `glimmer_planner.hpp`, `glimmer_main.cpp`). Standalone build with zero llama.cpp/GGML dependencies.
- **Verified Checkpoints**: Unsloth `Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf` (`24.44 GiB`) + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`1.75 GiB`).

| Component Area | Supported Formats & Quantization Types | Implementation / Notes |
| --- | --- | --- |
| **Pack / Loader** | **Direct** GGUF (`--model MODEL.gguf`, `--draft DRAFT.gguf`, `--mmproj PATH`) | Standalone binary, `--gpus 1..8` DP minimax fill-ratio layer partition |
| **Attention & Dense FFN (52 Layers)** | Full 26-type GGUF weight matrix (`is_supported_weight_qtype`): `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q2_0`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4` | Blackwell `NVFP4` load-time pre-repack; optional lossless `RepackR4Block` GPU shadow tiles for `IQ*`; optional CPU FFN offload (`--cpu-ffn`) |
| **Embeddings & LM Head** | GGUF types above + load-time **bit-plane LM head** (`728.6 MiB`) | Hosted on tail GPU (`GPU n_gpus - 1`) with DP headroom accounting |
| **KV Cache (13 Global / 39 SWA)** | Global (`--kv`): `auto`, `fp16`, `q8_0`, `q5_0`, `q4_0`, `q4_1` (Meta QAD asymmetric INT4), `nvfp4`.<br>Local SWA (`--kv-swa`): `auto`, `fp16`, `q8_0` | Supports `--elastic 1`, `--kv-init N`, and disk spill `--kv-spill-dir` |
| **Speculative Drafter** | **DFlash-2** GGUF (`general.architecture="dflash"`, e.g. `Q4_K_M`, `--draft-k 4\|8\|15`) + zero-VRAM **Suffix** (`--suffix auto\|0\|1`) | Cross-GPU tap staging via all-pairs P2P or pinned host bounce |
| **Vision Encoder** | GGUF `--mmproj PATH` | `--vision-mode auto\|cpu\|gpu`, `--mmproj-ram 0\|1` |

---

## Benchmarks

> **Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607)) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya**

### Reference Hardware Rig

All primary 4-GPU numbers below were measured on the same heterogeneous workstation unless noted:
- **GPUs (`40 GiB` total VRAM)**: `2× RTX 3060 12 GB` (`sm_86`, PCIe Gen3 x16) + `2× RTX 5060 8 GB` (`sm_120`, PCIe Gen3 x8)
- **CPUs**: `2× Intel Xeon E5-2680 v4` (28 physical cores / 56 logical threads, **AVX-2 only** — no AVX-512)
- **Host RAM**: `247 GiB DDR4` across 2 NUMA nodes (`VmSwap: 0 kB` verified across all production presets)
- **Storage**: Crucial P3 Plus NVMe SSD

### Master Verified Speeds (Mixed 4× GPU + 2× CPU Rig)

| Model & Quant | Engine & Config | Short / Code Decode | Prose / Math / Reasoning | Medium Context Prefill | Long Context Fresh Prefill | Vision | Highlights & RAM / Swap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **DeepSeek-V4.1-Flash EXL3 `1.60bpw`** (`1M`) | `maya-ds4` (`configs/local/`) | **24.86 tok/s** (`45.6` PF) | **24.89 tok/s** (`44.0` PF) | `21.2K`: **1,101.0 / 23.21 tok/s** (`+23.1%`) | `121.3K`: **1,777.9 tok/s** (**23.99** dec @ `121K`) | **46.6 / 22.80 tok/s** | `93.5K`: **1,663–1,678 tok/s** (`+31%`), `VmSwap: 0 kB` |
| **DeepSeek-V4.1-Flash `UD-Q2_K_XL`** (`1M`, RAM-pin + full FP8 Engram + Tier A) | `maya-ds4` [`ud-q2-k-xl-1m-rampin.json`](configs/ds4/maya-ds4-1214-ud-q2-k-xl-1m-rampin.json) | **24.53–24.85 tok/s** (`warm_code` **25.98–29.71**!) | **28.29–29.75 tok/s** (`T=6` **45–47 tok/s**) | `8.1K`: **724.1–730.3 tok/s** (**27.11–27.51** dec) | `32.3K`: **1,290.5 tok/s** (**`+8.4%`**, **25.37–26.40** dec) | Reused `BF16` ViT (`0 B` dup) | 100% lossless (`own_check` + `CHECK_LEND` 0/650 + `CHECK_SWAPS` 8/8 + `DS4_KV_GROW` **+144 slots / 0 LATE**), `RECENT_SCORE=1`, `EG_IOURING=1`, `DRAFT_PRIOR=0.05`, dual-acc AVX-2+F16C IQ kernels, `NH=2` swaps + SM-pull peers + CE prefetch, `Q8MV_TC=2`/`BF16_TC=1` + `ATTN_OL=1` + `CHUNK_AUTO=1`, `VmSwap: 0 kB` |
| **DeepSeek-V4.1-Flash `UD-Q2_K_XL` (5-GPU 1 Gbps RPC v6+DN2)** (`4× Linux + Win RTX 3080 16 GB`) | `maya-ds4` [`ud-q2-k-xl-1m-rpc37.json`](configs/ds4/maya-ds4-1214-ud-q2-k-xl-1m-rpc37.json) / [`rpc36.json`](configs/ds4/maya-ds4-1214-ud-q2-k-xl-1m-rpc36.json) / [`rpc39.json`](configs/ds4/maya-ds4-1214-ud-q2-k-xl-1m-rpc39.json) | **26.13 code · 27.76 warm_code** (**28.36 avg5 / 27.85 avg6 ATH!**) | **30.95 tok/s** (**all-time reasoning ATH!**) | `8.1K`: **717.5 tok/s** / **32.35 tok/s** dec (**all-time `8K` ATH!**) | `32.3K`: **1,185.3–1,245 tok/s** / **29.93 tok/s** dec (**all-time `32K` ATH!**) · `116K`: **1,850** PF · `349K`: **1,723** PF (**24.72** dec) | Reused `BF16` ViT (`0 B` dup) | 100% lossless: Protocol v2 `TRIM+BF16+IDLE_SETTLE` + **`MAYA_IQ_DN_PAIR=2`** (6-type `DOWN72` `RW=4` GPU kernel) + `L2::evict_first` + `DS4_ROUTE_PRED=1` + boot-prefilled `DS4_DRAFT_RECENT=16` + lossless `DS4_DRAFT_DENSE_Q8=1` (`-529 MB` DSpark VRAM, `96/128` DSpark in VRAM, `86.2 MB` wire), **`-23.0 GiB` Linux RAM** (`part37` 100% WDDM-pinned `-CopyGb 12`), opt-in `DS4_ROUTE_BIAS` / `DS4_ANSWER_ROUTE_BIAS=0` + `part::kTurbo` (off by default — exact routing beats lossy bias on RAM-pinned 5-GPU!), `VmSwap: 0 MiB` |
| **DeepSeek-V4.1-Flash EXL3 `2.9bpw`** (`1M`, Solo 4-GPU RAM-pin + Lossless v4) | `maya-ds4` [`1m-rampin.json`](configs/ds4/maya-ds4-1214-1m-rampin.json) | **20.47–20.59 tok/s** (`warm_code` **23.28**) | **21.90–24.95 tok/s** | `8.1K`: **544.4 tok/s** (**`+27.7%`**, **23.18** dec) · `21.2K`: **749.9** | `32.3K`: **1,112.3 tok/s** (**21.31** dec) · `100K`: **1,365** · `450K`: **1,169.9** (**24.91** dec) | **33.8 / 16.64 tok/s** | `ARENA_THP=0` + `PACKED_INTERLEAVE=2` + `COPY_ROOM=1` + `KV_GROW=1` (**+154 slots / 0 LATE**), `22.03 avg5`, `VmSwap: 0 kB` |
| **DeepSeek-V4.1-Flash EXL3 `2.9bpw` (5-GPU 1 Gbps RPC `part37`)** (`4× Linux + Win RTX 3080 16 GB`) | `maya-ds4` [`2.9bpw-1m-rpc37.json`](configs/ds4/maya-ds4-1214-2.9bpw-1m-rpc37.json) / [`rpc39.json`](configs/ds4/maya-ds4-1214-2.9bpw-1m-rpc39.json) | **20.44 code · 26.05 warm_code** (`+11.9%`, **23.84 avg5** `+8.2%` record!) | **24.46 tok/s** (`+11.7%` vs Solo!) | `8.1K`: **529.1 tok/s** / **26.16 tok/s** dec (**`+12.9%` EXL3 `8K` record!**) | `32.3K`: **1,099.6 tok/s** / **23.67 tok/s** dec (**`+11.1%` vs Solo!**) · `232K`: **1,161.9** PF (**21.61** dec) | Built-in `BF16` ViT | **24.8 GB HF RPC slice** (`L37..39` + `96/128` pre-filled DSpark on RTX 3080 w/ `784 MiB` WDDM headroom), 100% lossless Protocol v2 `TRIM+BF16+IDLE_SETTLE` + `DS4_DRAFT_COST=1` + `DS4_ROUTE_PRED=1`, **`+269` static Linux VRAM experts** (`725 → 994`, `+37%`), **`83.2 MB` wire / `72 ms` send**, **`-20.7 GiB` Linux RAM** (`MinAvail 55.2 GiB`), `kTurbo` A/B confirmed exact routing beats lossy bias (`23.84` vs `23.57`/`23.22`), `VmSwap: 0 MiB` |
| **DeepSeek-V4.1-Flash `UD-IQ3_XXS`** (`1M`) | `maya-ds4` (`--mmap-experts off`) | **17.8 tok/s** | — | — | `248K`: **832.8 tok/s** | — | `474K–888K` ctx: **14.2–15.0 tok/s** |
| **Hy4.1-Flash `Mix-256G`** (`1M`, **SSD-Engram `io_uring`**) | `maya-hy4` [`ssd-engram.json`](configs/hy4/hy41-flash-abliterated-mix256g-1m-ssd-engram.json) | **20.76–21.09 tok/s** (`1-tok cont 77 ms`, **24.21**) | `4K`: **19.95** · `16K`: **24.88** · `32K`: **28.15 tok/s** | Cold `4K`: **445.7 tok/s** (`+39.2%`) · Cold `16K`: **677.3 tok/s** (**1.93×**) | Warm `16K`: **690.3** · Warm `32K`: **728.8–730.9 tok/s** | `0 B` perm VRAM (`4.19M` px) | **100% lossless** (`HY4_Q4X=0`), `~165 GiB` VmLck, `VmSwap: 0 kB` |
| **Hy4.1-Flash `Mix-256G`** (`1M`, **100% RAM-Engram**) | `maya-hy4` [`mix256g-1m.json`](configs/hy4/hy41-flash-abliterated-mix256g-1m.json) | **21.1 tok/s** HTTP (**27.6–29.7** edit) | **20.7 tok/s** Math · **20.8** 512-dec · **18.6** 5.5K reasoning | `pp 4K/8K`: **431.5 / 442.3 tok/s** (zero-copy `495.1`) | `24K` NIAH: **442.6 tok/s** (**4.2×**, `23.0` dec) | `384×384`: **15.5 tok/s** (`0 B` perm VRAM) | `2,750` VRAM slots (`2,850` `spec=0`), `0` NVMe I/O, `208.85 GiB` VmLck |
| **NemoChonk-Nano-95B Full Native `BF16` + `head2`/`NVFP4 GDP`** (`1M` + DFlash2) | `strata-nemochonk` [`nano-1m.json`](configs/nemochonk/nemochonk-nano-1m.json) / [`nvfp4-fast.json`](configs/nemochonk/nemochonk-nano-1m-nvfp4-fast.json) | **59.90–60.01** CLI (`57.44` warmup / `47.49` HTTP `nvfp4`) | **56.21 tok/s** HTTP (`nvfp4`, `+23.8%`!) / **50.98** (`head2` lossless, `+12.3%`) | `8.2K`: **1,184 tok/s** (**56.91** dec `nvfp4`, bit-exact SHA!) | `32.8K`: **1,883 tok/s** (**52.61** dec `nvfp4`, `+13.1%`!) · `N=8`: **126.6 tok/s** agg | `0 B` perm VRAM (lazy or `VISION_CPU=1`) | Lossless `HEAD2=1` (`-357.5 MiB`, `+144` VRAM exp, `0 ULP`) + `ODIRECT=1` (`-55.5 GiB` page cache) + `ROUTE_PRED=1`; opt-in `GDP_NVFP4=1` frees `~2.76 GiB` (`+894` VRAM experts → `6,031/14,336`, `+14.1%` avg dec!), 5-tier Radix + NVMe CRC32C, `VmSwap: 0 kB` |
| **NemoChonk-Nano-95B `FP8` + Waves 1–6 + DFlash2** (`1M`) | `strata-nemochonk` [`dflash2.json`](configs/nemochonk/nemochonk-nano-1m-dflash2.json) | **65.38–67.70 tok/s** CLI (`74.94` LRU; `62.67` HTTP) | **61.81 tok/s** (`temp=1.0, max`) · Base: **53.97** | `10K`: **1,792 tok/s** (`mix2` `4.05s`) | `64K`: **2,999.8** · `106K`: **3,268** · `300K`: **3,342.5 tok/s** | `420×280`: **278.4 / 31.38 tok/s** | `N=2/3/4/8` HTTP: **92.2 / 101.2 / 124.0 / 126.6 tok/s** agg, `0.5%` idle CPU |
| **NemoChonk-Flash-422B `TTGAI` Pruned** (`1M`) | `strata-nemochonk` [`flash-422b-1m.json`](configs/nemochonk/nemochonk-flash-422b-1m.json) | **14.69 tok/s** warm (`~22` suffix copy) | `mix2`/`mix3` wall **-34% / -37%** | `cold512`: **92.1** · `fresh1K`: **117.7** · `mix3`: **188.9 tok/s** | `10K`: **318.7** · `18K`: **560.4 tok/s** · `6-slot`: **27.52** agg | `--vision 1` lazy | `1,450/18,432` VRAM slots, `173.3 GiB` RSS, `VmSwap: 0 kB` |
| **TernaryNet T-NemoChonk-422B GGUF** (`1M` + Wave 7 MTP) | `strata-nemochonk` [`ternary-mtp.json`](configs/nemochonk/nemochonk-ternary-flash-422b-1m-mtp.json) | **29.02–30.97 tok/s** CLI (**31.38** warm HTTP; **34.34** suffix) | **28.43 tok/s** CLI (`25.47` HTTP `temp=1.0, max`) | `pp 512`: **125.9 tok/s** (plain `23.55` dec, `90.9%` hit) | `1M` MTP: **+43–46%** vs plain `21.17` | Text-only (`--vision 0`) | `120.6 GiB` host (`PIN_HOST=1`), `2,221/18,944` VRAM slots, `VmSwap: 0 kB` |
| **Muse-Glimmer 1.5 30B `UD-Q6_K_XL`** (`strata-glimmer` / `llama.cpp`) | `strata-glimmer` (`--gpus 4`) / `llama.cpp` | `glimmer`: **43.59** · `llama -sm layer`: **46.16 tok/s** (`q4_0` @ `524K`) | `4K`: **439.8 / 38.62** (`llama -sm tensor`: **834.4 / 49.57**) | `32K`: **463.9 / 36.50** (`llama tensor`: **882.5 / 49.67**) | `128K`: **384.6 / 26.64** (`llama tensor`: **732.6 / 59.86**); `llama layer 524K f16`: **161.1 / 33.35** | `--mmproj` supported | `27.3–29.3 GiB` VRAM; `llama -sm layer` fits up to **`851,968`** (`q4_0`, **45.90 tok/s**) 100% on GPU |

### DeepSeek-V4.1-Flash Visual Benchmark Charts (Quant Size, Speed, Prefills & Winning Flags)

> All charts below are generated directly from verified measurements on this rig by [`tools/ds4/gen_ds4_graphs.py`](tools/ds4/gen_ds4_graphs.py).  
> **Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607)) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya**

#### 1. DeepSeek-V4.1-Flash Quants: Weight Size vs Decode Speed & Exact Winning Flags
![DeepSeek-V4.1-Flash Quant Size, Speed & Winning Flags](docs/ds4-quant-overview.svg)

#### 2. DeepSeek-V4.1-Flash Prefill Scaling: Short Prompts (`78–3K`) & Medium/Long Context (`8.1K–450K`)
![DeepSeek-V4.1-Flash Short, Medium & Long Prefill Scaling](docs/ds4-prefill-short-long.svg)

#### 3. `UD-Q2_K_XL` Optimization Journey (`M0` → Solo Tier A → 5-GPU RPC v6) & Verify Round Latency (`T=1..6`)
![DeepSeek-V4.1-Flash UD-Q2_K_XL Optimization Journey](docs/ds4-q2kxl-evolution.svg)

#### 4. 5-GPU 1 Gbps Ethernet RPC (`Linux 4× GPU + Windows RTX 3080 16 GB`) & Protocol v2 Wire Compression
![DeepSeek-V4.1-Flash 5-GPU 1 Gbps Ethernet RPC & Protocol v2](docs/ds4-5gpu-rpc-benchmarks.svg)

### Detailed Benchmark Reports & Progress Charts

- **DeepSeek-V4.1-Flash (`UD-Q2_K_XL` & `EXL3 2.9bpw`) 5-GPU 1 Gbps RPC (`RTX 3080 16 GB`), Protocol v2 & Lossless Tier A Report (`2026-12-30`–`2027-01-01`)**: [docs/benchmarks/2026-12-30-ds4-rpc-rtx3080-and-tierA.md](docs/benchmarks/2026-12-30-ds4-rpc-rtx3080-and-tierA.md) · **Setup & Weight Download Guide**: [docs/DS4-RPC-GUIDE.md](docs/DS4-RPC-GUIDE.md) · **Pre-Sliced ~25 GB HF Packs**: [`UD-Q2_K_XL-RPC-Part37`](https://huggingface.co/gopi87/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-RPC-Part37) (`25.8 GB`) & [`EXL3-2.9bpw-RPC-Part37`](https://huggingface.co/gopi87/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw-RPC-Part37) (`24.8 GB`) (**ALL-TIME REPO RECORDS** on `part37` Protocol v2 `TRIM+BF16+IDLE_SETTLE` + **`MAYA_IQ_DN_PAIR=2`** + `DS4_ROUTE_PRED=1` + boot-prefilled `DS4_DRAFT_RECENT=16`: **`UD-Q2_K_XL` `v6+DN2`**: **`28.36 avg5` / `27.85 avg6` ATH**, **`30.95 tok/s`** reasoning ATH, **`32.35 tok/s`** @ `8.1K` (`716.5–717.5 PF`), **`29.93 tok/s`** @ `32.3K`, `DS4_DRAFT_DENSE_Q8=1` `-529 MB`, `86.2 MB` wire, `-23.0 GiB` Linux RAM; **`EXL3 2.9bpw` `part37`**: **`26.16 tok/s`** @ `8.1K` [`+12.9%`, `529.1 PF`], **`26.05 tok/s`** warm code [`+11.9%`], **`24.46 tok/s`** reasoning [`+11.7%`], **`23.67 tok/s`** @ `32.3K` [`+11.1%`, `1,099.6 PF`], **`23.84 avg5`** [`+8.2%` over Solo `22.03`!], `+269` static Linux VRAM experts, `83.2 MB` wire, `-20.7 GiB` Linux RAM, `VmSwap=0`; Solo 4-GPU Tier A: `UD-Q2_K_XL` `1,290.5 tok/s` @ `32.3K`, `EXL3 2.9bpw` `v4` `544.4` @ `8.1K` / `1,112.3` @ `32.3K`)
- **Math, Kernel & Systems Inference Optimization Roadmap (`2026-12-29`)**: [docs/research/2026-12-29-math-inference-optimization-roadmap.md](docs/research/2026-12-29-math-inference-optimization-roadmap.md) (16 ranked 2025–2026 optimizations across all 4 engines with verified license audit: `DS4_ARENA_THP=1`, `DS4_KV_GROW=1` on RAM-pinned GGUF+`LEND=3`, lossless draft-only `DS4_DRAFT_PRIOR`/`DS4_DRAFT_RESIDENT_SKIP_W`, `HybriMoE`/`FineMoE` `DS4_RECENT_SCORE=1`, zero-syscall `io_uring` `READ_FIXED`/`REGISTER_FILES`/`SQPOLL`, `EVICT`+`Sequoia` mini-tree verify, `DFloat11`, `sm_120` `MXFP4` Tensor Cores, `TurboQuant` 3-bit KV)
- **DeepSeek-V4.1-Flash `UD-Q2_K_XL` Lossless EXL3-Parity & Phase 3 Tuning Report (`2026-12-29`)**: [docs/benchmarks/2026-12-29-ds4-ud-q2kxl-parity.md](docs/benchmarks/2026-12-29-ds4-ud-q2kxl-parity.md) (`LEND=3` + `RECENT=32` + dual-acc AVX-2+F16C IQ kernels + `NH=2` direct swaps + SM-pull peers + CE Prefetch `MIN_TOK=2` + `Q8MV_TC=2`/`BF16_TC=1` + `ATTN_OL=1`/`LATE_POST=1` + `PUB_FOLD=1`/`ROUTE_WARP=1`/`HC_MIX_SPLIT=1` + `CHUNK_AUTO=1`/`FAT_RING=4096`: `+24.0%` avg5 decode to **`26.04 tok/s`** [peak **`28.71`**], beats `EXL3 2.9bpw` by `+15.1%` to `+20.7%` decode & **`+61–70%` 8.1K prefill** [`686.8–722.9 tok/s` @ 8.1K, `1,196.4–1,214.3 tok/s` @ 32.3K], `VmSwap=0 MiB`)
- **3-Model Opt-In Flag + HorizonKV (`WHT-4`) A/B Research (`2026-12-28`)**: [docs/benchmarks/2026-12-28-fastmaya-opt-ab.md](docs/benchmarks/2026-12-28-fastmaya-opt-ab.md) (NemoChonk-Nano-95B **HKV `WHT-4` KV**: `10.00 → 3.09 GiB` KV VRAM, `+2,306` VRAM experts, **`+22.7%` 8.2K PF (`1,392.7 tok/s`)**, **`+10.9%` dec (`58.08 tok/s`)**, bit-identical 128-tok SHA, beats FP8 too; Hy4.1-Flash SSD-Engram `+7.1%` code / `+13.3%` post-7.7K dec; DeepSeek-V4.1-Flash `2.9bpw` `+6.5%` reasoning to **`24.95 tok/s`**; `VmSwap=0 MiB`)
- **DeepSeek-V4.1-Flash**: [docs/DS4-WORK.md](docs/DS4-WORK.md) · [docs/PREFILL-FIX.md](docs/PREFILL-FIX.md) · [docs/DS4-EXPERT-CACHE-PREFETCH.md](docs/DS4-EXPERT-CACHE-PREFETCH.md) · [docs/DS4-SPEED-OPT.md](docs/DS4-SPEED-OPT.md) · [docs/prefill-progress.svg](docs/prefill-progress.svg)
- **Hy4.1-Flash (`Mix-256G`)**: [docs/HY4.md](docs/HY4.md) (100% RAM-Engram vs `io_uring` SSD-Engram `677–731 tok/s` prefill progression & hardware ceiling analysis)
- **Mistral 5 NemoChonk**: [docs/NEMOCHONK.md](docs/NEMOCHONK.md) · [docs/NEMOCHONK-PROGRESS.md](docs/NEMOCHONK-PROGRESS.md) · [docs/nemochonk-progress.svg](docs/nemochonk-progress.svg) · [docs/NEMOCHONK-FLASH-PROGRESS.md](docs/NEMOCHONK-FLASH-PROGRESS.md) · [docs/nemochonk-flash-progress.svg](docs/nemochonk-flash-progress.svg) · [2× RTX 3090 Report](docs/benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md)
- **Meta Muse-Glimmer 1.5 30B**: [docs/GLIMMER.md](docs/GLIMMER.md) (`strata-glimmer` 4K–512K sweep & `llama.cpp` `-sm layer`/`-sm tensor` KV sweeps up to `832K`)

---

## Flags & Environment Variables

Every engine optimization is controlled via CLI flags or opt-in environment variables so upstream defaults remain preserved when unset.

### 1. Web Server & API Wrapper (`serve/server.py`)

| Flag / Env | Default | Purpose |
| --- | --- | --- |
| `--engine maya\|strata\|nemochonk\|mock` | `mock` | Select backend (`maya` for `maya-ds4`/`maya-hy4`/`strata-glimmer`; `nemochonk` hands off to `strata-nemochonk`) |
| `--config PATH` | — | Model JSON preset (e.g. `configs/ds4/...`, `configs/hy4/...`, `configs/nemochonk/...`) |
| `--host ADDR` / `--port N` | `127.0.0.1` / `8095` | HTTP bind address and port (launch scripts pass `--port 8080`) |
| `--gpu CSV` | from config | Override GPU indices (`0,1,2,3`) |
| `--open` | off | Open the FastMaya Web UI automatically once READY |
| `--idle-unload SECONDS` | off | Unload the engine after inactivity to free VRAM |
| `MAYA_SERVER_LOG=0\|PATH` | config `"log"` | Tee server + engine logs to `logs/<preset>.log` (`0` = terminal only) |
| `MAYA_SAVINGS_PATH=PATH\|off` | `token-savings.json` | Override or disable token usage & API-savings ledger |

---

### 2. DeepSeek-V4.1-Flash (`maya-ds4`)

#### CLI Flags (`maya-ds4`)
| Flag | Typical Value | Purpose |
| --- | --- | --- |
| `--pack DIR` | `<model>/maya-ds4` | Zero-copy pack directory from `tools/ds4/pack.py` or `pack_gguf.py` |
| `--gpus CSV` | `0,1,2,3` | CUDA device order |
| `--max-context N` | `1048576` | Max KV context length (up to `1M`) |
| `--reserve-mib N` / `--reserve-pct CSV` | `300` (`1.60bpw`) / `450` (`2.9bpw`) | Free VRAM margin kept on each GPU |
| `--prefill-chunk N`, `--prefill-chunk-max CSV` | `8384` | Max prompt prefill chunk size (scalar or per-GPU max list) |
| `--mmap-experts on\|off\|auto`, `--ram-resident` | `off` (RAM-pin) | `off` copies experts into anonymous RAM for `0`-stall decode & prefill; `--ram-resident` keeps full model in RAM |
| `--cpu-threads N` | `38` | AVX-2 / `ggml-cpu` cold-expert worker threads |
| `--tp N` | `1` | Tensor-parallel group size (`1` = layer split) |
| `--expert-profile FILE\|none`, `--profile-readonly` | `data/expert-profile-*.bin` | Preload hot experts and optionally keep profile read-only |
| `--drafter dspark\|dfly2\|off`, `--dspark-conf F` | `dspark`, `0.45` / `0.60` | Speculative drafter selection and confidence floor |
| `--suffix-draft N` | auto | Suffix lookup speculative draft window |
| `--vision on\|off` | `on` | Enable built-in BF16 vision tower |
| `--ablate FILE.gguf`, `--ablate-layer N`, `--ablate-scale F`, `--ablate-default on\|off` | `off` | Refusal-direction ablation (toggled per request) |
| `--parallel N` | `1..N` | Concurrent request slots in `--serve` mode |
| `--ssd-cache GB\|auto\|off`, `--ssd-policy lru\|lfu` | `off` | Opt-in RAM store for in-place SSD experts |

#### Key Environment Variables (`DS4_*` / `MAYA_*`)
| Env Variable | Typical (`1.60bpw` / `2.9bpw`) | Purpose |
| --- | --- | --- |
| `DS4_SPLIT` | `4,6,6,5,8@0,2@1,1@2,8@3` / `5,5,5,6,5@0,3@1,3@2,8@3` | Asymmetric YOCO Pass-1 + Pass-2 layer placement across mixed GPUs |
| `DS4_EXL3_STREAM` | `2` / `2` | `1`: owner pull only; `2`: owner + lock-free peer GPU streaming for both EXL3 (`NH=1`) and RAM-pinned GGUF (`NH=2` segmented SM-pull, `CE=0`, `LAZY=1`; upstream [`#1780`](https://github.com/mw00/project-maya/pull/1780)) |
| `DS4_EXL3_STREAM_AUTO` / `DS4_EXL3_STREAM_CE` | `1` / `0` | `%globaltimer` EMA auto-scheduler (`1`); `CE=0` SM warp pull (recommended for stability & `NH=2` segmented GGUF peer pull) or `CE=1` async Copy Engine DMA |
| `DS4_EXL3_STREAM_PEER_MAX` | `2,2,2,2` / `2,1,1,2` / `1,1,1,1` | Max streamed experts per peer GPU per window (scalar or per-GPU CSV, up to `kPeerSlots=4`; `1,1,1,1` for `UD-Q2_K_XL` `NH=2`) |
| `DS4_EXL3_STREAM_OWNER_OVH_MS`, `DS4_EXL3_STREAM_PEER_OVH_MS`, `DS4_EXL3_STREAM_CPU_MS` | `0.25`, `0.08–0.15`, `0.20–0.41` | Cost-model per-owner / per-peer dispatch overhead bias & initial CPU expert-unit hint (ms) before EMA warms up |
| `DS4_EXL3_PREFETCH`, `DS4_EXL3_LEND`, `DS4_EXL3_LEND_AUTO`, `DS4_EXL3_DIRECT_SWAPS` | `2,1,1,2`, `3`, `1`, `1` | Ping-pong Copy Engine prefetch, unified `Dev::tail` lending (`2`/`3`), auto per-GPU recent floor ([`#1736`](https://github.com/mw00/project-maya/pull/1736)), and `NH=1/2` zero-copy async static swaps (`DIRECT_SWAPS=1`) |
| `DS4_RING_MB`, `DS4_ATTN_SLAB_MB`, `DS4_W16_MB` | `512,512,384,512` / `320,384,384,320` | Per-GPU H2D staging ring, attention slab, and FP16 weight workspace MiB |
| `DS4_X3_FAT_ROWS`, `DS4_STREAM_COALESCE`, `DS4_TAIL_PREFILL` | `64`, `1`, `1` | Fat-batch `cublasGemmEx` EXL3 prefill threshold, coalesced `NH==1` H2D DMA, and decoder-tail prompt lending |
| `DS4_ENGRAM_CACHE_MB`, `DS4_ENGRAM_PREFETCH`, `DS4_ENGRAM_RAM`, `DS4_REQUIRE_ALL_RAM` | `20480`, `1`, `0`/`1`, `0`/`1` | Lazy Engram row cache MiB, multi-GPU async Engram prefetch, full RAM Engram, and strict all-RAM guard |
| `MAYA_DS4_PREFILL_CPU`, `DS4_PREFILL_CPU_SORT`, `DS4_PREFILL_CPU_CHEAP`, `DS4_PREFILL_CPU_MAX_T`, `DS4_CHUNK_MIN` | `1`, `1`, `1`, `4096`, `64` | Adaptive CPU+GPU prompt expert offload, profile-sorted / lowest-row selection, chunk cap (`4096` default), and short-prompt routing (`64–511` tok) |
| `DS4_YOCO_MIN`, `DS4_YOCO_CUT_ROWS`, `DS4_SPLIT_CYCLIC` | `1`, `1`, `1` | Intra-chunk YOCO cut below 1152 tokens and cyclic wrap-back layer split ([`#1739`](https://github.com/mw00/project-maya/pull/1739)) |
| `DS4_PACKED_INTERLEAVE`, `DS4_MBIND_BIND`, `DS4_COPY_NUMA` | `1` or `3`, `1`, `1` | Dual-socket NUMA interleaving / strict `MPOL_BIND` ([`#1738`](https://github.com/mw00/project-maya/pull/1738)) & NUMA-aware copy pinning |
| `MAYA_EXL3_AVX2_SHUF`, `DS4_CPU_W16` | `1`, `1` | Bit-exact AVX-2 `half_span` fold ([`#1799`](https://github.com/mw00/project-maya/pull/1799)) + Broadwell `W16` CPU tile (`-20%` to `-24%` latency) |
| `DS4_TP_SHARES`, `DS4_TP_MIXED`, `DS4_LANE_ALL_NODES`, `MAYA_DS4_TPS`, `MAYA_DS4_TPS_VRAM_OVERLAP` | optional | Uneven 128-aligned EXL3 TP slicing, cross-node CPU lanes, and `TP=4` TPS with VRAM overlap |
| `MAYA_DS4_KV_GROW`, `MAYA_DS4_DRAFT_VRAM`, `DS4_RECENT` | `1`, `64` / `32` / `all`, `32` | Growable KV cache (port [`#1615`](https://github.com/mw00/project-maya/pull/1615)), drafter VRAM reserve (`all` prioritizes every DSpark expert in VRAM), and recent expert floor |
| `DS4_DRAFT_SHORTLIST`, `DS4_MARKOV_MARGIN` | opt-in (`0` / `12.0`) | Pruned Markov rescoring (`12.0` skips >99% of low-logit rows, 100% lossless); `DS4_DRAFT_SHORTLIST` is experimental (DeepSeek's BPE vocab puts common tokens >65K — keep unset for max DSpark acceptance) |
| `DS4_EXL3_STREAM_FP16`, `DS4_EXL3_STREAM_SAIL`, `DS4_MAILBOX` | opt-in (`1`, `1`, `0`) | Verified winners: FP16 peer→host writeback (2× less PCIe) + live startup PCIe H2D `sail()` (`+6.5%` reasoning decode to `24.95 tok/s`, `+2.6%` @ `8.1K`); `DS4_MAILBOX=1` is opt-in for CUDA-Graph decode |
| `DS4_HUSH`, `DS4_AUTO_THREADS`, `DS4_CPU_GATE_CUT` | opt-in (`1`, `1`, `0.0`) | Foreground NVMe I/O priority gate (`HUSH`), startup DDR-saturation CPU thread auto-benchmark, and opt-in SwiGLU band-skip (`0.0` = 100% lossless) |
| `MAYA_IQ_DN_PAIR`, `DS4_IQ2XXS_FAST`, `DS4_LUT_WIDE` | opt-in (`2`, `0`, `1`) | `MAYA_IQ_DN_PAIR=2`: 100% bit-exact `RW=4` / 8-lanes-per-row GPU `down_kernel` (`DOWN72`, zero tail idle on `n_ff=2304`) across all 6 DeepSeek types (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q2_K`, `NE=1..8` — **`28.36 avg5` / `30.95` reasoning / `32.34 @ 8.1K` / `1,185 PF` @ `32.3K` ATH!**; `=1` limits to `IQ3_XXS`/`IQ3_S`); `DS4_IQ2XXS_FAST=0` uses the faster built-in Broadwell AVX-2+F16C `iq2v v4` kernel; `DS4_LUT_WIDE=1` enables 64-row WIDE LUT GEMV for `IQ1_S` |
| `DS4_ROUTE_BIAS`, `DS4_ROUTE_BIAS_ROWS`, `DS4_OFFVRAM_SKIP_W`, `DS4_OFFVRAM_SKIP_ROWS`, `DS4_ANSWER_ROUTE_BIAS` | opt-in (`0` = exact) | Delta 1.0-inspired opt-in Turbo routing (all off by default so 100% lossless exact mode is untouched; mirrored live over 5-GPU RPC via `part::kTurbo` and overridable per-request via `"route_bias"` in API JSON). `OFFVRAM_SKIP` only skips light CPU-lane picks (never free VRAM experts); `ANSWER_ROUTE_BIAS=0.0` flips automatically to exact routing after `</think>`. Best for low-RAM/SSD setups (`--mmap-experts on`); on RAM-pinned 5-GPU rigs, 100% exact routing beats lossy bias due to higher DSpark acceptance (`88–97%` vs `74–76%`). |
| `DS4_Q8MV_TC`, `DS4_BF16_TC`, `DS4_HC_STREAM`, `MAYA_DS4_ATTN_OL` | opt-in (`2`, `1`, `0`, `1`) | Bit-exact Ampere/Blackwell (`sm_80+`) INT8/BF16 TensorCore dense GEMVs for GGUF `Q8_0`/`BF16` attention & shared experts (`T=2..16`), plus `DS4_HC_STREAM=0` + `MAYA_DS4_ATTN_OL=1` KV/indexer overlap (also activates `DS4_LATE_POST=1` on 39/40 layers) |
| `DS4_PUB_FOLD`, `DS4_ROUTE_WARP`, `DS4_HC_MIX_SPLIT`, `DS4_EXL3_PREFETCH_MIN_TOK` | opt-in (`1`, `1`, `1`, `2`) | Eliminates 120 GPU kernel launches/round (`PUB_FOLD=1` + `HC_MIX_SPLIT=1`) + warp top-k (`ROUTE_WARP=1`) + multi-token prefetch filter (`MIN_TOK=2`, raising hit precision `48.9% → 60.2%`) |
| `DS4_CHUNK_AUTO`, `DS4_CHUNK_PER_GROUP`, `DS4_CHUNK_AUTO_MIN`, `DS4_FAT_RING` | opt-in (`1`, `1`, `1024`, `4096`) | 4-GPU pipeline auto-chunking (`8.1K` PF `+42% to +50%`: `482.6 → 686.8–722.9 tok/s`) + chunk-size-gated FP16 TensorCore GEMMs for streamed prompt experts (`DS4_FAT_RING=4096`: `32.3K` PF `1,196–1,214 tok/s`, `-50%` PCIe traffic) |
| `DS4_HKV_RESIDUAL`, `DS4_INDEX_TC` | opt-in (`0.0`/`1.0`, `1`) | HorizonKV-adapted Absorbed MLA Zero-Drop Latent Moment Residual (`0 B` extra KV cache, `162.7×` RMSE reduction vs hard top-K drop, rewind self-healing) + INT8 Tensor Core DSA Indexer (`430.1 pf tok/s` @ `8.1K`, `83.2%` draft acceptance) |
| `DS4_ARENA_THP`, `DS4_DRAFT_PRIOR`, `DS4_DRAFT_RESIDENT_SKIP_W` / `_TOPK` | opt-in (`0`, `0`, `0`) | **100% lossless** Tier 0/1 flags: `DS4_ARENA_THP=1` enables 2 MiB THP hugepages on the RAM-pinned expert arena (512× Broadwell STLB reach); `DS4_DRAFT_PRIOR=<f>` and `DS4_DRAFT_RESIDENT_SKIP_W`/`_TOPK` apply resident-expert preference/budgeting **strictly inside DSpark drafter blocks (`l.mtp`)** while keeping target trunk verification bit-exact |
| `DS4_RECENT_SCORE`, `DS4_RECENT_SCORE_ADMIT`, `DS4_EG_IOURING`, `DS4_EG_IOURING_QD`, `DS4_EG_IOURING_SQPOLL` | opt-in (`0`, `0.85`, `0`, `32`, `0`) | **100% lossless** cache & storage upgrades: `DS4_RECENT_SCORE=1\|2` enables HybriMoE/FineMoE decaying routing-weight × frequency eviction + admission guard on `DS4_RECENT` + `DS4_KV_GROW` slots (now also supported on RAM-copied GGUF + `DS4_EXL3_LEND=3`); `DS4_EG_IOURING=1` enables per-worker bounded-QD Linux `io_uring` (`IORING_OP_READ_FIXED`) for NVMe Engram reads |
| `DS4_POOL_TRIM`, `DS4_POOL_BF16`, `DS4_POOL_IDLE_SETTLE`, `DS4_POOL_PIPESPEC` | `1`, opt-in (`1` in `rpc37`), `1`, opt-in (`0`) | 5-GPU 1 Gbps RPC Protocol v2 & overlap: `TRIM=1` omits dead `cand`/`topk`/`ik` (bit-exact, `-10.2%` wire); `BF16=1` packs hand-off `h` + front taps as BF16 (`-53.3%`/row, `87 MB` wire, **`27.98 tok/s`** avg5 / **`29.58 tok/s`** @ 32.3K record); `IDLE_SETTLE=1` maps finished remote recent-slot fills during front pass; `PIPESPEC=1` overlaps speculative front `L0..K-1` (`PACE=1` `1.29 ms/abort`, `28.01 tok/s` @ `32.3K`, guards n-gram `Lookup` windows `T > 6`) |
| `DS4_ROUTE_PRED`, `DS4_DRAFT_RECENT`, `DS4_RECENT_PREFILL`, `DS4_DRAFT_DENSE_Q8`, `DS4_HEAD2`, `DS4_TOPICS_FILE` | `1`, `8` (`16` Win), `1`, `1`, opt-in (`0`), opt-in | **100% lossless** placement/drafter/head upgrades: `ROUTE_PRED=1` (online/WMP1 cross-layer prefetch), `DRAFT_RECENT` (dynamic DSpark LRU slots), `RECENT_PREFILL=1` (boot-time profile pre-fill), `DRAFT_DENSE_Q8=1` (quantizes DSpark's `1.13 GB` BF16 dense matrices to `Q8_0` at load: `-529 MB` VRAM + INT8 TC `Q8MV_TC=2`, **`32.35 tok/s` @ 8.1K / `29.93 tok/s` @ 32.3K**!), `HEAD2=1` (12.25 bpw 0-ULP BF16 head), `TOPICS_FILE` (`NCTOPIC1`), plus always-on `sm_80+` `L2::evict_first` PTX hints |

---

### 3. Hy4.1-Flash (`maya-hy4`)

#### CLI Flags (`maya-hy4`)
| Flag | Typical Value | Purpose |
| --- | --- | --- |
| `--pack DIR` | `<model>/maya-hy4` | Zero-copy GGUF pack from `tools/hy4/pack_gguf.py` |
| `--max-context N` | `1048576` | Max KV context length (`1M`) |
| `--chunk N\|auto` | `4096` | Prompt prefill chunk size |
| `--kv auto\|f16\|q8\|wht4` | `q8` (or `wht4`) | Latent KV cache format (`q8` = `672 B/row`; HorizonKV `wht4` = `400 B/row`, saves `2.86 GB` VRAM @ `1M` -> `+435` permanent VRAM experts!) |
| `--kv-streaming on\|off\|auto`, `--kv-spill on\|off\|auto` | `off` | Host RAM KV streaming or NVMe spill (`--kv-spill-dir DIR`) |
| `--layer-split CSV\|auto`, `--main-gpu ID`, `--tp N\|auto` | `13,22,30`, `3`, `1` | Explicit layer split across 4 GPUs (`0–12 / 13–21 / 22–29 / 30–41`) |
| `--reserve-gb F[,F...]` | `0.35` | Per-GPU VRAM reserve floor in GiB |
| `--mmap-experts on\|off` | `off` | Direct private anonymous 2 MiB THP `mlock`'d NUMA-local expert slabs |
| `--ram-engram` / `--engram-nvme-gb GB` / `--pin-engram-gb GB` | `--ram-engram` or omitted (SSD) | Load 100% Engram (`47.52 GB`) into THP RAM, or stream from NVMe SSD |
| `--cpu-threads N` | `27` | 2-barrier fused AVX-2 CPU lane threads |
| `--dfly2` / `--mtp` / `--drafting auto\|on\|off\|mtp\|dfly2` | `--dfly2` | Select speculative drafter |
| `--draft N`, `--draft-floor F`, `--lookup on\|off` | `7`, `0.55`, `on` | DFly2.1 draft length, confidence floor, and suffix copy lookup |
| `--vision on\|off` | `on` | Host-resident `mmproj` vision encoder (`0 B` perm VRAM) |

#### Key Environment Variables (`HY4_*`)
| Env Variable | RAM-Engram / SSD-Engram | Purpose |
| --- | --- | --- |
| `HY4_Q4X` | `0` / `0` | **`0` = 100% lossless checkpoint weights** (no lossy Q4 expert re-quantization) |
| `HY4_RAM_ENGRAM`, `HY4_EG_FAST`, `HY4_EG_QD`, `HY4_EG_IOURING_FIXED`, `HY4_EG_SQPOLL` | `1, 0, -` / `0, 1, 64` | Full RAM Engram vs async sorted/dedup `io_uring` SSD-Engram pipeline (`84×` lower await); opt-in `HY4_EG_IOURING_FIXED=1` enables `IORING_REGISTER_BUFFERS` (`READ_FIXED`) + `IORING_REGISTER_FILES` (`FIXED_FILE`), and `HY4_EG_SQPOLL=1` enables kernel SQ polling (graceful fallback on `EPERM`) |
| `HY4_RAM_CUDA_REG`, `HY4_SLIM_ARENA` | `0, 0` / `1, 1` | `SLIM_ARENA=1` reclaims `~327 MB/GPU` to unlock `RAM_CUDA_REG=1` 41/41-layer zero-copy DMA |
| `HY4_PP_NUMA`, `HY4_PREFILL_SPLIT`, `HY4_PREFILL_PEERS`, `HY4_PFS_WIRE16` | `0, 1, 1, 0` / `1, 1, 1, 1` | 2-stage ping-pong GPU-stealing NUMA prefill (`677–731 tok/s`) with 16-bit peer wire |
| `HY4_DECODE_PEERS`, `HY4_SHORT_WIN_MAX` | `0, -` / `1, 64` | Cost-balanced zero-copy peer-GPU decode offload + continuation-scoped micro-windows |
| `HY4_KV_GROW`, `HY4_ARENA_BORROW`, `HY4_AB_LIVE` | `1, 1, 2` / `1, 1, 2` | 100% unified lending/borrowing (prompt arena + 12 KV & `l.pooled` tails + DFly2.1 `w_arena`) |
| `HY4_ATTN_TC`, `HY4_ATTN_FLASH`, `HY4_SWA_FLASH`, `HY4_ATTN_SUB`, `HY4_FAT_ROWS` | `1, 1, 0, 512, 32` / `1, 1, 1, 512, 32` | Tensor-Core Q8 KV decode (`1.4×`), single-pass Flash prompt attention (`O(1)` vs ctx), sub-batch size, and fat-batch `cuBLAS` threshold |
| `HY4_DRAFT_OPT`, `HY4_DRAFT_ALPHA` | `1, 0.30` | Optimal-stopping multi-GPU DFly2.1 |
| `HY4_RESERVE_GB` | `0.35,0.25,0.22,0.22` / `0.55,0.50,0.50,0.50` | Fine-grained per-GPU VRAM reserve in GiB |
| `HY4_HOT`, `HY4_HOT_FILE`, `HY4_PIN_REQUIRE`, `HY4_DROP_DENSE_CACHE` | `1`, path, `1`, `1` | Persistent hot-expert profile, strict THP `mlock`, and dense file-cache eviction |
| `HY4_EG_LRU_MB`, `HY4_HUSH`, `HY4_DRAFT_SHORTLIST` | opt-in (`2048`, `1`, `0`) | Verified winners: 4-way sharded fixed-RAM hot-row LRU cache for SSD-Engram (`+7.1%` code, `+13.3%` post-7.7K dec, `-14.9%` TTFT) + foreground NVMe `HUSH` gate; keep `HY4_DRAFT_SHORTLIST` unset on non-freq-sorted BPE vocabs |
| `HY4_AUTO_THREADS`, `HY4_CPU_GATE_CUT` | opt-in (`1`, `0.0`) | Startup DDR-saturation CPU thread auto-benchmark and opt-in SwiGLU gate-sparsity pruning (`0.0` = 100% lossless) |
| `HY4_IQ2XXS_FAST`, `HY4_LUT_WIDE` | opt-in (`1`, `1`) | Branchless AVX-2 `IQ2_XXS` `N=1..4` multi-token dot & AVX-2 `vpshufb` 64-row WIDE LUT GEMV for `IQ1_S` GGUF experts |
| `HY4_KV_WHT4` | opt-in (`1`) | Enables HorizonKV-adapted RHT-512 + Lloyd-Max 4-bit latent KV (`400 B/row` vs `672 B` Q8; **`+435` permanent VRAM experts**, **`22.86 tok/s`** post-`7.7K` decode = `+19.7%` vs baseline / `+5.7%` vs Q8, `40.2%` hit rate) |

---

### 4. Mistral 5 NemoChonk (`strata-nemochonk`)

#### CLI Flags (`strata-nemochonk`)
| Flag | Typical Value | Purpose |
| --- | --- | --- |
| `--model PATH` | Safetensors dir or GGUF dir/file | Auto-detects Nano-95B, Flash-422B, and TernaryNet `mistral-large5` |
| `--gpu-ids CSV` / `--gpus N` / `--splits CSV` | `2,3,0,1` & `9,12,13,6` (Nano BF16) · `2,1,0,3` & `11,10,14,17` (Flash) | Multi-GPU order and explicit per-GPU block counts (`1..8` GPUs) |
| `--peer-device ID`, `--peer-direct 0\|1` | optional (`--gpus 1`) | Asymmetric 2-GPU peer experts with direct hardware PCIe flag signaling |
| `--ctx N`, `--chunk N`, `--parallel N`, `--kv-pool-tokens N` | `1048576`, `4096`, `8` | Context length, prefill chunk, concurrent paged-KV slots (`1..16`) |
| `--kv-fp8 0\|1`, `--kv-wht4 0\|1`, `--dense-fp8 0\|1`, `--head-fp8 -1\|0\|1` | `0,0,0,0` (Nano BF16) / `1,0,1,-1` (FP8) / `0,1,0,0` (HKV WHT-4) | Precision control for DSA KV/indexer (`--kv-wht4 1` compresses K/V via HorizonKV RHT+Lloyd-Max 4-bit: `10.00 → 3.09 GiB` @ 1M, freeing `+6.91 GiB` for extra VRAM MoE experts), dense linears, and LM head |
| `--borrow 0\|1`, `--promote N`, `--eprof 0\|1`, `--vram-reserve-gb F` | `1`, `4` (Nano/Ternary) or `0` (Flash/lowram), `1`, `0.25` | Tail borrowing for prefill workspace, Aged-LFU promotion threshold, `.nc_eprof` preload |
| `--spec auto\|suffix\|mtp\|none`, `--lookup-max-t N`, `--spec-max N` | `auto`, `16`, `15` | Unified lossless greedy + Leviathan stochastic verification |
| `--dflash2 DIR`, `--dflash2-depth N`, `--dflash2-fp8 -1\|0\|1`, `--dflash2-cb-q4 -1\|0\|1`, `--dflash2-l4-ctx N` | depth `1–2`, `l4-ctx 32768` | TensorFold DFlash2 drafter options |
| `--mtp 0\|1`, `--mtp-dir PATH`, `--mtp-depth K` | `0` (default) or `1` (Ternary MTP) | Built-in or external Safetensors/GGUF MTP draft head |
| `--vision 0\|1`, `--image PATH` | `1` (`0` on text-only GGUF) | Built-in 30L Pixtral ViT (lazy host load) |
| `--ablate FILE`, `--ablate-layer N`, `--ablate-scale F`, `--ablate-default on\|off` | optional | Refusal-direction ablation |
| `--engram-ds-dir DIR`, `--engram-adapter DIR`, `--engram-tokenizer DIR`, `--engram-file PATH`, `--engram-tekken PATH`, `--engram-self-test` | off (experimental) | **NemoSand** experimental cross-model DeepSeek-V4.1 Engram n-gram graft for Nano-95B (see [Experimental Features](#experimental-features-nemosand-nano-95b--deepseek-engram-n-gram-graft)) |
| `--reasoning low\|high\|max\|none`, `--temp F`, `--top-p F`, `--min-p F`, `--top-k N` | `max`, `1.0`, `1.0`, `0.005`, `0` | Official Mistral 5 reasoning & sampling defaults |
| `--port N`, `--host ADDR`, `--web-dir PATH`, `--open`, `--served-model-name S` | `8080`, `serve/web` | Built-in zero-dependency OpenAI HTTP+SSE & FastMaya Web UI server |
| `--bench`, `--pp CSV`, `--tg N`, `--repeats N` | `--pp 512,2048 --tg 128` | Built-in prefill/decode benchmark sweep mode |

#### Key Environment Variables (`STRATA_NC_*`)
| Env Variable | Typical Value | Purpose |
| --- | --- | --- |
| `STRATA_NC_SCHED`, `STRATA_NC_MIX_T`, `STRATA_NC_PIPE_CHUNK` | `mix`, `4096`, `4096` (Flash) | Mixed prefill+decode scheduler (`-21%` to `-37%` mixed walls); `separate` and `burst` also supported |
| `STRATA_NC_PREFILL_Q`, `STRATA_NC_DECODE_BURST` | `1024`, `8` | Burst-scheduler prefill chunk quota and decode burst size (used by `burst` scheduler) |
| `STRATA_NC_GRAPHS`, `STRATA_NC_DF2_GRAPHS` | `1`, `1` | `T=1..4` CUDA graphs for target decode/verify and 2-part DFlash2 |
| `STRATA_NC_DF2_TAP_MODE`, `STRATA_NC_DF2_SHORTLIST_K`, `STRATA_NC_DF2_W_Q4`, `STRATA_NC_DRAFT_HEAD_Q4` | `next_read_rms`, `65536`, `1`, `1` | Wide-residual unit-RMS taps (`60%` accept), 64K Tekken shortlist, `MXFP4` draft weights & `102 MiB` draft head |
| `STRATA_NC_BATCH_DF2`, `STRATA_NC_BATCH_DF2_MAX_N`, `STRATA_NC_BATCH_DF2_DEPTH`, `STRATA_NC_BATCH_DF2_ADAPT`, `STRATA_NC_BATCH_DF2_PROBE` | `1`, `3`, `1`, `1`, `64` | Single-pass batched DFlash2 with EMA adaptive fallback & re-probe cadence |
| `STRATA_NC_DF2_BATCH_L4_CTX`, `STRATA_NC_DF2_NO_PREFIX_MAX` | `8192`, `1024` | Batched DFlash2 L4 KV ring cap and short-prefix re-prefill threshold to keep DFlash2 active |
| `STRATA_NC_BATCH_MTP`, `STRATA_NC_BATCH_MTP_MAX_N` | `0` (or `1` with `--mtp 1`), `3` | Concurrent greedy + lossless Leviathan stochastic MTP verify (switches to plain batch at `N >= 4`) |
| `STRATA_NC_CPU_MXFP4_Q8` | `0` (Nano BF16) / `1` (FP8) | `0`: exact FP32 AVX-2 CPU dots; `1`: fast AVX2-Q8 CPU cold-expert dots |
| `STRATA_NC_CPU_HT`, `STRATA_NC_CPU_SPIN_US` | `0`, `0` | Park HT sibling workers & disable spin burn (`0.0–0.5%` idle CPU) |
| `STRATA_NC_NUMA_INTERLEAVE`, `STRATA_NC_PIN_HOST`, `STRATA_NC_MOE_TASK_CAP` | `2`, `0` (`1` Ternary), `8192` | Both-socket interleaved host arenas + global/wavefront CPU pools (Flash/Ternary) |
| `STRATA_NC_PROMO_BUDGET`, `STRATA_NC_SPLIT_MODE`, `STRATA_NC_W2_FUSED` | `2`, `cost`, `0` | `T<32` decode promo rate cap/step, auto-splitter mode (`cost\|exp\|het4`), and opt-in fused `T=1` W2 |
| `STRATA_NC_VISION_LAZY`, `STRATA_NC_GRP_OPT`, `STRATA_NC_TC_MODE` | `1`, `1`, `2` | Lazy ViT (`-4.6 GiB` startup RSS), shared-mem grouped MoE, `m128` TC prefill |
| `STRATA_NC_API_KEY` | unset | Optional Bearer token auth for built-in HTTP server |
| `STRATA_NC_KV_WHT4` | opt-in (`1`) | Enables HorizonKV-adapted WHT-4 Lloyd-Max K/V + FP8 indexer (`3.09 GiB` @ 1M vs `10.00 GiB` BF16 / `5.09 GiB` FP8; `+2,306` VRAM experts on Nano-95B, **`+22.7%` 8.2K prefill & `+10.9%` post-8.2K decode**, bit-identical 128-tok SHA) |
| `STRATA_NC_AUTO_THREADS`, `STRATA_NC_CPU_GATE_CUT` | opt-in (`1`, `0.0`) | Startup DDR-saturation CPU thread auto-benchmark and opt-in post-`clamped_relu2` sparsity pruning (`0.0` = 100% lossless) |
| `STRATA_NC_CAPTURE_TAPS`, `STRATA_NC_CAPTURE_LAYERS` | opt-in (`taps.ltd`, CSV) | Record compact int8-quantized `.ltd` hidden-state tap datasets during inference for training custom DFlash-2 drafters via `nc_dflash2_trainer` |
| `STRATA_NC_HEAD2`, `STRATA_NC_ROUTE_PRED`, `STRATA_NC_ODIRECT`, `STRATA_NC_TOPICS_FILE` | `1`, `1`, `1`, opt-in | **100% lossless**: `HEAD2=1` certified 12.25 bpw two-plane BF16 head (`-357.5 MiB` VRAM, `+144` VRAM experts, `1.31×–1.83×` faster on RTX 5060, `0 ULP`); `ROUTE_PRED=1` cross-layer online/WMP1 expert prefetch; `ODIRECT=1` Linux page-cache-free NVMe load (`-55.5 GiB` page cache, faster cold load); `TOPICS_FILE` async EMA+IDF prior |
| `STRATA_NC_GDP_NVFP4`, `STRATA_NC_VISION_CPU`, `STRATA_NC_RADIX_DISK_DIR` | opt-in (`0`/`1` in `nvfp4-fast`), `0`, opt-in | `GDP_NVFP4=1`: RHT-128 4.5 bpw NVFP4 GDP projections (`-2.76 GiB` dense VRAM → **`+894` permanent VRAM experts**, **`+14.1%` avg decode** up to `57.44 tok/s`, bit-exact 8.2K SHA); `VISION_CPU=1`: zero-VRAM host CPU Pixtral vision (`0 B` GPU VRAM); `RADIX_DISK_DIR`: 5-tier hybrid Radix cache with `O_DIRECT` CRC32C NVMe spillover, linear ancestor superseding, semantic JSON tool-call diffing & 1-turn rewind |

---

### 5. Meta Muse-Glimmer 1.5 30B (`strata-glimmer`)

#### CLI Flags & Environment Variables (`strata-glimmer` / `GLIMMER_*`)
| Flag / Env | Typical Value | Purpose |
| --- | --- | --- |
| `--model MODEL.gguf`, `--draft DRAFT.gguf`, `--mmproj PATH` | `UD-Q6_K_XL` + `dflash-Q4_K_M` | Target GGUF, DFlash-2 draft GGUF, and optional vision mmproj |
| `--gpus 1..8`, `--split-layer N` | `4` (auto DP minimax split) | Multi-GPU layer partitioning (`0,18,29,41,52` on 4-GPU rig) |
| `--ctx\|--capacity N`, `--kv MODE`, `--kv-swa MODE` | `131072` (`fp16`) / `524288` (`q4_1`/`wht4`) | Context & global/SWA KV quantization (`fp16`, `q8_0`, `q5_0`, `q4_0`, `q4_1`, `nvfp4`, **HKV `wht4`** = `272 B/layer/tok`, `1.58×` faster than `q8_0` on 128K decode) |
| `--elastic 0\|1`, `--kv-init N`, `--kv-spill-dir DIR` | optional | Elastic KV allocation and disk spill |
| `--cpu-ffn auto\|N`, `--host-selector auto\|0\|1` | `0` (100% GPU) | Offload FFN groups to CPU when VRAM is tight |
| `--draft-k 4\|8\|15`, `--suffix auto\|0\|1` | `8`, `auto` | DFlash-2 draft offer length and suffix lookup |
| `--prefill-fp8 auto\|0\|1`, `--prefill-chunk N` | `auto` | FP8 prefill on `sm_89+`/`sm_120` (falls back to BF16 when `CUDA0` is `sm_86`) |
| `--parallel\|--batch N`, `--bench-batch C`, `--serve`, `--serve-stdio` | `1..64` | Concurrent batching, batch benchmark, and Maya `--serve` protocol |
| `--vision-mode auto\|cpu\|gpu`, `--mmproj-ram 0\|1` | `auto`, `1` | Vision compute device and RAM residency |
| `GLIMMER_KV_WHT4`, `GLIMMER_KV_SPLIT`, `GLIMMER_PREFILL_MXFP8`, `GLIMMER_BF16_PREFILL`, `GLIMMER_DISABLE_IQ_REPACK`, `GLIMMER_PROFILE` | optional | HorizonKV `WHT-4` override (`1`), attention split, prefill precision, IQ repack, and kernel profiling toggles |

---

## Experimental Features (NemoSand: Nano-95B + DeepSeek Engram N-Gram Graft)

> [!WARNING]
> **Experimental & Off by Default:** Without `--engram-*` CLI flags or `NEMOSAND_*` env vars, `strata-nemochonk` allocates `0 B` sidecar VRAM and runs with zero behavior change. Full technical notes: [docs/NEMOSAND.md](docs/NEMOSAND.md).

`strata-nemochonk` includes a native port of the **NemoSand** cross-tokenizer / cross-architecture **Conditional Memory (`Engram`)** graft ([`src/nemochonk/nc_engram.cpp`](src/nemochonk/nc_engram.cpp), [`nc_engram.hpp`](src/nemochonk/nc_engram.hpp), `nc_engram_inject_f32` in [`nc_kernels.cu`](src/nemochonk/nc_kernels.cu)) that injects **DeepSeek-V4.1's 196.6B 24-head rolling 4-gram Engram memory** into **NemoChonk-Nano-95B's 3-stream wide residual** at block 1 (slot 0) without modifying a single byte of either checkpoint:

- **How it bridges Tekken → DeepSeek3:** runs a causal UTF-8 suffix bridge (`Tekken v15` → DeepSeek3 byte-BPE), computes DeepSeek's 24-head rolling 4-gram hashes over each slot's committed token history + current batch (so rejected `DFlash2` / `MTP` / `Suffix` drafts never pollute n-gram history), and hooks prefill, wavefront multi-GPU prefill, mixed batch, and speculative verify.
- **Supported Engram formats (zero 208.9 GB duplication):** mmaps DeepSeek-V4.1's original Safetensors `layers.{1,14}.engram.embed.{weight,scale}` (`FP8` + `E8M0`) in place with on-the-fly bit-exact `Q8_0` row emulation + a `128 MiB` hot-row cache — **or** optionally reads a pre-quantized `Q8_0` flat sidecar via `--engram-file` / `NEMOSAND_ENGRAM_FILE`.
- **VRAM footprint:** `~148 MiB` total on the GPU owning block 1 (`144 MiB` `F16` `W_kv [12288, 6144]` + `36 KiB` gate + `~4 MiB` tile scratch; use `--vram-reserve-gb 0.35`).

### NemoSand Flags & Environment Variables

| Flag / Env | Typical Value | Purpose |
| --- | --- | --- |
| `--engram-ds-dir DIR` / `NEMOSAND_DS_DIR` | `/path/to/DeepSeek-V4.1-Flash-1214` | Donor dir with DeepSeek-V4.1 Safetensors shards + `maya-ds4/tokenizer/` |
| `--engram-adapter DIR` / `NEMOSAND_ADAPTER_DIR` | `adapters/nemosand-m4-sparse-adapter-v0.1.0` | Folded `W_kv` + gate adapter bundle (auto-detected if omitted) |
| `--engram-tokenizer DIR`, `--engram-tekken PATH`, `--engram-file PATH` | optional | Override DeepSeek tokenizer, Tekken JSON, or `Q8_0` flat Engram sidecar |
| `--engram-self-test` | flag | CPU-only check of tokenizers, token map & sample Engram rows (no GPU / server needed) |
| `NEMOSAND_ENGRAM_AUTO` | `1` | Enable graft via environment variable |
| `NEMOSAND_ALPHA0`, `NEMOSAND_ALPHA1`, `NEMOSAND_TAU0`, `NEMOSAND_TAU1` | `0.80`, `0.00`, `0.05`, `0.00` | Slot 0/1 injection scale & post-sigmoid sparse threshold (`ALPHA0=0` gives bit-exact baseline parity) |
| `NEMOSAND_SMASK`, `NEMOSAND_WINDOW`, `NEMOSAND_PREFILL_ONLY` | `0,0,1`, `8`, `0` | Wide-residual trunk isolation mask, causal bridge window, and prefill-only switch |
| `NEMOSAND_PHASE_ENABLE`, `NEMOSAND_THINK_BRIDGE`, `NEMOSAND_ALPHA_THINK/ANS`, `NEMOSAND_TAU_THINK/ANS` | `0` | Optional separate thinking vs answer-phase injection tuning |
| `NEMOSAND_SHUFFLE_HASH`, `NEMOSAND_SHUFFLE_SEED` | `0`, `42` | Deterministic negative control to verify genuine factual retrieval vs perturbation |

### Fetch Adapter, Self-Test & Launch

```bash
# 1. Fetch the NemoSand v0.1.0 M4-Sparse adapter bundle once (gitignored in adapters/)
mkdir -p adapters && curl -L \
  https://github.com/RNA4219/NemoSand/releases/download/v0.1.0/nemosand-m4-sparse-adapter-v0.1.0.tar.gz \
  | tar -xz -C adapters

# 2. CPU-only self-test (validates tokenizers & Engram row parity without touching GPUs)
./build-nemochonk/strata-nemochonk \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --engram-ds-dir /path/to/DeepSeek-V4.1-Flash-1214 \
  --engram-self-test

# 3. Copy the example preset to configs/local/ and launch via serve/server.py
cp configs/examples/nemochonk-nano-1m-nemosand.example.json configs/local/nemochonk-nano-1m-nemosand.json
./run.sh configs/local/nemochonk-nano-1m-nemosand.json
```

---

## Key Optimizations & Advantages

This repository pushes **mixed consumer GPUs** (`RTX 3060 12 GB Gen3 x16 + RTX 5060 8 GB Gen3 x8`) and **dual-socket AVX-2 servers** well beyond standard single-topology baselines:

| Capability | Optimization in `fast-multi-gpu-cpu-maya` | Verified Impact |
| --- | --- | --- |
| **Cooperative Mixed-GPU EXL3 Streaming** | Lock-free owner + peer GPU EXL3 streaming (`DS4_EXL3_STREAM=2`), ping-pong prefetch, `%globaltimer` EMA auto-scheduling (`AUTO=1`), and `Dev::tail` lending (`LEND=3`) | **3–8× lower peer wait** (`0.046–0.176 ms/job`) |
| **Asymmetric YOCO Prefill & CPU+GPU Split** | Per-GPU YOCO Pass-1 rebalancing, per-GPU rings/slabs (`DS4_RING_MB`/`ATTN_SLAB_MB`/`W16_MB`), coalesced H2D DMA, fat-batch `cublasGemmEx` (`X3_FAT_ROWS=64`), cheap CPU-share sort, and `pin_scales` + Engram prefetch | **`+29.8–31.0%`** (`1.60bpw` to **`1,777.9 tok/s`**), **`1,365 tok/s`** `100K` / **`1,169.9 tok/s`** `450K` (`2.9bpw`) |
| **AVX-2 `half_span` Fold & 2-Barrier CPU Lanes** | Bit-exact port-5 AVX-2 fold + Broadwell `W16` tile (DS4); 2-barrier fused `Q8_0`/`BF16` AVX-2 lane hitting `105–127 GB/s` (Hy4); zero-shuffle `deint128` & `clamped_relu2` AVX-2 (NemoChonk) | **`-20%` to `-24%`** DS4 CPU decode; **95% DDR4 peak** on dual Xeon E5-2680 v4 |
| **Hy4.1-Flash SSD-Engram `io_uring` & Unified Lend/Borrow** | Sorted/dedup bounded-QD `io_uring` SSD-Engram (`84×` lower await), 2-stage GPU-stealing `HY4_PP_NUMA=1`, `HY4_SLIM_ARENA=1` unlocking 41/41-layer zero-copy DMA, `HY4_ATTN_TC=1` + `HY4_ATTN_FLASH=1`, and 100% unified lending (`2,750–2,850` VRAM slots) | **`1.93×` prefill (`677–731 tok/s`)**, **`20.8–29.7 tok/s`** 100% lossless decode, **`6.55×`** faster continuations, `VmSwap: 0 kB` |
| **NemoChonk `1M` BF16/FP8 Waves 1–7 & TernaryNet** | Zero-smem FP8 + shift-to-FP16 MXFP4 + exact-M BF16/U27_5/Q6_K GEMV (`93–95%` GDDR peak), `T=1..4` CUDA graphs, `M_tile=64` WMMA + BF16-TC DSA Indexer, `MIX_T=4096` scheduler, `next_read_rms` DFlash2 taps, two-pool `T3_2_D`/`U9_2_D` cache, and native external MTP | **`65.4–74.9 tok/s`** Nano FP8 / **`60.0 tok/s`** full BF16 / **`3,342.5 tok/s`** `300K` PF / **`31.4–34.3 tok/s`** Ternary-422B HTTP |
| **True Per-NUMA RAM & Zero-Spin Pools** | `MPOL_BIND` per PCIe NUMA node, `ScopedNumaBind` DMA buffers, direct 2 MiB THP `mlock`, Core 0 reservation, HT parking (`CPU_HT=0`), and zero-spin CV idle sleep | **`0.0–0.5%` idle CPU**, **`VmSwap: 0 kB`** across 1M runs |
| **Muse-Glimmer 1–8 GPU DP Partition** | Extends upstream Strata 1–2 GPU engine to `--gpus 1..8` with exact DP minimax fill-ratio layer splitting, all-pairs P2P + pinned bounce fallback, and cross-GPU DFlash-2 taps | **`27.3–29.3 GiB`** VRAM on 4 mixed GPUs, up to **`56.5 tok/s`** decode / **`471.9 tok/s`** PF |
| **FastMaya Web UI, Accurate Telemetry & Live Monitor** | Wired across all 4 engines (`DS4`, `Hy4.1`, `NemoChonk`, `Muse-Glimmer`): accurate decode/prefill rates (excluding prefill-generated token #1), live Hy4 PP progress & `HY4_KV_GROW` VRAM bucket accounting (`9.04 GiB` 1M Q8 KV vs `5.17 GiB` base pool), official model sampling defaults (incl. `tencent/Hy4.1-flash` `temp=0.9, top_p=1.0, reasoning_effort=high`), OpenAI/Anthropic/Responses APIs, MCP tools, concurrent multi-chat streaming (`S0..SN`), and **Aurora / Ember / Midnight** + Light themes | Live 1-Hz prefill + decode sparklines, exact per-GPU VRAM maps, unlimited thinking headroom |

---

## Repository Layout

```text
fast-multi-gpu-cpu-maya/
├── configs/                # Organized JSON presets (see configs/README.md)
│   ├── ds4/                #   DeepSeek-V4.1-Flash 1M & 256K configs
│   ├── hy4/                #   Hy4.1-Flash Mix-256G RAM-Engram & SSD-Engram configs
│   ├── nemochonk/          #   NemoChonk Nano-95B, Flash-422B & TernaryNet configs
│   ├── examples/           #   Portable starter templates (*.example.json)
│   └── local/              #   (gitignored) Machine-specific overrides & local scripts
├── docs/                   # Architecture guides, work logs, SVG progress charts (see docs/README.md)
├── src/
│   ├── ds4/                #   DeepSeek-V4.1-Flash engine (maya-ds4)
│   ├── hy4/                #   Hy4.1-Flash engine (maya-hy4)
│   ├── nemochonk/          #   Mistral 5 NemoChonk engine (strata-nemochonk)
│   ├── glimmer/            #   Meta Muse-Glimmer 1.5 30B engine (strata-glimmer)
│   ├── kernels/            #   Shared CUDA (EXL3, MMQ, GLM) & CPU (AVX-2/AVX-512) kernels
│   └── core/, mm3/, platform/, ngram/, spec/   # Runtime, shared OS/sampler helpers, memory pinning, n-gram & speculative policy
├── serve/                  # OpenAI / Anthropic / Responses API HTTP server, telemetry & FastMaya Web UI
├── tools/
│   ├── ds4/                #   DS4 packers (EXL3/GGUF/DSpark/DFly2/vision), pin_scales & 1M launchers
│   ├── hy4/                #   Hy4 GGUF packer, DFly2.1 converter & 1M RAM-pin / SSD-Engram launchers
│   └── nc/                 #   NemoChonk MTP converters (MLX/GGUF) & 1M Nano/Flash launchers
├── benchmarks/             # Reproducible benchmark harnesses, sweeps & recorded outputs
├── data/                   # Precomputed DeepSeek expert heat profiles
├── tests/                  # C++/CUDA unit & kernel parity tests
├── third_party/ggml/       # Pinned ggml metadata & patches
├── logs/                   # (gitignored) Runtime server, engine & build logs
├── run.sh                  # Quick-start launcher (auto-selects maya / nemochonk engine)
└── CMakeLists.txt          # Top-level CMake build for maya-ds4, maya-hy4 & optional targets
```

---

## Build

Requires **CMake >= 3.24**, **Ninja**, **CUDA Toolkit** (GCC `<= 13` as host compiler with CUDA 13.x on Ubuntu 25+), and **Python 3.10+**. Adjust `CMAKE_CUDA_ARCHITECTURES` for your GPUs (e.g. `86` RTX 30xx, `89` RTX 40xx, `120` RTX 50xx).

```bash
# 1. DeepSeek-V4.1-Flash (maya-ds4) and Hy4.1-Flash (maya-hy4)
#    (Optional: point MAYA_GGML_DIR at an existing llama.cpp checkout to skip FetchContent; add -DMAYA_BUILD_HY4_TESTS=ON for tests)
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-13 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
  -DMAYA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="86;120" \
  -DMAYA_GGML_DIR=/path/to/llama.cpp

cmake --build build --target maya-ds4 -j    # also creates POSIX strata-ds4 symlink
cmake --build build --target maya-hy4 -j

# 2. Mistral 5 NemoChonk (strata-nemochonk + standalone CUDA nc_dflash2_trainer)
cmake -S src/nemochonk -B build-nemochonk -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-nemochonk -j
./build-nemochonk/nc_unit_test

# Optional: Hardware Auto-Tuner & Standalone DFlash-2 Drafter Self-Trainer
python3 tools/hw_tuner.py --cpu-only --nvme /mnt/nvme   # measures DDR4 saturation threads & recommends flags
./build-nemochonk/nc_dflash2_trainer --data taps.ltd --layers 5 --steps 2000 --out ./my-dflash2-drafter

# 3. Meta Muse-Glimmer 1.5 30B (strata-glimmer — standalone, zero llama.cpp/GGML dependencies)
cmake -S src/glimmer -B build-glimmer -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-13 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_ARCHITECTURES="86;120a"
cmake --build build-glimmer --target strata-glimmer -j

# 4. Python Web UI & API server dependencies
pip install -r requirements.txt
```

*(You can also pass `-DMAYA_BUILD_NEMOCHONK=ON` and/or `-DMAYA_BUILD_GLIMMER=ON` to the root CMake build.)*

---

## Quick Start & Launch Commands

See [configs/README.md](configs/README.md) for the full preset matrix. All launchers write logs to `logs/` and serve the FastMaya Web UI + OpenAI/Anthropic APIs on port `8080`.

### Generic Quick Launch (`run.sh`)

```bash
./run.sh                                                            # default: configs/ds4/maya-ds4-1214-1m-rampin.json
./run.sh configs/hy4/hy41-flash-abliterated-mix256g-1m-ssd-engram.json
./run.sh configs/nemochonk/nemochonk-nano-1m.json                   # auto-selects --engine nemochonk
PORT=9000 ./run.sh configs/local/my-custom.json                     # custom port & local config
```

To create a portable custom config, copy a template from [`configs/examples/`](configs/examples/) into `configs/local/` and update the binary, model/pack, and tokenizer paths.

### DeepSeek-V4.1-Flash (`1M`, EXL3 `2.9bpw` & GGUF `UD-Q2_K_XL` RAM-Pinned)

```bash
# EXL3 2.9bpw clean restart (pins 6 GB Engram scales, launches configs/ds4/maya-ds4-1214-1m-rampin.json)
tools/ds4/restart-ds4-1m-clean.sh

# GGUF UD-Q2_K_XL clean restart (reuses native FP8 Engram + lossless DSpark + BF16 vision, launches configs/ds4/maya-ds4-1214-ud-q2-k-xl-1m-rampin.json)
tools/ds4/restart-ds4-1214-q2kxl-1m-clean.sh

# Or direct launch without sudo swap flush
tools/ds4/start-ds4-1m-fast.sh
tools/ds4/start-ds4-1214-q2kxl-1m-fast.sh

# 5-GPU 1 Gbps TCP RPC (4× Linux GPUs + remote 16 GB+ GPU running --part-serve --part-from 39)
# Full step-by-step guide & weight download instructions: docs/DS4-RPC-GUIDE.md
# 1) On remote Windows/Linux GPU — download pre-sliced ~25 GB weights from HuggingFace (MIT):
#      UD-Q2_K_XL (25.8 GB): hf download gopi87/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-RPC-Part37 --local-dir C:\maya-part37
#      EXL3 2.9bpw (24.8 GB): hf download gopi87/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw-RPC-Part37 --local-dir C:\maya-part37-29bpw
#    (Or slice any DS4 EXL3/GGUF quant locally: python3 tools/ds4/build_part_slice.py --model-dir <MODEL> --out <OUT> --part-from 37)
# 2) On Windows RTX 3080 16 GB (auto-detects GGUF vs EXL3):
#      UD-Q2_K_XL part37 (fastest 5-GPU GGUF record, 28.36 avg5 / 30.95 reason / 32.35 @ 8.1K / 29.93 @ 32.3K):
#        powershell -ExecutionPolicy Bypass -File tools\ds4\start-ds4-1214-part39-win.ps1 -PackDir C:\maya-part32\maya-ds4 -Port 50052 -PartFrom 37 -ReserveMiB 750 -DraftVram 96 -CopyGb 12 -CpuThreads 8 -DnPair 2
#      UD-Q2_K_XL part39 (15.1 GB tail):
#        powershell -ExecutionPolicy Bypass -File tools\ds4\start-ds4-1214-part39-win.ps1
#      EXL3 2.9bpw part37 (fastest 5-GPU EXL3 record, 26.16 @ 8.1K / 26.05 warm / 24.46 reason / 23.67 @ 32.3K / 23.84 avg5):
#        powershell -ExecutionPolicy Bypass -File tools\ds4\start-ds4-1214-part39-win.ps1 -PackDir C:\maya-part37-29bpw\maya-ds4 -Port 50052 -PartFrom 37 -ReserveMiB 750 -DraftVram 96 -CpuThreads 8
#      EXL3 2.9bpw part39:
#        powershell -ExecutionPolicy Bypass -File tools\ds4\start-ds4-1214-part39-win.ps1 -PackDir C:\maya-part37-29bpw\maya-ds4 -ReserveMiB 750 -DraftVram 100
# 3) On Linux 4-GPU server:
tools/ds4/start-ds4-1214-q2kxl-1m-rpc37.sh 10.0.0.2:50052          # UD-Q2_K_XL part37 (fastest 5-GPU GGUF record!)
tools/ds4/start-ds4-1214-2.9bpw-1m-rpc37.sh 10.0.0.2:50052         # EXL3 2.9bpw part37 (fastest 5-GPU EXL3 record!)
tools/ds4/restart-ds4-1214-q2kxl-1m-rpc-clean.sh 10.0.0.2:50052    # UD-Q2_K_XL part39 clean restart
tools/ds4/restart-ds4-1214-2.9bpw-1m-rpc-clean.sh 10.0.0.2:50052   # EXL3 2.9bpw part39 clean restart
# Or direct launch without sudo swap flush:
tools/ds4/start-ds4-1214-q2kxl-1m-rpc.sh 10.0.0.2:50052
tools/ds4/start-ds4-1214-2.9bpw-1m-rpc.sh 10.0.0.2:50052
```

> [!IMPORTANT]
> On DeepSeek `2.9bpw` (~198 GB trunk + Engram), keep ~240+ GiB RAM free so the engine holds `VmSwap: 0 kB`.

### Hy4.1-Flash-Abliterated `Mix-256G` (`1M`, Lossless `HY4_Q4X=0`)

```bash
# Recommended fastest prefill (677-731 tok/s, ~165 GiB VmLck experts + io_uring SSD-Engram)
tools/hy4/restart-hy4-1m-ssd-engram.sh

# Or 100% RAM-pinned experts + 100% RAM-pinned Engram (~208.8 GiB VmLck, 0 NVMe reads at inference)
tools/hy4/restart-hy4-1m-clean.sh

# Direct launch without sudo swap flush
tools/hy4/start-hy4-1m-rampin.sh --engram-ssd   # SSD-Engram
tools/hy4/start-hy4-1m-rampin.sh                # RAM-Engram
```

### Mistral 5 NemoChonk (`Nano-95B`, `Flash-422B`, `TernaryNet 422B`)

```bash
# Nano-95B 1M (default: full lossless BF16 + head2 + O_DIRECT + DFlash2; presets: nvfp4 | lowram | dflash2 | ternary | ternary-mtp)
tools/nc/restart-nemochonk-1m-clean.sh
tools/nc/restart-nemochonk-1m-clean.sh nvfp4      # RHT-128 NVFP4 GDP + head2 (+894 VRAM experts, up to 57.44 tok/s!)
tools/nc/start-nemochonk-1m-fast.sh dflash2       # FP8 + DFlash2 high-speed preset
tools/nc/start-nemochonk-1m-fast.sh lowram        # ~29.5 GiB RSS preset
tools/nc/start-nemochonk-1m-fast.sh ternary-mtp   # TernaryNet 422B GGUF + Wave 7 MTP

# Flash-422B 1M (TTGAI pruned MXFP4/FP8; symlink: tools/nc/restart-nemochonk-flash.sh; direct: tools/nc/start-nemochonk-flash-fast.sh [lowcpu])
tools/nc/restart-nemochonk-flash-clean.sh
tools/nc/restart-nemochonk-flash-clean.sh lowcpu
```

### Meta Muse-Glimmer 1.5 30B (`strata-glimmer` & `llama.cpp`)

```bash
# strata-glimmer 4-GPU launch (DP minimax split 0,18,29,41,52; 28.88 GiB VRAM @ 128K fp16 KV)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 ./build-glimmer/strata-glimmer \
  --model /path/to/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf \
  --draft /path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --gpus 4 --cpu-ffn 0 --ctx 131072 --ids prompt.ids --max-tokens 96 --temp 0

# llama.cpp 0.5M 100%-GPU (-sm layer, f16 KV: 161.1 pp / 33.35 tg; for q4_0 ~46.16 tg use -ctk q4_0 -ctv q4_0 -ts 22.00,15.50,15.50,21.00)
LLAMA_MIRROR_OUTPUT_WEIGHT=1 CUDA_DEVICE_ORDER=PCI_BUS_ID numactl --interleave=0,1 \
  ~/llama.cpp/build/bin/llama-server \
  -m /path/to/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf \
  --model-draft /path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --spec-type draft-dflash --spec-draft-n-max 7 -ngld 999 -ngl 999 -fit off -sm layer \
  -ts 21.71,13.59,14.92,23.78 -fa on -ctk f16 -ctv f16 --cache-type-k-swa f16 --cache-type-v-swa f16 \
  -b 2048 -ub 512 -c 524288 --parallel 3 --kv-unified --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0 \
  --repeat-penalty 1.0 --chat-template-kwargs '{"reasoning_effort":"xhigh"}' --threads 3 --threads-batch 3 --jinja -lv 3
```

---

## Roadmap

1. **Unrolled streaming loads / stabilized CE DMA in `ds4_exl3_stream.cuh`**: live `2.9bpw` PCIe Gen3 x16 cards reach `3.7–4.8 GB/s` (vs ~12 GB/s theoretical) under 1×-unrolled `uint4` mapped-host loops; vectorizing/unrolling will unlock higher peer-stream bandwidth.
2. **Keep DSpark drafter experts resident in VRAM (`DS4_DRAFT_VRAM`)**: eliminate the ~18.4% drafter expert picks currently falling back to the CPU lane on `2.9bpw`.
3. **Upstream `v1.2.21` cherry-picks** (`c3ca271b` cache `DS4_IQ_AVX2` once, `1e5b51f9` multi-indexer key rows, `cbf1f90f` per-layer `ExpertStore` size classes / `DS4_STORE_PIN`).
4. **Multi-GPU CUDA Graphs & FP8 prefill on mixed-SM `strata-glimmer`**: extend single-GPU conditional loops and per-GPU SM-aware FP8/BF16 dispatch across heterogeneous `--gpus 2..8` rigs.

---

## Credits, Attribution & License

> [!IMPORTANT]
> **Attribution Notice:** If you use, port, benchmark against, or incorporate any parts of this codebase — including the cooperative EXL3 streaming optimizations, AVX-2 kernels, NUMA RAM/thread splitters, Hy4.1-Flash unified lend/borrow & `io_uring` SSD-Engram pipeline, NemoChonk `1M` TensorCore/DFlash2/MTP/TernaryNet implementation, Muse-Glimmer 1–8 GPU DP partition, or Web UI telemetry enhancements — **please give clear credit to Gopi ([@gopinath87607](https://github.com/gopinath87607)) and [`gopinath87607/fast-multi-gpu-cpu-maya`](https://github.com/gopinath87607/fast-multi-gpu-cpu-maya)** and keep the MIT copyright notice intact.
>
> **Canonical credit line:**
> ```text
> Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
> ```
>
> See [`CREDITS.md`](CREDITS.md), [`CITATION.cff`](CITATION.cff), and [`AGENTS.md`](AGENTS.md).

**MIT License** — see [LICENSE](LICENSE).

Foundational engine components, weight formats, and upstream model checkpoints are credited to their respective authors:
- [Project Maya](https://github.com/mw00/project-maya) (Peasant Smith and contributors)
- [Strata](https://github.com/Niko1221/Strata) (Niko1221 and contributors — including upstream `strata-nemochonk` and `strata-glimmer` bases)
- [exllamav3](https://github.com/turboderp-org/exllamav3) (turboderp, MIT — EXL3 CPU vector kernels)
- [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT — GGUF/IQ/MMQ infrastructure)
- [Tencent AngelSpec](https://github.com/Tencent/AngelSpec) (Apache-2.0 — DFly2.1 speculative decoding architecture) & Hy4.1-Flash model weights (Tencent HY License v1.0; `orcarouter/Hy4.1-flash-abliterated-GGUF`)
- Mistral AI (`NemoChonk-Nano-95B` / `Flash-422B` under Mistral 5 Ecosystem Open-Weight License), TernaryNet (`T-NemoChonk-Flash-422B-GGUF`), TTGAI (`ml5_mxfp4_pruned_v1`), TensorFold (`DFlash2`), and [RNA4219/NemoSand](https://github.com/RNA4219/NemoSand) (cross-architecture Engram graft design & `M4-Sparse` adapter weights)
- [LocalMaxxer](https://github.com/LocalMaxxer/LocalMaxxer) (MIT — inspiration for draft-head vocab shortlisting, pruned Markov rescoring, HUSH NVMe priority gating, sharded 4-way LRU, FP16 GPU-CPU mailbox/writeback, bandwidth-saturation thread tuning, AVX-2 LUT/`IQ2_XXS` kernels, and `.ltd` DFlash-2 self-training pipeline)
- Meta Superintelligence Labs (`Muse-Glimmer-1.5-30B`), Unsloth (`UD-Q6_K_XL`), and DFlash-2 draft weights (respective upstream model licenses)
