# FastMaya (`fast-multi-gpu-cpu-maya`)

[![CUDA](https://img.shields.io/badge/NVIDIA_CUDA-sm__75%E2%80%93sm__120-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](docs/NEMOCHONK.md)
[![DeepSeek-V4.1](https://img.shields.io/badge/DeepSeek--V4.1--Flash-EXL3_%26_GGUF-2563EB?style=for-the-badge)](docs/DS4-WORK.md)
[![Mistral 5 NemoChonk](https://img.shields.io/badge/Mistral_5_NemoChonk-95B_%7C_422B-F97316?style=for-the-badge)](docs/NEMOCHONK.md)
[![Hy4.1-Flash](https://img.shields.io/badge/Hy4.1--Flash-Mix--256G_DFly2.1-0D9488?style=for-the-badge)](docs/HY4.md)
[![Muse-Glimmer 1.5](https://img.shields.io/badge/Muse--Glimmer_1.5-30B_1--8_GPU_%7C_DFlash--2-6366F1?style=for-the-badge)](docs/GLIMMER.md)
[![Context 1M](https://img.shields.io/badge/Context-1M_(1%2C048%2C576)-7C3AED?style=for-the-badge)](#verified-speeds-mixed-4-gpu--2-cpu-rig)
[![Prefill Peak](https://img.shields.io/badge/300K_Prefill-3%2C342.5_tok%2Fs-059669?style=for-the-badge)](#run-mistral-5-nemochonk-nano-95b-1m-context-web-ui-unlimited-max-thinking)
[![NUMA Dual-Socket](https://img.shields.io/badge/NUMA-Dual--Socket_Bind-0891B2?style=for-the-badge)](#run)
[![License: MIT](https://img.shields.io/badge/License-MIT-D97706?style=for-the-badge)](LICENSE)

Independent, high-throughput **heterogeneous multi-GPU + dual-socket CPU** inference engine (**FastMaya**) for **DeepSeek-V4.1-Flash**, **Mistral 5 NemoChonk (`95B` / `422B`)**, **Hy4.1-Flash-Abliterated (`Mix-256G`)**, and **Meta Muse-Glimmer 1.5 (`30B`, `strata-glimmer`)**, engineered to maximize prefill speed, decode stability, and `VmSwap: 0 kB` RAM residency on mixed consumer GPUs and multi-NUMA Xeon servers.

It runs **EXL3** packs (`1.60bpw`, `2.25bpw`, `2.9bpw`, `3.5bpw` …), native **MXFP4 / FP8**, and **GGUF** packs (`IQ2_XS`, `IQ3_XXS`, K-quants, BF16, Q8_0 …) across **mixed NVIDIA GPUs + dual-socket CPUs** up to the model's full **1,048,576-token (`1M`)** context, with **DSpark** speculative decoding, **Engram** n-gram tables, vision input, structured OpenAI tool calling, refusal-direction ablation, unlimited max thinking, and the **FastMaya** multi-chat Web UI (**Aurora** / **Ember** / **Midnight** themes) with concurrent slot scheduling and live Monitor telemetry.

MIT licensed. Copyright © 2026 **Gopi ([@gopinath87607](https://github.com/gopinath87607))** — see [Credits, Attribution & License](#credits-attribution--license).
**Author & benchmark credit:** all engine work, optimizations, experiments, benchmark measurements, harnesses, and progress graphs in this repository were produced by **Gopi ([@gopinath87607](https://github.com/gopinath87607))** ([`fast-multi-gpu-cpu-maya`](https://github.com/gopinath87607/fast-multi-gpu-cpu-maya)). See [`CREDITS.md`](CREDITS.md), [`CITATION.cff`](CITATION.cff), and [`AGENTS.md`](AGENTS.md).

---

## Verified Speeds (Mixed 4× GPU + 2× CPU Rig)

**Hardware:** `CUDA0, CUDA3` RTX 3060 12 GB (PCIe Gen3 x16) + `CUDA1, CUDA2` RTX 5060 8 GB (PCIe Gen3 x8), 2× Xeon E5-2680 v4
(28 physical cores / 56 threads, **AVX-2 only**), 247 GiB DDR4 across 2 NUMA nodes, 1M (`1,048,576`) context,
`temperature=1.0`, `top_p=0.95`, `reasoning_effort=max`, DSpark + Engram + vision enabled, `>= 300 MiB` free VRAM per card
(`--reserve-mib 300` on `1.60bpw`, `450` on `2.9bpw`), `VmSwap: 0 kB` on `1.60bpw` (and `0 kB` on `2.9bpw` with clean page-cache headroom).

| Model | Config highlights | Code (`87` PF / `600` dec) | Prose (`94` PF / `600` dec) | `21.2K` PF (`19.3K` read / `300` dec) | `120K+` Fresh PF | Vision (`227` PF / `256` dec) | Overall Decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **DeepSeek-V4.1-Flash-1214 EXL3 1.60bpw** | `DS4_SPLIT=4,6,6,5,8@0,2@1,1@2,8@3`, `RING=512,512,384,512`, `SLAB=32,32,24,32`, `W16=64,64,48,64`, `X3_FAT=64`, `STREAM=2`, `AUTO=1`, `PEER_MAX=2,2,2,2`, `CE=0`, `AVX2_SHUF=1` | **45.6 / 24.86 tok/s** | **44.0 / 24.89 tok/s** | **1,101.0 / 23.21 tok/s** (**+23.1%** vs `894.7`) | **1,777.9 tok/s** (`121.3K` read, `68.3 s`, **23.99 tok/s** @ 121K) | **46.6 / 22.80 tok/s** | **24.25 tok/s** (`93.5K` trace: **1,663.3–1,678.0 tok/s**, **+29.8–31.0%** vs `1,281.4`) |
| **DeepSeek-V4.1-Flash-1214 EXL3 2.9bpw** | `DS4_SPLIT=5,5,5,6,5@0,3@1,3@2,8@3`, `RING=320,384,384,320`, `SLAB=16`, `W16=32`, `ENGRAM=1536` (`8192` RAM-pin), `X3_FAT=64`, `STREAM=2`, `AUTO=1`, `PEER_MAX=1`, `CE=0`, `AVX2_SHUF=1`, `--mmap-experts off` (**RAM-pinned** launcher) | **29.9 / 18.36 tok/s** | **28.1 / 20.16 tok/s** | **749.9 / 17.28 tok/s** (**+7.0%** vs `701.0`) | **1,288.9 tok/s** (`121.3K` read, `94.2 s`); **RAM-pin: 1,124.6 tok/s @ 62K cold, 1,169.9 tok/s @ 450K** | **33.8 / 16.64 tok/s** | **18.45 tok/s** (`93.5K` trace: **1,169.5 tok/s**, **+8.3%** vs `1,079.7`); **RAM-pin short 18.86 tok/s**, **24.91 tok/s @ 450K** |
| **DeepSeek-V4.1-Flash-1017 UD-IQ3_XXS** | `DS4_SPLIT=5,5,6,24`, `DS4_TAIL_PREFILL=1`, `DS4_COPY_NUMA=1`, `--mmap-experts off` | — | — | — | 248K prompt **832.8 tok/s** | — | **17.8 tok/s** (474K–888K ctx: 14.2–15.0 tok/s) |
| **Mistral 5 NemoChonk-Nano-95B (`strata-nemochonk`)** | `4 GPUs` het-DP `10,9,10,11`, `1M` ctx, `--kv-fp8 1 --dense-fp8 1 --head-fp8 -1 --borrow 1 --promote 4 --eprof 1 --spec auto --lookup-max-t 12 --vision 1`, NUMA `22.31+22.31 GiB / 13+13t` | **49.86 tok/s** Base (`pp256`, **`+49.0%`** vs `33.47`) / **55.13 tok/s** Spec (`code`) | **49.17 tok/s** (`temp=1.0`, **`59.29`** peak) | `10K+3K`: **1,403.0 / 42.05 tok/s** · `439/476` KV reuse | `4K`: **869.3** · `64K`: **2,999.8** · `300K`: **3,342.5 tok/s** (**43.76 tok/s** @ `10K` dec) | `420x280`: **278.4 / 31.38 tok/s** (`0B` perm VRAM) | **46.9–55.13 tok/s** (`92.0%` warm `.nc_eprof` hit, `0.0%` idle CPU, `VmSwap: 0 kB`) |
| **Mistral 5 NemoChonk-Flash-422B (`TTGAI`, `strata-nemochonk`)** | `4 GPUs` order `2,1,0,3`, split `11,10,14,17`, `1M` ctx, `--chunk 4096 --promote 0 --kv-fp8 1 --dense-fp8 1 --head-fp8 -1 --borrow 1 --mtp 0 --spec auto --lookup-max-t 16 --spec-max 15`, `mix MIX_T=4096`, `PIPE_CHUNK=4096`, `NUMA_INTERLEAVE=2`, `PIN_HOST=0`, `MOE_TASK_CAP=8192`; fused wide read2/write+read, global wavefront prefill subpools, suffix token-EMA windowing | **14.69 tok/s** warm512 (`14.53` cold512; `13.71` fresh1K; copy/repeat `~22 t/s`) | **+50–54%** cached decode overlap in mix2/mix3; fresh mix decode +3–7%; suffix `spec=59–80%` | `92.1` cold512 / `117.7` fresh1K / `147.9` mix2 fresh / `188.9` mix3 fresh tok/s; 10K `318.7 tok/s` (baseline `319.2`) | `mix2 19.47 s` (baseline `29.54`), `mix3 22.82 s` (baseline `36.10`); 6-slot `27.52 tok/s` agg | `--vision 1` lazy | **`1,450/18,432` VRAM exp (7.9%)**, 173.26 GiB RSS, 0.12% idle CPU, `VmSwap: 0 kB`; load ~318 s |
| **Hy4.1-Flash-Abliterated `Mix-256G` (`maya-hy4`)** | `4 GPUs` `0,1,2,3`, split `13,22,30` (`main=3`, `HY4_RESERVE_GB=0.35,0.25,0.22,0.22`), `1M` ctx (`--kv q8 --chunk 4096`, `HY4_ATTN_SUB=512`), **100% lossless (`HY4_Q4X=0`)**, **100% unified lend/borrow** (`2,750` slots / `2,850` on `spec=0`: tightened prompt buffers + 12 KV tails incl. Layer 0 + 12 `l.pooled` tails + lendable `DFly2.1` `w_arena` + Vision), **direct anon 2 MiB THP RAM-pin** (`--mmap-experts off --ram-engram`, `208.85 GiB VmLck`, `0 B` swap, `100%` NUMA local), **`HY4_ATTN_TC=1` + `HY4_ATTN_FLASH=1`**, 2-barrier fused AVX-2 CPU lane, overlapped `sh_down`, pipelined 4-GPU prefill, optimal-stopping DFly2.1 | **21.1 tok/s** HTTP coding (`54.6%` hit; **27.6–29.7** code-edit) | **20.7 tok/s** Math (`55.8%` hit) · **20.8 tok/s** 512-dec · **18.6** 5.5K sampled reasoning (`55.7%` hit) | `pp 512/2048`: **158.4 / 317.2 tok/s** (zero-copy `225.2 / 407.9`) | `pp 4096/8192/24K`: **431.5 / 442.3 / 442.6 tok/s** (**4.2×** @ `24K`; `7.7K` HTTP `24.95s`) | `384×384` PNG: **15.5 tok/s** (`0 B` perm VRAM) | **21.33–21.78 tok/s** 4-prompt mean (**20.7–21.1** HTTP coding/math/512, **29.72** edit; **`VmSwap 0 kB`**) |
| **Meta Muse-Glimmer 1.5 30B `UD-Q6_K_XL` (`strata-glimmer` / `llama.cpp`)** | `4 GPUs` DP split `0,18,29,41,52` (`--gpus 4 --cpu-ffn 0`), `fp16` KV up to `128K` (`28.88 GiB` VRAM; `0.5M` `q4_1` fits in `29.28 GiB`) + DFlash-2 (`dflash-Q4_K_M`); vs `llama.cpp` `-sm layer -ngl 999` (`0.5M`–`832K` **100% GPU**) & `-sm tensor` | `glimmer` **43.59** / `llama -sm layer` **46.16 tok/s** (`q4_0` @ `524K`; `f16` **45.92** @ `131K`) | `3.8K`: **439.8 / 38.62 tok/s** (`llama -sm tensor`: **834.4 / 49.57**; `-sm layer`: **745.2 / 45.11**) | `31.8K`: **463.9 / 36.50** (`llama -sm tensor`: **882.5 / 49.67**) · `63.8K`: **434.7 / 46.61** (`llama`: **828.1 / 52.33**) | `127.8K`: **384.6 / 26.64 tok/s** (`llama -sm tensor`: **732.6 / 59.86**) · `llama -sm layer`: `524K f16` **161.1 tok/s** | `--mmproj` supported (host/GPU lazy) | **26.64–56.47 tok/s** (`glimmer`) · **45.55–46.16 tok/s** (`llama -sm layer` `524K–832K` 100% GPU; `f16` `589K`: **33.14**) |

> [!TIP]
> **YOCO + Heterogeneous Prefill Tuning:**
> - Rebalancing YOCO Pass 1 (`0..20`) per bottleneck — off slow `sm_86` cards on `1.60bpw` (`6,4,4,7 → 4,6,6,5`)
>   and across `x16`/`x8` PCIe links on `2.9bpw` (`6,4,4,7 → 5,5,5,6`) — plus per-GPU staging rings (`DS4_RING_MB`),
>   larger attention/workspace slabs (`DS4_ATTN_SLAB_MB`, `DS4_W16_MB`), coalesced H2D DMA (`DS4_STREAM_COALESCE`),
>   and fat-batch cuBLAS fallback (`DS4_X3_FAT_ROWS=64` + `skip_ge`) raised **`1.60bpw`** `93.5K–93.6K` prefill from
>   `1,281.4` to **`1,663.3–1,678.0 tok/s`** (**`1,777.9 tok/s`** at `121K` fresh) and **`2.9bpw`** to **`1,169.5 tok/s`**
>   (**`1,288.9 tok/s`** at `121K` fresh).
> - `DS4_EXL3_STREAM_AUTO=1` uses GPU `%globaltimer` EMA feedback, cutting peer waits **3×** on `1.60bpw`
>   (`0.198–0.334 → 0.080–0.176 ms/job`) and **6–8×** on `2.9bpw` (`0.306–1.074 → 0.046–0.140 ms/job`).
> - `DS4_EXL3_STREAM_CE=0` (SM warp pull) is now recommended over `CE=1` on long multi-turn runs to avoid async
>   copy-engine `(device not ready)` stalls.

```mermaid
flowchart LR
    subgraph N0["NUMA Node 0 (128 GiB DDR4, Cores 0-13)"]
        G0["CUDA 0: RTX 5060 8GB (Blocks 0-9)"]
        G2["CUDA 2: RTX 3060 12GB (Blocks 19-28)"]
        P0["Socket-0 HostArena + CpuMxfp4Pool (22.31 GiB, 28t)"]
        G0 <-->|"Local PCIe DMA + 0.97 GiB Borrow"| P0
        G2 <-->|"Local PCIe DMA + 0.97 GiB Borrow"| P0
    end
    subgraph N1["NUMA Node 1 (125 GiB DDR4, Cores 14-27)"]
        G1["CUDA 1: RTX 5060 8GB (Blocks 10-18)"]
        G3["CUDA 3: RTX 3060 12GB (Blocks 29-39)"]
        P1["Socket-1 HostArena + CpuMxfp4Pool (22.31 GiB, 28t)"]
        G1 <-->|"Local PCIe DMA + 0.96 GiB Borrow"| P1
        G3 <-->|"Local PCIe DMA + 1.00 GiB Borrow"| P1
    end
    G0 -->|"Wavefront Bridge"| G1
    G1 -->|"Wavefront Bridge"| G2
    G2 -->|"Wavefront Bridge"| G3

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

## Advantages Over Standard Project Maya & Strata

This repository focuses on pushing **mixed consumer GPUs** (e.g., `RTX 3060 12 GB Gen3 x16 + RTX 5060 8 GB Gen3 x8`) and **dual-socket AVX-2 CPU servers** beyond standard single-topology baselines:

| Capability | Advantage in `fast-multi-gpu-cpu-maya` | Verified Impact |
| --- | --- | --- |
| **Cooperative Mixed-GPU + CPU EXL3 Streaming** | Lock-free owner + peer GPU EXL3 streaming (`DS4_EXL3_STREAM=1\|2`), Copy-Engine DMA (`CE=1`), and `%globaltimer` EMA auto-scheduling (`AUTO=1`) | **3–8× lower peer wait** (`0.046–0.176 ms/job`) |
| **Asymmetric Prefill & YOCO Rebalancing** | YOCO Pass 1 rebalancing, per-GPU staging rings/slabs (`DS4_RING_MB`, `DS4_ATTN_SLAB_MB`, `DS4_W16_MB`), coalesced H2D DMA (`DS4_STREAM_COALESCE`), and `cublasGemmEx` fat-batch fallback (`DS4_X3_FAT_ROWS=64`) | **+29.8%–31.0%** (`1.60bpw` to **`1,777.9 tok/s`**), **`1,288.9 tok/s`** (`2.9bpw`) |
| **AVX-2 `half_span` Fold & Broadwell `W16` Kernel** | Port-5 bit-exact AVX-2 fold + `W16`-buffered FMA without requiring AVX-512 hardware | **-20% to -24%** EXL3 CPU decode latency |
| **1M NemoChonk TensorCore, CUDA Graphs, `.nc_eprof` & Lossless Spec** | `M_tile=64` MXFP4 WMMA + `M_Q=32` BF16-TC DSA Indexer, `T=1` CUDA Graphs (`STRATA_NC_GRAPHS=1`), pinned zero-`memcpy` DMA + Aged-LFU + `T<32` promo rate limit, `NCEPROF1` `.nc_eprof` hot-expert preloading (`--eprof 1`), `--lookup-max-t 12` (up to `16`) TC verify, `--head-fp8 -1\|0\|1`, AVX2 `clamped_relu2` + `cur_direct_t1_` static CPU path, and `422B` 8-head DSA + `POSIX_FADV_DONTNEED` | **`49.86 tok/s`** Base (`+49.0%` vs `33.47`), **`55.13 tok/s`** Spec (`2.95 tok/step`), **`3,342.5 tok/s`** (`300K` PF), **`92.0%`** warm hit |
| **True Per-NUMA-Node RAM & Zero-Spin Socket Pools** | `MPOL_BIND` per PCIe NUMA node with 85% headroom budgeting, `ScopedNumaBind` DMA buffers, Core 0 reserved per socket for CUDA/HTTP, SMT siblings parked (`13+13t`), immediate CV idle sleep (`0` spin-yield burn), and adaptive decode tile sizing | Balanced **`22.31 + 22.31 GiB / 13 + 13t`**, **`4.3–8.4%` active CPU usr** (`91–95%` idle), **`VmSwap: 0 kB`** |
| **Hy4.1-Flash 100% Unified Lend/Borrow, THP RAM-Pin & TC/Flash Decode/Prefill** | Direct anon 2 MiB THP RAM-pin (`--mmap-experts off --ram-engram`, `100%` NUMA local, `100%` full Engram in RAM), **100% unified lend/borrow** (`2,750` slots / `2,850` on `spec=0`: prompt arena + 12 KV tails incl. Layer 0 + 12 `l.pooled` tails + lendable `DFly2.1` + Vision), `HY4_ATTN_TC=1` + `HY4_ATTN_FLASH=1`, 2-barrier fused AVX-2 CPU lane, overlapped `sh_down`, and pipelined 4-GPU prefill | **`442.6 tok/s`** `24K` PF (**`4.2×`**), **`21.33–21.78`** greedy mean, **`29.72 tok/s`** edit, **`VmSwap: 0 kB`** |
| **Meta Muse-Glimmer 1.5 (`strata-glimmer`) 1–8 GPU DP Partition** | Extends upstream Strata's 1–2 GPU engine to **`--gpus 1..8`** with minimax fill-ratio DP layer splitting (`plan_glimmer_placement`), all-pairs P2P + pinned host bounce fallback, cross-GPU DFlash-2 tap staging, and tail LM-head headroom accounting | **`27.3–29.3 GiB`** VRAM across 4 mixed GPUs (`0..18..29..41..52`), up to **`56.47 tok/s`** decode / **`471.9 tok/s`** PF (`16K–128K` `fp16` KV) |
| **Unlimited Max Thinking & Live Monitor Prefill Telemetry** | `reasoning_effort=max`, unlimited `thinking_budget=0` / `default_max_tokens=0`, plus real-time chunked prefill speed + 1-Hz sparklines on `/metrics` | No 2048-tok thinking cutoff; live prefill + decode tracking |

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
| Coalesced prefill H2D expert DMA | `DS4_STREAM_COALESCE=1` | local opt | Precomputes contiguous layout equivalence (`l.hl_contig`) at load and collapses 9 `cudaMemcpyAsync` calls per streamed `NH==1` expert into 1 |
| Fat-batch EXL3 cuBLAS prefill | `DS4_X3_FAT_ROWS=64` | local opt | Routes EXL3 experts with `>= N` rows through zero-extra-VRAM `reconstruct_inner_rows` + `cublasGemmEx`, skipping them cleanly via `exl3::SetArgs::skip_ge` |
| Per-GPU prompt slab & ring sizing | `DS4_RING_MB`, `DS4_ATTN_SLAB_MB`, `DS4_W16_MB` | local opt | Accepts comma-separated per-GPU values (e.g. `512,512,384,512`) so fast cards get deeper PCIe/compute workspaces without crowding 8 GB cards |
| Decoder tail / prefill lending / RAM residency | `DS4_TAIL_PREFILL=1`, `DS4_ENGRAM_RAM=1`, `DS4_REQUIRE_ALL_RAM=1`, `--reserve-pct`, `--prefill-chunk-max`, `--ram-resident` | upstream + prior syncs | Full 1M prompt lending, two-pass encoder/decoder prefill, Engram caching, Monitor dashboard, OpenAI/Anthropic/Responses API |
| Hy4.1-Flash direct anon RAM-pin & full RAM Engram | `--mmap-experts off --ram-engram`, `HY4_RAM_CUDA_REG=0`, `HY4_RESERVE_GB=0.35,0.25,0.22,0.22`, `HY4_PIN_REQUIRE=1` | local opt | Loads all 20,992 experts (`176 GB`, `100%` NUMA local) + 100% full Engram (`47.52 GB`, `0.01 ms/window`) into 2 MiB THP `mlock`'d anon RAM (`VmLck 208.85 GiB`, `Cached 8.5 GiB`, `VmSwap 0 kB`, `0` NVMe reads); `HY4_RAM_CUDA_REG=0` reclaims `1.41 GiB` GPU page tables (`+185` VRAM slots, `-115 s` load) |
| Hy4.1-Flash 100% unified lend/borrow, TC/Flash & optimal DFly2.1 | `HY4_PREFILL_SPLIT=1`, `HY4_ATTN_TC=1`, `HY4_ATTN_FLASH=1`, `HY4_KV_GROW=1`, `HY4_ARENA_BORROW=1`, `HY4_AB_LIVE=2`, `HY4_DRAFT_OPT=1` | local opt | 100% unified lending/borrowing (`2,750` slots / `2,850` on `spec=0`: prompt arena + 12 KV tails incl. L0 + 12 `l.pooled` tails + lendable `DFly2.1` + Vision), `HY4_ATTN_TC=1` (1.4× Q8 KV decode) + `HY4_ATTN_FLASH=1` (`431.5 / 442.3 / 442.6 tok/s` @ `4K/8K/24K`), 2-barrier fused AVX-2 CPU lane + overlapped `sh_down` (`21.33–21.78` mean, `29.72` edit, `20.7–21.1` live HTTP) |

### Key `DS4_EXL3_STREAM` & Prefill Tuning Knobs

| Env | Typical Value (`1.60bpw` / `2.9bpw`) | Purpose |
| --- | --- | --- |
| `DS4_EXL3_STREAM` | `2` / `2` | `1`: owner pull only; `2`: owner + lock-free peer GPU streaming |
| `DS4_EXL3_STREAM_CE` | `0` / `0` | `0`: SM warp pull (recommended for stability & tight VRAM); `1`: async Copy Engine DMA |
| `DS4_EXL3_STREAM_AUTO` | `1` / `1` | Dynamically update per-GPU `sm_gbps`/`dma_gbps` via GPU timestamps |
| `DS4_EXL3_STREAM_PEER_MAX` | `2,2,2,2` / `1` | Max experts per peer GPU per layer window (scalar or comma-list, up to `kPeerSlots=4`) |
| `DS4_EXL3_STREAM_OWNER_OVH_MS` | `0.25` / `0.25` | Fixed per-owner dispatch overhead bias in ms |
| `DS4_EXL3_STREAM_PEER_OVH_MS` | `0.10` / `0.10` | Fixed per-peer dispatch overhead bias in ms |
| `DS4_EXL3_STREAM_CPU_MS` | auto / `0.41` | Initial CPU cost hint per expert unit before EMA warms up |
| `DS4_PACKED_INTERLEAVE` | `1` / `1` | `1`: interleave layers across NUMA nodes for PCIe bandwidth; `2`: strict per-layer `MPOL_BIND` |
| `DS4_RING_MB` | `512,512,384,512` / `320,384,384,320` | Prefill H2D pinned staging ring size in MiB (scalar, `auto`, or per-GPU list) |
| `DS4_ATTN_SLAB_MB` | `32,32,24,32` / `16` | Prefill attention batch slab MiB (scalar or per-GPU list) |
| `DS4_W16_MB` | `64,64,48,64` / `32` | Prefill FP16 weight scratch MiB (scalar or per-GPU list) |
| `DS4_X3_FAT_ROWS` | `64` / `64` | Min expert row count routed to `cublasGemmEx` (`0`: disable) |
| `DS4_STREAM_COALESCE` | `1` / `1` | Coalesce contiguous `NH==1` expert DMA copies (`0`: 9 separate copies) |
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
| `src/hy4/` | Native **Hy4.1-Flash** (`maya-hy4`) heterogeneous CUDA + AVX-2 engine (1M `q8` DSA KV, `Mix-256G` Q8_0/BF16 single-pass `NT=2..8` AVX2 lane, direct anon 2 MiB THP RAM-pin `--mmap-experts off --ram-engram`, per-GPU `HY4_RESERVE_GB`, pipelined 4-GPU parallel prefill `HY4_PREFILL_SPLIT=1`, shape-aware `cuBLAS`/GEMV BF16 decode, optimal-stopping multi-GPU **DFly2.1** `HY4_DRAFT_OPT=1`, fast O(V) penalized sampling, full-cache live adaptive `HY4_ARENA_BORROW` + `HY4_AB_LIVE=2`, 4.19M-px vision) |
| `src/nemochonk/` | Native **Mistral 5 NemoChonk-Nano-95B / Flash-422B** CUDA + AVX-2 engine (`strata-nemochonk`), scaled FP8 KV & `1M` DSA, DP GPU balancer, Strata Web UI server |
| `src/glimmer/` | Native **Meta Muse-Glimmer 1.5 30B** (`strata-glimmer`) cleanroom CUDA / AVX-2 engine ported from Strata (`v0.2.40`) and extended to `--gpus 1..8` DP fill-ratio layer splitting, DFlash-2 drafting, and bit-plane LM head |
| `src/kernels/` | CUDA kernels (`exl3.cu`, `glm_fast.cu`, …) and CPU lane (`exl3_cpu.cpp`, AVX-512/AVX-2/ggml-cpu dots) |
| `src/core/`, `src/platform/`, `src/ngram/`, `src/spec/` | Runtime, memory pinning, n-gram reader, suffix drafter & speculation policy |
| `serve/` | HTTP server (OpenAI, Anthropic, Responses API), chat templates, MCP tools, telemetry & web dashboard |
| `tools/ds4/` | Packers (`pack.py`, `pack_gguf.py`, `drafter_pack.py`, `vision_pack.py`), profiler, reference checkers |
| `tools/hy4/` | Hy4.1-Flash GGUF packer (`pack_gguf.py`), DFly2.1 converter (`dfly21_to_gguf.py`), and direct RAM-pin 1M launchers (`start-hy4-1m-rampin.sh`, `restart-hy4-1m-clean.sh`) |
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
cmake --build build --target maya-hy4 -j   # Hy4.1-Flash (add -DMAYA_BUILD_HY4_TESTS=ON for unit tests)

# Standalone strata-glimmer (Muse-Glimmer 1.5 30B; zero llama.cpp/GGML dependencies):
cmake -S src/glimmer -B build-glimmer -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-13 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_ARCHITECTURES="86;120a"
cmake --build build-glimmer --target strata-glimmer -j   # or pass -DMAYA_BUILD_GLIMMER=ON at repo root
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

> [!IMPORTANT]
> On `2.9bpw` (~198 GB trunk + Engram), keep ~240+ GiB RAM free (avoid heavy VMs running alongside it)
> so the engine holds `VmSwap: 0 kB`.

### Run DeepSeek-V4.1-Flash 2.9bpw (`1M` Context, Fast RAM-Pinned Launcher)

The tuned 1M launcher uses RAM-pinned experts (`--mmap-experts off`), a **20 GiB** (lazy) Engram
row cache, the clean read-only expert profile, and 6 GB pinned Engram FP8 scale tables mapped
directly into the engine for zero-syscall reads (`tools/ds4/pin_scales` + `tools/ds4/start-ds4-1m-fast.sh`):

```bash
cd /home/gopi/strata-deepseek4
tools/ds4/start-ds4-1m-fast.sh
```

To stop an existing server/engine, wait for RAM release, drop caches/swap, and start the locked config in one step:

```bash
tools/ds4/restart-ds4-1m-clean.sh
```

- The launcher stops any page-cache `pin_experts` daemon, pins the two Engram scale tables in RAM,
  drops clean model page cache to prevent double-residency swap, and starts
  `maya-ds4-1214-1m-rampin.json`.  Startup copies ~200 GB of experts into anonymous RAM
  (~7 min on this NVMe when page cache is cold); keep `VmSwap: 0 kB`.
- The scale pin removes half of the random 4 KB Engram reads that previously stalled GPU0/GPU2
  (Engram layers 1 and 14), maps both scale tables into the engine for direct memcpy reads
  (no per-row scale `pread` syscall), and has an `mlock` watchdog to restore reclaimed pages.
- **20 GiB Engram row cache (`DS4_ENGRAM_CACHE_MB=20480`, lazy allocation):** keeps rows across many
  short prompts / multi-turn sessions and lets whole-prompt Engram prefetch cover up to 1M context.
- **Multi-GPU Engram prefetch (`DS4_ENGRAM_PREFETCH=1`, enabled in the RAM-pin config):**
  per-Engram-layer prefetch workers read both Engram tables into the 8 GB row cache while compute
  runs, so GPU0/GPU2 no longer stall on cold row fetches after start-up.
- **CPU + GPU prompt prefill (EXL3 CPU-share path):** short chunks/tail layers offload a suffix of
  routed experts to the 28-core CPU lane while the GPUs stream the rest; adaptive cost model avoids
  taking experts that are slower on the CPU. Measured: 512 tok 9.29 s (vs 12.15 s), 1024 tok
  14.14 s (vs 16.86 s), 3K 13.68 s warm / 14.34 s cold (vs 15.47 / 17.41 s), 10K 19.63 s warm /
  21.87 s cold (vs 22.06 / 24.69 s), 100K 74.60 s = **1,340.2 tok/s** (vs 80.78 s / 1,237.5).
- **Short prompts:** `DS4_CHUNK_MIN=64` routes 64–511 token prompts through the chunked CPU+GPU
  path instead of windows; 132-token code prompts improved **4.18–4.74 s → ~3.3–3.5 s**.
  `DS4_PREFILL_CPU_SORT=1` orders the CPU-share host list by the read-only profile, and
  `DS4_PREFILL_CPU_CHEAP=1` selects the actual lowest-row experts per layer (re-sorting the chunk so
  the GPU still streams one contiguous prefix): **132 tok 3.28→2.07 s, 516 tok 5.94→4.63 s,
  1028 tok 8.47→6.24 s, 1540 tok 9.18→7.44 s, 2052 tok 10.00→7.37 s, 3004 tok 12.33→9.17 s**
  (~19–37% faster); 10K warm 19.17 s, 100K warm 73.22 s / 1,365 tok/s.
  `DS4_YOCO_MIN=1` + `DS4_YOCO_CUT_ROWS=1` enables an intra-chunk YOCO cut below the old 1152-token
  skip cliff; >=1152-token prompts keep the split-chunk pipeline.  `DS4_PREFILL_CPU_MAX_T=8192` was
  tested and rejected (10K warm 19.63 → 23.82 s: four GPUs contend for the single CPU lane); default
  4096 stays.
- **Measured (4-GPU FastMaya, 247 GiB RAM, engine `VmSwap: 0 kB`):**
  - Cold **62,055-token** prompt: **55.2 s = 1,124.6 tok/s** prefill, 8.34 GB disk read; **21.22 tok/s**
    decode at 62K context.
  - Cold **450,004-token** prompt: **384.6 s = 1,169.9 tok/s** prefill, 45.7 GB disk read;
    **24.91 tok/s** decode at 450K context (vs 903 tok/s / 12.66 tok/s with page-cache experts).
  - Short decode (512 tokens, code/ocean): **19.97 / 17.75 tok/s**, mean **18.86 tok/s**,
    expert-cache hit 75.2%, CPU-lane share 24.9%.
  - GPU checks: with multi-GPU Engram prefetch enabled, a fresh 100K repo-code prompt had GPU0/GPU2
    idle only 3/4 of 83 samples (vs 14/19 of 109 before prefetch) and finished in **80.78 s =
    1,237.5 tok/s** vs **106.93 s = 935.0 tok/s** (+32%) on the same prompt.
- **Repo code-context sweep** (random source chunks from this repo, fresh prompts, 256 decode tokens):

  | Context | Prompt tokens | Prefill | Decode | Disk read |
  |---|---:|---:|---:|---:|
  | 3K | 3,003 | 16.18 s = **185.6 tok/s** | 14.66 s = **17.46 tok/s** | 0.37 GB |
  | 10K | 10,001 | 22.13 s = **451.9 tok/s** | 14.35 s = **17.84 tok/s** | 0.98 GB |
  | 60K | 59,646 | 82.68 s = **721.4 tok/s** | 13.98 s = **18.31 tok/s** | 5.51 GB |
  | 100K | 99,970 | 137.85 s = **725.2 tok/s** | 14.85 s = **17.24 tok/s** | 7.49 GB |
  | 400K | 399,862 | 345.61 s = **1,157.0 tok/s** | 13.26 s = **19.31 tok/s** | 23.63 GB |

  - The 60K/100K averages are dragged down by intermittent ~10–20 s slow chunks (cold Engram row
    reads): the 400K run had the same ~50 s penalty but amortized it over 4× tokens. A monitored
    fresh 100K run confirmed this with `nvidia-smi dmon`: GPU0/GPU2 were idle in ~20% of samples
    vs ~3–4% for GPU1/GPU3 during prefill.
  - **Prefetch A/B on identical fresh 99,973-token repo-code prompt:** baseline **106.93 s =
    935.0 tok/s**, disk 9.67 GB, first chunk 48 s, GPU0/GPU2 idle 14/19 of 109 samples; prefetch
    **80.78 s = 1,237.5 tok/s**, disk 9.66 GB, first chunk 22 s, GPU0/GPU2 idle 3/4 of 83 samples.
    400K verification: 399,897 tokens in **337.18 s = 1,186.0 tok/s**, disk 28.5 GB, engine
    `VmSwap: 0 kB` (disk-throughput bound; `Engram prefetch: auto whole`, 19.2M/32.5M rows).
- Details, benchmark logs, and the page-cache comparison: [docs/PREFILL-FIX.md](docs/PREFILL-FIX.md).

### Run Mistral 5 NemoChonk-Nano-95B (`1M` Context, Web UI, Unlimited Max Thinking)

Build `strata-nemochonk`:

```bash
cmake -S src/nemochonk -B build-nemochonk -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-nemochonk -j
./build-nemochonk/nc_unit_test
```

Launch with **1,048,576 (`1M`) context**, **Reasoning Effort `max`**, **unlimited output/thinking budget (`default_max_tokens=0`)**, official sampling (**`temperature=1.0`, `top_p=1.0`, `min_p=0.005`, `top_k=0`**), **full native BF16 precision** (`--kv-fp8 0 --dense-fp8 0 --head-fp8 0`, `STRATA_NC_CPU_MXFP4_Q8=0` exact FP32 CPU dots; optional FP8 flags trade precision for higher speed & more VRAM expert slots), **Lend & Borrow (`--borrow 1`)**, **TensorFold DFlash2 + Suffix speculative decoding (`--dflash2 ... --dflash2-depth 1 --spec auto` with `STRATA_NC_BATCH_DF2=1`, lossless against exact BF16 target logits)**, **native Vision (`--vision 1`)**, **KV prefix cache + GDP checkpoints**, and **zero-spin per-NUMA-node CPU pools**:

```bash
# Persistent launch/restart scripts (same pattern as tools/ds4):
#   /home/gopi/strata-deepseek4/tools/nc/restart-nemochonk-1m-clean.sh   # clean restart, validated 1M config
#   /home/gopi/strata-deepseek4/tools/nc/restart-nemochonk-1m.sh         # symlink to the clean script
#   /home/gopi/strata-deepseek4/tools/nc/start-nemochonk-1m-fast.sh [lowram|config.json]
# Detached: setsid nohup /home/gopi/strata-deepseek4/tools/nc/restart-nemochonk-1m-clean.sh > /tmp/nc_start.log 2>&1 < /dev/null &
# Optional DS4-style deep memory cleanup: NC_CLEAN_MEMORY=1 .../restart-nemochonk-1m-clean.sh
#
# Recommended (uses nemochonk-nano-1m.json: full-precision BF16 KV/dense/head + FP32 CPU MXFP4 dots, DFlash2 d=2 tap=next_read_rms, --splits 9,12,13,6, --vram-reserve-gb 0.25, mix scheduler MIX_T=4096, CPU_HT=0, CPU_SPIN_US=0, lazy vision):
cd /path/to/fast-multi-gpu-cpu-maya && exec /usr/bin/numactl --interleave=0,1 \
  "/path/to/project-maya/.venv/bin/python" \
  "/path/to/fast-multi-gpu-cpu-maya/serve/server.py" \
  --engine nemochonk \
  --config "/path/to/fast-multi-gpu-cpu-maya/nemochonk-nano-1m.json" \
  --port 8080 --open

# Verified validated NemoChonk prefill/concurrency/MTP/resource progress map: docs/NEMOCHONK-PROGRESS.md (+ docs/nemochonk-progress.svg)
# Host-RAM-constrained config (saves ~20 GiB RSS via static eprof placement, ~3-10% slower): nemochonk-nano-1m-lowram.json
# Alternative: invoke the binary directly with native MTP (needs --mtp 1 --mtp-depth 2; single-stream ~53-57 tok/s, +1.6 GiB host experts):
cd /path/to/fast-multi-gpu-cpu-maya && STRATA_NC_BATCH_MTP=1 exec /usr/bin/numactl --interleave=0,1 \
  "/path/to/fast-multi-gpu-cpu-maya/build-nemochonk/strata-nemochonk" \
  --model "/path/to/NemoChonk-Nano-95B-A7B-Preview" \
  --gpu-ids 0,1,2,3 --ctx 1048576 --chunk 4096 --vram-reserve-gb 0.35 \
  --promote 4 --eprof 1 --kv-fp8 1 --dense-fp8 1 --head-fp8 -1 --borrow 1 \
  --mtp 1 --mtp-depth 2 --spec auto --lookup-max-t 12 --vision 1 \
  --reasoning max --temp 1.0 --top-p 1.0 --min-p 0.005 --top-k 0 \
  --host 0.0.0.0 --port 8080 --web-dir "/path/to/fast-multi-gpu-cpu-maya/serve/web" --open
```

### Run Mistral 5 NemoChonk-Flash-422B (`TTGAI`, `1M` Context, Architecture-Aware Split)

Runs `TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300` (`ml5_mxfp4_pruned_v1` early-layer pruning, `196 GB`, `7.64 GiB` FP8 KV @ `1M`) with **Suffix Lookup ON + token-EMA windowing** (`--spec auto --lookup-max-t 16 --spec-max 15`; zero extra RAM, lossless), **MTP OFF** (`--mtp 0`; depths 1–3 were swept: depth 1 is best model-based at ~1.8 tok/step but only +1–6% warm single-stream decode while adding +6.6 GiB host experts/+0.64 GiB MTP KV and losing 5.5% VRAM slots; depth 2 flat/mixed; depth 3 slower at ~11.2–12.8 t/s because 4-row verify streams cold experts per row), **`STRATA_NC_PIN_HOST=0`**, **`STRATA_NC_MOE_TASK_CAP=8192`**, **GPU order `2,1,0,3` + explicit split `11,10,14,17`** (both 8 GB 5060s on pruned early blocks; both 12 GB 3060s on heavy late blocks, all 4 GPUs borrowing successfully → **1,450/18,432 = 7.9%** VRAM expert slots, +23% vs baseline), **`STRATA_NC_SCHED=mix` + `STRATA_NC_MIX_T=4096`**, **`STRATA_NC_PIPE_CHUNK=4096`**, **`STRATA_NC_NUMA_INTERLEAVE=2`**, and fused wide-residual dual-read / write+read kernels (`nc_wide_read2_rmsnorm`, `nc_wide_write_read_rmsnorm`, bit-exact in `nc_unit_test`). A lower-CPU preset `nemochonk-flash-422b-1m-lowcpu.json` omits NUMA interleave (~1.5× lower active CPU, ~7–14% slower decode/mixed walls); full speculative-decoding search, layer map and validated tables in [docs/NEMOCHONK-FLASH-PROGRESS.md](docs/NEMOCHONK-FLASH-PROGRESS.md):

```bash
cd /path/to/fast-multi-gpu-cpu-maya && exec /usr/bin/numactl --interleave=0,1 \
  "/path/to/project-maya/.venv/bin/python" \
  "/path/to/fast-multi-gpu-cpu-maya/serve/server.py" \
  --engine nemochonk \
  --config "/path/to/fast-multi-gpu-cpu-maya/nemochonk-flash-422b-1m.json" \
  --port 8080 --open
```

### Run TernaryNet T-NemoChonk-Flash-422B-A24B-Preview-GGUF (`mistral-large5`, 105 GB)

Native GGUF loading and VRAM-cached inference for [`TernaryNet/T-NemoChonk-Flash-422B-A24B-Preview-GGUF`](https://huggingface.co/TernaryNet/T-NemoChonk-Flash-422B-A24B-Preview-GGUF)
(`general.architecture="mistral-large5"`, 3 shards, 1.99 bpw, text-only — keep `--vision 0`): raw wide-residual logits/retention,
head-before-updates GDP layout + prebaked `ssm_a`, Prism Hadamard-folded weights (fused GPU FWHT + Q8 kernels and
AVX2 FWHT), coalesced 5-bit **`U27_5`** dense linears (`160 B/256w`, **-4.61 GiB VRAM / -37.5% dense BW**, `87–93%`
peak GDDR BW), folded GDP/DSA input stacking + `graph_dsa_shared_t1` CUDA Graph, borrowable `d_had_scratch` +
`borrow_deq` (`+1.50 GiB` VRAM freed), **two-pool size-classed VRAM expert cache** (separate `U9_2_D` + borrowable-tail
`T3_2_D` pools, `.nc_eprof` hot preload, `--promote 4` class-aware Aged-LFU, `--borrow 1` T3-tail lending, 128 B-coalesced
tiered GPU DP4A kernels at `84–89%` peak BW), and a **zero-shuffle de-interleaved 4-row AVX2 CPU path** (`NcCpuActDeint128`,
1-to-1 52-thread pinning, `114.99 GiB` NUMA-interleaved host arena). **Native external MTP head support**:
[`tools/nc/convert_mlx_mtp.py`](tools/nc/convert_mlx_mtp.py) extracts Mistral's original Flash-422B draft head from
`mlx-community/NemoChonk-Flash-422B-A24B-Preview-oQ4e-mtp@c01ffa8780a21de45346f751bc9891bbb5cd7842` into a standalone `6.52 GB`
(2,072-tensor) `--mtp-dir` layout (`--mtp 1 --mtp-dir /mnt/nvme/T-NemoChonk-Flash-422B-MTP --mtp-depth 1`); its 512 MXFP4 experts
**share the last GPU's tiered T3 slot-major lend/borrow arena** as one extra per-slot layer (`t3_per_layer` slots, host copies
for overflow/restore, tail slots lent/restored with T3 tail, `+5.58 GiB` host arena = `120.57 GiB` total). `1M` MTP requires the
12 GB RTX 3060 last (`2,3,1,0` / `13,15,11,13`, optional `nemochonk-ternary-flash-422b-1m-mtp.json`); `2,3,0,1` OOMs at `1M` MTP
(`cudaMalloc(2260 MiB)` on 8 GB RTX 5060 GPU 1). On the 4-GPU rig (`2x RTX 5060 8 GB + 2x RTX 3060 12 GB`,
`CUDA_DEVICE_ORDER=PCI_BUS_ID`, topology-aware **`2,3,0,1` / `10,16,15,11`** — 1 cross-NUMA hop, RTX 5060 hosting the
`Q6_K` LM head): **`3,876/18,432` (21.0%)** VRAM slots at `--ctx 8192` plain (**`2,626/18,432` / 14.2%** at `1M` FP8 KV
with suffix, **2.58×** prior `1,017`), **`125.9 tok/s`** `pp 512`, **`23.55 tok/s`** greedy chat decode (`90.9%` VRAM hit,
`8.0×` over initial `2.95 tok/s` CPU-only), **`30.16 tok/s`** verbatim suffix copy (`89.0%` accept, `5.87 tok/step`), and
with **`STRATA_NC_PIN_HOST=1`** (RAM-pinned direct promo DMA) **`19.34–20.27 tok/s`** cold/promo `--bench --tg 16`
(**+52–60%** over unpinned) and **`19.59 tok/s`** at `1M` context (`57.3 ms` borrow restore, **-33%**). With **Wave 7 native MTP optimizations** (exact-M `U27_5` & `Q6_K` DP4A GEMV at `90–94%` GDDR peak, multi-row small-count `k_tier_moe_*_grouped_mr` `2.1–2.5×` faster, 2-row × 2/3-tok deint128 AVX2 CPU kernels + static Phase 0 + 52-thread HT wake `1.46×` faster, FP8-B32 MTP dense weights, full-262K `MXFP4-B32` draft head `STRATA_NC_DRAFT_HEAD_Q4=1` cutting `d=1` draft `6.85 → 4.42 ms`, per-GPU budgeted `T>1` Aged-LFU promotions, and rebalanced `2,3,1,0` / **`13,15,11,13`** split; 0 register spills across `sm_75;80;86;89;90;120`), `nemochonk-ternary-flash-422b-1m-mtp.json` (`1M` ctx, `PIN_HOST=1`, `--mtp 1 --mtp-depth 1 --spec auto`, `120.57 GiB` host, `2,221/18,944` 8-slot HTTP VRAM experts) reaches **`29.02 tok/s`** (`d=1`) / **`30.97 tok/s`** (`d=2`, `+46.3%` vs `21.17` baseline) on CLI `1M` greedy code, **`28.43 tok/s`** (`+43.2%` vs `19.86`) on CLI `1M` stochastic `--reasoning max --temp 1.0`, and **`29.92` (cold) / `31.38 tok/s` (warm greedy code) / `25.47 tok/s` (stochastic reasoning) / `34.34 tok/s` (suffix repeat)** on live 8-slot HTTP+SSE serving (`swap=0`, `7.60s` clean `SIGTERM`). **Standalone GGUF MTP variants**
(`BF16` 23.08 GB, `Q8_0` 12.26 GB, `Q4_K` 6.49 GB) are also supported via `--mtp-dir <file.gguf>` and generated with
[`tools/nc/convert_mtp_gguf.py`](tools/nc/convert_mtp_gguf.py) (stacked expert stacks `mtp_layers.0.ffn_up_exps.weight` /
`ffn_down_exps.weight`); on the same 4-GPU rig all three validated with `15/16` accepted (`93.8%`, `1.94 tok/step`) and
coherent identical 32-token output, and Q4_K/Q8_0 plain `--spec none` decode is coherent after the `gl.d_act_q8` head
re-quantize fix (`ac0e87a2b`). Benchmarks & optimization by **Gopi ([@gopinath87607](https://github.com/gopinath87607))** — [`fast-multi-gpu-cpu-maya`](https://github.com/gopinath87607/fast-multi-gpu-cpu-maya). The checkpoint
is by **TernaryNet**, derived from **Mistral AI**'s `NemoChonk-Flash-422B-A24B-Preview` under the Mistral 5 Ecosystem
Open-Weight License; benchmarks & optimization in this repo are by **Gopi ([@gopinath87607](https://github.com/gopinath87607))** —
[`fast-multi-gpu-cpu-maya`](https://github.com/gopinath87607/fast-multi-gpu-cpu-maya). See
[docs/NEMOCHONK.md](docs/NEMOCHONK.md#ternarynet-t-nemochonk-flash-422b-a24b-preview-gguf-mistral-large5-105-gb) for
details, `nemochonk-ternary-flash-422b-1m.json` (default MTP off), and `nemochonk-ternary-flash-422b-1m-mtp.json` (optional
native MTP depth 1):

```bash
cd /path/to/fast-multi-gpu-cpu-maya && exec /usr/bin/numactl --interleave=0,1 \
  "/path/to/project-maya/.venv/bin/python" \
  "/path/to/fast-multi-gpu-cpu-maya/serve/server.py" \
  --engine nemochonk \
  --config "/path/to/fast-multi-gpu-cpu-maya/nemochonk-ternary-flash-422b-1m.json" \
  --port 8080 --open
```

### Run Hy4.1-Flash-Abliterated `Mix-256G` (`maya-hy4`, `1M` Context, Direct RAM-Pin, 4-GPU Parallel Prefill & Optimal DFly2.1)

Native `1M`-context, **100% lossless (`HY4_Q4X=0`)** multi-GPU + dual-socket CPU inference for
[`orcarouter/Hy4.1-flash-abliterated-GGUF`](https://huggingface.co/orcarouter/Hy4.1-flash-abliterated-GGUF)
(`Mix-256G`, 221.86 GiB, Q8_0 + BF16 experts, Engram Q5_1, 4.19M-px vision via `mmproj-Hy4.1-Flash.gguf`, 0 B permanent
vision VRAM): **direct anonymous 2 MiB THP RAM pinning** (`--mmap-experts off --ram-engram`, `208.85 GiB VmLck`,
`Cached 8.5 GiB`, **`VmSwap 0 kB`**, `100%` NUMA local via 32-expert contiguous blocks, `100%` full 47.52 GB Engram in
RAM at **`0.010–0.020 ms/window`** with **0 NVMe reads** during inference, `HY4_RAM_CUDA_REG=0` reclaiming `1.41 GiB` of
GPU page tables for `+185` VRAM slots and `-115 s` faster `357.3 s` load), **pipelined NUMA-local 4-GPU + CPU parallel
prefill (`HY4_PREFILL_SPLIT=1`, `--chunk 4096`, `HY4_ATTN_SUB=512`, `HY4_FAT_ROWS=32`)** lifting prefill **4.02×** staged
(`pp 4096/8192`: **`427.4 / 414.0 tok/s`**; **`495.1 / 479.8 tok/s`** with `HY4_RAM_CUDA_REG=1`), single-pass `NT=2..8`
AVX-2+FMA+F16C CPU lane (`109–118 GB/s`), shape-aware `gemv8_bf16` + `cuBLAS` BF16 decode (`305–421 GB/s`), **optimal-stopping
multi-GPU DragonFly 2.1 (`HY4_DRAFT_OPT=1`, `HY4_DRAFT_ALPHA=0.30`)** (`8.92 ms/round`), **fast O(V) penalized sampling**
(`temperature=0.7, top_p=0.95, min_p=0.05, presence_penalty=1.0`) + **`thinking_budget=4096`** (preventing abliterated
10K-token reasoning spirals while cleanly closing `</think:opensource>`), and **`HY4_ARENA_BORROW=1` + `HY4_AB_LIVE=2`**
(`+982` slots / `8.21 GB` -> **`2,534–2,547` VRAM slots**, `50–61.8%` true local VRAM hit, `258 / 175 / 159 / 175 MiB` free
VRAM headroom per GPU). Verified end-to-end over live HTTP `serve/server.py` (`tools/hy4/start-hy4-1m-rampin.sh`): coding
(**18.6 tok/s**, `52.1%` hit), high-effort math reasoning (**18.1 tok/s**, `53.6%` hit), live 5.5K-token Uniswap v3 C#
reasoning under default sampling & thinking budget (**18.8 tok/s**, `69.1%`/`87.3%` DFly2.1 accept, clean answer), code-edit
(**25.7 tok/s**; `27.35` CLI), `7,707`-token prompt (**26.4 s** total vs `84 s` before, **`3.2×` faster**), real `384×384`
PNG multimodal vision (**13.6 tok/s**, `0 B` permanent VRAM), and sustained 512-tok decode (**17.6 tok/s**), all with
**`0.0 GiB` page-cache drift** and **`0.00 MiB` swap delta**. Full architecture, tuning tables, and hardware bandwidth
analysis in [docs/HY4.md](docs/HY4.md).
Benchmarks & optimization by **Gopi ([@gopinath87607](https://github.com/gopinath87607))** — [`fast-multi-gpu-cpu-maya`](https://github.com/gopinath87607/fast-multi-gpu-cpu-maya).

```bash
# Recommended clean direct-RAM-pin launcher (stops prior engines, flushes stale swap, drops shard cache, starts 1M server):
/path/to/fast-multi-gpu-cpu-maya/tools/hy4/restart-hy4-1m-clean.sh

# Or launch directly without sudo swap flush:
/path/to/fast-multi-gpu-cpu-maya/tools/hy4/start-hy4-1m-rampin.sh
```

> [!NOTE]
> - **Decode Pipeline + Project-Maya `v1.2.24` Speedups (`33.47 -> 49.86 tok/s` Base, `55.13 tok/s` Spec):** On `2x RTX 5060 (PCIe 3.0 x8) + 2x RTX 3060 (x16)`, decode throughput previously suffered from `1,232–1,345` eager unthrottled promotions saturating PCIe 3.0 x8, synchronous 4.8 MB `memcpy` staging despite `host_arena.cuda_pinned`, kernel-launch gaps across 40 blocks, futex thundering-herd wakeups, and scalar `std::tanh` calls. Combining `T=1` CUDA Graphs, pinned direct-DMA promo with Aged-LFU + `T<32` budget (`STRATA_NC_PROMO_BUDGET`, default `2/step`), `cur_direct_t1_` static-partitioned AVX2 MoE + `spin_us_=800`, and `project-maya v1.2.24` ports — vectorized AVX2+FMA `nc_clamped_relu2_vec_avx2_impl` (`max_rel=0.00e+00`) and Project-Maya-compatible `NCEPROF1` `.nc_eprof` hot-expert preloading (`--eprof 1`) — boosts pure Base decode (`--promote 4 --spec none --vision 1 --ctx 1048576`) from `33.47` to **`49.86 tok/s` (`92.0%` VRAM hit)** (`869.25 tok/s` @ `4K` prefill), and **`55.13 tok/s`** (`58.0%` accept, `2.95 tok/step`) on realistic code generation with `--spec auto --lookup-max-t 12` while holding **`0.0%` idle CPU**.
> - **Why `--kv-fp8 1 --dense-fp8 1 --head-fp8 -1 --borrow 1 --spec auto` for `1M` context?** Mistral released `NemoChonk-Nano-95B-A7B-Preview` with `12.57 GiB` BF16 dense/embedding weights and `46.22 GiB` MXFP4 MoE experts. `--kv-fp8 1` cuts `1M` DSA KV nearly in half (`cos=0.997578` vs BF16 KV), `--dense-fp8 1` (paired with `--head-fp8 -1` auto-follow) compresses dense linears + `output.weight` to `FP8_B32` (cutting LM head time `4.80 -> 2.50 ms` and freeing `+0.72 GiB` on GPU 3 while routers/norms stay BF16/F32), **`--borrow 1`** lends `0.97–1.00 GiB/GPU` of expert-pool tail only during multi-token prefill chunks (with hot-slot restore afterward), holding **`8,451/14,336` (`58.9%`)** MXFP4 experts resident in VRAM during decode (`42.05 tok/s` across `10K + 3K`, `43.76 tok/s` across `300K + 10K` at `98.7%` VRAM hit rate), while **`--spec auto --lookup-max-t 12 --mtp 0`** runs zero-VRAM `SuffixDrafter` + `DraftPolicy` with up to 16-token zero-scratch TensorCore verification (`temp >= 0`, including `1.0`). Adding `--mtp 1` takes `+0.72 GiB` on GPU 3 (`40.76 tok/s` cold 80-tok warmup, `80.0%` accept, `0`-diff vs baseline). For **`NemoChonk-Flash-422B-A24B-Preview` / `TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300`**, `nc_config.hpp`, `nc_engine.cu`, `nc_kernels.cu`, and `nc_safetensors.hpp` add `idx_heads=8` DSA Indexer (`T=4,16` verified), 12 `FfnKind::NONE` blocks, `ml5_mxfp4_pruned_v1` per-layer pruned MXFP4 expert widths, borrow-aware DP splitting (with idle Gen1 link-speed floor), `POSIX_FADV_DONTNEED` streaming page-cache release, fused wide-residual read2/write+read kernels, and last-GPU workspace-aware cost splitting. Baseline Flash-422B @ `1M` (`nemochonk-flash-422b-1m.json` old auto split `11/18/15/8`, `1,189/18,432` VRAM experts, `VmRSS=181.7 GB`, `VmSwap=0 kB`): `11.77 tok/s` plain decode, `14.35–16.39 tok/s` verbatim Suffix copy (`85–99%` accept), `406.1` (`9K`) / `560.4 tok/s` (`18K`) prefill. The tuned Flash config (`order 2,1,0,3`, split `11,10,14,17`, `mix MIX_T=4096`, `PIPE_CHUNK=4096`, `NUMA_INTERLEAVE=2`, fused wide ops + global wavefront prefill subpools, suffix token-EMA windowing) reaches **1,450/18,432 (7.9%) VRAM experts**, **14.69 tok/s** warm512 decode (14.53 cold512, 13.71 fresh1K; copy/repeat ~22 t/s), **92.1/117.7 tok/s** cold512/fresh1K prefill, **318.7 tok/s** at 10K (baseline 319.2), and cuts mix2/mix3 walls **−34%/−37%** (`19.47 s` / `22.82 s` vs `29.54` / `36.10 s`), with 6-slot aggregate **27.52 tok/s**; MTP depths 1–3 swept (depth-1 best model draft but only +1–6% warm decode for +6.6 GiB host RAM and fewer VRAM slots; depth-3 4-row verify ≈193–205 ms/step slower than plain); full tables, layer map, Mistral vLLM research and rejected experiments in [`docs/NEMOCHONK-FLASH-PROGRESS.md`](docs/NEMOCHONK-FLASH-PROGRESS.md).
> - **Parallel Prefill & Zero-Spin NUMA CPU Pool (`3,342.49 tok/s` @ `300K`):** `M_tile=64` MXFP4 WMMA TensorCore prefill, `M_Q=32` BF16-TC DSA Lightning Indexer with batched 8-bit radix Top-2048 (`k_dsa_hist8_batch`), 128-thread parallel softmax MQA-16, and double-buffered 4-GPU wavefront streaming (`--chunk 4096`) sustain **`2,999.80 tok/s`** (`64K`) and **`3,342.49 tok/s`** (`300K`), pushing active prefill power up to **`142.0W`/`156W` (`91.8%` TDP)** and **`138.5W`/`144W` (`99.3%` TDP)** on the RTX 3060s (`85.6W`/`96W` and `84.0W`/`100W` on the RTX 5060s, `100%` peak SM). `HostArena` (`MPOL_BIND` per PCIe NUMA node with 85% headroom budgeting), `ScopedNumaBind` pinned DMA buffers, Core 0 reservation (`CPU 0,28` & `CPU 14,42`), SMT sibling parking (`13+13t`), and immediate CV sleep cut CPU utilization from `100%` spin (`0.0%` idle) to **`0.13%` idle / `4.3–8.4%` active decode (`91.3–95.5%` idle, `VmSwap: 0 kB`)**.
> - **Multimodal Vision, KV Cache, Tool Calls & Thinking Budget:** Native 30-layer ViT (`--vision 1`, `--image` CLI, OpenAI `image_url`/`input_image`/Anthropic `image`) keeps weights in host RAM (`0 B` persistent VRAM) with `shared_ptr`-pinned encoded cache entries immune to LRU eviction. `prepare_kv_prefix` reuses live LCP + host GDP checkpoints + detached prefix checkpoints with frontier COW isolation and exact assistant tokens (including `reasoning_effort=none` multi-turn alignment and tool-call turns keyed by `(reasoning, content, tool_calls_key)`). OpenAI tool calling uses structured `ToolsHeader`/`ChatToolCall` encoding (preventing control-tag injection from literal `[ARGS]`/`[TOOL_CALLS]` in descriptions or arguments), honors per-request `reasoning_effort` / `enable_thinking` inside `[MODEL_SETTINGS]`, streams prose live before `[TOOL_CALLS]` markers, validates JSON arguments, emits unique per-request `call_<req_id>_<idx>` IDs, and enforces stop-sequence holdback against multi-character token overshoot.
> - **Hardened HTTP Server & FastMaya Concurrent Web UI:** `strata-nemochonk` enforces `SO_RCVTIMEO`/`SO_SNDTIMEO` socket timeouts, a `64 KiB` header cap (`431`), upfront `64 MiB` `Content-Length` enforcement (`413`), overflow-safe incremental chunked body parsing, a `64`-connection cap (`503`), optional `STRATA_NC_API_KEY` Bearer auth, live `POST /v1/strata/cancel`, `/health` `ablate` + `thinking_levels` discovery, `400` rejection of `"ablate": true` when no direction is loaded, exact `/api/tokens` counting with `tools` + `tool_calls`, and one-shot per-GPU fused-MoE ablation flag uploads (`--ablate`, `--ablate-default`, `--ablate-scale`). The **FastMaya** Web UI (`serve/web/`) tracks per-chat in-flight requests (`busyMap`) for simultaneous multi-chat streaming, displays active slot bars (`S0..SN`) in Monitor even for a single slot, and ships **Aurora** (cyan/emerald default), **Ember** (copper/amber), and **Midnight** (indigo/emerald) themes plus Light mode. See [docs/NEMOCHONK.md](docs/NEMOCHONK.md) for full architecture and benchmark details.
> - **Optional HTTP & Scheduler Env Vars:** `STRATA_NC_SCHED=mix|separate|burst` (default `mix`; Nano and Flash configs use `mix`), `STRATA_NC_MIX_T` (`16..4096`; configs `4096` — fits up to 4K prefill + decode token in one mixed forward; lower values measured 5–90% slower in mixed concurrency), `STRATA_NC_PIPE_CHUNK` (default `0` = automatic; Flash config `4096` avoids default 2048 microchunk duplication on 2–4K prompts), `STRATA_NC_NUMA_INTERLEAVE` (`0|1|2`; Flash config `2` forces both-socket interleaved host arenas + global CPU pool — faster decode/mixed at higher active CPU; `nemochonk-flash-422b-1m-lowcpu.json` omits it for local per-NUMA pools), `STRATA_NC_PREFILL_Q` (default `1024`, used by burst only), `STRATA_NC_DECODE_BURST` (default `16`; config `8`, used by burst only), `STRATA_NC_CPU_HT=0` (config sets `0`: disables HT sibling workers during decode; verified ~25–30% lower engine CPU with no speed loss; unset wakes them for `T<=3` small-batch decode), `STRATA_NC_CPU_SPIN_US` (default `800`, config `0`: small additive CPU win with HT parked), `STRATA_NC_VISION_LAZY` (default `1`: load ~4.6 GiB ViT host weights on first image request; `0` restores eager startup load), `STRATA_NC_BATCH_DF2=0|1` (default `1`: single-pass batched `draft_batch` + k-major verify up to `STRATA_NC_BATCH_DF2_MAX_N`, default `3`, at `STRATA_NC_BATCH_DF2_DEPTH`, default `3`, `nemochonk-nano-1m.json` uses `1`, with `STRATA_NC_DF2_BATCH_L4_CTX`, default `8192`), `STRATA_NC_BATCH_DF2_ADAPT=0|1` (default `1`: EMA adaptive fallback to plain batching when concurrent speculation trails plain, re-probing every `STRATA_NC_BATCH_DF2_PROBE`, default `64`, or `96` when `<85%`), `STRATA_NC_DF2_SHORTLIST_K` (default `65536`, `0` = full `262144`: lossless Tekken frequency-prefix draft-head shortlist; also slices the MXFP4 draft head to `102 MiB` when MTP is off), `STRATA_NC_DF2_W_Q4=0|1` (default `0`; `nemochonk-nano-1m.json` sets `1`: `MXFP4_OCP` for DFlash2's `wq/wo/wgate/wup/wdown`, keeping `wk/wv/conv_kp` FP8 and target verify exact FP8), `STRATA_NC_DF2_GRAPHS=0|1` (default `1`: 2-part CUDA graph capture for single-slot and batched DFlash2), `STRATA_NC_DF2_NO_PREFIX_MAX` (default `1024`: re-prefills short prefixes lacking a DFlash2 KV ring so multi-turn chats keep DFlash2 active), `STRATA_NC_DF2_TAP_MODE=next_read_rms` (config uses `next_read_rms` for wide-residual post-block taps: 60% greedy accept / 53.8–54.5 tok/s warm512 vs 53.7% / 50.7 with default `next_read_attn_norm`; `next_read_norm`/`next_read`/`readout_norm` tested ≤53.7%, `readout` 37.8%), `STRATA_NC_BATCH_MTP=1` (concurrent greedy + lossless Leviathan stochastic MTP verify with per-row ablation on/off and `hold_borrow` preservation when DFlash2 is off), `STRATA_NC_BATCH_MTP_MAX_N` (caps batch MTP concurrency; default `3` — switches to plain batch decode at `N>=4`), `STRATA_NC_DRAFT_HEAD_Q4=0|1` (default `0`; `nemochonk-nano-1m.json` sets `1`: 64K-sliced MXFP4-B32 draft head, `102.0 MiB` on GPU 1, trunk verify stays exact FP8), `STRATA_NC_TC_MODE=0|1|2` (default `2`: `m128` weight reuse + zero-skipping `red.global.add.f32` for `65..128`-token prefill tiles), `STRATA_NC_CPU_MXFP4_Q8=0|1` (default `1`: AVX2-Q8 CPU cold-expert dots; set `0` for exact FP32 CPU dots), `STRATA_NC_W2_FUSED=0|1` (default `0`, opt-in fused `T=1` W2), `STRATA_NC_GRP_OPT=0|1` (default `1`, shared-memory grouped `<2>`/`<4>` with hoisted `cnt == 2`), `STRATA_NC_SPLIT_MODE=cost|exp|het4` (default `cost`), `STRATA_NC_PIN_HOST=0|1` (default `1`; set `0` to skip `cudaHostRegister` pinning and speed up startup/exit on large RAM-resident models), `STRATA_NC_MOE_TASK_CAP` (default `32768`; `nemochonk-flash-422b-1m.json` uses `8192`), `STRATA_NC_API_KEY` (optional Bearer token for API endpoints). Flash-422B fusion/split/launch details and full validation tables are in [docs/NEMOCHONK-FLASH-PROGRESS.md](docs/NEMOCHONK-FLASH-PROGRESS.md); launchers are `tools/nc/start-nemochonk-flash-fast.sh` and `tools/nc/restart-nemochonk-flash-clean.sh` (`lowcpu` preset supported).
> - **DFlash2 Drafter (`src/nemochonk/nc_dflash2.cu`):** Supports `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` (`--dflash2 DIR --dflash2-depth N --dflash2-fp8 -1|0|1 --dflash2-cb-q4 -1|0|1 --dflash2-l4-ctx N`), with **64K Tekken draft-head shortlist** (`STRATA_NC_DF2_SHORTLIST_K=65536`), **2-part CUDA graphs** (`mode=0` single-slot + `mode=1` batched N-slot), **single-pass `draft_batch`**, **adaptive concurrency fallback**, **short-prefix DFlash2 retention**, **hardware `sm_89+`/`sm_120` `cvt.rn.f16x2.e4m3x2` FP8 GEMV**, **2-row-per-warp `k_mxfp4_b32_gemv_vec_2r`** (`M<=3,4,6,9`), and **optional `MXFP4_OCP` draft layers (`STRATA_NC_DF2_W_Q4=1`) + 64K-sliced `MXFP4-B32` draft head (`102.0 MiB`)** (`922.8 MiB` DF2 VRAM at `kv_slots=3`, **`181/512` GPU 1 experts vs `167/512` FP8**, 100% lossless target verify). On CLI Python LRU (`T=0`, 256 tok, `d=3`): `layers` `2.12 ms`, `head` `0.36 ms`, `total` `2.61 ms` (`2.84 ms/st`), **`75.52 tok/s`** (`68.1%` accept, `3.04 tok/step` — up from `68.48 tok/s` `262K` baseline / `56.10 tok/s` original). On live HTTP (`d=2, bd=2`, `W_Q4=1, HQ4=1, K=65536`): **`draft=2.36–2.41 ms`** 1-slot (**`3.52 ms`** batched 2-slot / **`5.55 ms`** batched 3-slot vs `10.9/15.4 ms` sequential); 1-slot `T=0`: `code` `62.61` / `prose` `52.69` / `math` `66.61` / `tool` `64.38 tok/s`; 1-slot `T=1.0, min_p=0.005`: `code` `61.15` / `prose` `48.76` / `tool` `70.62 tok/s`; 2-slot fresh: `68.08` prose (`T=0`), `72.88` code / `65.77` prose (`T=1.0`); 3-slot fresh: `73.43` mix / `79.36` prose (`T=0`), `72.91` mix (`T=1.0`). With `STRATA_NC_DF2_W_Q4=0, STRATA_NC_DRAFT_HEAD_Q4=0`: `draft=3.05 ms` 1-slot, `code` `60.61` / `prose` `51.53` / `math` `65.04` / `tool` `64.28 tok/s` (`T=0`), `67.47` / `48.89` / `65.60 tok/s` (`T=1.0`), `69.27` 2s-prose, `80.29` 3s-prose. For reference on this 4-GPU PCIe Gen3 rig, native `MTP d=2` hits `57.86 / 46.38 / 60.61 / 77.23 tok/s` 1-slot (`64.28 / 66.92` 2-slot, `77.98` 3-slot) and plain concurrent batching (`STRATA_NC_BATCH_DF2=0`) hits `74.42–75.21` 2-slot / `89.64–90.44 tok/s` 3-slot. With Waves 1–6 optimizations (zero-smem bit-exact `sm<89` FP8 decode, shift-to-FP16 E2M1x8 MXFP4 decode, zero-barrier GDP recurrence, fused wide+ablate kernels, `T=2..4` verify CUDA graphs, packed `GpuGroupPacket` H2D ring + `T<=4` router D2H, fused DFlash2 SwiGLU + graphed `commit_taps`, and `STRATA_NC_GRP_OPT=1` default; 0 spills across `sm_75;80;86;89;90;120`), `nemochonk-nano-1m.json` (`1M` ctx, `--ablate on`, `d=1`) reaches **`65.38 tok/s`** (`+20.0%` vs `54.47`, LRU prompt **`74.94 tok/s`**, `d=2` **`65.69–67.70 tok/s`**, `temp=1.0 reasoning=max` **`61.81 tok/s`**, plain `T=1` **`53.97 tok/s`**) on CLI and **`62.67` (`N=1`) / `92.17` (`N=2`) / `101.18` (`N=3`) / `124.03` (`N=4`) / `126.63 tok/s` (`N=8`)** aggregate on live HTTP serving (`0.50%` idle CPU, `VmSwap: 0 kB`; see [docs/NEMOCHONK-PROGRESS.md](docs/NEMOCHONK-PROGRESS.md#7-waves-16-kernel-graph--dflash2-decode-optimizations)). Benchmarks & optimization by **Gopi ([@gopinath87607](https://github.com/gopinath87607))** — [`fast-multi-gpu-cpu-maya`](https://github.com/gopinath87607/fast-multi-gpu-cpu-maya).

### Run Meta Muse-Glimmer 1.5 30B (`strata-glimmer` 1–8 GPU & `llama.cpp` Comparison)

Ported from [Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.40` `715c2c3b1`) into [`src/glimmer/`](src/glimmer/) and extended from 1–2 GPUs to **`--gpus 1..8`** with an exact dynamic-programming minimax fill-ratio layer partition (`plan_glimmer_placement`), all-pairs P2P check + pinned host residual bounce fallback (`h_stage_res`), and cross-GPU DFlash-2 tap staging. Evaluated on **`Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf`** (`24.44 GiB`, 52 layers: 39 SWA + 13 global `n_kv=2`) + **`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`** (`1.75 GiB`) across `2× RTX 3060 12G + 2× RTX 5060 8G` (`40 GiB` total VRAM):

- **`strata-glimmer` (`--gpus 4 --cpu-ffn 0`, auto split `GPU0=[0..18) GPU1=[18..29) GPU2=[29..41) GPU3=[41..52)`, `fp16` global/SWA KV):** fits `4K..128K` 100% in **`27.30–28.88 GiB`** VRAM (`120.2–471.9 tok/s` prefill, **`26.64–56.47 tok/s`** decode with exact `AMBER-FALCON-7391` recall), and allocates `524,288` (`0.5M`, `q4_1` global KV) in **`29.28 GiB`** VRAM. On mixed GPUs where `CUDA0` is `sm_86`, prefill runs one GPU sequentially using BF16 tile dequant (`fp8_pf=0`), and single-GPU CUDA Graphs/`CondLoop` remain gated on `--gpus 1`.
- **`llama.cpp` (`build 13504`, `DFlash-2 --spec-type draft-dflash --spec-draft-n-max 7 --parallel 3 --kv-unified -fa on -b 2048 -ub 512`)**:
  - **`-sm layer -ngl 999` (`53/53` + `6/6` on GPU):** fits **`0.5M` (`524,288`) 100% on GPU across every supported KV format** — including **`-ctk f16 -ctv f16`** (`-ts 21.71,13.59,14.92,23.78`: **`161.05 pp / 33.35 tg t/s`** @ `524K`, max **`589,824`** / `33.14 t/s`), and scales to **`671,744`** (`q8_0`, `45.55 t/s`), **`753,664`** (`q5_1` closest to q6, `45.75 t/s`), **`802,816`** (`q4_1`, `45.81 t/s`), and **`851,968`** (`q4_0`, `45.90 t/s`; **`46.16 t/s`** @ `524K`). *(Note: `llama.cpp` does not support a `q6` KV type; `q5_1` is the closest supported format.)*
  - **`-sm tensor -ngl 999` (`LLAMA_MIRROR_OUTPUT_WEIGHT=1`, `--parallel 3`):** peaks at **`732.6–882.5 tok/s`** prefill and **`49.6–59.9 tok/s`** decode on `4K–128K` needles (`q4_1` KV), maxing at `131K` (`f16`, `41.37 t/s`), `160K` (`q8_0`, `41.84 t/s`), `192K` (`q5_1`, `42.05 t/s`), and `208K` (`q4_1`/`q4_0`, `43.37`/`40.92 t/s`); lower `-ngl` (`39/53`..`45/53`) is required for `-sm tensor` at `524,288` (`2.64–4.46 t/s`).

```bash
# strata-glimmer 4-GPU launch
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 ./build-glimmer/strata-glimmer \
  --model /path/to/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf \
  --draft /path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --gpus 4 --cpu-ffn 0 --ctx 131072 --ids prompt.ids --max-tokens 96 --temp 0

# llama.cpp 0.5M 100%-GPU (-sm layer, f16 KV; for q4_0 ~46.16 t/s use -ctk q4_0 -ctv q4_0 -ts 22.00,15.50,15.50,21.00)
LLAMA_MIRROR_OUTPUT_WEIGHT=1 CUDA_DEVICE_ORDER=PCI_BUS_ID numactl --interleave=0,1 \
  ~/llama.cpp/build/bin/llama-server \
  -m /path/to/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf \
  --model-draft /path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --spec-type draft-dflash --spec-draft-n-max 7 -ngld 999 -ngl 999 -fit off -sm layer \
  -ts 21.71,13.59,14.92,23.78 -fa on -ctk f16 -ctv f16 --cache-type-k-swa f16 --cache-type-v-swa f16 \
  -b 2048 -ub 512 -c 524288 --parallel 3 --kv-unified --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0 \
  --repeat-penalty 1.0 --chat-template-kwargs '{"reasoning_effort":"xhigh"}' --threads 3 --threads-batch 3 --jinja -lv 3
```

Full layer allocations, buffer breakdowns, and KV sweeps in [docs/GLIMMER.md](docs/GLIMMER.md).
Benchmarks & optimization by **Gopi ([@gopinath87607](https://github.com/gopinath87607))** — [`fast-multi-gpu-cpu-maya`](https://github.com/gopinath87607/fast-multi-gpu-cpu-maya).

---

## Next High-Impact Speedup Roadmap

1. **Replace SM `uint4` single-element copy loops in `ds4_exl3_stream.cuh` with unrolled streaming loads or CE DMA (`cudaMemcpyAsync`).**
   Live `2.9bpw` telemetry shows `CUDA0`/`CUDA3` (PCIe Gen3 x16, ~12 GB/s theoretical) achieving only `4.80`/`3.73 GB/s`
   and `CUDA1`/`CUDA2` (x8, ~6.2 GB/s) achieving `3.93`/`3.17 GB/s` because `fetch_win_kernel` and
   `peer_pull_ring_kernel` run a 1×-unrolled `d4[j] = s4[j]` loop over mapped host memory.
2. **Keep DSpark drafter experts in VRAM (`DS4_DRAFT_VRAM`).** Live `2.9bpw` logs show `13,090 / 71,280` (18.4%)
   drafter expert picks falling onto the CPU lane before verification even starts.
3. **Upstream `v1.2.21` cherry-picks** (`c3ca271b` cache `DS4_IQ_AVX2` once, `1e5b51f9` multi-indexer key rows,
   `cbf1f90f` per-layer `ExpertStore` size classes / `DS4_STORE_PIN`).

---

## Credits, Attribution & License

> [!IMPORTANT]
> **Attribution Notice:** If you use, port, benchmark against, or incorporate any parts of this codebase — including the cooperative EXL3 streaming optimizations, AVX-2 kernels, NUMA RAM/thread splitters, NemoChonk `1M` TensorCore/Lend & Borrow implementation, DFlash2/MTP scheduling, or Web UI telemetry enhancements — **please give clear credit to Gopi ([@gopinath87607](https://github.com/gopinath87607)) and [`gopinath87607/fast-multi-gpu-cpu-maya`](https://github.com/gopinath87607/fast-multi-gpu-cpu-maya)** and keep the MIT copyright notice intact.
>
> **Benchmark credit:** all optimization research, experiments, benchmark harnesses, measurements, and progress graphs in this repository (DeepSeek-V4.1-Flash, NemoChonk Nano-95B/Flash-422B, Hy4.1-Flash, Muse-Glimmer 1.5 30B, CPU/GPU/NUMA tuning, concurrency and resource studies) were produced by **Gopi ([@gopinath87607](https://github.com/gopinath87607))**. See [`CREDITS.md`](CREDITS.md) and [`CITATION.cff`](CITATION.cff).

MIT License — see [LICENSE](LICENSE).
Foundational engine components, EXL3/GGUF formats, and upstream tooling are credited to:
- [Project Maya](https://github.com/mw00/project-maya) (Peasant Smith and contributors)
- [Strata](https://github.com/Niko1221/Strata) (Niko1221 and contributors — including upstream `strata-glimmer` base)
- [exllamav3](https://github.com/turboderp-org/exllamav3) (turboderp, MIT — EXL3 CPU vector kernels)
- [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT — GGUF/IQ/MMQ infrastructure)
- [Tencent AngelSpec](https://github.com/Tencent/AngelSpec) (Apache-2.0 — DFly2.1 speculative decoding architecture) & Hy4.1-Flash model weights (Tencent HY License v1.0)
- Meta Muse-Glimmer 1.5 30B weights, Unsloth `UD-Q6_K_XL`, and DFlash-2 draft weights (respective upstream model licenses)
