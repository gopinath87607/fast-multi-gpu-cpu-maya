# Hy4.1-Flash-Abliterated (`Mix-256G`, `maya-hy4`) — 1M Context, 100% Unified Lend/Borrow, Direct RAM-Pin & Tensor-Core Decode/Prefill

> Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya

Native heterogeneous multi-GPU + dual-socket CPU inference for
[`orcarouter/Hy4.1-flash-abliterated-GGUF`](https://huggingface.co/orcarouter/Hy4.1-flash-abliterated-GGUF)
(`Mix-256G`, 7 shards, `221.86 GiB`, 100% lossless checkpoint weights `HY4_Q4X=0`) with full **1,048,576 (`1M`)** context,
**4.19M-pixel Vision** (`mmproj-Hy4.1-Flash.gguf`, 0 permanent VRAM), **100% unified VRAM lending & borrowing** across all
memory pools (`2,750` decode slots / `2,850` on `spec=0`: tightened per-GPU prompt buffers, all 12 1M KV tails including Dense
Layer 0, all 12 1M `l.pooled` indexer tails, Vision scratch, and contiguous lendable `DFly2.1` weight arena), **direct
anonymous 2 MiB THP RAM pinning** (`--mmap-experts off --ram-engram`, `0 B` swap, `0` NVMe reads at inference), **pipelined
4-GPU + CPU parallel prefill + Flash Attention** (`431.5 tok/s` @ `4K`, **`442.3 tok/s`** @ `8K`, **`442.6 tok/s`** @ `24K`
long context!), **Tensor-Core Q8 KV decode attention (`HY4_ATTN_TC=1`)**, **2-barrier fused AVX-2 CPU lane**, **overlapped
`sh_down`**, **optimal-stopping multi-GPU DragonFly 2.1 (`DFly2.1`) + suffix lookup** speculative decoding (**`21.33–21.78 tok/s`**
4-prompt greedy mean, **`29.72 tok/s`** code-edit, **`20.7–21.1 tok/s`** live HTTP coding/math/sustained-512), and **bounded
reasoning defaults** (`thinking_budget: 4096`, `presence_penalty: 1.0`) on mixed consumer NVIDIA GPUs
(`2× RTX 3060 12 GB + 2× RTX 5060 8 GB`) and dual-socket Xeon AVX-2 CPUs (`2× E5-2680 v4`, 28 physical cores, `247.5 GiB` DDR4).

---

## 1. Architecture, Direct Anonymous RAM-Pin & 4-GPU Memory Layout (`1M` Context + Vision + DFly2.1)

- **Target Model (`Mix-256G`)**:
  - 42 layers (`12` indexed full-context DSA layers + `30` sliding-window attention layers; layer `0` dense, layers `1..41` MoE)
  - 512 routed experts/layer (`top-16`), `20,992` total routed experts (`175.98 GB`):
    - `25` layers pure `Q8_0` (`7.52 MB/expert`)
    - `16` layers mixed `Q8_0 + BF16` (`9.74 MB/expert`: `blk.19..21, 29..31, 36..41` BF16 `ffn_up_exps`; `blk.25..28` BF16 `ffn_gate_exps`)
  - All 42 attention blocks & shared experts: `BF16`; `output.weight`: `F32` narrowed to `BF16` (`742 MB`) on GPU 3
  - Engram n-gram table: 4 layers, `Q5_1` (`72 B/row`, `47.52 GB` = `44.26 GiB`)
- **Direct Anonymous 2 MiB THP RAM Pinning (`--mmap-experts off --ram-engram`, `HY4_PIN_REQUIRE=1`)**:
  - Drops source GGUF page cache first (`madvise(MADV_DONTNEED)` + `POSIX_FADV_DONTNEED`), then streams every weight directly into private anonymous 2 MiB Transparent Huge Page (`MADV_HUGEPAGE`) slabs and `mlock`s them in RAM:
    - **All 20,992 routed experts (`176.0 GB` = `163.9 GiB`) + `token_embd` (`0.74 GB`)**: partitioned in contiguous 32-expert (~80 MB) NUMA blocks (`expert_numa_node(e) = (e >> 5) % 2`, `48/48 = 100%` NUMA locality) with `MPOL_PREFERRED` per node.
    - **`HY4_RAM_CUDA_REG=0` (production default)**: skips `cudaHostRegisterPortable` across 176 GiB of host slabs, reclaiming **`352 MiB/GPU` (`1.41 GiB` total = ~168 permanent VRAM expert slots)** of NVIDIA GPU 4 KB page-table overhead, cutting engine load time by **~115 s** (`472.5 s -> 349.6–364 s`), and pairing with **expert-by-expert pipelined staged 4-GPU H2D + Flash Attention** (`431.5 tok/s` @ `4K`, `442.3 tok/s` @ `8K`, `442.6 tok/s` @ `24K`).
    - **100% Full Engram (`47.52 GB` = `44.26 GiB`)**: `MPOL_INTERLEAVE` across both sockets, `mlock`'d in 2 MiB THP RAM (`--ram-engram`) — `0.01–0.02 ms/window` with **zero NVMe reads during inference**.
    - **VRAM-only dense/attention/drafter file cache (`14.87 GB`)**: evicted immediately after GPU upload (`HY4_DROP_DENSE_CACHE=1`).
    - **Verified steady-state host RAM**: `VmLck = 208.85 GiB`, `RssAnon = 210.8–211.0 GiB`, `RssFile = 0.9–1.1 GiB`, Linux `Cached = 9.5–9.8 GiB` (`+0.0 GiB` drift across 5.5K reasoning, 7.7K prompts, vision, 512-tok decode, and 24K NIAH), `MemAvailable = 22.4–22.8 GiB`, **`VmSwap = 0 kB`**, **`0.00 MiB` system swap delta**.
- **Balanced 4-GPU Split & 100% Unified Lending/Borrowing (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `--layer-split 13,22,30 --main-gpu 3 --chunk 4096`, `HY4_RESERVE_GB=0.35,0.25,0.22,0.22`)**:

| GPU | Model & PCIe Link (NUMA) | Layers | DFly2.1 Resident (Lendable on `spec=0`) | Base + KV/Pooled Lent (`HY4_KV_GROW`) | Prompt Arena Borrow (`HY4_ARENA_BORROW`) | Total Decode Slots (`spec=1` / `spec=0`) | Free Headroom |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `CUDA0` | RTX 3060 12 GB (`sm_86`, Gen3 x16 `11.8 GB/s`, `N0`, display) | `0–12` (12 MoE, incl. Dense L0 KV) | — | `676` (incl. L0 KV + pooled) | `+247` (`2.12 GB`) | **`923`** | **`258 MiB`** |
| `CUDA1` | RTX 5060 8 GB (`sm_120`, Gen3 x8 `7.0 GB/s`, `N0`) | `13–21` (9 MoE) | — | `322` | `+254` (`2.12 GB`) | **`576`** | **`176 MiB`** |
| `CUDA2` | RTX 5060 8 GB (`sm_120`, Gen3 x8 `7.0 GB/s`, `N1`) | `22–29` (8 MoE) | Layers `0, 1` (`0.33 GB`, `tgt=25,29`) | `265` | `+253` (`2.12 GB`) | **`518` / `555`** | **`178 MiB`** |
| `CUDA3` | RTX 3060 12 GB (`sm_86`, Gen3 x16 `11.8 GB/s`, `N1`, `main`) | `30–41` (12 MoE) + `output.weight` | Layers `2, 3, 4` + heads (`0.58 GB`, `tgt=33,37,41`) | `476` | `+257` (`2.12 GB`) | **`733` / `795`** | **`208 MiB`** |
| **Total** | **40 GB VRAM** (`43–52°C`) | **42 layers** | **`0.91 GB` contiguous `w_arena`** | **`645` base + `1,094` KV/pooled** (`378` own + `716` shared = `5.89 GB`) | **`+1,011` (`8.48 GB`)** | **`2,750` (`13.1%`) / `2,850` (`13.6%`)** | **`820 MiB`** |

- **100% Pool Coverage (`76.5%` = `2,105 / 2,750` decode slots lent/borrowed)**:
  - **Prompt buffers (`HY4_ARENA_BORROW`)**: exact per-GPU tightened `dec_ptrs` (`68.42 MB` indexed / `35.80 MB` SWA vs `136.84 MB` worst-case, reclaiming `+280 MB` across 4 GPUs while keeping full `TW=16` for suffix lookup) lends **`8.48 GB` (`+1,011` slots)** during decode and releases zero-copy before prompts/vision.
  - **1M KV + 1M `l.pooled` tails (`HY4_KV_GROW` + `KV_SHARED`)**: lends ALL 12 indexed layers' unused 1M KV tails (**including Dense Layer 0's `~693 MB` on GPU 0!**) + ALL 12 indexed layers' unused 1M `l.pooled` indexer tails (`~792 MB`) into persistent **`+1,094` slots (`5.89 GB` = `378` own + `716` cross-layer `KV_SHARED`)** packed from highest survival position downward. Persists warm across prefill & vision (`0 ms` reload!), reclaims ONLY overlapping slots in `< 1 ms` via `grow_shrink_to()` + `ensure_pooled_zeroed()` as context grows past `16K..1M`, and preserves **100% of `KV_SHARED` slots** across `hot_rebalance()` via 0.02 ms D2D swap.
  - **`DFly2.1` Weight Arena (`HY4_DFLY_LEND`, `set_spec_active`)**: contiguous `df.g[gi].w_arena` (`0.33 GB` GPU 2 + `0.58 GB` GPU 3 = `0.91 GB`, also eliminating fragmentation and lifting GPU 3 free headroom `175 -> 208 MiB`). On `spec=0`, lazily snapshots to host RAM once (`0 B` RAM when `spec=1`) and lends **`+99–100` extra slots (`0.90 GB` -> `2,850` total VRAM slots)**; on `spec=1`, auto-restores bit-exact (`~40 ms` H2D).
  - **Vision (`--vision on`)**: `815 MB` host-resident `mmproj-Hy4.1-Flash.gguf`, borrowing up to `829 MB` from GPU 3's idle prompt scratch arena (`2,123 MB`, **`0 B` permanent VRAM**), up to `4,194,304` pixels (`4,160` image tokens).

---

## 2. Key Optimizations & Bottleneck Findings in `maya-hy4`

Deep per-component profiling (`HY4_PROF=1`, `HY4_DFLY_PROF=1`, `HY4_PREFILL_SPLIT_LOG=1`) plus targeted RTX 3060 / RTX 5060 CUDA & dual-Xeon CPU micro-benchmarks identified and resolved every major compute, wait, and cache bottleneck:

1. **100% Unified Lending & Borrowing + True CPU-ms/VRAM-Byte Knapsack (`src/hy4/hy4_model.cu`, `src/hy4/hy4_model.hpp`, `src/hy4/hy4_main.cpp`)**:
   - Lifts decode VRAM cache from `2,534 -> 2,750` slots (`+216` slots on `spec=1`, `+316` -> `2,850` on `spec=0`).
   - Corrected the knapsack ROI across `grow_set()`, `kv_shared_acquire()`, and `arena_borrow_acquire()`: since CPU DDR4 time saved per hit scales proportionally with `l.blob`, `CPU_ms_saved / VRAM_bytes` cancels `l.blob` (removing a prior `-17%` penalty against the 16 mixed BF16 layers).
   - Eliminated `HY4_AB_LIVE=2` cache thrashing (`5,614` live swaps / `47.7 GB` host `memcpy` per short bench): raised defaults to `HY4_AB_MIN_HITS=3.0`, `HY4_AB_MARGIN=2.0`, strengthened permanent/KV_SHARED prior (`2.5 / 1.2 / 0.6`), restricted bounce copy to the expert's single NUMA socket, and deferred live promotion strictly behind a zero-stall `cudaEventQuery(gp.ev) == cudaErrorNotReady` guard (0.00 ms CPU-lane stall!).
   - Fixed `hot_rebalance()` to D2D-swap demoted permanent experts into `KV_SHARED` instead of dropping slots (`100%` `KV_SHARED` retention across requests).
2. **Tensor-Core Q8 KV Decode Attention (`HY4_ATTN_TC=1`) & Single-Pass Flash Prompt Attention (`HY4_ATTN_FLASH=1`)**:
   - Verified `1.38×–1.46×` speedup on Q8 KV decode/verify attention across BOTH RTX 3060 (`391.5 -> 275.6 us` SWA `T=8`; `847.4 -> 611.4 us` IX `T=8`) and RTX 5060 (`220.3 -> 151.4 us` SWA; `476.5 -> 371.2 us` IX) at `1.7e-7` relative precision (float32 epsilon).
   - `HY4_ATTN_FLASH=1` fuses prompt attention into a single shared-memory Tensor-Core pass over each token's exact `2,048` indexed picks or `512` SWA keys — eliminating the `7.70 s` long-context gathering kernel and lifting `pp 4096` to **`431.5 tok/s`**, `pp 8192` to **`442.3 tok/s`**, and **`24K` NIAH prefill from `389.3 -> 442.6 tok/s` (`61.9 s -> 54.4 s`, +13.7% faster with flat `O(1)` scaling vs context!)**.
3. **Decode Critical-Path Overlap & Dead-Launch Removal (`src/hy4/hy4_model.cu`)**:
   - Overlapped BF16 shared-expert `swiglu + sh_down` (`387 MB` across 41 layers) behind `cpu_experts()` on layer-split GPUs (was previously TP-only, leaving 28 CPU cores idle afterward).
   - Guarded 4 dead `q8o(...)` activation quantizations on BF16 dense attention projections (`hc_pre`, `rmsnorm(qa)`, `rmsnorm(ik)`, `sigmoid_mul`), lowered `mm_heads` strided batched BF16 cuBLAS threshold to `T >= 2` for `k_b` (`1.25×–1.44×` faster at `T=2`), and pinned `df.h_top` in `dfly_draft()` to eliminate pageable staging sync across 7 draft tokens/step.
4. **2-Barrier Fused AVX-2 CPU Lane (`src/hy4/hy4_lane.cpp`, `src/hy4/hy4_lane_bf16.cpp`, `src/hy4/hy4_lane_plan.hpp`)**:
   - Cut `cpu_experts()` from **5 -> 2 cross-socket 28-core barriers per layer**: caller-core `qx` (`nq <= 8`), fused L1-hot `Q8_0` quantization inside `gate_up` workers (eliminating a full barrier + `sc.h` QPI bounce on 29 layers), and AVX-2 FMA `sum` on caller (`nq < 16`).
   - Added single-pass `bf16_rows_avx2_1row_nt<5, 6, 7, 8>` (eliminating `2×` DRAM reads on all 16 BF16 layers when `gr.c ∈ {5, 6, 7}`), 2-row `bf16_rows_avx2_2row_nt<2, 3>`, AVX-2 minimax `SiLU` (`< 3e-7` rel err), zero-alloc `O(n)` 512-bucket counting sort replacing `std::stable_sort`, and adaptive `choose_row_chunk` (`ng <= 4 -> 32`, `ng <= 12 -> 64`, else `128`) across ALL `T <= 16`. Verified `1.1e-7–4.1e-7` in `hy4_mix256g_cpu_test` and `105–127 GB/s` (~95% dual-Xeon DDR4 peak).
5. **Pipelined NUMA-Local 4-GPU + CPU Hybrid Parallel Prefill (`HY4_PREFILL_SPLIT=1`, `HY4_ATTN_SUB=512`, `--chunk 4096`)**:
   - Per-GPU adaptive `pfs.owner_bias[gi]` balances RTX 3060 (`x16`) vs RTX 5060 (`x8`) resident-VRAM overhead independently (`85.5 ms` CPU || `86.4 ms` GPU), with chunked 64-token `peer_outs` reduction eliminating `4,096` cross-socket atomic increments per layer.
6. **Optimal-Stopping Multi-GPU DFly2.1 + Fast O(V) Penalized Sampling + Official Defaults (`src/hy4/hy4_main.cpp`, `configs/hy4/hy41-flash-abliterated-mix256g-1m*.json`)**:
   - `HY4_DRAFT_OPT=1` (`HY4_DRAFT_ALPHA=0.30`) + sparse-cleared O(V) penalized sampling + Tencent's official `tencent/Hy4.1-flash` defaults (`temperature=0.9, top_p=1.0, reasoning_effort=high`, no custom thinking-budget cutoff).
7. **SSD-Engram `io_uring` Pipeline, 2-Stage GPU-Stealing Prefill & Zero-Copy Decode Peers (`src/hy4/hy4_engram_io.hpp`, `configs/hy4/hy41-flash-abliterated-mix256g-1m-ssd-engram.json`)**:
   - Async sorted/dedup bounded-QD `io_uring` SSD-Engram pipeline (`HY4_EG_FAST=1`, `HY4_EG_QD=64`, `POSIX_FADV_RANDOM`) cuts cold NVMe avg await **84×** (`56.16 -> 0.67 ms`) and hides `91%` of cold `16K` SSD-Engram I/O (`4.93 s -> 0.45 s` gap) while freeing `~44.3 GiB` host RAM (`~165 GiB` VmLck vs `~209 GiB`).
   - 2-stage ping-pong pipeline with dynamic idle-GPU stealing (`HY4_PP_NUMA=1`) + slim prompt arena (`HY4_SLIM_ARENA=1`, reclaiming `~327 MB/GPU` to unlock `HY4_RAM_CUDA_REG=1` 41/41-layer zero-copy DMA at `2,602` VRAM slots) + persistent `KV_SHARED` active during prefill + `HY4_PFS_WIRE16=1` + `HY4_SWA_FLASH=1` lifts prefill **1.93×** (`677.3 tok/s` cold `16K`, **`728.8–730.9 tok/s`** warm `32K`).
   - Cost-balanced zero-copy peer-GPU decode (`HY4_DECODE_PEERS=1`) + in-place D2D `hot_rebalance()` (`504.2 -> 77.0 ms`, **6.55×** faster 1-token continuations) + `HY4_SHORT_WIN_MAX=64` lifts decode to **`20.76–28.15 tok/s`** (`100%` lossless `HY4_Q4X=0`, `VmSwap: 0 kB`, bit-for-bit greedy parity).

---

## 3. Verified Benchmark Progression (`1M` Context + Vision + 100% Lossless)

### Prefill Optimization Progression (`1M` Context, `HY4_Q4X=0`, Direct Anon RAM-Pin)

| Prefill Engine / Configuration | `pp 512` | `pp 2048` | `pp 4096` | `pp 8192` | `24K` NIAH (`24,094` tok) | Speedup (`4K`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `HY4_ROUTE=stream`, `--chunk 512` (1-GPU serial stream) | 25.2 tok/s | 28.3 tok/s | 28.2 tok/s | ~28 tok/s | — | 0.27× |
| `HY4_ROUTE=lane`, `--chunk 512` (CPU-only baseline) | 96.2 tok/s | 108.9 tok/s | 106.2 tok/s | ~105 tok/s | — | 1.00× |
| + `HY4_PREFILL_SPLIT=1` v1 (staged, `--chunk 2048`) | 124.1 tok/s | 285.3 tok/s | 295.9 tok/s | 290.3 tok/s | — | 2.79× |
| Prior Production Staged 4-GPU (`2,534` slots, no Flash) | 160.1 tok/s | 323.3 tok/s | 427.4 tok/s | 414.0 tok/s | 389.3 tok/s (`61.9 s`) | 4.02× |
| **Final Production Staged 4-GPU + `HY4_ATTN_FLASH=1` (`2,750` slots, `HY4_RAM_CUDA_REG=0`)** | 158.4 tok/s | 317.2 tok/s | **431.5 tok/s** (`9.49 s`) | **442.3 tok/s** (`18.52 s`) | **442.6 tok/s (`54.4 s`, +13.7%!)** | **4.06× (`4.2×` @ `24K`)** |
| Optional Zero-Copy 4-GPU (`HY4_RAM_CUDA_REG=1`, `2,349` slots) | **225.2 tok/s** | **407.9 tok/s** | **495.1 tok/s** | **479.8 tok/s** | — | **4.66×** |
| **SSD-Engram `io_uring` + 2-Stage `HY4_PP_NUMA=1` + `HY4_SLIM_ARENA=1` + `HY4_RAM_CUDA_REG=1` (`2,602` slots)** | — | — | **445.7 tok/s** (cold `4K`) | **677.3 tok/s** cold `16K` (**690.3** warm `16K`) | **728.8–730.9 tok/s** (`32K` warm, `8×4K`) | **6.88× (`32K`)** |

### SSD-Engram `io_uring` + Zero-Copy Decode Peers Validation (`configs/hy4/hy41-flash-abliterated-mix256g-1m-ssd-engram.json`)

| Workload (`--serve`, `1M` ctx, `--kv q8`, `HY4_Q4X=0`, `VmSwap: 0 kB`) | Baseline SSD-Engram | **Tuned (`HY4_EG_FAST=1`, `HY4_PP_NUMA=1`, `HY4_SLIM_ARENA=1`, `HY4_DECODE_PEERS=1`)** | Gain |
| --- | ---: | ---: | ---: |
| **Cold `4K` Prefill / Decode** | `320.3 tok/s` / `16.72 tok/s` | **`445.7 tok/s` / `19.95 tok/s`** | **+39.2% pp / +19.3% tg** |
| **Cold `16K` (`4×4K`) Prefill / Decode** | `351.1 tok/s` / `23.27 tok/s` | **`677.3 tok/s`** (`687.5` body) / **`24.78–24.88 tok/s`** | **1.93× pp** |
| **Warm `16K` Prefill** | `392.6 tok/s` | **`690.3 tok/s`** (`700.9` body) | **1.76× pp** |
| **Warm `32K` (`8×4K`) Prefill / Decode** | — | **`728.8–730.9 tok/s` / `28.15 tok/s`** | Peak SSD-Engram |
| **Short 42-tok Decode** | `19.22 tok/s` | **`20.76–21.09 tok/s`** | **+9.7%** |
| **1-tok Continuation Rebalance / Decode** | `504.2 ms` / `21.74 tok/s` | **`77.0 ms` / `24.21 tok/s`** | **6.55× faster** |

### Decode Optimization Progression (4-Prompt Suite, Greedy, `1M` Context, `parse_special=True`)

| Stage / Configuration | Code-Python | Math-Proof | Prose-Tech | Code-Edit | **4-Prompt Mean** | `spec=0` (`DFly` Lent) | `spec=1` C++ LRU Restore |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain baseline (`spec=0`, no DFly2.1) | 9.7 | 11.1 | 9.9 | 11.7 | **~10.6 tok/s** | ~10.6 tok/s | — |
| Multi-GPU DFly2.1 (`floor=0.65`, static `2,009` slots) | 13.17 | 17.47 | 12.06 | 21.67 | **16.09 tok/s** | — | — |
| Prior Production (`HY4_DRAFT_OPT=1`, `2,547` slots) | 16.80 | 18.58 | 13.24 | 27.35 | **18.99 tok/s** | 10.44 tok/s | 16.41 tok/s |
| + Wave 1: 100% Unified Lend/Borrow (`2,788` / `2,884` slots) | 17.54 | 19.38 | 13.73 | 27.82 | **19.62 tok/s** | 10.44 tok/s | 16.41 tok/s (bit-exact) |
| + Wave 2: `sh_down` overlap, 5->2 CPU barriers, `hot_rebalance` D2D-swap | 19.08 | 21.62 | 14.88 | 29.38 | **21.24 tok/s** | **12.88 tok/s** | 19.85 tok/s (bit-exact) |
| **Final Wave 3/3.5: + `HY4_ATTN_TC=1`, `HY4_ATTN_FLASH=1`, BF16 `NT=5..7`, AVX2 `SiLU`, zero-stall `AB_LIVE`** | **19.04–19.22** | **21.60–23.15** | **14.97–15.09** | **29.66–29.72** | **21.33–21.78 tok/s (+12.3–14.7%)** | **12.51–12.86 tok/s (`2,850` slots)** | **20.30–21.94 tok/s (`bit_exact=True`)** |

### Live HTTP `serve/server.py` Production E2E Validation (`tools/hy4/start-hy4-1m-rampin.sh`, `configs/hy4/hy41-flash-abliterated-mix256g-1m.json`)

| Live HTTP Test (`1M` ctx, `HY4_Q4X=0`, Direct Anon RAM-Pin) | Prior HEAD (`2,534` slots) | **Final Production (`2,750` slots, `HY4_ATTN_TC=1`, `HY4_ATTN_FLASH=1`, Wave 1–3.5)** | Gain |
| --- | --- | --- | --- |
| **Load Time / Host RAM (`READY -> FINAL`)** | `357.3 s`; `VmLck 208.85 GiB`, `Cached 8.5 GiB`, `VmSwap 0 kB` | **`349.6–364.1 s`**; `VmLck 208.85 GiB`, `RssAnon 210.8–211.0 GiB`, `Cached 9.8 GiB` (`+0.0 GiB` drift), `Avail 22.4 GiB`, **`VmSwap 0 kB`, `SysSwap delta 0.00 MiB`** | `0 B` swap |
| **VRAM Slots & Headroom (GPUs 0 / 1 / 2 / 3)** | `2,534` slots (`258 / 175 / 159 / 175 MiB` free) | **`2,750` slots (`2,850` on `spec=0`)**; **`258 / 176 / 178 / 208 MiB` free** (`43–52°C`) | **+216–316 slots, +33 MiB GPU 3** |
| **1. Coding (`200 tok`)** | `18.6 tok/s` (`52.1%` hit, `12.03 s` e2e) | **`21.1 tok/s`** (`54.6%` hit, `10.76 s` e2e) | **+13.4%** |
| **2. High-Effort Math Reasoning (`259 tok`)** | `18.1 tok/s` (`53.6%` hit, `15.93 s` e2e) | **`20.7 tok/s`** (`55.8%` hit, `14.00 s` e2e) | **+14.4%** |
| **2b. Real Uniswap v3 C# + Nethereum Reasoning (Config Defaults)** | `18.8 tok/s` (`5,500 tok`, `50.7%` hit) | **`18.6 tok/s`** (`5,500 tok`, **`55.7%` hit**, clean `</think>` + complete `4,936`-char C# answer) | **+5.0% VRAM hit** |
| **3. Code-Edit (`200 tok`)** | `25.7 tok/s` (`46.7%` hit, `10.20 s` e2e) | **`27.6 tok/s`** (`49.6%` hit, `9.74 s` e2e) | **+7.4%** |
| **4. Long Prompt (`7,707 tok` + `80 tok` gen)** | `26.39 s` total | **`24.95 s` total** (`47.9%` hit; `3.4×` faster than `84 s` baseline) | **-1.44 s** |
| **5. Real `384×384` PNG Vision (`180 tok`)** | `13.6 tok/s` (`17.04 s` e2e, `0 B` perm VRAM) | **`15.5 tok/s`** (`15.28 s` e2e, exact shapes/colors/positions, `0 B` perm VRAM) | **+14.0%** |
| **6. Sustained 512-Token Decode** | `17.6 tok/s` (`31.58 s` e2e) | **`20.8 tok/s`** (`27.07 s` e2e) | **+18.2%** |
| **7. `24K` Needle-in-a-Haystack (`24,094` tok, `grow_fit`+`l.pooled`)** | `63 s` (`22.8 tok/s` tg) | **`55.47 s` (`23.0 tok/s` tg, exact `ALPHA-7492-ZETA` recall!)** | **-7.5 s (-12%)** |

### Hardware Ceiling Note (Why Lossless `Mix-256G` Decode Plateaus Around `21–30 tok/s`)

With `HY4_Q4X=0` (100% lossless checkpoint weights), each `Mix-256G` expert is `7.52–9.74 MB` (`176 GB` across 41 layers).
With 100% unified lending & borrowing across all 4 consumer GPUs (`40 GB` total VRAM), `2,750 / 20,992` experts reside in
VRAM (`13.1%` -> **`50–59.5%` true local VRAM hit**), leaving ~`20–32` unique CPU-lane experts per layer per verify step
(`~7–10 GB` read from DDR4 per verify pass) plus `9.8 GB` of BF16 attention weights across the 4 GPUs. Because the 2-barrier
AVX-2 CPU lane runs at `105–127 GB/s` (~95% of dual-Xeon E5-2680 v4 DDR4 peak) and GPU BF16 attention + `HY4_ATTN_TC=1`
runs at `305–423 GB/s` (~86–95% of GDDR6/GDDR7 peak), each verify step operates right at the hardware memory-bandwidth floor
(`~130–180 ms/step`), yielding **`27.6–29.7 tok/s`** on high-acceptance code-edit spans and **`20.7–23.1 tok/s`** on coding,
math, and sustained generation. Reaching `40+ tok/s` on this 40 GB GPU + DDR4 rig would require smaller expert footprints
(e.g., 4-bit / lower-bpw GGUF) or higher-VRAM GPUs holding >75% of routed experts in VRAM.

---

## 4. Launch Commands (Clean Direct RAM-Pin & SSD-Engram Servers)

Recommended fastest prefill launcher (`configs/hy4/hy41-flash-abliterated-mix256g-1m-ssd-engram.json` — `~165 GiB` VmLck RAM-pinned experts + `io_uring` SSD-Engram, `677–731 tok/s` prefill, `20.8–28.15 tok/s` decode):

```bash
/home/gopi/strata-deepseek4/tools/hy4/restart-hy4-1m-ssd-engram.sh
```

Or 100% RAM-pinned experts + 100% RAM-pinned Engram (`configs/hy4/hy41-flash-abliterated-mix256g-1m.json` — `~208.8 GiB` VmLck, `0` NVMe reads during inference):

```bash
/home/gopi/strata-deepseek4/tools/hy4/restart-hy4-1m-clean.sh
```

Or launch directly without sudo swap flush:

```bash
/home/gopi/strata-deepseek4/tools/hy4/start-hy4-1m-rampin.sh --engram-ssd   # SSD-Engram preset
/home/gopi/strata-deepseek4/tools/hy4/start-hy4-1m-rampin.sh                # 100% RAM-Engram preset
```

*(Note: cold load reads `224 GB` once from NVMe into direct anonymous 2 MiB THP RAM in `~5.8–6.0 min` on Crucial P3 Plus QLC NVMe, after which inference runs 100% from RAM + VRAM with `0` NVMe reads and `0 kB` swap.)*

---

## Credits & Upstream Licenses

- **Benchmarks & optimization by Gopi (`@gopinath87607`)** — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya (MIT)
- **Project Maya / Strata** (`maya-hy4` upstream engine base, MIT)
- **Tencent AngelSpec** (`DFly2.1` speculative decoding reference architecture, Apache-2.0)
- **Tencent HY License v1.0** (Hy4.1-Flash model weights & DFly2.1 drafter weights; `orcarouter/Hy4.1-flash-abliterated-GGUF` quantization)
