# Hy4.1-Flash-Abliterated (`Mix-256G`, `maya-hy4`) — 1M Context, Direct RAM-Pin, 4-GPU Parallel Prefill & Optimal DFly2.1

> Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya

Native heterogeneous multi-GPU + dual-socket CPU inference for
[`orcarouter/Hy4.1-flash-abliterated-GGUF`](https://huggingface.co/orcarouter/Hy4.1-flash-abliterated-GGUF)
(`Mix-256G`, 7 shards, `221.86 GiB`, 100% lossless checkpoint weights `HY4_Q4X=0`) with full **1,048,576 (`1M`)** context,
**4.19M-pixel Vision** (`mmproj-Hy4.1-Flash.gguf`, 0 permanent VRAM), **direct anonymous 2 MiB THP RAM pinning**
(`--mmap-experts off --ram-engram`, `0 B` swap, `0` NVMe reads at inference), **pipelined 4-GPU + CPU parallel prefill**
(`427.4 tok/s` @ `4K` staged with `HY4_RAM_CUDA_REG=0` / `495.1 tok/s` zero-copy with `HY4_RAM_CUDA_REG=1`, **4.02–4.66×**
over baseline), **optimal-stopping multi-GPU DragonFly 2.1 (`DFly2.1`) + suffix lookup** speculative decoding, **fast O(V)
penalized sampling**, and **bounded reasoning defaults** (`thinking_budget: 4096`, `presence_penalty: 1.0`) on mixed consumer
NVIDIA GPUs (`2× RTX 3060 12 GB + 2× RTX 5060 8 GB`) and dual-socket Xeon AVX-2 CPUs (`2× E5-2680 v4`, 28 physical cores,
`247.5 GiB` DDR4).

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
  - Matches `maya-ds4`'s `--mmap-experts off` architecture: drops source GGUF page cache first (`madvise(MADV_DONTNEED)` + `POSIX_FADV_DONTNEED`), then streams every weight directly into private anonymous 2 MiB Transparent Huge Page (`MADV_HUGEPAGE`) slabs and `mlock`s them in RAM:
    - **All 20,992 routed experts (`176.0 GB` = `163.9 GiB`) + `token_embd` (`0.74 GB`)**: partitioned in contiguous 32-expert (~80 MB) NUMA blocks (`expert_numa_node(e) = (e >> 5) % 2`, eliminating Linux 7.0 2 MiB folio ping-pong from `52% -> 100%` NUMA locality, verified `48/48`) with `MPOL_PREFERRED` per node.
    - **`HY4_RAM_CUDA_REG=0` (production default)**: skips `cudaHostRegisterPortable` across 176 GiB of host slabs, reclaiming **`352 MiB/GPU` (`1.41 GiB` total = ~168 permanent VRAM expert slots)** of NVIDIA GPU 4 KB page-table overhead, cutting engine load time by **~115 s** (`472.5 s -> 357.3 s`), and pairing with **expert-by-expert pipelined staged 4-GPU H2D** (`427.4 tok/s` @ `pp 4096`). Setting `HY4_RAM_CUDA_REG=1` re-enables zero-copy PCIe DMA (`37.43 GB/s`, `495.1 tok/s` @ `pp 4096`) at the cost of `1.41 GiB` VRAM page tables.
    - **100% Full Engram (`47.52 GB` = `44.26 GiB`)**: `MPOL_INTERLEAVE` across both sockets, `mlock`'d in 2 MiB THP RAM (`--ram-engram`) — cuts Engram lookup latency **100–200×** (`2.09 ms -> 0.010–0.020 ms/window`) with **zero NVMe reads during inference**. (An optional `--engram-nvme-gb <GB>` partial-pin mode with `MADV_RANDOM` + automatic page-cache eviction is also built in for smaller-RAM systems.)
    - **VRAM-only dense/attention/drafter file cache (`14.87 GB`)**: evicted immediately after GPU upload (`HY4_DROP_DENSE_CACHE=1`).
    - **Verified steady-state host RAM**: `VmLck = 208.85 GiB`, `RssAnon = 211.0 GiB`, `RssFile = 0.9–1.1 GiB`, Linux `Cached = 8.5 GiB` (`+0.0 GiB` drift across 5.5K reasoning, 7.7K prompts, vision, and 512-tok decode), `MemAvailable = 22.5–22.7 GiB`, **`VmSwap = 0 kB`**, **`0.00 MiB` added to system swap**.
- **Balanced 4-GPU Split (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `--layer-split 13,22,30 --main-gpu 3 --chunk 4096`, `HY4_RESERVE_GB=0.35,0.25,0.22,0.22`)**:

| GPU | Model & PCIe Link (NUMA) | Layers | DFly2.1 Resident | Permanent Slots (`pool` + `HY4_KV_GROW`) | Borrowed Slots (`HY4_ARENA_BORROW`) | Total Decode Slots |
| --- | --- | --- | --- | --- | --- | --- |
| `CUDA0` | RTX 3060 12 GB (`sm_86`, Gen3 x16 `11.8 GB/s`, `N0`, display) | `0–12` (12 MoE) | — | ~549 | ~241 | **~790** (~66/layer) |
| `CUDA1` | RTX 5060 8 GB (`sm_120`, Gen3 x8 `7.0 GB/s`, `N0`) | `13–21` (9 MoE) | — | ~308 | ~246 | **~554** (~62/layer) |
| `CUDA2` | RTX 5060 8 GB (`sm_120`, Gen3 x8 `7.0 GB/s`, `N1`) | `22–29` (8 MoE) | Layers `0, 1` (`0.33 GB`, `tgt=25,29`) | ~243 | ~246 | **~489** (~61/layer) |
| `CUDA3` | RTX 3060 12 GB (`sm_86`, Gen3 x16 `11.8 GB/s`, `N1`, `main`) | `30–41` (12 MoE) + `output.weight` | Layers `2, 3, 4` + heads (`0.58 GB`, `tgt=33,37,41`) | ~452 | ~249 | **~701** (~58/layer) |
| **Total** | **40 GB VRAM** (`258 / 175 / 159 / 175 MiB` free) | **42 layers** | **`0.91 GB` (`dfly21-hy41-flash-q8_0.dfly2`)** | **1,552–1,565** | **+982** (`8.21 GB`) | **2,534–2,547 / 20,992 (`12.1%`)** |

- **Vision (`--vision on`)**: `815 MB` host-resident `mmproj-Hy4.1-Flash.gguf`, borrowing up to `829 MB` from GPU 3's idle prompt scratch arena (`2,123 MB`, `0 B` permanent VRAM), supporting up to `4,194,304` pixels (`4,160` image tokens).

---

## 2. Key Optimizations Implemented in `maya-hy4`

1. **Direct Anonymous 2 MiB THP RAM Pin + Per-GPU Reserve + 100% NUMA Locality (`src/hy4/hy4_model.cu`, `src/hy4/hy4_lane.hpp`)**:
   - `--mmap-experts off --ram-engram` loads all 20,992 routed experts (`176.0 GB`), `token_embd` (`0.74 GB`), and 100% full Engram (`47.52 GB`) directly into `mlock`'d 2 MiB THP anonymous RAM (`VmLck = 208.85 GiB`, `VmSwap = 0 kB`, `Cached ≈ 8.5 GiB`).
   - 32-expert contiguous NUMA block mapping (`expert_numa_node(e) = (e >> 5) % 2`) achieves **`48/48 (100%)`** NUMA locality (up from `52%` under `e % 2` with Linux 7.0 2 MiB ext4 folios).
   - **Per-GPU VRAM reserve** (`HY4_RESERVE_GB=0.35,0.25,0.22,0.22` / comma-separated `--reserve-gb`) plus **`HY4_RAM_CUDA_REG=0`** (reclaiming `1.41 GiB` of GPU page tables) and **`HY4_DECODE_PEERS=0`** (freeing `134 MB` `dec_ptrs.stage` and removing 17 GB/s PCIe/DDR4 contention + 123 syncs/step) lifts total decode VRAM cache from `2,349 -> 2,534–2,547` slots (`+185–198` real slots), nearly doubles GPU 0 display headroom (`141 -> 258 MiB` free), and cuts load time `472.5 -> 357.3 s`.
2. **Optimal-Stopping Multi-GPU DragonFly 2.1 (`HY4_DRAFT_OPT=1`, `HY4_DRAFT_ALPHA=0.30`, `src/hy4/hy4_main.cpp`)**:
   - On partial-VRAM MoE models, verifying extra low-confidence tail drafts incurs ~24 ms/token of CPU cold-expert bandwidth for negligible expected token gain. `HY4_DRAFT_OPT=1` chooses the 100% lossless verify window $k^* = \arg\max_k (1 + \sum_{j<k} S_j) / (1 + \alpha k^{0.88})$ using cumulative survival probability $S_j = \prod_{m \le j} (\text{cal} \cdot p_m)$ with online EMA calibration of DFly2.1's greedy confidence head under active sampling temperature/penalties.
   - Keeps full 7-token windows on predictable code/edit spans (`Code-Edit` **27.35 tok/s**, `87.4%` accept; Uniswap C# answer **87.3% accept**, `1,015/1,163`) while pruning doomed tail drafts on harder spans (`Code-Python` **13.61 -> 16.80 tok/s**, +23.4%; `Math-Proof` **16.09 -> 18.58 tok/s**, +15.5%; sampled reasoning **13.84 -> 18.62–18.8 tok/s**, +35%).
   - Combined with `MAYA_IQ_MV_REG=0` (`32.24 -> 5.62 ms/round`) and fused 4-lane-per-row `gemv_q8_smallk_add` (`rel 5.92e-08`), total DFly2.1 overhead is `8.92 ms/round` (`4.24×` speedup).
3. **Fast Exact O(V) Penalized Sampling + Bounded Reasoning Defaults (`src/hy4/hy4_main.cpp`, `hy41-flash-abliterated-mix256g-1m.json`)**:
   - Replaces `mm3::sample::dist`'s O(V) `unordered_map` + full 120,832-element sort with a single-pass sparse-cleared penalty filter + `40*T` nat cutoff (`< 0.05 ms/row`, >500× faster, bit-exact to `mm3::sample::dist`).
   - Abliterated Hy4.1-Flash can ramble for 10,000+ reasoning tokens under unfiltered `T=0.9, top_p=1.0` with no `presence_penalty` and `thinking_budget=32768`. Production config sets `temperature=0.7, top_p=0.95, min_p=0.05, presence_penalty=1.0` and `thinking_budget=4096` (adjustable live on the Web UI or via `"reasoning_effort": "none"`), cleanly closing `</think:opensource>` and jumping live sampled reasoning from `14.3–15.0` to **`18.8 tok/s`**.
4. **Single-Pass Multi-Token AVX-2 + FMA + F16C `Q8_0` / `BF16` CPU Lane (`src/hy4/hy4_lane*.cpp`)**:
   - Added 2-row unrolled `q8_0_rows_avx2_2row_nt<2, 3>`, single-pass `q8_0_rows_avx2_nt<5, 6, 7>`, and `bf16_rows_avx2_nt<3>` so speculative verify windows (`T=2..8`) never double- or triple-read weight matrices from DDR4 when an expert receives `3, 5, 6, or 7` tokens. Verified `< 1e-6` vs F64 reference in `hy4_mix256g_cpu_test` and **`109–118 GB/s`** (~95% of dual-Xeon DDR4 peak).
5. **Pipelined NUMA-Local 4-GPU + CPU Hybrid Parallel Prefill (`HY4_PREFILL_SPLIT=1`, `HY4_ATTN_SUB=512`, `--chunk 4096`, `HY4_FAT_ROWS=32`)**:
   - Partitions cold routed experts by token row count across dual-socket AVX-2 CPU + all 4 GPUs simultaneously (`N0` -> GPUs 0/1, `N1` -> GPUs 2/3, online EMA balancing).
   - Pipelines expert-by-expert host bounce `memcpy` with async PCIe H2D on `gg.cs` when `HY4_RAM_CUDA_REG=0`, sustaining **`427.4 tok/s`** (`pp 4096`, **4.02×** baseline) and **`414.0 tok/s`** (`pp 8192`) with zero extra VRAM page tables (and **`495.1 tok/s`** @ `pp 4096` when `HY4_RAM_CUDA_REG=1`).
6. **BF16 Decode Acceleration: Shape-Aware `gemv8_bf16` + `cuBLAS` BF16 Tensor Core GEMM (`src/hy4/hy4_model.cu`, `src/hy4/hy4_kernels.cu`)**:
   - 128-bit coalesced `uint4` BF16 GEMV (`HY4_GEMV_BF16_V8=1`, `328–421 GB/s`, also preferred at `T <= 3` for tall `N >= 16384, K <= 4096` matrices like `attn_gate`/`attn_q_b`) paired with `cuBLAS` BF16 Tensor Core GEMM (`HY4_BF16_BLAS=1`, `305–418 GB/s` on `attn_output` and `T >= 4`).
7. **Full-Cache Live Adaptive Prompt-Arena Lend/Borrow (`HY4_ARENA_BORROW=1`, `HY4_ARENA_BORROW_ADAPT=1`, `HY4_AB_LIVE=2`)**:
   - Borrows `+982` hot VRAM slots (`8.21 GB`) from idle `--chunk 4096` prompt buffers during decode (`2,534–2,547` total VRAM slots) with instant zero-copy release before prompts/vision.
   - `HY4_AB_LIVE=2` promotes across both borrowed and permanent slots (with prior protection for universal hot experts, `min_hits=2.0`, `min_margin=1.5`, and gentle `0.992` EMA decay during long decode), raising true local VRAM hit from **`36.9% -> 52–61.8%`**.

---

## 3. Verified Benchmark Progression (`1M` Context + Vision + 100% Lossless)

### Prefill Optimization Progression (`1M` Context, `HY4_Q4X=0`, Direct Anon RAM-Pin)

| Prefill Engine / Configuration | `pp 512` | `pp 2048` | `pp 4096` | `pp 8192` | Speedup (`4K`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `HY4_ROUTE=stream`, `--chunk 512` (1-GPU serial stream) | 25.2 tok/s | 28.3 tok/s | 28.2 tok/s | ~28 tok/s | 0.27× |
| `HY4_ROUTE=lane`, `--chunk 512` (CPU-only baseline) | 96.2 tok/s | 108.9 tok/s | 106.2 tok/s | ~105 tok/s | 1.00× |
| + `HY4_PREFILL_SPLIT=1` v1 (staged host bounce, `--chunk 2048`) | 124.1 tok/s | 285.3 tok/s | 295.9 tok/s | 290.3 tok/s | 2.79× |
| **Production Pipelined Staged 4-GPU (`HY4_RAM_CUDA_REG=0`, `--chunk 4096`, `2,534–2,547` VRAM slots)** | 160.1 tok/s | 323.3 tok/s | **427.4 tok/s** | **414.0 tok/s** | **4.02×** |
| Optional Zero-Copy 4-GPU (`HY4_RAM_CUDA_REG=1`, `--chunk 4096`, `2,349` VRAM slots) | **225.2 tok/s** | **407.9 tok/s** | **495.1 tok/s** | **479.8 tok/s** | **4.66×** |

### Decode Optimization Progression (4-Prompt Suite, Greedy, `1M` Context, `parse_special=True`)

| Stage / Configuration | Code-Python | Math-Proof | Prose-Tech | Code-Edit | **4-Prompt Mean** | True VRAM Hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain baseline (`spec=0`, no DFly2.1) | 9.7 | 11.1 | 9.9 | 11.7 | **~10.6 tok/s** | ~31% |
| Multi-GPU DFly2.1 (`floor=0.65`, static `2,009` slots) | 13.17 | 17.47 | 12.06 | 21.67 | **16.09 tok/s** | 31.0% |
| Flat `floor=0.55` + `HY4_RAM_CUDA_REG=0` + `HY4_AB_LIVE=2` (`2,547` slots, `HY4_PROF=1`) | 13.61 | 16.09 | 12.35 | 26.40 | **17.11 tok/s** | 47.9% |
| **Production (`HY4_DRAFT_OPT=1`, `HY4_AB_LIVE=2`, `HY4_DECODE_PEERS=0`, `NT=2..8` AVX2, `2,547` slots)** | **16.80** | **18.58** | **13.24** | **27.35** | **18.99 tok/s** | **50–61.8%** |

### Live HTTP `serve/server.py` Production E2E Validation (`tools/hy4/start-hy4-1m-rampin.sh`, `hy41-flash-abliterated-mix256g-1m.json`)

| Test (`1M` ctx, `HY4_Q4X=0`, Direct Anon RAM-Pin) | Before (`HY4_DECODE_PEERS=1`, `HY4_RAM_CUDA_REG=1`, `T=0.9 top_p=1.0`, `think_budget=32768`) | **After (Final Production: `HY4_RAM_CUDA_REG=0`, `HY4_DECODE_PEERS=0`, `HY4_AB_LIVE=2`, `HY4_DRAFT_OPT=1`, `T=0.7 top_p=0.95 min_p=0.05 pp=1.0`, `think_budget=4096`)** |
| --- | --- | --- |
| **Load Time / Host RAM (`READY -> FINAL`)** | `472.5 s`; `VmLck 208.85 GiB`, `Cached 6.3 GiB`, `VmSwap 0 kB` | **`357.3 s` (-115 s faster!)**; `VmLck 208.85 GiB`, `RssAnon 211.0 GiB`, `Cached 8.5 GiB` (`+0.0 GiB` drift), `Avail 22.5 GiB`, **`VmSwap 0 kB`, `SysSwap delta 0.00 MiB`** |
| **VRAM Slots & Headroom (GPUs 0 / 1 / 2 / 3)** | `2,349` slots (`141 / 129 / 179 / 184 MiB` free) | **`2,534` slots (+185 real slots!)**; **`258 / 175 / 159 / 175 MiB` free** (`44–50°C`) |
| **1. Coding (`200 tok`)** | `18.2 tok/s` | **`18.6 tok/s`** (`52.1%` true VRAM hit, `12.03 s` e2e) |
| **2. High-Effort Math Reasoning (`259 tok`)** | `18.0 tok/s` | **`18.1 tok/s`** (`53.6%` true VRAM hit, `15.93 s` e2e) |
| **2b. Real Uniswap v3 C# + Nethereum Reasoning (Config Defaults)** | Stuck thinking **10,420 tok (~12 min)** at **14.3–15.0 tok/s**, `36.9%` true VRAM hit, `0` answer tokens until SIGTERM | **`18.8 tok/s`** sustained (`5,500 tok`), **`50.7%` true VRAM hit**, **69.1% thinking / 87.3% answer DFly2.1 accept**, clean `</think>` close + complete `4,935`-char C# answer! |
| **3. Code-Edit (`200 tok`)** | `26.4 tok/s` | **`25.7 tok/s`** (`10.20 s` e2e, `46.7%` true VRAM hit) |
| **4. Long Prompt (`7,707 tok` + `80 tok` gen)** | `23.32 s` total (`HY4_RAM_CUDA_REG=1`) | **`26.39 s` total (`3.2×` faster than `84 s` baseline)** |
| **5. Real `384×384` PNG Vision (`180 tok`)** | `13.0 tok/s` (`0 B` perm VRAM) | **`13.6 tok/s`** (`17.04 s` e2e, exact colors/shapes/positions, `0 B` perm VRAM) |
| **6. Sustained 512-Token Decode** | `17.1 tok/s` | **`17.6 tok/s`** (`31.58 s` e2e) |

### Hardware Ceiling Note (Why Lossless `Mix-256G` Decode Plateaus Around `18–28 tok/s`)

With `HY4_Q4X=0` (100% lossless checkpoint weights), each `Mix-256G` expert is `7.52–9.74 MB` (`176 GB` across 41 layers).
The four consumer GPUs (`40 GB` total VRAM) hold `2,534–2,547 / 20,992` experts (`12.1%` -> **`50–61.8%` true local VRAM hit**),
leaving ~`22–35` unique CPU-lane experts per layer per verify step (`~7–11 GB` read from DDR4 per verify pass) plus `9.92 GB` of
BF16 attention weights streamed across the 4 GPUs. Because the AVX-2 CPU lane already runs at `109–118 GB/s` (~95% of dual-Xeon
E5-2680 v4 DDR4 peak) and GPU BF16 attention runs at `305–421 GB/s` (~86–94% of GDDR6/GDDR7 peak), each verify step has a hard
hardware floor of `~125–165 ms/step`, yielding **25–28+ tok/s** on high-acceptance code-edit/copy spans and **17–19 tok/s** on
general coding, math, and sampled reasoning. Reaching `40+ tok/s` on this 40 GB GPU + DDR4 rig would require smaller expert
footprints (e.g., 4-bit / lower-bpw GGUF) or higher-VRAM GPUs holding >75% of routed experts in VRAM.

---

## 4. Launch Commands (Clean Direct RAM-Pin Server)

Recommended clean launcher (stops any running engine/DS4 pin helper, flushes stale swap to `0`, drops model shard page cache, and starts direct anonymous RAM-pinned `1M` Hy4.1-Flash on port `8080`):

```bash
/home/gopi/strata-deepseek4/tools/hy4/restart-hy4-1m-clean.sh
```

Or launch directly (without sudo swap flush; still drops all model shard page cache before allocating THP slabs):

```bash
/home/gopi/strata-deepseek4/tools/hy4/start-hy4-1m-rampin.sh
```

*(Note: cold load reads `224 GB` once from NVMe into direct anonymous 2 MiB THP RAM in `~5.9 min` on Crucial P3 Plus QLC NVMe, after which inference runs 100% from RAM + VRAM with `0` NVMe reads and `0 kB` swap.)*

---

## Credits & Upstream Licenses

- **Benchmarks & optimization by Gopi (`@gopinath87607`)** — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya (MIT)
- **Project Maya / Strata** (`maya-hy4` upstream engine base, MIT)
- **Tencent AngelSpec** (`DFly2.1` speculative decoding reference architecture, Apache-2.0)
- **Tencent HY License v1.0** (Hy4.1-Flash model weights & DFly2.1 drafter weights; `orcarouter/Hy4.1-flash-abliterated-GGUF` quantization)
