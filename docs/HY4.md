# Hy4.1-Flash-Abliterated (`Mix-256G`, `maya-hy4`) — 1M Context, Direct RAM-Pin, Zero-Copy 4-GPU Prefill & DFly2.1

> Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya

Native heterogeneous multi-GPU + dual-socket CPU inference for
[`orcarouter/Hy4.1-flash-abliterated-GGUF`](https://huggingface.co/orcarouter/Hy4.1-flash-abliterated-GGUF)
(`Mix-256G`, 7 shards, `221.86 GiB`, 100% lossless checkpoint weights `HY4_Q4X=0`) with full **1,048,576 (`1M`)** context,
**4.19M-pixel Vision** (`mmproj-Hy4.1-Flash.gguf`, 0 permanent VRAM), **direct anonymous 2 MiB THP RAM pinning**
(`--mmap-experts off --ram-engram`, `0 B` swap, `0` NVMe reads at inference), **zero-copy 4-GPU + CPU parallel prefill**
(`495.1 tok/s` @ `4K`, **4.66×** over baseline), **zero-copy peer-GPU decode offload**, and **lossless multi-GPU
DragonFly 2.1 (`DFly2.1`) + suffix lookup** speculative decoding on mixed consumer NVIDIA GPUs
(`2× RTX 3060 12 GB + 2× RTX 5060 8 GB`) and dual-socket Xeon AVX-2 CPUs (`2× E5-2680 v4`, 28 physical cores,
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
    - **All 20,992 routed experts (`176.0 GB` = `163.9 GiB`) + `token_embd` (`0.74 GB`)**: partitioned in contiguous 32-expert (~80 MB) NUMA blocks (`expert_numa_node(e) = (e >> 5) % 2`, eliminating Linux 7.0 2 MiB folio ping-pong from `52% -> 100%` NUMA locality, verified `48/48`) with `MPOL_PREFERRED` per node + **`cudaHostRegisterPortable` (`41/41` layers, `176.0 GB`)** for zero-copy 4-GPU PCIe DMA (**`37.43 GB/s`** aggregate: `11.77 / 6.95 / 6.95 / 11.76 GB/s` across `N0/N0/N1/N1` with zero QPI hops!).
    - **100% Full Engram (`47.52 GB` = `44.26 GiB`)**: `MPOL_INTERLEAVE` across both sockets, `mlock`'d in 2 MiB THP RAM (`--ram-engram`) — cuts Engram lookup latency **100–200×** (`2.09 ms -> 0.010–0.020 ms/window`) with **zero NVMe reads during inference**. (An optional `--engram-nvme-gb <GB>` partial-pin mode with `MADV_RANDOM` + automatic page-cache eviction is also built in for smaller-RAM systems.)
    - **VRAM-only dense/attention/drafter file cache (`14.87 GB`)**: evicted immediately after GPU upload (`HY4_DROP_DENSE_CACHE=1`).
    - **Verified steady-state host RAM**: `VmLck = 208.85 GiB`, `RssAnon = 210.8 GiB`, `RssFile = 0.9–1.1 GiB`, Linux `Cached = 6.2–6.3 GiB` (`+0.0 GiB` drift across 7.7K prompts, vision, and 512-tok decode), `MemAvailable = 19.5–20.6 GiB`, **`VmSwap = 0 kB`**, **0 B added to system swap**.
- **Balanced 4-GPU Split (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `--layer-split 13,22,30 --main-gpu 3 --chunk 4096 --reserve-gb 0.60`)**:

| GPU | Model & PCIe Link (NUMA) | Layers | DFly2.1 Resident | Permanent Slots (`pool` + `HY4_KV_GROW`) | Borrowed Slots (`HY4_ARENA_BORROW`) | Total Decode Slots |
| --- | --- | --- | --- | --- | --- | --- |
| `CUDA0` | RTX 3060 12 GB (`sm_86`, Gen3 x16 `11.8 GB/s`, `N0`) | `0–12` (12 MoE) | — | ~514 | ~241 | **~755** (~63/layer) |
| `CUDA1` | RTX 5060 8 GB (`sm_120`, Gen3 x8 `7.0 GB/s`, `N0`) | `13–21` (9 MoE) | — | ~265 | ~241 | **~506** (~56/layer) |
| `CUDA2` | RTX 5060 8 GB (`sm_120`, Gen3 x8 `7.0 GB/s`, `N1`) | `22–29` (8 MoE) | Layers `0, 1` (`0.33 GB`, `tgt=25,29`) | ~209 | ~241 | **~450** (~56/layer) |
| `CUDA3` | RTX 3060 12 GB (`sm_86`, Gen3 x16 `11.8 GB/s`, `N1`, `main`) | `30–41` (12 MoE) + `output.weight` | Layers `2, 3, 4` + heads (`0.58 GB`, `tgt=33,37,41`) | ~419 | ~240 | **~659** (~55/layer) |
| **Total** | **40 GB VRAM** (`521–622 MiB` free/GPU) | **42 layers** | **`0.91 GB` (`dfly21-hy41-flash-q8_0.dfly2`)** | **~1,386–1,413** | **+963** (`8.04 GB`) | **2,349–2,376 / 20,992 (`11.3%`)** |

- **Vision (`--vision on`)**: `815 MB` host-resident `mmproj-Hy4.1-Flash.gguf`, borrowing up to `829 MB` from GPU 3's idle prompt scratch arena (`2,123 MB`, `0 B` permanent VRAM), supporting up to `4,194,304` pixels (`4,160` image tokens).

---

## 2. Key Optimizations Implemented in `maya-hy4`

1. **Direct Anonymous 2 MiB THP RAM Pin + 100% NUMA Locality (`src/hy4/hy4_model.cu`, `src/hy4/hy4_lane.hpp`)**:
   - `--mmap-experts off --ram-engram` loads all 20,992 routed experts (`176.0 GB`), `token_embd` (`0.74 GB`), and 100% full Engram (`47.52 GB`) directly into `mlock`'d 2 MiB THP anonymous RAM (`VmLck = 208.85 GiB`, `VmSwap = 0 kB`, `Cached ≈ 6.2 GiB`).
   - 32-expert contiguous NUMA block mapping (`expert_numa_node(e) = (e >> 5) % 2`) achieves **`48/48 (100%)`** NUMA locality (up from `52%` under `e % 2` with Linux 7.0 2 MiB ext4 folios).
   - `cudaHostRegisterPortable` on all 41 expert layer slabs (`176.0 GB`, `0.27 s / 4 GiB` with THP) unlocks true zero-copy PCIe DMA (`37.43 GB/s` across 4 GPUs) with `0 ms` CPU `memcpy` bounce.
2. **Zero-Copy NUMA-Local 4-GPU + CPU Hybrid Parallel Prefill (`HY4_PREFILL_SPLIT=1`, `HY4_ATTN_SUB=512`, `--chunk 4096`, `HY4_FAT_ROWS=32`)**:
   - Partitions each MoE layer's cold routed experts by token row count: fewest-row memory-bound experts run on the dual-socket AVX-2 CPU lane (`107–118 GB/s` DDR4) in parallel with the heaviest compute-bound experts double-buffered via zero-copy PCIe DMA across **all 4 GPUs simultaneously** (`N0` experts -> GPUs 0/1, `N1` experts -> GPUs 2/3, weighted by PCIe link speed with online EMA CPU/GPU and owner/peer balancing).
   - Lifts prefill throughput up to **4.66×** over baseline: `pp 512`: `96.2 -> 234.3 tok/s`, `pp 2048`: `108.9 -> 418.3 tok/s`, **`pp 4096`: `106.2 -> 495.1 tok/s`**, **`pp 8192`: `~105 -> 479.8 tok/s`** (`7,707`-token live HTTP prompt wall time cut **`84 s -> 23.3 s`**, `3.6×` faster).
   - `HY4_ATTN_SUB=512` keeps `--chunk 4096` attention scratch compact while `HY4_ARENA_BORROW` borrows `+963` slots (`8.04 GB`) back during decode so decode VRAM capacity stays high (`2,349–2,376` slots).
3. **Zero-Copy Peer-GPU Decode Cold-Expert Offload (`HY4_DECODE_PEERS=1`)**:
   - During `T >= 2` DFly2.1 / suffix verify windows, reserves 4 staging slots inside `dec_ptrs` and offloads the heaviest multi-token cold experts to the 3 idle peer GPUs over NUMA-local zero-copy PCIe DMA (`x16=3, x8=2`, auto-scaled `-1` on `T=2` and `11.4 MB` mixed BF16 layers) in parallel with the CPU lane — hidden cleanly inside CPU wall time (`3.08 ms` peer vs `3.53 ms` CPU), lifting combined GPU+peer hit rate to **`55–66%`** and improving live HTTP coding (`17.0 -> 18.2 tok/s`) and reasoning (`17.6 -> 18.0 tok/s`).
4. **AVX-2 + FMA + F16C Multi-Row & Multi-Token `Q8_0` / `BF16` CPU Lane (`src/hy4/hy4_lane*.cpp`)**:
   - Multi-row (`2×`) and multi-token batched AVX-2 `Q8_0` and `BF16` kernels verified at **`118.1 GB/s`** (`Q8_0`), **`109.0 GB/s`** (`mix_q8_bf16`), **`106.9 GB/s`** (`BF16`) — ~95% of dual-Xeon DDR4 peak bandwidth.
5. **BF16 Decode Acceleration: `gemv8_bf16` (`T=1`) + `cuBLAS` BF16 Tensor Core GEMM (`T >= 2`)**:
   - 128-bit coalesced `uint4` BF16 GEMV (`HY4_GEMV_BF16_V8=1`, `335–425 GB/s` at `T=1`).
   - `cuBLAS` BF16 Tensor Core GEMM (`HY4_BF16_BLAS=1`, `T >= 2`, reusing `xh16` in `dec_ptrs`, including narrowed `output.weight`) reaches **`275–416 GB/s`** (`1.5–2.0×` faster; cuts `output.weight` `4.18 -> 2.26 ms` at 0 extra VRAM).
6. **Multi-GPU Lossless DragonFly 2.1 (`DFly2.1`) Speculative Drafter (`tools/hy4/dfly21_to_gguf.py`, `src/hy4/hy4_model.cu`, `src/hy4/hy4_kernels.cu`)**:
   - Full AngelSpec DFly2.1 math (`fuse012`, `sample_from_anchor` `T=n <= 7`, split `Q8_0` `logit_correction`, `slot_scale`, calibrated `confidence_head` sigmoid), exact greedy parity verified (`128/128`).
   - `MAYA_IQ_MV_REG=0` (`32.24 -> 5.62 ms/round`) + fused 4-lane-per-row `gemv_q8_smallk_add` (`rel 5.92e-08`) cut total DFly2.1 overhead from **`38.74 -> 8.92 ms/round` (`4.24×` speedup)**.
7. **Zero-Copy Prompt-Arena Lend/Borrow + Prompt-Guided & Zero-Stall Live Adaptive Cache (`HY4_ARENA_BORROW=1`, `HY4_ARENA_BORROW_ADAPT=1`, `HY4_AB_LIVE=1`)**:
   - Borrows `+963` extra hot VRAM slots (`8.04 GB`) from idle `--chunk 4096` prompt buffers during decode (`T <= W`) using zero-copy `cudaMemcpyAsync` straight from `ram_blob` (`l.ram_dma`), with instant zero-copy release before prompts/vision.
   - Empirical-Bayes prompt-guided slot selection + zero-stall async in-request promotion (`gp.s_ab`, zero-copy DMA when `l.ram_dma` is true).

---

## 3. Verified Benchmark Progression (`1M` Context + Vision + 100% Lossless)

### Prefill Optimization Progression (`1M` Context, `HY4_Q4X=0`, Direct Anon RAM-Pin)

| Prefill Engine / Configuration | `pp 512` | `pp 2048` | `pp 4096` | `pp 8192` | Speedup (`4K`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `HY4_ROUTE=stream`, `--chunk 512` (1-GPU serial stream) | 25.2 tok/s | 28.3 tok/s | 28.2 tok/s | ~28 tok/s | 0.27× |
| `HY4_ROUTE=lane`, `--chunk 512` (CPU-only baseline) | 96.2 tok/s | 108.9 tok/s | 106.2 tok/s | ~105 tok/s | 1.00× |
| + `HY4_PREFILL_SPLIT=1` v1 (staged host bounce, `--chunk 2048`) | 124.1 tok/s | 285.3 tok/s | 295.9 tok/s | 290.3 tok/s | 2.79× |
| + **Zero-copy `cudaHostRegister` + NUMA-local 4-GPU (`--chunk 2048`)** | **234.3 tok/s** | **418.3 tok/s** | 421.5 tok/s | 405.6 tok/s | 3.97× |
| + **Zero-copy 4-GPU + `--chunk 4096` + `HY4_ATTN_SUB=512` + `HY4_FAT_ROWS=32`** | 225.2 tok/s | 407.9 tok/s | **495.1 tok/s** | **479.8 tok/s** | **4.66×** |

### Decode Optimization Progression (4-Prompt Suite, Greedy, `1M` Context)

| Stage / Configuration | Code-Python | Math-Proof | Prose-Tech | Code-Edit | **4-Prompt Mean** | GPU/Peer Hit | Engram / DFly2.1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain baseline (`spec=0`, no DFly2.1) | 9.7 | 11.1 | 9.9 | 11.7 | **~10.6 tok/s** | ~31% | mmap / — |
| Multi-GPU DFly2.1 (`floor=0.65`, static `2,009` slots) | 13.17 | 17.47 | 12.06 | 21.67 | **16.09 tok/s** | 31.0% | mmap / 38.74 ms |
| + `MAYA_IQ_MV_REG=0` + `HY4_ARENA_BORROW=1` | 15.04 | 19.74 | 14.64 | 23.14 | **18.14 tok/s** | 35.9% | mmap / 11.21 ms |
| + `cuBLAS` BF16 + `gemv_q8_smallk_add` + adaptive borrow (`--reserve-gb 0.30`, `2,482` slots) | 16.93 | **23.27** | 15.49 | **27.85** | **20.89 tok/s** | 42.7% | mmap / 8.92 ms |
| **Production Direct Anon RAM-Pin (`--mmap-experts off --ram-engram --chunk 2048 --reserve-gb 0.55`, `2,357` slots, `HY4_DECODE_PEERS=1`, `0 B` swap, `0` NVMe reads)** | 15.39 | 19.55 | 12.44 | 27.80 | **18.80 tok/s** | **56–64%** | **0.010–0.020 ms** / 8.92 ms |

*(Note: `--reserve-gb 0.55–0.60` keeps `521–626 MiB` free VRAM headroom on GPU 0 [display RTX 3060] and all 4 GPUs vs `0.30` which put GPU 0 at 96.5% VRAM.)*

### Live HTTP `serve/server.py` Production E2E Validation (`tools/hy4/start-hy4-1m-rampin.sh`, `hy41-flash-abliterated-mix256g-1m.json`)

| Test (`1M` ctx, `--mmap-experts off --ram-engram --chunk 4096 --reserve-gb 0.60`) | Result (Before: file-mmap + 20 GB NVMe Engram, `chunk 512`) | **Result (Final: Direct Anon RAM-Pin + Full Engram + Zero-Copy 4-GPU + Peer Decode)** |
| --- | --- | --- |
| **Host RAM (`READY -> AFTER-4K -> FINAL`)** | `VmLck 190.2 GiB`, `Cached 196.6 GiB`, `VmSwap 0 kB` | **`VmLck 208.85 GiB`, `RssAnon 210.8 GiB`, `Cached 6.3 GiB` (`+0.0 GiB` drift), `Avail 19.5 GiB`, `VmSwap 0 kB`, `SysSwap delta -0.22 MiB`** |
| **GPU VRAM Headroom (GPUs 0 / 1 / 2 / 3)** | GPU 0 near edge (`~424 MiB` free @ `0.30`) | **`521 / 572 / 622 / 561 MiB` free** (`46–53°C`, `2,349` decode slots) |
| **1. Coding (`200 tok`)** | `17.0 tok/s` (`48.9%` hit) | **`18.2 tok/s`** (`64.1%` GPU+peer hit, `12.15 s` e2e) |
| **2. High-Effort Reasoning (`264 tok`, exact math)** | `17.6 tok/s` (`43.2%` hit) | **`18.0 tok/s`** (`62.5%` hit, `15.79 s` e2e) |
| **3. Code-Edit (`201 tok`)** | `26.5 tok/s` (`40.5%` hit) | **`26.4 tok/s`** (`55.4%` hit, `9.54 s` e2e) |
| **4. Long Prompt (`7,707 tok` + `80 tok` gen)** | `84 s` total (`11.6 tok/s` gen, ~100 tok/s pp) | **`23.32 s` total (`3.6×` faster! `~460+ tok/s` pp, `12.4 tok/s` gen, `54.8%` hit)** |
| **5. Real `384×384` PNG Vision (`180 tok`)** | `18 s` (`12.8 tok/s`, `27.6%` hit) | **`16 s` (`13.0 tok/s`, `42.0%` hit, exact colors/shapes/positions, `0 B` perm VRAM)** |
| **6. Sustained 512-Token Decode** | `18.9 tok/s` (`34.6%` hit) | **`17.1 tok/s`** (`50.0%` hit, `31.19 s` e2e) |

### Hardware Ceiling Note (Why Lossless `Mix-256G` Decode Plateaus Around `17–28 tok/s`, Not `40+ tok/s`)

With `HY4_Q4X=0` (100% lossless checkpoint weights), each `Mix-256G` expert is `7.52–9.74 MB` (`176 GB` across 41 layers).
The four consumer GPUs (`40 GB` total VRAM) hold `2,349–2,482 / 20,992` experts (`11.3–11.8%` -> `~40–49%` local VRAM hit,
lifted to `55–66%` combined with `HY4_DECODE_PEERS=1`), still leaving ~`30–40` unique CPU-lane experts per layer per verify
step (`~11–14 GB` read from DDR4 per verify pass). Because the AVX-2 CPU lane already runs at `109–118 GB/s` (~95% of
dual-Xeon E5-2680 v4 DDR4 peak) and zero-copy 4-GPU PCIe runs at `37.4 GB/s`, each `T=7` verify step has a hard hardware
floor of `~130–160 ms` CPU||peer + `~35 ms` GPU dense + `~9 ms` DFly2.1 = `~175–205 ms/step`. That yields **25–28+ tok/s**
on high-acceptance code-edit/copy workloads (`5–6` tok/step) and **16–23 tok/s** on general coding/math/prose (`3.5–4.8`
tok/step). Reaching `40+ tok/s` on this 40 GB GPU + DDR4 rig would require smaller expert footprints (e.g., 4-bit
`HY4_Q4X=1` / lower-bpw GGUF) or higher-VRAM GPUs holding >75% of routed experts in VRAM.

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

*(Note: cold load reads `224 GB` once from NVMe into direct anonymous 2 MiB THP RAM + registers `176 GB` with CUDA in ~6.5 min on Crucial P3 Plus QLC NVMe, after which inference runs 100% from RAM + VRAM with `0` NVMe reads and `0 kB` swap.)*

---

## Credits & Upstream Licenses

- **Benchmarks & optimization by Gopi (`@gopinath87607`)** — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya (MIT)
- **Project Maya / Strata** (`maya-hy4` upstream engine base, MIT)
- **Tencent AngelSpec** (`DFly2.1` speculative decoding reference architecture, Apache-2.0)
- **Tencent HY License v1.0** (Hy4.1-Flash model weights & DFly2.1 drafter weights; `orcarouter/Hy4.1-flash-abliterated-GGUF` quantization)
