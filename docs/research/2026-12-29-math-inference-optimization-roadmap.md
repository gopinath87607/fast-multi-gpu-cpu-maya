# Deep Research Report: Math, Kernel & Systems Inference Optimization Roadmap (2025–2026)

> **Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607)) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya**  
> *Date: 2026-12-29 · Target Rig: `2× RTX 3060 12 GB (sm_86, PCIe Gen3 x16)` + `2× RTX 5060 8 GB (sm_120, PCIe Gen3 x8)` [`40 GiB VRAM`] · `2× Intel Xeon E5-2680 v4 (28c/56t Broadwell AVX-2+F16C)` · `247 GiB DDR4` · Crucial P3 Plus NVMe · CUDA 13.2*

---

## Executive Summary

Cross-referencing 2024–2026 arXiv literature, open-source inference repositories (with verified on-disk `LICENSE` audit), and a direct line-by-line audit of all four engines (`maya-ds4`, `maya-hy4`, `strata-nemochonk`, `strata-glimmer`) identifies **16 high-leverage optimizations** across five domains:

1. **Immediate Zero-Code / Low-Effort Codebase Gaps (Tier 0 — 100% Strictly Lossless)**:
   - **`DS4_ARENA_THP=1` / `DS4_COPY_HUGETLB=1`**: Host kernel THP is `[madvise]`, and [`src/ds4/ds4_model.cu`](../../src/ds4/ds4_model.cu#L11762-L11766) leaves THP **OFF** by default. The 192 GB RAM-pinned expert arena currently uses **4 KB pages** (`6 MB` Broadwell L2 STLB reach vs **`3 GB` reach on 2 MB hugepages — 512× fewer TLB misses and 512× fewer IOMMU/CUDA PTEs**).
   - **Extend `DS4_KV_GROW=1` to RAM-Pinned GGUF + `DS4_EXL3_LEND=3`**: Reclaims **`~2.2 GB` (`~180–200` extra hot VRAM expert slots, `+10–11%` capacity)** from unused `1M` KV cache tails at `<100K` context — **100% strictly lossless**.
   - **Draft-Only `MoE-Spec` Resident Bias & Expert Budgeting (`arXiv:2602.16052`) on DSpark (`l.mtp`)**: Opt-in `DS4_DRAFT_PRIOR` / `DS4_DRAFT_RESIDENT_SKIP_W` / `DS4_DRAFT_RESIDENT_TOPK` applied **strictly inside DSpark drafter blocks (`l.mtp`)** eliminates DSpark's `~18%` CPU-lane misses while keeping target verification **100% mathematically bit-exact lossless**.
2. **Strictly Lossless Algorithmic & Speculative Breakthroughs (Tier 1)**:
   - **`EVICT` (`arXiv:2605.00342`) + `Sequoia` 2-Branch Mini-Tree Verification**: All four engines currently verify **linear chains only**. A 6-node MoE-aware mini-tree (branching only when pos-1 probability is split) + `EVICT` cost-aware truncation boosts accepted tokens/round by **+8% to +15% strictly losslessly**.
   - **`PEARL` + `SpecMoE` (`arXiv:2604.10152`) Async Drafting & Draft-Stage Expert Prefetching**: While DSpark runs on `CUDA3` (`5–8 ms`), `CUDA0/1/2` sit idle — pre-fetching layer-0..2 experts or overlapping next draft behind target verify hides drafter time (**+5% to +10%**).
   - **`HybriMoE` (`arXiv:2504.05897`) & `FineMoE` (`arXiv:2502.05370`) Score-Based Dynamic Expert Caching (`DS4_RECENT_SCORE=1`)**: Upgrading `DS4_RECENT=32`'s pure LRU (`rc_stamp`) to exponentially-decayed routing-weight × frequency scoring + admission gating prevents 1-hit scan pollution (up to **+39% hit rate** in FineMoE).
   - **Zero-Syscall `io_uring` (`READ_FIXED` + `REGISTER_FILES` + optional `SQPOLL`) for `maya-ds4` & `maya-hy4` Engram**: Upgrades [`src/hy4/hy4_engram_io.hpp`](../../src/hy4/hy4_engram_io.hpp) (`HY4_EG_IOURING_FIXED=1`, `HY4_EG_SQPOLL=1`) and ports bounded-QD `io_uring` (`DS4_EG_IOURING=1`) into [`src/ds4/ds4_engram_io.hpp`](../../src/ds4/ds4_engram_io.hpp).
3. **Math, Lossless Compression & Architecture-Specific Kernels (Tier 2)**:
   - **`DFloat11` (`NeurIPS 2025`, Apache-2.0) & `ZipNN` / `rANS` Lossless Weight Compression**: **30% smaller BF16 weights, bit-for-bit identical** — fits **+43% more experts into 40 GiB VRAM** on `NemoChonk-Nano-95B Full Native BF16`, and cuts PCIe Gen3 transfer bytes on streamed experts (`6.9–11.0 GB/s → 9–14.5 GB/s` effective).
   - **Native Blackwell `sm_120` `MXFP4` Tensor Cores (`mma.sync.aligned.kind::mxf4nvf4`, CUDA 13.2)**: Enables native 2×–4× faster FP4 Tensor Cores on `CUDA1` & `CUDA2` (`2× RTX 5060`).
   - **CUDA 12.8–13.2 Conditional Graph Nodes (`IF/ELSE`, `SWITCH`)**: Captures dynamic MoE routing + `cpu_any` skips inside a single device-evaluated graph on CUDA 13.2.
   - **`ik_llama.cpp` (`MIT`) `R4` Row-Interleaved Repacking & Microsoft `T-MAC` (`MIT`) `vpshufb` LUT-GEMM**: Eliminates AVX-2 cache-line waste on `IQ2`/`IQ3` `T>=2` / CPU prefill and bit-unpacking on `TernaryNet T-NemoChonk-422B`.
   - **`Mega-mHC` Register-Resident Sinkhorn-Knopp (`deepseek-ai/TileKernels`, MIT, `arXiv:2512.24880`)**: Fuses 20-iter Birkhoff Sinkhorn + post + pre + RMSNorm inside warp registers on `maya-ds4`.
4. **Ultra-Long-Context (`1M`) KV-Cache Math (Tier 3 — Near-Lossless Opt-In)**:
   - **Google DeepMind `TurboQuant` (`arXiv:2504.19874`, ICLR 2026) = `PolarQuant` + 1-bit `QJL` Unbiased 3-Bit KV Cache**: Upgrades `HorizonKV WHT-4` (4-bit) to **3-bit zero-bias inner product** (**-25% KV VRAM over WHT-4, -77% vs BF16** → `+600–800` more VRAM experts on `NemoChonk` & `Hy4` at `1M` context).
   - **`ShadowKV` (`arXiv:2410.21465`, Apache-2.0) + `DiffSpec`**: Low-rank GPU K-cache + CPU-offloaded V-cache with sparse reconstruction for multi-slot `128K–1M` serving on `Muse-Glimmer 30B` & `NemoChonk-Flash-422B`.

```mermaid
flowchart LR
    subgraph Hardware["Rig Bottlenecks"]
        B1["Broadwell DDR4 BW<br/>80-118 GB/s + 4KB TLB"]
        B2["PCIe Gen3 x16/x8<br/>6.9-11.0 GB/s"]
        B3["40 GiB Total VRAM<br/>2x 3060 + 2x 5060"]
        B4["Chain-Only Speculative<br/>Verify & Sync Draft"]
        B5["NVMe Engram Random<br/>Reads (211 GB)"]
    end

    subgraph Fixes["Highest-ROI 2025-2026 Solutions"]
        F1["DS4_ARENA_THP=1 + R4 Repack<br/>+ T-MAC vpshufb LUT"]
        F2["DFloat11 / rANS Lossless<br/>30% Smaller Blobs + SpecMoE"]
        F3["DS4_KV_GROW + HybriMoE Score<br/>Cache + TurboQuant 3-bit KV"]
        F4["EVICT / Sequoia Mini-Tree<br/>+ PEARL Async + Draft Budget"]
        F5["io_uring READ_FIXED<br/>+ REGISTER_FILES + SQPOLL"]
    end

    B1 --> F1
    B2 --> F2
    B3 --> F3
    B4 --> F4
    B5 --> F5
```

---

## 1. Hardware Physics & Roofline Analysis

| Subsystem | Measured Capacity on Rig | Primary Bottleneck Today | Highest-Leverage Mathematical / Systems Lever |
| --- | --- | --- | --- |
| **Dual-Socket Broadwell DDR4** | `~80–118 GB/s` across 28 physical cores (`0.17–0.20 ms/expert` on `UD-Q2_K_XL`) | ~78–80% of routed experts run on CPU; **4 KB pages = 6 MB STLB reach** on 192 GB arena | **Hugepages (`DS4_ARENA_THP=1`)**, **higher VRAM hit rate (`DS4_KV_GROW` + `DS4_RECENT_SCORE`)**, **fewer rounds via Tree-Verify (`EVICT`/`Sequoia`)**, **R4 repack**, **`T-MAC` LUT** |
| **PCIe Gen3 Links** | `CUDA0/3`: `10.0–11.1 GB/s` (`x16`) · `CUDA1/2`: `6.6–7.0 GB/s` (`x8`) | Peer streaming & prompt expert streaming limited by raw bytes transferred (`13.5 MB/exp`) | **Lossless entropy compression (`DFloat11` / `rANS` -> -25–30% bytes)**, **draft-stage prefetch (`SpecMoE`)**, **auto-chunking + FP16 TC (`DS4_FAT_RING`)** |
| **40 GiB Heterogeneous VRAM** | `12 + 8 + 8 + 12 GiB` (`1,827–1,856` slots on `UD-Q2_K_XL`, `~2.5 GB` KV for `1M`) | Unused `1M` KV cache locks ~2.2 GB VRAM; pure LRU suffers 1-hit churn; BF16 wastes exponent bits | **`DS4_KV_GROW=1` on GGUF+LEND**, **`DS4_RECENT_SCORE=1` (`HybriMoE`/`FineMoE`)**, **`DFloat11` BF16 (-30% VRAM)**, **`TurboQuant` 3-bit KV (-25% vs WHT-4)** |
| **Blackwell `sm_120` (`2× RTX 5060`)** | Native FP4/INT8/BF16 Tensor Cores, `99 KiB` shared mem (no datacenter TMEM) | `MXFP4` experts & DSpark blocks dequantize in CUDA ALU registers; host launch gaps on `T=1..6` | **Native `mma.sync.aligned.kind::mxf4nvf4`**, **CUDA 13.2 `IF`/`SWITCH` conditional graphs** |
| **Crucial P3 Plus NVMe (Engram)** | `~8K–65K` random IOPS (`211 GB` DS4 Engram, `io_uring` Hy4 Engram) | `maya-ds4` uses 64 POSIX `pread()` threads; `maya-hy4` `io_uring` lacked `READ_FIXED`/`REGISTER_FILES`/`SQPOLL` | **Bounded-QD `io_uring` + `IORING_REGISTER_BUFFERS` + `REGISTER_FILES` + optional `SQPOLL` in both `maya-ds4` & `maya-hy4`** |

---

## 2. Master Ranked Optimization Matrix (All 4 Engines)

| Rank | Optimization & Primary Paper / Repo | License | Strictness | Target Engine(s) | Est. Gain on Rig | Status |
| :---: | --- | :---: | :---: | --- | --- | :---: |
| **P0-1** | **`DS4_ARENA_THP=1` / `DS4_COPY_HUGETLB=1`** (2 MB Hugepages for 192 GB RAM Arena) | Built-in | **100% Lossless** | `maya-ds4` (`Q2_K_XL`, `2.9bpw`) | **+3%–8% decode & PF** (512× TLB reach, faster pin) | **Ready to A/B** |
| **P0-2** | **Extend `DS4_KV_GROW=1` to RAM-Pinned GGUF + `DS4_EXL3_LEND=3`** (Reclaim ~2.2 GB unused 1M KV tail) | Built-in | **100% Lossless** | `maya-ds4` (`Q2_K_XL`, `2.9bpw`) | **+4%–7% decode** (`+180–200` hot VRAM slots) | **Implemented (opt-in)** |
| **P0-3** | **Draft-Only `MoE-Spec` Resident Bias / Budgeting** (`arXiv:2602.16052`) on DSpark (`DS4_DRAFT_PRIOR` / `DS4_DRAFT_RESIDENT_SKIP_W` / `_TOPK`) | Paper / Native | **100% Lossless** *(target exact!)* | `maya-ds4`, `maya-hy4` | **+3%–6% decode** (`-30–50%` drafter CPU misses) | **Implemented (opt-in)** |
| **P1-1** | **`EVICT` (`arXiv:2605.00342`) + `Sequoia` 2-Branch Mini-Tree Verification** | Paper / Apache-2.0 | **100% Lossless** | `maya-ds4`, `maya-hy4`, `strata-nemochonk` | **+8%–15% decode** (path to **28–31+ tok/s!**) | **Planned (Phase 4)** |
| **P1-2** | **`PEARL` + `SpecMoE` (`arXiv:2604.10152`) Async Drafting & Draft-Stage Expert Prefetch** | Paper | **100% Lossless** | `maya-ds4`, `maya-hy4`, `strata-nemochonk` | **+5%–10% decode** (hides `5–8 ms` draft latency) | **Planned (Phase 4)** |
| **P1-3** | **`HybriMoE` (`2504.05897`) / `FineMoE` (`2502.05370`) Score-Based Expert Cache (`DS4_RECENT_SCORE=1`)** | Apache-2.0 / Paper | **100% Lossless** | `maya-ds4`, `maya-hy4`, `strata-nemochonk` | **+3%–8% decode** (replaces pure LRU on `1,280+` slots) | **Implemented (opt-in)** |
| **P1-4** | **`io_uring` + `READ_FIXED` + `REGISTER_FILES` + `SQPOLL` (`DS4_EG_IOURING=1`, `HY4_EG_IOURING_FIXED=1`, `HY4_EG_SQPOLL=1`)** | Linux UAPI | **100% Lossless** | `maya-ds4`, `maya-hy4` | **+20%–50% cold-NVMe Engram PF** (`100K–1M`) | **Implemented (opt-in)** |
| **P2-1** | **`DFloat11` (`NeurIPS 2025`, `LeanModels/DFloat11`) Lossless 30% BF16 Compression** | **Apache-2.0** | **100% Bit-Exact** | `strata-nemochonk` (BF16), `strata-glimmer`, ViT | **+15%–25% decode** (`+43%` more BF16 experts in VRAM) | **Planned** |
| **P2-2** | **Native Blackwell `sm_120` `MXFP4` Tensor Cores (`mma.sync.aligned.kind::mxf4nvf4`)** | CUTLASS BSD-3 | **100% Lossless** | `maya-ds4` (DSpark+MXFP4), `maya-hy4`, `nemochonk` | **+10%–25% on `CUDA1/2`** (2×–4× faster MXFP4 GEMM) | **Planned** |
| **P2-3** | **CUDA 13.2 Conditional Graph Nodes (`IF`/`SWITCH`) + `MAYA_DS4_GRAPHS` Integration** | CUDA 13.2 | **100% Lossless** | `maya-ds4`, `maya-hy4`, `strata-nemochonk` | **+3%–7% decode** (eliminates host launch gaps on `T=1..6`) | **Planned** |
| **P2-4** | **`ik_llama.cpp` `R4` Row-Interleaved Repack & Microsoft `T-MAC` `vpshufb` LUT-GEMM** | **MIT** | **100% Lossless** | `maya-ds4` (`IQ2`/`IQ3`), `strata-nemochonk` (Ternary 422B) | **+10%–25% CPU `T>=2`/PF**; **+10%–20% TernaryNet** | **Planned** |
| **P2-5** | **rANS / `EntroLLM` / `ZipNN` Lossless Entropy Coding for FP8/Q8/EXL3 PCIe Streaming** | **MIT / Apache-2.0** | **100% Bit-Exact** | `maya-ds4`, `maya-hy4`, `strata-nemochonk` | **+10%–20% PCIe-bound PF & peer streaming** | **Planned** |
| **P2-6** | **`Mega-mHC` Register-Resident Sinkhorn-Knopp (`deepseek-ai/TileKernels`, `2512.24880`)** | **MIT** | **100% Lossless** | `maya-ds4` | **+1%–3% decode** (fuses 20-iter Sinkhorn in registers) | **Planned** |
| **P3-1** | **Google DeepMind `TurboQuant` (`2504.19874`) = `PolarQuant` + 1-bit `QJL` 3-Bit KV Cache** | **Apache-2.0 / Paper** | Near-lossless *(unbiased)* | `strata-nemochonk`, `maya-hy4` | **-25% KV VRAM vs WHT-4** (`+600–800` VRAM experts) | **Planned** |
| **P3-2** | **`ShadowKV` (`2410.21465`) + `DiffSpec` (`SC26`) Low-Rank GPU K + CPU V Offload** | **Apache-2.0** | Near-lossless | `strata-glimmer` (`30B`), `NemoChonk-Flash-422B` | **2×–3× multi-slot `128K–1M` throughput** | **Planned** |
| **P3-3** | **`HyperDFlash` / `DFlash` (`2602.06036`) Parallel Block-Diffusion Speculative Tuning** | **MIT** | **100% Lossless** | `strata-nemochonk` (`DFlash2`), future `maya-ds4` | **+10%–20% draft acceptance** (KV feature conditioning) | **Planned** |

---

## 3. Deep Technical & Mathematical Breakdown

### Category A: Immediate Codebase-Native Wins (Tier 0)

#### 1. Hugepages for 192 GB RAM-Pinned Arenas (`DS4_ARENA_THP=1` & `DS4_COPY_HUGETLB=1`)
- Host `/sys/kernel/mm/transparent_hugepage/enabled` is `[madvise]`, and [`src/ds4/ds4_model.cu`](../../src/ds4/ds4_model.cu#L11762-L11766) leaves `DS4_ARENA_THP` OFF by default.
- Broadwell's L2 STLB has `1,536` entries:
  - **4 KB pages**: $1,536 \times 4\text{ KiB} = 6\text{ MiB}$ TLB reach → a single `13.5 MB` `IQ3_XXS` expert exceeds the entire STLB by $2.25\times$ (`~3,400` 4-level page-table walks per expert; `~50M` PTEs during `cudaHostRegister`).
  - **2 MB hugepages (`DS4_ARENA_THP=1`)**: $1,536 \times 2\text{ MiB} = 3\text{ GiB}$ TLB reach (**512× larger**), collapsing page walks to ~7 per expert and cutting `cudaHostRegister` mapping overhead.

#### 2. Extend `DS4_KV_GROW=1` to RAM-Pinned GGUF + `DS4_EXL3_LEND=3`
- Unused tails of the `1M`-context compressed KV arrays (`~2.50 GB` across 4 GPUs) hold `~180–200` extra hot VRAM expert slots (`+10–11%` capacity) at `<100K` context, handing strips back smoothly (`8,192` tokens ahead) before KV rows ever approach them.
- Extended cleanly in [`src/ds4/ds4_model.cu`](../../src/ds4/ds4_model.cu) to support RAM-copied GGUF (`copy_mode`) and `DS4_EXL3_LEND=3` safely: `pve(l)` preserves the virtual slot layout `[0, pv_n)` (un-lent VRAM) + `[n_slots, n_slots + kg_slots)` (KV-grow in `ckv` tails) while keeping `[pv_n, n_slots)` (lent `Dev::tail`) streamed from RAM, `kg_fit()` flushes synchronously even while `lent == true`, `kg_idle_step()` checks GGUF RAM residency (`l.ram[e] >= 0`), `land_dst()` guards `!kg_closing(l, i)`, and `kg_verify()` validates GGUF blobs byte-for-byte via `read_mx_file()`.

#### 3. Draft-Only `MoE-Spec` Resident Bias & Expert Budgeting (`arXiv:2602.16052`)
- In speculative decoding, target verification (`verify()`) mathematically guarantees the **exact target distribution** regardless of how the drafter routes!
- Added three **100% lossless** draft-only env flags in [`src/ds4/ds4_model.cu`](../../src/ds4/ds4_model.cu) & [`src/ds4/ds4_kernels.cu`](../../src/ds4/ds4_kernels.cu) applied **exclusively to `l.mtp` (DSpark) blocks** (trunk layers remain 100% bit-exact untouched):
  - `DS4_DRAFT_PRIOR=<f>`: adds `+f` selection bonus to VRAM-resident experts inside DSpark blocks only (e.g., `0.5–2.0` soft resident bias, or `100.0` for 100% GPU-resident zero-CPU-lane DSpark!).
  - `DS4_DRAFT_RESIDENT_SKIP_W=<f>` & `DS4_DRAFT_RESIDENT_TOPK=<k>`: drops low-weight non-top experts strictly inside DSpark blocks (`route_keep`), keeping top-1 always intact and renormalizing kept weights.

---

### Category B: Speculative Decoding Math — Breaking `30 tok/s` Strictly Losslessly

Phase 3 benchmarks on `UD-Q2_K_XL` proved `T=1` takes `54.6 ms` (`18.3 tok/s`), `T=2` takes `67.8 ms` (`29.5 tok/s`), `T=3` takes `84.3 ms` (`35.6 tok/s`), and `T=6` takes `126.5–149.0 ms` (**`40.3–47.4 tok/s`**). Linear draft chains abort on the first mismatch; upgrading to a 2-branch mini-tree directly targets this bottleneck.

#### 4. `EVICT` (`arXiv:2605.00342`) + `Sequoia` + `AcceptMoE` (`arXiv:2608.02989`)
- A **2-branch mini-tree** of size `T = 6` (`root → [child A (depth 3), child B (depth 2)]`) when pos-1 probabilities are split ($p_1 = 0.55, p_2 = 0.30$) costs the **same `T = 6` token budget (`~140 ms`)** while raising pos-1 hit probability from $55\% \to 85\%$ and expected committed tokens from $2.35 \to 3.0+$ (**100% strictly lossless** via a compact 6×6 bitmask tree attention mask).
- `EVICT` selects the exact tree prefix $S^*$ maximizing committed tokens per millisecond using the measured `DS4_DRAFT_COST` table $C(T)$:
  $$S^* = \arg\max_{S \subseteq \mathcal{T}} \frac{1 + \sum_{i \in S} q_i}{C(|S|+1) + t_{\text{draft}}}$$

#### 5. Asynchronous Speculative Pipelining (`PEARL` + `SpecMoE` `arXiv:2604.10152`)
- While `CUDA3` runs DSpark (`5–8 ms`), `CUDA0/1/2` are idle. Publishing `draft[0..k]` early to `CUDA0` lets `CUDA0` run layer 0's router (`<20 µs`) and pre-stream missed experts into `x3s` prefetch slots during DSpark completion.

---

### Category C: Hybrid CPU+GPU MoE Caching & Scheduling

#### 6. `HybriMoE` (`arXiv:2504.05897`, Apache-2.0) & `FineMoE` (`arXiv:2502.05370`) — `DS4_RECENT_SCORE`
- Pure LRU (`rc_stamp`) suffers from scan pollution where 1-hit cold experts evict hot multi-turn experts from `DS4_RECENT=32` + `DS4_KV_GROW` slots.
- Opt-in **`DS4_RECENT_SCORE=1`** (`=2` stricter admission) maintains an exponentially-decayed (`γ = 0.985/tick`) routing-weight × frequency score `rc_score[nl][n_exp]` (`61 KB` RAM, seeded from `expert-profile.bin`):
  $$S_{l,e}(t) = 0.985 \cdot S_{l,e}(t-1) + \sum_{\text{picks}(l,e)} \left(1 + \frac{w_{l,e}}{\sum w}\right)$$
  and evaluates resident slots by recency-aged value $V(i) = S_{l,\text{exp}[i]} / (1 + 0.02 \cdot \Delta\text{tick})$, evicting the minimum-$V(i)$ slot and admitting candidate `e` only when $S_{l,e} \ge \alpha \cdot V(\text{victim})$ (configurable via `DS4_RECENT_SCORE_ADMIT`, default `0.85` for `=1`, `1.00` for `=2`). **100% strictly lossless.**

---

### Category D: Lossless Compression, Quantization & Hardware-Specific Kernels

- **`DFloat11` (`NeurIPS 2025`, Apache-2.0)**: Huffman-codes skewed 8-bit BF16 exponents (`~2.6` bits Shannon entropy) to `~11` bits/weight (**30% smaller, 100% bit-exact**) with SRAM hierarchical LUT GPU decompression — ideal for `NemoChonk-Nano-95B Full Native BF16` (`+43%` more VRAM experts).
- **Native Blackwell `sm_120` `MXFP4` Tensor Cores**: `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0` within `99 KiB` shared memory on `2× RTX 5060` (`CUDA1/2`, CUDA 13.2 `compute_120f`).
- **`ik_llama.cpp` (`MIT`) `R4` Row-Interleaved Repacking & Microsoft `T-MAC` (`MIT`) `vpshufb` LUT-GEMM**: Sequential 256-bit AVX-2 loads for 4 interleaved `IQ3`/`IQ2` rows on CPU `T>=2`/PF, and activation-LUT `vpshufb` GEMM for `TernaryNet T-NemoChonk-422B`.
- **CUDA 13.2 Conditional Graph Nodes (`IF`/`SWITCH`) & `Mega-mHC` (`deepseek-ai/TileKernels`, MIT, `2512.24880`)**: Device-evaluated `cpu_any`/`x3s` branches and register-resident 20-iter Sinkhorn-Knopp fusion.

---

### Category E: Storage (`io_uring`) & Ultra-Long-Context (`1M`) KV-Cache Math

- **Zero-Syscall `io_uring` (`READ_FIXED` + `REGISTER_FILES` + optional `SQPOLL`)**:
  - Upgraded [`src/hy4/hy4_engram_io.hpp`](../../src/hy4/hy4_engram_io.hpp) with opt-in `HY4_EG_IOURING_FIXED=1` (`IORING_REGISTER_BUFFERS` + `IORING_OP_READ_FIXED` + `IORING_REGISTER_FILES` + `IOSQE_FIXED_FILE`) and `HY4_EG_SQPOLL=1` (`IORING_SETUP_SQPOLL`, graceful fallback on `EPERM`).
  - Added opt-in bounded-QD `io_uring` (`DS4_EG_IOURING=1`, `DS4_EG_IOURING_QD`, `DS4_EG_IOURING_SQPOLL=1`) to [`src/ds4/ds4_engram_io.hpp`](../../src/ds4/ds4_engram_io.hpp) so each worker submits up to QD Engram reads concurrently per syscall instead of serial `pread()` loops, with `READ_FIXED` + `REGISTER_FILES` and seamless `pread()` fallback.
- **`TurboQuant` (`arXiv:2504.19874`, ICLR 2026) = `PolarQuant` + 1-bit `QJL` 3-Bit Unbiased KV Cache**: Cuts KV VRAM another `-25%` below `HorizonKV WHT-4` (`3.09 → ~2.2 GiB` on `NemoChonk-Nano-95B 1M`).
- **`ShadowKV` (`arXiv:2410.21465`, Apache-2.0)**: Low-rank GPU K + CPU-offloaded sparse V reconstruction for high-concurrency `128K–1M` serving.

---

## 4. Verified Open-Source Reference Repositories & License Audit

All 14 repositories and 12 arXiv PDFs were downloaded offline and each repo's `LICENSE` file was verified directly on disk:

| Repository | Verified On-Disk License | Code-Port Policy | What to Study / Port | Target Engine(s) |
| --- | :---: | :---: | --- | --- |
| [`LeanModels/DFloat11`](https://github.com/LeanModels/DFloat11) | **Apache-2.0** | Permissive (OK with notice) | SRAM hierarchical LUT GPU Huffman decompressor (30% lossless BF16 shrink) | `strata-nemochonk` (BF16), `strata-glimmer` |
| [`microsoft/T-MAC`](https://github.com/microsoft/T-MAC) | **MIT** | Permissive (OK with notice) | AVX-2 `vpshufb` activation-LUT GEMM microkernels (1/1.58/2-bit) | `strata-nemochonk` (Ternary 422B), `maya-ds4` (`IQ2`) |
| [`ikawrakow/ik_llama.cpp`](https://github.com/ikawrakow/ik_llama.cpp) | **MIT** | Permissive (OK with notice) | `R4` row-interleaved CPU repacking (`-rtr`), IQK AVX-2 dot kernels | `maya-ds4` (`IQ2`/`IQ3`), `strata-glimmer` |
| [`deepseek-ai/FlashMLA`](https://github.com/deepseek-ai/FlashMLA) | **MIT** | Permissive (OK with notice) | Sparse DSA / Lightning Indexer CUDA kernels, Split-KV + FP8/FP4 KV layouts | `maya-ds4`, `strata-nemochonk` |
| [`deepseek-ai/TileKernels`](https://github.com/deepseek-ai/TileKernels) | **MIT** | Permissive (OK with notice) | Fused `Mega-mHC` Sinkhorn-Knopp + post/pre/RMSNorm kernels | `maya-ds4` |
| [`kvcache-ai/ktransformers`](https://github.com/kvcache-ai/ktransformers) | **Apache-2.0** | Permissive (OK with notice) | `kt-kernels` AVX-2 fused MoE operator scheduling, NUMA work-stealing | `maya-ds4`, `maya-hy4`, `strata-nemochonk` |
| [`zipnn/zipnn`](https://github.com/zipnn/zipnn) | **MIT** | Permissive (OK with notice) | Multi-core CPU byte-plane lossless decompression for FP8/BF16 | `maya-ds4`, `maya-hy4`, `strata-nemochonk` |
| [`ByteDance-Seed/ShadowKV`](https://github.com/ByteDance-Seed/ShadowKV) | **Apache-2.0** | Permissive (OK with notice) | Low-rank GPU K + CPU V sparse reconstruction CUDA kernels | `strata-glimmer`, `NemoChonk-Flash-422B` |
| [`amirzandieh/QJL`](https://github.com/amirzandieh/QJL) | **Apache-2.0** | Permissive (OK with notice) | Unbiased 1-bit JL residual KV quantization CUDA kernels (`TurboQuant`) | `strata-nemochonk`, `maya-hy4` |
| [`z-lab/dflash`](https://github.com/z-lab/dflash) | **MIT** | Permissive (OK with notice) | Block-diffusion KV-conditioned speculative drafting (`DFlash`) | `strata-nemochonk` (`DFlash2`), `maya-ds4` |
| [`PKU-SEC-Lab/HybriMoE`](https://github.com/PKU-SEC-Lab/HybriMoE) | **Apache-2.0** | Permissive (OK with notice) | Score-based MoE cache + impact-driven inter-layer prefetching | `maya-ds4`, `maya-hy4`, `strata-nemochonk` |
| [`NVIDIA/cutlass`](https://github.com/NVIDIA/cutlass) | **BSD-3-Clause** | Permissive (OK with notice) | Blackwell `sm_120` `mxf4nvf4` TMA + `mma.sync` block-scaled FP4 templates | `maya-ds4`, `maya-hy4`, `strata-nemochonk` |
| [`ericshwu/PolarQuant`](https://github.com/ericshwu/PolarQuant) | **No LICENSE file** | **Paper math only — do NOT copy code** | Reference `arXiv:2502.02617` mathematical formulation only | `strata-nemochonk`, `maya-hy4` |
| [`Cornell-RelaxML/qtip`](https://github.com/Cornell-RelaxML/qtip) | **GPL-3.0** | **Paper math only — do NOT copy code** | Incompatible with MIT; reference trellis math paper only | `maya-ds4` (EXL3) |

### Core arXiv Papers Referenced
- `2605.00342` (**EVICT** — lossless MoE adaptive tree verification)
- `2608.02989` (**AcceptMoE** — commitment-weighted self-sizing verifier)
- `2602.16052` (**MoE-Spec** — expert budgeting for draft/spec decode)
- `2604.10152` (**SpecMoE** — drafting-stage expert prefetch for CPU-offloaded MoE)
- `2504.05897` (**HybriMoE** — score-based caching + impact-driven prefetch)
- `2502.05370` (**FineMoE** — +39% MoE cache hit rate)
- `2504.19874` (**TurboQuant** — PolarQuant + QJL 3-bit unbiased KV)
- `2502.02617` (**PolarQuant**) & `2406.03482` (**QJL**)
- `2410.21465` (**ShadowKV**)
- `2512.24880` (**mHC** — Manifold-Constrained Hyper-Connections / Sinkhorn)
- `2602.06036` (**DFlash** — Block Diffusion Speculative Decoding)

---

**Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607)) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya**
