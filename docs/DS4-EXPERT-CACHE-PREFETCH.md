# DeepSeek-V4.1-Flash (`maya-ds4`) Multi-GPU Expert Cache, PCIe/NUMA Bandwidth & Back-to-Back Pipelining Research

> Benchmarks & optimization by Gopi (`@gopinath87607`) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya

> [!NOTE]
> All live measurements below were collected **read-only** from the active 1M-context RAM-pinned server (`maya-ds4-1214-1m-rampin.json` / [maya-ds4-1214-1m-rampin.log](../maya-ds4-1214-1m-rampin.log)) running on commit `174132b2d` (post-EXL3 AVX2/CUDA kernel optimization), alongside a full source-code audit of `src/ds4/`. No running processes or repository files were disturbed.

---

## 1. Executive Summary

| Question | Current Reality in `maya-ds4` (Live 1M RAM-Pinned Run) |
|---|---|
| **How much of the model fits in VRAM?** | **1,699 / 15,360** trunk expert slots (**11.06%**) across 4 GPUs (`539` static, `1,120` dynamic `recent`, `40` `spare`) plus **96 / 384** DSpark drafter slots (`25.0%`) on GPU0. The remaining **15,112** experts (**196.1 GB**) are pinned in dual-socket host RAM (`--mmap-experts off`). |
| **What hit rate does 11% VRAM achieve?** | **67.3% cold → 71.8% warm** over a live 10,058-token reasoning session (**20.19 tok/s**, **28.2%** CPU-lane share, DSpark **84.0%** draft acceptance). Of the ~28% misses, `DS4_EXL3_STREAM=2` offloads **11–15%** to owner + peer GPUs while 28 physical CPU cores execute **85–89%**. |
| **How do experts get replaced across GPUs?** | **Two independent tiers per layer**: (1) **Fast `recent` tier** (`28` slots/layer = 66% of trunk cache): 2-hit admission filter (`WIN=8`, `NEED=2`), max `2` fills/layer/window, exact LRU eviction, zero D2H writeback. (2) **Slow `static` tier**: Aged-LFU (`×0.9` decay / 256 tok), hysteresis `heat_in > 1.25 × heat_out + 1.0`, double-buffered via 1 `spare` slot/layer with D2H readback. Both copy asynchronously during each GPU's off-turn idle gap (`copy_open`). |
| **What is each GPU's real PCIe bandwidth?** | Asymmetric topology: **GPU0 & GPU3** (RTX 3060 12 GB) are **PCIe Gen3 x16** (`9.9–10.8 GB/s` prefill DMA), whereas **GPU1 & GPU2** (RTX 5060 8 GB) are wired **PCIe Gen3 x8** (`6.9 GB/s` prefill DMA). During decode, `DS4_EXL3_STREAM_CE=0` (SM `uint4` pull) achieves only **3.86–5.48 GB/s** (owner) and **2.96–4.19 GB/s** (peer effective) — **less than half** of hardware DMA speed. |
| **Are experts kept ready back-to-back?** | **Prefill: YES** — 24–28 slot circular VRAM ring per GPU (`DS4_RING_MB=320,384,384,320`), hardware Copy Engine DMA (`DS4_FLOW_COPY_DMA=1`), and speculative next-layer pre-streaming before routing (`MAYA_DS4_SPEC_HEAD=1`). **Decode: NO** — experts are pulled only *after* each layer's router finishes; next-layer router lookahead (`DS4_AHEAD` / `DS4_ROUTE_FUSE=2`) exists in code but is **100% disabled in RAM-pinned mode** (`ahead_layer()` checks `file_read()`). |

---

## 2. Physical Hardware, PCIe Link Widths & NUMA Topology

Your host is a **dual-socket Intel Xeon E5-2680 v4** (28 physical cores / 56 threads total; Node 0: CPUs `0–13, 28–41`, `128.6 GB` RAM; Node 1: CPUs `14–27, 42–55`, `124.9 GB` RAM; QPI NUMA distance `10` local vs `21` remote) hosting four consumer GPUs split cleanly 2-per-socket:

```mermaid
flowchart LR
    subgraph N0["NUMA Node 0 — Socket 0 (14 cores, 128.6 GB RAM)"]
        RAM0["Node 0 Host RAM (Pinned Experts: ~50% of layers)"]
        G0["CUDA0: RTX 3060 12GB (02:00.0) — PCIe Gen3 x16"]
        G1["CUDA1: RTX 5060 8GB (03:00.0) — PCIe Gen3 x8"]
        RAM0 <-->|"Gen3 x16: 10.8 GB/s DMA / 4.8 GB/s SM"| G0
        RAM0 <-->|"Gen3 x8: 6.9 GB/s DMA / 4.0 GB/s SM"| G1
        G0 <-.->|"PHB (Same Root Complex)"| G1
    end

    subgraph N1["NUMA Node 1 — Socket 1 (14 cores, 124.9 GB RAM)"]
        RAM1["Node 1 Host RAM (Pinned Experts: ~50% of layers)"]
        G2["CUDA2: RTX 5060 8GB (83:00.0) — PCIe Gen3 x8"]
        G3["CUDA3: RTX 3060 12GB (84:00.0) — PCIe Gen3 x16"]
        RAM1 <-->|"Gen3 x8: 6.9 GB/s DMA / 3.9 GB/s SM"| G2
        RAM1 <-->|"Gen3 x16: 9.9 GB/s DMA / 5.3 GB/s SM"| G3
        G2 <-.->|"PHB (Same Root Complex)"| G3
    end

    RAM0 <==>|"Intel QPI Interconnect (NUMA dist 21 — ~50% of current layer reads cross here!)"| RAM1
```

### Measured Per-GPU PCIe Bandwidth (Theoretical vs Prefill DMA vs Live Decode SM-Pull)

Numbers taken directly from `nvidia-smi`, `nvidia-smi topo -m`, and [maya-ds4-1214-1m-rampin.log](../maya-ds4-1214-1m-rampin.log#L28-L35) / [L1263-L1387](../maya-ds4-1214-1m-rampin.log#L1263-L1387):

| GPU | Model & VRAM | PCIe Link (Current / Max) | NUMA Node | Theoretical Payload | Prefill Hardware DMA (`CE`) | Decode Owner SM-Pull (`CE=0`) | Decode Peer SM-Pull (`eff` / `sm` raw) | Decode SM Efficiency vs Prefill DMA |
|---|---|---|---|---|---|---|---|---|
| **CUDA0** | RTX 3060 12 GB (`sm_86`) | **Gen3 x16** (`x16/x16`) | Node 0 | ~12.5 GB/s | **10.8 GB/s** (`1.00–1.25 ms`) | **4.76–4.99 GB/s** (`2.90–3.17 ms`) | **4.03–4.19 GB/s** (`sm=5.16–5.36`) | **44–46%** |
| **CUDA1** | RTX 5060 8 GB (`sm_120`) | **Gen3 x8** (`x8/x16` slot) | Node 0 | ~6.5–7.0 GB/s | **6.9 GB/s** (`1.90 ms`) | **4.03–4.13 GB/s** (`3.31–3.40 ms`) | **3.33–3.49 GB/s** (`sm=3.92–4.18`) | **58–60%** |
| **CUDA2** | RTX 5060 8 GB (`sm_120`) | **Gen3 x8** (`x8/x16` slot) | Node 1 | ~6.5–7.0 GB/s | **6.9 GB/s** (`1.95 ms`) | **3.86–3.93 GB/s** (`3.58–3.66 ms`) | **2.96–3.20 GB/s** (`sm=3.82–4.02`) | **56–57%** |
| **CUDA3** | RTX 3060 12 GB (`sm_86`) | **Gen3 x16** (`x16/x16`) | Node 1 | ~12.5 GB/s | **9.9 GB/s** (`1.10–1.35 ms`) | **5.20–5.48 GB/s** (`2.68–3.01 ms`) | **3.39–3.59 GB/s** (`sm=5.20–5.53`) | **53–55%** |

> [!IMPORTANT]
> Two hardware facts jump out immediately:
> 1. **Both RTX 5060s (`CUDA1` and `CUDA2`) are electrically wired PCIe Gen3 x8** (motherboard slot bifurcation), capping their wire speed at `~6.9 GB/s` while the two RTX 3060s (`CUDA0` and `CUDA3`) run full Gen3 x16 at `~10–11 GB/s`.
> 2. **Decode SM-pull (`DS4_EXL3_STREAM_CE=0`) hits only ~44–60% of each GPU's real DMA bandwidth.** On `CUDA0` and `CUDA3`, SM `uint4` mapped-memory loads cap out at `4.8–5.5 GB/s` (because SM PCIe read requests lack the deep DMA queue of the hardware Copy Engine), making every streamed expert take `~2.7–3.7 ms` instead of `~1.2–1.9 ms`.

---

## 3. Multi-GPU Expert Cache Layout & Live Hit Rates

### Cyclic PP=4 Placement (`DS4_SPLIT=5,5,5,6,5@0,3@1,3@2,8@3`, `DS4_SPLIT_CYCLIC=1`)

The 40-layer DeepSeek-V4.1-Flash trunk has **384 routed experts/layer** (`15,360` total: 8 layers at `K=2.5` = `11.12 MB`/expert, 32 layers at `K=3.0` = `13.32 MB`/expert) plus **3 DSpark drafter layers** on CUDA0 (`128` experts/layer at `K=4.0` = `17.75 MB`/expert). Per-layer slot counts are allocated by `ds4_place::shares()` in [ds4_place.hpp](../src/ds4/ds4_place.hpp) using `data/expert-profile-1214-2.9bpw-workload.bin` + `DS4_RECENT=28` + `DS4_RECENT_FIT=2`:

| GPU | Assigned Layers (Pass 1 + Pass 2) | Total Experts Owned | Static Slots (Profile-Hot) | Dynamic `recent` Slots (`DS4_RECENT=28`) | `spare` Swap Slots | Total VRAM Slots (% Resident) | Prefill Lend (`DS4_EXL3_LEND=1`) |
|---|---|---:|---:|---:|---:|---:|---|
| **CUDA0** (Trunk) | `0–4`, `21–25` (10 layers) | 3,840 | 187 | 280 | 10 | **477** (`12.42%`, avg 47.7/L) | up to `16`/L (`1.95 GB`) |
| **CUDA0** (DSpark) | `40–42` (3 drafter layers) | 384 | 93 | 0 | 3 | **96** (`25.00%`, 32/L) | — |
| **CUDA1** | `5–9`, `26–28` (8 layers) | 3,072 | 93 | 224 | 8 | **325** (`10.58%`, avg 40.6/L) | up to `17`/L (`1.81 GB`) |
| **CUDA2** | `10–14`, `29–31` (8 layers) | 3,072 | 73 | 224 | 8 | **305** (`9.93%`, avg 38.1/L) | up to `18`/L (`1.92 GB`) |
| **CUDA3** | `15–20`, `32–39` + LM head (14 layers) | 5,376 | 186 | 392 | 14 | **592** (`11.01%`, avg 42.3/L) | up to `11`/L (`1.98 GB`) |
| **Total Trunk** | **40 trunk layers** | **15,360** | **539** (`3.51%`) | **1,120** (`7.29%`) | **40** (`0.26%`) | **1,699 (`11.06%`)** | `7.66 GB` peak borrow |
| **Grand Total** | **43 layers** | **15,744** | **632** (`4.01%`) | **1,120** (`7.11%`) | **43** (`0.27%`) | **1,795 (`11.40%`)** | — |

Key layout observations from [maya-ds4-1214-1m-rampin.log](../maya-ds4-1214-1m-rampin.log#L38-L98):
- **Dynamic slots dominate the trunk cache**: With `DS4_RECENT_FIT=2`, **65.9% of all trunk VRAM slots** (`1,120 / 1,699`) are dynamic `recent` LRU slots rather than static slots. Early/concentrated layers get slightly more statics (e.g., Layer 19 & 22 have `28` statics + `28` recent + `1` spare = `57` slots), while flatter layers like Layer 31–32 get as few as `4–5` statics + `28` recent + `1` spare = `33–34` slots.
- **Lending (`DS4_EXL3_LEND=1`)**: During prefill chunks (up to 8,384 tokens), the engine drains active cache copies (`rc_drain(true)` + `cache_drain()`), temporarily borrows `11–18` tail `recent` slots per layer (`1.81–1.98 GB/GPU`) for prompt activation/ring scratch, and restores them at `borrow_end`.

### Live Hit-Rate & Miss-Offload Telemetry

From the completed live session in [maya-ds4-1214-1m-rampin.log](../maya-ds4-1214-1m-rampin.log#L172-L198) and [L1263-L1432](../maya-ds4-1214-1m-rampin.log#L1263-L1432):
- **Cold prompt #1 (128 tok)**: **67.3% hit** (`15.77 tok/s`), after 72 prompt-warm experts settled in `301 ms` (`DS4_SETTLE_MS=300`, [L172](../maya-ds4-1214-1m-rampin.log#L172)).
- **Warm prompt #2 (128 tok)**: **68.9% hit** (`17.72 tok/s`).
- **Long steady-state reasoning run (10,058 tok)**: **71.8% hit** (**20.19 tok/s**, CPU lane `28.2%` of total expert picks; DSpark drafter experts `83.6%` VRAM hit — `24,002 / 146,070` on CPU).
- **Miss split inside `DS4_EXL3_STREAM=2`** ([L1379-L1387](../maya-ds4-1214-1m-rampin.log#L1379-L1387)): Over a 60-second steady window (`15,766` layer requests, `106,145` missed expert evaluations):
  - **85%** (`~90,605` experts) executed on the **28-core AVX2 CPU lane** at **`0.386–0.387 ms/unit`** (`2.297 ms/call` average).
  - **7.0%** (`7,455` experts) streamed to the **owning GPU** (`CUDA3` handled 48% of owner jobs because it owns 14 layers + Gen3 x16).
  - **7.6%** (`8,085` experts) offloaded to **idle peer GPUs** (`CUDA0`: 3,731; `CUDA1`: 2,041; `CUDA3`: 1,455; `CUDA2`: 858), with tiny synchronization wait (`0.037–0.081 ms/job`).

---

## 4. Two-Tier Expert Replacement Mechanics

Every decode window calls `cache_tick()` in [ds4_model.cu](../src/ds4/ds4_model.cu#L16514-L16683), driving two distinct replacement engines asynchronously on background threads (`rc_loop` and `cache_loop`) synced to each GPU's idle phase via `copy_open()` / `copy_after_idle()` ([L2535-L2545](../src/ds4/ds4_model.cu#L2535-L2545)):

```mermaid
flowchart TD
    Pick["Decode Router Picks Top-K Experts"] --> HitCheck{"In vram_tab?"}
    HitCheck -->|"YES (~70-74%)"| Stamp["Update rc_stamp[slot] = now (if recent) + l.heat[e] += 1.0"]
    HitCheck -->|"NO (~26-30%)"| Miss["Record in l.cpu_hits + l.heat[e] += 1.0"]
    Miss --> Dispatch{"x3s_take() Makespan Split"}
    Dispatch -->|"85-89% of misses"| CPU["28-Core AVX2 CPU Lane (0.386 ms/unit)"]
    Dispatch -->|"~7% of misses"| OwnerGPU["Owner GPU SM-Pull (2.7-3.7 ms)"]
    Dispatch -->|"~8% of misses"| PeerGPU["Idle Peer GPUs SM-Pull (3.1-4.4 ms)"]

    Miss --> T1["Tier 1: rc_tick() — Fast Recency Cache (28 slots/L)"]
    Miss --> T2["Tier 2: swap_tick() — Slow Aged-LFU Static Cache"]

    T1 --> Filter1{"Seen >= 2x in last 8 windows? (max 2 fills/L/win)"}
    Filter1 -->|"Yes"| Evict1["Pick empty or LRU recent slot -> UNMAP IMMEDIATELY (1-win dark slot!)"]
    Evict1 --> Copy1["rc_loop: wait copy_open() -> H2D DMA (no D2H needed) -> map next tick"]

    T2 --> Filter2{"heat[best] > 1.25 * heat[cold_static] + 1.0? (decay x0.9 / 256 tok)"}
    Filter2 -->|"Yes (1/L in flight)"| Copy2["cache_loop: wait copy_open() -> H2D into spare_vram + D2H cold_static into spare_host"]
    Copy2 --> Flip2["cache_switch() + tick_flush(): atomic vram_tab flip (zero dark-slot gap)"]
```

### Tier 1 vs Tier 2 Side-by-Side Comparison

| Property | Tier 1: Dynamic `recent` Cache (`rc_tick` / `rc_loop`) | Tier 2: Static Aged-LFU Swapper (`swap_tick` / `cache_loop`) |
|---|---|---|
| **Code Locations** | [rc_tick L16186-L16274](../src/ds4/ds4_model.cu#L16186-L16274), [rc_loop L15442-L15518](../src/ds4/ds4_model.cu#L15442-L15518) | [swap_tick/cache_queue L16520-L16683](../src/ds4/ds4_model.cu#L16520-L16683), [cache_loop L15274-L15429](../src/ds4/ds4_model.cu#L15274-L15429) |
| **Capacity** | **1,120 slots** (`28`/trunk layer; `0` on DSpark) | **539 trunk + 93 DSpark static slots** + `1` `spare`/layer |
| **Admission Policy** | Sliding miss history `rc_hist` of `DS4_RECENT_WIN=8` windows; requires `>= DS4_RECENT_NEED=2` hits (prevents one-hit thrash; `NEED=1` crashed hit rate `71.6% → 53.0%` in [DS4-SPEED-OPT.md](../docs/DS4-SPEED-OPT.md#L62)). | `l.heat[e] += 1.0f` per pick; global `×0.9` decay every 256 tokens. Swaps hottest miss vs coldest static slot only if `heat[best] > heat[cold] * 1.25 + 1.0`. |
| **Rate Limit** | Up to `DS4_RECENT_FILLS=2` new fills per layer per window | `1` swap in flight per layer (`DS4_CACHE_INFLIGHT`) |
| **Eviction Policy** | Empty slot first, else **exact LRU** by `rc_stamp` (updated on every VRAM hit in [serve_lane L20009](../src/ds4/ds4_model.cu#L20009)) | Coldest static slot (`min heat`) |
| **PCIe Traffic / Swap** | **13.32 MB H2D only** (host RAM permanently retains all non-static experts — zero D2H writeback!) | **26.64 MB total** (13.32 MB H2D into `spare_vram` + **13.32 MB D2H** of evicted static into `spare_host`, because static experts have no host copy at load) |
| **Publication / Visibility** | **1-window dark slot**: old expert unmapped at [L16261-L16266](../src/ds4/ds4_model.cu#L16261-L16266) *before* H2D copy starts; new expert mapped only on next tick after `rc_ev` completes. | **Zero dark slot**: double-buffered via `spare_vram`/`spare_host`, published atomically in one batched `tick_flush` GPU launch ([L16276-L16330](../src/ds4/ds4_model.cu#L16276-L16330)). |

---

## 5. Back-to-Back Expert Readiness: Prefill vs Decode

Your core architectural question — *"will they keep ready the experts back to back?"* — has two **completely opposite** answers depending on whether the engine is in **prefill** or **decode**:

### A. Prefill Path — YES, True Back-to-Back Pipelining

In prefill (`DS4_YOCO_FLOW=1`, `DS4_RING_MB=320,384,384,320`, `DS4_FLOW_COPY_DMA=1`, `MAYA_DS4_SPEC_HEAD=1`), each GPU allocates a **24-slot** (GPU0/3) or **28-slot** (GPU1/2) circular VRAM ring:
1. **Speculative Pre-Streaming (`MAYA_DS4_SPEC_HEAD=1`, [ds4_model.cu:25903-25920](../src/ds4/ds4_model.cu#L25903-L25920))**: Before layer `l`'s router even finishes, the copy stream speculatively starts hardware DMA for the first `24–28` host experts of layer `l`, keeping the PCIe link saturated across attention and norm!
2. **Continuous Ring Streaming (`YOCO` flow)**: Once routing completes, the Copy Engine streams remaining picked host experts back-to-back into ring slots ahead of `tc::gate_up_kernel` / `tc::gemm_kernel` (while `DS4_PREFILL_CPU=1` siphons cheap single-row experts onto the 28-core CPU lane). Result: near wire-speed PCIe (`6.9–10.8 GB/s`) and **630–1,730 tok/s** prompt ingestion.

### B. Decode Path — NO Per-Layer Back-to-Back Readiness

In decode (`T=1..6` DSpark verification windows), layers run strictly sequentially (`0 → 39`), and **no expert for layer `l+1` is ever fetched into VRAM while layer `l` executes**:

```mermaid
sequenceDiagram
    participant GPU as Owner GPU (Compute Stream s)
    participant CE as Owner PCIe / Copy Engine
    participant Peer as Idle Peer GPUs (pst)
    participant CPU as 28-Core AVX2 CPU Lane

    Note over GPU,CPU: Layer l (Decode Window T=1..6) — Current Behavior
    GPU->>GPU: Attention + DS4_ROUTE_FUSE=2 (computes layer l picks + layer l+1 guesses!)
    GPU->>CPU: Wake serve_lane (layer l misses)
    Note over GPU,CE: ahead_layer() returns nullptr in RAM-pin mode -> Layer l+1 guesses DISCARDED!
    par Miss Execution (started ONLY after layer l router finishes)
        CPU->>CPU: 85% of misses (~1.8-2.3 ms)
        Peer->>Peer: SM-pull 0-1 exp + compute + push (~3.1-4.4 ms)
        GPU->>GPU: x3s::fetch_win SM-pull 1-2 exp (~2.7-3.7 ms) — BLOCKS stream s!
    end
    Note over GPU: Resident VRAM experts (72% hits) STALLED until fetch_win finishes!
    GPU->>GPU: moe_win_group + win_experts (resident + owner-streamed) + wait CPU/Peers
    Note over CE: Hardware Copy Engine sat IDLE during all of Layer l!
    GPU->>GPU: Layer l+1 starts cold -> waits for Layer l+1 router -> repeats stall
```

Between windows, `rc_loop` and `cache_loop` *do* hide **cache-replacement** copies during each GPU's off-turn gap (`copy_open`), keeping the steady-state hot working set warm across tokens — **not** per-layer ahead-of-time streaming of cold misses.

---

## 6. Seven Concrete Architectural Findings & Research Opportunities

Auditing the live telemetry alongside `src/ds4/` uncovered **seven specific, testable bottlenecks** — ranked below from lowest-risk/highest-leverage to deepest architectural research (explicitly avoiding the dead-ends already ruled out in [DS4-SPEED-OPT.md](../docs/DS4-SPEED-OPT.md), such as `NEED=1`, `DRAFT_VRAM>32`, shrinking reserve/slabs, or moving DSpark to CPU):

### 1. NUMA-Blind Layer Pinning Wastes ~50% of Owner PCIe Traffic Across QPI (High Impact, Low Risk)
- **Where**: [ds4_model.cu:10905-10924](../src/ds4/ds4_model.cu#L10905-L10924) (`DS4_PACKED_INTERLEAVE=2`).
- **What happens today**: Whole layers are round-robin balanced across NUMA Node 0 and Node 1 solely by `bal_bytes[k]`, completely ignoring which NUMA socket `l.dev` sits on!
- **Why this matters on your rig**:
  - **Node 0 GPUs (`CUDA0 + CUDA1`)** own `18` trunk layers + `3` DSpark layers ≈ **`~92 GB`** of host experts → fits **100% inside Node 0's `128.6 GB` RAM**!
  - **Node 1 GPUs (`CUDA2 + CUDA3`)** own `22` trunk layers ≈ **`~104 GB`** of host experts → fits **100% inside Node 1's `124.9 GB` RAM**!
- **Research idea (`DS4_PACKED_INTERLEAVE=3` — GPU-NUMA-local layer binding)**: Bind every layer's pinned host experts to `dev_numa(l.dev)` (with overflow fallback only if a node fills). This keeps the CPU lane's memory distribution nearly identical (`~47% / 53%` across sockets) while cutting **cross-QPI PCIe hops from ~50% to 0%** on every prefill DMA, owner decode pull, recent fill, and static swap!

### 2. Owner `x3s::fetch_win` Stalls All Resident VRAM Experts Behind PCIe SM-Pull (High Impact, Medium Risk)
- **Where**: [ds4_model.cu:30872-30893](../src/ds4/ds4_model.cu#L30872-L30893).
- **What happens today**: When the owning GPU streams 1–2 missed experts (`x3s_owner_max=2`), `x3s::fetch_win()` executes on the **main compute stream `s`** *before* `gf::moe_win_group` and `x3::win_experts`. All ~72% resident VRAM hits on that layer sit idle for **`2.7–3.7 ms`** waiting for the PCIe SM-pull to finish!
- **Why this explains `DS4_EXL3_STREAM=2` overhead**: Look at [DS4-SPEED-OPT.md](../docs/DS4-SPEED-OPT.md#L133-L135) — earlier testing noticed RAM-pin streaming overhead ate into its hit-rate gain, and `DS4_EXL3_STREAM_OWNER_OVH_MS=0.0` tells `x3s_take` that owner streaming has zero stall penalty on the resident compute path!
- **Research idea**: Split `win_experts` on the owner into two overlapped passes when `n_owner > 0`:
  1. Launch **resident VRAM experts immediately** on compute stream `s` (zero wait!), while pulling the 1–2 streamed experts concurrently on the Copy Engine stream `XD.cst` (`~1.2–1.9 ms`).
  2. Sync `XD.ce_ev` on `s` and run `win_experts` on just the 1–2 streamed experts before the final `wait_seq` for CPU/peers.

### 3. True Back-to-Back Decode Prefetch via Existing `DS4_ROUTE_FUSE=2` Lookahead + Copy Engine (Highest Architectural Upside!)
- **Where**: [ahead_layer L16821-L16831](../src/ds4/ds4_model.cu#L16821-L16831) & [route_pair lookahead L30668-L30724](../src/ds4/ds4_model.cu#L30668-L30724).
- **What happens today**: `DS4_ROUTE_FUSE=2` *already* has fused kernels to evaluate layer `l+1`'s router gate on layer `l`'s input `d.x` at almost zero extra launch cost — **but `ahead_layer()` explicitly returns `nullptr` whenever `!file_read(n, e)`** (i.e., 100% disabled in RAM-pinned mode!).
- **Why this can deliver true back-to-back readiness in decode**:
  - Under your cyclic split `5,5,5,6,5@0,3@1,3@2,8@3`, **32 out of 39 layer transitions (`82.1%`) stay on the exact same GPU** (`0→4`, `5→9`, `10→14`, `15→20`, `21→25`, `26→28`, `29→31`, `32→39`).
  - While layer `l` spends **`1.8–2.3 ms`** executing its CPU lane + VRAM experts, the owning GPU's hardware Copy Engine is completely idle.
  - At NUMA-local Gen3 DMA speed (`10–11 GB/s` on GPU0/3, `6.9 GB/s` on GPU1/2), **1–2 predicted cold misses of layer `l+1` transfer in `1.2–1.9 ms`** — fitting completely *inside* layer `l`'s execution window!
  - If layer `l+1`'s lookahead top-k hits even **60–75%** of actual misses (easily measurable first with a read-only accuracy counter!), those experts are **already sitting in a 2-slot VRAM prefetch buffer when layer `l+1`'s router finishes** — turning `~0.4–1.0 ms` of CPU-lane work or `~3.0 ms` of SM-pull into **`~0.05 ms` of resident VRAM EXL3 GEMV**!

### 4. Re-Evaluate Hardware Copy Engine DMA (`DS4_EXL3_STREAM_CE`) + NUMA-Aware Peer Selection
- **Where**: [x3s_take L20760-L20780](../src/ds4/ds4_model.cu#L20760-L20780) and [x3s_ce L20852-L20920](../src/ds4/ds4_model.cu#L20852-L20920).
- **What happens today**:
  - `DS4_EXL3_STREAM_CE=0` uses SM `uint4` loads (`3.86–5.48 GB/s`) even though `CE=1/2/3` hardware DMA is already implemented in `ds4_model.cu` and runs at `6.9–10.8 GB/s` in prefill.
  - `x3s_take` selects idle peers using a single scalar `dma_gbps` per GPU, ignoring whether the peer is **same-NUMA** (`GPU0↔GPU1`, `GPU2↔GPU3`) vs **cross-QPI** (`SYS`).
- **Research idea**: Once Finding #1 (GPU-NUMA-local layer pinning) is active, benchmark `DS4_EXL3_STREAM_CE=1/2/3` and add a **same-NUMA peer preference / dual `(local_gbps, remote_gbps)` EMA** in `x3s_take`, so Node-0 layers prefer `GPU0↔GPU1` first and Node-1 layers prefer `GPU2↔GPU3` first.

### 5. Cyclic-Split (`DS4_SPLIT_CYCLIC=1`) `idle_ev` Timing & Peer PCIe Contention Bug
- **Where**: [ds4_model.cu:29633-29642](../src/ds4/ds4_model.cu#L29633-L29642).
- **What happens today**: Under `DS4_SPLIT_CYCLIC=1`, every GPU owns two layer passes (`is_back_grp(d.grp) == true` on all 4 GPUs).
  - Line `29633` records `idle_ev` at the end of **pass 1** (`last && il + 1 < g.nl`), releasing `rc_loop` and `cache_loop` PCIe fills right when that exact GPU is also accepting `DS4_EXL3_STREAM=2` peer jobs (causing PCIe contention between `rc_cs` DMA fills and `pst` peer SM-pull!).
  - Line `29639` skips `idle_ev` at the end of **pass 2** (`!is_back_grp(d.grp)`), so `CUDA3` (which finishes the whole forward pass at layer 39) misses its post-pass-2 idle window until pass 1 of the next window.
- **Research idea**: Record `idle_ev` at the end of **pass 2** too (when `d.grp` finishes its final layer), and throttle/pause `rc_loop` fills on a GPU while a `x3s` peer job is active on that GPU.

### 6. Eliminate the 1-Window "Dark Slot" Gap on `recent` Evictions
- **Where**: [rc_tick L16261-L16266](../src/ds4/ds4_model.cu#L16261-L16266).
- **What happens today**: Whenever `rc_tick` evicts an LRU recent expert `old` to fill `e`, it immediately clears `l.slot[old] = -1` and unmaps `old` from `vram_tab` *before* the async H2D copy completes. For the entire next verification window, that slot holds **neither `old` nor `e`** (up to 2 dark slots/layer = `~7%` of recent capacity during domain shifts).
- **Research idea**: Reuse the layer's existing `spare_vram` slot (when no static swap is in flight on that layer — which is true >95% of windows!) as a double-buffered landing pad for `rc_loop` fills, flipping `vram_tab` atomically only once H2D finishes (zero dark slots, zero extra VRAM).

### 7. Cleanups: Dead `DS4_EXL3_DIRECT_SWAPS=1` on `--tp 1` + Stale `DS4_EXL3_STREAM_CPU_MS`
- **Where**: [cache_loop L15300](../src/ds4/ds4_model.cu#L15300) and [maya-ds4-1214-1m-rampin.json](../maya-ds4-1214-1m-rampin.json#L82-L91).
- **Two easy wins**:
  1. `DS4_EXL3_DIRECT_SWAPS=1` is enabled in your JSON config, but `L15300` requires `l.nm == 2`. Generalizing `L15300` to `l.nm >= 1` removes `26.6 MB` of redundant CPU staging `memcpy` per static swap on `--tp 1` rigs (`NH == 1` blobs are already contiguous GPU-ready pinned memory).
  2. Following commit `174132b2d`'s AVX2 optimization, your live CPU lane now runs at **`0.386–0.389 ms/unit`** (vs `DS4_EXL3_STREAM_CPU_MS=0.41` in the config), and `MAYA_DS4_SETTLE_MS=0` in the JSON did not override `DS4_SETTLE_MS=300` ([log L172](../maya-ds4-1214-1m-rampin.log#L172)). Updating the seed & re-tuning `DS4_EXL3_STREAM_OWNER_OVH_MS` stops `x3s_take` from over-streaming borderline misses onto slow 4–5 GB/s owner SM-pulls.

---

## 7. Recommended Experiment Ladder (When Ready to Test)

| Priority | Experiment | Target Metric | Complexity |
|---:|---|---|---|
| **P1** | **Measure lookahead hit rate** (log-only probe of `DS4_ROUTE_FUSE=2` layer `l+1` guess recall on misses — zero behavior change) | Validates exact upside of Finding #3 before writing prefetch code | Very Low |
| **P2** | **GPU-NUMA-local layer pinning (`DS4_PACKED_INTERLEAVE=3`)** + `DS4_EXL3_DIRECT_SWAPS` for `l.nm == 1` | Owner/prefill PCIe GB/s (+15–35% on previously remote layers), lower QPI traffic | Low |
| **P3** | **Overlap owner `fetch_win` (via `XD.cst` DMA) with resident VRAM `win_experts`** + test `DS4_EXL3_STREAM_CE=1/2/3` + NUMA-aware peer scoring | Eliminates `2.7–3.7 ms` resident-stall penalty per streamed owner layer; raises decode PCIe from `4–5 GB/s` toward `7–10.8 GB/s` | Medium |
| **P4** | **True back-to-back decode prefetch**: wire `DS4_ROUTE_FUSE=2` layer `l+1` miss guesses → 2-slot per-GPU Copy Engine prefetch ring (`32/39` intra-GPU transitions) | Directly attacks the 28% CPU-lane miss bottleneck during decode — keeps cold misses ready in VRAM back-to-back! | High |
| **P5** | **Fix cyclic `idle_ev` + zero-dark-slot `recent` fills via idle `spare_vram`** | Higher effective `recent` hit rate during topic shifts + less PCIe contention during peer streaming | Low–Medium |

---

## 8. Implementation & Measured A/B Results (2026-12-25)

> Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya

All P1–P4 optimizations plus parallel startup pinning were implemented in [ds4_model.cu](../src/ds4/ds4_model.cu) and [ds4_exl3_stream.cuh](../src/ds4/ds4_exl3_stream.cuh) and validated across 12 controlled cold-page-cache A/B runs on `maya-ds4-1214-1m-rampin.json`:

- **Parallel startup pinning (`DS4_PIN_THREADS=8`)**: 196 GB `cudaHostRegister` cut from **`152.5 s` → `21.2 s`** (**7.2× faster**).
- **P1 lookahead recall probe**: `DS4_ROUTE_FUSE=2` (`route_pair`) achieves **63–66% miss recall** in top-8 lookahead across the `32/39` intra-GPU layer transitions in RAM-pinned mode.
- **P2 GPU-NUMA binding (`DS4_PACKED_INTERLEAVE=3`) + direct PP swaps + cyclic `head_dev` idle window**: placed **`43/43` layers GPU-local** (`node0: 89.9 GB, node1: 106.9 GB` vs baseline `21/43`), lifted `code_cold` prefill **`+17.7%`** (`111.7 → 131.5 tok/s`), and dual `(dma_gbps_loc, dma_gbps_rem)` EMA automatically discovered PHB root-complex contention on `CUDA0↔CUDA1`.
- **P4 back-to-back Copy Engine decode prefetch (`DS4_EXL3_PREFETCH=2,1,1,2`, `READY_ONLY=1`, `T2=4`, `BACKPRESSURE=2`) + `STREAM_MAX=0` + `LAZY=1` + NUMA-aware SM peers (`PEER_MAX=2,1,1,2`, `PEER_OVH_MS=0.15`)**:
  - Preserves all **1,782** resident VRAM expert slots (`299–343 MiB` free/GPU, zero `EAGER` VRAM penalty) with **0 timeouts** and **0 errors**.
  - Ping-pong backpressure (`BACKPRESSURE=2`) cuts `busy_skip` by ~3× and delivers **100% stall-free instant prefetch hits** saving **12.7–13.5% of CPU-lane units**.
  - **4-prompt decode mean improved from `19.03` (Baseline) / `19.05` (No-Stream) → `20.52 tok/s` (+7.8%)**:
    - `code_cold`: `17.81 → 17.84 tok/s` (`pp 111.7 → 131.5 tok/s`, **+17.7%**)
    - `code_warm`: `18.65 → 21.28 tok/s` (**+14.1%**)
    - `ocean`: `18.04 → 19.47 tok/s` (**+7.9%**)
    - `math_long`: `21.60 → 23.47 tok/s` (**+8.7%**)
    - `prefill_2k / 10k`: `296.5 / 679.9 → 295.5 / 684.2 tok/s`
- **Follow-up: `DS4_EXL3_LEND=3` (`c.ring` + `c.own` fixed prefill buffers lent inside `Dev::tail`) + `DS4_RECENT=32`**:
  - Reclaimed **`~2.8 GB`** of idle prefill-only VRAM (`c.ring` `1.41 GB` + fixed part-1 chunk slabs `~1.4 GB`), growing total VRAM expert capacity from **`1,782 → 2,031` slots (+249 slots, +14.0%; `CUDA0` +66, `CUDA1` +60, `CUDA2` +63, `CUDA3` +60)** while keeping `8,384` chunk size, `24/28/28/24` ring, and `n_main` prefill resident floor unchanged (vision automatically uses `kVisTail`).
  - Pairing `DS4_EXL3_LEND=3` with `DS4_RECENT=32` keeps **708 permanent static slots + 1,280 dynamic recent slots**, lifting 4-prompt mean VRAM hit to **`78.60%`** (`80.2%` on `math_long`), cutting CPU-lane call time **`-9.5%`** (`1.312 → 1.187 ms/call`), and dropping verification latency to **`81.68 ms/round`** (`2r: 90.8 ms`, `3r: 110.9 ms`, `4r: 125.6 ms`, `5r: 129.7 ms`).
  - Verified **100% bit-exact** across chunked prefill lend/restore with `DS4_CHECK_LEND=1` + `MAYA_DS4_LOAD_CHECKS=1` (`0` mismatches, `VmSwap: 0 kB`, `294 / 340 / 340 / 281 MiB` free VRAM).
- Updated production config: [maya-ds4-1214-1m-rampin.json](../maya-ds4-1214-1m-rampin.json) and [DS4-SPEED-OPT.md](../docs/DS4-SPEED-OPT.md).
