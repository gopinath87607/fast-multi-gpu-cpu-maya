# DeepSeek-V4.1-Flash 2.9bpw (page-cache): decode and prefill tuning results

Status: measured on the 4-GPU / 2×Xeon E5-2680 v4 host, 247 GiB RAM, page-cache mmap pack,
`build-check/maya-ds4` (stable binary). `maya-ds4-1214-1m.json` now holds the fastest tuned
1M configuration (same settings as `maya-ds4-1214-1m-fast.json`).
The active server is on the 1M config (the user requires 1M context); 256K is the faster option
when 256K is acceptable.

## Active and fallback configs

| Config | Context | Changes from base | Use |
|---|---|---|---|
| `maya-ds4-1214-1m.json` (active) | 1,048,576 | `MAYA_DS4_RESTORE_TAIL=0`, `--reserve-mib 350`, `DS4_RECENT_FIT=2`, `--expert-profile data/expert-profile-1214-2.9bpw-workload.bin` | Fastest tuned 1M config |
| `maya-ds4-1214-1m-fast.json` | 1,048,576 | same as above (log path differs) | Alias/fallback |
| `maya-ds4-1214-256k-fast.json` | 262,144 | `MAYA_DS4_RESTORE_TAIL=0`, `--reserve-mib 350`, `--max-context 262144`, `DS4_RECENT_FIT=2` | Fastest decode/prefill if 256K is enough |

All other cache, DSpark, stream and page-cache settings remain at the base values
(`DS4_EXL3_STREAM=0`, `--mmap-experts on`, `DS4_RECENT=28`, `DS4_RECENT_FIT=2`, `DS4_RECENT_FILLS=2`,
`DS4_RECENT_NEED=2`, `DS4_RECENT_WIN=8`, `--dspark-conf 0.60`,
`MAYA_DS4_DRAFT_COST=1`, `MAYA_DS4_DRAFT_VRAM=32`).

## Decode

Identical-token greedy A/B (512-token code + 384-token ocean prompts, two cycles; cold and warm):

| Config | Cold mean | Warm cycle-1 mean |
|---|---|---|
| 1M, tail restore off, reserve 450 (baseline fast) | 17.45 tok/s | 18.15 tok/s |
| 1M, tail restore off, reserve 350 | 17.68 (+1.3%) | — |
| **256K, tail restore off, reserve 350** | **18.42 (+5.6%)** | **~19.2–19.6** |
| 128K, tail restore off, reserve 350 | 18.22 (+4.4%) | — |

The 256K config frees ~2.5 GB of KV VRAM; expert slots rise from 636 to 874 static experts
(caches 2.50 GB → 0.65 GB total), leaving 653–669 MiB free per GPU. Warm current-session
checks: raii 19.17–19.37 tok/s, ocean 18.37–18.45 tok/s; prefill-prefix reuse still works
(1,839/1,840 tokens reused in 76 ms).

The active 1M-fast config measured 18.20/17.03 tok/s cold and 19.34/17.22 tok/s warm on the same
raii/ocean prompts (mean 18.28 warm); its context is the full 1,048,576 tokens.

## Expert-cache audit (1M, 512-token steady-state decode)

The engine's expert cache has two halves: static profile-hottest slots and dynamic "recent"
slots filled from experts that missed on the CPU lane. At load the engine has ~1,700 VRAM expert
slots for 15,360 trunk experts (~11%), in 41 layers (~22 GB expert pool; 284-667 static slots).

**The default split was not using the recent half at all.** With `DS4_RECENT_FIT` unset, the
per-layer log showed entries such as `37 slots - 36 statics, 0 recent`; the default placement
assigned every slot to static profile slots and zero recent slots, so dynamic adaptation was
inactive. This is why the cache behaved as a static hot-expert cache only.

Setting `DS4_RECENT_FIT=2` changes the split to give each layer its recent set first, e.g.
`37 slots - 8 statics, 28 recent, 1 spare`; 40 layers keep 27-28 recent slots. Results on the
code/ocean prompts (warm 512-token decode, same server/run):

| Config | Code | Ocean | Mean | VRAM hit | CPU-lane share |
|---|---|---|---|---|---|
| Default split (no recent slots) | 19.67 | 17.53 | 18.60 | 69.9% | 30.1% |
| `DS4_RECENT_FIT=2` | 19.99 | 17.99 | **18.99 (+2.1%)** | 71.6% | 28.5% |
| `DS4_RECENT_FIT=1` | 19.72 (code) | — | — | 74.0% | 26.1% |
| `DS4_RECENT_FIT=2` + `FILLS=1` | 19.91 | 17.68 | 18.80 | 70.0% | 30.1% |
| `DS4_RECENT_FIT=2` + `NEED=1` | 15.76 (code) | — | — | 53.0% | 47.1% |
| `DS4_RECENT_FIT=2` + `NEED=3` | 19.46 (code) | — | — | 72.3% | 27.8% |
| `DS4_RECENT_FIT=2` + `WIN=16` | 19.18 (code) | — | — | 72.8% | 27.3% |
| `DS4_RECENT_FIT=2` + `RECENT=24` / `32` | 19.83 / 19.88 (code) | — | — | 72.8% / 72.5% | 27.3% / 27.6% |

Best single-prompt runs with `RECENT_FIT=2` reached **20.08-20.15 tok/s** on the code prompt
(hit 72.7-76.0%, CPU lane 24.1-27.4%). The cache is not "100%": even with the fix about a quarter
of expert picks still go to the CPU lane, and the average across prompts is ~19.0 tok/s. Static
slots are ~11% of trunk experts; the cache can never hold all of them in 40 GB VRAM.

### Cache swap-policy and CPU-worker tests

Swap rule: a CPU-lane expert enters VRAM when its heat passes the coldest VRAM one's
`margin * heat + bonus`; heat decays by `decay` every 256 tokens.

| Setting | Ocean | Hit | CPU lane | Verdict |
|---|---|---|---|---|
| default (1.25 / 1.0 / 0.90) | 17.77-18.02 | 68.8-69.9% | 30.0-31.3% | keep |
| eager (1.0 / 0.5 / 0.85) | 18.43-18.94 | 69.9-71.8% | 28.3-30.1% | ocean better, code worse (18.4-19.3 vs 19.5-20.2), mean no gain; reverted |
| eager2 (1.1 / 0.25 / 0.90) | 18.64 | 71.4% | 28.7% | no |
| stable (1.5 / 2.0 / 0.95) | 18.60 | 70.8% | 29.3% | no |
| decay 0.95 / 0.80 | 18.44 / 17.59 | 72.4 / 70.2% | 27.7 / 29.9% | no |
| inflight 4 | 18.49 | 69.8% | 30.3% | no |
| 28 workers socket-interleaved | 18.25 | 70.7% | 29.3% | no; natural order better |

Higher DSpark caps were tested again on top of the refreshed profile: 48 = 20.07, 64 = 19.27,
96 = 18.21 vs base 32 = 20.24 (code). Keep 32.

### Workload-refreshed expert profile

The pack's profile is dominated by historical counts (1.137 billion picks). Four calibration
prompts (Linux page cache, asyncio rate limiter, B-tree indexes, C++ SPSC ring buffer; 512 output
tokens each) added 614,850 recent picks. `tools/refresh_ds4_profile.py --layers 43 --experts 384
--recent-weight 0.8` blended those with the historical prior into
`data/expert-profile-1214-2.9bpw-workload.bin` (seed copy backed up in
`data/expert-profile-1214-2.9bpw-historical.bin`). Held-out A/B:

| Profile | Code | Ocean | Mean | Hit | CPU lane |
|---|---|---|---|---|---|
| Historical (pack) | 20.04 | 17.77 | 18.91 | 70.1% | 30.0% |
| Workload-refreshed | **20.24** | **18.02** | **19.13 (+1.2%)** | 70.6% | 29.5% |

CPU-lane worker-count tests (from `docs/DS4_CPU_LANE_ORDER.md`): 22 ordered workers = 16.76 tok/s,
24 ordered workers ≈17.2 tok/s, base 28 physical workers ≈20.0 — using all 28 physical cores is
best on this dual-E5 host; the EPYC 22-thread gain does not transfer. SMT (56 threads) = 11.63.

Higher DSpark VRAM caps were also worse on page-cache: `DRAFT_VRAM=48` 20.07, `=64` 19.27,
`=96` 18.21 vs base 32 (20.24 with refreshed profile); base 32 stays.

VRAM-reclamation attempts to grow the cache all gave no decode gain: lowering
`DS4_ATTN_SLAB_MB`/`DS4_W16_MB` plus `DS4_AI_RUN=0` raised hit to 74.9% but decode stayed 19.81;
`--reserve-mib 250` + `MAYA_VRAM_LATE_MB=160` raised hit to 75.0% but decode fell to 19.33;
`--prefill-chunk 4096` raised nothing. The 350 MiB reserve and base buffer sizes stay.

## DSpark / GPU-count experiments (1M)

| Change | Decode | Notes |
|---|---|---|
| Base DSpark: blocks on CUDA0, 32 VRAM experts/block | **~20.1 code / 18.0 ocean** | best |
| `--dspark off` | 16.36 | DSpark is essential |
| `DS4_DRAFT_VRAM=0,0,0` (drafter experts on CPU) | 17.52 | CPU-side DSpark hurts; CPU lane 33.4% |
| `DS4_DRAFT_VRAM=16,16,16` | 19.85 | slightly worse |
| `DS4_DRAFT_VRAM=48,32,24` | 19.12 | worse |
| `DS4_DRAFT_GPU=3,1,2` (drafter spread) | 18.87 | displaces trunk cache, hit 69.6% |
| `DS4_DRAFT_GPU=3,3,3` (drafter on CUDA3) | 19.87 | no gain |
| `--gpus 0,1,2` (3 GPUs) | 15.16 | hit 49.4%, CPU lane 50.7% |
| `--gpus 0,3` (2 GPUs) | 15.96 | hit 57.3% |

Moving DSpark to the CPU side or reducing GPU count both lose more cache/CPU throughput than
they save. Keep DSpark on CUDA0 with 32 slots/block and keep all four GPUs.

RAM-pinned streaming (`--mmap-experts off`, `DS4_EXL3_STREAM=2`, `DS4_RECENT_FIT=2`) measured
18.45 mean (code 18.92, ocean 17.99), hit 73.4%, CPU lane 26.6%, RSS ~200 GB, 0 swap — slower
than page-cache despite the higher hit; streaming overhead outweighed it. CPU-lane SMT (`56`
logical threads) was much worse: 11.63 tok/s. A RAM-pin + `DRAFT_VRAM=64` variant with
`MAYA_DS4_LOAD_DROP_CACHE=0` pushed RSS to 192 GB and 6.4 GB swap and did not reach ready in
7 minutes; aborted. RAM-pin is not the current path.

## N-gram / Engram side-by-side audit

| Side | Capacity | Working set / hit | Time cost | Conclusion |
|---|---|---|---|---|
| **Expert cache** | ~1,800 VRAM expert slots of 15,360 (~12%) for 196 GB experts | hit 70-72% (recent+static) | CPU lane handles 28-31% of expert picks; this is the main decode cost | Keep tuning; `RECENT_FIT=2`, refreshed profile, DSpark-32 best |
| **Engram (n-gram) row cache** | 1.5 GB = 6.10M rows (264 B/row); 64 reader threads | 9.8K prompt: 472,752 lookups, 469,648 hits (99.3%), 3,104 unique row reads; code-256: 488k lookups, 96.7% hits, ~16k row reads | `engram_ms` ~0.8-1.9 ms/token (about 1-3% of a decode step); prompt prefill 616-620 tok/s | Healthy, not the bottleneck. 4 GB cache (16.27M rows) gave no gain: prefill 620 vs 616 tok/s, decode 19.2 vs 19.4. `DS4_ENGRAM_PREFETCH` is single-GPU only; pinning all 190 GB tables in RAM is impossible beside the 196 GB expert page cache. Keep 1536 MB. |
| **Prompt-lookup (n-gram) drafter** | `prompt_lookup` on, suffix-draft 3 | normal code prompt: 0-2 offers/round vs DSpark 117-140 accepted; repetitive paragraph prompt: lookup 100 of 117 drafts kept vs DSpark 67 of 79, total 167/196, decode 23.33 tok/s | cheap | Works where expected (repeated text); DSpark dominates normal prompts. No change needed. |

Rejected decode changes:

- `DS4_RECENT=32`: 16.84 vs 17.59 mean (-4.2%).
- DSpark `--dspark-conf` 0.50 / 0.70, `MAYA_DS4_DRAFT_COST=0`, and combinations: no warm-state gain
  (19.3–19.6 vs 19.6 control); keep 0.60 and cost-aware windows.
- `--reserve-mib 300`: 17.29 mean (-1.7%); 350 is the safe measured point.
- `-march=native -funroll-loops` recompiled binary: cold +2.3% but warm -3.6% (within run noise);
  not adopted; stable binary retained. (Greedy text is not deterministic run-to-run under DSpark,
  so output diffs were not used as a correctness signal.)
- RAM-pin (`--mmap-experts off`, `DS4_EXL3_STREAM=2`): 18.7 tok/s mixed, 196 GB RAM, ~4.5 min load,
  ~98 MB swap; no speed win over the tuned page-cache config, so not active.

## Prefill

Warm-state prompt reads (after a 1,117-token warm-up prompt):

| Prompt | Tail restore on | Tail restore off (`MAYA_DS4_RESTORE_TAIL=0`) | Speedup |
|---|---|---|---|
| 1,840 tokens | 9.79 s (188 tok/s) | **8.78–8.93 s (~206–210 tok/s)** | ~8–9% |
| 9,840 tokens | 15.91 s (619 tok/s) | **14.85–15.60 s (~631–663 tok/s)** | ~2–7% |
| 58,840 tokens | 35.43 s (1,398 tok/s) | 37.91–39.42 s (1,493–1,552 tok/s) | noise-level / no gain |
| 117,640 tokens | — | **68.00 s (1,730 tok/s)** | validated on 256K |

`MAYA_DS4_RESTORE_TAIL=0` removes only the 512-row tail restore point; the system-prefix and
turn-boundary restore points remain. This saves replaying 512 rows through layers 20–39 on fresh
prompts. Tradeoff: a later prompt that diverges near the end of a long prompt (e.g. editing the last
user message of a long document) can no longer resume from that tail point and must re-read more.

Rejected prefill changes:

- Prompt skip off (`MAYA_DS4_PROMPT_SKIP=0`): medium 12.44 s vs 8.93 s.
- `--prefill-chunk 16384`: long 18.95 s vs 14.85 s; 58.8K 45.33 s vs 37.91 s.
- `DS4_CHUNK_AUTO=1`: long 16.63 s vs 15.44 s earlier.

## First-request warm-up

The first prompt/decode after engine start is slower than steady state (e.g. first 512-token decode
18.7–18.9 vs ~20+ warm; first 1,117-token prompt read 11–12 s vs ~9 s warm). The warm-up request's
last rows populate the recent expert slots; prefix reuse then cuts repeated prompt reads to ~0.1 s.
The final server was left warm (a 117K prompt was read after the final restart).

## Verification

- Health on port 8080: `max_context: 262144`, model loaded, `VmSwap: 0 kB`, no timeout/OOM/error lines.
- VRAM free: 653–669 MiB per GPU; host page cache ~219 GB.
- 1M-fast starts and reports `max_context: 1048576`.
- 117,640-token prompt completes under the 256K config at 1,730 tok/s.

## Can this reach 30 tok/s decode at 1M context?

Not realistically on this host with the 2.9bpw pack. Current 1M decode is ~18.3 tok/s mean
(19.3 tok/s best observed), so 30 tok/s needs roughly **1.6×** more throughput. The limiting
resource is the 28-core AVX-2 CPU lane, not GPU concurrency: GPU utilization samples around 40%,
CPU physical cores are saturated, and DSpark speculation does not reduce the CPU-lane expert
arithmetic per generated token. Historical ceilings on this host are consistent with that:
old pinned 2.9bpw streaming reached ~19.6–20.6 tok/s, and the old (now missing) 1.60bpw pack
reached ~24–25 tok/s decode. Even that pack would be ~20% short of 30.

To approach 30 tok/s, the realistic routes are: (a) a substantially smaller/cheaper model or
quantization pack (1.60bpw is ~110 GB and is not present; only ~27 GB NVMe is free), (b) hardware
with more VRAM / faster cores (the pack was sized for 2×DGX Spark 256 GB unified-memory machines),
or (c) a major engine rewrite (CPU-lane kernels, GPU streaming from page cache or pinned RAM).
The latter could plausibly add another 10–25% after substantial work, but 30 tok/s is not a
realistic target for the current 2.9bpw page-cache configuration.

## Would moving DSpark to the CPU help?

No. On the 256-token decode probe (1M-fast, warm), total generation was 14.5 s: DSpark drafting
cost 0.73 s (~5%), verification 6.47 s, and the rest was CPU-lane/inter-layer work. The CPU lane
already handles 38% of expert picks on 28 saturated physical cores, while GPU utilization is about
40%. DSpark is small and already runs on the drafter GPU alongside the main model; moving its
expert/routing work to the CPU would add work to the bottleneck and increase draft latency. It
would free about 2 GB of VRAM on one GPU (roughly 150 expert slots, worth only a few percent at
best), which does not compensate. There is no CPU DSpark implementation in the engine; porting it
would be a large project with a likely net slowdown. CPU-side suffix/prompt lookup already exists
for repeated text; it is cheap but not a general 30 tok/s solution.

## Evaluation of the NemoChonk/Flash-422B optimization report

The suggestions were written for NemoChonk/Flash-422B (GGUF, 11-19 blocks per GPU, 3.26 GiB/token
of routed-expert reads, 7.64 GiB FP8 KV at 1M, MTP) and were not applied to DeepSeek-V4.1-Flash
2.9bpw EXL3. Item by item:

| Report item | Applicability to our DS4 2.9bpw engine |
|---|---|
| `STRATA_NC_NUMA_INTERLEAVE=2` / per-GPU `MPOL_BIND` | **Not applicable.** DS4 page-cache file experts already use 28 CPU-lane threads across both sockets; the server is launched with `numactl --interleave=0,1`, the engine leaves a user mempolicy alone, and page cache is balanced (post-load: 110.4 GB node 0 / 110.1 GB node 1). DS4's GPU-NUMA binding is only for copied/RAM-store experts (`DS4_COPY_NUMA`), not for `--mmap-experts on` file experts. No single-socket bottleneck exists here. |
| `.nc_eprof` + per-layer uneven slots (small early blocks) | **Not applicable as described.** All 40 DS4 layers have the same 384 experts at 13.32 MB/expert (verified from `tensors.txt`); there are no 2.8-4 MiB early blocks. DS4 already ships `expert-profile.bin`, profile-sorted static slots and (now) `DS4_RECENT_FIT=2` recent slots. A workload-specific profile could be generated, but the NemoChonk size-based slot concentration does not transfer. |
| Shrink prefill layout to free ~347 MiB/GPU | **No gain in DS4.** DS4's analogous buffers are `DS4_ATTN_SLAB_MB`, `DS4_W16_MB`, `DS4_AI_RUN` and the prefill chunk. Lowering them raised hit to 74.9% but decode stayed 19.81; `--reserve-mib 250` + `MAYA_VRAM_LATE_MB=160` reached hit 75.0% at 19.33; `--prefill-chunk 4096` gave nothing. Base buffer settings stay. |
| Test 128K/256K context to free KV | **Valid tradeoff, but conflicts with the 1M requirement.** DS4's 1M KV is FP4 only ~0.54-0.73 GB/GPU, far smaller than Flash-422B's 7.64 GiB FP8; the existing 256K config gained ~5.6% decode before `RECENT_FIT=2`. It is kept as an optional config, not active. |
| Smaller 3-tier pack | **Analogous route is 1.60bpw or Maya-XS IQ1_S**; 1.60bpw is absent, Maya-XS needs ~278 GB download/storage and gives lower quality. This is a pack decision, not a DS4 kernel change. |
| `STRATA_NC_CPU_PREFILL_T=0` / prefill fused kernels | **Not applicable.** DS4's prompt path has no equivalent CPU stall (1,730 tok/s at 117K tokens) and uses its own chunk/borrow kernels. |
| Short MTP depth after NUMA/context | **Not applicable.** DS4 uses DSpark, whose placement/VRAM/CPU variants were tested (base GPU0/32 slots best; off 16.36, CPU experts 17.52, spread 18.87, CUDA3 19.87). There is no MTP depth knob to port. |
| `is_last_gpu` DP estimate + NVMe headroom | No such DP fallback in DS4 (all four GPUs are active in the pool map). **Disk headroom is relevant to cold start:** NVMe is 97% full (27 GB free); after the 08:53 reboot the cold page-cache load ran at 0.4-0.6 GB/s for ~6.5 min, versus ~16 s with warm page cache. Freeing NVMe would help restart time, not steady decode. |

The one concept worth considering later is a workload-specific expert profile (the DS4 equivalent
of `.nc_eprof`), plus the context/pack tradeoffs above. The NemoChonk env vars and buffer/DP changes
were not applied.

## Newer engine and alternative split (both rejected)

- **Project Maya v1.2.30 engine** (`/home/gopi/project-maya/build/maya-ds4`) loaded the 2.9bpw
  pack with auto layer split (10/10/11/10 layers, 1,269 static experts, 14,475 CPU-lane experts)
  and the workload profile, but measured **code 16.98 / ocean 13.81 / mean 15.39 tok/s**
  (hit 56.5%, CPU lane 43.5%) — much slower than our tuned v1.2.16 setup. Its cache/split
  behavior did not fit this EXL3 page-cache pack. Kept v1.2.16.
- **Balanced layer split** on our engine (`DS4_SPLIT=5,5,5,5,5@0,5@1,5@2,5@3`, 10/10/10/10)
  measured code 18.66 / ocean 17.74 / mean 18.20 — worse than the original 10/8/8/14 split.
  Reverted.

## Final status

Fastest measured 1M config: `maya-ds4-1214-1m.json` (tail restore off, reserve 350,
`DS4_RECENT_FIT=2`, workload-refreshed profile, default cache policy, DSpark GPU0/32, 4 GPUs).
Warm code ~20.0–20.2 tok/s (best 20.5), ocean ~17.8–18.4; mean ~18.9–19.1, so 20+ average is not
reached on this pack/context. 30 tok/s remains a different-pack/hardware target. Benchmarks and
scripts: `benchmarks/ds4-1m/`.

Speculative-decoding research beyond DSpark (DFly2, DFlash2, copy drafting, EAGLE/Medusa,
lookahead, DSpark tunables) is in `docs/DS4-SPECULATION.md`.

---

## 2026-12-25: 1M RAM-pinned multi-GPU expert cache, GPU-NUMA binding & back-to-back Copy Engine prefetch

> Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya

Following the multi-GPU expert-cache / PCIe / NUMA / lookahead study on the 1M RAM-pinned config
(`maya-ds4-1214-1m-rampin.json`, `--mmap-experts off`, 4 GPUs: 2× RTX 3060 12 GB + 2× RTX 5060 8 GB,
2× Xeon E5-2680 v4, 247 GiB RAM, `pin_scales` locking 6 GB Engram scale tables), the following engine
optimizations were added in `src/ds4/ds4_model.cu` and `src/ds4/ds4_exl3_stream.cuh`:

1. **Parallel `cudaHostRegister` startup pinning (`DS4_PIN_THREADS`, default `8`)**: cuts 196 GB
   anonymous expert RAM pinning from **`152.5 s` → `21.2 s`** (**7.2× faster**).
2. **GPU-NUMA-local layer pinning (`DS4_PACKED_INTERLEAVE=3`)**: binds each layer's pinned host
   experts to the owning GPU's NUMA node (`43/43` layers GPU-local: Node 0 `89.9 GB`, Node 1
   `106.9 GB` vs baseline `21/43`), boosting owner/prefill DMA and lifting `code_cold` prefill by
   **+17.7%** (`111.7 → 131.5 tok/s`).
3. **Zero-copy PP static swaps (`DS4_EXL3_DIRECT_SWAPS_PP=1`) & cyclic `head_dev` idle window
   (`DS4_COPY_IDLE_HEAD=1`)**: removes 26.6 MB CPU staging `memcpy` per static swap on `--tp 1`
   and opens GPU3's post-pass-2 idle copy window.
4. **Dual local/remote EMA peer routing (`DS4_EXL3_STREAM_NUMA_PEER=1`)**: learns per-GPU
   `(dma_gbps_loc, dma_gbps_rem)` separately — automatically discovering PHB root-complex contention
   (on `CUDA0`, remote Node 1 layers stream faster than active local `CUDA1` layers, while `CUDA2`/`CUDA3`
   stream `+25–50%` faster from local Node 1).
5. **Back-to-back Copy Engine decode prefetch (`DS4_EXL3_PREFETCH=2,1,1,2`, `DS4_EXL3_PREFETCH_READY_ONLY=1`,
   `DS4_EXL3_PREFETCH_T2=4`, `DS4_EXL3_PREFETCH_BACKPRESSURE=2`) + `DS4_EXL3_STREAM_MAX=0` +
   `DS4_EXL3_STREAM_LAZY=1`**:
   - Enables existing `DS4_ROUTE_FUSE=2` (`route_pair`) next-layer lookahead across the `32/39`
     intra-GPU transitions in RAM-pinned mode (63–66% of actual misses appear in top-8 lookahead).
   - Uses a 2-bank ping-pong VRAM prefetch ring on each GPU's idle Copy Engine stream (`OD.cst`) to
     pre-stage next-layer cold misses while layer `l` executes; ping-pong backpressure (`=2`) cuts
     `busy_skip` by ~3× (`~1,400 → ~450`), delivering **100% stall-free instant hits** (`ready=100%`,
     `tail=0`) that offload **12.7–13.5% of CPU-lane units** for free.
   - Turning off on-demand owner pull (`DS4_EXL3_STREAM_MAX=0`) removes the 2.5–3.5 ms resident-VRAM
     stall while idle SM-pull peers (`DS4_EXL3_STREAM=2`, `CE=0`, `PEER_MAX=2,1,1,2`, `PEER_OVH_MS=0.15`)
     absorb heavy miss bursts with `0.01–0.10 ms` wait.
   - `DS4_EXL3_STREAM_LAZY=1` (with automatic `EAGER` safety guard if `CE != 0` or `READY_ONLY=0`)
     avoids `CUDA_MODULE_LOADING=EAGER`'s 1.16 GB VRAM overhead, keeping all **1,782** resident VRAM
     expert slots (+82 slots over `EAGER`) and `~300–343 MiB` free per GPU.

### Controlled 1M RAM-pin A/B benchmarks (`temp=0`, cold page cache dropped before each server start)

Deterministic 6-prompt suite on port 18080 (`code_cold` 557→512, `code_warm` 1→512, `ocean` 330→512,
`math_long` 145→1024, `prefill_2k` 2230→16, `prefill_10k` 11315→16):

| Run / Config | VRAM slots | Pin (s) | `code_cold` | `code_warm` | `ocean` | `math_long` | **4-Prompt Mean** | `pp 557 / 2K / 10K` | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline (`INT=2, STREAM=2, CE=0`) | 1,781 | 22.2 | 17.81 (73.0%) | 18.65 (73.5%) | 18.04 (73.7%) | 21.60 (76.4%) | **19.03** | 111.7 / 296.5 / 679.9 | `21/43` GPU-local; old pin was 152.5 s |
| P2 + No-Stream (`INT=3, STREAM=0`) | 1,782 | 21.5 | 17.51 (69.9%) | 18.79 (72.3%) | 17.68 (69.9%) | 22.22 (73.4%) | **19.05** | 131.4 / 295.4 / 684.0 | `43/43` GPU-local; +17.6% `pp 557` |
| P2 + `LAZY`, `PF=1,1,1,1`, `RO=1` (no peers) | 1,782 | 21.6 | 17.77 (73.1%) | 20.44 (71.8%) | 17.72 (73.3%) | 22.07 (77.0%) | **19.50** (+2.5%) | 127.1 / 299.1 / 688.4 | 0 timeouts; prefetch alone +2.5% |
| P2 + `EAGER`, `CE=2`, `PF=2,1,1,2`, `SMART` | 1,700 | 22.4 | 18.28 (75.2%) | 21.23 (75.1%) | 18.04 (76.1%) | 23.39 (79.0%) | **20.24** (+6.4%) | 130.2 / 291.2 / 680.0 | -82 VRAM slots (`CUDA0` 273 MiB free) |
| P2 + `LAZY`, `PF=2,1,1,2`, `RO=1`, `BP=1`, SM peers | 1,782 | 21.8 | 18.41 (74.3%) | 20.00 (74.0%) | 19.17 (76.2%) | 23.42 (78.9%) | **20.25** (+6.4%) | 130.1 / 287.1 / 684.0 | 0 timeouts; 311–343 MiB free |
| P2 + `LAZY`, `PF=2,1,1,2`, `RO=1`, `T2=4`, `BP=2`, `LEND=1`, `RECENT=28` | 1,782 | 21.2 | 17.84 (75.0%) | 21.28 (75.2%) | 19.47 (77.3%) | 23.47 (79.6%) | **20.52** (20.87 wgt) | 131.5 / 295.5 / 684.2 | `88.90 ms/rnd`, `1.289 ms` CPU/call |
| P2 + `LAZY` + **`DS4_EXL3_LEND=3` (`+ring+fixed`)**, `RECENT=28` | **2,031** | 21.6 | **20.10** (75.5%) | 19.44 (78.7%) | 18.42 (75.5%) | **23.89** (80.0%) | **20.46** (**20.90 wgt**) | 120.0 / 293.4 / 680.9 | **+249 static slots** (`619→868`); `87.29 ms/rnd` (`1r: 65.7 ms`, `2r: 92.9 ms`) |
| **Winner (active): P2 + `LAZY` + `DS4_EXL3_LEND=3` + `DS4_RECENT=32`** | **2,031** | **21.5** | **18.72** (76.7%) | **19.61** (79.1%) | **19.20** (78.4%) | **23.88** (80.2%) | **20.35** (20.81 wgt) | 119.8 / 288.6 / 680.5 | **Active in `maya-ds4-1214-1m-rampin.json`! `78.60%` mean hit (+4.45 pp), `1.187 ms` CPU/call (-9.5%), `81.68 ms/rnd` (`2r: 90.8 ms`, `3r: 110.9 ms`, `4r: 125.6 ms`, `5r: 129.7 ms`); `DS4_CHECK_LEND=1` + `MAYA_DS4_LOAD_CHECKS=1` verified bit-exact, `VmSwap: 0 kB`** |

#### `DS4_EXL3_LEND=2` / `3` — Reclaiming Permanent Prefill Ring & Fixed Buffers (+249 VRAM Expert Slots)
- Previously under `DS4_EXL3_LEND=1`, both the prefill staging ring `c.ring` (`DS4_RING_MB=320,384,384,320` = `1.41 GB`) and the fixed part-1 chunk slabs `c.own` (`~1.4 GB` across 4 GPUs) remained permanently allocated and 100% idle during decode.
- `DS4_EXL3_LEND=3` folds both `c.ring` and `c.own` into the existing `Dev::tail` lend/borrow region (vision automatically switches to `kVisTail`), expanding decode VRAM capacity from **1,782 → 2,031 expert slots (+249 slots, +14.0%)** while keeping the exact same `8,384`-token prefill chunk, `24/28/28/24` ring, and non-lent prefill slot floor (`n_main`):
  - `CUDA0`: `560 → 626` (+66), `CUDA1` (8 GB): `325 → 385` (+60), `CUDA2` (8 GB): `305 → 368` (+63), `CUDA3`: `592 → 652` (+60).
- With +60–66 extra slots per GPU, `DS4_RECENT=32` (which previously starved `CUDA2` at `LEND=1`) now leaves **708 permanent static slots** (+89 more than `LEND=1` had at `RECENT=28`) plus **1,280 dynamic recent slots** (32/layer), raising mean VRAM hit to **78.60%** (80.2% on `math_long`), cutting CPU-lane call time by **-9.5%** (`1.312 → 1.187 ms/call`), and lowering verification round latency to **81.68 ms/round** (`2r: 90.8 ms`, `3r: 110.9 ms`, `4r: 125.6 ms`, `5r: 129.7 ms`).
- Tested and kept at default: `MAYA_DS4_DRAFT_VRAM=48` on top of `LEND=3` (`2,009` slots, `78.05%` hit, `20.61` weighted tok/s) traded 22 trunk slots on `CUDA0` for 48 drafter slots and scored slightly below `MAYA_DS4_DRAFT_VRAM=32`.

Rejected / superseded variants from the sweep:
- `DS4_AHEAD_EXTRA=4` (widening lookahead from top-8 to top-12): lifted `in ahead` recall (`64% → 79%`) but diluted top candidate precision (`51.5% → 40.4%`) and reduced saved CPU units (`12.5% → 11.1%`); keep default `0`.
- `DS4_EXL3_STREAM_CE=1/2` under `CUDA_MODULE_LOADING=LAZY`: `x3s_ce_th` polling `cudaEventQuery` deadlocks against spinning GPU wait kernels under NVIDIA's lazy module loader; guarded in code to require `EAGER`. Under `EAGER`, `CE=2` + `SMART` tail reached 20.24 mean but lost 82 VRAM slots and was outperformed by the `LAZY` + `READY_ONLY=1` + `BP=2` winner (`20.52`).
- Unthrottled prefetch (`BACKPRESSURE=0`): piled up FIFO transfers on `OD.cst`, dropping ready rate to 16–33% and stalling `code_warm`/`ocean` (`18.63` mean); fixed by `BACKPRESSURE=2` + `READY_ONLY=1`.
