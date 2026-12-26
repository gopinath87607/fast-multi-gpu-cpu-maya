# Documentation Index (`fast-multi-gpu-cpu-maya`)

> Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607)) — [`gopinath87607/fast-multi-gpu-cpu-maya`](https://github.com/gopinath87607/fast-multi-gpu-cpu-maya)

Complete guide to every architecture doc, optimization log, benchmark report, and progress chart in `docs/`.

---

## Engine Guides & Model Documentation

### DeepSeek-V4.1-Flash (`maya-ds4`)
| Document | Topic |
| --- | --- |
| [DS4-WORK.md](DS4-WORK.md) | Master work log: flags, env vars, benchmarks, dead ends, and EXL3 streaming results |
| [DS4-SPEED-OPT.md](DS4-SPEED-OPT.md) | End-to-end DS4 speed optimization log and tuning progression |
| [DS4-EXPERT-CACHE-PREFETCH.md](DS4-EXPERT-CACHE-PREFETCH.md) | GPU-NUMA pinning, ping-pong Copy Engine prefetch, parallel startup pin, and 1M cache tuning |
| [PREFILL-FIX.md](PREFILL-FIX.md) | 1M prefill profile fix, Engram scale-table pinning, and RAM-pinned fast launcher results |
| [PREFILL-PROGRESS.md](PREFILL-PROGRESS.md) | Prefill throughput progression notes (paired with [prefill-progress.svg](prefill-progress.svg)) |
| [DS4-SPECULATION.md](DS4-SPECULATION.md) | Speculative decoding evaluation (DSpark, Suffix lookup, DFly2) |
| [ds4-exl3-packs.md](ds4-exl3-packs.md) | EXL3 pack format, layout, and conversion |
| [ds4-draft-timing.md](ds4-draft-timing.md) | DSpark drafter timing and confidence-floor tuning notes |
| [ds4-skip-unpicked.md](ds4-skip-unpicked.md) | Skipping unpicked experts during prompt prefill |
| [DS4_CPU_LANE_ORDER.md](DS4_CPU_LANE_ORDER.md) | CPU lane ordering and dual-socket core placement |
| [DS4_PROFILE_REFRESH.md](DS4_PROFILE_REFRESH.md) | Refreshing and freezing expert heat profiles |

### DeepSeek DFly2 Porting Notes (`M1`–`M4`)
| Document | Topic |
| --- | --- |
| [DFLY2-PORT.md](DFLY2-PORT.md) | DFly2 drafter port overview and status |
| [DFLY2-HOOKS.md](DFLY2-HOOKS.md) | Target-context capture hooks and tensor contract |
| [DFLY2-REF.md](DFLY2-REF.md) | Reference implementation notes and validation |
| [M1-IMPLEMENTATION.md](M1-IMPLEMENTATION.md) | Milestone 1: target-context capture and dump |
| [M2-IMPLEMENTATION.md](M2-IMPLEMENTATION.md) | Milestone 2: DFly2 pack loader and stage weights |
| [M3-IMPLEMENTATION.md](M3-IMPLEMENTATION.md) | Milestone 3: DFly2 forward trace and parity checks |
| [M4-IMPLEMENTATION.md](M4-IMPLEMENTATION.md) | Milestone 4: live speculative decoding integration |
| [M4-RESULTS.md](M4-RESULTS.md) | Milestone 4 benchmark results and comparison vs DSpark |

### Hy4.1-Flash (`maya-hy4`)
| Document | Topic |
| --- | --- |
| [HY4.md](HY4.md) | Hy4.1-Flash-Abliterated `Mix-256G` (`maya-hy4`) 1M context, 100% unified lend/borrow, direct anon 2 MiB THP RAM-pin, SSD-Engram `io_uring` (`677–731 tok/s` prefill), TC/Flash attention, vision & DFly2.1 |

### Mistral 5 NemoChonk (`strata-nemochonk`)
| Document | Topic |
| --- | --- |
| [NEMOCHONK.md](NEMOCHONK.md) | Native CUDA + AVX-2 engine guide for Nano-95B, Flash-422B, and TernaryNet T-NemoChonk-422B GGUF (1M DSA, Lend & Borrow, DFlash2, MTP, NUMA, Vision) |
| [NEMOCHONK-PROGRESS.md](NEMOCHONK-PROGRESS.md) | Nano-95B 1M prefill, mixed concurrency, Waves 1–6, DFlash2, MTP & resource progress map |
| [NEMOCHONK-FLASH-PROGRESS.md](NEMOCHONK-FLASH-PROGRESS.md) | Flash-422B 1M architecture/layer map, GPU ordering, prefill/decode/mixed tuning, Mistral vLLM research, and rejected experiments |
| [NEMOSAND.md](NEMOSAND.md) | NemoSand cross-model Engram graft (DeepSeek-V4.1 Engram tables on NemoChonk) |

### Meta Muse-Glimmer 1.5 30B (`strata-glimmer`)
| Document | Topic |
| --- | --- |
| [GLIMMER.md](GLIMMER.md) | `strata-glimmer` 1–8 GPU DP minimax layer split, DFlash-2 & `llama.cpp` KV (`f16`..`q4_0`) / `0.5M`–`832K` split benchmarks |

---

## EXL3, HIP & Backend Internals

| Document | Topic |
| --- | --- |
| [EXL3-HELPER.md](EXL3-HELPER.md) | EXL3 helper notes and kernel layout |
| [EXL3_HIP.md](EXL3_HIP.md) | EXL3 on AMD HIP |
| [EXL3_HIP_SCALAR_ROWS.md](EXL3_HIP_SCALAR_ROWS.md) | Scalar row paths for EXL3 HIP |
| [EXL3_RDNA4.md](EXL3_RDNA4.md) | EXL3 tuning for RDNA4 |

---

## APIs, Prompt Formats & Benchmark Reports

| Document / Chart | Topic |
| --- | --- |
| [deepseek-prompt-format.md](deepseek-prompt-format.md) | DeepSeek-V4.1 prompt formatting & structured tool-call protocol |
| [RESPONSES.md](RESPONSES.md) | OpenAI Responses API notes |
| [benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md](benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md) | Full `512 -> 256K` 2× RTX 3090 (`PL 280W`) NemoChonk-Nano-95B benchmark report |
| [prefill-progress.svg](prefill-progress.svg) | DeepSeek-V4.1 prefill optimization progress chart |
| [nemochonk-progress.svg](nemochonk-progress.svg) | NemoChonk-Nano-95B 1M optimization progress chart |
| [nemochonk-flash-progress.svg](nemochonk-flash-progress.svg) | NemoChonk-Flash-422B 1M optimization progress chart |
