# Documentation Index (`fast-multi-gpu-cpu-maya`)

| Document | Topic |
| --- | --- |
| [DS4-WORK.md](DS4-WORK.md) | Full work log: flags, env vars, benchmarks, dead ends, and Dec 2026 EXL3 streaming results |
| [PREFILL-FIX.md](PREFILL-FIX.md) | 1M prefill profile fix, Engram scale-table pinning, and RAM-pinned fast launcher results |
| [NEMOCHONK.md](NEMOCHONK.md) | Mistral 5 NemoChonk-Nano-95B / Flash-422B native CUDA + AVX-2 engine, 1M DSA, Lend & Borrow, and NUMA guide |
| [NEMOCHONK-FLASH-PROGRESS.md](NEMOCHONK-FLASH-PROGRESS.md) | Flash-422B 1M architecture/layer map, placement, prefill/decode/mixed tuning, Mistral vLLM research, rejected experiments and resources |
| [HY4.md](HY4.md) | Hy4.1-Flash-Abliterated `Mix-256G` (`maya-hy4`) 1M context, direct anon 2 MiB THP RAM-pin, zero-copy 4-GPU parallel prefill, peer-GPU decode, vision & DFly2.1 |
| [GLIMMER.md](GLIMMER.md) | Meta Muse-Glimmer 1.5 30B (`strata-glimmer`) 1–8 GPU DP partition & `llama.cpp` KV (`f16`..`q4_0`) / `0.5M`–`832K` split benchmarks |
| [ds4-exl3-packs.md](ds4-exl3-packs.md) | EXL3 pack format, layout, and conversion |
| [ds4-draft-timing.md](ds4-draft-timing.md) | DSpark drafter timing and tuning notes |
| [ds4-skip-unpicked.md](ds4-skip-unpicked.md) | Skipping unpicked experts during prefill |
| [DS4_CPU_LANE_ORDER.md](DS4_CPU_LANE_ORDER.md) | CPU lane ordering and core placement |
| [DS4_PROFILE_REFRESH.md](DS4_PROFILE_REFRESH.md) | Refreshing expert heat profiles |
| [EXL3-HELPER.md](EXL3-HELPER.md) | EXL3 helper notes |
| [EXL3_HIP.md](EXL3_HIP.md) | EXL3 on AMD HIP |
| [EXL3_HIP_SCALAR_ROWS.md](EXL3_HIP_SCALAR_ROWS.md) | Scalar row paths for EXL3 HIP |
| [EXL3_RDNA4.md](EXL3_RDNA4.md) | EXL3 tuning for RDNA4 |
| [deepseek-prompt-format.md](deepseek-prompt-format.md) | DeepSeek-V4.1 prompt formatting & tool-call protocol |
| [RESPONSES.md](RESPONSES.md) | OpenAI Responses API notes |
