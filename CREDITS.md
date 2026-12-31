# Credits & Attribution

## Primary author, owner & benchmark credit

**Gopi** — GitHub [**@gopinath87607**](https://github.com/gopinath87607)

- Repository: [`gopinath87607/fast-multi-gpu-cpu-maya`](https://github.com/gopinath87607/fast-multi-gpu-cpu-maya)
- Copyright © 2026 Gopi (`gopinath87607`) and the fast-multi-gpu-cpu-maya contributors — MIT License (see `LICENSE`)

All work in this repository — including engine development, heterogeneous multi-GPU/NUMA scheduling, quantized
CPU/GPU kernels, DeepSeek-V4.1-Flash and Mistral 5 NemoChonk optimizations, MTP/DFlash2 research, concurrency
scheduling, resource tuning, benchmark harnesses, measured benchmark numbers, and progress graphs — was performed
and credited to **Gopi (`@gopinath87607`)**.

### Canonical credit / citation

```text
Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
```

GitHub citation metadata is in [`CITATION.cff`](CITATION.cff); agent/contributor rules are in [`AGENTS.md`](AGENTS.md).

## Upstream & third-party credit (preserved)

Foundational components, formats, and tooling are credited to their respective authors:

- [Project Maya](https://github.com/mw00/project-maya) — Peasant Smith and contributors
- [Strata](https://github.com/Niko1221/Strata) — Niko1221 and contributors
- [exllamav3](https://github.com/turboderp-org/exllamav3) — turboderp (EXL3 CPU vector kernels)
- [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) — ggml/llama.cpp authors (GGUF/IQ/MMQ/CPU kernels)
- [LocalMaxxer](https://github.com/LocalMaxxer/LocalMaxxer) — MIT License (inspiration for draft-head shortlisting, pruned Markov rescoring, HUSH NVMe gating, sharded LRU, FP16 mailbox/writeback, DDR-saturation thread tuning, AVX-2 LUT/`IQ2_XXS` kernels, `.ltd` DFlash-2 self-training, `O_DIRECT` page-cache-free NVMe I/O, and 5-tier hybrid Radix KV/SSM caching with ancestor superseding)
- [NimbleChonk](https://github.com/hamb1y/nimblechonk) — BSD-3-Clause License & **ChonkStream** (MIT License) (inspiration for `L2::evict_first` PTX weight-streaming hints, certified lossless 12.25 bpw two-plane BF16 `head2` with plane-H upper-bound argmax certification, cross-layer `RoutePred` `WMP1`/online expert prefetching, async EMA/IDF `TopicPrior` `NCTOPIC1`, RHT-128 NVFP4 GDP quantization, zero-VRAM host CPU Pixtral vision encoding, semantic JSON tool-call canonicalization, 1-turn `radix-turn-rewind`, and CRC32C checkpoint identity verification)
- [HorizonKV (`ashhart/HKV`)](https://github.com/ashhart/HKV) — Copyright © 2026 Ash Hart, MIT License (Randomized Fast Walsh-Hadamard Transform `RHT-128/256/512` + optimal Gaussian Lloyd-Max 2/3/4-bit KV quantization `WHT-4` across `strata-nemochonk`, `maya-hy4`, and `strata-glimmer`; Absorbed MLA Zero-Drop Latent Moment Residual in `maya-ds4`; Theorem 2b Certified Moment-Box Residuals and 4-part sign-split QBox interval bounds)
- Model weights (e.g., Mistral 5 NemoChonk Preview / DFlash2) remain under their own upstream licenses and are not
  claimed as original work of this repository.
