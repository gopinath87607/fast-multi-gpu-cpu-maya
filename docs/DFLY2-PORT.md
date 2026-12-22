# DFly2 integration into the DS4 engine

Goal (active): port Tencent AngelSpec's **DFly2** drafter for DeepSeek-V4.1-Flash into
`maya-ds4`, with MoE/page-cache offload, benchmark it against the current 1M 2.9bpw DSpark config,
and keep the faster verified setup.  DFly2 is the only released method that beats DSpark on
DeepSeek-V4.1-Flash acceptance (4.12/3.88 vs 3.81/3.51 general, 4.06/3.75 vs 3.35/3.08 agentic).

## Acquired

- Drafter: `/mnt/nvme/mxxm/DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf` (8,097,658,080 bytes,
  matches `mxxm-t/DeepSeek-V4.1-Flash-DFly2-GGUF`; 94 tensors, 66 metadata keys).
- Reference: `llmx` 0.3.0 (downloaded binary + source in `/tmp/llmx`), `docs/SPECULATIVE.md` §12,
  `tools/dfly2_reference.py` (NumPy forward, checked against AngelSpec `e02ea36` to 2.5e-6),
  and `src/model/arch/deepseek4/dspark.hpp` runtime.
- Current DSpark pack metadata: 40 target layers, DSpark blocks 3 (`mtp.0-2`), block size 5,
  target layers 37/38/39, Markov rank 256, 128 experts / 3 active, EXL3 expert weights.

## DFly2 geometry (from the GGUF)

| Field | Value |
|---|---|
| kind / stages | `dfly2`; 3 stages (`blk.0-2`), block size **6** (anchor + 5 drafts) |
| target layers | **28, 32, 36** (`target_kv_layers` = `target_index_layers`) |
| hidden / heads | 5120; 64 heads, 1 KV head, head_dim 512, rope 64 (YaRN, base 160000) |
| experts | 128 routed, 3 active, FF 2304, scale 1.5, shared 1; stage experts are MXFP4 |
| attention | non-causal block attention; no own KV; reads each target layer's window rows
  (128) + compressed latents at that layer's picks (512) + the block's latent rows |
| mHC | 4 streams, Sinkhorn 20, single pass; fusion from anchor + target final-normed hidden |
| correction | serial per draft: SwiGLU + sparse read over last stage context + gated causal block read |
| head | shares target embedding/output head; no Markov/confidence head |
| tensors | 9 MXFP4 expert stacks, 33 Q8_0, 48 F32, 4 BF16; 94 total; embedding/head not in GGUF |

## Why llmx is not the vehicle here

`llmx` can run DFly2 with `--drafter`, and with `--cpu-moe`/`--n-cpu-moe`/`--expert-cache` host/disk
expert tiers, but it needs the target's GGUF (`mxxm-t/DeepSeek-V4.1-Flash-1214-GGUF`, 403 GB).
Our host has 247 GiB RAM + 40 GB VRAM and 423 GB free on the SATA root disk (27 GB NVMe), and the
experts alone are 268.95 GiB; it does not fit cleanly, would sit on an HDD, and llmx's own DFly2
card says its speed work is still open.  So the experiment has to run against our EXL3 2.9bpw target
inside the DS4 engine, which already has the MoE page-cache offload and DSpark verify windows.

## Integration phases

1. **Sidecar weights + config** (`mtp.*`/`dfly2.*` in a pack or a separate GGUF reader):
   load the 94 DFly2 tensors (Q8_0/F32/BF16/MXFP4) and config; target embedding/head stay shared.
2. **Target hooks**: capture at target layers 28/32/36, per verified row, the window rows,
   compressed KV latents at indexer picks, and the final normed hidden before the anchor.  The
   engine already caches compressed KV/indexer picks per target layer and target taps for
   DSpark (37/38/39); this extends the capture to 28/32/36 and exposes it to the draft path.
3. **Draft forward**: block-6 fusion, 3 mHC stages with sparse target-context attention (window +
   picks + block rows), grouped output, 128x3 MoE; final norm; serial correction (SwiGLU + sparse
   read + gated causal block read).  Reuse DSpark HC/MoE/grouped-output kernels where layouts match;
   new kernels for target-context attention and correction.
4. **Decode integration**: draft 5 tokens/block, map to the existing `verify` window; add a drafter
   mode (`--drafter dfly2`) and cost-aware window; fall back to DSpark if DFly2 is absent or loses
   acceptance; benchmark at temp 0 and 1.0 on code/ocean and long/repeat prompts.

Risks: drafter was trained on base DeepSeek-V4.1-Flash, not 1214 (acceptance on our target is
unmeasured); EXL3 compressed-latent/KV layout must match what DFly2 expects; target-context reads
and the serial correction add draft latency on a CPU-lane-bound setup; 8 GB Q8_0 drafter VRAM/RAM
cost.  No speed claim until step 4 is measured against the current ~19 tok/s DSpark config.
