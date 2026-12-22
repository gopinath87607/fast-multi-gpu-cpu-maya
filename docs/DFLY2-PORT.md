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

## Round 1 progress

- `tools/ds4/dfly2_pack.py` builds a DFly2-augmented copy of a pack without copying target weights:
  it keeps the target `model_dir`/tensors, adds the DFly2 GGUF as one extra pack file, and writes
  1,258 `dfly2.*` tensor rows in engine role naming under `dfly2.stage.N.` (94 GGUF tensors; the 9
  MXFP4 expert stacks split into 128 experts each, `wo_a` split into its 8 slices, torch-order
  shapes, offsets into the GGUF), plus `dfly2.*` config keys (including `dfly2.mask_token_id`)
  parsed from the GGUF.  Verified with `maya-ds4 --pack <new> --pack-info`: the target pack loads
  as before (40 layers, 3 DSpark blocks) and all DFly2 rows resolve; the last row ends exactly at
  the GGUF's 8,097,658,080-byte size.  Generated pack:
  `/mnt/nvme/DeepSeek-V4.1-Flash-1214-2.9bpw/maya-ds4-dfly2` (13 MB metadata; references the
  target shards and `/mnt/nvme/mxxm/DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf`).
- `tools/ds4/dfly2_ref.py` + `docs/DFLY2-REF.md`: standalone NumPy DFly2 forward, validated
  against llmx's tiny golden (drafts/prev tokens all match; worst logit error 5.0e-7) and against
  the real GGUF (94/94 tensors parse; F32/F16/Q8_0/BF16/MXFP4 decode; synthetic 6-row forward
  finite).  `python3 tools/ds4/dfly2_ref.py self-test` passes.
- `docs/DFLY2-HOOKS.md`: code-grounded engine integration plan.  Key facts: target layers
  28/32/36 have window rings (528 B/row) and read shared KV source layer 20 (`srcs[3].ckv`,
  288 B/row), but their **indexer picks are transient scratch today** — a 3x16x512-int ring plus
  hooks in `attn_sel`/`layer_chunk` is needed; DFly2's final-normed `prev_hidden` is transient in
  `head_rows_dev`, so a 20 KB capture is needed; weights reuse existing `mat`/`mat_bf16`/`f32`/
  `expert_layout_mx` loaders (no new quant kernel); stages can reuse `layer()` for HC/MoE/grouped
  output with one `attn_core` branch and new small kernels for fusion (`~15 LOC`), target ckv→BF16
  rows (`~35 LOC`), and serial correction (`~120-160 LOC`); recommended placement is CUDA0
  (reusing DSpark's freed dense/VRAM slots; 7.2 GB experts need a `DS4_DFLY2_VRAM` cap); first
  code change M1 is config + target-context capture + `DS4_DFLY2_DUMP` (no drafts yet).  Main
  speed risk is correction/head serial latency (est. +10-20 ms/round); 1214 acceptance unmeasured.
- Side experiment against the current DSpark config: a DSpark **MXFP4** drafter (8 GB) was mapped
  into a pack copy with `tools/ds4/dspark_pack.py` and loaded (mixed MXFP4 MTP supported; `wo_a`
  slices must be `.weight` rows).  It was slower than the 2-bit DSpark: greedy code+ocean mean
  18.55 vs 18.71 and temp-1.0 code 17.45 vs 18.37 (hit 0.629 vs 0.665, CPU 37.2%), because the
  larger drafter takes more VRAM/CPU slots.  Rejected; the 2-bit pack stays.  (Test artifacts
  removed; tool kept for future drafter-precision checks.)

## Round 2 progress (M1 implemented and validated)

M1 is in the tree: `src/ds4/ds4_model.hpp`, `src/ds4/ds4_model.cu`, `src/ds4/ds4_main.cpp`.
No DFly2 weights are loaded and no DFly2 drafting happens yet; DSpark still loads as before and
the effective decode spec is forced off under `--drafter dfly2` so the target runs plain steps.

- **Option/config**: `--drafter dspark|dfly2|off`; `Options::dfly2`; `Geo::from` parses `dfly2.*`
  and `Impl::load` validates 3 stages, block 6, target layers 28/32/36, ratio-1 targets that own
  their indexer and share one KV source.  `--drafter dfly2` refuses `--parallel`, pool, TP groups
  containing a target layer, and `--spec-eval`/`--sampler-test` for now.
- **Capture**: target-layer picks are copied after the indexer `topk` into a per-target-device
  `[3][16][topk_stride]` int ring in both `attn_sel` (decode windows) and `layer_chunk` (prompt
  chunks).  The final-normed hidden row is copied from the head device's `d.x` into
  `df_prev_hidden` in `forward` (last row of a plain/prompt window), `forward_chunks` (prompt final
  rows) and `verify` (kept row `m`).  `reset`, `restore` and `slot_load` invalidate the state.
- **Dump**: `DS4_DFLY2_DUMP=<file>` writes the latest valid context.  Layout (little endian, 92-byte
  header): `magic[8]="DFLY2D1\0"`; `u32 version=1, stages=3, dim, ix_topk, targets[3], reserved`;
  `i64 anchor, hidden_row, picks_row[3]`; `u32 npicks[3]`; `f32 prev_hidden[dim]`; then
  `i32 picks[npicks[st]]` per stage.  Picks are positions in the shared target KV source;
  `npicks = min(ix_topk, anchor)`.  `tools/ds4/dfly2_dump.py` validates magic/shapes, anchor =
  hidden_row+1, npicks, pick ranges/uniqueness and finite hidden.  Window rows and ckv decoding
  are the next dump extension (needed to feed the full `dfly2_ref.py` forward).
- **Validation**: with the active 1M config switched to the DFly2 pack and `--drafter dfly2`,
  short (14-token prompt + 32 greedy tokens) and long (140-token prompt + 32 tokens, prompt-chunk
  path) requests produced **token-identical content** to the normal path.  Dumps validated:
  short anchor=45/hidden_row=44/npicks=45; long anchor=171/npicks=171, unique picks in range,
  finite 5120-d hidden.  Evidence: `benchmarks/ds4-1m/dfly2/` (`m1-dump-long.bin`,
  `m1-dump-long.txt`, baseline/DFly2 response JSONs, `m1_req.py`).  The active server was restored
  on the original 2-bit DSpark 1M config and is healthy.

## Round 3 progress (M2 weights + placement implemented)

M2 is in `src/ds4/ds4_model.cu` / `ds4_main.cpp` (details in `docs/M2-IMPLEMENTATION.md`):

- `--drafter dfly2` sets `o.dspark=false` (`n_mtp=0`), appends 3 stage layers (40-42,
  `dfly2.stage.N.*`, `l.dfly2/l.mtp`, 128 experts x 3 active, ratio 0) and loads all 1,258
  DFly2 rows: stage dense 532.3 MB, fusion/correction/output_norm globals 340.7 MB, MXFP4 experts
  7.22 GB (18.80 MB each).  Every expected tensor name/dtype/shape is validated up front.
- Placement: stages + globals on **CUDA0**; `DS4_DFLY2_VRAM` caps experts per stage (default 20 =
  60 slots, ~1.1 GB); the rest stay on the CPU lane in place from the DFly2 GGUF; the active
  config's `DS4_DRAFT_VRAM=32` is ignored with a log line in DFly2 mode.  A 132.4 MB head-GPU
  reserve keeps target VRAM placement close to the DSpark baseline (`DS4_DFLY2_KEEP_PLACEMENT=0`
  disables).
- Profile safety: `prof`/`rcnt` cover `L.size()` rows; a 43-row profile loads target rows 0-39 and
  preserves rows 40-42 so saving never shrinks/zeroes the shared profile.
- DSpark from the same DFly2-augmented pack still loads its 3 `mtp.*` blocks, places identically
  and produces **token-identical** output to the original baseline.

Validation (evidence in `benchmarks/ds4-1m/dfly2/m2-*`):

- `--drafter dfly2` loads and runs (`rc=0`); M1 capture/dump still works (`anchor=21`, npicks=21,
  picks unique/in range, hidden finite).  Load logs report all bytes/caps/stages.
- DSpark from the DFly2 pack: server response token-identical to baseline; CUDA0 placement
  weights 1.77 GB / experts 7.72 GB (298 slots), same as baseline.
- Profile save with a non-readonly copy: file stays 66,048 bytes, non-target rows 40-42 unchanged,
  target rows updated.
- Caveat: DFly2 mode's **target tokens differ from the DSpark baseline** when DFly2 weights are
  loaded, because the target's expert VRAM placement shifts (CUDA0 target slots 298 -> 257;
  CUDA3 194 -> 192; CUDA1/2 unchanged).  Engine answers can move slightly when expert placement
  moves; this is not a target code change.  For the M5 performance A/B, compare DFly2 drafting
  against a no-draft run with the same stages/weights loaded (matched placement), and also report
  the DSpark baseline.
- Server restored on original fastest 1M DSpark config; normal path response still token-identical
  to baseline.

## Round 4 progress (M3 forward stages implemented and checked against reference)

M3 is in `src/ds4/ds4_model.cu` / `ds4_model.hpp` / `ds4_main.cpp` (details in
`docs/M3-IMPLEMENTATION.md`):

- Probe entry: `DS4_DFLY2_PROBE=<anchor_token> DS4_DFLY2_PROBE_DIR=<dir>` in the CLI `--ids` path
  (after prompt feed, before decode; requires `--drafter dfly2`); does not advance pos/tokens,
  write target rings/ckv/logits, or change target state (restores stats/heat/profile rows).
- Context: copies target layers 28/32/36 rings to CUDA0, row `A-1` picks, head `prev_hidden`,
  anchor/mask target embedding rows; builds positions `A..A+5`.
- Forward: fusion (`enorm`/`hnorm`/`eh_proj`/`gate` add to anchor HC streams), 3 stages through
  `layer()` with new `dfly2_attn_core` (non-causal sparse attention over window rows + picked
  source-20 ckv rows + block keys, `freqs_comp`, `quant=0` inverse rope, grouped wo_a/wo_b, HC
  MoE 128x3, HC), output norm.  Block keys are BF16 (`kKvBf16`), window/picked rows are exact
  FP8/FP4 values; this is the one documented numerical approximation.
- Trace dump: `meta.json` + raw arrays per stage (`ctx_latent`, `ctx_index`, `attn_out`,
  `moe_picks`, `ffn_out`, `collapsed`, `block_input`, `draft_hidden`, embed/prev rows) and
  `tools/ds4/dfly2_trace.py` compares against `dfly2_ref.draft()` on the real 8.1 GB GGUF.

Validation (`benchmarks/ds4-1m/dfly2/m3-*`):

- A=14 (14-token prompt): all 18/18 MoE picks equal per stage; trace rel-RMS 0.3%-1.7%
  (`attn_out` 0.8%/1.2%/0.6%, `ffn_out` 1.4%/1.7%/0.5%, `collapsed` 1.0%/1.3%/0.5%,
  `draft_hidden` 0.78%); **PASS**.  Probe stages ~74/6.9/3.9 ms (first call cold; no timing
  claim).
- A=300 (300-token prompt, wrapped window nwin=128, npicks=300): `draft_hidden` still matches
  (rel-RMS 0.66%), all stage-1/2 picks 18/18 and stage-0 17/18; one stage-0 MoE pick flipped at
  one row from BF16 block-key rounding (`ffn_out.0` rel-RMS 6.3%, others <=1.7%).  Exact F32 block
  keys remain an optional M3b refinement if end-to-end acceptance needs it.
- Probe logs, trace directories and comparator outputs saved under `benchmarks/ds4-1m/dfly2/`.
  Active 1M DSpark server restored and healthy.

## Round 5 (M4) result

M4 (correction + target head + `Model::draft`) is implemented and validated; full measurements and
the verdict are in `docs/M4-RESULTS.md`.  In short: DFly2 drafts correctly (correction bypass drops
acceptance to 7.8%; corrected 35.1%), but on this **1214** target the base-trained DFly2 accepts
less than native DSpark on code/ocean (35.1% vs 39.9% drafts; 2.62 vs 2.93 tokens/round) and long
prompts (57.5% vs 79.4%; 3.71 vs 4.85), while drafting costs 39-52 ms vs 8-12 ms.  Production
greedy: DSpark 18.88 vs DFly2 depth1 14.71 / depth5 10.21.  DSpark 1M remains the best running
config; beating it would need a DFly2 drafter retrained on 1214.
