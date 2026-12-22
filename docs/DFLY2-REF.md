# DFly2 NumPy reference

Standalone NumPy forward for the DeepSeek-V4.1-Flash **DFly2** drafter (`dflash`, block 6,
3 stages, target layers 28/32/36, 94 tensors).  It is the oracle for the engine port described in
[DFLY2-PORT.md](DFLY2-PORT.md): the math follows llmx `docs/SPECULATIVE.md` section 12 and
`/tmp/llmx/tools/dfly2_reference.py`, implemented independently in
[`tools/ds4/dfly2_ref.py`](../tools/ds4/dfly2_ref.py) without torch.

No engine code was changed.  Validation scratch and saved logs are in `/tmp/dfly2-ref/`.

## What it computes

The forward implements the block exactly as the llmx reference does:

- **Block input** `[anchor, 5 x mask_id]`; slot 0 gets
  `token_embd(anchor) + fusion.gate * fusion.eh_proj([enorm(anchor); hnorm(prev_hidden)])`,
  slots 1..5 get `token_embd(mask_id)`.
- **Three stages** (`blk.0..2`), each a trunk block with mHC of 4:
  attention reads the copies collapsed by the previous pre weights (block input for stage 0) and
  the feed-forward reads the post-attention copies collapsed by the attention's pre weights; the
  last collapse goes through `output_norm`.  Sinkhorn runs the reference's row-then-column
  normalisation for 20 iterations.
- **Attention per stage**: latent MQA (1 KV head) non-causal over all 6 block rows,
  reading `ctx_latent[i]` (window rows + pool rows, already roped by the target) followed by the
  block's own latent rows; per-head `attn_sinks`; then inverse rope, grouped low-rank output
  (`o_groups=8`, `o_lora=1024`), and shared up-projection.
- **MoE**: 128 experts / 3 active, `sqrt(softplus)` scores, `exp_probs_b.bias` added for the
  choice only, selected scores renormalised and multiplied by `route_scale=1.5`, gate clamped
  above at `swiglu_limit` and up clamped both sides, plus one clamped shared expert.
- **Correction**: serial over the drafts.  For slot `k`, `x = [hidden_norm(h_k); embed_norm(E(prev_k))]`;
  `h_k' = h_k + SwiGLU(x) + read(x)`, where the read is sparse attention over the last stage's
  target context (no block rows) plus a tanh-gated causal read of block keys `0..k` with
  `block_rel_bias` and `block_sinks`; then the grouped output.  `prev_0 = prev_1 = anchor` and
  `prev_k = argmax(logits[k-1])` for `k >= 2`.
- **Output**: `logits = corrected @ target_head.T`; drafts are `argmax(logits[1:])`.

Rope is DeepSeek-V4.1's YaRN over the last 64 channels at base 160000, factor 16,
original context 65536, beta fast/slow 32/1.  Norm epsilon is `1e-20` (as stored in the GGUF,
`9.99999968e-21`); `hc_eps` is `~1e-6`.

Precision: `tiny` and `npz` modes compute in **float64** by default (matching the reference);
`gguf` mode decodes and computes in **float32** by default so the 8 GB file stays small in RAM.
`--dtype float64` is available everywhere.

## How to run

Run from the repo root (`/home/gopi/strata-deepseek4`).

```bash
# 1. GGML dtype decoders / rope self-test
python3 tools/ds4/dfly2_ref.py self-test

# 2. Tiny golden: compare with committed logits/drafts, plus exact float64 oracle diff
python3 tools/ds4/dfly2_ref.py tiny \
    --golden /tmp/llmx/tests/data/deepseek41_dfly2.json \
    --oracle /tmp/llmx/tools/dfly2_reference.py

# 3. Load a dump written by this tool or by llmx tools/dfly2_reference.py
python3 tools/ds4/dfly2_ref.py npz --dir /tmp/dfly2-ref/ref-dump

# 4. Real GGUF: check all 94 tensors and print the map
python3 tools/ds4/dfly2_ref.py gguf \
    --gguf /mnt/nvme/mxxm/DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf \
    --check-only --show-map

# 5. Real GGUF + small synthetic target-side input (reduced 1024-token target)
python3 tools/ds4/dfly2_ref.py gguf \
    --gguf /mnt/nvme/mxxm/DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf \
    --dump-dir /tmp/dfly2-ref/real-synth-dump

# 6. Real GGUF + target-side inputs captured from the real target
python3 tools/ds4/dfly2_ref.py gguf \
    --gguf /mnt/nvme/mxxm/DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf \
    --inputs inputs.npz --target-npz target.npz
```

Useful flags: `tiny --dump-dir DIR`, `tiny --cases 0,4`, `--json OUT`, `gguf --synthetic-vocab N`,
`--synthetic-mask-id N`, `--mask-id N`, `--window/--pool/--picks/--anchor-pos/--synthetic-anchor`,
`gguf --compare-dir DIR`, `npz --target-npz FILE`, `--tolerance X`.

### Target-side inputs

The drafter GGUF contains **no target embedding or head**; these are always inputs:

- `inputs.npz`:
  - `anchor` — scalar int, the anchor token id
  - `positions` — `[rows]` int, block positions (at least 6; row `r` uses `positions[r]`)
  - `prev_hidden` — `[hidden]` float, target's final-normed hidden before the anchor
  - `ctx_latent.<i>` — `[context_rows, head_dim]` float, stage `i`'s target-layer context
    (window rows then pool rows, already roped)
  - `ctx_index.<i>` — `[rows, keys]` int; entries are indices into `ctx_latent.<i>` with the 6
    block latent rows appended after the context rows, or `-1` for unused.  Correction masks any
    entry `>= context_rows` (the block rows) and reads only `ctx_latent.<last>`.
- `target.npz` (or `token_embd.weight`/`output.weight` in `weights.npz`):
  - `token_embd.weight` — `[vocab, hidden]`
  - `output.weight` — `[vocab, hidden]`

Float arrays in target npz should be float16/float32/float64 (raw BF16 `uint16` is not auto-decoded).
For a real DeepSeek-V4.1-Flash target, vocab is 129280 and the mask token id from the GGUF is
128799.  `gguf` derives `mask_id` from `tokenizer.ggml.mask_token_id`; a reduced synthetic target
stub uses `mask_id = vocab - 1` (or `--mask-id`).

Dump format (`--dump-dir`): `args.json`, `inputs.npz`, trace `*.npy` (`block_input`, `attn_out.i`,
`ffn_out.i`, `collapsed.i`, `moe_picks.i`, `draft_hidden`, `corr_read`, `corrected`, `prev_tokens`,
`logits`, `drafts`), plus `weights.npz` in `tiny`/`npz` modes and `target.npz` in `gguf` mode.
The `tiny` dump matches llmx `dfly2_reference.py OUT_DIR` exactly.

## Validation results

### Tiny golden (`tests/data/deepseek41_dfly2.json`)

`tiny` reconstructs the seeded weights (`tiny_state`), target embedding/head, the 6-row cases and
the runtime-shaped paired 128-window/128-pool cases; the trunk embed/head are rebuilt from
`deepseek41_reference.json`'s seed.  Our weights, inputs, `ctx_index`, and trunk embed/head match
the reference fixture with **max |d| = 0** and `ctx_index` equal.

| case | max abs logits (all rows) | max abs logits (draft rows) | drafts | prev tokens | least draft margin (ours / golden) | vs float64 oracle logits |
|---|---:|---:|---|---|---|---:|
| case 0 | 5.00e-7 | 5.00e-7 | 5/5 OK | 6/6 OK | 0.0468069 / 0.0468 | 5.55e-15 |
| case 4 | 4.99e-7 | 4.99e-7 | 5/5 OK | 6/6 OK | 0.596555 / 0.5966 | 3.83e-15 |
| paired salt 25 | 4.99e-9 | 4.99e-9 | 5/5 OK | 6/6 OK | margins max abs diff 4.33e-7 | 9.77e-15 |
| paired salt 11 | 4.83e-9 | 4.80e-9 | 5/5 OK | 6/6 OK | margins max abs diff 1.72e-7 | 1.33e-15 |

Worst draft-row logits error vs golden: **5.0e-7** (llmx C++ check bound is 2e-5).
The golden stores case logits with 7 significant digits and paired logits with 9 significant
digits, which accounts for those residuals; against the reference's exact float64 forward our
implementation differs by at most **9.77e-15**.  The llmx golden's own comment records case 0
matching AngelSpec's torch modules in float64 to 2.5e-6.

### NPZ / dump

- Running `npz --dir` on a dump produced by llmx
  (`python3 /tmp/llmx/tools/dfly2_reference.py /tmp/dfly2-ref/ref-dump`) matches all **19** saved
  trace arrays: 14 float arrays (`logits`, `block_input`, `attn_out.0-2`, `ffn_out.0-2`,
  `collapsed.0-2`, `draft_hidden`, `corr_read`, `corrected`) at max |d| **0**, and 5 int arrays
  (`drafts`, `prev_tokens`, `moe_picks.0-2`) equal.
- Our own `tiny --dump-dir` dump and a reference dump are interchangeable in this mode.
- A real-GGUF synthetic run, then a second run from its dumped `inputs.npz` + `target.npz`, matches
  all 14 float trace arrays at max |d| **0** and all 5 int arrays equally (19/19), confirming the
  input/target dump path.

### Real GGUF (`DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf`)

Header/tensor check (`--check-only --show-map`):

- 66 metadata keys; **94 tensors**; file size 8,097,658,080 bytes, payload `8,092,409,344`
  bytes from `data_start = 5,248,736`, 120 bytes of alignment padding (6 small tensors, max gap
  20 bytes), last tensor ends exactly at EOF.
- Every ggml type is supported and decoded: **48 F32, 33 Q8_0, 4 BF16, 9 MXFP4**.
- **94/94** tensor names and torch-order shapes match the reference's `shapes()` map exactly;
  offsets are 32-byte aligned and non-overlapping; sample decode of every tensor is finite
  (94/94).  `self-test` passes known-value checks for F32/F16/BF16/Q8_0/MXFP4 and rope inverse.
- Metadata geometry matches the spec: `kind=dfly2`, 3 stages, block 6, hidden 5120, 64 heads,
  1 KV head, head_dim 512, rope 64 YaRN base 160000 factor 16 orig 65536, q_lora 1280,
  o_groups 8, o_lora 1024, experts 128/3, FF 2304, shared 1, hc 4, sinkhorn 20,
  route_scale 1.5, swiglu clamps 10.0, window 128, top_k 512, target layers 28/32/36,
  mask 128799, tokenizer vocab 129280.

Synthetic forward (default flags; deterministic seed 0):
`--synthetic-vocab 1024`, mask 1023, anchor 7 at position 128, window 128, pool 512, picks 512
(context 640 rows per stage, 646 keys per row including the 6 block rows):

- `logits [6, 1024]`, finite; min `-4.9681`, max `5.4699`, RMS `1.3756`.
- `drafts = [623, 549, 21, 679, 74]`, `prev_tokens = [7, 7, 623, 549, 21, 679]` (consistent chain).
- **21.1 s** wall time, **1227.6 MiB** peak RSS, **1262.8 MiB / 7717.5 MiB (16.4%)** of the payload
  read from disk.
- All **85/85** non-target tensors were decoded fully; the 9 routed-expert stacks were decoded only
  for the selected experts — per stage 6, 10 and 8 unique experts (of 128), each for gate/up/down.
  The full 128-expert stacks are never loaded.
- A second run from the saved `inputs.npz` + `target.npz` (with `--mask-id 1023`) gave identical
  logits/trace and the same drafts; see `--compare-dir`.

Saved evidence: `/tmp/dfly2-ref/{self-test.log,tiny.log,tiny-summary.json,ref-dump/,tiny-dump/,gguf-map.txt,gguf-check.json,real-synth.log,real-synth.json,real-synth-dump/,real-inputs.log}`.

## Tensor map

GGUF dims are innermost-first; "torch shape" is the reversed shape used by the forward and by
`tools/ds4/dfly2_pack.py`.  Block types use 32 values per block: Q8_0 = fp16 scale + 32 int8 (34
bytes); MXFP4 = one E8M0 scale byte (scale `2^(e-127)`) + 16 bytes, low nibble first 16 values,
high nibble last 16 (17 bytes), E2M1 values `[0, .5, 1, 1.5, 2, 3, 4, 6]` with sign bit 8.
BF16 is the top 16 bits of F32.

`94 = 72 stage (24 x 3) + 17 correction + 5 globals`.

### Globals (5)

| tensor | type | GGUF dims | torch shape |
|---|---|---|---|
| `output_norm.weight` | F32 | `[5120]` | `(5120,)` |
| `fusion.eh_proj.weight` | Q8_0 | `[10240, 5120]` | `(5120, 10240)` |
| `fusion.enorm.weight` | F32 | `[5120]` | `(5120,)` |
| `fusion.gate.weight` | F32 | `[5120]` | `(5120,)` |
| `fusion.hnorm.weight` | F32 | `[5120]` | `(5120,)` |

### Stage tensors (24 each for `blk.0`, `blk.1`, `blk.2`)

| suffix after `blk.<i>.` | type | GGUF dims | torch shape |
|---|---|---|---|
| `attn_sinks.weight` | F32 | `[64]` | `(64,)` |
| `attn_kv_a_norm.weight` | F32 | `[512]` | `(512,)` |
| `attn_kv.weight` | Q8_0 | `[5120, 512]` | `(512, 5120)` |
| `attn_q_a.weight` | Q8_0 | `[5120, 1280]` | `(1280, 5120)` |
| `attn_q_a_norm.weight` | F32 | `[1280]` | `(1280,)` |
| `attn_q_b.weight` | Q8_0 | `[1280, 32768]` | `(32768, 1280)` |
| `attn_output_a.weight` | Q8_0 | `[4096, 8192]` | `(8192, 4096)` |
| `attn_output_b.weight` | Q8_0 | `[8192, 5120]` | `(5120, 8192)` |
| `attn_norm.weight` | F32 | `[5120]` | `(5120,)` |
| `ffn_norm.weight` | F32 | `[5120]` | `(5120,)` |
| `ffn_gate_inp.weight` | BF16 | `[5120, 128]` | `(128, 5120)` |
| `exp_probs_b.bias` | F32 | `[128]` | `(128,)` |
| `ffn_gate_exps.weight` | MXFP4 | `[5120, 2304, 128]` | `(128, 2304, 5120)` |
| `ffn_up_exps.weight` | MXFP4 | `[5120, 2304, 128]` | `(128, 2304, 5120)` |
| `ffn_down_exps.weight` | MXFP4 | `[2304, 5120, 128]` | `(128, 5120, 2304)` |
| `ffn_gate_shexp.weight` | Q8_0 | `[5120, 2304]` | `(2304, 5120)` |
| `ffn_up_shexp.weight` | Q8_0 | `[5120, 2304]` | `(2304, 5120)` |
| `ffn_down_shexp.weight` | Q8_0 | `[2304, 5120]` | `(5120, 2304)` |
| `hc_attn_fn.weight` | F32 | `[20480, 24]` | `(24, 20480)` |
| `hc_attn_base.weight` | F32 | `[24]` | `(24,)` |
| `hc_attn_scale.weight` | F32 | `[3]` | `(3,)` |
| `hc_ffn_fn.weight` | F32 | `[20480, 24]` | `(24, 20480)` |
| `hc_ffn_base.weight` | F32 | `[24]` | `(24,)` |
| `hc_ffn_scale.weight` | F32 | `[3]` | `(3,)` |

### Correction tensors (17)

| tensor | type | GGUF dims | torch shape |
|---|---|---|---|
| `corr.attn_sinks.weight` | F32 | `[64]` | `(64,)` |
| `corr.attn_kv_a_norm.weight` | F32 | `[512]` | `(512,)` |
| `corr.attn_kv.weight` | Q8_0 | `[10240, 512]` | `(512, 10240)` |
| `corr.attn_q_a.weight` | Q8_0 | `[10240, 1280]` | `(1280, 10240)` |
| `corr.attn_q_a_norm.weight` | F32 | `[1280]` | `(1280,)` |
| `corr.attn_q_b.weight` | Q8_0 | `[1280, 32768]` | `(32768, 1280)` |
| `corr.attn_output_a.weight` | Q8_0 | `[4096, 8192]` | `(8192, 4096)` |
| `corr.attn_output_b.weight` | Q8_0 | `[8192, 5120]` | `(5120, 8192)` |
| `corr.block_gate.weight` | BF16 | `[10240, 64]` | `(64, 10240)` |
| `corr.block_gate_bias.weight` | F32 | `[16, 64]` | `(64, 16)` |
| `corr.block_rel_bias.weight` | F32 | `[16, 64]` | `(64, 16)` |
| `corr.block_sinks.weight` | F32 | `[64]` | `(64,)` |
| `corr.ffn_gate.weight` | Q8_0 | `[10240, 5120]` | `(5120, 10240)` |
| `corr.ffn_up.weight` | Q8_0 | `[10240, 5120]` | `(5120, 10240)` |
| `corr.ffn_down.weight` | Q8_0 | `[5120, 5120]` | `(5120, 5120)` |
| `corr.hidden_norm.weight` | F32 | `[5120]` | `(5120,)` |
| `corr.embed_norm.weight` | F32 | `[5120]` | `(5120,)` |

Mapping to the pack made by `tools/ds4/dfly2_pack.py`: `blk.i.*` becomes `dfly2.stage.i.*`,
`corr.*` becomes `dfly2.corr.*`, globals become `dfly2.*`, and each MXFP4 expert stack is split
into 128 rows `dfly2.stage.i.experts.<e>.{w1,w2,w3}.weight` with shapes `(2304, 5120)` /
`(5120, 2304)` (gate=w1, down=w2, up=w3).  This reference keeps the 3-D stacks and decodes one
expert slice at a time; each expert matrix is 6,266,880 raw MXFP4 bytes (47 MB in F32).

## Notes, surprises and non-mismatches

- **No shape/dtype/math mismatches found.**  All 94 GGUF tensors match the reference shape map;
  tiny golden drafts/prev tokens match and logits are within golden rounding; float64 oracle diff
  is ≤ 1e-14; reference dump round-trips bit-for-bit in F32 trace arrays.
- **Target embedding/head are not in the drafter file.**  The GGUF only has tokenizer metadata
  (vocab 129280, mask 128799).  The smoke forward therefore uses a reduced synthetic target
  (vocab 1024, mask 1023) and random context latents; its logits are not meaningful predictions.
  For a real parity run, supply target-captured `ctx_latent`/`ctx_index`/`prev_hidden`/anchor and
  the target's `token_embd.weight`/`output.weight`.
- **`max_block_slots = 16`, while `block = 6`.**  `corr.block_gate_bias` and `corr.block_rel_bias`
  are `(64, 16)`; the correction uses columns `0..k` for `k <= 5`.  Do not read 16 as the block
  size.  There is no `max_block_slots` metadata key; it comes from the tensor shape.
- **Correction width is not the MoE FF width.**  `corr.ffn_gate/up` are `(5120, 10240)`:
  `correction_ff = 5120` (output width), input width `2 * hidden = 10240`.  It is derived from the
  tensor, not metadata; `dflash.feed_forward_length = 2304` is the MoE FF width.
- **MoE router biases are large** (stage 0/1 range ~14.5–15.9; stage 2 ~30.75–33.0).
  `exp_probs_b.bias` is added to the scores only for top-k choice; the returned weights use the
  unbiased `sqrt(softplus)` scores renormalised over the selected experts times 1.5.  Do not
  renormalise with the bias included.
- **Real `swiglu` clamp is 10.0** (`dflash.swiglu_clamp_exp` and `_shexp`, identical for all 3
  stages), while the tiny golden uses 1.0.  Correction SwiGLU is not clamped.
- **Small `attn_norm` weights are real.**  Full decode of the F32 norms gives `attn_norm` RMS
  ≈ 0.046 / 0.044 / 0.047 for stages 0/1/2, while `output_norm` is 0.917 and `corr.hidden_norm`
  is 1.00.  The DSpark sidecar on disk shows the same pattern (`attn_norm` RMS ≈ 0.043–0.049);
  this is the checkpoint, not a dequantisation error.  Likewise `fusion.enorm` RMS ≈ 0.705,
  `corr.embed_norm` ≈ 0.310, `fusion.hnorm` ≈ 1.085.
- **Metadata eps values are F32-rounded**: `eps = 9.99999968e-21` and `hc_eps = 9.99999997e-7`
  in the GGUF; the tiny golden uses exact `1e-20` / `1e-6`.  The difference is far below F32
  resolution in the norm.
- **Expert stacks are MXFP4 and contiguous per expert.**  Each of the 9 expert tensors is
  802,160,640 bytes; expert `e`'s gate/up/down slice is 6,266,880 raw bytes.  Decoding all 128
  experts would be ~6 GB F32 per matrix; the reference decodes only the selected experts (row
  routing across all 6 rows) and caches only the correction's `corr.*` weights (~1.07 GB F32).
- **Q8_0 scale is fp16**, MXFP4 scale is E8M0 (`2^(e-127)`), and MXFP4 nibble order is low
  nibbles for values 0..15 then high nibbles for 16..31.  These match `tools/ds4/ref_gguf.py`
  (implemented independently here and unit-tested with `self-test`).
- **Tiny golden residual is formatting.**  Case logits are stored to 7 significant digits and
  paired logits to 9; margins are rounded to 4/6 decimals.  Our case 0/4 least margins are
  0.0468069 / 0.596555, matching the golden's rounded 0.0468 / 0.5966.
- **Tiny golden case set is {0, 4}**, not {0, 1}; paired cases use the runtime layout
  (W=128 window, P=128 pool, T=16 picks, tiled rows) and trunk embed/head from
  `deepseek41_reference.json` (seed 411027).  Both reconstruct exactly from the seeds.

## Limitations

- Not connected to the engine; it is an independent forward and data-format reference.
- Real forward was exercised only with synthetic target-side inputs (no real target embed/head,
  no real target context capture yet).  Synthetic logits are only a finite/smoke check.
- Real target npz arrays must be float16/float32/float64 and are loaded whole; a real
  129280×5120 embed+head is ~5.3 GB in F32 each pair, so supply storage/precision accordingly.
- Supported GGML types: F32, F16, Q8_0, BF16, MXFP4.  MXFP8 and K-quants are not needed by this
  DFly2 file and are refused.
- The real GGUF path is intentionally simple NumPy, not tuned for speed (~21 s for one block).
