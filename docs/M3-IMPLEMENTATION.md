# DFly2 M3 — forward stages (fusion + 3 stages + output norm) and probe trace

Status (2026-12-22): **implemented; build green** (`ninja -C build-check maya-ds4 -j 12`, exit 0, binary
`build-check/maya-ds4` 12:58:27; sources last edited 12:56:13). CPU-only load/validation on the DFly2 pack passes.
GPU probe / reference comparison is run by the lead. No correction/head/drafting yet (M4).

Scope: `docs/DFLY2-HOOKS.md` §3 (3.1-3.6) and §5 M3. Files changed: `src/ds4/ds4_model.cu`, `src/ds4/ds4_main.cpp`,
`src/ds4/ds4_model.hpp` (+ this doc). No `src/nemochonk/*`, `tools`, `data` or other docs touched.
M2 target/placement behavior is unchanged: no new load-time allocations or placement changes; all M3 code runs only
in the probe path (`dfp.on`), off normal decode.

## 1. Probe entry

Environment (CLI `--ids` path only in M3):

* `DS4_DFLY2_PROBE=<anchor_token>` — required; runs one DFly2 block after the prompt is fed and before decode, with
  `A = pos()` (needs `--drafter dfly2` and `dfly2_ready()`: a prompt pass or step has captured the M1 context).
* `DS4_DFLY2_PROBE_DIR=<dir>` — trace directory (default `/tmp/dfly2-probe`).
* `DS4_DFLY2_DUMP=<file>` may be set in the same run for the M1 capture dump.

Trigger: `ds4_main.cpp:4713-4731`; public entry `Model::dfly2_probe` (`ds4_model.hpp:274`,
`ds4_model.cu:31712` wrapper) → `Impl::dfly2_probe` (`ds4_model.cu:22963-23278`).

The probe reads the target context, runs the block on `df_dev`'s scratch and writes the trace. It does **not** advance
`pos`, change `toks` or `d.logits`, write target layers' rings, the source-20 ckv cache or `dfs`; it restores `Stats`,
ablation (`abl_on`), stage `heat`/`cpu_hits` and the stage rows of `prof` afterwards, and frees its temporary device
buffers. Target tokens after the probe are unchanged.

```bash
# server stopped/coordinated; active config env as in docs/M2-IMPLEMENTATION.md
DS4_DFLY2_DUMP=/tmp/dfly2-m1.bin DS4_DFLY2_PROBE=1000 DS4_DFLY2_PROBE_DIR=/tmp/dfly2-probe \
  ./build-check/maya-ds4 "${BASE[@]}" --drafter dfly2 \
  --ids 1,2,3,4,5,6,7,8,9,10,11,12,13,14 --n 1
```

Expected log: `ds4: DFly2 probe: anchor 1000 at A=..., T=6, targets 28/32/36; nwin=... npicks=.../.../...; stages X / Y / Z ms,
total ... ms; context: rings ... B, prev ... B, picks ... B; trace -> /tmp/dfly2-probe`.

## 2. Context assembly (`dfly2_probe`, `dfly2_attn_core`)

* Targets: `g.df_targets = {28,32,36}`; source shared by all target layers (`L[28].src`, expected layer 20).
* Target rings: after syncing the target devices, each target layer's `l.win` (`g.win * win_rb()` bytes; FP8 rows) is
  copied host-side into `dfp.rings` on `df_dev` (`cudaMalloc`, probe only).
* Picks: row `dfs.picks_row[st] = A - 1` at ring slot `(A-1) % 16` of the target device's M1 `df_picks` ring; `npicks =
  min(ix_topk, picks_row+1)`; copied to `dfp.picks_dev[st]` on `df_dev`.
* `prev_hidden`: the head device's M1 `df_prev_hidden` is copied to host and uploaded to `df_dev` (`dfp.prev_hidden`,
  `prev`). It is the target final-normed hidden at row `A-1`.
* Source ckv: `srcs[src].ckv[df_dev]` (the source-20 ckv replica on CUDA0; the active `DS4_SPLIT` puts target layers
  21-25 on CUDA0 so the replica exists). If it is absent the probe fails with `DFly2 probe: no source-20 ckv replica
  on the DFly2 device`; a gather fallback is deferred.
* Embed rows: `embed_pinned` rows for `anchor_token` and `g.df_mask` (128799); row 0 anchor, rows 1-5 mask; uploaded
  to `d.emb_rows`, `embed()` fills all 4 HC streams, `init_pre()` sets the first stream one-hot.
* Positions: `A .. A+5`; block size `T = g.df_block = 6`.

## 3. Fusion

`dfly2_probe` (`ds4_model.cu:23100-23135`):

1. `en = rms_norm(anchor_emb, fusion.enorm)`, `hn = rms_norm(prev_hidden, fusion.hnorm)` via `finish()` (F32, engine
   `rsqrt` formula) into `fuse = [en; hn]` (`2D` floats).
2. `fused = fuse @ fusion.eh_proj^T` via `mv()` (Q8_0 `mat`, rows=1, k=2D, n=D).
3. `dfly2_fuse_add_kernel` (`ds4_model.cu:148`): `d.h[0, s, :] += fusion.gate * fused` for all 4 HC streams; rows 1-5
   stay the mask embedding. Reference: `x = embed[[anchor, mask x5]]; x[0] += gate * fused`.
4. `block_input` trace = post-fusion `x` (row t stream 0; all streams equal after fusion).

## 4. Stages

Each stage layer `L[40+st]` (`l.dfly2`, `l.mtp`, `l.df_stage=st`, `l.df_target=28/32/36`) runs through the existing
`layer()` host-routed path (`WinPlan.async=false`, `par=false`, `nrow=0`) at `p0=A`, `T=6`:

* HC: `layer()`'s `hc_mix`/`hc_split`/`hc_pre_norm`/`hc_post` with the stage's `attn_norm`, `ffn_norm`, `hc_*`
  weights; `d.pre` is `init_pre` for stage 0 and the previous stage's `f_pre` afterwards. Same formulas as
  `dfly2_ref.draft` (`hc_mixes`, `hc_pre`, `hc_post`, `collapsed = hc_pre(copies, pf)`).
* Attention input/q/kv: `d.x = rms_norm(hc_pre(d.h, d.pre), attn_norm)`; `wq_a`, `wkv`, `q_norm`, `wq_b`, q rope —
  reusing `layer()`'s existing code. **DFly2 stages use `freqs_comp`** (`(l.ratio || l.dfly2)` at
  `ds4_model.cu:29728`, `29356`, `29279`); `quant=0` throughout (no FP8 rounding).
* Stage attention (`dfly2_attn_core`, `ds4_model.cu:29279-29347`, called from `attn_core` before its DSpark `l.mtp`
  path):
  - window rows: `ring_to_ext(dfp.rings[st], d.ext, A, win, HD, s)` (positions A-128..A-1; rows before position 0
    zero-filled); `nwin = min(128, A)`, `win0 = 128 - nwin`;
  - picked rows: `dfly2_unpack_ckv_kernel` (`ds4_model.cu:162`) decodes `npicks` source-20 `kKvFp4` rows at
    `picks` into BF16 (`d.attn_scr.rows[0..npicks)`, exact E2M1×E4M3 values);
  - block keys: `finish(d.kvr, T, HD, HD, fk)` with `fk.w=l.kv_norm`, `fk.rd=64`, `fk.pos=A`, `fk.freqs=d.freqs_comp`,
    `fk.quant=0`, into `d.attn_scr.rows[npicks..npicks+T)` (**BF16**, not F32; see limitations);
  - `sparse_attn(..., ckv_fmt=kKvBf16)` over `[window (nwin) | picks (npicks) | block (T)]` in exactly the
    reference's order: `AttnRows.win0=win0, nwin=nwin, nsel=npicks+T`; `sel` = iota `0..npicks+T-1` in `d.cand`
    (stride `cand_stride()`); `d.attn_scr.rows` is the BF16 context buffer; `scale=1/sqrt(512)`; sink `l.sink`
    (loaded from `dfly2.stage.N.attn.attn_sink`);
  - inverse rope `finish(d.o, ..., quant=0)`; grouped output `wo_a.slice.0..7` / `wo_b` by `layer()`'s existing
    `mv` jobs; then `hc_post`, shared+routed MoE (`route` sqrt-softplus router, 128 experts / 3 active, shared
    `w1/w2/w3`, `g.lim=10` = DFly2 clamp, VRAM + CPU-lane MXFP4 experts via the M2 placement), `hc_post`,
    `d.pre = f_pre`.
* Output norm: `hc_pre_norm(d.h, d.pre, dfw.output_norm, D, H, T, g.eps, d.x)` = `rms_norm(collapsed, output_norm)`
  = `draft_hidden`.

## 5. Trace format (`DS4_DFLY2_PROBE_DIR`)

Directory of little-endian raw arrays + `meta.json` (no custom binary). Filenames are `<logical>.<dtype>`; `meta.json`
`keys` currently maps the **exact file name** to `[dtype, shape]` (e.g. `"ctx_latent.0.f32": ["f32",[n,512]]`).

`meta.json` fields:

```
format: "dfly2-m3-probe-v1"
anchor_token: <int>           anchor: <A>
positions: [A, A+1, ..., A+5]
target_layers: [28, 32, 36]
nwin: [nwin, nwin, nwin]      npicks: [npicks0, npicks1, npicks2]
dim: 5120                     block: 6
mask_token_id: 128799         source_layer: 20
ctx_latent_convention: <text>
keys: { "<file>": ["f32"|"i32", [shape...]], ... }
```

Files (all rows in token order 0..5):

| File | Shape | Meaning |
|---|---|---|
| `prev_hidden.f32` | `[D]` | target final-normed hidden at A-1 (from M1 capture) |
| `anchor_emb.f32` | `[D]` | target embed row for `anchor_token` (BF16→F32 exact) |
| `mask_emb.f32` | `[D]` | target embed row for `mask_token_id` |
| `block_input.f32` | `[6,D]` | post-fusion `x` (`trace["block_input"]`) |
| `draft_hidden.f32` | `[6,D]` | output-norm of the collapsed hidden (`trace["draft_hidden"]`) |
| `ctx_latent.<st>.f32` | `[nwin+npicks, 512]` | target window rows (nwin, oldest first, target-roped) then source-20 ckv rows at picks (npicks, target-roped) |
| `ctx_index.<st>.i32` | `[6, nwin+npicks+6]` | every row = `[0..nwin+npicks-1, nwin+npicks..nwin+npicks+5]` |
| `picks.<st>.i32` | `[npicks]` | raw source-20 ckv row indices (target indexer top-k) |
| `attn_out.<st>.f32` | `[6,D]` | attention output before `hc_post` (`trace["attn_out.<st>"]`) |
| `moe_picks.<st>.i32` | `[6,3]` | router picks in weight order (`trace["moe_picks.<st>"]`) |
| `ffn_out.<st>.f32` | `[6,D]` | MoE output before `hc_post` (`trace["ffn_out.<st>"]`) |
| `collapsed.<st>.f32` | `[6,D]` | `hc_pre(copies, f_pre)` after the stage (`trace["collapsed.<st>"]`) |

`ctx_index` convention: `ctx_latent` contains **only** the window rows and the picked rows (no unpicked pool), so the
6 block rows the reference attention appends sit at indices `nwin+npicks .. nwin+npicks+5`, and the selected context
is `0 .. nwin+npicks-1`; every query sees all of them (non-causal). `dfly2_ref.draft` computes
`latent = concat(ctx_latent, block)`, so this is valid for `ctx_index` validation
(`max_valid = ctx_latent.rows + block`).

To compare with `tools/ds4/dfly2_ref.py` (the lead's comparator): convert the raw arrays to an `inputs.npz`
(`anchor`, `positions`, `prev_hidden`, `ctx_latent.<st>`, `ctx_index.<st>`) and run the GGUF-mode reference with
`--inputs`, or call `draft(w, embed, inputs, a, freqs, trace)` directly (it only reads `embed[anchor]` and
`embed[mask]`, which are the two dumped embed rows; target head/logits are not needed for the M3 traces). Compare
`block_input`, `attn_out.<st>`, `moe_picks.<st>`, `ffn_out.<st>`, `collapsed.<st>`, `draft_hidden`. Use F64 reference
(`--dtype float64`, default) and a tolerance covering the BF16 block keys (see below).

## 6. Deviations / limitations / risks

* **BF16 block keys (approximation):** window rows (FP8→BF16) and picked rows (FP4→BF16) are exact values, but the 6
  block keys are rounded to BF16 by `finish(..., quant=0)`/`kKvBf16`; the reference computes them in F32/F64. This is
  the hooks §6.6 risk; an exact F32-tail kernel is deferred (M3b if the trace comparison or acceptance needs it).
  Attention outputs / downstream traces will differ by BF16 block-key rounding (~1e-3 relative on the block term,
  smaller on the output); MoE picks should match.
* **Probe only in CLI `--ids`:** no serve/`--ppl` trigger and no `--dfly2-probe` flag; use
  `DS4_DFLY2_PROBE=<token> DS4_DFLY2_PROBE_DIR=<dir>` with `--drafter dfly2 --ids ... --n 1`.
* **Anchor token is caller-supplied**; the reference must use the same `anchor_token` from `meta.json`. For a real
  round it would be the sampled next token; M3 does not couple the probe to sampling.
* **Source-20 ckv replica must be on CUDA0** (true with the active `DS4_SPLIT=...5@0...`: target layers 21-25 are on
  CUDA0 and read source 20); a non-active split fails with a clear error. A gather fallback from another replica/source
  device is deferred.
* **Stage placement/forward is host-routed** (`WinPlan.async=false`): no async mailbox/helper/flow integration yet;
  the probe syncs after each stage and its trace copies sync (not for timing runs). Stage `heat`/`prof`/`Stats` are
  restored; no cache swaps or target-state changes.
* **MAC/`freqs`:** stages use `freqs_comp` and `quant=0`; q/kv rope matches the reference YaRN formula through the
  engine's `rope_freqs` (target compressed rope: base 160000, factor 16, orig 65536).
* **`moe_picks` order** is the engine `route()` order (sqrt-softplus scores, bias for choice only, ties lower index);
  the reference uses `argsort(-choice, stable)`. They should agree; if any row differs, check float ordering of ties.
* **`attn_out`/`ffn_out` semantics:** `attn_out` is `d.ao` after `wo_b` (before HC post); `ffn_out` is `d.moe_out`
  after shared+routed combine (before HC post); `collapsed` is computed by `dfly2_hc_pre_kernel` from
  `d.h`/`d.pre` (`f_pre`).
* **No correction/head/drafting** (M4); `Dfly2W` correction weights and `output_norm` are loaded (M2), only
  `output_norm` is used here.
* **Trace `keys` naming:** keys include the `.f32`/`.i32` extension; files are exactly the key names. (Lead's example
  used keys without extension; adapt the comparator or strip the suffix per dtype.)
* **No internal reference comparison** was run (the GPU is busy with the server); the lead runs it. CPU-only checks
  available here are the load/validation smoke tests and the `dfly2_ref.py self-test` (untouched).
