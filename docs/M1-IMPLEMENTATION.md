# DFly2 M1 — config, target-context capture, dump

Status: **implemented and verified** (2026-12-22).  M1 of `docs/DFLY2-HOOKS.md` §5: no DFly2 weights, no DFly2
drafting, target outputs unchanged.  The engine validates the DFly2 pack config, captures the target context that a
later draft path needs (target layers 28/32/36 indexer picks + the target's final-normed hidden row before the anchor),
and dumps it in a compact binary format for `tools/ds4/dfly2_dump.py`.

Read `docs/DFLY2-HOOKS.md` §2 for why these inputs are the right ones (anchor `A`, `prev_hidden` at `A-1`, per-layer
picks from `A-1`; window rows and source-20 ckv rows are the remaining context and are still a TODO here).

## Files changed

| File | Change |
|---|---|
| `src/ds4/ds4_model.hpp` | `Options::dfly2` (L59); `Model::dfly2_ready()` / `Model::dfly2_dump()` (L269-270) |
| `src/ds4/ds4_model.cu` | `Geo` dfly2.* fields + parse; load validation + target-layer tags; capture buffers/state; hooks in `attn_sel`, `layer_chunk`, `forward`, `forward_chunks`, `verify`; invalidation; dump; wrappers |
| `src/ds4/ds4_main.cpp` | `--drafter dspark|dfly2|off` (L4287), forced `spec=false` in dfly2 mode (L4403), `--spec-eval`/`--sampler-test` refused in dfly2 mode (L4450), usage line (L137) |
| `docs/M1-IMPLEMENTATION.md` | this file |
| `tools/ds4/dfly2_dump.py` | validator written by the lead in parallel (matches the layout below) |

`src/nemochonk/*`, other docs, tools and data were not touched.

## 1. CLI / options

* `Options::dfly2` (`ds4_model.hpp:59`) defaults to `false`.
* `--drafter dfly2` (`ds4_main.cpp:4287`): sets `o.dfly2 = true`, forces effective decode `spec = false` (also
  enforced after option parsing at `ds4_main.cpp:4403`), and leaves `o.dspark` as it was (default `true`) so the
  DSpark blocks still load as before; the 43-layer expert profile therefore stays compatible.  `round()` runs plain
  steps; nothing is drafted in M1.
* `--drafter dspark` behaves like `--dspark on` (`spec=true`, DSpark loaded; warns if the pack has no `mtp.*` blocks).
* `--drafter off` (or `none`) sets `spec=false`; DSpark stays loaded unless `--dspark none` was also given.
* `--spec-eval` / `--sampler-test` with `--drafter dfly2` are refused with a clear error instead of silently drafting
  with the loaded DSpark blocks (`ds4_main.cpp:4450`).
* Refused at load when `--drafter dfly2`: `--parallel` (`o.seqs > 1`), the pool
  (`--remote-part` / `--part-serve` / `MAYA_MIXED_FRONT`), and any target layer in a tensor-parallel group of more
  than one GPU (`ds4_model.cu:4340`, `5218`; use `--tp 1`).
* `describe()` (stderr start log) adds one `ds4: DFly2 target context capture: 3 stages, block 6, target layers
  28/32/36 (M1: picks + prev_hidden, no drafts)` line when `g.dfly2` (`ds4_model.cu:11771`).

## 2. Config parsing and validation

`Geo` (`ds4_model.cu:576`) gained fields for the keys `tools/ds4/dfly2_pack.py` writes into `ds4.txt`, parsed in
`Geo::from` (`ds4_model.cu:614-651`):

* identity/geometry: `dfly2.kind`, `dfly2.block_count`, `dfly2.block_size`, `dfly2.context_length` (unused in M1),
  `dfly2.embedding_length`, `dfly2.feed_forward_length`, `dfly2.expert_feed_forward_length`, `dfly2.expert_count`,
  `dfly2.expert_used_count`, `dfly2.expert_shared_count`, `dfly2.expert_weights_scale`;
* attention: `dfly2.attention.{head_count,head_count_kv,key_length,value_length,q_lora_rank,output_lora_rank,
  output_group_count,sliding_window,causal,layer_norm_rms_epsilon,indexer.top_k,compress_ratios}`;
* hyper-connection: `dfly2.hyper_connection.{count,epsilon,iterations,single_pass}`;
* rope: `dfly2.rope.{freq_base,dimension_count}`, `dfly2.rope.scaling.{factor,original_context_length,type,
  yarn_beta_fast,yarn_beta_slow}`;
* targets/flags: `dfly2.target_kv_layers`, `dfly2.target_index_layers`, `dfly2.mask_token_id`,
  `dfly2.sample_from_anchor`, `dfly2.has_confidence_head`;
* `dfly2.swiglu_clamp_exp`, `dfly2.swiglu_clamp_shexp` (float lists).

M1 only requires the fields below for validation; the rest are parsed for M2/M3.

In `Impl::load` (`ds4_model.cu:4340-4382`), `g.dfly2` starts `false`.  Without `--drafter dfly2`, `dfly2.*` rows are
ignored.  With `o.dfly2`, load rejects unless:

1. `dfly2.kind == "dfly2"`;
2. `dfly2.block_count == 3` and `dfly2.block_size == 6`;
3. `dfly2.target_kv_layers == dfly2.target_index_layers == {28, 32, 36}`;
4. every target layer is `< g.nl` and `compress_ratios[t] == 1`.

Then `g.dfly2 = true`.  After the layer roles are assigned (`ds4_model.cu:5030-5051`) it additionally checks that
each target layer was tagged, has `ix_src`, a compressed-KV source and `src == ik_src`, and that all three share one
source.  Target layers are tagged with `Layer::df_stage` (0/1/2) and `Layer::df_target` (28/32/36) at
`ds4_model.cu:4989-4993`.

DSpark loading, `g.n_mtp`, the layer count and the expert profile are deliberately untouched (`--drafter dfly2` keeps
the pack's `mtp.*` blocks loaded so the existing 43-layer profile still fits).

## 3. Capture storage and state

Allocated only when `g.dfly2` (`ds4_model.cu:5474-5481`):

* `Dev::df_picks` (`ds4_model.cu:764`): `int[df_stages][kDfPickRing=16][topk_stride()]`, on each device that hosts
  a target layer (`L[28].dev` and `L[32].dev`/`L[36].dev`; with the active split that is CUDA1 and CUDA3).  At
  `ix_topk=512` this is 98,304 B per target device.
* `Dev::df_prev_hidden` (`ds4_model.cu:765`): `float[dim]` (20,480 B) on `head_dev`.

State (`Impl::dfs`, `ds4_model.cu:1496-1501`):

```cpp
struct Dfly2State {
    bool valid = false;
    int64_t anchor = 0;                  // A: the next position (hidden_row + 1)
    int64_t hidden_row = -1;             // row df_prev_hidden holds (A - 1)
    int64_t picks_row[3] = {-1, -1, -1}; // row each stage's ring row holds (A - 1)
} dfs;
```

`Impl::dfly2_ready()` (`ds4_model.cu:22408`) is true when `g.dfly2`, `dfs.valid`, no `--parallel`/pool link,
`dfs.anchor == pos`, `dfs.hidden_row == pos - 1`, and every stage's `picks_row == pos - 1`.

Invalidation: `reset()` (`ds4_model.cu:12197`), `restore()` (`12360`) and `slot_load()` (`12533`) clear `dfs`.
`slot_save()`/`slot_load()` do not persist the DFly2 context (it is refreshed by the next target pass); `slot_identity`
adds ` dfly2=3` only in DFly2 mode (`ds4_model.cu:12782`) so normal-config slot identities are byte-for-byte
unchanged.

## 4. Capture hooks

`dfly2_save_picks` (`ds4_model.cu:22374`) copies, per row `t` at position `p0+t`, `npicks = min(ix_topk, (p0+t+1)/R)`
ints from the topk output into ring row `(p0+t) % 16` of `l.df_stage` on the same stream as the topk.  For the
ratio-1 target layers `npicks == lim.k[t] == min(ix_topk, row+1)` and `topk_stride() == ix_topk`.

`dfly2_commit_hidden(xrow, row)` (`ds4_model.cu:22392`) D2D-copies `head_dev.x` row `xrow` (the target head's
`hc_pre_norm` output, i.e. the final-normed hidden) to `head_dev.df_prev_hidden`, then sets
`hidden_row = row`, `anchor = row + 1`, all `picks_row[st] = row`, `valid = true`.

| Path | Hook | What happens |
|---|---|---|
| Window path (`layer()`/`attn_core`/`attn_sel`) | `ds4_model.cu:28408-28410` | after the indexer `topk` branch, `dfly2_save_picks(l, d, p0, T, R, topk_r, s, err)` copies all window rows' picks on the topk stream `s` (also correct for `MAYA_DS4_ATTN_OL` where `s` is `st2`) |
| Prompt chunk path (`run_dev_chunks`/`run_layer`/`layer_chunk`) | `ds4_model.cu:23689-23691` | inside the indexer slab loop, after the `topk` branch, copies each slab's rows (`pa`, `na`, `tk`, stream `s`).  Works with the YOCO prompt skip because `run_layer` offsets `p0`/`c.topk` by the cut row `r0` |
| Window prompt/plain step (`forward`) | `ds4_model.cu:27025-27027` | when `!spec_win && n_logits > 0`: `dfly2_commit_hidden(n_logits - 1, pos - 1)`; then `DS4_DFLY2_DUMP` if set |
| Chunked prompt (`forward_chunks`) | `ds4_model.cu:26751-26758` | when `took == n && run_end && after == 0 && !kv_only && !yielded && !part_link()`: head `d.x` holds the last `n_logits` rows (or the last `kWin` block when `logits_all`); commits row `hid_rows - 1` at global `pos - 1`; then dump if requested |
| Verify (`verify`) | `ds4_model.cu:22753-22755` | after `rollback(p0, T, m+1)`, commits kept row `m` at global `p0+m` (so `anchor = p0+m+1`, state equals the post-rollback `pos`); then dump if requested |

Notes:

* `forward_chunks` capture is required in practice: with the active config (`--prefill-chunk 8384`, EXL3 flow)
  `chunk_min` is 2, so even short prompts reach `layer_chunk`/`forward_chunks`.  `docs/DFLY2-HOOKS.md` §5 lists the
  same two chunk hooks; the lead's M1 brief allowed deferring them, but they were implemented and verified.
* `forward_chunks` skips capture on a yield, a KV-only tail (a prompt piece wholly before the YOCO cut), a non-final
  prompt part (`!run_end`), or a piece with `after > 0`.  `dfs.anchor != pos` then makes `dfly2_ready()` false until
  the next prompt end / step.
* `verify` skips the `forward` hook via `spec_win`; the `forward` hook skips verify windows, and `verify` commits the
  kept row afterwards.
* `attn_sel`'s `skip_indexer` (multi-step) path does not capture; `--parallel` is refused anyway.
* Dump trigger: `dfly2_dump_if_requested` (`ds4_model.cu:22526`) runs after every capture above when
  `DS4_DFLY2_DUMP=<path>` is set and `dfs.valid`.  Each capture overwrites the file (written to `<path>.tmp` then
  atomically renamed), so the last capture wins; for a prompt use `--n 1` (no decode step after it) to keep the
  prompt's context.
* Target outputs are unchanged in normal config: all new work is behind `g.dfly2`; when it is false the only new
  cost is one branch in the capture sites and the `Geo` key parse.

## 5. Dump format (`DFLY2D1`)

Little-endian, no padding (every field is naturally aligned at the offsets below), no strings.  `D = dim` (5120 for
DFly2/V4.1).  Written by `Impl::dfly2_dump` (`ds4_model.cu:22417`); parsed by `tools/ds4/dfly2_dump.py`.

| Offset | Type | Field | Notes |
|---:|---|---|---|
| 0 | `char[8]` | magic | `"DFLY2D1\0"` (`44 46 4c 59 32 44 31 00`) |
| 8 | `uint32` | version | `1` |
| 12 | `uint32` | stages | `3` |
| 16 | `uint32` | dim | target/DFly2 hidden size `D` |
| 20 | `uint32` | ix_topk | target `index_topk` (512) |
| 24 | `uint32[3]` | targets | target layer ids `28, 32, 36` (stage order 0,1,2) |
| 36 | `uint32` | reserved | `0` |
| 40 | `int64` | anchor | `A` = next position (`hidden_row + 1`) |
| 48 | `int64` | hidden_row | row of `prev_hidden` (`A - 1`) |
| 56 | `int64[3]` | picks_row | row of each stage's picks; `== hidden_row` |
| 80 | `uint32[3]` | npicks | `min(ix_topk, picks_row[st] + 1)` (ratio-1 targets) |
| 92 | `float32[D]` | prev_hidden | target final-normed hidden at `hidden_row` (`hc_pre_norm` of `d.x` row) |
| 92 + 4·D | `int32[npicks[0]]` | picks stage 0 | indices into source layer 20's compressed KV (`srcs[3].ckv`) |
| … | `int32[npicks[1]]` | picks stage 1 | target layer 32 |
| … | `int32[npicks[2]]` | picks stage 2 | target layer 36 |

Total bytes: `92 + 4*D + 4*(npicks[0] + npicks[1] + npicks[2])`.
For `D=5120` and `A=45`: `npicks = {45,45,45}`, total `92 + 20480 + 540 = 21112` bytes.
`prev_hidden` is raw IEEE-754 little-endian f32; picks are in target `topk` order (descending indexer score; the same
selection target sparse attention used), each in `[0, picks_row[st]]`.

Check it with:

```bash
python3 tools/ds4/dfly2_dump.py /tmp/dfly2-dump.bin
```

A minimal parser (matching the table):

```python
import struct, numpy as np
b = open(path, "rb").read()
magic, ver, stages, dim, ix_topk = struct.unpack_from("<8s4I", b, 0)
targets = struct.unpack_from("<3I", b, 24)
reserved, = struct.unpack_from("<I", b, 36)
anchor, hidden_row = struct.unpack_from("<2q", b, 40)
picks_row = struct.unpack_from("<3q", b, 56)
npicks = struct.unpack_from("<3I", b, 80)
off = 92
prev = np.frombuffer(b, "<f4", dim, off); off += 4 * dim
picks = []
for st in range(stages):
    picks.append(np.frombuffer(b, "<i4", npicks[st], off)); off += 4 * npicks[st]
assert off == len(b)
```

Verification run by the lead on the live server (server restored to the active config afterwards):

* `--drafter dfly2` started and loaded; 14-token and 140-token prompts produced token-identical output to baseline.
* Dumps validated by `tools/ds4/dfly2_dump.py`:
  * short prompt: `anchor=45 hidden_row=44 npicks=45` (all stages), picks in range and unique, hidden finite;
  * long prompt: `anchor=171 hidden_row=170 npicks=171` (all stages), same validity checks, `OK`.

## 6. Tests / commands for reproducing

The live server on `:8080` saturates all four GPUs and must not be disturbed; run these only in a coordinated window
with it stopped (or on a separate config after the lead's approval).  The active config is
`maya-ds4-1214-1m.json`; a minimal CLI equivalent (no profile, no DSpark) that exercises both capture paths:

```bash
cd /home/gopi/strata-deepseek4
# window path: 14-token prompt fed in windows (chunk_min 512)
DS4_CHUNK_MIN=512 DS4_DFLY2_DUMP=/tmp/dfly2-win.bin \
./build-check/maya-ds4 --pack /mnt/nvme/DeepSeek-V4.1-Flash-1214-2.9bpw/maya-ds4-dfly2 \
  --drafter dfly2 --dspark none --tp 1 --prefill-chunk 8384 --max-context 4096 \
  --reserve-mib 350 --cpu-threads 38 --mmap-experts on --profile none \
  --ids 1,2,3,4,5,6,7,8,9,10,11,12,13,14 --n 1

# chunk path: 140-token prompt forced through layer_chunk/forward_chunks
DS4_CHUNK_MIN=2 DS4_DFLY2_DUMP=/tmp/dfly2-chunk.bin \
./build-check/maya-ds4 --pack /mnt/nvme/DeepSeek-V4.1-Flash-1214-2.9bpw/maya-ds4-dfly2 \
  --drafter dfly2 --dspark none --tp 1 --prefill-chunk 8384 --max-context 4096 \
  --reserve-mib 350 --cpu-threads 38 --mmap-experts on --profile none \
  --ids $(python3 -c 'print(",".join(["1000"]*140))') --n 1

python3 tools/ds4/dfly2_dump.py /tmp/dfly2-win.bin
python3 tools/ds4/dfly2_dump.py /tmp/dfly2-chunk.bin
```

(With `--dspark none` and `--profile none` the DSpark blocks and the 43-layer profile are skipped; with the active
config env/args instead of those two flags, DSpark stays loaded exactly as before and the profile still matches.)

Token identity (must be identical):

```bash
for d in off dfly2; do
  DS4_DFLY2_DUMP=/tmp/dfly2-$d.bin ./build-check/maya-ds4 \
    --pack /mnt/nvme/DeepSeek-V4.1-Flash-1214-2.9bpw/maya-ds4-dfly2 \
    --drafter $d --dspark none --tp 1 --prefill-chunk 8384 --max-context 4096 \
    --reserve-mib 350 --cpu-threads 38 --mmap-experts on --profile none \
    --ids 1,2,3,4,5,6,7,8,9,10,11,12,13,14 --n 8 > /tmp/tok-$d.txt
done
diff /tmp/tok-off.txt /tmp/tok-dfly2.txt
```

CPU-only config/validation smoke tests (no GPU touched; run by the implementer):

```bash
CUDA_VISIBLE_DEVICES="" ./build-check/maya-ds4 \
  --pack /mnt/nvme/DeepSeek-V4.1-Flash-1214-2.9bpw/maya-ds4-dfly2 \
  --drafter dfly2 --tp 1 --ids 1,2,3 --n 1
# -> ds4: DFly2 target context: 3 stages, block 6, target layers 28/32/36 (M1: picks + prev_hidden capture, no drafts)
#    maya-ds4: no CUDA device

CUDA_VISIBLE_DEVICES="" ./build-check/maya-ds4 \
  --pack /mnt/nvme/DeepSeek-V4.1-Flash-1214-2.9bpw/maya-ds4 \
  --drafter dfly2 --tp 1 --ids 1,2,3 --n 1
# -> maya-ds4: .../maya-ds4: no DFly2 drafter config (dfly2.kind ""): build the pack with tools/ds4/dfly2_pack.py
```

Other checks to keep in mind for future changes:

* `--drafter dfly2 --tp 2` on a TP-grouped target layer is refused with the target layer and "use --tp 1";
  `--drafter dfly2 --parallel 2` and the pool flags are refused.
* `--drafter dspark` / `--drafter off` on the baseline pack behave as before (default decode/drafting unaffected).
* `reset()` / `restore()` / `slot_load()` invalidate the capture (`Model::dfly2_ready()` false until the next target
  pass).

## 7. Deviations from `DFLY2-HOOKS.md` §5 M1 / deferred TO-DOs

* **Window rows and source-20 ckv rows are not captured or dumped yet** (the M1 brief allowed deferring them).  The
  dump currently has only `prev_hidden` and the per-stage picks.  To build `dfly2_ref.py` `inputs.npz` one still
  needs per stage: `ctx_latent.<st>` = the target layer's last `min(128, A)` window rows (from `L[28/32/36].win`,
  decoded from FP8 to BF16/F32; see `ring_to_ext`/`ds4_kernels.cu:2963`) followed by `npicks` decoded source-20 ckv
  rows (`srcs[3].ckv`, FP4 rows); and `ctx_index.<st>` = `[0..nwin-1, nwin..nwin+npicks-1, nwin+npicks..+5]` as in
  `docs/DFLY2-HOOKS.md` §2.3.  A follow-up should either add these to the dump (a version 2 or a separate sidecar) or
  expose a dump/converter tool; `nwin = min(g.win, A)` and `win0 = g.win - nwin`.
* **No chapter for `--pack-info`** — `ds4_packinfo.cpp` (outside M1's write scope) still reports the pack copy's
  `dfly2.*` rows as before; the target pack's own rows are unchanged.  To be fixed with M2's pack-info summary.
* **`--drafter dfly2` refuses `--spec-eval` / `--sampler-test`** until M4 implements DFly2 drafting; use
  `--drafter dspark` for the DSpark acceptance tools.
* **`--parallel`, pool (`--remote-part`/`--part-serve`/`MAYA_MIXED_FRONT`) and TP groups with a target layer are
  refused** (the capture is one per-device ring, single conversation).  `--threads on` with `--tp 1` is fine.
* **`--drafter dfly2` with `--dspark none`**: DSpark blocks are not loaded, so the 43-layer expert profile does not
  match and target expert ordering may fall back; use the active config's default DSpark loading (or `--profile none`)
  for tests that compare placement/speed.
* **`dfly2_ready()` is exposed but not yet used to gate `round()`**; with M1's forced `spec=false` nothing drafts.
  M4 will use it (`round()`'s `drafter` check) once `draft_dfly2` exists.
* **Dump is opt-in debug output**: it synchronizes the head and target-layer devices and writes one file per capture;
  `DS4_DFLY2_DUMP` is not read at load (the env is checked at capture time), so it can be toggled per run.  Not
  intended for timing runs (it waits the devices).
* **Slot/checkpoint persistence**: the capture is invalidated by `restore()`/`slot_load()` and refreshed by the next
  target pass; a restored state followed by generation with no new prompt token takes one plain step first (correct,
  no drafting until then).  Persisting the ~118 KB picks ring + hidden in `Check`/slot is deferred (M5/hooks §4.2).

## 8. Risks / limitations

* The capture is correct only for a single conversation and a whole target pass; `--parallel`, pool and target-layer
  TP are refused rather than silently producing a mixed/last-conversation ring.
* Picks are stored in a 16-row ring.  For a prompt chunk longer than 16 rows the copies are ordered on the layer's
  stream (later positions overwrite earlier ring slots), so the last 16 rows win; a verify window has `T <= 16` so
  every window row has a distinct slot.  The dump reads only the row named by `picks_row` (`anchor - 1`), which is
  always among the last rows processed by the target layers.
* `npicks` is derived as `min(ix_topk, row+1)` (valid because target layers 28/32/36 are ratio-1); if a future target
  pack changes that ratio the validation rejects it or this formula must become `min(ix_topk, (row+1)/R)`.
* The dump's `prev_hidden` is the target's final-normed hidden (`hc_pre_norm` of the head's `d.x`), matching
  `dfly2_ref.py`'s `prev_hidden`; it is F32 raw (no BF16 rounding), while the reference expects F64/F32 inputs.
* DSpark blocks remain loaded in real runs (`~2.1 GB` VRAM/CPU on this host); M1 does not reclaim their space.
  `DS4_DFLY2_VRAM`/`MAYA_DS4_DRAFT_VRAM` placement changes and DFly2 weights are M2.
* No DFly2 weights, stage forward, correction, head, or drafting exists yet; target outputs are intentionally
  unchanged.
