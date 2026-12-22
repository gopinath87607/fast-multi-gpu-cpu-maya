# DFly2 M4 — correction + target head + `Model::draft` integration

Status (2026-12-22): **implemented; build green** (`ninja -C build-check maya-ds4 -j 12`, exit 0; binary
`build-check/maya-ds4` 13:29:26, source last edited 13:27:14). CPU-only load/parse smoke passes. GPU validation is run
by the lead:
- Lead's first run (13:23 binary): **greedy token identity PASS** (64 tokens identical draft vs `DS4_DFLY2_DRAFT=0`),
  drafts ~36-60 ms, 2.46 tokens/round.
- `--spec-eval` failed with a CUDA illegal memory access in `verify` (`d_ints` null when `suffix_draft=0`): fixed by
  including DFly2 in `spec_bufs()` (see §4); rebuilt 13:26, then a draft-correctness rope fix (see §2) rebuilt 13:29.
  Lead's re-run pending.

Scope: `docs/DFLY2-HOOKS.md` §3.4 and §5 M4. Files changed: `src/ds4/ds4_model.cu`, `src/ds4/ds4_model.hpp`,
`src/ds4/ds4_main.cpp` (+ this doc). No `src/nemochonk/*`, `tools`, `data`, other docs; server untouched.
M1 capture and the M3 probe trace format are preserved; M2 load/placement behavior is unchanged (no new load-time
allocations outside `spec_bufs()`'s existing verify buffers).

## 1. Shared block forward (refactor of M3)

The M3 probe's context+fusion+3 stages+output norm are now shared:

- `Impl::dfly2_prepare_block(anchor_token, A, trace, err)` (`ds4_model.cu:23073`): validates the pack/context geometry,
  copies target layers 28/32/36 rings (CUDA1/CUDA3 → host → CUDA0), row A-1 picks from the M1 `df_picks` rings,
  `prev_hidden` from the head device, anchor/mask embed rows; runs fusion (`finish` norms, Q8_0 `eh_proj`, Gate add),
  the three stage layers through `layer()` (host-routed; one `attn_core` DFly2 branch, `freqs_comp`, `quant=0`), and
  the output norm `hc_pre_norm(..., output_norm)`. It leaves `draft_hidden` in `dfp.hid` (`[6,D]` on CUDA0).
  With `trace=true` it also fills the M3 trace arrays (`block_input`, `attn_out`, `ffn_out`, `moe_picks`, `collapsed`,
  `ctx_latent`); the `layer()`/`attn_core` trace hooks now require `dfp.on && dfp.trace`.
- `Impl::dfly2_release()` (`ds4_model.cu:23055`): frees the temporary CUDA0 buffers (`rings`, `picks_dev`, `prev`,
  `fuse`, `fused`, `hid`) and clears `dfp`.
- `Impl::dfly2_write_probe_trace(...)` (`ds4_model.cu:23260`): the M3 raw-array + `meta.json` writer, unchanged format.
- `Impl::dfly2_probe(...)` (`ds4_model.cu:23363`): validation, state save/restore (Stats, ablation, stage
  heat/cpu_hits, stage `prof` rows), `dfly2_prepare_block(trace=true)`, trace writer, release. M3 probe output is
  byte-for-byte the same format; `--n 1` does not draft.

## 2. Correction (`Impl::draft_dfly2`, ds4_model.cu:23424)

One block at anchor `A = pos()`, anchor token `y`, depth `d = min(5, max_n, DS4_DFLY2_DEPTH)` (default 5; `min_n` when
`max_n == 0`). Correction rows `k = 1..d` are serial and incremental:

- `x_k = [rms(h_k, corr.hidden_norm); rms(E(prev_k), corr.embed_norm)]` (`2D`), where `h_k` is `draft_hidden[k]`,
  `prev_1 = y`, `prev_k = draft_{k-2}` for `k >= 2`; row 0's `x_0`/`keys_0` are computed too (keys only, `prev_0 = y`).
- `delta_k = SwiGLU(x_k @ corr.ffn_gate^T, x_k @ corr.ffn_up^T) @ corr.ffn_down^T` via `mv` + `swiglu(..., lim=0)`.
- `q_k = rope(rms(x_k @ corr.attn_q_a^T, q_a_norm) @ corr.attn_q_b^T, A+k, freqs_comp)`; `keys_j = rope(rms(x_j @
  corr.attn_kv^T, kv_norm), A+j, freqs_comp)` kept **F32** (`finish` in place, `quant=0`).
- Context read: `sparse_attn` (`kKvBf16`) over target 36's window rows + picks only (stage 2's copied ring/picks,
  rebuilt in `d.ext`/`d.attn_scr.rows`; no block rows; `sel = iota(0..npicks-1)`), sink `corr.attn_sinks`, scale
  `512^-0.5`. The window/picks rows are the same context as stage 2 (`npicks = dfp.npicks[2]`).
- Block read: new kernel `dfly2_corr_block_read_kernel` (`ds4_model.cu:188`; host wrapper `dfly2_corr_block_read`):
  for row `k`, head `h`, `logits_j = q_k[h]·keys_j*scale + rel_bias[h][k-j]` for `j=0..k`; sink softmax with
  `corr.block_sinks[h]`; `gate = tanh(gate_logits[h] + block_gate_bias[h][k])`; adds
  `gate * sum_j p_j keys_j` into the context-read row. `gate_logits = x_k @ corr.block_gate^T` (`corr.block_gate` is
  BF16 [64,10240]); bias/rel tables are flat `[64][16]`; `k0` in the kernel is the absolute block row.
- Inverse rope `quant=0` at `A+k` (all H heads of the row use the same position: `Finish.vpp = H`; fixed after the first
  lead test — before that fix head h was roped at `A+k+h`).
- Grouped output: `corr.attn_output_a` is loaded whole `[8192,4096]` Q8_0; `load_dfly2_globals` builds eight row
  views `corr_oa_sl[gi]` (`[1024,4096]`, `ds4_model.cu:9196`). `wo_a` runs 8 `mv` jobs (`o_lora` outputs per group),
  then `corr.ob` (`[5120,8192]`) gives the grouped output.
- `h'_k = h_k + delta_k + grouped_output(read_k)`.
- `prev` ordering and `keys 0..k` match `dfly2_ref.correct(h[:k+1], prev[:k+1])[k]`; only rows `1..d` are corrected.

## 3. Target head / drafts

- Active DFly2 configs have `--tp 1`, so the target head's group is one device (`head_nm() == 1`); `draft_dfly2` checks
  this and errors clearly otherwise.
- The target head runs on `head_dev` (CUDA3) with dedicated `hx` (`[D]`) and `hlog` (`[vocab]`) buffers:
  `mv(hd, {job(hd.head, hx, hlog, 1, D, V)})` — the same operation `head_share(hd, 0, x, 1)` performs for `nm == 1`,
  without touching `hd.logits` / `hd.x` (the target's pending/stored rows stay intact).
- Host argmax (lower index on ties), `conf = 1.0f` each, `drafts_q = false` (greedy points; `verify` keeps exactness for
  sampled requests). Drafts are returned in row order `1..d`; `max_n`, `min_n`, `max_drafts`, `DS4_DFLY2_DEPTH` are
  honored as noted above. No confidence head; `conf_min`/`cum_min` are the caller's cut over the 1.0 confidences.

## 4. Integration

- `Model::draft_block()`: DFly2 → `g.df_block - 1` (5); DSpark unchanged. `Model::has_drafter()` true for either.
  New `Model::draft_ready()` (`ds4_model.cu:32074`): DFly2 → `dfly2_ready()` (`dfs.valid`, anchor==pos); DSpark →
  `n_mtp > 0`. New `Model::dfly2_enabled()`.
- `round()` (`ds4_main.cpp:500`): `drafter = spec && !dfly2_off && room > 1 && m.draft_block() > 0 &&
  m.draft_ready()`; `dfly2_off` is `DS4_DFLY2_DRAFT=0` in DFly2 mode (applies in CLI/serve/spec-eval).
- `--drafter dfly2` (`ds4_main.cpp:4289`): `o.dfly2=true`, `o.dspark=false`; drafting is now **on by default**
  (`spec` stays true). `DS4_DFLY2_DRAFT=0` (or `--dspark off`) forces `spec=false`; o.dspark stays false.
  `DS4_DFLY2_DEPTH=<1..5>` caps the draft depth (default 5). `DS4_DFLY2_LOG=1` prints
  `ds4: DFly2 draft: anchor ... at A=..., d drafts, X ms` per draft call; `Stats::draft_ms`/`draft_experts` accumulate.
- `--spec-eval` is allowed under DFly2; `--sampler-test` is refused (exit 2, DFly2 drafts are greedy points);
  `--parallel` and the pool are still refused at load (`ds4_model.cu:4433-4437`).
- Verify: `verify()` is unchanged; M1's `dfly2_commit_hidden(m, p0+m)` after rollback (`ds4_model.cu:23520`) refreshes
  `dfs.anchor/hidden_row/picks_row`; the next round's `draft_ready()` is true. `draft_dfly2` reads target rings/picks/
  `prev_hidden` only, writes CUDA0/head scratch (and dedicated head buffers), suppresses and restores ablation; it does
  not advance `pos`, change tokens/`dfs`/target rings/source ckv/`hd.logits`/`hd.x`.
- `spec_bufs()` (`ds4_model.cu:1664`) now includes `g.n_dfly2 > 0`: verify under DFly2 needs `d_ints`/`d_specq`,
  `h_idx`, and the target layers' `ring_bak`/`c_snap`/`c_rows` verify backups. In normal CLI/serve `o.lookup` is true by
  default (`--suffix-draft` default 3), so those were already allocated there; with `suffix_draft=0` (spec-eval) they were
  not, which was the first lead test's illegal memory access on `d_ints`.
- DraftCost (`DS4_DRAFT_COST`): bypassed for DFly2 in M4 (fixed depth; log line says so). The cost-aware depth policy is
  M5; `DS4_DFLY2_DEPTH` (or `--spec-eval`, which never uses DC) gives depth 3 vs 5 comparisons now.
- Logs: load/describe lines now say `M4: correction/head drafts`. `--spec-eval` reports drafts kept, drafting/verifying
  ms per round, per-position table and confidence table; CLI `--verbose`/stderr `dspark:` line reports rounds, offered,
  accepted, drafting ms/round (when `spec && rounds > 0`).

## 5. Tests / commands (lead runs GPU; server untouched)

```bash
source /tmp/ds4-active-env.sh
BASE=(--pack /mnt/nvme/DeepSeek-V4.1-Flash-1214-2.9bpw/maya-ds4-dfly2 \
  --expert-profile /tmp/profile-43.bin --profile-readonly --max-context 1048576 --reserve-mib 350 \
  --cpu-threads 38 --verbose --mmap-experts on --prefill-chunk 8384 --tp 1 --dspark-conf 0.60 \
  --ablate /home/gopi/maya-ds4-1214-rnd/ds4-1214-ablate-r25.gguf --ablate-layer 1 --ablate-scale 3.0 \
  --ablate-default off)
IDS=1,2,3,4,5,6,7,8,9,10,11,12,13,14

# 1) token identity (greedy; same pack/env/ids; identical placement)
DS4_DFLY2_DRAFT=0 ./build-check/maya-ds4 "${BASE[@]}" --drafter dfly2 --ids $IDS --n 64 > /tmp/m4-nodraft.out 2>/tmp/m4-nodraft.log
DS4_DFLY2_DRAFT=1 DS4_DFLY2_LOG=1 ./build-check/maya-ds4 "${BASE[@]}" --drafter dfly2 --ids $IDS --n 64 > /tmp/m4-draft.out 2>/tmp/m4-draft.log
diff <(tr -d '\n' </tmp/m4-nodraft.out) <(tr -d '\n' </tmp/m4-draft.out) && echo IDENTICAL
# sampled exactness: add --temperature 0.7 --seed 42 to both

# 2) --spec-eval acceptance/timing (no DC; no lookup)
printf '%s\n' "$IDS" > /tmp/m4-prompts.txt
DS4_DFLY2_LOG=1 DS4_ROUND_LOG=/tmp/m4-round.log ./build-check/maya-ds4 "${BASE[@]}" --drafter dfly2 \
  --spec-eval /tmp/m4-prompts.txt --n 64
DS4_DFLY2_DEPTH=3 ./build-check/maya-ds4 "${BASE[@]}" --drafter dfly2 --spec-eval /tmp/m4-prompts.txt --n 64
DS4_DFLY2_DEPTH=5 ./build-check/maya-ds4 "${BASE[@]}" --drafter dfly2 --spec-eval /tmp/m4-prompts.txt --n 64

# 3) M3 probe regression (--n 1 does not draft)
DS4_DFLY2_DUMP=/tmp/dfly2-m1.bin DS4_DFLY2_PROBE=1000 DS4_DFLY2_PROBE_DIR=/tmp/dfly2-probe \
  ./build-check/maya-ds4 "${BASE[@]}" --drafter dfly2 --ids $IDS --n 1
python3 tools/ds4/dfly2_trace.py --gguf /mnt/nvme/mxxm/DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf \
  --dump-dir /tmp/dfly2-probe --tol 0.05
```

Results so far (lead, 13:23 binary, before the `vpp=H` rope fix and the spec_bufs fix): greedy 64-token identity PASS;
CLI drafts ~36-60 ms per round and 2.46 tokens/round; `--spec-eval` crashed in `verify` on null `d_ints` (fixed).
The 13:29 reload fixes both; results to be updated by the lead.

## 6. Deviations / limitations / risks

- **Correction code is GPU-unverified** at the time of writing except that greedy token identity held (drafts are points,
  so wrong drafts do not change verified tokens). Highest-risk indexing points if acceptance is low: `block_gate_bias[h][k]`
  / `rel_bias[h][k-j]`, correction context read (window+picks only), and `corr_oa_sl` row views.
- **`head_nm() != 1` is refused**: M4 needs a single-device head group (true for `--tp 1`); no multi-device head path.
- **Source-20 ckv replica must be on CUDA0** (active split); otherwise a clear error.
- **DraftCost is bypassed** for DFly2 in M4; fixed depth 5 (or `DS4_DFLY2_DEPTH`). M5 adds cost/policy; `--spec-eval`
  never uses DC.
- **Stage block keys remain BF16** (M3-accepted); correction keys are F32 exactly as the reference. An exact F32-tail
  stage attention is still optional M3b.
- **Serial correction + head**: each draft row reads the correction dense matrices and the 0.5 GB target head; 5 rows
  is ~5 head reads and ~5 correction passes (cost warning in hooks §3.4). Measured `draft_ms` is the metric; batching
  or head-on-CUDA0 alternatives are M6.
- **`--graphs-check` / CUDA graphs with drafting** are untested; draft runs outside graphs and target scratch buffers
  are recomputed, but this needs validation in M5.
- **`--serv` (serve loop) with DFly2**: `round()` is shared, so single-conversation serve should draft; not yet tested
  in M4 (`--parallel`/pool refused).
- **M3 probe edge**: with drafting now default, a probe run with `--n > 1` will draft after writing the trace; use
  `--n 1` or `DS4_DFLY2_DRAFT=0` for a pure M3 regression.
- **`DS4_DFLY2_DRAFT=0`** disables DFly2 drafting (CLI/serve/spec-eval); it does not unload DFly2 (placement identical).
  Prompt lookup (`--suffix-draft`, default 3 in the CLI) is a separate existing feature and still works if
  enabled: for a strict no-draft/no-lookup A/B add `--suffix-draft 0` (or `--dspark off`); `--drafter off` would
  not load DFly2 at all and is not the placement-matched control.
- `--sampler-test` remains DSpark-only; `--spec-eval` is the DFly2 acceptance tool.
- `meta.json` `keys` in M3 traces still include the `.f32`/`.i32` suffix; `tools/ds4/dfly2_trace.py` handles both.
