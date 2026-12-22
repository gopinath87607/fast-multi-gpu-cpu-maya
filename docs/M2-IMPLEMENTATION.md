# DFly2 M2 — weight loading, placement, caps, profile safety

Status (2026-12-22): **code complete, build green** (`ninja -C build-check maya-ds4 -j 12`, exit 0, binary
`build-check/maya-ds4` 12:40:46), CPU-only config/tensor validation on the real pack passed.  GPU load / token
identity / dump tests are run by the lead (the server occupies all GPUs); results are recorded in the lead's
hand-off / `DFLY2-PORT.md`.  No DFly2 forward or drafting exists yet (M3/M4); target outputs are intended to be
unchanged.

Scope: `docs/DFLY2-HOOKS.md` §1.5 and §5 M2.  Files changed: `src/ds4/ds4_model.cu`, `src/ds4/ds4_main.cpp` (and
`docs/M2-IMPLEMENTATION.md`); `src/ds4/ds4_model.hpp` already had M1's `Options::dfly2`, `Model::dfly2_ready()`,
`Model::dfly2_dump()` (unchanged in M2).  Nothing in `src/nemochonk/*`, `tools`, `data` or other docs was touched.

## 1. Mode: `--drafter dfly2` vs `--drafter dspark`

* `--drafter dfly2` (`ds4_main.cpp:4287-4310`): sets `o.dfly2 = true`, **`o.dspark = false`**, `spec = false`;
  after option parsing `if (o.dfly2) { o.dspark = false; spec = false; }` (`ds4_main.cpp:4404-4407`).
  `Impl::load` also forces `o.dspark = false` at entry (`ds4_model.cu:4340`), and `g.n_mtp` is zeroed right after
  `Geo::from` (`ds4_model.cu:4361-4362`), so the pack's `mtp.*` blocks are never loaded in DFly2 mode.
* `--drafter dspark` / normal config: unchanged (`o.dspark = true`, `o.dfly2 = false`); the DFly2-augmented pack still
  loads the `mtp.*` blocks and decodes as the baseline.  Size-estimate loops over `pk.t` (`file_experts`, `chunk`,
  borrow room, `draft_spread`, `mixed_plan`) now skip `dfly2.*` rows (`ds4_model.cu:4970`, `5001`, `6616`, `9438`,
  `30911`), so the same pack gives the DSpark/normal path the same estimates as the plain target pack.
* `--drafter off` still loads DSpark unless `--dspark none` (existing semantics); `--spec-eval` / `--sampler-test`
  remain refused under `--drafter dfly2` until M4 (`ds4_main.cpp:4450`).
* Refused in DFly2 mode (M1): `--parallel`, pool (`--remote-part` / `--part-serve` / `MAYA_MIXED_FRONT`), target
  layers in a tensor-parallel group; M2 additionally refuses a TP group on the lead device for the stage layers
  (`ds4_model.cu:5307`).  `--threads on` with `--tp 1` is fine.

## 2. Config/validation and `Geo`

`Geo` now carries `n_dfly2` (`ds4_model.cu:580`), set to `g.df_stages` (3) when `o.dfly2` and validation pass
(`ds4_model.cu:4441`).  `Geo::from` already parses the `dfly2.*` config rows from M1 (`dfly2.kind`,
`block_count`, `block_size`, `target_{kv,index}_layers`, `mask_token_id`, attention/rope/hyper-connection/expert/
swiglu keys).

`Impl::load` validates before any tensors load (`ds4_model.cu:4340-4448`):

* `dfly2.kind == "dfly2"`, 3 stages, block 6, both target lists `28,32,36`, each `< nl` and ratio 1;
* geometry against the target: hidden/heads/head_dim/q_lora/o_lora/o_groups/ff/hc/sinkhorn/window/index_topk,
  128 experts / 3 active / 1 shared, compressed-rope base/factor/orig/betas, eps/hc_eps/route_scale, causal=0,
  single_pass=1, sample_from_anchor=0, has_confidence_head=0, stage compress ratios all 0, mask token in vocab,
  clamp list widths;
* target layers tagged with `df_stage`/`df_target` (`ds4_model.cu:5091-5096`), each has `ix_src`, a source and one
  common compressed-KV source (targets 28/32/36 share layer 20), and the three stage layers exist from
  `g.nl + g.n_mtp + st` (`ds4_model.cu:5116-5167`).

`dfly2_validate` (`ds4_model.cu:8955-9031`) checks **every expected DFly2 tensor's name, dtype and shape** before
loading (globals, per-stage dense weights, 128×3 expert matrices per stage), and reports totals:
`ds4: DFly2 weights: 3 stages (layers 40-42), dense 532.3 MB, globals 340.7 MB, experts 7.22 GB (3 x 128, 18.80 MB each); ...`

## 3. Stage layers

`L` is sized `g.nl + g.n_mtp + g.n_dfly2` (`ds4_model.cu:5058`).  Stage layers at `g.nl + g.n_mtp + st`
(40, 41, 42 in DFly2 mode) are set up at `ds4_model.cu:5060-5090` with:

* `name = "dfly2.stage.<st>."`, `l.dfly2 = true`, `l.mtp = true` (so trunk-only machinery leaves them out and the
  loader/placement treats them as drafter blocks), `l.df_stage = st`, `l.df_target = targets[st]`;
* `l.n_exp = g.df_n_exp` (128), `l.k_exp = g.df_k` (3), `l.ratio = 0`, no compressor/indexer/Engram/source;
* `expert_layout(l)` → `expert_layout_mx` (MXFP4 gate/up/down; 18.80 MB per expert; `l.mx_file = 43`, the DFly2 GGUF).

Dense weights are loaded by the existing `load_dense` ray (`ds4_model.cu`): target-style names
`dfly2.stage.N.attn.{wq_a,wq_b,wkv,wo_a.slice.0..7,wo_b}.weight`, `attn.{q_norm,kv_norm}.weight`,
`attn.attn_sink`, `attn_norm.weight`, `ffn_norm.weight`, `hc_attn_fn/scale/base`, `hc_ffn_fn/scale/base`,
`ffn.gate.weight` BF16, `ffn.gate.bias`, `ffn.shared_experts.w{1,2,3}.weight`, plus `layer_state`'s ring/table.
`load_experts` sees `has_mx` and calls `load_experts_mx` for the stage experts in VRAM; the CPU-lane ones are mapped
in place from the DFly2 GGUF (`place_experts`' MXFP4 branch, `l.host[e] = mx_mat(...)`).

M1 target tagging (`g.dfly2 && !l.mtp`) is unchanged; stage layers have `l.df_stage` too (M2), so the M1 validation
and capture hooks explicitly skip `l.dfly2` (`dfly2_save_picks`, `layer_chunk`, `attn_sel`, TP check).  Target
layers 28/32/36 and the M1 picks/prev_hidden capture/dump are unchanged.

## 4. Dfly2W globals

`Impl::Dfly2W` (`ds4_model.cu:1505-1519`) holds the fusion / correction / output-norm weights, loaded on `df_dev`
by `load_dfly2_globals` (`ds4_model.cu:9033-9062`, called at the end of `load_dense` for `di == df_dev`,
`ds4_model.cu:9224`):

* `mat()` (Q8_0/BF16 → `mat_bf16`): `fusion.eh_proj`, `corr.{attn_q_a,attn_q_b,attn_kv,attn_output_a,
  attn_output_b,ffn_gate,ffn_up,ffn_down,block_gate}`.  `corr.attn_output_a` is the pack's single
  `[8192,4096]` Q8_0 matrix (not pre-split into 8); M4 can slice it or use it whole.
* `f32()`: `fusion.{enorm,hnorm,gate}`, `output_norm`, `corr.{hidden_norm,embed_norm,attn_q_a_norm,
  attn_kv_a_norm,attn_sinks,block_gate_bias,block_rel_bias,block_sinks}` (bias tables flat `[heads][16]`).

All allocations count in `d.weights`; `df_glob_b` is added to the CUDA0 dense-room check and `need_sum`
(`ds4_model.cu:5194-5195`, `5364`).  Sizes validated by `dfly2_validate` and reported in the weights log.

## 5. Placement, caps, VRAM

* **Centralized on `devs[0]` (CUDA0 in the active config):** after the general/`DS4_SPLIT` assignment, the three
  stage layers are forced to `grp = devs[0].grp`, `dev = 0`, `nm = 1` (`ds4_model.cu:5307-5321`); `df_dev = 0` and
  `dfw.dev = 0`.  The lead device's group must be one GPU.  Target layers keep the split `DS4_SPLIT` gives them.
* **Caps:** `draft_caps` (`ds4_model.cu:9516-9560`) in DFly2 mode parses `DS4_DFLY2_VRAM` (or `MAYA_DS4_DFLY2_VRAM`):
  one value or three, each `0..128`; unset defaults to **20 experts per stage** (60 expert slots, 1.128 GB).
  `DS4_DRAFT_VRAM` (the active config's `MAYA_DS4_DRAFT_VRAM=32`) is ignored with one log line instead of failing
  with "no DSpark blocks".  `vram_cap` (`ds4_model.cu:9505`) uses the same `draft_vram` vector for DSpark blocks and
  DFly2 stages, indexed by stage.
* **Default 20 rationale:** on the active 2.9 bpw pack the DSpark CUDA0 footprint is ~0.299 GB dense + 3×32 experts
  (~1.703 GB) = ~2.00 GB; DFly2 puts 873.0 MB of stage dense + globals on CUDA0.  Taking 60 DFly2 slots (1.128 GB)
  leaves the CUDA0 target-expert budget within ~1 MB of the DSpark baseline, so target VRAM expert placement and
  target tokens stay as before.  `DS4_DFLY2_VRAM=0` puts all DFly2 experts on the CPU lane; `=32`/`=128` trades
  target VRAM slots for DFly2 experts.
* **Head-GPU placement reserve:** in DSpark baseline, the head GPU (CUDA3) also held the head-side DSpark weights
  (markov head, confidence head, final norm: 132.4 MB).  In DFly2 mode those are not loaded; `df_head_reserve`
  (`ds4_model.cu:4452-4463`) sums those pack rows and `dalloc`s the same bytes as scratch on `head_dev` before the
  expert plan (`ds4_model.cu:5613-5620`), keeping the CUDA3 target-expert budget identical to the DSpark baseline.
  `DS4_DFLY2_KEEP_PLACEMENT=0` disables the reserve and lets the target layers use the 132 MB.
* **DSpark tail / placement:** DFly2 stages are `l.mtp = true`, so `place_experts` places them first (before the
  target layers) with `vram_cap`, as it does DSpark blocks; the rest of DFly2 experts stay on the CPU lane in place
  from the GGUF (no host copy, no read-ahead).  The stage slot split keeps a cache spare: e.g. cap 20 allocates 20
  slots/stage (19 static + 1 spare), so `l.n_slots = 20`, `l.n_vram = 19`, `l.n_slots - l.n_vram` on CPU lane.
* Logs: `ds4: DFly2 VRAM caps: ...`, per-stage `ds4: DFly2 stage N (target layer T): 20 of its 128 experts in VRAM,
  at most 20 ...`, summary `ds4: DFly2 on CUDA0: 3 stages + fusion/correction ... experts ...` (the summary counts
  static `l.n_vram`; the per-stage line counts `l.n_slots` including the spare), and `describe()` has a DFly2 line
  (`ds4_model.cu:12129-12136`).

## 6. Profile handling (n_mtp = 0 in DFly2 mode)

`prof` is now sized `L.size() * g.n_exp` (`ds4_model.cu:5928-5930`): 43×384 = 16512 counts in DFly2 mode (40 target +
3 stage rows), same as the 43-row baseline file; DSpark and normal modes keep their old sizes (43 and 40 rows).
`rcnt` (`ds4_model.cu:5568`), `dev_count` (`ds4_model.cu:30707-30710`) and `add_dev_counts`
(`ds4_model.cu:30715-30720`) are sized/guarded by `L.size()`.

* Loading (`ds4_model.cu:5928-5963`): a file with `n == p.size()` (43-row file in DFly2 mode) is copied whole; a
  `n == nl*n_exp` file (40-row file) is copied into the target rows with the tail zero.  In DFly2 mode the non-target
  rows (40-42) loaded from a 43-row file are saved into `prof_tail` and **zeroed in `prof`**, so DFly2 stage placement
  and `dseen` never read stale DSpark counts.
* Saving (`ds4_model.cu:30705-30711`): in DFly2 mode `save_profile` restores `prof_tail` into rows `[nl, L.size())`
  before writing, so the shared profile stays 43 rows with its DSpark-block rows preserved; a DFly2 run never shrinks
  the file or zeroes the DSpark rows.  Target rows accumulate this run's target routing counts as usual.
  `--profile-out` still writes the run's own count difference.
* The 43-row profile used by the active config (`data/expert-profile-1214-2.9bpw-workload.bin`) loads as target rows
  0-39; test runs should still prefer a copy + `--profile-readonly` (as the lead planned with
  `/tmp/ds4perf/profile-43.bin`) so a test never mutates the shared file.

## 7. Commands for the GPU test

Use a coordinated window with the server stopped (the active config saturates all GPUs); then:

```bash
cd /home/gopi/strata-deepseek4
cp -f data/expert-profile-1214-2.9bpw-workload.bin /tmp/profile-43.bin
python3 - <<'PY' > /tmp/ds4-active-env.sh
import json, shlex
c = json.load(open("/home/gopi/strata-deepseek4/maya-ds4-1214-1m.json"))
for k, v in c["env"].items(): print(f"export {k}={shlex.quote(v)}")
PY
source /tmp/ds4-active-env.sh
BASE=(--pack /mnt/nvme/DeepSeek-V4.1-Flash-1214-2.9bpw/maya-ds4-dfly2 \
  --expert-profile /tmp/profile-43.bin --profile-readonly \
  --max-context 1048576 --reserve-mib 350 --cpu-threads 38 --verbose --mmap-experts on \
  --prefill-chunk 8384 --tp 1 --dspark-conf 0.60 \
  --ablate /home/gopi/maya-ds4-1214-rnd/ds4-1214-ablate-r25.gguf --ablate-layer 1 --ablate-scale 3.0 --ablate-default off)
# baseline DSpark from the same augmented pack
./build-check/maya-ds4 "${BASE[@]}" --drafter dspark --ids 1,2,3,4,5,6,7,8,9,10,11,12,13,14 --n 8 > /tmp/tok-dspark.txt
# DFly2 M2: stages+globals loaded, no DSpark blocks, plain steps, M1 dump still written
DS4_DFLY2_DUMP=/tmp/dfly2-m2.bin ./build-check/maya-ds4 "${BASE[@]}" --drafter dfly2 \
  --ids 1,2,3,4,5,6,7,8,9,10,11,12,13,14 --n 8 > /tmp/tok-dfly2.txt
diff /tmp/tok-dspark.txt /tmp/tok-dfly2.txt
python3 tools/ds4/dfly2_dump.py /tmp/dfly2-m2.bin
```

Useful variants: `DS4_DFLY2_VRAM=0` (all DFly2 experts CPU lane), `DS4_DFLY2_VRAM=32`, or
`DS4_DFLY2_VRAM=19,20,21`; `DS4_DFLY2_KEEP_PLACEMENT=0` (drop the 132 MB head reserve); `--drafter dspark` from
the base pack `maya-ds4` as the absolute baseline.  A long prompt (`140` tokens) exercises the M1 chunk-path
capture; `--n 1` keeps the dump at the prompt's context.  CPU-only validation (no GPU touched) was run by the
implementer:

```bash
CUDA_VISIBLE_DEVICES="" ./build-check/maya-ds4 --pack .../maya-ds4-dfly2 --drafter dfly2 --tp 1 \
  --expert-profile data/expert-profile-1214-2.9bpw-workload.bin --ids 1,2,3 --n 1
# ds4: DFly2: 3 stages, block 6, target layers 28/32/36 (weights + target context capture; M2: no drafts)
# ds4: DFly2 weights: 3 stages (layers 40-42), dense 532.3 MB, globals 340.7 MB, experts 7.22 GB (3 x 128, 18.80 MB each)
# maya-ds4: no CUDA device
```

## 8. Deviations / limitations / risks

* **No DFly2 forward or drafting yet.** `Dfly2W` and the stage layers are loaded and placed only; M3 (fusion + 3
  stages + output norm) and M4 (correction + head + `Model::draft`) will consume them.  `dfly2_ready()` is exposed
  but `round()` still gates on `spec`/`draft_block()`.
* **Centralized placement only.** All stages + fusion/correction/output_norm live on `devs[0]`; no `DS4_DFLY2_GPU`
  override, no colocated layout, no TP groups for target layers or the lead device.  `--parallel` and the pool are
  refused in DFly2 mode.
* **Default cap 20/stage is a baseline-placement heuristic** for the active split/pack; it can be overridden with
  `DS4_DFLY2_VRAM` (one or three values).  The 132 MB head reserve assumes the baseline DSpark blocks' head-side
  weights were on the head GPU; `DS4_DFLY2_KEEP_PLACEMENT=0` disables it.  If the lead's token-identity test shows a
  mismatch, the first knobs are `DS4_DFLY2_KEEP_PLACEMENT=0` and `DS4_DFLY2_VRAM=19..22`; a follow-up can compute
  the cap from the pack's `mtp.*` rows and the effective DSpark cap instead of the fixed 20.
* **CPU-lane DFly2 experts are in place from the DFly2 GGUF**, not copied or read ahead; stage execution (M3/M4) will
  read them through the page cache/CPU lane.  The 11 GB DFly2 GGUF stays where `dfly2_pack.py` references it.
* **`corr.attn_output_a` is stored whole** as one `[8192,4096]` Q8_0 matrix (`dfw.corr_oa`), not as 8 slices;
  `corr.block_gate_bias`/`block_rel_bias` are flat `[64][16]` F32 buffers.
* **Profile save preservation is reasoned, not yet GPU-tested**: `prof_tail` restores rows 40-42 on save in DFly2
  mode; test with a copy + `--profile-readonly` first and compare the copy's size/counts after a non-readonly run.
* **`--pack-info`** is outside this milestone's write scope and still describes `dfly2.*` rows as before; the
  runtime load log is the DFly2 summary.
* **M1 dump** continues to work (target layers 28/32/36 unchanged; `dfly2_dump.py` format unchanged; stage layers are
  excluded from capture hooks by `l.dfly2`).  The dump is still per-capture overwrite; window rows / source-20 ckv
  rows remain the M1 TODO.
* **DSpark from the same pack** is untouched (`g.n_dfly2 = 0`, `o.dfly2 = false`, no stage layers, no DFly2 globals,
  no head reserve, old `prof`/caps/placement logic); `dfly2.*` rows are excluded from the non-DFly2 size-estimate
  loops.
