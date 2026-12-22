# DFly2 → maya-ds4: engine hooks and integration plan

Read-only design milestone (2026-12-22).  Scope: what exactly the DS4 engine must load, capture and
compute to draft with Tencent AngelSpec DFly2 (`DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf`) beside
our EXL3 2.9bpw target; where the changes go; what is reusable; what is new; and the staged path to a
measured A/B against DSpark.  All paths below are relative to `/home/gopi/strata-deepseek4` unless
absolute.  Line numbers are from this checkout (`src/ds4/ds4_model.cu` is the current 30,594-line file).

Reference material read: `/tmp/llmx/docs/SPECULATIVE.md` §12 (lines 539-569),
`/tmp/llmx/tools/dfly2_reference.py` (forward 150-212, paired inputs 255-288),
`/tmp/llmx/src/model/arch/deepseek4/dspark.hpp` (roles/slots 27-36, `pair_picks` 230-252,
`plan_dfly2` 254-331, `dfly2_rows` 333-346, `dfly2_draft` 348-448, `normalize_drafter` 452-540),
and `/tmp/llmx/src/model/arch/deepseek4/model.hpp` (Window/BlockRead 420-437, paired attention
569-668, `block_read` 668-686).  New local tools already in the tree:
`tools/ds4/dfly2_info.py` (metadata/tensor dump), `tools/ds4/dfly2_pack.py` (sidecar pack copy),
`tools/ds4/dfly2_ref.py` (NumPy/torch-free reference forward, tiny/npz/gguf modes,
`forward` 719, `draft` 642, `correct` 676, `attention` 562, input schema 853-908, `gguf_args` 1272).
Generated pack: `/mnt/nvme/DeepSeek-V4.1-Flash-1214-2.9bpw/maya-ds4-dfly2` (44 files; now 1258
`dfly2.*` rows with engine-style `dfly2.stage.N.` names, split `wo_a` and experts; see its
`ds4.txt` / `tensors.txt`; the naming discussion in §1.4 was against the earlier raw-name pack).

---

## 0. Verified geometry and facts (baseline)

Target pack `/mnt/nvme/DeepSeek-V4.1-Flash-1214-2.9bpw/maya-ds4/ds4.txt` (current server pack):
40 target layers; `sliding_window 128` (line 30), `index_topk 512` (37), `compress_rope_theta 160000` (32),
`compress_ratios 0,0,2×18,1×20,0,0,0` (31), `kv_source_layer_ids 2,8,14,20` (33),
`index_source_layer_ids 2,8,14,20,24,28,32,36` (34), `candidate_source_layer_id 20`,
`moe_intermediate_size 2304` (3), `hc_mult 4` (41), `num_nextn_predict_layers 3` (52),
`dspark_block_size 5` (53), `dspark_noise_token_id 128799` (54), `dspark_target_layer_ids 37,38,39` (55),
`model_dir /mnt/nvme/DeepSeek-V4.1-Flash-1214-2.9bpw` (69).

Consequences for the three DFly2 target layers **28/32/36**:
- They are ratio-1 layers (`compress_ratios[28,32,36] == 1`), all reading KV source **layer 20**
  (`svc` index 3): `Layer::ratio=1`, `Layer::src=3`, `Layer::ik_src=3`, `Layer::kv_src=false`,
  `Layer::owns_k=false`, `Layer::ix_src=true`, `Layer::uses_cand=true` (loader 4875-4894;
  `Layer` fields 939-1090).
- Each has its **own** window ring `L[t].win` (128 rows of `kKvFp8`, 528 B/row, `win_rb()`;
  `ds4_kernels.cuh:24-37`) holding its own `wkv` projection, roped with the compressed rope
  (`freqs_comp`, because `l.ratio=1`; `layer()` 28148, 28513; `layer_chunk` 23163).
- Their compressed latents are the rows of **source 20's** `srcs[3].ckv` (ratio-1 rows of `kKvFp4`,
  288 B/row), roped with the compressed rope at compressed positions (written at 27886-27903,
  28043-28072, 23240-23262, 23344-23353).  Every device that reads ratio-1 layers (including CUDA0,
  CUDA1, CUDA3) holds a replica: `Src::ckv` per device (5228-5245), `replicate()` (27816-27833).
- Their **indexer picks** are the top-k of their own indexer query over source 20's index keys, with
  layer 20's candidate blocks for long contexts; they land in `d.topk` (window path, 28006/28022/28072)
  or `c.topk` (chunk path, 23329/23339), i.e. **indices into `srcs[3].ckv`**.
- Final-normed hidden before the anchor is computed by the target head's norm: `head_rows_dev`
  (26565-26574) runs `hc_pre_norm(d.h + t0*H*D, d.pre + t0*8, d.norm_w, ...)` into `d.x`; the target
  `head_share` (26514-26562) multiplies `d.head`.  `d.x` is transient scratch overwritten next forward.

DFly2 GGUF verified (`tools/ds4/dfly2_info.py`; `dfly2_ref.py:1272`):
`dflash.kind=dfly2`, 3 stages, block size 6 (anchor + 5 drafts), target layers 28/32/36,
hidden 5120, 64 heads / 1 KV / head_dim 512, rope 64 YaRN base 160000, 128 experts / 3 active,
FF 2304, route_scale 1.5, shared 1, hc 4 / Sinkhorn 20, swiglu clamps 10 (stages only),
mask token 128799, no confidence head, non-causal, `sample_from_anchor=false`.
Bytes computed from the 94 tensors: **dense 873.0 MB** (3 stages × 177.4 MB + correction 284.9 MB +
fusion 55.8 MB), **experts 7.219 GB** (3 × 2.4065 GB; 18.80 MB/expert), total 8.092 GB.
94 tensors: 48 F32, 33 Q8_0, 4 BF16, 9 MXFP4 (3 expert stacks × 3 roles); no embedding/head.

Current server (log `maya-ds4-1214-1m.log`): 4 GPUs, `DS4_SPLIT=5,5,5,6,5@0,3@1,3@2,8@3`:
CUDA0 = layers 0-4 and 21-25 **plus DSpark blocks 40-42** (line 121: 658 MiB free),
CUDA1 = 5-9 and 26-28 (661 MiB free), CUDA2 = 10-14 and 29-31 (663 MiB free),
CUDA3 = 15-20 and 32-39 **+ head** (653 MiB free; `head_dev=L[39].dev` 5061).
So target layer 28 is on CUDA1, layers 32/36 and the head are on CUDA3; DSpark is on CUDA0
(`d_dev=0`, `MAYA_DS4_DRAFT_VRAM=32`, `DS4_SPLIT` 5029-5037).  Current DSpark footprint in this pack:
dense 431.3 MB, experts 6.812 GB (17.74 MB/expert); 32/128 per block in VRAM = 1.70 GB, the rest CPU
lane.  **Server on 8080 is live and all GPUs are occupied — do not restart it for benchmarks without
coordination.**

---

## 1. Weight loading for our EXL3 target pack

### 1.1 What `Pack` is and is not

`struct Pack` (`ds4_model.cu:400-563`) loads exactly **one directory**: `ds4.txt`, `tensors.txt`,
`engram.bin` (`Pack::load` 436-534), opens every `file <i> <name>` under `ds4.txt`'s `model_dir`
(487-495), and optionally pre-maps them when `format gguf` (496-505).  There is no second-pack
mechanism and no engine-side GGUF header parser (GGUF parsing lives only in `tools/ds4/pack_gguf.py`).
`pk.gguf` is a global pack property and switches target paths (e.g. `hc_q8`, head handling, expert
loaders); setting it for an EXL3 target would be wrong.

Mix-and-match *does* already work for reading GGUF-dtype tensors out of an EXL3 pack:
- `Pack::read`/`read_at` (556-561) serve any file with pread when not `format gguf`;
- `Pack::map(file)` (424-434) works for any file; `place_experts` maps MXFP4 expert files even in a
  non-GGUF pack (`9944-9948`: "a GGUF's (or mixed-pack MXFP4 MTP's): read in place from the file's
  mapping");
- `mat()` (3424-3427) auto-detects a dense `<pre>.weight` whose dtype `gguf_dense()` accepts, and
  sends it to `mat_bf16` (3231-3360); `f32()` (3519-3556) reads F32/F16/BF16/Q8_0;
  `gate()` (3561-3591) reads BF16 routers; `f16raw()` (3592-3621) reads F32/BF16/Q8_0/F16;
- MXFP4 / low-bit experts: `expert_layout` (3866-3880) → `expert_layout_mx` (3667-3710),
  `load_experts_mx` (10067-10273), `set_vm` (8774-8787), `cpu_experts_mx` (13207-13345),
  `gg::win_experts`/`mv` dispatch (`mv_any` 21426-21437).

### 1.2 Options evaluated

| Option | What it needs | Verdict |
|---|---|---|
| A. Second `Pack` sidecar object | Second `Pack::load`; replicate every dense/expert loader and device/budget path; `Pack::load` hard-requires `engram.bin`; `pk.gguf` is global | **No** — high duplication, risk of two placement/profiling worlds |
| B. **Pack copy with added `dfly2.*` rows** (`tools/ds4/dfly2_pack.py` already produces this) | Copy metadata/tokenizer (13 MB), keep `model_dir` from the target pack, add one `file` row for the GGUF and `t` rows into it; target tensors untouched | **Recommended; minimal viable** — same pattern as `pack_gguf.py --drafter` (630-668) and `drafter_from_gguf.py` (52-148) for DSpark, and `pack.py --drafter-experts` (258-280) for EXL3 packs |
| C. In-engine GGUF sidecar reader | C++ GGUF header/metadata parser + append to `Pack::t`; duplicates `dfly2_pack.py`; no existing C++ reader | No |
| D. Convert DFly2 tensors to EXL3 | Weight conversion tool + lossy quant; experts become EXL3 instead of MXFP4 | No — DFly2 rights/quality and 8 GB already fit as MXFP4/Q8_0 |

The pack copy exists at `/mnt/nvme/DeepSeek-V4.1-Flash-1214-2.9bpw/maya-ds4-dfly2`: 44 files
(43 target shards + `../mxxm/DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf`), 1237 `dfly2.*` rows
(9 expert stacks × 128 split + 85 others), `dfly2.*` config from `dflash.*`, `engram.bin` copied,
`model_dir` unchanged.  `--pack-info` resolves all files; note it currently reports the DFly2
expert rows as "dense tensor in MXFP4" and counts them in dense bytes because `ds4_packinfo.cpp`
(257-360, 540+) only knows `layers.` / `mtp.` names; the original pack already prints
"pack-info: the pack cannot load" for F8_E8M0 Engram scales, so this is cosmetic but should be
fixed when DFly2 is recognized.

### 1.3 Dtypes: all supported, no new quant kernel

| DFly2 tensor | GGML type | Engine path |
|---|---|---|
| 33 dense matrices (`attn_*`, `fusion.eh_proj`, `corr.ffn_*`, `corr.attn_*`, `ffn_*_shexp`) | Q8_0 | `mat()`→`mat_bf16()`→`gg::mv` |
| 48 F32 (norms, sinks, biases, `hc_*_fn`, `block_gate_bias`, `block_rel_bias`, `fusion.gate`) | F32 | `f32()` (+ raw indexing for bias tables) |
| 4 BF16 (`ffn_gate_inp`, `corr.block_gate`) | BF16 | `gate()` / `mat_bf16()` |
| 9 MXFP4 expert stacks | MXFP4 | `expert_layout_mx`/`load_experts_mx`/`cpu_experts_mx`/`gg::mv` |

No MXFP4 dense exists in DFly2 (`gguf_dense` rejects it anyway, 3406-3409).  `F16` is supported but
unused.  Whole pipeline is already proven by the GGUF/MXFP4 DSpark path.

### 1.4 Naming contract: current `dfly2_pack.py` output vs loader expectations

`dfly2_pack.py` currently emits (lines 92-108):

- stage dense: `dfly2.stage.<N>.<gguf-name>` e.g. `dfly2.stage.0.attn_q_a.weight`,
  `dfly2.stage.0.attn_kv_a_norm.weight`, `dfly2.stage.0.ffn_gate_shexp.weight`,
  `dfly2.stage.0.attn_output_a.weight` (one [8192,4096] tensor), `dfly2.stage.0.hc_attn_fn.weight`;
- stage experts: `dfly2.stage.<N>.experts.<e>.{w1,w2,w3}.weight`;
- globals: `dfly2.output_norm.weight`, `dfly2.fusion.*`, `dfly2.corr.*`.

Existing `load_dense` (8610-8790) and `expert_layout_mx` (3667) expect, under `l.name`:

- `attn.wq_a.weight`, `attn.q_norm.weight`, `attn.wq_b.weight`, `attn.wkv.weight`,
  `attn.kv_norm.weight`, `attn.attn_sink` (no `.weight`), `attn.wo_a.slice.<g>.weight`,
  `attn.wo_b.weight`, `attn_norm.weight`, `ffn_norm.weight`, `hc_attn_fn` (no `.weight`),
  `hc_attn_scale`, `hc_attn_base`, `hc_ffn_fn`, `hc_ffn_scale`, `hc_ffn_base`,
  `ffn.gate.weight`, `ffn.gate.bias`, `ffn.shared_experts.w1.weight` (gate), `.w3` (up), `.w2` (down),
  `ffn.experts.<e>.w1/w3/w2.weight`.

Two clean choices: **(recommended)** make `dfly2_pack.py` emit target-style names under
`dfly2.stage.<N>.` (plus split `attn_output_a` into 8 `attn.wo_a.slice.<g>.weight`), then
`load_dense` + `expert_layout_mx` + `load_experts_mx` are reused almost verbatim for the three stage
layers; or keep the current names and add a translation table in the loader (and handle the unsplit
`attn_output_a` with `mat(..., part=g, np=8, cols=true)`, plus its `dense_bytes` accounting at
4904-4914).  Also needed in the packer/tool: copy `dflash.mask_token_id` (or `tokenizer.ggml.mask_token_id`)
into `ds4.txt` as `dfly2.mask_token_id` — currently it is not copied (only `dflash.*` keys, 117-130);
the target `dspark_noise_token_id=128799` happens to match.

### 1.5 Minimal viable loading plan

1. **Pack copy**: use `dfly2_pack.py` output; optionally add `dfly2.mask_token_id` and target-style/split
   names.  No target weight copy.
2. **Config (`Geo`, 577-605)**: add `bool dfly2; int df_stages, df_block, df_noise, df_exps, df_used, df_ff;`
   `std::vector<int> df_targets;` read from `dfly2.kind/block_count/block_size/mask_token_id/
   target_kv_layers/target_index_layers/expert_count/expert_used_count/attention.*/rope.*/
   hyper_connection.*/swiglu_clamp_*`.  Validate against target: hidden/head_dim/heads/q_lora/o_lora/
   o_groups/ff/hc/sinkhorn/eps match; `df_targets == target_index_layers == [28,32,36]`; each target
   layer < nl and has `compress_ratios[t] == 1` and one common `src` (layer 20); `df_block==6`,
   `df_stages==3`, `window==128`, `index_topk==512`; `dfly2.rope.freq_base == compress_rope_theta`
   (160000) and rope scaling equals target's; causal=false, single_pass=true, sample_from_anchor=false,
   has_confidence_head=false.  `dfly2_ref.py:1272-1365` has the same checks to mirror.
3. **Options / mode**: `--drafter dspark|dfly2|off` (or `--dfly2 on`), set `o.dspark=false` in DFly2
   mode so DSpark blocks (`mtp.*`) are not loaded and `g.n_mtp=0` (4850); add `g.n_dfly2=3` and
   `L.resize(g.nl + g.n_mtp + g.n_dfly2)` (4851).  Keep `mtp.*` rows in the pack so the same pack can
   still run `--drafter dspark` as baseline/fallback.
4. **Stage layers in `L`**: three `Layer`s at indices `g.nl+g.n_mtp + st`, with
   `l.dfly2=true`, `l.mtp=true` (so existing drafter/placement machinery treats them uniformly — but
   audit every `l.mtp`/`n_mtp` site below), `l.df_stage=st`, `l.df_target=targets[st]`,
   `l.name="dfly2.stage.<st>."` (target-style), `l.n_exp=128`, `l.k_exp=3`, `l.ratio=0`,
   `l.src=l.ik_src=-1`, `l.kv_src=l.ix_src=false`, `l.eg=-1`, `l.ff` uses global `g.ff=2304` (matches).
   `load_dense` then loads stage dense weights through the normal path (8610+); `expert_layout_mx`
   and `place_experts` map the DFly2 GGUF and set `l.host` (9944-9948); `load_experts_mx` loads any
   VRAM-held DFly2 experts (10067-10234, non-GGUF branch 10149-10154); `g.ff`, `g.heads`,
   `g.q_lora`, `g.o_lora`, `g.o_groups`, `g.hd`, `g.rd` already equal DFly2's geometry.
5. **Fusion / correction globals** (`Dfly2W` in `Impl`, loaded on the DFly2 device): `mat()` for
   `fusion.eh_proj` (Q8_0 [5120,10240]), `corr.attn_q_a` ([1280,10240]), `corr.attn_q_b` ([32768,1280]),
   `corr.attn_kv` ([512,10240]), `corr.attn_output_a` (8 slices), `corr.attn_output_b` ([5120,8192]),
   `corr.ffn_gate/up` ([5120,10240]), `corr.ffn_down` ([5120,5120]), `corr.block_gate` (BF16 [64,10240]);
   `f32()` for `output_norm`, `fusion.{enorm,hnorm,gate}`, `corr.{hidden_norm,embed_norm,attn_q_a_norm,
   attn_kv_a_norm,attn_sinks,block_gate_bias,block_rel_bias,block_sinks}`.  Bias tables are
   `[heads=64][slots=16]` row-major; index `h*16 + k`.
6. **Placement / VRAM (recommended for this host)**: put all three stages, fusion and correction on
   **CUDA0** (the device DSpark uses today), and leave the head on CUDA3.  Reasons: CUDA3 has only
   653 MiB free and colocating would need +696 MB dense (177 MB on CUDA1, 696 MB on CUDA3), forcing
   ~66 fewer target expert slots on CUDA1/3 (CPU lane is already the bottleneck); CUDA0 loses DSpark's
   431 MB dense + 1.70 GB VRAM experts (**2.13 GB freed**), enough for 873 MB DFly2 dense plus
   ~50-100 DFly2 experts while keeping group 0's target slots.  In this layout: fusion on CUDA0
   (copy 20 KB `prev_hidden` from CUDA3), stages on CUDA0, correction on CUDA0; per pass copy one
   corrected row (20 KB) to the head on CUDA3 and the argmax token back (4 B).  **CUDA0 already holds
   a current `srcs[3].ckv` replica** (layers 21-25 there read ratio-1 layer 20), so only the three
   target **window rings** (3×67.6 KB) + **picks** (3×2 KB) + `prev_hidden` (20 KB) need copying per
   round (~225 KB; no ckv gather).  If colocated (llmx placement: stage st on target layer's device,
   fusion/correction on head's device), no context copy is needed, but it costs the dense/slot room
   above; implement it behind a switch for later if the copy path shows overhead.  Either way verify
   `head_nm()` and `groups` (M1: single GPU per group; refuse DFly2 with TP groups / `--parallel`).
7. **DFly2 expert VRAM cap**: `vram_cap` (9045) currently returns `l.n_exp` for `l.mtp` when
   `draft_vram` is empty — with 384 DFly2 experts that would try to place 7.2 GB.  Add
   `DS4_DFLY2_VRAM` (one value or 3, default e.g. 0 or 32) and make `vram_cap`/`draft_caps`/drafter
   placement branch (9045-9100, 9360-9440) use it; `MAYA_DS4_DRAFT_VRAM=32` in the active config would
   otherwise fail with "no DSpark blocks loaded".  `place_experts`' profile loops (9360-9440, 9460-9508)
   skip `l.mtp` for target; DFly2 must also bypass `prof` (no DFly2 profile rows) and not index
   `prof` OOB.
8. **Profile / identity housekeeping**: `prof`/`prof_load` are sized `(nl+n_mtp)*n_exp` (5617, 1771);
   with `n_mtp=0`, the 43-layer profile file (16512 counts) is rejected by the 5617-5640 size check
   (`n==nl*n_exp` also false), so DFly2 mode would silently lose target expert ordering.  Either trim
   the profile to 40 layers for DFly2 or accept `n >= prof.size()` (take first 40).  Expand `prof`
   storage to `(nl+n_mtp+n_dfly2)*n_exp` so `layer()`'s host-routed profile pointer (29101) and the
   service thread's (18946) stay in bounds; keep save/count loops at `(nl+n_mtp)`.  Add DFly2 to
   `spec_bufs()` (1440), `dr` smcopy flags (2364), `slot_identity` (12602), `has_drafter`/`draft_block`
   (30451-30471).  Audit every `g.nl + g.n_mtp` bound (listed in §5.4).
9. **Load-time self-test**: add `--pack-info` DFly2 summary and a `--drafter dfly2 --ids ... --n 1`
   run in which no drafting happens yet; tokens must equal `--drafter off`.  Add one start log line
   with DFly2 bytes/device/caps.

Rough effort: config+validation ~150 LOC; stage load/placement + profile/identity guards ~350-500 LOC;
globals ~180 LOC.  Medium risk, mostly mechanical, but placement/caps/profile are the easy places to
break baseline decode.

---

## 2. Target-side data and hooks

### 2.1 What DFly2 needs per draft block (anchor at position `A = pos`)

For each stage `st=0,1,2`, target layer `T=targets[st]` (28/32/36), source `S=srcs[layer T's src]`
(layer 20, ratio 1):
- **Context window rows**: target layer `T`'s last 128 rows at positions `[A-128, A-1]` (truncated at 0),
  `L[T].win` decoded by `ring_to_ext` to BF16 (exact: FP8 ring values are exactly BF16 values;
  `ds4_kernels.cu:2963-2975`).
- **Context picks/latents**: for the **last processed row** `A-1`, target layer `T`'s indexer picks
  (up to `min(512, A)` indices, from `d.topk`/`c.topk` when that row ran) indexing `srcs[3].ckv`
  (FP4 rows; decode exactly to BF16; `unpack32`/`unpack_sel_kernel` 2310-2322 can be reused).
  The same row's picks are used for all 6 block rows (llmx `pair_picks`/`dfly2_rows`; reference
  `paired_inputs` tiles one picks row).
- **Block tokens/positions**: anchor token `y` at position `A`, mask token 128799 at `A+1..A+5`;
  positions `A..A+5`; block rows are appended after window+picks and all attend non-causally.
- **Fusion hidden**: target's final-normed row at position `A-1` (the row before the anchor), in
  `d.x` row `m` after a verify that kept `m+1` rows, or the last row after a prompt/step.
- **Embedding**: target `embed.weight` (BF16 rows, host `embed_pinned`, 1542, 4162-4219, `emb_row`
  12910-12913); anchor/mask rows, and per correction pass the previous token's row.  No target embed
  on device except the 16-row `d.emb_rows` scratch (5269) — copy rows on demand.
- **Output head**: target `d.head` EXL3 on the head group (`head_share` 26514-26562), applied to each
  corrected row; greedy argmax via `maya::kernels::sample_tokens` (or sampler) on the led logits.

### 2.2 Existing storage vs what must be added

| Data | Computed where | Existing buffer | Lifetime | Can it be reused? | Needed hook / new storage |
|---|---|---|---|---|---|
| Target 28/32/36 window rows | `finish`+`ext_to_ring` (28156-28178 / 23210-23230) | `L[T].win` (`[128]` × 528 B) | persistent per conversation; rollback restores rows > keep (`rollback` 22464-22520, `ring_restore_batch`) | **Yes** — directly readable after the target pass; on target device only | copy ring to DFly2 device if centralized (`cudaMemcpy` 67.6 KB/stage) or `ring_to_ext` in place if colocated |
| Source 20 compressed latents | `attn_sel` 27886-27903 / 28043-28072, `layer_chunk` 23240-23262 / 23344-23353 | `srcs[3].ckv[dev]` (`u8` rows) **replicated on every reader device** (5228-5245, `replicate` 27816-27833) | append-only; rows past keep stale after rollback but unreferenced | **Yes** — index with saved picks; CUDA0 already has a current replica | none for ckv rows (decode at draft time); optional gather only if a stage device lacks the replica |
| Target 28/32/36 indexer picks | `topk` in `attn_sel` 28006/28022/28072 (window) and `layer_chunk` 23329/23339 (chunks) | `d.topk` (`Dev` 5268, per-device scratch, overwritten each layer/window); `c.topk` (`Chunk` 774, overwritten each layer/slab) | **transient** — NOT cached per layer | **No** | **New per-target picks ring** on each target device: `[3][kPickRing=16][512]` ints (~98 KB/device); hook copies row(s) at `(p0+t)%16`; `npicks=min(512, A)` (derived). Overwrite pattern safe for verify (T≤16) and prompt (copy last 16 rows of each chunk) |
| Target 28/32/36 index keys | `i_wk` on layer 20 into `srcs[3].ik` | `srcs[3].ik[dev]` | append-only | Not needed by drafter (only to compute target picks; candidate blocks in `d.cand`/`c.cand` likewise only during target pass) | none; `d.cand` may be reused as DFly2 `sel` scratch during draft |
| Final-normed hidden before anchor (`A-1`) | `head_rows_dev` 26565-26574 into `d.x` (head device); prompt chunks 24397-24403 | `d.x` (`Dev` 672, scratch, overwritten next forward) | **transient** | **No** | **New `df_prev_hidden` [5120] F32** (20 KB) on head/DFly2 device; capture in `verify` after `m` known, in `forward` for non-verify prompt/steps, and in `forward_chunks` at the final head rows |
| DSpark taps (`h_taps`) | `tap()` 26578-26588; chunk taps 23938-23948 / 24337-24347; `seed_drafter` 21549-21607 | `h_taps` (`Impl` 1441) | last window | **No** — taps are the mean of entering streams at layers 37/38/39; DFly2 needs the final normed hidden (layer 40 norm) and layers 28/32/36; unrelated | keep DSpark taps for fallback only; do not reuse |
| Embedding / head / output norm | `load_embed` 4162-4219; `load_dense` head 8700-8715 | `embed_pinned` (host BF16), `d.emb_rows` (dev, ≤16 rows), `d.head`, `d.norm_w` | persistent | **Yes** (shared) | none; use host `embed_pinned` rows and `head_share` |

Notes:
- `head_rows_dev` is called by `forward_serial` (26735) for windows (verify passes `logits_rows=T`, so
  `d.x` holds all T rows; row `m` is the last kept row) and `forward_chunks` computes the last
  `n_logits` rows at 24397-24403.  `rollback` changes rings/compressors/pos, not `d.x`, so capture in
  `verify` after the sampler/`m` and before any next forward.
- Target layers 28/32/36 are ratio-1, so for row `A-1`, `lim.n=(A-1+1)/1=A`, `npicks=min(512,A)`;
  if `A<128`, window rows are `nwin=min(128,A)` (positions `0..A-1`); `ring_to_ext` zero-fills
  positions <0 and `ar.win0=128-nwin`.
- Prompt YOCO skip (25693-25735) still runs layers 20-39 over the last
  `keep=(40-20)*127+128=2668` rows, so the last 128 rows of each target ring and their picks are
  exact; capture in `layer_chunk` must cover rows from `Run::r0` (it already runs on `layer_chunk`).
- The target's own `attn_sel` computes picks *before* `sparse_attn` in the same layer; capture them
  immediately after `topk`/`nsel` is known so they are available regardless of `MAYA_DS4_ATTN_OL`
  (`attn_kv`/`attn_out` 28081-28138 call `attn_sel` on `st2`; copy on the same stream `s`).
- On `restore`/`slot_load`/`reset`, invalidate DFly2 context; the next target pass (prompt tokens,
  verify, or a plain step) refreshes picks/hidden.  A plain `step()` (T=1) also refreshes context, so
  `round()` should skip drafting while invalid (`Model::draft_ready()`), without setting `cool`.
  For `--parallel` (`seqs>1`) DFly2 context is not per-conversation yet: refuse or disable drafting.
- If we later want DFly2 drafting immediately after a zero-new-token restore, save the small context
  (picks ring 98 KB + hidden 20 KB) in `Check`/slot; not required for normal serve (a new prompt
  always runs target layers over new tokens).

### 2.3 Concrete new fields and capture hooks

```cpp
// Layer (after 939-1090):
bool dfly2 = false;
int  df_stage = -1, df_target = -1;

// Dev (after 633-748), allocated only when g.dfly2:
int*   df_picks;        // [df_stages][kPickRing=16][topk_stride()] int; on each target layer's device
float* df_prev_hidden;  // [D] on head_dev (and copied to DFly2 device if centralized)

// Impl:
struct Dfly2State {
    bool valid = false;
    int64_t anchor = 0;         // A = pos at draft time
    int npicks[3] = {};         // min(ix_topk, A) for targets 28/32/36
    // optional centralized staging: copied rings/picks/hidden
} dfs;
```

Capture helpers:
```cpp
// attn_sel (window path), after nsel/ckv are set (~28072):
if (g.dfly2 && l.df_stage >= 0) dfly2_save_picks(l, p0, T, r0, d.topk + r0*topk_stride(),
                                                   wp.topk[l.il] + r0, /*counts*/);
// layer_chunk (prompt path), after either topk branch (~23329 / 23339), for rows a0+t in the
// last min(T,16) of the chunk:
if (g.dfly2 && l.df_stage >= 0) dfly2_save_picks_chunk(l, p0 + a0, na, c.topk + a0*topk_stride(),
                                                        lim.k);
// forward (26591-26680), after the head sync / before pos += T, when !spec_win && n_logits>0:
if (g.dfly2) dfly2_save_hidden(d, p0, T, n_logits - 1);      // anchor = p0 + T
// forward_chunks (~24399-24404), on head device, for the final head rows: anchor = p0+T_last
// verify (22310-22420), after rollback (or before it), with m kept:
if (g.dfly2) { dfly2_save_hidden(hd, p0, T, m); dfs.anchor = p0 + m + 1; dfs.valid = true;
               dfs.npicks[st] = std::min(g.ix_topk, (int)dfs.anchor); }
```
`dfly2_save_picks*` copies on the same stream as `topk` (`s`/`s2`), one D2D copy per row (or 2D).
`reset()` (12019), `restore()` (12163), `slot_load()` (12341) set `dfs.valid=false`.
`Model::draft_ready()` returns true for DSpark when `n_mtp>0`, for DFly2 when `dfs.valid`; `round()`
(494-647) includes it in `drafter` so an invalid context falls through to a lookup/plain step without
setting `cool`.

**Dump/oracle format** (`DS4_DFLY2_DUMP=file`): write a small binary record per captured block:
`anchor`, `anchor_pos`, `positions[6]`, `prev_hidden[D]`; per stage `nwin`, window rows (BF16 or F32),
`npicks`, picks int32, `npicks` decoded ckv rows F32.  Convert to `inputs.npz` with keys
`anchor, positions, prev_hidden, ctx_latent.<i>, ctx_index.<i>` matching `dfly2_ref.py:853-908`:
`ctx_latent.<i>` = window rows (nwin) then picked rows (npicks); `ctx_index.<i>` rows =
`[0..nwin-1, nwin+0..nwin+npicks-1, nwin+npicks+0..5]` (block rows appended after context; same row
for all 6 queries; `-1` unused).  Then `dfly2_ref.py gguf --gguf <drafter> --inputs inputs.npz
--target-npz ...` can check the full forward; for hidden-only checks, call its `draft`/`correct`
traces with engine's prev tokens (no target head needed).

---

## 3. Draft-forward implementation plan

### 3.1 Architecture: reuse `layer()` for the three stages

DFly2 stages are structurally trunk blocks with the same widths as the target (`g.*`) and the same
HC/MoE routing rules.  Make each stage a `Layer` (as in §1.5) and run it through the existing
`layer()` (28498-29207), with **one new attention branch** in `attn_core` (28144-28214) for
`l.dfly2`.  This reuses:
- HC: `hc_mix`/`hc_split`/`hc_pre_norm`/`hc_post` (28498-28731) — exact lag semantics match the
  reference: attention uses `d.pre` (one-hot first block, then previous FFN's `f_pre`), FFN uses
  `d.a_pre` (this attention's pre), and `layer()` copies `f_pre` to `d.pre` (29204).  Stage 0 is
  initialized with `init_pre(d.pre, T, s)` after fusion (as DSpark `draft_` 21663), all 4 streams
  equal to the block row.
- Attention input/output: `attn_in_jobs` (21488-21497) computes `wq_a`/`wkv`; `layer()` norms `qr`,
  `wq_b`, roping, `wo_a`/`wo_b` (28593-28676).  Only `freqs` must be `freqs_comp` for stages
  (set `(l.ratio || l.dfly2) ? d.freqs_comp : d.freqs_win` at 28513, and use `freqs_comp` in the
  DFly2 branch).
- MoE: `layer()`'s FFN path (routing `route`/`route_publish` + `gg::win_experts`/`mv` +
  `cpu_experts_mx`, `swiglu` with `g.lim=10`, shared expert) — all MXFP4/EXL3-capable and already
  handles CPU-lane/offload for `l.mtp` layers.  `l.n_exp=128`, `l.k_exp=3`, `route_scale=1.5`,
  `ff=2304` all match.
- Output norm: `hc_pre_norm(d.h, d.pre, dfly2_norm, D, H, T, eps, block_h, s)` (no new kernel).
- Target head: `head_share` (26514-26562) + sampler; `embed` kernel (40-41) / `d.emb_rows`;
  `embed_pinned` (host) for row copies.
- Scratch: `d.ext` (`[win+16][hd]` BF16, 5271) for target window rows; `d.attn_scr.rows`
  (3.67 MB, 5279-5280) as the `[npicks+6][512]` BF16 context buffer; `d.cand` (`[16][2048]` ints) as
  `sel`; `d.q`/`d.o`/`d.oa`/`d.ao`/`d.sg`/`d.su`/`d.sh_out`/`d.xe`/`d.xg`/`d.xu` all large enough for
  6 rows of the correction sizes (checked against allocations 5254-5282; correction FF=5120 needs
  6×5120 floats = 122 KB < `d.xg` 1.18 MB etc.).  `d.bounce` (1.47 MB) / `dhand` can carry the
  temporary fusion/stage rows; allocate only a small `df_picks` ring and `df_prev_hidden`.

`l.mtp=true` on stage layers disables `fuse`/`ol`/`route_fuse`/image bias and makes placement treat
them as drafter layers; add `l.dfly2` guards where DSpark-specific (`n_mtp` checks, profile, markov,
`seed_drafter`).

### 3.2 Fusion (new small kernels + existing ops)

Reference `draft` (`dfly2_reference.py:150-171`; `dfly2_ref.py:642-674`):
`x[0] = E(y) + fusion.gate * eh_proj([rms(E(y),enorm); rms(prev_hidden,hnorm)])`, rows 1..5 =
`E(mask)`, then 4 identical copies.

Implementation (on DFly2 device):
1. Host fills `h_emb` (BF16 rows from `embed_pinned`: anchor, 5×mask); h2d to `d.emb_rows`;
   `embed(d.emb_rows, 6, d.h, D, H, s)` fills all streams; `init_pre(d.pre, 6, s)`.
2. Build `[2E]` F32 `df_fuse`: host converts anchor embedding to F32 (first E), D2D copy
   `df_prev_hidden` to `+E` (or H2D if on another device).  Two `finish` calls with `stride=2E`
   normalize halves (`enorm`, `hnorm`); `mv` `fusion.eh_proj` (Q8_0, k=10240, n=5120) into
   `df_fused[E]`.
3. **New kernel** `dfly2_fuse_add(float* h, const float* fused, const float* gate, int D, int H, cudaStream_t s)`
   (~15 LOC): row 0, for each stream `s`, `h[s*D+e] += gate[e]*fused[e]`.  (No other new kernel for
   fusion; `finish` with `dst` writes BF16 if needed.)

### 3.3 Stage attention over target context (non-causal, window + picks + block rows)

For stage `st`, target `T_l`, anchor `A`, `npicks`:
1. Build `d.ext`: `ring_to_ext(ring_Tl, d.ext, A, 128, 512, s)` (if centralized, `ring_Tl` is the
   copied 67.6 KB ring; if colocated, `L[T_l].win`).  `nwin = min(128, A)`, `win0 = 128-nwin`.
2. Build BF16 context buffer `ctx` (reuse `d.attn_scr.rows`, `[npicks+6][512]`):
   - decode `npicks` selected rows from `srcs[3].ckv[dev]` at the saved picks into `ctx[0..npicks)`;
   - write the block keys (computed from `d.kvr`) as BF16 into `ctx[npicks..npicks+6)`.
   New small kernel `dfly2_ckv_rows_bf16(const uint8_t* ckv, const int* picks, int n, uint16_t* out, cudaStream_t s)`
   (~35 LOC, reuses `unpack32`; or expose a wrapper over `unpack_sel_kernel`, 2310-2322).
   Block keys: `finish(d.kvr, T, HD, HD, fk)` with `fk.w=l.kv_norm`, `fk.rd=g.rd`,
   `fk.pos=(int)p0`, `fk.freqs=d.freqs_comp`, `fk.quant=0`, `fk.dst=ctx+npicks*HD`,
   `fk.dst_stride=HD` (BF16 tail; **no** FP8 quant — DFly2 does not quantize its own keys).
3. `sel` in `d.cand`: `iota_rows(d.cand, T, npicks+T, (int)cand_stride(), s)`; `AttnRows ar{}` with
   `win0=128-nwin`, `nwin`, `nsel=npicks+T` for each row; call
   `sparse_attn(d.q, d.ext, ctx, d.cand, (int)cand_stride(), ar, l.sink, 64, 512, T, 1/sqrt(512),
   d.o, s, kKvBf16, 0, &d.attn_scr)` (5528-5612).  This is exact for FP8 window and FP4 picks
   (both decode losslessly to BF16; q is F32).  **Only the six block keys are rounded to BF16**
   instead of the reference/llmx F32 tail; this is the one numerical approximation in the reuse path
   (see §3.6).
4. Inverse rope `d.o` at positions `p0..p0+5` with `freqs_comp` and **`quant=0`** (DFly2 does not
   FP8-round attention output; target `attn_core` uses quant=1 at 28207).  Then `layer()` computes
   `wo_a` (8 groups) / `wo_b`, HC post, MoE, HC post, and copies `d.pre` (29204).

Positioning: `layer()` is called with `p0 = A`, `T=6`, `wp` with `async=false` in M3 (host-routed
path) to avoid service-thread/helper integration; later mirror DSpark `draft_`'s `dp.async` setup
(21664-21675).

### 3.4 Correction (serial per draft)

Reference `correct` (`dfly2_reference.py:174-194`; `dfly2_ref.py:676-717`); llmx `dfly2_draft`
correction 415-447 and `block_read` `model.hpp:668-686`.  Per row `k` (block slot `k≥1`):
- `x_k = [rms(h_k, hidden_norm); rms(E(prev_k), embed_norm)]` `[2E]`, where
  `prev_1 = anchor`, `prev_k = draft_{k-2}` for `k≥2` (row 0's output is never needed for drafts;
  only its key is needed for later block reads).
- `delta_k = swiglu(x_k @ ffn_gate^T, x_k @ ffn_up^T) @ ffn_down^T` (no clamp; `lim=0`).
- `q_k = rope(rms(x_k @ q_a^T, q_a_norm) @ q_b^T, pos_k)` (compressed rope, 64 heads × 512).
- `keys_k = rope(rms(x_k @ attn_kv^T, attn_kv_a_norm), pos_k)` **F32** (in-place `finish`, no quant).
- Context read: `sparse_attn` over target 36's window rows + picks (no block rows), sink
  `corr.attn_sinks`, scale `512^-0.5`; reuse the stage-2 copied ring/ctx; `sel=iota(0..npicks-1)`.
  Note target 36's window rows are the same context as stage 2; `ctx` rows 0..npicks-1 are the picks.
- Block read: **new kernel** `dfly2_corr_block_read(...)`:
  ```cpp
  // q[n][64][512], keys[n][512] F32, gate_logits[n][64], gate_bias[64][16], rel_bias[64][16],
  // sinks[64], out[n][64][512] (adds into context read), scale=512^-0.5
  void dfly2_corr_block_read(const float* q, const float* keys, const float* gate_logits,
                             const float* gate_bias, const float* rel_bias, const float* sinks,
                             int n, int H, int D, int S, float scale, float* out, cudaStream_t s);
  ```
  For row `k`, head `h`: logits over `j=0..k` = `q_k·keys_j*scale + rel_bias[h][k-j]`; softmax with
  per-head sink `sinks[h]`; `gate=tanh(gate_logits[k,h] + gate_bias[h][k])`; `out[k,h] +=
  gate * sum_j p_j keys_j`.  `gate_logits` comes from `mv` of `corr.block_gate` (BF16 [64,10240]) on
  `x`; bias/rel/sinks are F32 tables.  (~120-160 LOC, medium risk: exact bias/gate/sink indexing.)
- Add `delta` and grouped output: inverse rope `read` (`quant=0`), `corr.attn_output_a` 8 slices /
  `corr.attn_output_b`; `h'_k = h_k + delta_k + grouped_output(read_k)`.
- Head: `head_share(hd, 0, h'_k, 1, err)` then greedy argmax → draft `k-1` (DFly2 has no confidence
  head; drafts are greedy like llmx).  For sampled requests the existing verify rule with `q` as a
  point (drafts_q=false) remains exact.

Pass structure (recommended, cheaper than the reference's recompute-all-rows):
- Cache `x_k`, `keys_k` for rows 0..5.
- Pass 0: compute `x_0`/`key_0` (key only; prev anchor) and `x_1` (prev anchor), `q_1`, delta, context
  read, block read over `keys[0..1]`, grouped output → `h'_1` → head row1 → draft0.
- Pass j≥1: compute `x_{j+1}` (prev = `draft_{j-1}`; for j=1 prev=draft0), `key_{j+1}`; block read
  over `keys[0..j+1]`; head row j+1 → draft_j.
Total ≤6 x/key rows, 5 q/context/delta/grouped/head rows; each row's result matches the reference's
`correct(h[:k+1])[k]` (rows are independent given prev).  `drafts` = up to `d` (requested depth); run
only passes `0..d-1` (SPECULATIVE.md: "runs only correction passes 0 to d-1 and their head reads").
- **Cost warning**: each pass reads the correction dense matrices (285 MB) and the target head
  (0.50 GB EXL3) from VRAM.  Five passes ≈ 1.4 GB correction + 2.5 GB head vs DSpark's 0.5 GB head
  once; on the RTX 3060s (≈360 GB/s) that alone is ~10 ms/round.  DSpark's draft was 0.73 s of a
  14.5 s/256-token probe (~11 ms/round).  This is the biggest speed risk and must be measured early;
  if it loses, keep DFly2 only for higher-acceptance workloads or optimize head/correction placement.

Where correction runs: recommended CUDA0 with stages (then per-pass 20 KB row to head CUDA3);
alternative: put correction weights (285 MB) on head CUDA3 (avoid round trips; costs ~21 target
slots on CUDA3).  Measure both if latency matters.

### 3.5 Reusable vs new code summary

| Piece | Reuse | New |
|---|---|---|
| HC/Sinkhorn/mix/pre/post | `hc_mix`, `hc_split`, `hc_mix_split`, `hc_msn`, `hc_pre_norm`, `hc_post`, `init_pre` (`ds4_kernels.cuh:72-126,506-509`) | none |
| Embedding / embedding rows | `embed` (40), `h_emb`, `embed_pinned` | none |
| Fusion | `finish` norms, `mv` Q8_0 `eh_proj` | `dfly2_fuse_add` (~15 LOC) + host row prep |
| Stage attention | `attn_in_jobs`, q norm/rope, `sparse_attn` (kKvBf16), `wo_a`/`wo_b` | `dfly2_ckv_rows_bf16` (~35 LOC, or expose `unpack_sel_kernel`); exact F32-tail variant optional (~200-300 LOC) |
| Stage MoE | `layer()` FFN, `route`, `gg::win_experts`, `mv`, `cpu_experts_mx`, `swiglu` | none |
| Output norm | `hc_pre_norm` with `dfly2_norm` | none |
| Correction attention | context read via `sparse_attn`; grouped output via `mv`/`finish`; `swiglu` | `dfly2_corr_block_read` (~120-160 LOC) |
| Correction FFN | `mv_n` Q8_0 gate/up/down + `swiglu` (lim=0) | none |
| Target head | `head_share` + `sample_tokens` | none |
| Context copy (centralized) | `cudaMemcpy` ring + picks, `ring_to_ext` | optional `dfly2_copy_ring` helper (~40 LOC) |
| Capture / dump | existing kernels/readbacks | picks ring + hidden hook + dump writer (~150 LOC) |

Total rough new code: kernels ~220-500 LOC (or ~450-800 with exact F32-tail stage attention);
loader/placement/profile guards ~500-700 LOC; forward/correction/capture ~500-800 LOC; main/options/
policy ~100-200 LOC.  Medium risk overall; highest uncertainty is VRAM placement, correction/head
latency, and BF16 block-key rounding.

### 3.6 Numerical notes / differences from reference & llmx

- Target ring rows are FP8-quantized; decoded to BF16 exactly (values are on the FP8 grid).
- Target ckv rows are FP4-quantized; decoded to BF16 exactly (E2M1 × E4M3 has ≤4 significant bits).
- DFly2's own q, block keys, correction keys and attention outputs are **not** quantized in the
  reference/llmx; do not copy target `attn_core`'s `quant=1` on the output finish (28207) or FP8
  rounding of `o`.
- The only approximation in the `sparse_attn` reuse is rounding the 6 block keys to BF16 (F32 in
  reference/llmx).  Window/picks are exact.  If hidden-row diffs or acceptance suffer, add an F32-tail
  variant of `sparse_attn_kernel` or a dedicated `dfly2_stage_attn` (F32 tail) and compare; llmx's
  `sparse_attention_sink` supports an F32 tail via `terms.tail` (`model.hpp:668-686`).
- Stage MoE uses sqrt-softplus routing, 128/3, route_scale 1.5, clamp 10, shared expert; correction
  uses no clamp (reference `correct`).
- Target layer 28/32/36 picks for the anchor row include candidate-block restrictions from layer 20
  on long contexts; saved picks are the actual indices into `srcs[3].ckv` and are exactly what the
  target used.  Do not recompute picks at draft time.
- `d.x`/head arithmetic uses the target's FP32 norms (eps 1e-20); `prev_hidden` captured after
  `hc_pre_norm` with target `norm.weight` is the right input for fusion and must be saved before any
  next forward.
- `dfly2_ref.py`/`dfly2_reference.py` use float64; compare with tolerances (engine F32/Q8_0/MXFP4).
  For real-weight validation, feed the reference the **engine's decoded** context values (oracle
  inputs), not unquantized pre-cache floats.

---

## 4. Decode-loop / serve integration

### 4.1 Where DFly2 drafts run

- `round()` (`ds4_main.cpp:494-647`) already owns the flow: after a plain step or previous verify it
  calls `m.draft(tok, drafts, conf, ...)` (554) then `m.verify(tok, drafts, ...)` (593), or a plain
  `m.step` (640).  DFly2 fits here with **no new loop**: `Model::draft` dispatches to
  `draft_dfly2` when `g.n_dfly2>0`; `Model::verify` is unchanged and already supports up to 5 drafts
  (window `T=n+1≤6`, `verify_max()=16`), exact speculative sampling (point `q` when
  `drafts_sampled()==false`), rollback and re-seeding (verify 22310-22420).
- `Model` API (`ds4_model.hpp:237-260`, `ds4_model.cu:30451-30471`):
  - `draft_block()` → `g.n_dfly2>0 ? g.df_block-1 : g.d_block` (DFly2 5; note DSpark `g.d_block=5`
    is also 5 drafts); `has_drafter()` includes `n_dfly2`; add `draft_ready()` (DFly2 context valid);
    `drafts_sampled()` false for DFly2; `--drafter dfly2` sets `o.dspark=false`, `spec=true`.
  - `round()` `drafter` test (501) becomes `spec && room>1 && m.draft_block()>0 && m.draft_ready()`.
  - `verify()` after rollback calls `seed_drafter` (22410); for DFly2 this becomes/coexists with
    `dfly2_save_hidden(..., m)` and sets `dfs.valid/anchor/npicks`.  `forward()`/`forward_chunks()`
    capture for prompt/step windows (26663, 24403).  `Model::draft` should reject when
    `pos + df_block > max_context` (like DSpark 21654), returning no drafts so the last tokens use
    plain steps.
- Serve (`ds4_main.cpp` around 2150-2300; `serve` loop 2244-2276) calls `round()` (2255) for
  single-request and `draft_multi`/`draft` (2966/2994) in the `--parallel` branch.  Our active
  config has no `--parallel`; for M1 **refuse or disable DFly2 drafts with `Options::seqs>1`**
  (DSpark `draft_multi` 21927-22020 and `verify_multi` 29741-29835 are DSpark-specific).
- `--spec-eval` (3380-3465) and CLI decode loop (4818-4864) need no new loop; `spec_eval`'s
  `m.draft_block()<=0` check passes once DFly2 is active; its `dspark:` line reports rounds/drafts/
  draft_ms/verify_ms and `per_position` works from `Stats` (draft_offered/accepted, reached/kept).
- `dspark_conf` (`--dspark-conf 0.60`, default cut 549-578) and `DS4_DRAFT_COST=1` (`DraftCost`
  478-491; config has `MAYA_DS4_DRAFT_COST=1`) remain the policy path.  DFly2 has no confidence head,
  so return `conf[i] = 1.0f` (passes `conf_min` 0.60).  `DraftPolicy::accept_rate`/`observe_drafts`
  learn position acceptance from 1.0-conf drafts (`draft_policy.hpp:1-40`, `draft_policy.cpp:154-162,
  270-278`), so `DraftCost` can choose depth.  **But** `round()` chooses `keep` after `m.draft()`
  returns; DFly2 correction passes are serial and expensive, so to run only the passes that will be
  verified: either (a) `DS4_DFLY2_DEPTH`/`DS4_DSPARK_MAX` cap passed as `max_n` (start with 3 like
  llmx, measure 3 vs 5), or (b) in `round()` predict `d_next = dc->alone.window(chain(conf=1.0),
  df_drafts, room)-1` before calling `m.draft` and pass that as `max_n`; later use measured cost.
- Sampling: DFly2 drafts greedy; for temperature>0 `verify` treats each draft as a point
  (`own=false` path 22367-22399), preserving exactness.  Do not enable `DS4_DSPARK_SAMPLE` for DFly2.
  `Lookup` (`ds4_main.cpp:378-402`) and `round()`'s lookup/trust/override logic are unaffected; keep
  lookup on for repeats.  `DS4_SPEC_ADAPTIVE` uses confidence; with conf=1.0 it is inert; use
  `DraftCost` or a fixed depth.
- Fallback to DSpark: keep `--drafter dspark` on the same pack (pack copy retains `mtp.*` rows) and
  the existing baseline config; a runtime fallback can be added later by loading both (DSpark dense
  431 MB + DFly2 dense 873 MB on CUDA0 fits the freed 2.1 GB, but DSpark rings need `h_taps`/seeding
  for 37/38/39 while DFly2 needs 28/32/36) or simply by disabling DFly2 drafts when acceptance is
  poor (like `cool`) / restarting with the baseline config.  At minimum, DFly2's own fallback is a
  plain step (when context invalid or acceptance collapses), plus prompt lookup.

### 4.2 Save/restore/state

- `reset` (12019), `restore` (12163), `slot_load` (12341) invalidate `dfs.valid`; `snap_into`
  (12054)/`snap_check` (26423)/slot save load `l.win` for every `L` and would also handle DFly2
  stage dummy rings (allocate `l.win` or skip DFly2 in those loops).  DFly2 context is refreshed by
  the next target pass (prompt tokens or a plain step); `draft_ready()` avoids drafting on stale
  context.  For the edge case of a restored state followed by generation with no new prompt tokens,
  either accept one plain step or persist picks ring+hidden in `Check`/slot (≈118 KB).
- `slot_identity()` (12595-12612) includes `mtp=` and file sizes; add `dfly2` stage count so packs
  with/without DFly2 are never confused.  `--pack-info`/`describe` should report DFly2.
- `prof`/profile compatibility: see §1.5 item 8 (43-layer profile file, `prof` indexing, `dev_count`,
  `save_profile`).

### 4.3 Benchmark / A/B plan

Keep the running server untouched; run the A/B in a managed restart window (or a second pack/config
after coordination).  Configs:
- **Baseline**: current `maya-ds4-1214-1m.json` (DSpark, `--dspark-conf 0.60`, `DS4_DRAFT_COST=1`,
  `MAYA_DS4_DRAFT_VRAM=32`, `DS4_MARKOV_Q8=1`, `DS4_SPLIT=...`), pack `maya-ds4`.
- **DFly2**: same exe/build, `--pack .../maya-ds4-dfly2 --drafter dfly2`; remove/replace
  `MAYA_DS4_DRAFT_VRAM` and `DS4_MARKOV_Q8`; add `DS4_DFLY2_VRAM=...`, `DS4_DFLY2_DEPTH=...`;
  keep `DS4_SPLIT`, `DS4_RECENT_FIT=2`, `DS4_COPY_*`, `DS4_DRAFT_COST=1`, prompt lookup.
  Pack cache: DFly2 GGUF on `/mnt/nvme/mxxm` (8.1 GB); /mnt/nvme has only ~15 GB free; warm it into
  page cache before measurements; watch CPU-lane share and DFly2 expert CPU picks.
- **Acceptance first** (does the 1214 target accept DFly2?): `maya-ds4 --spec-eval <prompts> --n 256
  --drafter dfly2` vs `--drafter dspark` (no lookup; greedy and temp 1.0): compare drafts
  offered/accepted, tokens/round, per-position table, draft_ms/verify_ms; plus `--spec-eval` should
  show the published 4.12 (base model) vs ours; if acceptance is not > DSpark + ~8%, stop/opt.
- **Token correctness**: greedy tokens with `--drafter dfly2` must equal `--drafter off` (and
  DSpark); sampled with fixed seeds must equal no-drafter baseline (speculation exactness).
  `--spec-eval`/`--sampler-test` as available.
- **Speed** (temp 0 and 1.0, code/ocean/long/repeat prompts; 256/512 tokens; warm):
  `benchmarks/ds4-1m/speculation/sample_decode.py`, `multi_temp.py`, `long_decode.py`; agentic:
  `tools/ds4/agent_bench.py --serial --agents 4 --turns ...`; `DS4_ROUND_LOG` for per-round data;
  `DS4_PROF`/`--verbose` for draft_ms/verify_ms/CPU lane.  Run 3x, report mean/range.
- **Cost math to beat**: current DSpark draft ≈ 11 ms/round (~5% of 14.5 s/256-token probe); DFly2
  adds ~10-20 ms/round estimated from serial correction/head VRAM reads (§3.4) unless VRAM experts
  and placement absorb it.  Published acceptance gain is +8% (4.12 vs 3.81); the port only pays if
  measured acceptance gain > measured draft+verify increase.  Measure `draft_ms` before optimizing.
- **Placement A/B**: centralized CUDA0 vs colocated (stage st on target layer's device, correction on
  head), and `DS4_DFLY2_VRAM` 0/32/64; watch target VRAM hit/CPU-lane share.

---

## 5. Staged milestones and first code change

### M0 — tooling/pack (done/parallel)
`dfly2_pack.py` copy pack; `dfly2_ref.py` tiny oracle; fix pack-tool naming/mask/split issues and
`--pack-info` DFly2 reporting.  Test: `dfly2_ref.py gguf --gguf ...` synthetic + tiny oracle; pack
rows resolve and end at file size.  (Current pack already does the latter; `--pack-info` still
categorizes `dfly2.*` as dense MXFP4, and the prior pack already reports the F8_E8M0 Engram caveat.)

### M1 — **first code change**: DFly2 config + target-context capture + dump (no DFly2 weights/drafts)
Why first: independent of the 8 GB sidecar, cannot change target outputs, and gives the exact inputs
`dfly2_ref.py` needs so the expensive forward can be validated from day one.  (Loader M2 can proceed
in parallel.)
- Files/line anchors:
  - `src/ds4/ds4_model.hpp`: `Options::dfly2` (or `drafter`), `Model::draft_ready()`.
  - `src/ds4/ds4_model.cu`: `Geo` fields + parse in `Geo::from` (577-605); `Layer::df_stage/df_target`
    set for indices in `dfly2.target_kv_layers` (`load()` 4851-4896); `Dfly2State dfs`; `Dev::df_picks`
    + `Dev::df_prev_hidden`; capture calls in `attn_sel` (~28072), `layer_chunk` (~23329/23339),
    `forward` (~26663), `forward_chunks` (~24403), `verify` (~22409); invalidate in `reset`/`restore`/
    `slot_load`; `DS4_DFLY2_DUMP` writer; `reset`/`slot_*` harmless for DFly2 (no stage layers yet).
  - `src/ds4/ds4_main.cpp`: parse `--drafter dfly2` (near `--dspark` 4263-4269); set `o.dfly2` and
    `o.dspark=false`; `spec=false` until M4; `--pack-info`/`describe` line.
- Exact first diff: add `bool dfly2` to `Options` and `Geo`; validate `dfly2.*` in `Geo::from`; in
  `Impl::load` reject mismatches; set `l.df_stage` for targets 28/32/36; allocate the picks ring and
  hidden buffer; add hooks + dump.  No new kernels.
- Tests: `--drafter dfly2 --ids ... --n 4` tokens identical to `--drafter off`; `DS4_DFLY2_DUMP`
  converted to `inputs.npz` accepted by `dfly2_ref.py`; on a prompt/verify, check saved picks match
  the target's own sparse-attention selection (e.g. by a debug recompute or target reference) and
  `prev_hidden`/window/picks schema; prompt chunk path with YOCO; `reset`/`restore` invalidation.

### M2 — DFly2 weights: loader, placement, caps
- Packer names/mask/split; `Geo` full validation; append 3 stage layers (`n_dfly2=3`), reuse
  `load_dense`/`expert_layout_mx`/`load_experts_mx`; load `Dfly2W` globals; centralized CUDA0
  placement (context ring/picks copy helpers); `DS4_DFLY2_VRAM` and `vram_cap`/`draft_caps` changes;
  profile/`prof`/identity/`spec_bufs`/`dr` guards; device room accounting for DFly2 dense + global
  weights.
- Tests: `--drafter dfly2 --ids ... --n 1` loads, decodes identically to `--drafter off`; memory log
  matches bytes; no OOB/VRAM failure; `--drafter dspark` baseline still runs from same pack.

### M3 — fusion + 3 stages + output norm (no correction/head)
- Implement `dfly2_fuse_add`, `dfly2_ckv_rows_bf16`; `attn_core` DFly2 branch; stage loop via
  `layer()` with `p0=A`, `T=6`, host-routed path; `hc_pre_norm` output norm; `DS4_DFLY2_DUMP` stage
  hidden/picks.  Start with `sparse_attn` BF16-tail; keep exact F32-tail kernel as optional M3b.
- Tests: stage `block_input`, `attn_out`, `moe_picks`, `ffn_out`, `collapsed`, `draft_hidden` vs
  `dfly2_ref.py` traces on real weights/context within tolerance; MoE picks match; target tokens
  unchanged.

### M4 — correction + head + `Model::draft` (drafts working)
- `Dfly2W` corr weights; `dfly2_corr_block_read`; incremental correction passes; head `head_share` +
  argmax; `drafts_q=false`; `Model::draft` dispatch, `draft_block`/`has_drafter`/`draft_ready`;
  `round()` ready check; `--spec-eval` support; `DS4_DFLY2_DUMP` correction/logits/drafts.
- Tests: drafts/logits vs `dfly2_ref.py`; greedy tokens identical to baseline; sampled exactness;
  `--spec-eval` acceptance and `draft_ms`; run depth 3 vs 5.

### M5 — integration/policy/serve
- `round()` depth/cost policy (predicted depth with `DraftCost`/`DraftPolicy` or
  `DS4_DFLY2_DEPTH`); lookup coexistence; fallback/`draft_ready`; state restore/slot behavior;
  `--parallel` refusal or fallback; disable/guard graphs if needed (`graphs_step` + capture copies);
  logs/metrics (`dspark:` line or DFly2-labeled counters, `draft_experts`/`draft_cpu`); `--pack-info`.
- Tests: serve requests (single conversation), prefix reuse, `--spec-eval`, `--graphs-check` if
  graphs on, A/B suite.

### M6 — optimize or fall back
- Placement/VRAM A/B (central vs colocated; correction on head vs CUDA0; `DS4_DFLY2_VRAM`);
  exact F32-tail stage attention if needed; async routing/helper; fallback to DSpark config if
  acceptance or speed loses; keep the faster verified setup (per DFLY2-PORT goal).

---

## 6. Key blockers / open questions

1. **Picks are not cached** — `d.topk`/`c.topk` are per-device/per-chunk scratch overwritten every
   layer; a new picks ring + hooks in both `attn_sel` and `layer_chunk` are required (the PORT plan's
   "engine already caches indexer picks per target layer" is not true today).  Rings and `ckv` are
   cached; `h_taps` is DSpark-only and not usable.
2. **VRAM is the binding constraint** — DFly2 dense 873 MB + experts 7.22 GB; free VRAM ~650 MiB/GPU.
   Colocation costs +177 MB CUDA1 and +696 MB CUDA3 dense and would displace ~66 target expert slots
   on the CPU-lane-bound path; centralizing on CUDA0 reuses the 2.13 GB DSpark frees and keeps
   `srcs[3].ckv` local.  DFly2 expert VRAM cap is mandatory (default must not try all 384 experts).
3. **Correction/head latency risk** — serial 5 passes × (285 MB correction dense + 0.50 GB head) on
   top of 3 stages; estimated +10-20 ms/round vs DSpark's ~11 ms/round.  Published acceptance gain
   +8% may or may not cover this on this CPU-lane-bound host; measure `--spec-eval`/`draft_ms` before
   optimizing.
4. **`dfly2_pack.py` naming gap** — stage rows are `dfly2.stage.N.*` / `experts.E.w*` and
   `attn_output_a` is unsplit; `load_dense`/`expert_layout` expect target-style names.  Fix naming
   (recommended) or add loader translation; copy `mask_token_id`; fix `ds4_packinfo.cpp` DFly2
   classification.
5. **Profile / identity / env conflicts** — with `n_mtp=0`, the 43-layer profile is rejected unless
   accepted/trimmed; `prof` pointers in `layer()` (29101) and the service thread (18946) need room for
   DFly2 layers; `MAYA_DS4_DRAFT_VRAM=32` errors out without DSpark (`draft_caps` 9054-9100), so the
   DFly2 config must replace it; `slot_identity` and `spec_bufs`/`dr`/`n_mtp` loops need DFly2.
6. **BF16 block-key rounding** — `sparse_attn` (kKvBf16) rounds the 6 block keys; everything else is
   exact.  Low risk, but an F32-tail kernel may be needed if trace comparison/acceptance is sensitive.
7. **No confidence head** — `conf=1.0` makes `round()`/`DraftCost`/`DS4_SPEC_ADAPTIVE` behave
   differently; choose depth explicitly or via predicted window; `draft_ready()` must avoid setting
   `cool` after restore.
8. **State/parallel gaps** — DFly2 context invalid after `restore`/`slot_load` until the next target
   pass; `--parallel`/`step_multi` not supported in M1 (refuse or fall back); prompts with no new
   tokens after restore would need one plain step unless context is saved in `Check`/slot.
9. **Acceptance on 1214 is unmeasured** — drafter was trained on base DeepSeek-V4.1-Flash; target
   pack quantizes latents FP4/ring FP8 same as reference, but published 4.12/3.88 vs DSpark 3.81/3.51
   may not hold.  First real test should be acceptance + token identity, not speed.
10. **Do not disturb the running server** — port 8080 / 4 GPUs fully occupied; any A/B needs a
    coordinated restart or separate run.  `/mnt/nvme` has only ~15 GB free; DFly2 GGUF stays in place
    and must be warmed into page cache for fair timing.
