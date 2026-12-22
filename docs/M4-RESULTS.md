# DFly2 M4: correction/head/drafting + benchmark verdict

Status: **M4 implemented and validated; DFly2 does not beat DSpark on this 1214 target.**
Best running configuration remains the 2-bit DSpark 1M config (`maya-ds4-1214-1m.json`).

## Implemented

- `Model::draft` dispatch for DFly2 (`draft_dfly2`), correction passes (SwiGLU, context sparse
  read over target 36 window+picks, gated causal block read kernel, grouped output), target-head
  GEMV/argmax on dedicated head-device buffers; drafts returned greedy with `conf=1.0`.
- `draft_block()=5`, `has_drafter()`, `draft_ready()`, `--drafter dfly2` drafts by default;
  `DS4_DFLY2_DRAFT=0` disables for A/B; `DS4_DFLY2_DEPTH=1..5` caps depth; `DS4_DFLY2_LOG=1`
  logs per-round draft ms; `--spec-eval` works under DFly2; `--sampler-test`, `--parallel`,
  pool remain refused.
- Fixes found during GPU testing:
  - `spec_bufs()` now includes DFly2 (spec-eval sets `suffix_draft=0`, so verify's `d_ints`/
    `d_specq` and target ring/compressor backups were unallocated -> CUDA illegal access).
  - Correction q/inverse rope used `Finish.vpp=1` over heads, putting head h at A+k+h; fixed to
    `vpp=H` (all heads at A+k). Acceptance improved 2.46 -> 2.74 tok/round on synthetic prompt.
  - Diagnostic `DS4_DFLY2_NO_CORR=1` bypasses correction: acceptance fell to 7.8% (1.37
    tok/round), confirming correction is working and essential; correction+head adds ~6 ms of
    the ~33-39 ms draft (3 stages/CPU-lane MoE dominate).
- Exactness: with `DS4_RECENT_FIT=0 DS4_RECENT=0`, draft/no-draft runs are identical and
  repeatable. With recent fills on, the ~20-40 ms draft window lets background expert fills land
  at different times, shifting target expert placement and occasionally a token (not draft-state
  corruption; no-draft runs are deterministic).

## Measured results (1M, 2.9bpw, production settings)

Production server, greedy code/ocean (`multi_decode.py`):

| Config | code | ocean | mean |
|---|---:|---:|---:|
| **DSpark active** | **19.67** | **18.08** | **18.88** |
| DFly2 no-draft (target-only, still prompt lookup) | 16.59 | 15.53 | 16.06 |
| DFly2 depth 1 | 15.27 | 14.15 | 14.71 |
| DFly2 depth 5 | 11.00 | 9.41 | 10.21 |

Temp-1.0 code/ocean: DSpark earlier baseline ~18.2-18.3; DFly2 depth1 14.41.

Spec-eval acceptance (tokens after first / rounds; drafts kept; drafting ms/round; verify ms/round):

| Prompt set | DFly2 | DSpark |
|---|---|---|
| Synthetic 11 tokens, natural (raw) | 3.15 tok/round, 46.5%, 46.7 ms, 221.9 ms | 2.80 tok/round, 38.6%, 7.5 ms, 208.5 ms |
| Code/ocean chat-template prompts | 2.62 tok/round, 35.1%, 39.1 ms, 227.7 ms | **2.93 tok/round, 39.9%, 7.8 ms, 226.8 ms** |
| ~1.5K-token long prompt | 3.71 tok/round, 57.5%, 52.5 ms, 344.3 ms | **4.85 tok/round, 79.4%, 11.6 ms, 366.9 ms** |

DFly2 depth sweep on raw natural prompts: depth 1 = 68.2 ms/tok (1.75 tok/round), depth 2 =
68.8, depth 3 = 78.1, depth 5 = 82.4; DSpark = 77.1. Depth 1 is the only setting that looked
competitive in spec-eval, but on the production server it still lost (14.71 vs 18.88).

## Verdict

DFly2 was trained on the **base DeepSeek-V4.1-Flash**, while our target is **1214**; the
checkpoint's native DSpark was trained for this target and accepts more tokens on the actual
code/ocean and long prompts (39.9% vs 35.1%; 79.4% vs 57.5%), while drafting 5x cheaper.
DFly2's 3 stages + CPU-lane MoE dominate its 20-40 ms draft, and its acceptance does not beat
DSpark even before that overhead. Engine optimization alone cannot close the gap; beating DSpark
would require retraining/adapting the DFly2 drafter to the 1214 target (not feasible here).

**Recommendation:** keep DSpark 1M as the production config. DFly2 code is available behind
`--drafter dfly2` and `DS4_DFLY2_VRAM`/`DS4_DFLY2_DEPTH` for experiments; artifacts are under
`benchmarks/ds4-1m/dfly2/m4/`.
