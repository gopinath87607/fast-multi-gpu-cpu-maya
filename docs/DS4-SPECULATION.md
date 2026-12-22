# Speculative decoding beyond DSpark: research and in-engine tests

Status: 2026-12-22. Hardware/config as in `DS4-SPEED-OPT.md` (DeepSeek-V4.1-Flash 2.9bpw EXL3,
1M context, 4 GPUs, 2x Xeon E5-2680 v4, page cache). Engine `build-check/maya-ds4` (v1.2.16 +
local DS4 work). The active speculator remains **DSpark + prompt lookup**.

## What is already running

- **DSpark**: the checkpoint's `mtp.0/1/2` blocks as a 2-bit semi-autoregressive drafter, on GPU0
  (`DRAFT_VRAM=32`, `--dspark-conf 0.60`, `MAYA_DS4_DRAFT_COST=1`, `MAYA_DS4_DSPARK_CUM` default
  0.5). Cost-aware window selection; ~85-90% of drafts accepted; draft cost ~5% of decode.
- **Prompt lookup / suffix drafter** (`--suffix-draft` default 3, `prompt_lookup` on): copies
  tokens that followed an earlier repeat of the context; strong on repeated text, tiny on fresh
  prose/code.
- **DSpark tunables present in this engine**: `DS4_DSPARK_SAMPLE`, `DS4_DSPARK_QTEMP`,
  `DS4_DSPARK_MAX`, `DS4_DSPARK_LAZY`, `MAYA_DS4_DSPARK_CUM`, `DS4_DRAFT_COST`, `--dspark-conf`,
  `--suffix-draft`, `MAYA_DS4_LOOKUP_TRUST`.

## External methods checked

| Method | Status for DeepSeek-V4.1-Flash-1214 | Evidence |
|---|---|---|
| **DFly2** (Tencent AngelSpec) | **Released drafter** for DeepSeek-V4.1-Flash: 8.1 GB GGUF (MXFP4 experts, Q8_0 dense), block size 6, 3 MoE layers paired with target layers 28/32/36, shares target KV/indexer selections, no own KV, 5-step correction head. Published acceptance (H20, T=0/T=1): **4.12/3.88** general vs DSpark **3.81/3.51**; agentic **4.06/3.75** vs DSpark **3.35/3.08**; speedup 3.14x vs 2.93x (greedy general). **Not supported by our DS4 engine** (project-maya v1.2.35 DS4 still implements DSpark only; DFlash2 support is GLM/Qwen/Hy4). The GGUF card says it runs in `llmx` 0.3.0 beside a target GGUF and that speed work is open; vLLM support is in progress; it shares the target's embedding/head and was trained on the base model, with 1214 acceptance unmeasured. | [HF card](https://huggingface.co/mxxm-t/DeepSeek-V4.1-Flash-DFly2-GGUF), [AngelSlim checkpoint](https://huggingface.co/AngelSlim/DS-V4.1-Flash-DFly2-B6), [AngelSpec](https://github.com/Tencent/AngelSpec), [DFly2 paper](https://arxiv.org/abs/2611.34776) |
| **DFlash2** | Supported by project-maya for GLM-5.3/Qwen4/Hy4 (`--dflash GGUF`); no DeepSeek DFlash2 drafter or DS4 code path. DFly2 is the DeepSeek-specific successor. | [project-maya docs/SETTINGS.md, "Drafting with DFlash2"](https://github.com/mw00/project-maya/blob/main/docs/SETTINGS.md) |
| **Copy drafting / wide verify windows** | Hy4-Flash feature in project-maya; DeepSeek's equivalent is prompt lookup/suffix drafting, already enabled. Measured here: repetitive prompt lookup kept **96/115** and **87/90** drafts (vs DSpark 9/9 and 0/0); repeated decode 32-50 tok/s; fresh code/ocean lookup offered 0-2 drafts vs DSpark 117-140. `--suffix-draft 6` gave identical results to 3. | project-maya CHANGELOG copy-drafting entries; our tests |
| **EAGLE / EAGLE-2 / EAGLE-3 / Medusa / tree speculation** | Need trained draft heads (or a feature-level drafter) for this exact checkpoint. No DeepSeek-V4.1-Flash-1214 EAGLE/Medusa checkpoints exist here; training them is a separate project. | public method literature; no installed heads |
| **Lookahead decoding / Jacobi / self-speculative layer-skip** | Training-free but require new engine machinery and multiply verification rows. Our CPU lane already handles 28-31% of expert picks and VRAM hit is ~70%; DSpark's own draft cost is only ~5%. No implementation in DS4; expected slower here, not tested. | — |
| **MTP** | The checkpoint's MTP blocks *are* DSpark; there is no second MTP path. | pack metadata (`mtp.0..2`) |
| **DFlash2/DFly2-style trained smaller drafter** | DFly2 is the released one. Its published gains are real acceptance gains, but it needs target/engine integration and target GGUF/EXL3 support not present in this tree. | as above |

## DSpark-native tuning tested (production sampling and greedy)

Screen: 256 output tokens, `reasoning_effort=none`, temperature 1.0 unless noted, code prompt;
same server, warm cache. Baseline temp 1.0 = **18.61 tok/s**, 125/150 drafts, 108 rounds;
baseline temp 0.6 = **19.40 tok/s**, 139/172 drafts. Multi-prompt baseline (code+ocean, 384 tokens,
temp 1.0) = **18.26 mean**.

| Variant | Result | Verdict |
|---|---|---|
| `DS4_DSPARK_SAMPLE=1` (drawn drafts) | 18.51 tok/s, 128/159 drafts | no gain |
| `DS4_DSPARK_QTEMP=0.8` / `1.2` | 18.04 / 18.45 | no gain |
| `DS4_DSPARK_MAX=4` / `6` | 18.18 / 18.31, 113/111 rounds | no gain |
| `DS4_DRAFT_COST=0`, `CUM=0.5` | 18.76 single (97 rounds) but **17.61** vs 18.26 two-prompt baseline | no; keep cost-aware |
| `--suffix-draft 6` | lookup 96/115 and 87/90, same as 3 | no change |
| `DSPARK off` / drafter on CPU / drafter spread / higher VRAM | 16.4 / 17.5 / 18.9 / 18.2-19.3 (from previous audit) | base GPU0/32 best |

Raw screen output: `benchmarks/ds4-1m/speculation/spec_sweep.out`. Scripts:
`sample_decode.py`, `multi_temp.py`, `lookup_test.py`.

## Conclusion and options

- **No speculative method already present in this engine beats DSpark** on our workload; all
  available DSpark tuning knobs are neutral or worse. Prompt lookup is already the right
  complement for repeated text (large gains there, ~0 on fresh prompts).
- **DFly2 is the one published method that demonstrably accepts more tokens than DSpark** on
  DeepSeek-V4.1-Flash (10-31% more accepted on long/agentic sets). It is not usable in our
  current engine without a large integration: a 3-layer sparse-attention MoE drafter reading the
  target's layers 28/32/36 KV/indexer state, block-parallel 6-token drafting, correction head,
  GGUF loader, and sharing the target's embedding/head. The released GGUF is also tied to a GGUF
  target (we run EXL3) and its 1214 acceptance/speed has not been measured by the publisher;
  `llmx` currently says it is not yet faster than plain decoding.
- **Next options if we want to pursue it:** (a) run DFly2 with `llmx` against a 1214 GGUF target
  (needs a large target download and disk space; speed unproven), (b) wait for project-maya/vLLM
  DFly2 support, or (c) implement DFly2 support in the DS4 engine (large project; only worth it
  with the 8.1 GB drafter and a validation plan for the 1214 weights).

Goal blocked here: no in-engine, installable speculative method available today outperforms
DSpark; DFly2 requires engine/target work outside this session's scope.

### Why DFlash2 was not tried on DeepSeek

DFlash2 is released for **GLM-5.3-Flash** (`Anbeeld/GLM-5.3-Flash-DFlash2-GGUF`, 0.7 GB,
CC BY-NC-ND 4.0) and is experimental for Qwen4 in project-maya; there is no DeepSeek-V4.1-Flash
DFlash2 drafter, and no `dflash`/`dfly` reference in `src/ds4` (upstream v1.2.35 checked). A
GLM-5.3 drafter cannot be used on DeepSeek: it reads GLM-5.3's hidden states/layers and the engine
checks that the drafter matches the target family.

The DFly2 card's DeepSeek-V4.1-Flash comparison (T=0/T=1 mean accepted length, each drafter trained
on the same 3-layer MoE stack) shows why DFlash2's GLM result does not transfer:

| Drafter on DeepSeek-V4.1-Flash | General | Long avg | Agentic |
|---|---|---|---|
| DFlash | 3.65 / 3.28 | 3.40 / 2.88 | 3.55 / 3.25 |
| DSpark | **3.81 / 3.51** | 3.23 / 2.79 | 3.35 / 3.08 |
| DFly2 | **4.12 / 3.88** | **3.74 / 3.32** | **4.06 / 3.75** |

So on DeepSeek, DFlash beats DSpark only on long/agentic sets, while DSpark is better on general
prompts; **DFly2 beats both everywhere** and pays no prefill cache cost (no own KV). DFlash2's
project-maya win is against GLM-5.3's MTP block, not DSpark. Porting DFlash2's code would not load
DFly2's weights either: DFly2 is a 3-MoE-layer block-6 drafter that shares the target's
KV/indexer selections at layers 28/32/36 and uses a correction head, not DFlash2's drafter layout.
The DeepSeek path to >DSpark is DFly2 integration, not DFlash2.

## Trying DFly2 + MoE offload: blocker on this host (2026-12-22)

`llmx` 0.3.0 does have both pieces: `--drafter FILE` (DFly2) and MoE offload
(`--cpu-moe`, `--n-cpu-moe N`, `--expert-cache SIZE`, host/disk expert tiers;
verified in the 0.3.0 binary and docs). The blocker is the **target**, not the flag:

- The DFly2 card requires the target's own GGUF: `mxxm-t/DeepSeek-V4.1-Flash-1214-GGUF` main
  files are **403.15 GB** (10 shards; experts 268.95 GiB, Engram 97.28 GiB from the 1017/1214
  design figures), plus DFly2 **8.10 GB** (+ optional mmproj 1.94 GB) = **~413 GB**.
  `/mnt/nvme` has 27 GB free; `/` HDD has 423 GB free. It only fits by filling the HDD to ~98%
  and downloading ~4 h at the measured ~30 MB/s.
- `--cpu-moe` requires the host to hold the experts; **268.95 GiB experts > 247 GiB total RAM**.
  Even splitting with the 40 GB of VRAM, experts + non-Engram weights + 8 GB drafter + KV exceed
  the host+VRAM budget; Engram can use `--lookup-storage file`, but the remaining total does not
  fit cleanly. Disk-backed expert tiers could page them, but target and drafter would sit on a
  SATA HDD.
- `llmx` itself says DFly2 currently "is not yet faster than decoding without it, and its speed
  work is open"; the 4.12/3.88 acceptance and 3.14x speedup are from vLLM/H20 tests, and vLLM
  DFly2 support is still in progress.
- Our DS4 engine has no DFly2 path; porting DFly2 (3 MoE layers paired at target layers
  28/32/36, sparse KV/indexer sharing, block-6 correction head, GGUF loader) is the only way to
  test DFly2 against our EXL3 2.9bpw target with page-cache MoE offload, and is a major project.

Tried/verified here: downloaded and inspected `llmx 0.3.0` (flags confirmed above); did not
download the 403 GB target because it cannot fit RAM/VRAM and would fill the HDD for a runner
whose DFly2 speed path is explicitly unfinished.

The active implementation effort is tracked in `DFLY2-PORT.md` (drafter acquired, geometry mapped,
engine hooks/forward phases).

## Implementation attempts (this tree, opt-in, all default off)

These were implemented and A/B'd after the research pass; the active config keeps DSpark + prompt
lookup unchanged.

### 1. Adaptive draft-depth hysteresis (`DS4_SPEC_ADAPTIVE` / `MAYA_DS4_SPEC_ADAPTIVE`)

New `include/maya/spec/adaptive_depth.hpp` ports the deterministic controller from project-maya's
`glm_draft_adaptive.hpp` / llama.cpp #27210: depth climbs on consecutive full accepts and drops on
accumulated miss pressure. Wired into `Lookup`/`round()` in `src/ds4/ds4_main.cpp`: it caps
DSpark's verified drafts (and the drafts requested) when enabled; default off.

Results (256-token temp-1.0 code probe unless noted; baseline 18.37): floor 2 = **19.11**
(+4.0%), floor 3 = 18.44, floor 4 = 18.10, floor 5 = 17.88, floor 1 = 17.76. But on the two-prompt
validation, floor 2 was temp-1.0 **18.16 vs 18.11** baseline and greedy **18.05 vs 18.64** (-3.2%);
no robust gain. Default off.

### 2. Independent n-gram/copy override (`DS4_LOOKUP_OVERRIDE` / `MAYA_DS4_LOOKUP_OVERRIDE`)

Upstream GLM's n-gram chooser replaces the drafter's token when the n-gram is preferred, even if the
first token differs. Our `round()` previously considered prompt lookup only when the lookup's first
draft matched DSpark's first draft. The env override removes that equality requirement while keeping
the measured `DraftPolicy` comparison.

Results (greedy, code+ocean): mean **18.80 vs 18.71** baseline (+0.5%, code 19.50 vs 20.02, ocean
18.09 vs 17.41); repetitive prompt wall 15.8 vs 16.0 s; code-edit prompt wall 9.5 vs 9.6 s; lookup
drafts kept a few more with same DSpark acceptance. No robust win; default off.

### 3. Wider copy-candidate matching (`SuffixDrafter::WAYS = 16`)

Tried raising the suffix-drafter candidate list from 4 to 16 occurrences per trigram (upstream's
matcher examines 16). Normal greedy mean fell to 18.04 vs 18.71; repeat/edit wall time unchanged;
lookup acceptance did not improve. Reverted to `WAYS = 4`.

Source changes retained (opt-in only): `include/maya/spec/adaptive_depth.hpp`,
`src/ds4/ds4_main.cpp`. Benchmark outputs: `benchmarks/ds4-1m/speculation/`. The active server and
config still use DSpark + prompt lookup; no speculative setting was changed.
