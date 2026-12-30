# Configurations Index (`configs/`)

> Benchmarks & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607)) — [`gopinath87607/fast-multi-gpu-cpu-maya`](https://github.com/gopinath87607/fast-multi-gpu-cpu-maya)

All model launch presets are grouped by engine/model family. The Web UI Models page (`serve/models.py`) and `strata-nemochonk` automatically discover configs across `configs/{ds4,hy4,nemochonk,local}/`, while keeping runtime logs in `logs/` and shared chat/token state (`answers/`, `token-savings.json`) at the repository root.

---

## DeepSeek-V4.1-Flash (`configs/ds4/`) — `maya-ds4`

| Config | Preset / Use Case | Context | Key Settings | Launcher |
| --- | --- | ---: | --- | --- |
| [`maya-ds4-1214-ud-q2-k-xl-1m-rampin.json`](ds4/maya-ds4-1214-ud-q2-k-xl-1m-rampin.json) | **Fastest Solo 4-GPU** `UD-Q2_K_XL` GGUF RAM-pinned + native FP8 Engram | `1M` | `--mmap-experts off`, `LEND=3`, `RECENT=32`, `KV_GROW=1` (+144 slots), `RECENT_SCORE=1`, `EG_IOURING=1`, `DRAFT_PRIOR=0.05`, `EXL3_STREAM=2`, `Q8MV_TC=2`/`BF16_TC=1`, `CHUNK_AUTO=1` (**32.3K: `1,290.5 tok/s`**) | `tools/ds4/restart-ds4-1214-q2kxl-1m-clean.sh` |
| [`maya-ds4-1214-ud-q2-k-xl-1m-rpc39.json`](ds4/maya-ds4-1214-ud-q2-k-xl-1m-rpc39.json) | **5-GPU 1 Gbps RPC (`R6`)** `UD-Q2_K_XL` (`4× Linux + Remote 16 GB+ GPU`) | `1M` | `--remote-part <HOST:50052>`, `MAYA_MIXED_FRONT=39` + DSpark taps + `KV_GROW=1` (**8.1K: `29.94`**, **32.3K: `1,244.6 / 26.38–27.65`**, `-5.9 GiB` RSS); see [`docs/DS4-RPC-GUIDE.md`](../docs/DS4-RPC-GUIDE.md) | `tools/ds4/restart-ds4-1214-q2kxl-1m-rpc-clean.sh` |
| [`maya-ds4-1214-1m-rampin.json`](ds4/maya-ds4-1214-1m-rampin.json) | **Recommended Solo 2.9bpw** EXL3 RAM-pinned (Lossless v4) | `1M` | `--mmap-experts off`, `ARENA_THP=0`, `PACKED_INTERLEAVE=2`, `COPY_ROOM=1`, `PIN_THREADS=2`, `KV_GROW=1` (+154 slots), `Q8MV_TC=2`/`BF16_TC=1`, `CHUNK_AUTO=1` (**8.1K PF: `544.4` `+27.7%`**, **32.3K PF: `1,112.3`**) | `tools/ds4/restart-ds4-1m-clean.sh` |
| [`maya-ds4-1214-2.9bpw-1m-rpc39.json`](ds4/maya-ds4-1214-2.9bpw-1m-rpc39.json) | **5-GPU 1 Gbps RPC** `EXL3 2.9bpw` (`4× Linux + Remote 16 GB+ GPU`) | `1M` | `--remote-part <HOST:50052>`, `MAYA_MIXED_FRONT=39` + DSpark taps + `KV_GROW=1` (`L39` + all 384/384 DSpark fit 100% host-free on 16 GB RTX 3080!); see [`docs/DS4-RPC-GUIDE.md`](../docs/DS4-RPC-GUIDE.md) | `tools/ds4/restart-ds4-1214-2.9bpw-1m-rpc-clean.sh` |
| [`maya-ds4-1214-1m-fast.json`](ds4/maya-ds4-1214-1m-fast.json) | 2.9bpw EXL3 page-cache fast | `1M` | Page-cache experts, `DS4_ENGRAM_CACHE_MB=8192`, `DS4_EXL3_STREAM=2` | `./run.sh configs/ds4/maya-ds4-1214-1m-fast.json` |
| [`maya-ds4-1214-1m.json`](ds4/maya-ds4-1214-1m.json) | 2.9bpw EXL3 baseline 1M | `1M` | Page-cache experts, `DS4_SPLIT=5,5,5,6,5@0,3@1,3@2,8@3`, DSpark + Vision | `./run.sh configs/ds4/maya-ds4-1214-1m.json` |
| [`maya-ds4-1214-256k-fast.json`](ds4/maya-ds4-1214-256k-fast.json) | 2.9bpw EXL3 256K fast | `256K` | Shorter context for extra VRAM expert slots | `./run.sh configs/ds4/maya-ds4-1214-256k-fast.json` |

---

## Hy4.1-Flash (`configs/hy4/`) — `maya-hy4`

| Config | Preset / Use Case | Context | Key Settings | Launcher |
| --- | --- | ---: | --- | --- |
| [`hy41-flash-abliterated-mix256g-1m-ssd-engram.json`](hy4/hy41-flash-abliterated-mix256g-1m-ssd-engram.json) | **Fastest Prefill** (`677–731 tok/s`) SSD-Engram + RAM-pinned experts | `1M` | `--mmap-experts off`, `HY4_RAM_ENGRAM=0`, `HY4_EG_FAST=1` (`io_uring` QD=64), `HY4_PP_NUMA=1`, `HY4_SLIM_ARENA=1`, `HY4_RAM_CUDA_REG=1`, `HY4_DECODE_PEERS=1`, DFly2.1 + Vision (`~165 GiB` VmLck) | `tools/hy4/restart-hy4-1m-ssd-engram.sh` |
| [`hy41-flash-abliterated-mix256g-1m.json`](hy4/hy41-flash-abliterated-mix256g-1m.json) | **Zero-SSD-I/O** 100% RAM-pinned experts + 100% RAM-pinned Engram | `1M` | `--mmap-experts off --ram-engram`, `HY4_RAM_CUDA_REG=0`, `HY4_KV_GROW=1`, `HY4_ARENA_BORROW=1`, `HY4_ATTN_TC=1`, `HY4_ATTN_FLASH=1`, DFly2.1 + Vision (`~208.8 GiB` VmLck) | `tools/hy4/restart-hy4-1m-clean.sh` |

---

## Mistral 5 NemoChonk (`configs/nemochonk/`) — `strata-nemochonk`

| Config | Model & Precision | Context | Key Settings | Launcher |
| --- | --- | ---: | --- | --- |
| [`nemochonk-nano-1m.json`](nemochonk/nemochonk-nano-1m.json) | **Recommended** Nano-95B full native BF16 | `1M` | `--kv-fp8 0 --dense-fp8 0 --head-fp8 0`, `STRATA_NC_CPU_MXFP4_Q8=0`, DFlash2 `d=2`, `--splits 9,12,13,6`, `MIX_T=4096`, lazy Vision | `tools/nc/restart-nemochonk-1m-clean.sh` |
| [`nemochonk-nano-1m-dflash2.json`](nemochonk/nemochonk-nano-1m-dflash2.json) | Nano-95B FP8 + DFlash2 high-speed preset | `1M` | `--kv-fp8 1 --dense-fp8 1 --head-fp8 -1`, DFlash2 `d=1`, `--splits 9,11,11,9`, `MIX_T=4096` | `tools/nc/start-nemochonk-1m-fast.sh dflash2` |
| [`nemochonk-nano-1m-lowram.json`](nemochonk/nemochonk-nano-1m-lowram.json) | Nano-95B low-RAM (`~29.5 GiB` RSS) | `1M` | `--promote 0` (static `.nc_eprof` placement, no duplicate host copy) | `tools/nc/restart-nemochonk-1m-clean.sh lowram` |
| [`nemochonk-flash-422b-1m.json`](nemochonk/nemochonk-flash-422b-1m.json) | **Recommended** Flash-422B (`TTGAI` pruned MXFP4/FP8) | `1M` | GPU order `2,1,0,3`, `--splits 11,10,14,17`, `MIX_T=4096`, `PIPE_CHUNK=4096`, `NUMA_INTERLEAVE=2`, Suffix lookup (`--mtp 0`) | `tools/nc/restart-nemochonk-flash-clean.sh` |
| [`nemochonk-flash-422b-1m-lowcpu.json`](nemochonk/nemochonk-flash-422b-1m-lowcpu.json) | Flash-422B lower active CPU | `1M` | Per-NUMA local pools (omits `STRATA_NC_NUMA_INTERLEAVE=2`) | `tools/nc/restart-nemochonk-flash-clean.sh lowcpu` |
| [`nemochonk-ternary-flash-422b-1m.json`](nemochonk/nemochonk-ternary-flash-422b-1m.json) | TernaryNet T-NemoChonk-422B GGUF (`1.99 bpw`) | `1M` | `U27_5` dense + `T3_2_D`/`U9_2_D` two-pool VRAM cache, `PIN_HOST=1`, Suffix lookup (`--mtp 0`, `--vision 0`) | `tools/nc/start-nemochonk-1m-fast.sh ternary` |
| [`nemochonk-ternary-flash-422b-1m-mtp.json`](nemochonk/nemochonk-ternary-flash-422b-1m-mtp.json) | TernaryNet T-NemoChonk-422B GGUF + external MTP | `1M` | GPU order `2,3,1,0`, `--splits 13,15,11,13`, `--mtp 1 --mtp-depth 1`, `STRATA_NC_DRAFT_HEAD_Q4=1` | `tools/nc/start-nemochonk-1m-fast.sh ternary-mtp` |

---

## Starter Templates & Local Overrides (`configs/examples/`, `configs/local/`)

| Config | Purpose |
| --- | --- |
| [`configs/examples/strata-ds4.example.json`](examples/strata-ds4.example.json) | Portable starter template for `maya-ds4` (copy to `configs/local/` and update paths) |
| [`configs/examples/nemochonk-nano.example.json`](examples/nemochonk-nano.example.json) | Portable starter template for `strata-nemochonk` |
| [`configs/examples/nemochonk-nano-1m-nemosand.example.json`](examples/nemochonk-nano-1m-nemosand.example.json) | Example config enabling the NemoSand DeepSeek Engram graft on NemoChonk Nano-95B (see [`docs/NEMOSAND.md`](../docs/NEMOSAND.md)) |
| `configs/local/` *(gitignored)* | Local machine-specific configs and legacy scripts kept out of git history |
