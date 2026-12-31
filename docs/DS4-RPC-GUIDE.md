# DeepSeek-V4.1-Flash (`UD-Q2_K_XL` & `EXL3 2.9bpw`) — 5-GPU 1 Gbps Ethernet RPC Setup & Weight Download Guide

> **Benchmarks, RPC tooling & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607)) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya**

This guide shows how to offload the tail layer(s), **DSpark speculative drafter (`L40–42`)**, and **LM head** of **DeepSeek-V4.1-Flash-1214 (`1M` context)** onto a second machine (e.g., a Windows laptop with an **RTX 3080 16 GB** / **RTX 4080 16 GB** / **RTX 3090–5090**) over a standard **1 Gbps Ethernet** cable — **without copying the 200+ GB full model** to the remote machine.

> [!TIP]
> **Works across ALL DeepSeek-V4.1-Flash EXL3 & GGUF quants!** Because the TCP wire protocol only sends FP16 activations + `L37/L38` DSpark taps (`40 KB/row`), both **GGUF** (`UD-Q2_K_XL`, `UD-IQ3_XXS`, `MXFP4`, etc.) and **EXL3** (`1.60bpw`, `2.25bpw`, `2.9bpw`, `3.5bpw`) work natively. Ready-to-download `~25 GB` HuggingFace packs and turnkey scripts are provided below for **`UD-Q2_K_XL`** and **`EXL3 2.9bpw`**.

---

## 1. Architecture & Verified Speeds (`R6`, `--part-from 39`)

```text
┌──────────────────────────────────────────────────────────┐         Direct 1 Gbps Ethernet         ┌─────────────────────────────────────────────────┐
│ Linux 4-GPU Front Server (e.g. 10.0.0.1)                 │   (40 KB/row hidden + L37/L38 taps,    │ Remote GPU Part Server (e.g. Windows 10.0.0.2)  │
│  • Layers 0..38 (cyclic 4-GPU + NUMA CPU lane)           │    ~0.28 ms TCP send per verify round) │  • Layer 39: 384/384 experts 100% host-free VRAM│
│  • DS4_KV_GROW=1 (+147 extra VRAM slots on front!)       │ ─────────────────────────────────────► │  • DSpark L40–42: 100–128/128 experts in VRAM   │
│  • Full native FP8 Engram + BF16 Vision tower            │ ◄───────────────────────────────────── │  • LM Head + Markov Head + Final Norm           │
│  • FastMaya Web UI + OpenAI/Anthropic API (:8080)        │     (next verified + 5 draft tokens)   │  • Uses ONLY ~25 GB disk (0–1.58 GB remote RAM!)│
└──────────────────────────────────────────────────────────┘                                        └─────────────────────────────────────────────────┘
```

- **Winning Verified `UD-Q2_K_XL` 5-GPU RPC Speeds (`R6`, `4× Linux GPUs + Windows RTX 3080 16 GB`)**:
  - **`8.1K` context**: **`717.0 tok/s` prefill (`+5.7%`) / `29.94 tok/s` decode (`+12.6%` vs solo — all-time 8K record!)**
  - **`32.3K` context**: **`1,244.6 tok/s` prefill (`+4.6%`) / `26.38–27.65 tok/s` decode (`+9.8%` to `+15.1%` vs solo)**
  - **Linux memory relief**: **`-5.9 GiB` Peak RSS** (`195.1 → 189.3 GiB`), **`+2.39 GB` (`+284` static)** + **`+147` KV-grow** Linux expert VRAM, **`0.0 MiB` swap delta**.
- **`EXL3 2.9bpw` Bonus on 16 GB RTX 3080**: `L39` (`5.02 GB`) + **ALL `384/384` DSpark experts (`~5.4 GB`)** + dense/caches (`~2.0 GB`) = **`~12.4 GB` total** — **100% host-free in VRAM** with `0 GB` remote CPU experts and **`13.8 s` load time**!
- Full benchmark data: [`docs/benchmarks/2026-12-30-ds4-rpc-rtx3080-and-tierA.md`](benchmarks/2026-12-30-ds4-rpc-rtx3080-and-tierA.md).

---

## 2. Weight Downloads

### A. Remote Machine (`~25 GB` Pre-Sliced Packs on HuggingFace — MIT License)

Download the pre-sliced **`Part37`** pack matching your Linux quant (each single download supports **`--part-from 39`**, **`38`**, or **`37`**!):

| Quant | HuggingFace Pre-Sliced Pack | Size | Remote 16 GB GPU (`--part-from 39`) Fit |
| --- | --- | ---: | --- |
| **`UD-Q2_K_XL` (GGUF)** | [**`gopi87/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-RPC-Part37`**](https://huggingface.co/gopi87/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-RPC-Part37) | `25.8 GB` | `L39` 384/384 host-free + `100/128` DSpark VRAM (`1.58 GB` remote RAM) |
| **`EXL3 2.9bpw`** | [**`gopi87/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw-RPC-Part37`**](https://huggingface.co/gopi87/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw-RPC-Part37) | `24.8 GB` | `L39` 384/384 + **ALL `128/128` DSpark 100% host-free in VRAM!** |

```powershell
# Windows (PowerShell) — install HF CLI once
pip install -U huggingface_hub

# Option 1: UD-Q2_K_XL (25.8 GB)
hf download gopi87/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-RPC-Part37 --local-dir C:\maya-part37

# Option 2: EXL3 2.9bpw (24.8 GB)
hf download gopi87/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw-RPC-Part37 --local-dir C:\maya-part37-29bpw
```

```bash
# Linux remote GPU host
hf download gopi87/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-RPC-Part37 --local-dir /path/to/maya-part37
# or EXL3 2.9bpw:
hf download gopi87/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw-RPC-Part37 --local-dir /path/to/maya-part37-29bpw
```

#### Option B: Build a Compact Slice Locally (Any EXL3 or GGUF Quant)

```bash
# Versatile ~25 GB Part37 slice (works for --part-from 37, 38, or 39; 32 MiB dummy.bin covers all EXL3/GGUF blobs)
python3 tools/ds4/build_part_slice.py \
  --model-dir /mnt/nvme/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL \
  --out /path/to/maya-part37 \
  --part-from 37 \
  --remote-dir C:/maya-part37

# Or for EXL3 2.9bpw (or 1.60bpw / 3.5bpw / any other DS4 quant):
python3 tools/ds4/build_part_slice.py \
  --model-dir /mnt/nvme/DeepSeek-V4.1-Flash-1214-2.9bpw \
  --out /path/to/maya-part37-29bpw \
  --part-from 37 \
  --remote-dir C:/maya-part37-29bpw
```

*(Pass `--part-from 39` if you want the absolute smallest `~14.3–15.4 GB` slice for 16 GB GPUs only.)*

### B. Linux Front Server (Full Model Pack)

- **`UD-Q2_K_XL` (GGUF)**: Download `UD-Q2_K_XL-0000[1-6]-of-00007.gguf` from [`unsloth/DeepSeek-V4.1-Flash-1214-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) and pack with `tools/ds4/pack_gguf.py` reusing native FP8 Engram (`model-00047/48`) + lossless `dspark.bin`.
- **`EXL3 2.9bpw`**: Pack with `tools/ds4/pack.py --model /mnt/nvme/DeepSeek-V4.1-Flash-1214-2.9bpw` (with external `model-00047/48` Engram shards linked).

---

## 3. Remote Machine Setup (Windows RTX 3080 16 GB Example)

### Step 1: Clone & Build `maya-ds4.exe`

Requires **Visual Studio 2022** (Desktop C++), **CMake**, and **CUDA Toolkit 12.x/13.x**:

```powershell
git clone https://github.com/gopinath87607/fast-multi-gpu-cpu-maya.git C:\fast-multi-gpu-cpu-maya
cd C:\fast-multi-gpu-cpu-maya
cmake -B build -DCMAKE_CUDA_ARCHITECTURES="86" -DMAYA_DS4=ON
cmake --build build --config Release --target maya-ds4 -j
```

*(Change `CMAKE_CUDA_ARCHITECTURES` to match your GPU: `86` = RTX 30xx, `89` = RTX 40xx, `120` = RTX 50xx. Ensure you build from latest `main` so both the EXL3 `away/front_only` host-RAM fix and portable `Pack::load` fallback are included!)*

### Step 2: Open TCP Port `50052` in Windows Firewall (Run PowerShell as Admin Once)

```powershell
New-NetFirewallRule -DisplayName "maya-ds4 part-serve" -Direction Inbound -Protocol TCP `
  -LocalPort 50052 -RemoteAddress 10.0.0.1 -Action Allow
```

### Step 3: Launch the Tuned Part Server (Auto-Detects GGUF vs EXL3!)

```powershell
cd C:\fast-multi-gpu-cpu-maya

# For UD-Q2_K_XL (GGUF — auto-sets DS4_DECODE_TRIM=15):
powershell -ExecutionPolicy Bypass -File tools\ds4\start-ds4-1214-part39-win.ps1 `
  -PackDir C:\maya-part37\maya-ds4 -Port 50052 -PartFrom 39 -DraftVram 100

# For EXL3 2.9bpw (EXL3 — auto-sets DS4_DECODE_TRIM=12; 128/128 DSpark fits 100% in 16 GB VRAM!):
powershell -ExecutionPolicy Bypass -File tools\ds4\start-ds4-1214-part39-win.ps1 `
  -PackDir C:\maya-part37-29bpw\maya-ds4 -Port 50052 -PartFrom 39 -DraftVram 128
```

Wait until you see:
```text
ds4 pool: part server on port 50052, layers 39-39, the head and the drafter
```

#### Choosing `-PartFrom`, `-DraftVram`, and `-MmapExperts` by Remote GPU & RAM Size

| Remote GPU VRAM (Host RAM) | `-PartFrom` | Slice Size (`Q2_K_XL` / `EXL3 2.9`) | `-DraftVram` | `-MmapExperts` | Matching Linux Front `MAYA_MIXED_FRONT` & `DS4_SPLIT` |
| --- | ---: | :---: | :---: | :---: | --- |
| **16 GB** *(any RAM — fastest)* | **`39`** | `15.1 / 13.0 GB` | `100–112` / **`128`** | `off` | `MAYA_MIXED_FRONT=39`, `DS4_SPLIT=5,5,5,6,6@0,3@1,3@2,7@3` *(default in `rpc39.json`)* |
| **24 GB** *(or 16 GB + 32 GB RAM)* | `38` | `20.4 / 18.2 GB` | `128` / `128` | `off` | `MAYA_MIXED_FRONT=38`, `DS4_SPLIT=5,5,5,6,6@0,3@1,2@2,7@3` |
| **16 GB + 32 GB RAM** *(NEW ALL-TIME REPO RECORD: **`27.51 tok/s`** 5-test avg / **`30.34`** 8.1K / **`30.49`** reasoning / **`28.01`** 32.3K, `-23.0 GiB` Linux RAM; `100%` spilled experts inside `-CopyGb 12` pinned DMA, `87.0 MB` wire w/ BF16!)* | **`37`** | `25.8 / 23.4 GB` | `80` / `128` | `off` | `MAYA_MIXED_FRONT=37`, `DS4_SPLIT=5,5,5,6,6@0,3@1,2@2,8@3`, `DS4_POOL_BF16=1` *(see `rpc37.json` & `start-ds4-1214-q2kxl-1m-rpc37.sh`)* |
| **16 GB + 32 GB RAM** *(NEW **`26.50 tok/s`** 5-test avg record, `-28.7 GiB` Linux RAM; use `-CopyGb 12 -CpuThreads 8` for WDDM pinned DMA)* | **`36`** | `31.1 / 28.6 GB` | `64` | `off` | `MAYA_MIXED_FRONT=36`, `DS4_SPLIT=5,5,5,6,6@0,2@1,2@2,9@3` *(see `rpc36.json` & `start-ds4-1214-q2kxl-1m-rpc36.sh`)* |
| **16 GB + NVMe SSD** *(deep `-50 GiB` Linux RAM relief)* | `32` | `52.6 / 49.0 GB` | `64` | `off` or `on` | `MAYA_MIXED_FRONT=32`, `DS4_SPLIT=5,5,5,6,4@0,2@1,2@2,11@3` *(see `rpc32.json` & `start-ds4-1214-q2kxl-1m-rpc32.sh`)* |

*(Build from latest `main` to include the `+580–664 MB` `--part-serve` cache VRAM recovery — drops remote caches from `0.97 GB` → `0.31–0.39 GB` for `+43–49` extra VRAM experts — and explicit `--threads on` for GGUF part servers.)*

---

## 4. Linux 4-GPU Front Launch

Once the remote part server is listening on `<REMOTE_IP>:50052`, launch the matching Linux front:

```bash
# UD-Q2_K_XL (GGUF) — clean restart (pre-checks remote TCP reachability first!)
tools/ds4/restart-ds4-1214-q2kxl-1m-rpc-clean.sh 10.0.0.2:50052
# Or direct launch:
tools/ds4/start-ds4-1214-q2kxl-1m-rpc.sh 10.0.0.2:50052

# UD-Q2_K_XL (GGUF) — --part-from 37 (25.8 GB, 100% pinned Windows RAM DMA, 30.49 tok/s reasoning record)
tools/ds4/start-ds4-1214-q2kxl-1m-rpc37.sh 10.0.0.2:50052

# UD-Q2_K_XL (GGUF) — --part-from 36 (31.1 GB, -28.7 GiB Linux RAM, 26.50 tok/s 5-test avg record)
tools/ds4/start-ds4-1214-q2kxl-1m-rpc36.sh 10.0.0.2:50052

# EXL3 2.9bpw — clean restart (pre-checks remote TCP reachability first!)
tools/ds4/restart-ds4-1214-2.9bpw-1m-rpc-clean.sh 10.0.0.2:50052
# Or direct launch:
tools/ds4/start-ds4-1214-2.9bpw-1m-rpc.sh 10.0.0.2:50052
```

- FastMaya Web UI & OpenAI/Anthropic-compatible API serve at **`http://127.0.0.1:8080`**.
- If the remote host is offline, `restart-*-rpc-clean.sh` exits cleanly in 3 seconds **without** stopping any running local server.

### Protocol v2 Wire & Pipeline Knobs (Built Into Latest `main`)

| Env Var | Side | Default | Effect |
| --- | :---: | :---: | --- |
| `DS4_POOL_TRIM=1` | Both | **ON (`1`)** | **100% bit-exact** wire trim negotiated in `kHello` v2: omits unused `cand` (`-8,192 B/row`) & `ik` (`-100%`) when no indexer runs on the remote side (`part37..39`), and omits `topk` (`-2,048 B/row`) / `<16K` `cand` on `part36`. Auto-falls back to v1 against older binaries. |
| `DS4_POOL_IDLE_SETTLE=1` | Remote | **ON (`1`)** | **100% bit-exact** — maps background recent-slot fills that completed during the front's `~62 ms` layer pass before each incoming `kVerify`/`kWin`, reducing stale-table CPU misses by 1 full round. |
| `DS4_POOL_BF16=1` | Front *(opt-in)* | `0` | Packs `h` hand-off (`81.9 → 41.0 KB/row`) and front DSpark taps as IEEE BF16 over TCP (`-53.3%` wire bytes on `part37/39`: `92.2 → 43.0 KB/row`, ~2× faster prompt & decode transfers over 1 Gbps LAN). |
| `DS4_POOL_PIPESPEC=1` | Front *(opt-in)* | `0` | **100% lossless** speculative pipeline overlap for `--parallel 1`: overlaps front `L0..K-1` of Round `R+1` during the remote side's verify wait using double-buffered rollback slots, lazy mailbox seq assignment, GPU pacing (`DS4_POOL_PIPESPEC_PACE=1`), and 4-gram suffix + DSpark leftover (`-FullDraft` on remote) predictors. |

---

## 5. Troubleshooting

| Symptom | Cause & Fix |
| --- | --- |
| `Cannot reach remote part server at <IP>:50052` | Start `start-ds4-1214-part39-win.ps1` on the remote host and verify Windows Firewall allows inbound TCP `50052` from the Linux IP. |
| `part37.bin: cannot open` | Rebuild `maya-ds4` from latest `main` (auto-resolves `<pack>/..`) or run `start-ds4-1214-part39-win.ps1` which auto-updates `model_dir` in `ds4.txt`. |
| `DS4_DECODE_TRIM=15: not this model's shapes` on EXL3 | EXL3 uses `DS4_DECODE_TRIM=12` (bits 1–2 are GGUF-only). The latest `start-ds4-1214-part39-win.ps1` auto-detects this from `ds4.txt`. |
| EXL3 `--part-serve` tries to allocate ~195 GB RAM | Pull latest `main` and rebuild `maya-ds4` (adds the 4 missing EXL3 `away(l.il) || (front_only && l.mtp)` guards so `--part-serve` loads only 768 experts in ~14 s). |
| Low DSpark acceptance (`~34%`) with `--part-from 39` | Ensure **both** Linux and Windows binaries are built from commit `932410be0`+ (DSpark `L37/L38` tap forwarding). |
| Linux swaps during `cudaHostRegister` pin | Keep `MAYA_DS4_ARENA_THP=0` (never enable THP compaction on 247 GiB hosts); on EXL3 2.9bpw use `DS4_PACKED_INTERLEAVE=2`, `DS4_COPY_ROOM=1`, `DS4_PIN_THREADS=2`. |
