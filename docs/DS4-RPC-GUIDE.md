# DeepSeek-V4.1-Flash `UD-Q2_K_XL` — 5-GPU 1 Gbps Ethernet RPC Setup & Weight Download Guide

> **Benchmarks, RPC tooling & optimization by Gopi ([@gopinath87607](https://github.com/gopinath87607)) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya**

This guide shows how to offload the tail layer(s), **DSpark speculative drafter (`L40–42`)**, and **LM head** of **DeepSeek-V4.1-Flash-1214 `UD-Q2_K_XL` (`1M` context)** onto a second machine (e.g., a Windows laptop with an **RTX 3080 16 GB** / **RTX 4080 16 GB** / **RTX 3090–5090**) over a standard **1 Gbps Ethernet** cable — **without copying the 200+ GB full model** to the remote machine.

---

## 1. Architecture & Why It Works Over 1 Gbps Ethernet

```text
┌──────────────────────────────────────────────────────────┐         Direct 1 Gbps Ethernet         ┌─────────────────────────────────────────────────┐
│ Linux 4-GPU Front Server (e.g. 10.0.0.1)                 │   (40 KB/row hidden + L37/L38 taps,    │ Remote GPU Part Server (e.g. Windows 10.0.0.2)  │
│  • Layers 0..38 (cyclic 4-GPU + NUMA CPU lane)           │    ~0.28 ms TCP send per verify round) │  • Layer 39: 384/384 experts 100% host-free VRAM│
│  • Full native FP8 Engram + BF16 Vision tower            │ ─────────────────────────────────────► │  • DSpark L40–42: 100/128 experts in VRAM       │
│  • FastMaya Web UI + OpenAI/Anthropic API (:8080)        │ ◄───────────────────────────────────── │  • LM Head + Markov Head + Final Norm           │
│  • Saves -5.93 GiB RAM, +2.39 GB (+284) expert VRAM      │     (next verified + 5 draft tokens)   │  • Uses ONLY ~25.8 GB disk & ~1.58 GB host RAM  │
└──────────────────────────────────────────────────────────┘                                        └─────────────────────────────────────────────────┘
```

- **Winning Verified Speeds (`R5`, `--part-from 39`, `4× Linux GPUs + Windows RTX 3080 16 GB`)**:
  - **`8.1K` context**: **`706.5 tok/s` prefill (`+4.1%`) / `29.56 tok/s` decode (`+11.2%` vs solo `26.59`)**
  - **`32.3K` context**: **`1,188.8 tok/s` prefill / `27.65 tok/s` decode (`+15.1%` vs solo `24.02`, exact bit-identical SHA `3fa2b46618e2`)**
  - **Linux memory relief**: **`-5.93 GiB` Peak RSS** (`195.05 → 189.12 GiB`), **`-8.1 GB` CPU-lane experts**, **`+2.39 GB` (`+284` static)** extra Linux expert VRAM, **`Eng VmSwap = 0 MiB`**.
- Full `R1`–`R5` benchmark data & engineering breakdown: [`docs/benchmarks/2026-12-30-ds4-rpc-rtx3080-and-tierA.md`](benchmarks/2026-12-30-ds4-rpc-rtx3080-and-tierA.md).

---

## 2. Weight Downloads

### A. Remote Machine (`~25.8 GB` Pre-Sliced Pack — Recommended)

You do **not** need the 200+ GB full model on your remote laptop/PC. Download the pre-sliced **`25.8 GB`** MIT-licensed compact pack directly from HuggingFace:

- **HuggingFace Repository**: [**`gopi87/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-RPC-Part37`**](https://huggingface.co/gopi87/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-RPC-Part37)

```powershell
# Windows (PowerShell)
pip install -U huggingface_hub
hf download gopi87/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-RPC-Part37 --local-dir C:\maya-part37
```

```bash
# Linux remote GPU host
pip install -U huggingface_hub
hf download gopi87/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-RPC-Part37 --local-dir /path/to/maya-part37
```

> [!TIP]
> This single **`25.8 GB` `Part37`** download contains `L37..39`, DSpark `L40..42`, embeddings, LM head, `16 MiB` `dummy.bin`, `expert-profile.bin`, and tokenizer — so you can run **`--part-from 39`** (16 GB GPUs), **`--part-from 38`** (20–24 GB GPUs), or **`--part-from 37`** (24–32 GB+ GPUs) without re-downloading!

#### Option B: Build the Compact Slice Locally (From Your Own Linux Model Pack)

If you already have the full `UD-Q2_K_XL` pack on Linux and prefer transferring over LAN instead of downloading from HuggingFace:

```bash
# Build ~25.8 GB versatile slice (supports --part-from 37, 38, or 39)
python3 tools/ds4/build_part_slice.py \
  --model-dir /mnt/nvme/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL \
  --out /path/to/maya-part37 \
  --part-from 37 \
  --remote-dir C:/maya-part37

# Or build the minimal ~15.4 GB slice (for --part-from 39 only)
python3 tools/ds4/build_part_slice.py \
  --model-dir /mnt/nvme/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL \
  --out /path/to/maya-part39 \
  --part-from 39 \
  --remote-dir C:/maya-part39
```

### B. Linux Front Server (Full `UD-Q2_K_XL` + Native FP8 Engram + Lossless DSpark)

On the Linux 4-GPU server, you need the full `UD-Q2_K_XL` pack (model shards + reused native FP8 Engram + lossless DSpark):

```bash
# 1. Model-only GGUF shards (00001..00006 of 00007) from Unsloth (MIT)
hf download unsloth/DeepSeek-V4.1-Flash-1214-GGUF \
  --include "UD-Q2_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-0000[1-6]-of-00007.gguf" \
  --local-dir /mnt/nvme/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL

# 2. Pack into zero-copy maya-ds4/ directory (reusing native FP8 Engram + lossless DSpark)
python3 tools/ds4/pack_gguf.py \
  --model /mnt/nvme/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL \
  --engram /mnt/nvme/DeepSeek-V4.1-Flash-1214 \
  --dspark /mnt/nvme/DeepSeek-V4.1-Flash-1214-dspark/dspark.bin
```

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

*(Change `CMAKE_CUDA_ARCHITECTURES` to match your GPU: `86` = RTX 30xx, `89` = RTX 40xx, `120` = RTX 50xx.)*

### Step 2: Open TCP Port `50052` in Windows Firewall (Run PowerShell as Admin Once)

```powershell
New-NetFirewallRule -DisplayName "maya-ds4 part-serve" -Direction Inbound -Protocol TCP `
  -LocalPort 50052 -RemoteAddress 10.0.0.1 -Action Allow
```

*(Replace `10.0.0.1` with your Linux server's IP or subnet, e.g. `192.168.1.0/24`.)*

### Step 3: Launch the Tuned Part Server

```powershell
cd C:\fast-multi-gpu-cpu-maya
powershell -ExecutionPolicy Bypass -File tools\ds4\start-ds4-1214-part39-win.ps1 `
  -PackDir C:\maya-part37\maya-ds4 `
  -Port 50052 -PartFrom 39 -DraftVram 100
```

> [!NOTE]
> `start-ds4-1214-part39-win.ps1` automatically syncs `model_dir` inside `ds4.txt` to match your `-PackDir` parent folder, and recent `maya-ds4` builds also auto-resolve `<pack>/..` — so downloading to `D:\maya-part37` or any custom path works with zero manual edits.

Wait until you see:
```text
ds4 pool: part server on port 50052, layers 39-39, the head and the drafter
```

#### Choosing `-PartFrom` and `-DraftVram` by Remote GPU Size

| Remote GPU VRAM | `-PartFrom` | `-DraftVram` | Matching Linux Front `MAYA_MIXED_FRONT` & `DS4_SPLIT` |
| --- | ---: | ---: | --- |
| **16 GB** *(RTX 3080/4080/5060 Ti)* | **`39`** | **`100`** | `MAYA_MIXED_FRONT=39`, `DS4_SPLIT=5,5,5,6,6@0,3@1,3@2,7@3` *(default in `rpc39.json`)* |
| **24 GB** *(RTX 3090/4090)* | `38` | `128` | `MAYA_MIXED_FRONT=38`, `DS4_SPLIT=5,5,5,6,6@0,3@1,2@2,7@3` |
| **32 GB+** *(RTX 5090)* | `37` | `128` | `MAYA_MIXED_FRONT=37`, `DS4_SPLIT=5,5,5,6,6@0,2@1,2@2,7@3` |

---

## 4. Linux 4-GPU Front Launch

Once the remote part server is listening on `<REMOTE_IP>:50052`, launch the Linux front server:

```bash
# Clean restart (verifies TCP reachability first, stops stale engines, flushes swap/cache, launches R5)
tools/ds4/restart-ds4-1214-q2kxl-1m-rpc-clean.sh 10.0.0.2:50052

# Or direct launch (without sudo swap flush)
tools/ds4/start-ds4-1214-q2kxl-1m-rpc.sh 10.0.0.2:50052
```

- FastMaya Web UI & OpenAI/Anthropic-compatible API will serve at **`http://127.0.0.1:8080`** (and your LAN IP).
- If the remote machine is offline or unreachable, `restart-ds4-1214-q2kxl-1m-rpc-clean.sh` exits immediately in 3 seconds **without** killing any running local server.

---

## 5. Troubleshooting

| Symptom | Cause & Fix |
| --- | --- |
| `Cannot reach remote part server at <IP>:50052` | Start `start-ds4-1214-part39-win.ps1` on the remote host and verify Windows Firewall allows inbound TCP `50052` from the Linux IP. |
| `C:/maya-part37/part37.bin: cannot open` | Rebuild `maya-ds4` from latest `main` (auto-resolves `<pack>/..`) or run `start-ds4-1214-part39-win.ps1` which auto-updates `model_dir` in `ds4.txt`. |
| Windows exits with `exit 3` at load (`HC fuse check` on layer 0) | Update to commit `932410be0`+ and rebuild `maya-ds4.exe` (fixes missing `!away(...)` guards in load-time checks). |
| Low DSpark acceptance (`~34%`) with `--part-from 39` | Ensure **both** Linux and Windows binaries are built from commit `932410be0`+ (DSpark `L37/L38` tap forwarding). |
| Linux swaps during `cudaHostRegister` pin | Never enable `MAYA_DS4_ARENA_THP=1` on 247 GiB hosts (causes `+390 MiB` THP compaction swap). Keep it unset / `0`. |
| Windows runs low on VRAM on large contexts | Increase `-ReserveMiB 800` or lower `-DraftVram 84` in `start-ds4-1214-part39-win.ps1`. |
