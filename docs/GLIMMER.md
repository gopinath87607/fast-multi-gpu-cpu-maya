# Meta Muse-Glimmer 1.5 30B (`strata-glimmer` 1–8 GPU & `llama.cpp` Comparison)

> Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya

Cleanroom CUDA / AVX-2 inference engine port (**`strata-glimmer`**, ported from [Niko1221/Strata](https://github.com/Niko1221/Strata) `v0.2.40` `715c2c3b1`) extended for **1–8 heterogeneous NVIDIA GPUs** (`src/glimmer/`), alongside tuned 4-GPU KV-cache and split-mode benchmarks against `llama.cpp` (`build 13504`, `1f8404124`) on **`Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf`** (`24.44 GiB`) + **`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`** (`1.75 GiB`, DFlash-2) on `2× RTX 3060 12 GB + 2× RTX 5060 8 GB` (`40 GiB` total VRAM) and `2× Xeon E5-2680 v4` (`247 GiB` DDR4).

---

## 1. Engine Architecture & 1–8 GPU Extension (`src/glimmer/`)

- **Model Geometry (`muse-glimmer`)**:
  - **52** transformer layers (`39` sliding-window attention layers with `sw=2048` + `13` global full-context NoPE layers at `i % 4 == 3`, plus output norm/head layer `52` in GGUF accounting for `53` total blocks), `hidden=6656`, `n_ff=19968` (`78` FFN groups/layer), `n_head=32`, **`n_head_kv=2`**, `head_dim=128`.
  - **DFlash-2 Drafter (`dflash-Muse-Glimmer-1.5-30B-Q4_K_M`)**: `5` layers (`6/6` GGUF blocks including output), `n_head=32`, `n_head_kv=8`, `head_dim=128`.
- **1–8 GPU Multi-Device Changes (`glimmer_planner.hpp`, `glimmer_model.hpp`, `glimmer_engine.cu`, `glimmer_engine.hpp`, `glimmer_main.cpp`)**:
  - **`--gpus 1..8`** (`GlimmerModelData::kMaxGpus = 8`, `GlimmerPlacementRequest::kMaxGpus = 8`, `DeviceWorkspace ws[kMaxGpus]`, `ev_tap[kMaxGpus]`, `ev_stage_h2d[kMaxGpus]`, `vram_bytes[8]`).
  - **Exact DP Minimax Layer Partition (`plan_glimmer_placement`)**: solves dynamic programming over `[0, 52)` factoring per-layer GPU weights + per-layer SWA/global KV + per-GPU workspace (`+256 MiB`) + tail LM-head/draft/selector overhead on `GPU (n_gpus - 1)`, choosing `[0, 18, 29, 41, 52]` on the `12G/8G/8G/12G` rig.
  - **Cross-GPU Activation Handoff**: probes all `(i, j)` P2P pairs for `num_gpus >= 2`, auto-enables pinned host residual bounce (`h_stage_res` + `ev_tap` + `ev_stage_h2d`) when P2P is not available across all GPUs, and stages cross-device draft taps when `draft_device != layer.device`.
  - **Multi-GPU vs Single-GPU Caveat**: `CUDA 13` conditional loops (`glimmer_cond_loop.cuh`), per-width CUDA Graphs, and GPU embedding gather (`gpu_emb`) currently remain gated on `num_gpus == 1`; on mixed `sm_86 + sm_120` 4-GPU runs (`CUDA0` = RTX 3060), prefill uses BF16 tile dequant (`fp8_pf=0`, `nvfp4_pf=0`) and runs one GPU stage at a time sequentially.

---

## 2. Verified 4-GPU `strata-glimmer` Results (`--gpus 4 --cpu-ffn 0`)

Command pattern (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3`, split `GPU0=[0..18) GPU1=[18..29) GPU2=[29..41) GPU3=[41..52)`, `bitplane_head=1 (728.6 MiB)`, `cpu_ffn=0/0`):

| `-ctx` | Prompt Tokens | Global / SWA KV | Allocated VRAM (`0 / 1 / 2 / 3`) | Prefill | Decode (`--temp 0`) | Parity / Recall |
|---:|---:|---|---|---|---|---|
| `4096` | `165` | `fp16` (`13/13` VRAM) / `fp16` | `7.93 / 5.08 / 5.02 / 9.27 GiB` (`27.30 GiB`) | `1.3732 s` (**120.2 tok/s**) | **43.59 tok/s** (`0.8489 s`, 38 tok) | `391` |
| `4096` | `3,800` | `fp16` (`13/13` VRAM) / `fp16` | `7.93 / 5.08 / 5.02 / 9.27 GiB` (`27.30 GiB`) | `8.6408 s` (**439.8 tok/s**) | **38.62 tok/s** (`1.1394 s`, 45 tok) | `AMBER-FALCON-7391` |
| `8192` | `7,800` | `fp16` (`13/13` VRAM) / `fp16` | `7.94 / 5.09 / 5.03 / 9.29 GiB` (`27.35 GiB`) | `16.7019 s` (**467.0 tok/s**) | **56.47 tok/s** (`0.7792 s`, 45 tok) | `AMBER-FALCON-7391` |
| `16384` | `15,800` | `fp16` (`13/13` VRAM) / `fp16` | `7.97 / 5.11 / 5.06 / 9.31 GiB` (`27.45 GiB`) | `33.4785 s` (**471.9 tok/s**) | **37.31 tok/s** (`1.1793 s`, 45 tok) | `AMBER-FALCON-7391` |
| `32768` | `31,800` | `fp16` (`13/13` VRAM) / `fp16` | `8.04 / 5.16 / 5.11 / 9.36 GiB` (`27.67 GiB`) | `68.5514 s` (**463.9 tok/s**) | **36.50 tok/s** (`1.2055 s`, 45 tok) | `AMBER-FALCON-7391` |
| `65536` | `63,800` | `fp16` (`13/13` VRAM) / `fp16` | `8.16 / 5.25 / 5.20 / 9.45 GiB` (`28.06 GiB`) | `146.7770 s` (**434.7 tok/s**) | **46.61 tok/s** (`0.9439 s`, 45 tok) | `AMBER-FALCON-7391` |
| `131072` | `127,800` | `fp16` (`13/13` VRAM) / `fp16` | `8.41 / 5.44 / 5.39 / 9.64 GiB` (`28.88 GiB`) | `332.3036 s` (**384.6 tok/s**) | **26.64 tok/s** (`1.6518 s`, 45 tok) | `AMBER-FALCON-7391` |
| `524288` (`0.5M`) | *(init)* | `q4_1` (`13/13` VRAM) / `fp16` | `8.54 / 5.53 / 5.48 / 9.73 GiB` (`29.28 GiB`) | *(stopped early during quadratic BF16 prefill)* | — | Load/alloc OK (`cpu_ffn=0/0`) |

---

## 3. Side-by-Side Comparison vs `llama.cpp` (`DFlash-2` + `UD-Q6_K_XL`, 4 GPUs)

### A. Same-Prompt Needle Comparison (`temp=0`, `cache_prompt=false`, `AMBER-FALCON-7391`)

| Context / Prompt | `strata-glimmer` (`--gpus 4`, layer split) | `llama.cpp -sm layer` (`-ts 11,7,7,10`, `f16` KV) | `llama.cpp -sm tensor` (`-ts 26,12,12,26`, `q4_1` KV) |
| --- | --- | --- | --- |
| **Short (`165–166` tok)** | **120.2 tok/s** pp · **43.6 tok/s** dec | **101.3 tok/s** pp · **44.7 tok/s** dec | **182.8 tok/s** pp · **33.5 tok/s** dec |
| **4K (`3,800–3,801` tok)** | **439.8 tok/s** pp · **38.6 tok/s** dec | **745.2 tok/s** pp · **45.1 tok/s** dec | **834.4 tok/s** pp · **49.6 tok/s** dec |
| **32K (`31,800–31,801` tok)** | **463.9 tok/s** pp · **36.5 tok/s** dec | **795.6 tok/s** pp · **40.6 tok/s** dec | **882.5 tok/s** pp · **49.7 tok/s** dec |
| **64K (`63,800–63,801` tok)** | **434.7 tok/s** pp · **46.6 tok/s** dec | *(not swept)* | **828.1 tok/s** pp · **52.3 tok/s** dec |
| **128K (`127,800–127,801` tok)** | **384.6 tok/s** pp · **26.6 tok/s** dec | *(loaded OK in `31.5 GiB`)* | **732.6 tok/s** pp · **59.9 tok/s** dec |

### B. `llama.cpp` Max-Context & Layer Allocation Sweep (`--parallel 3 --kv-unified -fa on -b 2048 -ub 512 --spec-type draft-dflash --spec-draft-n-max 7`)

Note: `llama.cpp` (`build 13504`) supports `-ctk`/`-ctv` formats `f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1`; there is no `q6` / `q6_k` KV cache type (`q5_1` is the closest supported format). Also note the user's legacy `-ts 13,4,4,13` from the INT4 GGUF OOMs on `24.44 GiB` `UD-Q6_K_XL` and must be rebalanced per split mode:

1. **`-sm layer -ngl 999` (`53/53` target + `6/6` draft on GPU — fits `0.5M`–`832K` 100% in VRAM):**

   | KV (`-ctk/-ctv`) | `@524,288` (`0.5M`) `PP / TG` | `@524,288` Tuned `-ts` | Max `-c` (`-ngl 999`) | Max `-c` Tuned `-ts` | Target Layer Split (`CUDA0 / 1 / 2 / 3`) | Max-`-c` VRAM (`0/1/2/3` MiB) | Max-`-c` `PP / TG` |
   |---|---:|---|---:|---|---|---|---|
   | **`f16`** | **161.05 / 33.35 t/s** | `21.71,13.59,14.92,23.78` | **589,824** (576K) | `22.94,13.71,14.90,22.44` | `0..16`(17) / `17..26`(10) / `27..36`(10) / `37..52`(16) | `11803 / 7263 / 7481 / 11799` | 155.29 / **33.14 t/s** |
   | **`q8_0`** | **127.07 / 45.93 t/s** | `23.41,14.12,13.39,23.09` | **671,744** (656K) | `22.82,14.51,14.38,22.29` | `0..16`(17) / `17..26`(10) / `27..37`(11) / `38..52`(15) | `11463 / 7691 / 7439 / 11383` | 111.66 / **45.55 t/s** |
   | **`q5_1`** *(closest to q6)* | **126.47 / 45.69 t/s** | `24.15,12.15,14.58,23.13` | **753,664** (736K) | `23.82,13.08,14.31,22.79` | `0..17`(18) / `18..26`(9) / `27..36`(10) / `37..52`(16) | `11895 / 6973 / 7381 / 11651` | 103.76 / **45.75 t/s** |
   | **`q4_1`** | **131.73 / 45.92 t/s** | `21.99,13.10,15.80,23.10` | **802,816** (784K) | `24.02,12.50,14.68,22.80` | `0..17`(18) / `18..26`(9) / `27..36`(10) / `37..52`(16) | `11869 / 7009 / 7385 / 11625` | 99.22 / **45.81 t/s** |
   | **`q4_0`** | **132.25 / 46.16 t/s** | `22.00,15.50,15.50,21.00` | **851,968** (832K) | `23.64,13.11,14.82,22.43` | `0..16`(17) / `17..26`(10) / `27..36`(10) / `37..52`(16) | `11429 / 7573 / 7449 / 11677` | 96.97 / **45.90 t/s** |

2. **`-sm tensor -ngl 999` (`LLAMA_MIRROR_OUTPUT_WEIGHT=1`, `53/53` + `6/6` on `Meta()`):**
   - `f16`: max `-c 131072` (`-ts 24.63,11.73,12.12,25.51`, `11049/6753/7635/11911 MiB`, `210.79 pp / 41.37 tg t/s`; `-c 65536` hit `234.87 pp / 42.13 tg t/s`).
   - `q8_0`: max `-c 163840` (`-ts 24.56,11.87,12.04,25.53`, `11001/6825/7569/11797 MiB`, `201.04 pp / 41.84 tg t/s`).
   - `q5_1`: max `-c 196608` (`-ts 24.5,11.76,12.02,25.72`, `11007/6835/7551/11889 MiB`, `192.17 pp / 42.05 tg t/s`).
   - `q4_1`: max `-c 212992` (`-ts 25.06,11.95,12.56,24.43`, `11891/7605/6973/10855 MiB`, `190.52 pp / 43.37 tg t/s`).
   - `q4_0`: max `-c 212992` (`-ts 25.25,11.85,12.13,24.78`, `11889/7555/6827/10967 MiB`, `185.00 pp / 40.92 tg t/s`).
3. **`-sm tensor` at `524,288` (`0.5M`) & `1,048,576` (`1M`) via Partial `-ngl` CPU+GPU Layer Split:**
   - `@524,288`: `f16` `ngl=39/53` (`CPU 0..13`, `2.64 t/s`), `q8_0` `ngl=41/53` (`CPU 0..11`, `3.00 t/s`), `q5_1` `ngl=44/53` (`CPU 0..8`, `3.99 t/s`), `q4_1` `ngl=45/53` (`CPU 0..7`, `4.46 t/s`), `q4_0` `ngl=45/53` (`CPU 0..7`, `4.39 t/s`).
   - `@1,048,576` (`1M`): `q4_1` `ngl=28/53` (`CPU 0..24`, `1.70 t/s`), `f16` `ngl=24/53` (`CPU 0..28`, `1.41 t/s`).

---

## 4. Build & Run Commands

```bash
# Build strata-glimmer standalone (no llama.cpp/GGML dependency)
cmake -S src/glimmer -B build-glimmer -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-13 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_ARCHITECTURES="86;120a"
cmake --build build-glimmer --target strata-glimmer -j

# Run Muse-Glimmer 1.5 30B on 4 GPUs with Strata DP split
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 ./build-glimmer/strata-glimmer \
  --model /path/to/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf \
  --draft /path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --gpus 4 --cpu-ffn 0 --ctx 131072 --ids prompt.ids --max-tokens 96 --temp 0
```

Fast `0.5M` (`524,288`) 100%-GPU `llama-server` command with `f16` KV (`161.05 pp / 33.35 tg t/s`; switch to `-ctk q4_0 -ctv q4_0 -ts 22.00,15.50,15.50,21.00` for `46.16 tg t/s` or up to `851,968` ctx with `-ts 23.64,13.11,14.82,22.43`):

```bash
LLAMA_MIRROR_OUTPUT_WEIGHT=1 CUDA_DEVICE_ORDER=PCI_BUS_ID numactl --interleave=0,1 \
  ~/llama.cpp/build/bin/llama-server \
  -m /path/to/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf \
  --model-draft /path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --spec-type draft-dflash --spec-draft-n-max 7 \
  -ngld 999 -ngl 999 -fit off -sm layer \
  -ts 21.71,13.59,14.92,23.78 \
  -fa on -ctk f16 -ctv f16 --cache-type-k-swa f16 --cache-type-v-swa f16 \
  -b 2048 -ub 512 -c 524288 --parallel 3 --kv-unified \
  --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0 --repeat-penalty 1.0 \
  --chat-template-kwargs '{"reasoning_effort":"xhigh"}' \
  --threads 3 --threads-batch 3 --host 127.0.0.1 --port 8082 --jinja -lv 3
```

---

## Credits & Upstream Licenses

- **Benchmarks & optimization by Gopi (`@gopinath87607`)** — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya (MIT)
- **[Strata](https://github.com/Niko1221/Strata)** (`src/glimmer` upstream `v0.2.40` base, MIT) & **[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)** (MIT)
- **Meta Muse-Glimmer 1.5 30B**, **Unsloth `UD-Q6_K_XL`**, and **DFlash-2** remain under their respective upstream model licenses.
