# NemoSand Engram Graft in `strata-nemochonk`

Native port of the NemoSand cross-tokenizer / cross-architecture **Conditional Memory (`Engram`)**
graft to the `strata-nemochonk` engine. It injects the DeepSeek-V4.1 196.6B Engram lookup memory
into NemoChonk's **3-stream wide residual** at block 1 (slot 0) without changing a single byte of the
NemoChonk or DeepSeek weights.

## What was added

| File | Purpose |
| --- | --- |
| `src/nemochonk/nc_engram.hpp` / `nc_engram.cpp` | Donor tokenizer (DeepSeek3 byte-BPE), causal UTF-8 suffix bridge, 24-head rolling 4-gram hash, Q8_0-emulated FP8/E8M0 row reader, 128 MiB hot-row cache, folded `W_kv` / gate adapter loader, GPU sidecar state. |
| `src/nemochonk/nc_kernels.cu` / `.cuh` | `nc_engram_inject_f32` CUDA kernel: RMS-normalized signed-sqrt sigmoid gate, post-sigmoid sparse threshold (`tau`), rectified smooth-step option, `smask {0,0,1}` trunk isolation, residual injection. |
| `src/nemochonk/nc_engine.cu` / `.hpp` | Hooks at block 1/14 for normal prefill/decode, wavefront multi-GPU prefill, mixed batch, and speculative verification (`DFlash2` / MTP / Suffix); causal history is derived from each slot's committed tokens + current batch, so rejected drafts never pollute history. |
| `src/nemochonk/nc_main.cpp` | CLI options (`--engram-ds-dir`, `--engram-adapter`, `--engram-tokenizer`, `--engram-file`, `--engram-tekken`, `--engram-self-test`). |
| `adapters/nemosand-m4-sparse-adapter-v0.1.0/` | Local extracted NemoSand v0.1.0 `M4-Sparse` adapter bundle (Layer 1 slot 0); git-ignored because its 144 MiB weight exceeds GitHub's file limit. Fetch with the release URL below. |
| `configs/examples/nemochonk-nano-1m-nemosand.example.json` | Example server config with the graft enabled (does not modify the existing active config). |

The original 208.9 GB Q8_0 GGUF sidecar is **not required**: the engine mmaps the original
DeepSeek-V4.1 safetensors `layers.{1,14}.engram.embed.{weight,scale}` tensors in place and reproduces
the Q8_0 row quantization on the fly. Row 0 matches the NemoSand sidecar values bit-for-bit (first4
`-0.303131, 0.627914, -0.822784, 0.0649567`, norm `15.2035`). Tokenizer output was checked against
the repo's reference `tools/strata_tokenizer.py` on English, code, math, Japanese, emoji, combining
marks, whitespace and full-width digits.

## Adapter bundle (fetch once)

```bash
mkdir -p adapters && curl -L \
  https://github.com/RNA4219/NemoSand/releases/download/v0.1.0/nemosand-m4-sparse-adapter-v0.1.0.tar.gz \
  | tar -xz -C adapters
```

## Enable

The graft is **off by default** — without `--engram-*` args or `NEMOSAND_*` env vars the engine
runs exactly as before (zero sidecar VRAM, zero behavior change). Enable it via CLI or env:

```bash
./build-nemochonk/strata-nemochonk \
  --model /mnt/nvme/NemoChonk-Nano-95B-A7B-Preview \
  --engram-ds-dir /mnt/nvme/DeepSeek-V4.1-Flash-1214 \
  --engram-adapter /home/gopi/strata-deepseek4/adapters/nemosand-m4-sparse-adapter-v0.1.0 \
  ...
```

Or via the server config: copy `configs/examples/nemochonk-nano-1m-nemosand.example.json` into `configs/local/` and
point `serve/server.py --config` (or `./run.sh`) at it when you are ready to restart the server.

The donor dir must contain the DeepSeek-V4.1 safetensors shards and
`maya-ds4/tokenizer/{vocab.json,merges.txt}` (or pass `--engram-tokenizer`). The adapter dir is
auto-detected from `./adapters/nemosand-m4-sparse-adapter-v0.1.0` if omitted.

### Environment variables (NemoSand-compatible)

- `NEMOSAND_ENGRAM_AUTO=1` (enable), `NEMOSAND_DS_DIR`, `NEMOSAND_ADAPTER_DIR`, `NEMOSAND_DS_TOK_DIR`
- `NEMOSAND_ALPHA0=0.80`, `NEMOSAND_ALPHA1=0.00`, `NEMOSAND_TAU0=0.05`, `NEMOSAND_TAU1=0.00`
- `NEMOSAND_SMASK=0,0,1`, `NEMOSAND_WINDOW=8`, `NEMOSAND_PREFILL_ONLY=0`
- `NEMOSAND_PHASE_ENABLE=0`, `NEMOSAND_THINK_BRIDGE=0`, `NEMOSAND_ALPHA_THINK`, `NEMOSAND_TAU_THINK`,
  `NEMOSAND_ALPHA_ANS`, `NEMOSAND_TAU_ANS`, `NEMOSAND_SMOOTH_TEMP0/1`
- `NEMOSAND_SHUFFLE_HASH=0|1`, `NEMOSAND_SHUFFLE_SEED=42` (deterministic negative control)
- `NEMOSAND_KV_BIN`, `NEMOSAND_GATE_BIN`, `NEMOSAND_KV1_BIN`, `NEMOSAND_GATE1_BIN`,
  `NEMOSAND_META_JSON`, `NEMOSAND_TOKEN_MAP`, `NEMOSAND_ENGRAM_FILE` (optional pre-quantized Q8_0
  flat sidecar instead of original safetensors), `NEMOSAND_TEKKEN_JSON`

## CPU-only self-test (no GPU, no server)

```bash
./build-nemochonk/strata-nemochonk \
  --model /mnt/nvme/NemoChonk-Nano-95B-A7B-Preview \
  --engram-ds-dir /mnt/nvme/DeepSeek-V4.1-Flash-1214 \
  --engram-self-test
```

This validates tokenizers, metadata/token map, and reads sample table rows without touching CUDA or
the running server.

## VRAM & validation notes

- GPU sidecar cost: `W_kv` F16 `[12288, 6144]` (~144 MiB) + gate (36 KiB) + 64-token tile
  scratch (~4 MiB) on the GPU owning block 1. `--vram-reserve-gb 0.35` leaves enough headroom.
- Recommended rollout: first run with `NEMOSAND_ALPHA0=0` (bit-exact baseline parity expected),
  then `NEMOSAND_ALPHA0=0.80 NEMOSAND_TAU0=0.05 NEMOSAND_SMASK=0,0,1`, and compare against
  `NEMOSAND_SHUFFLE_HASH=1` to confirm factual retrieval rather than generic perturbation.
- The server was not started/restarted during code work; GPU end-to-end parity remains to be tested
  when you are ready to stop the active server.
