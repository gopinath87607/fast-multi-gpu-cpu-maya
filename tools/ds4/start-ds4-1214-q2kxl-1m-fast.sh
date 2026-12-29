#!/bin/bash
# Fast 1M DS4 UD-Q2_K_XL GGUF launch (model-only shards 00001..00006 + reused native FP8+E8M0
# Engram from 2.9bpw/1214 + lossless DSpark drafter + reused BF16 vision tower):
# Full lossless EXL3-parity optimization stack for RAM-pinned GGUF (--mmap-experts off,
# dual-socket DS4_COPY_NUMA=2, DS4_MBIND_BIND=0): 4-GPU VRAM tail lending (DS4_EXL3_LEND=3 +
# DS4_EXL3_LEND_AUTO=1), two-tier dynamic recent cache (DS4_RECENT=32 + DS4_RECENT_FIT=2,
# 1,856 VRAM slots across 4 GPUs), NH=2 direct zero-copy static swaps (DS4_EXL3_DIRECT_SWAPS=1),
# NH=2 segmented SM-pull cooperative all-GPU peer streaming (DS4_EXL3_STREAM=2, CE=0, LAZY=1,
# FP16=1, PEER_MAX=1,1,1,1, AUTO=1, SAIL=1) + NH=2 asynchronous next-layer Copy Engine prefetch
# (DS4_EXL3_PREFETCH=2,1,1,2, MIN_TOK=2, READY_ONLY=1, T2=4, BACKPRESSURE=2), Broadwell AVX-2+F16C
# dual-accumulator IQ kernels (IQ3_XXS v6, IQ3_S v2, IQ2_XXS v4, IQ2_S v4, IQ2_XS v1), GPU
# down_kernel PAIR (MAYA_IQ_DN_PAIR=1), Ampere/Blackwell INT8+BF16 TensorCore dense GEMVs
# (DS4_Q8MV_TC=2, DS4_BF16_TC=1), attention overlap + 120-launch/round kernel fusions
# (DS4_HC_STREAM=0, MAYA_DS4_ATTN_OL=1, DS4_LATE_POST=1, DS4_HC_MIX_SPLIT=1, DS4_PUB_FOLD=1,
# DS4_ROUTE_WARP=1), 4-GPU auto-chunked prefill + chunk-gated FP16 TC streamed experts
# (DS4_CHUNK_AUTO=1, DS4_CHUNK_PER_GROUP=1, DS4_CHUNK_AUTO_MIN=1024, DS4_PREFILL_CPU_MAX_T=8384,
# DS4_FAT_RING=4096), 20 GiB Engram row cache, 6 GB FP8 Engram scale tables pinned + mapped,
# DS4_DECODE_TRIM=15, DS4_HUSH=1, DS4_INDEX_TC=1, and adaptive CPU+GPU prompt prefill.
#
# Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
# Usage: tools/ds4/start-ds4-1214-q2kxl-1m-fast.sh
set -euo pipefail
ROOT=/home/gopi/strata-deepseek4
PACKDIR=/mnt/nvme/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL
ENGRAM_DIR=/mnt/nvme/DeepSeek-V4.1-Flash-1214
DRAFTER_BIN=/mnt/nvme/DeepSeek-V4.1-Flash-1214-dspark/dspark.bin
CONFIG=$ROOT/configs/ds4/maya-ds4-1214-ud-q2-k-xl-1m-rampin.json
SCALE_BIN=$ROOT/tools/ds4/pin_scales
mkdir -p "$ROOT/logs"
SCALE_LOG=$ROOT/logs/pin_scales_q2kxl.log
# Both reused Engram FP8 scale tensors are ~6.0 GB total when locked.
MIN_SCALE_MLOCKED_KB=5500000
# UD-Q2_K_XL RAM-pinned experts + DSpark are ~165-175 GB after 40 GB VRAM placement; leave room for scales + OS so zero swap is used.
MIN_AVAILABLE_KB=205000000

# Stop any leftover page-cache expert pin so we never double-reside experts in RAM.
if pgrep -x pin_experts >/dev/null; then
  echo "stopping page-cache expert pin (RAM-pin keeps experts in anonymous RAM) ..."
  pkill -x pin_experts || true
  for _ in $(seq 1 60); do
    pgrep -x pin_experts >/dev/null || break
    sleep 1
  done
  if pgrep -x pin_experts >/dev/null; then
    echo "pin_experts did not exit; refusing to start the RAM-pinned engine" >&2
    exit 1
  fi
fi

# Pin the reused Engram FP8 scale tables (6 GB from /mnt/nvme/DeepSeek-V4.1-Flash-1214/model-00047/48).
if [ ! -x "$SCALE_BIN" ] || [ "$ROOT/tools/ds4/pin_scales.c" -nt "$SCALE_BIN" ]; then
  gcc -O2 -o "$SCALE_BIN" "$ROOT/tools/ds4/pin_scales.c"
fi
if ! pgrep -x pin_scales >/dev/null; then
  echo "pinning reused FP8 Engram scale tables in RAM (NUMA interleaved) ..."
  : > "$SCALE_LOG"
  setsid nohup /usr/bin/numactl --interleave=0,1 "$SCALE_BIN" "$PACKDIR" >"$SCALE_LOG" 2>&1 &
  sleep 2
  for _ in $(seq 1 300); do
    grep -q 'pin_scales: done' "$SCALE_LOG" 2>/dev/null && break
    if ! pgrep -x pin_scales >/dev/null 2>&1 && [ "$(stat -c %s "$SCALE_LOG" 2>/dev/null || echo 0)" -gt 0 ]; then
      break
    fi
    sleep 1
  done
  if ! grep -q 'pin_scales: done' "$SCALE_LOG" 2>/dev/null || ! pgrep -x pin_scales >/dev/null 2>&1 || \
     grep -q 'FAILED' "$SCALE_LOG"; then
    echo "Engram scale pin failed; see $SCALE_LOG" >&2
    tail -5 "$SCALE_LOG" >&2 || true
    exit 1
  fi
fi
scale_locked_kb() {
  local pid lck rss
  pid=$(pgrep -x pin_scales | head -n 1 || true)
  if [ -n "$pid" ] && [ -r "/proc/$pid/status" ]; then
    lck=$(awk '/^VmLck:/ {print $2}' "/proc/$pid/status")
    rss=$(awk '/^VmRSS:/ {print $2}' "/proc/$pid/status")
    lck=${lck:-0}; rss=${rss:-0}
    if [ "$lck" -lt "$rss" ]; then echo "$lck"; else echo "$rss"; fi
  else
    awk '/^Mlocked:/ {print $2}' /proc/meminfo
  fi
}
for _ in $(seq 1 120); do
  [ "$(scale_locked_kb)" -ge "$MIN_SCALE_MLOCKED_KB" ] && break
  pgrep -x pin_scales >/dev/null || { echo "pin_scales exited before locking its pages" >&2; exit 1; }
  sleep 1
done
LOCKED_KB=$(scale_locked_kb)
if [ "$LOCKED_KB" -lt "$MIN_SCALE_MLOCKED_KB" ]; then
  echo "Engram scale pages are not fully locked (${LOCKED_KB} kB < ${MIN_SCALE_MLOCKED_KB} kB); see $SCALE_LOG" >&2
  exit 1
fi
echo "Engram scales locked ($((LOCKED_KB / 1024)) MiB resident in RAM); preparing cache & launching server ..."

# Drop clean page-cache copies of the GGUF shards, DSpark drafter, and reused Engram files
# before the engine copies CPU-lane experts into anonymous RAM.
python3 - "$PACKDIR" "$ENGRAM_DIR" "$DRAFTER_BIN" <<'PY'
import glob, os, sys
pack, eng_dir, drafter = sys.argv[1], sys.argv[2], sys.argv[3]
paths = sorted(glob.glob(os.path.join(pack, 'DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-*-of-00007.gguf')))
paths += sorted(glob.glob(os.path.join(eng_dir, 'model-0004[78]-of-00048.safetensors')))
if os.path.isfile(drafter):
    paths.append(drafter)
if len(paths) < 8:
    raise SystemExit(f"expected 6 GGUF shards + 2 Engram files (+ drafter), found {len(paths)}")
step = 1 << 30
for path in paths:
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        for off in range(0, size, step):
            os.posix_fadvise(fd, off, min(step, size - off), os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
print(f"dropped page cache for {len(paths)} model/Engram/drafter files")
PY
sync
sleep 1
if [ "$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)" -lt "$MIN_AVAILABLE_KB" ]; then
  echo "not enough available RAM for RAM-pinned UD-Q2_K_XL experts (need >= $MIN_AVAILABLE_KB kB)" >&2
  grep -E '^MemTotal|^MemFree|^MemAvailable|^Cached|^SwapFree' /proc/meminfo >&2
  exit 1
fi

cd "$ROOT"
exec /usr/bin/numactl --interleave=0,1 /home/gopi/project-maya/.venv/bin/python \
  "$ROOT/serve/server.py" --engine maya --config "$CONFIG" --port 8080 --open
