#!/bin/bash
# Fast 1M DS4 launch: RAM-pinned experts (--mmap-experts off), 20 GiB Engram row cache,
# 6 GB Engram scale tables pinned + mapped for direct reads, multi-GPU Engram prefetch,
# and adaptive CPU+GPU prompt expert prefill (DS4_PREFILL_CPU=1 / DS4_ENGRAM_PREFETCH=1
# in the RAM-pin config; DS4_CHUNK_MIN=64 routes 64-511 token prompts through the chunked path,
# DS4_PREFILL_CPU_SORT=1 + DS4_PREFILL_CPU_CHEAP=1 order/select the cheapest CPU-share experts, and
# DS4_YOCO_MIN=1 + DS4_YOCO_CUT_ROWS=1 cut inside one chunk below the 1152-token skip cliff).
#
# Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
# Usage: tools/ds4/start-ds4-1m-fast.sh
set -euo pipefail
ROOT=/home/gopi/strata-deepseek4
PACKDIR=/mnt/nvme/DeepSeek-V4.1-Flash-1214-2.9bpw
CONFIG=$ROOT/configs/ds4/maya-ds4-1214-1m-rampin.json
SCALE_BIN=$ROOT/tools/ds4/pin_scales
mkdir -p "$ROOT/logs"
SCALE_LOG=$ROOT/logs/pin_scales.log
# Both Engram FP8 scale tensors are ~6.0 GB total when locked.
MIN_SCALE_MLOCKED_KB=5500000
# Anonymous expert copy is ~200 GB (~204M kB); leave room for scales + OS so no swap is used.
MIN_AVAILABLE_KB=220000000

# RAM-pinned experts are copied into anonymous RAM. A leftover page-cache expert pin would
# hold another ~213 GB and force swap, so stop it and release its pages first.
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

# Pin the small Engram FP8 scale tables (6 GB): each Engram row read needs a weight page and
# a scale page, so this removes half of the SSD reads that otherwise stall GPU0/GPU2
# (Engram layers 1 and 14) on cold prompts.  The helper re-faults pages if they are reclaimed.
if [ ! -x "$SCALE_BIN" ] || [ "$ROOT/tools/ds4/pin_scales.c" -nt "$SCALE_BIN" ]; then
  gcc -O2 -o "$SCALE_BIN" "$ROOT/tools/ds4/pin_scales.c"
fi
if ! pgrep -x pin_scales >/dev/null; then
  echo "pinning Engram scale tables in RAM (NUMA interleaved) ..."
  : > "$SCALE_LOG"
  setsid nohup /usr/bin/numactl --interleave=0,1 "$SCALE_BIN" "$PACKDIR" >"$SCALE_LOG" 2>&1 &
  # Give numactl a moment to exec pin_scales before checking pgrep (avoids an immediate-race exit).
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

# Drop clean page-cache copies of the expert and Engram files before the engine copies
# 200 GB of experts into anonymous RAM.  This avoids the double-residency swap storm seen
# when switching from the page-cache config to the RAM-pinned config.
python3 - "$PACKDIR" <<'PY'
import glob, os, sys
pack = sys.argv[1]
paths = sorted(glob.glob(os.path.join(pack, 'model-*-of-00041.safetensors')))
paths += sorted(glob.glob(os.path.join(pack, 'model-0004[78]-of-00048.safetensors')))
if len(paths) < 43:
    raise SystemExit(f"expected 41 expert + 2 Engram files, found {len(paths)}")
step = 1 << 30
for path in paths:
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        for off in range(0, size, step):
            os.posix_fadvise(fd, off, min(step, size - off), os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
print(f"dropped page cache for {len(paths)} model files")
PY
sync
sleep 1
if [ "$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)" -lt "$MIN_AVAILABLE_KB" ]; then
  echo "not enough available RAM for the 200 GB RAM-pinned expert copy (need >= $MIN_AVAILABLE_KB kB); see docs/PREFILL-FIX.md" >&2
  grep -E '^MemTotal|^MemFree|^MemAvailable|^Cached|^SwapFree' /proc/meminfo >&2
  exit 1
fi

cd "$ROOT"
exec /usr/bin/numactl --interleave=0,1 /home/gopi/project-maya/.venv/bin/python \
  "$ROOT/serve/server.py" --engine maya --config "$CONFIG" --port 8080 --open
