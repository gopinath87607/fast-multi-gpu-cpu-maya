#!/bin/bash
# Fast 1M DS4 launch: 8 GB Engram row cache + 213 GB target experts and 6 GB Engram scale tables pinned in RAM.
# Usage: tools/ds4/start-ds4-1m-fast.sh
set -euo pipefail
ROOT=/home/gopi/strata-deepseek4
PACKDIR=/mnt/nvme/DeepSeek-V4.1-Flash-1214-2.9bpw
PIN_BIN=$ROOT/tools/ds4/pin_experts
PIN_LOG=$ROOT/pin_experts.log
SCALE_BIN=$ROOT/tools/ds4/pin_scales
SCALE_LOG=$ROOT/pin_scales.log
# 41 expert files (~213 GB decimal) + both Engram scale tables (~6.1 GB) when all are locked.
MIN_MLOCKED_KB=205000000
[ -x "$PIN_BIN" ] || gcc -O2 -pthread -o "$PIN_BIN" "$ROOT/tools/ds4/pin_experts.c"
[ -x "$SCALE_BIN" ] || gcc -O2 -o "$SCALE_BIN" "$ROOT/tools/ds4/pin_scales.c"
if ! pgrep -x pin_experts >/dev/null; then
  if [ "$(awk '/^Mlocked:/ {print $2}' /proc/meminfo)" -lt 1000000 ]; then
    echo "expert pages cold: warming 213 GB sequentially (takes several minutes on this NVMe) ..."
    ( cd "$PACKDIR" && ls model-*-of-00041.safetensors | \
      /usr/bin/numactl --interleave=0,1 xargs -P 32 -I{} sh -c 'cat "$1" >/dev/null' _ {} )
    echo "expert pages warm; pinning ..."
  fi
  echo "pinning target experts in RAM (NUMA interleaved) ..."
  : > "$PIN_LOG"   # never let a stale 'all locked' satisfy the wait below
  setsid nohup /usr/bin/numactl --interleave=0,1 "$PIN_BIN" "$PACKDIR" 8 >"$PIN_LOG" 2>&1 &
  for _ in $(seq 1 900); do
    grep -q 'all locked' "$PIN_LOG" 2>/dev/null && break
    pgrep -x pin_experts >/dev/null || break
    sleep 1
  done
  if ! grep -q 'all locked' "$PIN_LOG" 2>/dev/null || ! pgrep -x pin_experts >/dev/null; then
    echo "expert pin failed; see $PIN_LOG" >&2
    tail -5 "$PIN_LOG" >&2 || true
    exit 1
  fi
fi
# Pin the small Engram FP8 scale tables (6 GB): each Engram row read needs a weight page and a scale page, so this
# removes half of the SSD reads that otherwise stall GPU0/GPU2 (Engram layers 1 and 14) on cold prompts.
if ! pgrep -x pin_scales >/dev/null; then
  echo "pinning Engram scale tables in RAM (NUMA interleaved) ..."
  : > "$SCALE_LOG"
  setsid nohup /usr/bin/numactl --interleave=0,1 "$SCALE_BIN" "$PACKDIR" >"$SCALE_LOG" 2>&1 &
  for _ in $(seq 1 300); do
    grep -q 'pin_scales: done' "$SCALE_LOG" 2>/dev/null && break
    pgrep -x pin_scales >/dev/null || break
    sleep 1
  done
  if ! grep -q 'pin_scales: done' "$SCALE_LOG" 2>/dev/null || ! pgrep -x pin_scales >/dev/null || \
     grep -q 'FAILED' "$SCALE_LOG"; then
    echo "Engram scale pin failed; see $SCALE_LOG" >&2
    tail -5 "$SCALE_LOG" >&2 || true
    exit 1
  fi
fi
# Never start the engine until the pages really are locked (the old stale-log race could get here early).
for _ in $(seq 1 120); do
  [ "$(awk '/^Mlocked:/ {print $2}' /proc/meminfo)" -ge "$MIN_MLOCKED_KB" ] && break
  { pgrep -x pin_experts >/dev/null && pgrep -x pin_scales >/dev/null; } || {
    echo "a pin daemon exited before locking its pages" >&2; exit 1; }
  sleep 1
done
if [ "$(awk '/^Mlocked:/ {print $2}' /proc/meminfo)" -lt "$MIN_MLOCKED_KB" ]; then
  echo "expert/scale pages are not fully locked; see $PIN_LOG and $SCALE_LOG" >&2
  exit 1
fi
cd "$ROOT"
exec /usr/bin/numactl --interleave=0,1 /home/gopi/project-maya/.venv/bin/python \
  "$ROOT/serve/server.py" --engine maya --config "$ROOT/maya-ds4-1214-1m.json" --port 8080 --open
