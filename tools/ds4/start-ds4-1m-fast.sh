#!/bin/bash
# Fast 1M DS4 launch: 8 GB Engram row cache + 199 GB target experts pinned in RAM.
# Usage: tools/ds4/start-ds4-1m-fast.sh
set -euo pipefail
ROOT=/home/gopi/strata-deepseek4
PACKDIR=/mnt/nvme/DeepSeek-V4.1-Flash-1214-2.9bpw
PIN_BIN=$ROOT/tools/ds4/pin_experts
PIN_LOG=$ROOT/pin_experts.log
# The 41 expert files total ~213 GB decimal (~208M kB when locked).
MIN_MLOCKED_KB=150000000
[ -x "$PIN_BIN" ] || gcc -O2 -pthread -o "$PIN_BIN" "$ROOT/tools/ds4/pin_experts.c"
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
# Never start the engine until the pages really are locked (the old stale-log race could get here early).
for _ in $(seq 1 120); do
  [ "$(awk '/^Mlocked:/ {print $2}' /proc/meminfo)" -ge "$MIN_MLOCKED_KB" ] && break
  pgrep -x pin_experts >/dev/null || { echo "pin_experts exited before locking the experts" >&2; exit 1; }
  sleep 1
done
if [ "$(awk '/^Mlocked:/ {print $2}' /proc/meminfo)" -lt "$MIN_MLOCKED_KB" ]; then
  echo "expert pages are not fully locked; see $PIN_LOG" >&2
  exit 1
fi
cd "$ROOT"
exec /usr/bin/numactl --interleave=0,1 /home/gopi/project-maya/.venv/bin/python \
  "$ROOT/serve/server.py" --engine maya --config "$ROOT/maya-ds4-1214-1m.json" --port 8080 --open
