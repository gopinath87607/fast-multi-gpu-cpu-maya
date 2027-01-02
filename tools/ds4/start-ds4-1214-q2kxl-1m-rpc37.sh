#!/bin/bash
# 5-GPU (4× Linux GPUs + 1× Remote 16 GB+ GPU over 1 Gbps TCP RPC) DeepSeek-V4.1-Flash
# UD-Q2_K_XL 1M launch — 25.8 GB (--part-from 37: L37..39 + DSpark L40..42 + Head) zero-SSD preset:
#   - Remote GPU (e.g. Windows RTX 3080 16 GB + 32 GB RAM): L37..39 (3 trunk layers) + DSpark + Head
#     (~11.3 GB VRAM with +664 MB cache fix + 11.6 GB = 100% WDDM-pinned RAM, ZERO SSD experts, 0 DSpark taps!)
#   - Linux 4-GPU front: L0..36 cyclic (5,5,5,6,6@0,3@1,2@2,8@3 = 11/8/7/11 layers), frees ~20 GiB Linux RAM!
#
# Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
# Usage: tools/ds4/start-ds4-1214-q2kxl-1m-rpc37.sh [HOST:PORT]
set -euo pipefail
ROOT=/home/gopi/strata-deepseek4
PACKDIR=/mnt/nvme/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL
ENGRAM_DIR=/mnt/nvme/DeepSeek-V4.1-Flash-1214
DRAFTER_BIN=/mnt/nvme/DeepSeek-V4.1-Flash-1214-dspark/dspark.bin
BASE_CONFIG=$ROOT/configs/ds4/maya-ds4-1214-ud-q2-k-xl-1m-rpc37.json
REMOTE_PART=${1:-10.0.0.2:50052}
SCALE_BIN=$ROOT/tools/ds4/pin_scales
mkdir -p "$ROOT/logs"
SCALE_LOG=$ROOT/logs/pin_scales_q2kxl.log
MIN_SCALE_MLOCKED_KB=5500000
MIN_AVAILABLE_KB=182000000

python3 - "$REMOTE_PART" <<'PY'
import socket, sys
ep = sys.argv[1]
if ":" not in ep:
    raise SystemExit(f"Invalid --remote-part '{ep}': expected HOST:PORT (e.g. 10.0.0.2:50052)")
host, port_s = ep.rsplit(":", 1)
port = int(port_s)
try:
    with socket.create_connection((host, port), timeout=3.0):
        pass
except OSError as e:
    raise SystemExit(
        f"Cannot reach remote part server at {host}:{port} ({e}).\n"
        f"Start tools/ds4/start-ds4-1214-part39-win.ps1 -PackDir C:\\maya-part32\\maya-ds4 -PartFrom 37 -ReserveMiB 750 -DraftVram 96 -CopyGb 12 -CpuThreads 8 -DnPair 2 on the remote machine first."
    )
print(f"remote part server reachable at {host}:{port}")
PY

CONFIG="$BASE_CONFIG"
if [ "$REMOTE_PART" != "10.0.0.2:50052" ]; then
  CONFIG=/tmp/maya-ds4-1214-ud-q2-k-xl-1m-rpc37-override.json
  python3 - "$BASE_CONFIG" "$CONFIG" "$REMOTE_PART" <<'PY'
import json, sys
src, dst, ep = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = json.load(open(src))
args = cfg["args"]
idx = args.index("--remote-part")
args[idx + 1] = ep
cfg.setdefault("installer", {}).setdefault("as_set_up", {})["remote_part"] = ep
with open(dst, "w") as f:
    json.dump(cfg, f, indent=2)
PY
fi

if pgrep -x pin_experts >/dev/null; then
  pkill -x pin_experts || true
  for _ in $(seq 1 60); do pgrep -x pin_experts >/dev/null || break; sleep 1; done
  pgrep -x pin_experts >/dev/null && { echo "pin_experts did not exit" >&2; exit 1; }
fi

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
    if ! pgrep -x pin_scales >/dev/null 2>&1 && [ "$(stat -c %s "$SCALE_LOG" 2>/dev/null || echo 0)" -gt 0 ]; then break; fi
    sleep 1
  done
  if ! grep -q 'pin_scales: done' "$SCALE_LOG" 2>/dev/null || ! pgrep -x pin_scales >/dev/null 2>&1 || grep -q 'FAILED' "$SCALE_LOG"; then
    echo "Engram scale pin failed; see $SCALE_LOG" >&2; tail -5 "$SCALE_LOG" >&2 || true; exit 1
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
  pgrep -x pin_scales >/dev/null || { echo "pin_scales exited early" >&2; exit 1; }
  sleep 1
done
LOCKED_KB=$(scale_locked_kb)
[ "$LOCKED_KB" -ge "$MIN_SCALE_MLOCKED_KB" ] || { echo "Engram scales not locked" >&2; exit 1; }
echo "Engram scales locked ($((LOCKED_KB / 1024)) MiB resident in RAM); preparing cache & launching RPC37 server ..."

python3 - "$PACKDIR" "$ENGRAM_DIR" "$DRAFTER_BIN" <<'PY'
import glob, os, sys
pack, eng_dir, drafter = sys.argv[1], sys.argv[2], sys.argv[3]
paths = sorted(glob.glob(os.path.join(pack, 'DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-*-of-00007.gguf')))
paths += sorted(glob.glob(os.path.join(eng_dir, 'model-0004[78]-of-00048.safetensors')))
if os.path.isfile(drafter): paths.append(drafter)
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
  echo "not enough available RAM for RAM-pinned UD-Q2_K_XL RPC37 front (need >= $MIN_AVAILABLE_KB kB)" >&2
  exit 1
fi

cd "$ROOT"
exec /usr/bin/numactl --interleave=0,1 /home/gopi/project-maya/.venv/bin/python \
  "$ROOT/serve/server.py" --engine maya --config "$CONFIG" --port 8080 --open
