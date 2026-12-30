#!/bin/bash
# Stop any running DS4/Hy4/NemoChonk/Glimmer server, clean memory/swap state, verify the
# remote --part-serve GPU is reachable, then launch the 5-GPU 1 Gbps TCP RPC
# DeepSeek-V4.1-Flash-1214 EXL3 2.9bpw 1M preset (--part-from 39 + DSpark tap forwarding).
#
# Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
#
# Usage:
#   /home/gopi/strata-deepseek4/tools/ds4/restart-ds4-1214-2.9bpw-1m-rpc-clean.sh [REMOTE_IP:PORT]
# Example:
#   /home/gopi/strata-deepseek4/tools/ds4/restart-ds4-1214-2.9bpw-1m-rpc-clean.sh 10.0.0.2:50052
set -u

ROOT=/home/gopi/strata-deepseek4
REMOTE_PART="${1:-10.0.0.2:50052}"

# Fail fast BEFORE stopping a live local server if the remote RPC part server is not listening.
python3 - "$REMOTE_PART" <<'PY' || exit 1
import socket, sys
ep = sys.argv[1]
if ":" not in ep:
    raise SystemExit(f"Invalid remote endpoint '{ep}': expected HOST:PORT (e.g. 10.0.0.2:50052)")
host, port_s = ep.rsplit(":", 1)
try:
    port = int(port_s)
except ValueError:
    raise SystemExit(f"Invalid port in '{ep}'")
try:
    with socket.create_connection((host, port), timeout=3.0):
        pass
except OSError as e:
    raise SystemExit(
        f"Remote part server is NOT reachable at {host}:{port} ({e}).\n"
        f"Start tools/ds4/start-ds4-1214-part39-win.ps1 -PackDir C:\\maya-part37-29bpw\\maya-ds4 on the remote GPU first (local servers left untouched)."
    )
print(f"remote part server verified at {host}:{port}; stopping local engines for clean EXL3 2.9bpw RPC restart ...")
PY

# Stop server and any running engine/pin helpers cleanly.
srv_pids=$(pgrep -f "$ROOT/serve/server.py" 2>/dev/null || true)
if [ -n "${srv_pids:-}" ]; then
  kill $srv_pids 2>/dev/null || true
fi
for bin in maya-ds4 maya-hy4 strata-nemochonk strata-glimmer; do
  eng_pids=$(pgrep -x "$bin" 2>/dev/null || true)
  if [ -n "${eng_pids:-}" ]; then
    kill $eng_pids 2>/dev/null || true
  fi
done
pkill -x pin_experts 2>/dev/null || true
pkill -x pin_scales 2>/dev/null || true

# Wait for engines to release RAM/VRAM and port 8080 before starting again.
for _ in $(seq 1 30); do
  if ! pgrep -x maya-ds4 >/dev/null 2>&1 && ! pgrep -x maya-hy4 >/dev/null 2>&1 && \
     ! pgrep -x strata-nemochonk >/dev/null 2>&1 && ! pgrep -x strata-glimmer >/dev/null 2>&1 && \
     ! pgrep -f "$ROOT/serve/server.py" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
for bin in maya-ds4 maya-hy4 strata-nemochonk strata-glimmer; do
  pkill -9 -x "$bin" 2>/dev/null || true
done
pkill -9 -f "$ROOT/serve/server.py" 2>/dev/null || true
sleep 2
sync

# Optional cache/swap cleanup needs root.
if [ "$(id -u)" -eq 0 ]; then
  echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
  swapoff -a 2>/dev/null || true
  swapon -a 2>/dev/null || true
elif sudo -n true 2>/dev/null; then
  echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null || true
  sudo swapoff -a || true
  sudo swapon -a || true
elif [ -t 0 ]; then
  if sudo -v; then
    echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null || true
    sudo swapoff -a || true
    sudo swapon -a || true
  fi
else
  echo "warning: sudo unavailable without a terminal; skipping drop_caches/swapoff (not required for the RAM-pin start)" >&2
fi

cd "$ROOT" || exit 1
exec env BROWSER=true "$ROOT/tools/ds4/start-ds4-1214-2.9bpw-1m-rpc.sh" "$REMOTE_PART"
