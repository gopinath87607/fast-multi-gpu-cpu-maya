#!/bin/bash
# Stop any running DS4/Hy4/NemoChonk/Glimmer server/engine, clean memory state, then start
# the locked 1M DeepSeek-V4.1-Flash-1214 EXL3 2.9bpw RAM-pin config.
# Persistent repo copy (not /tmp).
#
# Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
#
# Foreground in a terminal (sudo prompts here):
#   /home/gopi/strata-deepseek4/tools/ds4/restart-ds4-1m-clean.sh
# Detached (authenticate sudo once first):
#   sudo -v
#   setsid nohup /home/gopi/strata-deepseek4/tools/ds4/restart-ds4-1m-clean.sh \
#     > /tmp/ds4perf/start.log 2>&1 < /dev/null &
set -u

ROOT=/home/gopi/strata-deepseek4

# Stop server and any running engine/pin helpers cleanly. Full-path pattern avoids matching the caller.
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

# Wait for engines to release RAM (~208 GB) and port 8080 before starting again.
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

# Optional cache/swap cleanup needs root.  Use passwordless sudo if available; otherwise ask
# interactively when run in a terminal; skip safely when detached without credentials.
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

# Start the locked 1M config (launcher starts pin_scales, drops model page cache, checks RAM).
cd "$ROOT" || exit 1
exec env BROWSER=true "$ROOT/tools/ds4/start-ds4-1m-fast.sh"
