#!/bin/bash
# Stop the DS4 server/engine, clean memory state, then start the locked 1M config.
# Persistent repo copy (not /tmp).
#
# Foreground in a terminal (sudo prompts here):
#   /home/gopi/strata-deepseek4/tools/ds4/restart-ds4-1m-clean.sh
# Detached (authenticate sudo once first):
#   sudo -v
#   setsid nohup /home/gopi/strata-deepseek4/tools/ds4/restart-ds4-1m-clean.sh \
#     > /tmp/ds4perf/start.log 2>&1 < /dev/null &
set -u

ROOT=/home/gopi/strata-deepseek4

# Stop server and engine cleanly.  Full-path pattern avoids matching the caller.
srv_pids=$(pgrep -f "$ROOT/serve/server.py" 2>/dev/null || true)
if [ -n "${srv_pids:-}" ]; then
  kill $srv_pids 2>/dev/null || true
fi
eng_pids=$(pgrep -x maya-ds4 2>/dev/null || true)
if [ -n "${eng_pids:-}" ]; then
  kill $eng_pids 2>/dev/null || true
fi
pkill -x pin_experts 2>/dev/null || true
pkill -x pin_scales 2>/dev/null || true

# Wait for the engine to release its ~208 GB RAM (and port 8080) before starting again.
for _ in $(seq 1 30); do
  if ! pgrep -x maya-ds4 >/dev/null 2>&1 && ! pgrep -f "$ROOT/serve/server.py" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
pkill -9 -x maya-ds4 2>/dev/null || true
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
