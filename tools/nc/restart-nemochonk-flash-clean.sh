#!/bin/bash
# Stop the NemoChonk Flash server/engine (and any stale server.py / DS4 engine
# holding port 8080), clean up, then start the validated Flash-422B 1M config.
# Same pattern as tools/ds4/restart-ds4-1m-clean.sh and tools/nc/restart-nemochonk-1m-clean.sh.
#
# Foreground in a terminal (load takes ~5.5 min):
#   /home/gopi/strata-deepseek4/tools/nc/restart-nemochonk-flash-clean.sh
# Detached (preferred):
#   setsid nohup /home/gopi/strata-deepseek4/tools/nc/restart-nemochonk-flash-clean.sh \
#     > /tmp/nc_flash_start.log 2>&1 < /dev/null &
# Lower active-CPU preset (local per-NUMA pools, ~7-14% slower decode/mixed):
#   /home/gopi/strata-deepseek4/tools/nc/restart-nemochonk-flash-clean.sh lowcpu
# Optional deep memory cleanup (drop_caches/swapoff; may slow next model load):
#   NC_CLEAN_MEMORY=1 /home/gopi/strata-deepseek4/tools/nc/restart-nemochonk-flash-clean.sh
#
# Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
set -u

ROOT=/home/gopi/strata-deepseek4
CONFIG_ARG="${1:-${NC_CONFIG:-}}"

# Stop server.py wrappers (if any), the NemoChonk engine, and DS4 engine/pin helpers that may
# hold port 8080 / host RAM. Full-path/name patterns avoid matching this script/caller.
srv_pids=$(pgrep -f "$ROOT/serve/server.py" 2>/dev/null || true)
nc_pids=$(pgrep -f "$ROOT/build-nemochonk/strata-nemochonk" 2>/dev/null || true)
ds4_pids=$(pgrep -x maya-ds4 2>/dev/null || true)
hy4_pids=$(pgrep -x maya-hy4 2>/dev/null || true)
glm_pids=$(pgrep -x strata-glimmer 2>/dev/null || true)
for p in $srv_pids $nc_pids $ds4_pids $hy4_pids $glm_pids; do
  kill "$p" 2>/dev/null || true
done
pkill -x pin_experts 2>/dev/null || true
pkill -x pin_scales 2>/dev/null || true

# Wait for the engine to release its ~170 GiB host RAM and port 8080 before restarting.
for _ in $(seq 1 90); do
  if ! pgrep -f "$ROOT/build-nemochonk/strata-nemochonk" >/dev/null 2>&1 &&
     ! pgrep -f "$ROOT/serve/server.py" >/dev/null 2>&1 &&
     ! pgrep -x maya-ds4 >/dev/null 2>&1 &&
     ! pgrep -x maya-hy4 >/dev/null 2>&1 &&
     ! pgrep -x strata-glimmer >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
pkill -9 -f "$ROOT/build-nemochonk/strata-nemochonk" 2>/dev/null || true
pkill -9 -f "$ROOT/serve/server.py" 2>/dev/null || true
pkill -9 -x maya-ds4 2>/dev/null || true
pkill -9 -x maya-hy4 2>/dev/null || true
pkill -9 -x strata-glimmer 2>/dev/null || true
sleep 2
sync

# Optional cache/swap cleanup needs root. Flash uses ~170 GiB host RAM; free RAM should be
# ample on a 256 GiB host, so set NC_CLEAN_MEMORY=1 only for a cold-memory reset.
if [ "${NC_CLEAN_MEMORY:-0}" = "1" ]; then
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
    echo "warning: sudo unavailable without a terminal; skipping drop_caches/swapoff" >&2
  fi
fi

cd "$ROOT" || exit 1
if [ -n "${CONFIG_ARG:-}" ]; then
  exec env BROWSER="${BROWSER:-true}" "$ROOT/tools/nc/start-nemochonk-flash-fast.sh" "$CONFIG_ARG"
else
  exec env BROWSER="${BROWSER:-true}" "$ROOT/tools/nc/start-nemochonk-flash-fast.sh"
fi
