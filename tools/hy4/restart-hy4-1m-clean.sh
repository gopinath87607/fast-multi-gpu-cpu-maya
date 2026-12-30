#!/bin/bash
# Stop any running Strata/Maya server & engines, flush stale swap to 0 (when root/sudo available),
# drop model file page cache, and launch the direct anonymous RAM-pinned 1M Hy4.1-Flash Mix-256G server:
#   - ~208.8 GiB VmLck direct anon 2 MiB THP RAM (all 20,992 experts + 100% full 47.52 GB Engram + token_embd)
#   - Pipelined 4-GPU parallel prefill (~427 tok/s) + HY4_AB_LIVE=2 + optimal DFly2.1 decode (~18-27 tok/s lossless)
#   - Zero NVMe reads during inference, buff/cache ~6-8 GiB, VmSwap = 0 kB, ~2,540 VRAM expert slots.
#
# Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
#
# Foreground in a terminal (sudo prompts here to flush any pre-existing swap to 0):
#   /home/gopi/strata-deepseek4/tools/hy4/restart-hy4-1m-clean.sh
# Engram on NVMe SSD (all 20,992 experts still 100% RAM-pinned; ~2x faster startup, ~75 GiB RAM free):
#   /home/gopi/strata-deepseek4/tools/hy4/restart-hy4-1m-clean.sh --engram-ssd
#   /home/gopi/strata-deepseek4/tools/hy4/restart-hy4-1m-clean.sh --engram-ssd --evict   # strict 0-cache SSD Engram
# Cold start (also flushes all system page caches via drop_caches):
#   /home/gopi/strata-deepseek4/tools/hy4/restart-hy4-1m-clean.sh --cold
# Detached (authenticate sudo once first):
#   sudo -v
#   setsid nohup /home/gopi/strata-deepseek4/tools/hy4/restart-hy4-1m-clean.sh \
#     > /tmp/hy4_start.log 2>&1 < /dev/null &
set -u

ROOT=/home/gopi/strata-deepseek4
COLD=0
START_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --cold) COLD=1 ;;
    --engram-ssd|--ssd-engram|--evict|--engram-evict) START_ARGS+=("$arg") ;;
    *) echo "unknown option: $arg (use --cold, --engram-ssd, --evict)" >&2; exit 2 ;;
  esac
done

# Stop server and any running engine/pin helper cleanly.
srv_pids=$(pgrep -f "$ROOT/serve/server.py" 2>/dev/null || true)
if [ -n "${srv_pids:-}" ]; then
  kill $srv_pids 2>/dev/null || true
fi
for proc in maya-hy4 maya-ds4 strata-nemochonk strata-glimmer pin_experts pin_scales; do
  pkill -x "$proc" 2>/dev/null || true
done

# Wait for engines to release RAM/VRAM and port 8080 before starting again.
for _ in $(seq 1 30); do
  if ! pgrep -x maya-hy4 >/dev/null 2>&1 && ! pgrep -x maya-ds4 >/dev/null 2>&1 && \
     ! pgrep -x strata-nemochonk >/dev/null 2>&1 && ! pgrep -x strata-glimmer >/dev/null 2>&1 && \
     ! pgrep -f "$ROOT/serve/server.py" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
for proc in maya-hy4 maya-ds4 strata-nemochonk strata-glimmer pin_experts pin_scales; do
  pkill -9 -x "$proc" 2>/dev/null || true
done
pkill -9 -f "$ROOT/serve/server.py" 2>/dev/null || true
sleep 2
sync

flush_root() {
  if [ "$COLD" -eq 1 ]; then
    echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
  fi
  swapoff -a 2>/dev/null || true
  swapon -a 2>/dev/null || true
}
flush_sudo() {
  if [ "$COLD" -eq 1 ]; then
    echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null || true
  fi
  sudo swapoff -a || true
  sudo swapon -a || true
}

if [ "$(id -u)" -eq 0 ]; then
  flush_root
elif sudo -n true 2>/dev/null; then
  flush_sudo
elif [ -t 0 ]; then
  if sudo -v; then
    flush_sudo
  fi
else
  echo "warning: sudo unavailable without a terminal; skipping swapoff (start-hy4-1m-rampin.sh still drops shard cache and pins RAM with 0 new swap)" >&2
fi

cd "$ROOT" || exit 1
exec env BROWSER=true "$ROOT/tools/hy4/start-hy4-1m-rampin.sh" "${START_ARGS[@]}"
