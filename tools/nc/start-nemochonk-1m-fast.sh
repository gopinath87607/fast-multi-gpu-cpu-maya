#!/bin/bash
# Fast NemoChonk-Nano-95B-A7B 1M launch for this rig.
# Uses the validated config by default:
#   NemoChonk DFlash2 d=1, tap next_read_rms, split 9,11,11,9, reserve 0.25 GB,
#   mix scheduler MIX_T=4096, CPU_HT=0, CPU_SPIN_US=0, lazy vision, 8 HTTP slots.
#
# Usage:
#   tools/nc/start-nemochonk-1m-fast.sh [config.json|nvfp4|lowram|dflash2|ternary|ternary-mtp]
# Env overrides:
#   NC_PORT=8080        HTTP port
#   NC_CONFIG=/path     Config path (default: configs/nemochonk/nemochonk-nano-1m.json)
#   NC_DRY_RUN=1        Print launch command without executing
#
# Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
set -euo pipefail

ROOT=/home/gopi/strata-deepseek4
CONFIG_ARG="${1:-${NC_CONFIG:-$ROOT/configs/nemochonk/nemochonk-nano-1m.json}}"
case "$CONFIG_ARG" in
  nvfp4|nvfp4-fast) CONFIG="$ROOT/configs/nemochonk/nemochonk-nano-1m-nvfp4-fast.json" ;;
  lowram|low-ram) CONFIG="$ROOT/configs/nemochonk/nemochonk-nano-1m-lowram.json" ;;
  dflash2) CONFIG="$ROOT/configs/nemochonk/nemochonk-nano-1m-dflash2.json" ;;
  ternary) CONFIG="$ROOT/configs/nemochonk/nemochonk-ternary-flash-422b-1m.json" ;;
  ternary-mtp) CONFIG="$ROOT/configs/nemochonk/nemochonk-ternary-flash-422b-1m-mtp.json" ;;
  *) CONFIG="$CONFIG_ARG" ;;
esac
PORT="${NC_PORT:-8080}"
PY=/home/gopi/project-maya/.venv/bin/python

if [ ! -f "$CONFIG" ]; then
  echo "config not found: $CONFIG" >&2
  exit 1
fi
EXE=$(python3 - "$CONFIG" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding='utf-8-sig'))
    print(d.get('exe') or '')
except Exception as e:
    print('', end='')
PY
)
if [ -z "$EXE" ]; then
  EXE="$ROOT/build-nemochonk/strata-nemochonk"
fi
if [ ! -x "$EXE" ]; then
  echo "NemoChonk binary not executable: $EXE" >&2
  exit 1
fi
if [ ! -x "$PY" ]; then
  echo "server python not executable: $PY" >&2
  exit 1
fi

CMD=(/usr/bin/numactl --interleave=0,1 "$PY" "$ROOT/serve/server.py"
     --engine nemochonk --config "$CONFIG" --port "$PORT" --open)

if [ "${NC_DRY_RUN:-0}" = "1" ]; then
  echo "NemoChonk dry run:"
  printf '  cd %q && ' "$ROOT"; printf '%q ' "${CMD[@]}"; echo
  exit 0
fi

echo "Starting NemoChonk (config=$(basename "$CONFIG"), port=$PORT, GPUs from config) ..."
cd "$ROOT"
exec "${CMD[@]}"
