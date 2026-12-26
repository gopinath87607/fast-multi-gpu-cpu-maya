#!/bin/bash
# Fast NemoChonk-Flash-422B-A24B 1M launch for this rig.
# Uses the validated config by default:
#   GPU order 2,1,0,3, split 11,10,14,17 (8 GB 5060s on early/pruned blocks,
#   12 GB 3060s on the heavy stages), mix scheduler MIX_T=4096, PIPE_CHUNK=4096,
#   --vram-reserve-gb 0.25, MTP off, suffix lookup on, lazy vision, 8 HTTP slots.
#
# Usage:
#   tools/nc/start-nemochonk-flash-fast.sh [config.json|lowcpu]
# Env overrides:
#   NC_PORT=8080        HTTP port
#   NC_CONFIG=/path     Config path (default: configs/nemochonk/nemochonk-flash-422b-1m.json)
#   NC_DRY_RUN=1        Print launch command without executing
#
# Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
set -euo pipefail

ROOT=/home/gopi/strata-deepseek4
CONFIG_ARG="${1:-${NC_CONFIG:-$ROOT/configs/nemochonk/nemochonk-flash-422b-1m.json}}"
case "$CONFIG_ARG" in
  lowcpu|low-cpu) CONFIG="$ROOT/configs/nemochonk/nemochonk-flash-422b-1m-lowcpu.json" ;;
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
except Exception:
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
  echo "NemoChonk Flash dry run:"
  printf '  cd %q && ' "$ROOT"; printf '%q ' "${CMD[@]}"; echo
  exit 0
fi

echo "Starting NemoChonk Flash (config=$(basename "$CONFIG"), port=$PORT, load ~5.5 min) ..."
cd "$ROOT"
exec "${CMD[@]}"
