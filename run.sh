#!/bin/sh
# Start the fast-multi-gpu-cpu-maya web server.
#   ./run.sh                                          -> configs/ds4/maya-ds4-1214-1m-rampin.json, port 8080
#   ./run.sh configs/hy4/hy41-flash-abliterated-mix256g-1m-ssd-engram.json
#   ./run.sh configs/nemochonk/nemochonk-nano-1m.json (auto-selects --engine nemochonk)
#   PORT=9000 ./run.sh                                -> custom port
set -e
cd "$(dirname "$0")"
CFG="${1:-configs/ds4/maya-ds4-1214-1m-rampin.json}"
ENGINE="${ENGINE:-maya}"
case "$(basename "$CFG")" in
  nemochonk-*) ENGINE="${ENGINE_OVERRIDE:-nemochonk}" ;;
esac
mkdir -p logs
exec numactl --interleave=0,1 python3 -m serve.server --engine "$ENGINE" --config "$CFG" --port "${PORT:-8080}" --open
