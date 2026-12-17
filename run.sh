#!/bin/sh
# Start the fast-multi-gpu-cpu-maya (DeepSeek-V4.1-Flash) web server.
#   ./run.sh                 -> strata-ds4.json, port 8080
#   ./run.sh other.json      -> another config
#   PORT=9000 ./run.sh       -> another port
set -e
cd "$(dirname "$0")"
exec numactl --interleave=0,1 python3 -m serve.server --engine maya --config "${1:-strata-ds4.json}" --port "${PORT:-8080}" --open
