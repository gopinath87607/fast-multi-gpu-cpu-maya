#!/bin/bash
cfg="$1"; tag="$2"
# stop existing server and its engine
for p in $(pgrep -f '/home/gopi/strata-deepseek4/serve/server[.]py' 2>/dev/null); do kill -TERM "$p" 2>/dev/null; done
for p in $(pgrep -f 'build-check/maya-ds4 --serve' 2>/dev/null); do kill -TERM "$p" 2>/dev/null; done
for i in $(seq 1 20); do pgrep -f 'build-check/maya-ds4 --serve' >/dev/null || break; sleep 1; done
for p in $(pgrep -f 'build-check/maya-ds4 --serve' 2>/dev/null); do kill -KILL "$p" 2>/dev/null; done
for i in $(seq 1 20); do ss -ltn 2>/dev/null | grep -q ":8080 " || break; sleep 1; done
setsid nohup /usr/bin/numactl --interleave=0,1 "/home/gopi/project-maya/.venv/bin/python" "/home/gopi/strata-deepseek4/serve/server.py" --engine maya --config "$cfg" --port 8080 > "/tmp/ds4perf/$tag.srv.log" 2>&1 < /dev/null &
for i in $(seq 1 220); do
  if curl -sS --max-time 2 http://127.0.0.1:8080/health >/dev/null 2>&1; then echo "READY $tag after $((i*2))s"; exit 0; fi
  sleep 2
done
echo "NOT READY $tag"; tail -3 "/tmp/ds4perf/$tag.srv.log"; exit 1
