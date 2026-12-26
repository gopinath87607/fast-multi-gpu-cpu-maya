#!/bin/bash
# Fast 1M Hy4.1-Flash Mix-256G launch with direct anonymous 2 MiB THP RAM pinning (matching DS4's
# --mmap-experts off), 100% full Engram in RAM, pipelined 4-GPU parallel prefill, and optimal DFly2.1 decode:
#   - All 20,992 routed experts (176.0 GB = 163.9 GiB) + token_embd (0.74 GB) loaded directly into
#     private anonymous 2 MiB THP RAM slabs (MPOL_PREFERRED per NUMA node, 100% NUMA local, mlock'd;
#     HY4_RAM_CUDA_REG=0 reclaims ~1.41 GiB of GPU page-table VRAM -> 2,750 decode VRAM slots / 2,850 on spec=0).
#   - 100% full Engram (47.52 GB = 44.26 GiB) loaded directly into NUMA-interleaved 2 MiB THP RAM
#     and mlock'd (--ram-engram -> 0.01-0.02 ms/window, ZERO NVMe reads during inference).
#   - Source GGUF page cache dropped before & during copy so Linux buff/cache stays ~8-10 GiB,
#     VmLck ~208.8 GiB, RssAnon ~210.8 GiB, MemAvailable ~22.4 GiB, and VmSwap = 0 kB.
#   - 100% unified VRAM lending/borrowing (prompt arena + 12 KV tails incl. Layer 0 + 12 l.pooled tails +
#     lendable DFly2.1 w_arena on spec=0 + Vision), HY4_ATTN_TC=1 + HY4_ATTN_FLASH=1, 2-barrier fused AVX-2
#     CPU lane, overlapped sh_down, and pipelined 4-GPU prefill (431-442 tok/s @ 4K-24K; 20.7-29.7 tok/s lossless).
#
# Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
# Usage:
#   tools/hy4/start-hy4-1m-rampin.sh                # 100% RAM-pinned experts + 100% RAM-pinned Engram (~208.8 GiB VmLck)
#   tools/hy4/start-hy4-1m-rampin.sh --engram-ssd   # 100% RAM-pinned experts (~164.6 GiB VmLck) + Engram on NVMe SSD
#   tools/hy4/start-hy4-1m-rampin.sh --engram-ssd --evict  # same, plus strict NVMe auto-evict (0 Engram page cache)
set -euo pipefail
ROOT=/home/gopi/strata-deepseek4
ENGRAM_SSD=0
ENGRAM_EVICT=0
for arg in "$@"; do
  case "$arg" in
    --engram-ssd|--ssd-engram) ENGRAM_SSD=1 ;;
    --evict|--engram-evict) ENGRAM_EVICT=1 ;;
    *) echo "unknown option: $arg (use --engram-ssd and/or --evict)" >&2; exit 2 ;;
  esac
done

mkdir -p "$ROOT/logs"
if [ "$ENGRAM_SSD" -eq 1 ]; then
  CONFIG=$ROOT/configs/hy4/hy41-flash-abliterated-mix256g-1m-ssd-engram.json
  # ~164.6 GiB locked anon RAM (all 20,992 experts + token_embd), Engram kept on NVMe SSD (~75 GiB RAM free).
  MIN_AVAILABLE_KB=175000000
  ULIM_MIN_KB=175000000
  if [ "$ENGRAM_EVICT" -eq 1 ]; then
    export HY4_ENGRAM_EVICT=1
    echo "[hy4] Engram mode: NVMe SSD (strict auto-evict, 0 Engram RAM cache; experts 100% RAM-pinned)"
  else
    echo "[hy4] Engram mode: NVMe SSD (demand-paged MADV_RANDOM+WILLNEED, 0s Engram load; experts 100% RAM-pinned)"
  fi
else
  CONFIG=$ROOT/configs/hy4/hy41-flash-abliterated-mix256g-1m.json
  # ~208.8 GiB locked anon RAM (163.9 GiB experts + 44.3 GiB full Engram + 0.7 GiB token_embd) + ~4 GiB runtime;
  # require >= 220,000,000 kB (~210 GiB) available so zero swap is ever used.
  MIN_AVAILABLE_KB=220000000
  ULIM_MIN_KB=220000000
fi

# Release any leftover DS4 RAM-pin helpers (pin_scales holds ~5.2 GiB Mlocked; pin_experts ~213 GB).
for helper in pin_experts pin_scales; do
  if pgrep -x "$helper" >/dev/null 2>&1; then
    echo "stopping leftover DS4 helper $helper to reclaim locked RAM ..."
    pkill -x "$helper" || true
    for _ in $(seq 1 30); do
      pgrep -x "$helper" >/dev/null 2>&1 || break
      sleep 1
    done
    if pgrep -x "$helper" >/dev/null 2>&1; then
      echo "$helper did not exit; refusing to start RAM-pinned Hy4.1-Flash" >&2
      exit 1
    fi
  fi
done

# Drop page cache for all model shards (including Hy4 shards, matching tools/ds4/start-ds4-1m-fast.sh)
# BEFORE maya-hy4 allocates 2 MiB THP anonymous slabs so MemFree is ~235 GiB with zero compaction stalls or swap.
python3 - <<'PY'
import glob, os
patterns = [
    '/mnt/nvme/DeepSeek-V4.1-Flash-*/*.safetensors',
    '/mnt/nvme/*NemoChonk*/*.gguf',
    '/mnt/nvme/Hy4.1-flash-abliterated-GGUF/*.gguf',
    '/mnt/nvme/Hy4.1-flash-abliterated-GGUF/*/*.gguf',
]
paths = []
for pat in patterns:
    paths.extend(sorted(glob.glob(pat)))
step = 1 << 30
dropped = 0
for path in paths:
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            for off in range(0, size, step):
                os.posix_fadvise(fd, off, min(step, size - off), os.POSIX_FADV_DONTNEED)
            dropped += 1
        finally:
            os.close(fd)
    except OSError:
        pass
if dropped:
    print(f"dropped page cache for {dropped} model files")
PY

mem_avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
if [ "${mem_avail_kb:-0}" -lt "$MIN_AVAILABLE_KB" ]; then
  echo "not enough available RAM for RAM-pinned Hy4.1-Flash (have ${mem_avail_kb:-0} kB, need >= $MIN_AVAILABLE_KB kB)" >&2
  grep -E '^MemTotal|^MemFree|^MemAvailable|^Cached|^Mlocked|^SwapTotal|^SwapFree' /proc/meminfo >&2
  exit 1
fi

ulim=$(ulimit -l)
if [ "$ulim" != "unlimited" ] && [ "${ulim:-0}" -lt "$ULIM_MIN_KB" ]; then
  echo "warning: ulimit -l is $ulim kB (< $ULIM_MIN_KB kB); mlock may fail (raise memlock limit)" >&2
fi

echo "[hy4] Sampling defaults: temperature=0.9, top_p=1.0, top_k=off, min_p=off, reasoning_effort=high (tencent/Hy4.1-flash recommended)"
cd "$ROOT"
exec /usr/bin/numactl --interleave=0,1 /home/gopi/project-maya/.venv/bin/python \
  "$ROOT/serve/server.py" --engine maya --config "$CONFIG" --port 8080 --open
