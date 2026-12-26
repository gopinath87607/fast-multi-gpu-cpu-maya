#!/bin/bash
# Convenience launcher: 1M Hy4.1-Flash Mix-256G with all 20,992 experts 100% RAM-pinned
# (~164.6 GiB VmLck) and the 47.52 GB Engram table kept on NVMe SSD (0s Engram load,
# MADV_RANDOM + MADV_WILLNEED parallel NVMe reads, ~75 GiB RAM free).
# Pass --evict for strict zero-cache SSD Engram (HY4_ENGRAM_EVICT=1), or --cold to drop caches.
#
# Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
exec /home/gopi/strata-deepseek4/tools/hy4/restart-hy4-1m-clean.sh --engram-ssd "$@"
