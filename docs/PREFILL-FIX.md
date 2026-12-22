# 1M prefill regression: cause and fix

## 2026-12-22 update: the persisted expert profile poisoned placement

The engine writes every run's learned routing counts back into the `--expert-profile` file.
After repeated runs, `data/expert-profile-1214-2.9bpw-workload.bin` had grown from the committed
19.2M-count workload seed to 79.5M counts.  That changed which experts occupy the static VRAM
slots and, measured with the same pinned experts and same ~25 GB Engram reads:

| profile | 150K diverse prefill (cold Engram cache) | tok/s |
| --- | --- | --- |
| committed workload seed (19.2M) | 157.4 s | 953 |
| mutated live profile (79.5M) | 256.6–308.8 s | 486–615 |

**Fix:** restore `data/expert-profile-1214-2.9bpw-workload.bin` to the committed seed and pass
`--profile-readonly` in the 1M configs so live runs cannot overwrite it.  Keep a seed copy before
any deliberate profile-refresh experiment.

Also fixed in `tools/ds4/start-ds4-1m-fast.sh`: a stale `pin_experts.log` containing `all locked`
from a previous launch could satisfy the wait before the new pin had locked the pages.  The log is
now truncated before launching the pin and the script waits until `Mlocked` is back above 150M kB.

Tested and rejected for prefill: `MAYA_DS4_EG_RANDOM=1` (295 s),
`DS4_ENGRAM_PREFETCH=1` with fixed chunk lookahead (serializes the tables) and deeper engine-side
Engram read-ahead (variable/slower on the fluctuating NVMe).  Leave them off.

### Engram scale-table pinning (GPU hiccups on cold 60K+ prompts)

On a cold Engram table every lookup reads two 4 KB pages: the 256-byte weight row plus the
8-byte FP8 scale row.  Keeping the two small scale tensors (**6.0 GB total**, from
`maya-ds4/tensors.txt`) resident removes half of the random SSD reads and stops GPU0/GPU2 (the
Engram layers 1 and 14) from stalling the other GPUs.

- `tools/ds4/pin_scales.c` / `pin_scales`: maps, touches and `mlock`s the two `.engram.embed.scale`
  ranges under `numactl --interleave=0,1`; stays alive like `pin_experts`.
- `tools/ds4/start-ds4-1m-fast.sh` starts/checks both pin daemons and waits for `Mlocked` ≥ 205M kB.

Measured 62,055-token cold prompt (stock engine, direct/ordered prefetch off):

| setup | wall | disk read | GPU stalls |
| --- | --- | --- | --- |
| experts only | 131.2 s | 13.78 GB | GPU0/GPU2 stall on Engram chunks |
| experts + scales pinned | **60.6 s (1,024 tok/s)** | **8.35 GB** | only first-chunk startup; all GPUs busy after |

Note: the NVMe here shows large run-to-run random-read variance (fio 4K QD64/QD256 from ~8k to
~65k IOPS); compare timings with the disk state in mind.

## Cause

The active 1M config (`maya-ds4-1214-1m.json`) was tuned for decode: expert weights are
**file-backed (mmap / page cache)** and `DS4_EXL3_STREAM=0`.  On a real prefill-agentic workspace
baseline (~450K tokens of diverse source files), both target expert pages and Engram rows compete
for the 247 GB of RAM:

- target expert files: **199 GB** (41 files)
- Engram table: **203 GB** (2 files); the row cache was only **1.5 GB (6.1M rows)**

Prefill is read-heavy: NVMe ~8k IOPS / 35 MB/s / 69–91% util / ~91 ms await, 64 blocked Engram
reader threads, 42–45% iowait.  Chunks stalled at 18–24 s per 8K tokens.  Repeated-text prompts
stayed fast (~1.6K tok/s), which is why it looked like "context length"; it is working-set I/O.
The historical 450K/537K runs at **1,115 / 1,188 tok/s** used the old RAM-pinned experts config
(`--mmap-experts off`, `DS4_EXL3_STREAM=2`), in which experts did not compete with Engram.

Retrying the old RAM-pin config alone did **not** fix the diverse prompt: the 203 GB Engram table
still cannot fit in RAM with the experts, and its 1.5 GB row cache thrashed (stuck at 8,298
tokens / ~30 s).  So both sources must be addressed:

1. pin the target expert files in RAM so Engram reads cannot evict them;
2. enlarge the Engram row cache to hold a prompt's working set (`DS4_ENGRAM_CACHE_MB=8192`,
   32.5M rows).

## Fix

- `maya-ds4-1214-1m.json` (and `-fast.json`): `DS4_ENGRAM_CACHE_MB=8192`.
- `tools/ds4/pin_experts.c` / `tools/ds4/pin_experts`: mlock the 41 target expert files
  (199 GB) under `numactl --interleave=0,1`; the pin process stays alive to keep the pages locked.
- `tools/ds4/start-ds4-1m-fast.sh`: starts the pin helper if needed (waits for `all locked`), then
  execs the fast 1M server with `numactl --interleave=0,1`.

## Result (2.9bpw 1M, pinned + 8 GB Engram cache)

- **Prefill 150K diverse snapshot: 145.4 s = 1,031 tok/s** (previously stalled; extrapolates near
  the 1,115–1,188 tok/s old baseline for a huge baseline).
- Decode greedy code/ocean samples: **18.41** and **18.84** mean tok/s (18.69/18.13 and
  20.13/17.55), matching the untuned baseline 18.7–18.9.
- Swap stayed at 1.0 GB (no growth); RAM: ~216 GB used, Mlocked ~208 GB.
- NUMA: node0 128.5 GB / node1 124.9 GB; used ~113.4 / 115.4 GB, Mlocked ~101.5 / 101.5 GB —
  balanced across both sockets, not filling one node first.

## Notes

- A cold page-cache start (after dropping caches / reboot) takes several minutes to read the
  199 GB of weights from NVMe; the launcher now warms them with 32 sequential streams
  (~4–5 min at ~800 MB/s), then pins (~25 s) and starts the engine (~15 s).  Once the pin helper
  has locked them, restarts are fast (~15–20 s).
- `drop_caches` alone does not remove the 208 GB of mlocked pages; for a true cold start kill
  `pin_experts` first (`pkill -x pin_experts`) and then drop caches.
- Start with `tools/ds4/start-ds4-1m-fast.sh`; the plain server command still works for decode but
  will not pin experts unless the pin helper is running.
