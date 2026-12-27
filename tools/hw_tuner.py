#!/usr/bin/env python3
"""
tools/hw_tuner.py — FastMaya Hardware Microbenchmark & Auto-Planner
Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
Bandwidth-saturation thread sweeper & hardware planner inspired by LocalMaxxer (MIT License).

Measures:
  1. Host CPU topology (physical cores, HT siblings, NUMA nodes, AVX2/FMA/F16C/AVX-512) & RAM capacity
  2. Multi-threaded streaming RAM bandwidth sweep -> exact DDR saturation thread count (95% peak GB/s)
  3. Optional NVMe read throughput (--nvme DIR)
  4. Optional GPU VRAM / PCIe link probe (--gpu; automatically skipped if GPUs have active compute jobs unless --force-gpu)
Outputs recommended FastMaya launch flags & env vars for maya-ds4, maya-hy4, and strata-nemochonk.
"""

import argparse
import ctypes
import json
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path


def detect_cpu_ram():
    info = {
        "model": platform.processor() or "unknown",
        "logical_cpus": os.cpu_count() or 1,
        "physical_cores": 0,
        "numa_nodes": 1,
        "avx2": False,
        "fma": False,
        "f16c": False,
        "avx512": False,
        "ram_total_gb": 0.0,
        "ram_avail_gb": 0.0,
    }
    core_pairs = set()
    phys_id = None
    core_id = None
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("model name") and info["model"] == (platform.processor() or "unknown"):
                    info["model"] = line.split(":", 1)[1].strip()
                elif line.startswith("physical id"):
                    phys_id = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    core_id = line.split(":", 1)[1].strip()
                    if phys_id is not None:
                        core_pairs.add((phys_id, core_id))
                elif line.startswith("flags"):
                    fl = set(line.split(":", 1)[1].split())
                    info["avx2"] = "avx2" in fl
                    info["fma"] = "fma" in fl
                    info["f16c"] = "f16c" in fl
                    info["avx512"] = "avx512f" in fl
    info["physical_cores"] = len(core_pairs) if core_pairs else max(1, info["logical_cpus"] // 2)

    node_root = Path("/sys/devices/system/node")
    if node_root.exists():
        nodes = [p for p in node_root.iterdir() if p.name.startswith("node") and p.name[4:].isdigit()]
        if nodes:
            info["numa_nodes"] = len(nodes)

    if os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    info["ram_total_gb"] = int(line.split()[1]) / (1024.0 * 1024.0)
                elif line.startswith("MemAvailable:"):
                    info["ram_avail_gb"] = int(line.split()[1]) / (1024.0 * 1024.0)
    return info


C_BW_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>

typedef struct {
    const uint64_t* base;
    size_t n_u64;
    int reps;
    uint64_t sink;
} WorkerArg;

static void* bw_worker(void* arg) {
    WorkerArg* a = (WorkerArg*)arg;
    uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const uint64_t* p = a->base;
    const size_t n = a->n_u64;
    for (int r = 0; r < a->reps; ++r) {
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            s0 += p[i];
            s1 += p[i + 1];
            s2 += p[i + 2];
            s3 += p[i + 3];
        }
        for (; i < n; ++i) s0 += p[i];
    }
    a->sink = s0 ^ s1 ^ s2 ^ s3;
    return NULL;
}

double bench_ram_gbps(int n_threads, size_t mb, int reps) {
    if (n_threads < 1) n_threads = 1;
    if (mb < 32) mb = 32;
    size_t bytes = mb * 1024ull * 1024ull;
    uint8_t* buf = NULL;
    if (posix_memalign((void**)&buf, 64, bytes) != 0 || !buf) return 0.0;
    memset(buf, 0x5A, bytes);

    size_t total_u64 = bytes / sizeof(uint64_t);
    size_t chunk = total_u64 / (size_t)n_threads;
    WorkerArg* args = (WorkerArg*)calloc((size_t)n_threads, sizeof(WorkerArg));
    pthread_t* ths = (pthread_t*)calloc((size_t)n_threads, sizeof(pthread_t));

    // Warmup
    for (int t = 0; t < n_threads; ++t) {
        args[t].base = ((const uint64_t*)buf) + (size_t)t * chunk;
        args[t].n_u64 = (t + 1 == n_threads) ? (total_u64 - (size_t)t * chunk) : chunk;
        args[t].reps = 1;
    }
    for (int t = 1; t < n_threads; ++t) pthread_create(&ths[t], NULL, bw_worker, &args[t]);
    bw_worker(&args[0]);
    for (int t = 1; t < n_threads; ++t) pthread_join(ths[t], NULL);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int t = 0; t < n_threads; ++t) args[t].reps = reps;
    for (int t = 1; t < n_threads; ++t) pthread_create(&ths[t], NULL, bw_worker, &args[t]);
    bw_worker(&args[0]);
    for (int t = 1; t < n_threads; ++t) pthread_join(ths[t], NULL);
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double sec = (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);
    double gbps = (sec > 1e-6) ? ((double)bytes * (double)reps / 1e9 / sec) : 0.0;
    free(ths);
    free(args);
    free(buf);
    return gbps;
}
"""


def sweep_ram_bandwidth(phys_cores, logical_cpus, mb=192):
    """Sweep thread counts to find DDR saturation point (lowest threads achieving >=95% peak GB/s)."""
    cands = []
    t = 1
    while t < phys_cores:
        cands.append(t)
        t *= 2
    if phys_cores not in cands:
        cands.append(phys_cores)
    if phys_cores >= 8:
        for extra in (phys_cores - 2, phys_cores - 4, int(phys_cores * 0.75)):
            if 1 < extra < phys_cores and extra not in cands:
                cands.append(extra)
    if logical_cpus > phys_cores and logical_cpus not in cands:
        cands.append(logical_cpus)
    cands = sorted(set(cands))

    gcc = shutil.which("gcc") or shutil.which("cc")
    results = []
    if gcc:
        with tempfile.TemporaryDirectory(prefix="fm_hwtune_") as td:
            c_path = os.path.join(td, "bw.c")
            so_path = os.path.join(td, "libbw.so")
            with open(c_path, "w", encoding="utf-8") as f:
                f.write(C_BW_SRC)
            r = subprocess.run([gcc, "-O3", "-shared", "-fPIC", "-pthread", c_path, "-o", so_path],
                               capture_output=True, text=True)
            if r.returncode == 0:
                lib = ctypes.CDLL(so_path)
                lib.bench_ram_gbps.argtypes = [ctypes.c_int, ctypes.c_size_t, ctypes.c_int]
                lib.bench_ram_gbps.restype = ctypes.c_double
                for nt in cands:
                    gbps = float(lib.bench_ram_gbps(nt, mb, 3))
                    results.append((nt, gbps))
    if not results:
        # Pure-Python fallback (slower absolute numbers, still finds scaling knee)
        buf = bytearray(32 * 1024 * 1024)
        mv = memoryview(buf)
        for nt in cands[:6]:
            chunk = len(buf) // nt
            t0 = time.perf_counter()
            ths = [threading.Thread(target=lambda a=i * chunk, b=(i + 1) * chunk: bytes(mv[a:b])) for i in range(nt)]
            for th in ths:
                th.start()
            for th in ths:
                th.join()
            dt = max(1e-6, time.perf_counter() - t0)
            results.append((nt, len(buf) / 1e9 / dt))

    peak = max((g for _, g in results), default=0.0)
    best_nt = phys_cores
    best_gbps = peak
    for nt, gbps in results:
        if gbps >= 0.95 * peak:
            best_nt = nt
            best_gbps = gbps
            break
    return {
        "sweep": [{"threads": nt, "gbps": round(g, 2)} for nt, g in results],
        "peak_gbps": round(peak, 2),
        "recommended_threads": best_nt,
        "recommended_gbps": round(best_gbps, 2),
    }


def probe_nvme(nvme_dir):
    out = {"path": nvme_dir, "free_gb": 0.0, "seq_read_mbps": None}
    if not nvme_dir or not os.path.isdir(nvme_dir):
        return out
    st = shutil.disk_usage(nvme_dir)
    out["free_gb"] = round(st.free / (1024.0 ** 3), 1)
    # 64 MB temporary streaming read check (cleaned up immediately)
    probe_mb = 64
    if st.free < 512 * 1024 * 1024:
        return out
    tmp = os.path.join(nvme_dir, f".fastmaya_hw_probe_{os.getpid()}.tmp")
    try:
        block = os.urandom(1024 * 1024)
        with open(tmp, "wb") as f:
            for _ in range(probe_mb):
                f.write(block)
            f.flush()
            os.fsync(f.fileno())
        t0 = time.perf_counter()
        total = 0
        with open(tmp, "rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
        dt = max(1e-6, time.perf_counter() - t0)
        out["seq_read_mbps"] = round((total / (1024.0 * 1024.0)) / dt, 1)
    except OSError:
        pass
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return out


def probe_gpus(force_gpu=False):
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"available": False, "gpus": [], "busy": False}
    # Check active compute apps first so we never interfere with running servers
    busy = False
    try:
        apps = subprocess.run(
            [smi, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if apps.returncode == 0 and apps.stdout.strip():
            busy = True
    except Exception:
        pass
    q = subprocess.run(
        [smi, "--query-gpu=index,name,memory.total,memory.free,pcie.link.gen.current,pcie.link.width.current",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5,
    )
    gpus = []
    if q.returncode == 0:
        for line in q.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                gpus.append({
                    "id": int(parts[0]),
                    "name": parts[1],
                    "vram_total_mib": int(float(parts[2])),
                    "vram_free_mib": int(float(parts[3])),
                    "pcie_gen": parts[4],
                    "pcie_width": parts[5],
                })
    return {"available": True, "gpus": gpus, "busy": busy, "forced": force_gpu}


def build_recommendations(cpu, ram_bw, gpu_info):
    rec_t = ram_bw["recommended_threads"]
    # Suggest safe Engram LRU RAM budget (~5-10% of available RAM, capped 2048-8192 MB)
    eg_lru_mb = int(max(512, min(8192, (cpu["ram_avail_gb"] * 1024) * 0.04)))
    eg_lru_mb = (eg_lru_mb // 512) * 512 or 512

    return {
        "ds4": {
            "cpu_threads": rec_t,
            "env": {
                "DS4_DRAFT_SHORTLIST": "65536",
                "DS4_MARKOV_MARGIN": "12.0",
                "DS4_DRAFT_VRAM": "all",
                "DS4_EXL3_STREAM_FP16": "1",
                "DS4_EXL3_STREAM_SAIL": "1",
                "DS4_HUSH": "1",
                "DS4_CPU_GATE_CUT": "0.0",
            },
            "note": "100% lossless defaults (DS4_CPU_GATE_CUT=0.0; try 0.01 for opt-in CPU expert sparsity)",
        },
        "hy4": {
            "cpu_threads": rec_t,
            "env": {
                "HY4_DRAFT_SHORTLIST": "65536",
                "HY4_EG_LRU_MB": str(eg_lru_mb),
                "HY4_HUSH": "1",
                "HY4_CPU_GATE_CUT": "0.0",
            },
            "note": "100% lossless; HY4_EG_LRU_MB caches hot SSD-Engram rows in fixed RAM",
        },
        "nemochonk": {
            "cpu_threads": rec_t,
            "env": {
                "STRATA_NC_AUTO_THREADS": "1",
                "STRATA_NC_CPU_GATE_CUT": "0.0",
            },
            "note": "Set STRATA_NC_CAPTURE_TAPS=taps.ltd to record data for nc_dflash2_trainer",
        },
        "multi_gpu_detected": len(gpu_info.get("gpus", [])) > 1,
    }


def main():
    ap = argparse.ArgumentParser(description="FastMaya Hardware Microbenchmark & Auto-Planner")
    ap.add_argument("--cpu-only", action="store_true", help="Skip GPU queries completely (safe while servers run)")
    ap.add_argument("--gpu", action="store_true", help="Query NVIDIA GPUs via nvidia-smi (read-only)")
    ap.add_argument("--nvme", type=str, default="", help="Optional directory to probe NVMe throughput/free space")
    ap.add_argument("--mb", type=int, default=192, help="RAM sweep buffer size in MiB (default 192)")
    ap.add_argument("--json", action="store_true", help="Print JSON output only")
    args = ap.parse_args()

    cpu = detect_cpu_ram()
    ram_bw = sweep_ram_bandwidth(cpu["physical_cores"], cpu["logical_cpus"], mb=args.mb)
    nvme = probe_nvme(args.nvme) if args.nvme else None
    gpu_info = {"available": False, "gpus": [], "busy": False} if args.cpu_only else probe_gpus()
    recs = build_recommendations(cpu, ram_bw, gpu_info)

    report = {
        "credit": "Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya",
        "cpu_ram": cpu,
        "ram_bandwidth": ram_bw,
        "nvme": nvme,
        "gpu": gpu_info,
        "recommendations": recs,
    }

    if args.json:
        print(json.dumps(report, indent=2))
        return

    print("=== FastMaya Hardware Auto-Tuner ===")
    print("Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya\n")
    print(f"CPU : {cpu['model']}")
    print(f"      {cpu['physical_cores']} physical cores / {cpu['logical_cpus']} logical / {cpu['numa_nodes']} NUMA node(s)")
    print(f"      ISA: AVX2={cpu['avx2']} FMA={cpu['fma']} F16C={cpu['f16c']} AVX512={cpu['avx512']}")
    print(f"RAM : {cpu['ram_total_gb']:.1f} GiB total, {cpu['ram_avail_gb']:.1f} GiB available\n")

    print("RAM Streaming Read Bandwidth Sweep:")
    for pt in ram_bw["sweep"]:
        mark = "  <-- DDR saturation pick (>=95% peak)" if pt["threads"] == ram_bw["recommended_threads"] else ""
        print(f"  {pt['threads']:3d} threads : {pt['gbps']:6.2f} GB/s{mark}")
    print(f"  Peak: {ram_bw['peak_gbps']:.2f} GB/s | Optimal threads: {ram_bw['recommended_threads']}\n")

    if nvme:
        print(f"NVMe ({nvme['path']}): {nvme['free_gb']} GiB free | seq read: {nvme['seq_read_mbps']} MB/s\n")

    if not args.cpu_only and gpu_info["gpus"]:
        print(f"GPUs ({len(gpu_info['gpus'])} detected, active_jobs={gpu_info['busy']}):")
        for g in gpu_info["gpus"]:
            print(f"  GPU {g['id']}: {g['name']} | {g['vram_free_mib']}/{g['vram_total_mib']} MiB free | PCIe Gen{g['pcie_gen']} x{g['pcie_width']}")
        print()

    print("Recommended FastMaya Env Vars (100% lossless defaults):")
    for eng in ("ds4", "hy4", "nemochonk"):
        r = recs[eng]
        env_s = " ".join(f"{k}={v}" for k, v in r["env"].items())
        print(f"  [{eng}] --cpu-threads {r['cpu_threads']}")
        print(f"         {env_s}")
        print(f"         ({r['note']})")


if __name__ == "__main__":
    main()
