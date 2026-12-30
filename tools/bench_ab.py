#!/usr/bin/env python3
"""
RAM- & Swap-guarded A/B Production Benchmark Runner for FastMaya.
Tests NemoChonk-Nano-95B, Hy4.1-Flash SSD-Engram, and DeepSeek-V4.1-Flash RAM-pin
one at a time, evicting model page cache between runs and monitoring RAM/swap live.

Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
"""
import argparse
import glob
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = "/home/gopi/strata-deepseek4"

PRESETS = {
    "nano": [
        "/usr/bin/numactl", "--interleave=0,1",
        "/home/gopi/project-maya/.venv/bin/python",
        f"{ROOT}/serve/server.py",
        "--engine", "nemochonk",
        "--config", f"{ROOT}/configs/nemochonk/nemochonk-nano-1m.json",
        "--port", "8080",
    ],
    "hy4": [f"{ROOT}/tools/hy4/restart-hy4-1m-ssd-engram.sh"],
    "ds4": [f"{ROOT}/tools/ds4/restart-ds4-1m-clean.sh"],
    "ds4-q2kxl": [f"{ROOT}/tools/ds4/start-ds4-1214-q2kxl-1m-fast.sh"],
}


def read_meminfo():
    out = {}
    with open("/proc/meminfo") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                out[parts[0].rstrip(":")] = int(parts[1])
    return out


def mem_snapshot():
    m = read_meminfo()
    sw_tot = m.get("SwapTotal", 0) / 1024.0
    sw_free = m.get("SwapFree", 0) / 1024.0
    return {
        "total_gib": m.get("MemTotal", 0) / 1048576.0,
        "avail_gib": m.get("MemAvailable", 0) / 1048576.0,
        "free_gib": m.get("MemFree", 0) / 1048576.0,
        "cached_gib": m.get("Cached", 0) / 1048576.0,
        "mlocked_gib": m.get("Mlocked", 0) / 1048576.0,
        "swap_used_mib": sw_tot - sw_free,
        "swap_free_mib": sw_free,
        "swap_total_mib": sw_tot,
    }


def engine_proc_mem(names=("strata-nemochon", "maya-hy4", "maya-ds4")):
    rss_kb = lck_kb = swap_kb = 0
    for name in names:
        try:
            pids = subprocess.check_output(["pgrep", "-x", name[:15]], stderr=subprocess.DEVNULL, text=True).split()
        except subprocess.CalledProcessError:
            continue
        for pid in pids:
            try:
                with open(f"/proc/{pid}/status") as f:
                    for line in f:
                        if line.startswith("VmRSS:"):
                            rss_kb += int(line.split()[1])
                        elif line.startswith("VmLck:"):
                            lck_kb += int(line.split()[1])
                        elif line.startswith("VmSwap:"):
                            swap_kb += int(line.split()[1])
            except OSError:
                pass
    return {
        "rss_gib": rss_kb / 1048576.0,
        "lck_gib": lck_kb / 1048576.0,
        "swap_mib": swap_kb / 1024.0,
    }


def stop_all_servers(keep_pin_scales=False):
    procs = ["maya-ds4", "maya-hy4", "strata-nemochon", "pin_experts"]
    if not keep_pin_scales:
        procs.append("pin_scales")
    subprocess.run(["pkill", "-f", f"{ROOT}/serve/server.py"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for p in procs:
        subprocess.run(["pkill", "-x", p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(30):
        alive = any(
            subprocess.run(["pgrep", "-x", p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
            for p in procs
        )
        if subprocess.run(["pgrep", "-f", f"{ROOT}/serve/server.py"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            alive = True
        if not alive:
            break
        time.sleep(1)
    for p in procs:
        subprocess.run(["pkill", "-9", "-x", p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["pkill", "-9", "-f", f"{ROOT}/serve/server.py"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)


def drop_model_caches():
    patterns = [
        "/mnt/nvme/DeepSeek-V4.1-Flash-*/*.safetensors",
        "/mnt/nvme/DeepSeek-V4.1-Flash-*/*.gguf",
        "/mnt/nvme/DeepSeek-V4.1-Flash-*/*/*.bin",
        "/mnt/nvme/DeepSeek-V4.1-Flash-*/*.bin",
        "/mnt/nvme/Hy4.1-flash-abliterated-GGUF/*.gguf",
        "/mnt/nvme/Hy4.1-flash-abliterated-GGUF/*/*.gguf",
        "/mnt/nvme/Hy4.1-flash-abliterated-GGUF/*/*.bin",
        "/mnt/nvme/NemoChonk-*/*.safetensors",
        "/mnt/nvme/NemoChonk-*/*.gguf",
        "/mnt/nvme/*NemoChonk*/*.safetensors",
        "/mnt/nvme/*NemoChonk*/*.gguf",
    ]
    seen = set()
    dropped = 0
    dropped_bytes = 0
    step = 1 << 30
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            if path in seen or not os.path.isfile(path):
                continue
            seen.add(path)
            try:
                fd = os.open(path, os.O_RDONLY)
                try:
                    sz = os.fstat(fd).st_size
                    for off in range(0, sz, step):
                        os.posix_fadvise(fd, off, min(step, sz - off), os.POSIX_FADV_DONTNEED)
                    dropped += 1
                    dropped_bytes += sz
                finally:
                    os.close(fd)
            except OSError:
                pass
    os.sync()
    time.sleep(1.0)
    return dropped, dropped_bytes / (1024**3)


def make_4k_prompt():
    blocks = []
    topics = [
        ("scheduler", "queue_depth", "numa_node", "pcie_lane", "ring_stride"),
        ("allocator", "slab_pages", "thp_align", "arena_tail", "pin_guard"),
        ("kv_cache", "latent_dim", "page_table", "evict_mark", "chunk_span"),
        ("router_moe", "top_k_mask", "gate_scale", "expert_slot", "load_bal"),
        ("engram_io", "uring_sqe", "hash_seed", "ngram_width", "row_offset"),
        ("drafter_df", "shortlist", "accept_len", "conf_floor", "verify_win"),
        ("cuda_graph", "pdl_split", "stream_evt", "l2_persist", "warp_tile"),
        ("tokenizer", "byte_merge", "vocab_size", "chat_delim", "tool_call"),
    ]
    for i in range(64):
        mod, f1, f2, f3, f4 = topics[i % len(topics)]
        blocks.append(
            f"// Module {i:02d}: {mod}_{i} subsystem telemetry specification\n"
            f"struct {mod}_state_{i} {{\n"
            f"    uint64_t {f1}_{i} = {1024 + i * 37};\n"
            f"    uint32_t {f2}_{i} = {(i * 13 + 7) % 512};\n"
            f"    float {f3}_{i} = {(0.125 * (i + 1)):.4f}f;\n"
            f"    int32_t {f4}_{i} = {-(i * 5 + 11)};\n"
            f"}};\n"
            f"/* In revision {i + 1}, worker thread {i % 28} on socket {i % 2} validates\n"
            f"   bounds for {f1}_{i} against threshold {(i * 97 + 41) % 4096} before\n"
            f"   committing descriptor {mod}_{i}_tx to PCIe bus {i % 4}. */\n"
        )
    text = "\n".join(blocks)
    text += (
        "\nQuestion: Based on the struct definitions above, list the exact `queue_depth_0`, "
        "`slab_pages_1`, `latent_dim_2`, and `top_k_mask_3` initial values, and write a concise "
        "C++ helper function that validates all four fields in under 15 lines."
    )
    return text


PROMPTS = [
    ("warmup", "Reply with just the word READY.", 16),
    (
        "code_256",
        "Write a clean, self-contained C++20 lock-free single-producer single-consumer (SPSC) ring buffer template class with power-of-two capacity, cache-line alignment, try_push, and try_pop. Briefly explain memory ordering choices.",
        256,
    ),
    (
        "reason_256",
        "A heterogeneous 4-GPU server has two GPUs at 10.5 GB/s PCIe H2D and two GPUs at 6.6 GB/s PCIe H2D. An MoE layer must stream 24 experts of 4.5 MB each within a 4.0 ms budget. Derive the optimal integer split of experts across the 4 GPUs to minimize makespan and compute the resulting makespan in milliseconds.",
        256,
    ),
    ("prefill4k_128", make_4k_prompt(), 128),
]


def query_stream(port, model_name, prompt, max_tokens, timeout=600):
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    chunks_with_text = 0
    out_text = []
    usage = None
    timings = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks_with_text += 1
                    out_text.append(txt)
    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    ttft = t_first - t0
    gen_dt = max(1e-6, t_end - t_first)
    total_dt = max(1e-6, t_end - t0)
    p_tok = (usage or {}).get("prompt_tokens", 0)
    c_tok = (usage or {}).get("completion_tokens", 0) or chunks_with_text
    dec_tps = ((c_tok - 1) / gen_dt) if c_tok > 1 else (c_tok / total_dt)
    pf_tps = (p_tok / ttft) if (p_tok > 0 and ttft > 0) else 0.0
    full_txt = "".join(out_text)
    h = hashlib.sha256(full_txt.encode("utf-8")).hexdigest()[:12]
    return {
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "ttft_ms": ttft * 1000.0,
        "gen_s": gen_dt,
        "total_s": total_dt,
        "prefill_tps": pf_tps,
        "decode_tps": dec_tps,
        "timings": timings,
        "sha12": h,
        "preview": full_txt[:90].replace("\n", "\\n"),
    }


def wait_ready(port, proc, watchdog_abort, timeout=480):
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if watchdog_abort.is_set():
            raise RuntimeError("Aborted by RAM/swap watchdog during startup!")
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode("utf-8"))
                    models = [m.get("id") for m in data.get("data", [])]
                    return time.perf_counter() - t0, (models[0] if models else "default")
        except Exception:
            pass
        time.sleep(1.5)
    raise TimeoutError(f"Server did not become ready within {timeout}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--keep-pin-scales", action="store_true")
    ap.add_argument("--nano-kv-fp8", action="store_true", help="Override --kv-fp8 1 on nano preset for apples-to-apples KV A/B")
    ap.add_argument("--ds4-mbind0", action="store_true", help="Override DS4_MBIND_BIND=0 in DS4 RAM-pin config (MPOL_PREFERRED, 0 swap on dual-socket)")
    ap.add_argument("--cpu-threads", type=int, default=0, help="Optional --cpu-threads override for ds4 / ds4-q2kxl presets")
    ap.add_argument("--remote-part", default="", help="Optional --remote-part HOST:PORT (adds --threads on) for ds4 / ds4-q2kxl")
    ap.add_argument("--long", action="store_true", help="Also run 16K chunked prefill + post-prefill warm decode test")
    ap.add_argument("--min-avail-gib", type=float, default=10.0)
    ap.add_argument("--max-swap-delta-mib", type=float, default=384.0)
    args = ap.parse_args()

    out_dir = f"{ROOT}/logs/bench_ab"
    os.makedirs(out_dir, exist_ok=True)
    log_path = f"{out_dir}/{args.label}.log"
    json_path = f"{out_dir}/{args.label}.json"

    print(f"\n================ {args.label} ({args.preset}) ================", flush=True)
    stop_all_servers(keep_pin_scales=args.keep_pin_scales)
    n_drop, gb_drop = drop_model_caches()
    m0 = mem_snapshot()
    print(
        f"[PRE-CLEAN] dropped {n_drop} files ({gb_drop:.1f} GiB) | "
        f"MemAvail={m0['avail_gib']:.1f} GiB Free={m0['free_gib']:.1f} GiB "
        f"Cached={m0['cached_gib']:.1f} GiB Mlocked={m0['mlocked_gib']:.1f} GiB | "
        f"SwapUsed={m0['swap_used_mib']:.0f}/{m0['swap_total_mib']:.0f} MiB",
        flush=True,
    )

    env = dict(os.environ)
    env["BROWSER"] = "true"
    env["MAYA_SERVER_LOG"] = "0"
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    cmd = list(PRESETS[args.preset])
    if args.preset == "nano" and args.nano_kv_fp8:
        cfg = json.load(open(f"{ROOT}/configs/nemochonk/nemochonk-nano-1m.json"))
        cfg_args = list(cfg["args"])
        for i, a in enumerate(cfg_args):
            if a == "--kv-fp8" and i + 1 < len(cfg_args):
                cfg_args[i + 1] = "1"
        cfg["args"] = cfg_args
        fp8_cfg = f"{out_dir}/nano_fp8_only.json"
        with open(fp8_cfg, "w") as cf:
            json.dump(cfg, cf, indent=2)
        cmd = [fp8_cfg if x.endswith("nemochonk-nano-1m.json") else x for x in cmd]
    if args.preset == "ds4" and args.ds4_mbind0:
        cfg = json.load(open(f"{ROOT}/configs/ds4/maya-ds4-1214-1m-rampin.json"))
        cfg.setdefault("env", {})["DS4_MBIND_BIND"] = "0"
        cfg["log"] = f"{out_dir}/{args.label}_engine.log"
        if args.cpu_threads > 0:
            cfg_args = list(cfg["args"])
            for i, a in enumerate(cfg_args):
                if a == "--cpu-threads" and i + 1 < len(cfg_args):
                    cfg_args[i + 1] = str(args.cpu_threads)
            cfg["args"] = cfg_args
        if args.remote_part:
            cfg["args"] = list(cfg["args"]) + ["--remote-part", args.remote_part]
        for kv in args.env:
            k, v = kv.split("=", 1)
            cfg["env"][k] = v
        ds4_cfg = f"{out_dir}/ds4_mbind0_{args.label}.json"
        with open(ds4_cfg, "w") as cf:
            json.dump(cfg, cf, indent=2)
        cmd = [
            "/usr/bin/numactl", "--interleave=0,1",
            "/home/gopi/project-maya/.venv/bin/python",
            f"{ROOT}/serve/server.py",
            "--engine", "maya",
            "--config", ds4_cfg,
            "--port", str(args.port),
            "--open",
        ]
    elif args.preset == "ds4-q2kxl":
        # Ensure reused FP8 Engram scale tables are pinned once and stay pinned when --keep-pin-scales is passed.
        pin_bin = f"{ROOT}/tools/ds4/pin_scales"
        if not os.path.isfile(pin_bin):
            subprocess.run(["gcc", "-O2", "-o", pin_bin, f"{ROOT}/tools/ds4/pin_scales.c"], check=True)
        if subprocess.run(["pgrep", "-x", "pin_scales"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0:
            pin_log = f"{ROOT}/logs/pin_scales_q2kxl.log"
            with open(pin_log, "wb") as plf:
                subprocess.Popen(
                    ["/usr/bin/numactl", "--interleave=0,1", pin_bin, "/mnt/nvme/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL"],
                    stdout=plf, stderr=subprocess.STDOUT, start_new_session=True,
                )
            for _ in range(180):
                time.sleep(1.0)
                if os.path.isfile(pin_log) and "pin_scales: done" in open(pin_log, errors="replace").read():
                    break
        cfg = json.load(open(f"{ROOT}/configs/ds4/maya-ds4-1214-ud-q2-k-xl-1m-rampin.json"))
        cfg.setdefault("env", {})
        cfg["log"] = f"{out_dir}/{args.label}_engine.log"
        if args.cpu_threads > 0:
            cfg_args = list(cfg["args"])
            for i, a in enumerate(cfg_args):
                if a == "--cpu-threads" and i + 1 < len(cfg_args):
                    cfg_args[i + 1] = str(args.cpu_threads)
            cfg["args"] = cfg_args
        if args.remote_part:
            cfg["args"] = list(cfg["args"]) + ["--remote-part", args.remote_part]
        for kv in args.env:
            k, v = kv.split("=", 1)
            if v == "__DEL__":
                cfg["env"].pop(k, None)
            else:
                cfg["env"][k] = v
        q2_cfg = f"{out_dir}/ds4_q2kxl_{args.label}.json"
        with open(q2_cfg, "w") as cf:
            json.dump(cfg, cf, indent=2)
        cmd = [
            "/usr/bin/numactl", "--interleave=0,1",
            "/home/gopi/project-maya/.venv/bin/python",
            f"{ROOT}/serve/server.py",
            "--engine", "maya",
            "--config", q2_cfg,
            "--port", str(args.port),
            "--open",
        ]

    log_f = open(log_path, "wb")
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    stop_wd = threading.Event()
    wd_abort = threading.Event()
    wd_stats = {
        "min_avail_gib": m0["avail_gib"],
        "max_swap_delta_mib": 0.0,
        "peak_rss_gib": 0.0,
        "peak_lck_gib": 0.0,
        "peak_vmswap_mib": 0.0,
        "abort_reason": None,
    }

    def watchdog():
        init_swap = m0["swap_used_mib"]
        last_print = 0.0
        while not stop_wd.is_set():
            ms = mem_snapshot()
            pm = engine_proc_mem()
            sw_delta = ms["swap_used_mib"] - init_swap
            wd_stats["min_avail_gib"] = min(wd_stats["min_avail_gib"], ms["avail_gib"])
            wd_stats["max_swap_delta_mib"] = max(wd_stats["max_swap_delta_mib"], sw_delta)
            wd_stats["peak_rss_gib"] = max(wd_stats["peak_rss_gib"], pm["rss_gib"])
            wd_stats["peak_lck_gib"] = max(wd_stats["peak_lck_gib"], pm["lck_gib"])
            wd_stats["peak_vmswap_mib"] = max(wd_stats["peak_vmswap_mib"], pm["swap_mib"])
            now = time.time()
            if now - last_print >= 20.0:
                print(
                    f"  [MEM] Avail={ms['avail_gib']:.1f}G Cached={ms['cached_gib']:.1f}G "
                    f"SwapUsed={ms['swap_used_mib']:.0f}M (d={sw_delta:+.0f}M) | "
                    f"Eng RSS={pm['rss_gib']:.1f}G Lck={pm['lck_gib']:.1f}G VmSwap={pm['swap_mib']:.0f}M",
                    flush=True,
                )
                last_print = now
            if ms["avail_gib"] < args.min_avail_gib:
                wd_stats["abort_reason"] = f"MemAvail dropped to {ms['avail_gib']:.2f} GiB (< {args.min_avail_gib} GiB)"
            elif sw_delta > args.max_swap_delta_mib:
                wd_stats["abort_reason"] = f"Swap increased by +{sw_delta:.0f} MiB (> {args.max_swap_delta_mib} MiB)"
            elif pm["swap_mib"] > 128.0:
                wd_stats["abort_reason"] = f"Engine VmSwap reached {pm['swap_mib']:.0f} MiB (> 128 MiB)"
            if wd_stats["abort_reason"]:
                print(f"[WATCHDOG ABORT] {wd_stats['abort_reason']} — killing process group!", flush=True)
                wd_abort.set()
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    time.sleep(2)
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    pass
                break
            time.sleep(1.5)

    wd_t = threading.Thread(target=watchdog, daemon=True)
    wd_t.start()

    results = {"label": args.label, "preset": args.preset, "env": args.env, "tests": {}, "mem_pre": m0}
    try:
        load_s, model_id = wait_ready(args.port, proc, wd_abort)
        results["load_s"] = load_s
        results["model_id"] = model_id
        m_ready = mem_snapshot()
        pm_ready = engine_proc_mem()
        print(
            f"[READY in {load_s:.1f}s] model={model_id} | Avail={m_ready['avail_gib']:.1f}G "
            f"SwapUsed={m_ready['swap_used_mib']:.0f}M | Eng RSS={pm_ready['rss_gib']:.1f}G "
            f"Lck={pm_ready['lck_gib']:.1f}G VmSwap={pm_ready['swap_mib']:.0f}M",
            flush=True,
        )
        run_prompts = list(PROMPTS)
        run_prompts.append((
            "warm_code_256",
            "Implement a thread-safe Python 3.11 LRU cache with per-entry TTL expiration using collections.OrderedDict and threading.RLock, supporting get, put, invalidate, and hit/miss stats. Include a concise complexity summary.",
            256,
        ))
        if args.long:
            long_p = make_4k_prompt()
            # Build a deterministic ~16K token prompt by repeating distinct numbered sections
            blocks16 = []
            for rep in range(4):
                blocks16.append(f"// ===== SECTION {rep + 1} (bank offset {rep * 64}) =====\n" + long_p.rsplit("\nQuestion:", 1)[0])
            blocks16.append(
                "\nQuestion: In Section 1 (bank offset 0), what are the exact initial values of `queue_depth_0` "
                "and `slab_pages_1`? Reply in 2 concise sentences."
            )
            run_prompts.append(("prefill16k_64", "\n".join(blocks16), 64))
        for name, prompt, max_tok in run_prompts:
            if wd_abort.is_set():
                raise RuntimeError("Watchdog aborted mid-benchmark")
            res = query_stream(args.port, model_id, prompt, max_tok)
            results["tests"][name] = res
            print(
                f"  [{name:13s}] p={res['prompt_tokens']:4d} c={res['completion_tokens']:3d} | "
                f"TTFT={res['ttft_ms']:7.1f}ms ({res['prefill_tps']:6.1f} pf tok/s) | "
                f"DEC={res['decode_tps']:6.2f} tok/s ({res['gen_s']:.2f}s) | sha={res['sha12']}",
                flush=True,
            )
    finally:
        stop_wd.set()
        wd_t.join(timeout=3.0)
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except OSError:
            pass
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                pass
        log_f.close()
        stop_all_servers(keep_pin_scales=args.keep_pin_scales)
        drop_model_caches()
        m_end = mem_snapshot()
        results["wd"] = wd_stats
        results["mem_post"] = m_end
        print(
            f"[POST-CLEAN] Avail={m_end['avail_gib']:.1f}G SwapUsed={m_end['swap_used_mib']:.0f}M | "
            f"PeakEng RSS={wd_stats['peak_rss_gib']:.1f}G Lck={wd_stats['peak_lck_gib']:.1f}G "
            f"VmSwap={wd_stats['peak_vmswap_mib']:.0f}M MinAvail={wd_stats['min_avail_gib']:.1f}G",
            flush=True,
        )
        with open(json_path, "w") as jf:
            json.dump(results, jf, indent=2)
        if wd_stats["abort_reason"]:
            sys.exit(2)


if __name__ == "__main__":
    main()
