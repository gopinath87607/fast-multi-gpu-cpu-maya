#!/usr/bin/env python3
"""Controlled A/B benchmark harness for maya-ds4 (1M RAM-pinned config).
Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
"""
import argparse
import glob
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
import urllib.error

ROOT = "/home/gopi/strata-deepseek4"
BASE_CONFIG = os.path.join(ROOT, "configs/ds4/maya-ds4-1214-1m-rampin.json")
PACKDIR = "/mnt/nvme/DeepSeek-V4.1-Flash-1214-2.9bpw"
VENV_PY = "/home/gopi/project-maya/.venv/bin/python"
SERVER_PY = os.path.join(ROOT, "serve/server.py")


def drop_model_page_cache():
    paths = sorted(glob.glob(os.path.join(PACKDIR, "model-*-of-00041.safetensors")))
    paths += sorted(glob.glob(os.path.join(PACKDIR, "model-0004[78]-of-00048.safetensors")))
    step = 1 << 30
    for path in paths:
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            for off in range(0, size, step):
                os.posix_fadvise(fd, off, min(step, size - off), os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    print(f"[bench] dropped page cache for {len(paths)} model files", flush=True)


def make_code_prompt():
    # ~516 tokens deterministic systems programming prompt
    filler = (
        "Context: We are designing a lock-free multi-producer single-consumer (MPSC) ring buffer "
        "in modern C++20 for a low-latency GPU/CPU inference scheduler. The ring stores fixed-size "
        "64-byte cacheline-aligned command descriptors with monotonic 32-bit sequence numbers, "
        "acquire/release atomic ordering, and bounded wait-free push semantics. Producers run across "
        "two NUMA sockets while the consumer pins to core 0 and polls with exponential backoff.\n"
    )
    return (
        filler * 5
        + "Task: Write a complete, production-quality C++20 header implementing this MPSC ring buffer "
        "with explicit memory_order annotations, false-sharing prevention, wraparound-safe sequence "
        "arithmetic, and a concise correctness proof covering ABA and acquire-release visibility."
    )


def make_ocean_prompt():
    # ~384 tokens non-code prose prompt (forces recent-cache adaptation)
    para = (
        "Deep ocean thermohaline circulation transports heat, dissolved carbon, and nutrients across "
        "continental basins over millennial timescales. Cold saline water formed in the North Atlantic "
        "and Weddell Sea sinks into abyssal plains, interacts with submarine ridges through internal "
        "wave breaking, and gradually upwells across the Indo-Pacific gyres.\n"
    )
    return (
        para * 4
        + "Write a detailed, well-structured scientific essay explaining how mesoscale eddies, "
        "geothermal seafloor heating, and abyssal mixing sustain the global overturning circulation, "
        "and how paleoclimate sediment proxies reconstruct past slowdowns."
    )


def make_math_prompt():
    return (
        "Solve step by step and verify all edge cases: Let p be an odd prime and let S be the set of "
        "all monic polynomials f(x) in F_p[x] of degree 3 that have no roots in F_p. "
        "1) Compute |S| exactly in terms of p using two independent counting methods (inclusion-exclusion "
        "and Frobenius orbits in F_{p^3}). "
        "2) Find the exact sum of the x^2 coefficients over all f in S, and prove whether the sum of "
        "constant terms is always 0 mod p."
    )


def make_long_doc_prompt(target_words):
    block = (
        "Section {i}: In heterogeneous multi-GPU transformer inference systems, memory hierarchy "
        "scheduling spans high-bandwidth device VRAM, PCIe Gen3/Gen4 root complexes, dual-socket QPI "
        "interconnects, and NUMA-local DRAM channels. When routed Mixture-of-Experts layers exceed "
        "aggregate VRAM capacity, static frequency profiles capture globally hot experts while "
        "recency-filtered dynamic caches adapt to bursty domain shifts across code, mathematics, "
        "and natural language reasoning. Overlapping Copy Engine DMA transfers with active tensor "
        "core computation minimizes pipeline bubbles across cyclic layer partitions.\n"
    )
    parts = []
    i = 1
    words = 0
    while words < target_words:
        s = block.format(i=i)
        parts.append(s)
        words += len(s.split())
        i += 1
    parts.append("Summarize the primary hardware bottleneck described in the final section in one sentence.")
    return "".join(parts)


def http_get(url, timeout=5):
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", errors="replace")


def chat_request(port, prompt, max_tokens, temperature=0.0, timeout=600):
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode("utf-8"))
    dt = time.monotonic() - t0
    msg = body["choices"][0]["message"]
    content = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    usage = body.get("usage", {})
    return dt, usage, content[:300]


def parse_serve_lines(log_path, start_offset):
    with open(log_path, "r", errors="replace") as f:
        f.seek(start_offset)
        text = f.read()
        end_offset = f.tell()
    info = {"raw": text, "end_offset": end_offset}
    m = re.search(
        r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), "
        r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\); CPU lane ([\d.]+)% of the experts",
        text,
    )
    if m:
        info.update({
            "prompt_toks": int(m.group(1)),
            "reused_toks": int(m.group(2)),
            "read_toks": int(m.group(3)),
            "pp_ms": int(m.group(4)),
            "pp_tps": float(m.group(5)),
            "gen_toks": int(m.group(6)),
            "tg_ms": int(m.group(7)),
            "tg_tps": float(m.group(8)),
            "cpu_pct": float(m.group(9)),
        })
    mh = re.search(r"expert cache ([\d.]+)% hit", text)
    if mh:
        info["hit_pct"] = float(mh.group(1))
    md = re.search(r"drafts (\d+) of (\d+) kept \(DSpark (\d+) of (\d+)\)", text)
    if md:
        info["drafts_kept"] = int(md.group(1))
        info["drafts_tot"] = int(md.group(2))
        info["dspark_kept"] = int(md.group(3))
        info["dspark_tot"] = int(md.group(4))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--exe", default=None)
    ap.add_argument("--env", action="append", default=[], help="KEY=VAL overrides")
    ap.add_argument("--skip-prefill-10k", action="store_true")
    ap.add_argument("--quick", action="store_true", help="shorter gen lengths for quick probe")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, f"{args.tag}.log")
    cfg_path = os.path.join(args.out_dir, f"{args.tag}.json")
    res_path = os.path.join(args.out_dir, f"{args.tag}.result.json")

    with open(BASE_CONFIG) as f:
        cfg = json.load(f)
    if args.exe:
        cfg["exe"] = args.exe
    cfg["port"] = args.port
    cfg["log"] = log_path
    cfg["env"]["DS4_EXL3_STREAM_REPORT_S"] = "20"
    for item in args.env:
        k, v = item.split("=", 1)
        if v == "__UNSET__":
            cfg["env"].pop(k, None)
        else:
            cfg["env"][k] = v
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)

    drop_model_page_cache()

    if os.path.exists(log_path):
        os.remove(log_path)

    cmd = [
        "/usr/bin/numactl", "--interleave=0,1",
        VENV_PY, SERVER_PY,
        "--engine", "maya",
        "--config", cfg_path,
        "--port", str(args.port),
    ]
    print(f"[bench:{args.tag}] starting server on port {args.port} ...", flush=True)
    srv_out = open(os.path.join(args.out_dir, f"{args.tag}.server.out"), "w")
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=srv_out, stderr=subprocess.STDOUT)

    results = {"tag": args.tag, "env_overrides": args.env, "prompts": []}
    try:
        # Wait up to 700s for ready
        t_start = time.monotonic()
        ready = False
        while time.monotonic() - t_start < 700:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited early with rc={proc.returncode}")
            try:
                st, body = http_get(f"http://127.0.0.1:{args.port}/health", timeout=2)
                if st == 200:
                    j = json.loads(body)
                    if j.get("status") == "ok" or j.get("ok") is True or j.get("ready") is True:
                        if os.path.exists(log_path) and "ready:" in open(log_path, errors="replace").read():
                            ready = True
                            break
            except Exception:
                pass
            time.sleep(2)
        if not ready:
            raise RuntimeError("timed out waiting for server ready")
        load_wall = time.monotonic() - t_start
        print(f"[bench:{args.tag}] server ready in {load_wall:.1f}s", flush=True)
        results["load_wall_s"] = round(load_wall, 2)

        # Parse startup stats
        log_txt = open(log_path, errors="replace").read()
        for pat, key in [
            (r"CPU lane's experts pinned in ([\d.]+) s", "pin_s"),
            (r"loaded in ([\d.]+) s", "engine_load_s"),
            (r"CUDA0 DS4_PREFILL_CPU: a streamed expert .* at its ([\d.]+) GB/s", "dma_gbps_0"),
            (r"CUDA1 DS4_PREFILL_CPU: a streamed expert .* at its ([\d.]+) GB/s", "dma_gbps_1"),
            (r"CUDA2 DS4_PREFILL_CPU: a streamed expert .* at its ([\d.]+) GB/s", "dma_gbps_2"),
            (r"CUDA3 DS4_PREFILL_CPU: a streamed expert .* at its ([\d.]+) GB/s", "dma_gbps_3"),
        ]:
            m = re.search(pat, log_txt)
            if m:
                results[key] = float(m.group(1))
        log_off = len(log_txt.encode("utf-8", errors="ignore"))
        with open(log_path, "rb") as fb:
            fb.seek(0, os.SEEK_END)
            log_off = fb.tell()

        n_dec = 256 if args.quick else 512
        n_long = 512 if args.quick else 1024
        suite = [
            ("code_cold", make_code_prompt(), n_dec, 0.0),
            ("code_warm", make_code_prompt(), n_dec, 0.0),
            ("ocean", make_ocean_prompt(), n_dec, 0.0),
            ("math_long", make_math_prompt(), n_long, 0.0),
            ("prefill_2k", make_long_doc_prompt(1350), 16, 0.0),
        ]
        if not args.skip_prefill_10k:
            suite.append(("prefill_10k", make_long_doc_prompt(7200), 16, 0.0))

        for name, prompt, max_tok, temp in suite:
            print(f"[bench:{args.tag}] running {name} (max_tok={max_tok}) ...", flush=True)
            dt, usage, sample = chat_request(args.port, prompt, max_tok, temperature=temp)
            parsed = parse_serve_lines(log_path, log_off)
            log_off = parsed["end_offset"]
            entry = {
                "name": name,
                "wall_s": round(dt, 3),
                "usage": usage,
                "sample": sample,
            }
            for k in ("prompt_toks", "reused_toks", "read_toks", "pp_ms", "pp_tps",
                      "gen_toks", "tg_ms", "tg_tps", "cpu_pct", "hit_pct",
                      "drafts_kept", "drafts_tot", "dspark_kept", "dspark_tot"):
                if k in parsed:
                    entry[k] = parsed[k]
            results["prompts"].append(entry)
            print(
                f"  -> {name}: pp={entry.get('pp_tps','?')} tok/s ({entry.get('read_toks','?')} read), "
                f"tg={entry.get('tg_tps','?')} tok/s ({entry.get('gen_toks','?')} gen), "
                f"hit={entry.get('hit_pct','?')}%, cpu={entry.get('cpu_pct','?')}%",
                flush=True,
            )

        # Grab all exl3 stream and ahead lines from full log
        full_log = open(log_path, errors="replace").read()
        results["x3s_lines"] = [
            ln for ln in full_log.splitlines()
            if "exl3 stream" in ln or "ahead" in ln.lower() or "NUMA bind" in ln or "prefetch" in ln.lower()
        ]
        results["slot_lines"] = [
            ln for ln in full_log.splitlines()
            if "of 4224 in VRAM" in ln or "of 3072 in VRAM" in ln or "of 5376 in VRAM" in ln or "TIMEOUT" in ln
        ]
    finally:
        print(f"[bench:{args.tag}] stopping server ...", flush=True)
        try:
            proc.terminate()
            proc.wait(timeout=30)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        subprocess.run(["pkill", "-x", "maya-ds4"], check=False)
        for _ in range(30):
            if subprocess.run(["pgrep", "-x", "maya-ds4"], stdout=subprocess.DEVNULL).returncode != 0:
                break
            time.sleep(1)
        srv_out.close()
        with open(res_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[bench:{args.tag}] saved {res_path}", flush=True)


if __name__ == "__main__":
    main()
