#!/usr/bin/env python3
"""End-to-end 1M DS4 benchmark harness (decode + prefill sweep) against http://127.0.0.1:8080.
Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
"""
import glob
import json
import os
import re
import sys
import time
import urllib.request

URL = "http://127.0.0.1:8080/v1/chat/completions"
LOG_PATH = "/home/gopi/strata-deepseek4/logs/maya-ds4-1214-1m-rampin.log"


def call_chat(messages, max_tokens=128, temperature=0.0, top_p=1.0, reasoning_effort="none"):
    body = {
        "model": "deepseek-v4.1-flash",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "reasoning_effort": reasoning_effort,
        "stream": False,
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    return res, dt


def log_tail_since(pos):
    if not os.path.exists(LOG_PATH):
        return "", pos
    with open(LOG_PATH, "r", errors="replace") as f:
        f.seek(pos)
        txt = f.read()
        return txt, f.tell()


def build_repo_prompt(target_chars, seed_offset=0):
    files = sorted(glob.glob("/home/gopi/strata-deepseek4/src/ds4/*.hpp") +
                   glob.glob("/home/gopi/strata-deepseek4/src/kernels/cuda/*.cuh") +
                   glob.glob("/home/gopi/strata-deepseek4/docs/*.md"))
    buf = []
    total = 0
    idx = seed_offset
    while total < target_chars:
        fp = files[idx % len(files)]
        idx += 1
        with open(fp, "r", errors="replace") as f:
            chunk = f"\n// === FILE: {os.path.basename(fp)} (part {idx}) ===\n" + f.read()
        buf.append(chunk)
        total += len(chunk)
    s = "".join(buf)[:target_chars]
    return s + "\n\nIn one sentence, summarize what files are shown above."


def parse_serve_line(txt):
    m = re.search(
        r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\); CPU lane ([\d.]+)%",
        txt,
    )
    if not m:
        return None
    return {
        "prompt_tok": int(m.group(1)),
        "reused": int(m.group(2)),
        "read": int(m.group(3)),
        "pp_ms": int(m.group(4)),
        "pp_tps": float(m.group(5)),
        "gen_tok": int(m.group(6)),
        "tg_ms": int(m.group(7)),
        "tg_tps": float(m.group(8)),
        "cpu_pct": float(m.group(9)),
    }


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    log_pos = os.path.getsize(LOG_PATH) if os.path.exists(LOG_PATH) else 0

    if mode in ("all", "decode"):
        prompts = [
            ("code_512", "Write a clean, well-documented C++20 lock-free ring buffer (SPSC) class with RAII memory management, cache-line padding, power-of-two masking, and a small unit test."),
            ("ocean_512", "Write a vivid, detailed essay explaining deep-ocean hydrothermal vents, chemosynthetic ecosystems, mineral chimneys, and how abyssal organisms survive extreme pressure and temperature gradients."),
        ]
        print("=== SHORT DECODE BENCHMARK (512 tokens, temp=0, reasoning=none) ===")
        tgs = []
        for name, p in prompts:
            res, dt = call_chat([{"role": "user", "content": p}], max_tokens=512, temperature=0.0)
            txt, log_pos = log_tail_since(log_pos)
            info = parse_serve_line(txt)
            msg = res["choices"][0]["message"].get("content", "")
            preview = msg[:160].replace("\n", " ")
            if info:
                tgs.append(info["tg_tps"])
                print(f"[{name}] pp={info['read']} tok in {info['pp_ms']}ms ({info['pp_tps']:.1f} t/s) | "
                      f"tg={info['gen_tok']} tok in {info['tg_ms']}ms ({info['tg_tps']:.2f} t/s) | CPU={info['cpu_pct']:.1f}%")
            else:
                print(f"[{name}] wall={dt:.2f}s usage={res.get('usage')}")
            print(f"   preview: {preview!r}")
            for line in txt.splitlines():
                if "draft cost" in line or "expert cache" in line or "drafts " in line:
                    print("  ", line.strip())
        if tgs:
            print(f"==> Decode mean (code/ocean): {sum(tgs)/len(tgs):.2f} tok/s")

    if mode in ("all", "prefill"):
        print("\n=== PREFILL SWEEP (fresh repo code prompts, max_tokens=16) ===")
        # Approximate ~3.6 chars/token for code
        cases = [
            ("pp_516", 1750, 0),
            ("pp_1028", 3550, 5),
            ("pp_3k", 10600, 12),
            ("pp_10k_cold", 36000, 20),
        ]
        last_10k_prompt = None
        for name, nchars, off in cases:
            p = build_repo_prompt(nchars, off)
            if name == "pp_10k_cold":
                last_10k_prompt = p
            res, dt = call_chat([{"role": "user", "content": p}], max_tokens=16, temperature=0.0)
            txt, log_pos = log_tail_since(log_pos)
            info = parse_serve_line(txt)
            msg = res["choices"][0]["message"].get("content", "")[:120].replace("\n", " ")
            if info:
                print(f"[{name}] prompt={info['prompt_tok']} (read={info['read']}) in {info['pp_ms']/1000:.2f}s ({info['pp_tps']:.1f} t/s) | "
                      f"tg={info['gen_tok']} tok ({info['tg_tps']:.2f} t/s) | CPU={info['cpu_pct']:.1f}% | out={msg!r}")
            else:
                print(f"[{name}] wall={dt:.2f}s out={msg!r}")
        # Warm 10K check (prefix invalidated by prepending 1 unique token, Engram row cache warm)
        if last_10k_prompt:
            p_warm = "/* warm-check-10k */\n" + last_10k_prompt
            res, dt = call_chat([{"role": "user", "content": p_warm}], max_tokens=16, temperature=0.0)
            txt, log_pos = log_tail_since(log_pos)
            info = parse_serve_line(txt)
            if info:
                print(f"[pp_10k_warm] prompt={info['prompt_tok']} (read={info['read']}) in {info['pp_ms']/1000:.2f}s ({info['pp_tps']:.1f} t/s) | "
                      f"tg={info['gen_tok']} tok ({info['tg_tps']:.2f} t/s) | CPU={info['cpu_pct']:.1f}%")


if __name__ == "__main__":
    main()
