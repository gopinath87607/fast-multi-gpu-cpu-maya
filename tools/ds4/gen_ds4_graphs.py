#!/usr/bin/env python3
"""Generate GitHub-native SVG benchmark charts for DeepSeek-V4.1-Flash (maya-ds4).

Charts produced:
  1. docs/ds4-quant-overview.svg      — Quant sizes, decode speeds, and winning flag recipes
  2. docs/ds4-prefill-short-long.svg  — Short (78..3K) & medium/long (8K..450K) prefill curves + flag impact
  3. docs/ds4-q2kxl-evolution.svg     — UD-Q2_K_XL M0->M18->5-GPU RPC v2 lossless journey & round latency (T=1..6)
  4. docs/ds4-5gpu-rpc-benchmarks.svg — 5-GPU 1 Gbps Ethernet RPC (Linux 4x GPU + Win RTX 3080) & Protocol v2

Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
"""
from __future__ import annotations

import html
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DOCS = os.path.join(ROOT, "docs")

CREDIT = (
    "Benchmarks & optimization by Gopi (@gopinath87607) — "
    "https://github.com/gopinath87607/fast-multi-gpu-cpu-maya"
)
RIG_SUB = (
    "Rig: 2× RTX 3060 12 GB (sm_86) + 2× RTX 5060 8 GB (sm_120) [40 GiB VRAM] · "
    "2× Xeon E5-2680 v4 (28c AVX-2+F16C) · 247 GiB DDR4 · 1M ctx · VmSwap = 0 MiB"
)

# Color palette (high contrast on both dark & light GitHub pages)
BG = "#0f172a"
CARD = "#111827"
SUBCARD = "#0b1220"
BORDER = "#334155"
GRID = "#1e293b"
TXT = "#e2e8f0"
MUTED = "#94a3b8"
DIM = "#64748b"

C_CYAN = "#38bdf8"    # EXL3 1.60bpw
C_EMERALD = "#34d399" # UD-Q2_K_XL Phase 3 (flagship)
C_AMBER = "#fbbf24"   # EXL3 2.9bpw
C_VIOLET = "#a78bfa"  # UD-IQ3_XXS
C_PINK = "#f472b6"    # Peak / Phase 3 highlight
C_SLATE = "#64748b"   # Baseline / M0
C_TEAL = "#2dd4bf"    # Phase 2 / M10


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def svg_header(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="100%" height="100%" fill="{BG}" rx="12"/>',
        "<style>",
        f"  text {{ font-family: 'DejaVu Sans', 'Segoe UI', Arial, sans-serif; fill: {TXT}; }}",
        "  .title { font-size: 20px; font-weight: 700; }",
        f"  .sub {{ font-size: 11.5px; fill: {MUTED}; }}",
        "  .h2 { font-size: 14.5px; font-weight: 700; }",
        f"  .h3 {{ font-size: 12px; font-weight: 700; fill: {TXT}; }}",
        f"  .lbl {{ font-size: 11px; fill: {MUTED}; }}",
        f"  .axis {{ font-size: 10.5px; fill: {DIM}; }}",
        "  .val { font-size: 11px; font-weight: 700; }",
        "  .valsm { font-size: 10px; font-weight: 700; }",
        f"  .mono {{ font-family: 'DejaVu Sans Mono', Consolas, monospace; font-size: 9.6px; fill: {TXT}; }}",
        f"  .credit {{ font-size: 11px; font-weight: 600; fill: {TXT}; }}",
        "</style>",
        f'<text x="28" y="34" class="title">{esc(title)}</text>',
        f'<text x="28" y="54" class="sub">{esc(subtitle)}</text>',
        f'<text x="28" y="70" class="axis">{esc(RIG_SUB)}</text>',
    ]


def svg_footer(w: int, h: int, note: str) -> list[str]:
    return [
        f'<line x1="28" y1="{h - 48}" x2="{w - 28}" y2="{h - 48}" stroke="{GRID}" stroke-width="1"/>',
        f'<text x="28" y="{h - 30}" class="axis">{esc(note)}</text>',
        f'<text x="28" y="{h - 13}" class="credit">{esc(CREDIT)}</text>',
        "</svg>",
    ]


# ---------------------------------------------------------------------------
# Chart 1: DeepSeek-V4.1-Flash Quants — Size vs Speed + Winning Flag Recipes
# ---------------------------------------------------------------------------
def build_quant_overview() -> str:
    W, H = 1280, 908
    out = svg_header(
        W, H,
        "DeepSeek-V4.1-Flash (maya-ds4) — Quant Size, Speed & Winning Flags",
        "Every benchmarked quant on the same 4-GPU + dual-socket CPU rig (100% lossless RAM-pinned execution, DSpark speculative decoding)",
    )

    # ---- Panel A (Top-Left): Model Size Footprint ----
    px, py, pw, ph = 28, 86, 598, 384
    out.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{CARD}" stroke="{BORDER}"/>')
    out.append(f'<text x="{px + 18}" y="{py + 28}" class="h2">Model Weight Size &amp; Avg Expert Size (Disk / RAM)</text>')
    out.append(f'<text x="{px + 18}" y="{py + 46}" class="lbl">Trunk weights; shared 211 GB FP8 Engram streams lazily (20 GiB cache + 6 GB mlocked scales)</text>')

    size_items = [
        ("EXL3 1.60bpw", 110, "110 GB", "6.81 MB/exp · ~110 GB RAM", C_CYAN),
        ("GGUF UD-Q2_K_XL", 186, "186 GB", "11.6–14.1 MB/exp · 195 GiB peak RSS", C_EMERALD),
        ("EXL3 2.9bpw", 199, "199 GB", "12.87 MB/exp · 195.5 GiB peak RSS", C_AMBER),
        ("GGUF UD-IQ3_XXS", 235, "~235 GB", "216.5 GB CPU-lane RAM + VRAM", C_VIOLET),
    ]
    bar_x0 = px + 148
    bar_max_w = 345
    max_gb = 260.0

    # Vertical grid lines
    for gb in (0, 50, 100, 150, 200, 250):
        gx = bar_x0 + (gb / max_gb) * bar_max_w
        out.append(f'<line x1="{gx:.1f}" y1="{py + 64}" x2="{gx:.1f}" y2="{py + 288}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{gx:.1f}" y="{py + 305}" class="axis" text-anchor="middle">{gb} GB</text>')

    for idx, (name, gb, gb_lbl, sub_lbl, col) in enumerate(size_items):
        ry = py + 82 + idx * 54
        bw = (gb / max_gb) * bar_max_w
        out.append(f'<text x="{px + 138}" y="{ry + 16}" class="h3" text-anchor="end">{esc(name)}</text>')
        out.append(f'<rect x="{bar_x0}" y="{ry}" width="{bw:.1f}" height="24" rx="4" fill="{col}" fill-opacity="0.88"/>')
        out.append(f'<text x="{bar_x0 + bw + 8:.1f}" y="{ry + 16}" class="val" fill="{col}">{esc(gb_lbl)}</text>')
        out.append(f'<text x="{bar_x0}" y="{ry + 39}" class="axis">{esc(sub_lbl)}</text>')

    # Note box inside Panel A
    out.append(f'<rect x="{px + 18}" y="{py + 318}" width="{pw - 36}" height="38" rx="6" fill="{SUBCARD}" stroke="{GRID}"/>')
    out.append(
        f'<text x="{px + 30}" y="{py + 335}" class="lbl">'
        f'<tspan fill="{C_EMERALD}" font-weight="700">UD-Q2_K_XL</tspan> is 13 GB smaller than EXL3 2.9bpw, reuses 0-copy shared FP8 Engram + BF16 ViT,</text>'
    )
    out.append(
        f'<text x="{px + 30}" y="{py + 349}" class="lbl">'
        f'and holds 1,827–1,856 VRAM slots across 4 GPUs with 300–400 MiB free VRAM &amp; 0 MiB swap.</text>'
    )

    # ---- Panel B (Top-Right): Decode Speed by Quant ----
    qx, qy, qw, qh = 644, 86, 608, 384
    out.append(f'<rect x="{qx}" y="{qy}" width="{qw}" height="{qh}" rx="10" fill="{CARD}" stroke="{BORDER}"/>')
    out.append(f'<text x="{qx + 18}" y="{qy + 28}" class="h2">Verified Decode Throughput by Quant (tok/s, higher is better)</text>')
    out.append(f'<text x="{qx + 18}" y="{qy + 46}" class="lbl">Greedy / standard single-user decode with DSpark speculative verification (100% lossless)</text>')

    # Legend
    leg_items = [
        ("Short / Code Decode", C_CYAN),
        ("Reasoning / Peak Decode", C_EMERALD),
        ("Long-Context Decode (21K–450K)", C_AMBER),
    ]
    lx = qx + 18
    for lname, lcol in leg_items:
        out.append(f'<rect x="{lx}" y="{qy + 56}" width="11" height="11" rx="2" fill="{lcol}"/>')
        out.append(f'<text x="{lx + 16}" y="{qy + 65}" class="lbl">{esc(lname)}</text>')
        lx += 178

    # Plot area
    pl_x0 = qx + 48
    pl_y0 = qy + 84
    pl_w = qw - 68
    pl_h = 220
    max_tps = 35.0

    for t in (0, 5, 10, 15, 20, 25, 30, 35):
        gy = pl_y0 + pl_h - (t / max_tps) * pl_h
        out.append(f'<line x1="{pl_x0}" y1="{gy:.1f}" x2="{pl_x0 + pl_w}" y2="{gy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{pl_x0 - 8}" y="{gy + 4:.1f}" class="axis" text-anchor="end">{t}</text>')

    # 30 tok/s dashed reference line
    y30 = pl_y0 + pl_h - (30.0 / max_tps) * pl_h
    out.append(f'<line x1="{pl_x0}" y1="{y30:.1f}" x2="{pl_x0 + pl_w}" y2="{y30:.1f}" stroke="{C_PINK}" stroke-width="1" stroke-dasharray="4 4" opacity="0.65"/>')
    out.append(f'<text x="{pl_x0 + pl_w - 4}" y="{y30 - 4:.1f}" class="valsm" fill="{C_PINK}" text-anchor="end">30 tok/s ref (T=3..6 rounds hit 33–47 tok/s)</text>')

    decode_groups = [
        ("EXL3 1.60bpw", "110 GB (4-GPU)", [
            (24.86, C_CYAN, "24.9"),
            (31.04, C_EMERALD, "31.0*"),
            (23.99, C_AMBER, "24.0"),
        ]),
        ("UD-Q2_K_XL 5-GPU", "186 GB (RPC v6+)", [
            (28.36, C_CYAN, "28.4*"),
            (32.35, C_EMERALD, "32.4"),
            (29.93, C_AMBER, "29.9"),
        ]),
        ("UD-Q2_K_XL Solo", "186 GB (4-GPU)", [
            (25.98, C_CYAN, "26.0"),
            (29.75, C_EMERALD, "29.8"),
            (26.40, C_AMBER, "26.4"),
        ]),
        ("EXL3 2.9bpw 5-GPU", "199 GB (RPC37)", [
            (26.05, C_CYAN, "26.1"),
            (26.16, C_EMERALD, "26.2"),
            (24.91, C_AMBER, "24.9"),
        ]),
        ("UD-IQ3_XXS", "~235 GB (4-GPU)", [
            (17.80, C_CYAN, "17.8"),
            (17.80, C_EMERALD, "17.8"),
            (15.00, C_AMBER, "15.0"),
        ]),
    ]
    gw = pl_w / len(decode_groups)
    bw = 24
    gap = 4
    for gi, (gname, gsize, bars) in enumerate(decode_groups):
        cx = pl_x0 + gw * (gi + 0.5)
        start_x = cx - (len(bars) * bw + (len(bars) - 1) * gap) / 2
        for bi, (val, col, vtxt) in enumerate(bars):
            bx = start_x + bi * (bw + gap)
            bh = (val / max_tps) * pl_h
            by = pl_y0 + pl_h - bh
            out.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{col}" fill-opacity="0.9"/>')
            out.append(f'<text x="{bx + bw / 2:.1f}" y="{by - 5:.1f}" class="valsm" fill="{col}" text-anchor="middle">{esc(vtxt)}</text>')
        out.append(f'<text x="{cx:.1f}" y="{pl_y0 + pl_h + 18}" class="h3" text-anchor="middle">{esc(gname)}</text>')
        out.append(f'<text x="{cx:.1f}" y="{pl_y0 + pl_h + 33}" class="axis" text-anchor="middle">{esc(gsize)}</text>')

    out.append(
        f'<text x="{qx + 18}" y="{qy + qh - 23}" class="axis">'
        f'*1.60bpw 31.0 = warm code; Q2_K_XL 5-GPU v6+DN2 = 28.36 avg5 ATH / 30.95 reason / 32.35 @8K / 29.93 @32K; 2.9bpw 5-GPU = 23.84 avg5.</text>'
    )
    out.append(
        f'<text x="{qx + 18}" y="{qy + qh - 9}" class="axis">'
        f'Long-ctx: 1.60bpw @121K (24.0), Q2_K_XL 5-GPU @32K (29.9) / Solo (26.4), 2.9bpw @32K (22.5) / @450K (24.9), IQ3 @474K+ (15.0).</text>'
    )

    # ---- Panel C (Bottom Full Width): Exact Winning Flag Recipes per Quant ----
    fx, fy, fw, fh = 28, 486, 1224, 358
    out.append(f'<rect x="{fx}" y="{fy}" width="{fw}" height="{fh}" rx="10" fill="{CARD}" stroke="{BORDER}"/>')
    out.append(f'<text x="{fx + 18}" y="{fy + 28}" class="h2">Winning Settings &amp; Flags That Achieved Each Quant\'s Speed</text>')
    out.append(f'<text x="{fx + 18}" y="{fy + 46}" class="lbl">All presets run --mmap-experts off (RAM-pinned), 28 physical cores, DS4_ENGRAM_CACHE_MB=20480 + pin_scales, VmSwap = 0 MiB</text>')

    recipes = [
        (
            "GGUF UD-Q2_K_XL (186 GB)  —  Solo 25.69 avg5 / 1,291 PF @32K  ·  5-GPU RPC v6+DN2 (part37): 28.36 avg5 ATH · 32.35 @8K · 30.95 reason · 29.93 @32K",
            C_EMERALD,
            "Solo & RPC Front: DS4_KV_GROW=1 (+147 slots) DS4_RECENT_SCORE=1 DS4_ROUTE_PRED=1 DS4_EG_IOURING=1 DS4_EXL3_LEND=3 DS4_RECENT=32 DS4_EXL3_DIRECT_SWAPS=1 MAYA_IQ_DN_PAIR=2",
            "GPU TC & Fusions: DS4_Q8MV_TC=2 DS4_BF16_TC=1 DS4_HC_STREAM=0 MAYA_DS4_ATTN_OL=1 DS4_LATE_POST=1 DS4_HC_MIX_SPLIT=1 DS4_PUB_FOLD=1 DS4_ROUTE_WARP=1 DS4_DRAFT_DENSE_Q8=1",
            "5-GPU RPC v6:     --remote-part 10.0.0.2:50052 MAYA_MIXED_FRONT=37 DS4_POOL_TRIM=1 DS4_POOL_BF16=1 (87 MB wire!) + Win RTX 3080 -PartFrom 37 -DraftVram 96 -CopyGb 12 -CpuThreads 8",
        ),
        (
            "EXL3 2.9bpw (199 GB)  —  Solo 22.03 avg5 (544/1,112/1,365 PF)  ·  5-GPU RPC (part37): 23.84 avg5 (+8.2%) · 26.16 @8K · 26.05 warm · 24.46 reason · 22.52 @32K",
            C_AMBER,
            "Placement & RAM:   --reserve-mib 380  DS4_SPLIT=5,5,5,6,6@0,2@1,2@2,9@3  DS4_SPLIT_CYCLIC=1  DS4_PACKED_INTERLEAVE=2  DS4_KV_GROW=1 (+154 slots)  DS4_ROUTE_PRED=1  ARENA_THP=0",
            "Stream & Drafter:  DS4_EXL3_STREAM=2 (AUTO=1, CE=0, FP16=1, SAIL=1, PEER_MAX=2,1,1,2)  DS4_EXL3_PREFETCH=2,1,1,2  MAYA_DS4_DRAFT_COST=1  DS4_MARKOV_MARGIN=12.0  --dspark-conf 0.60",
            "5-GPU RPC part37:  24.8 GB HF slice (L37..39 + 96/128 pre-filled DSpark, 784 MiB Win VRAM free, 83.2 MB wire, -20+ GiB Linux RAM, +269 Linux VRAM exp!) · start-ds4-1214-2.9bpw-1m-rpc37.sh",
        ),
        (
            "EXL3 1.60bpw (110 GB)  —  24.86–31.04 code · 24.89 prose · 1,101 PF @ 21.2K · 1,678 PF @ 93.5K · 1,778 PF / 23.99 dec @ 121.3K",
            C_CYAN,
            "Placement & RAM:   --reserve-mib 300  DS4_SPLIT=4,6,6,5,8@0,2@1,1@2,8@3  DS4_SPLIT_CYCLIC=1  DS4_PACKED_INTERLEAVE=2  DS4_EXL3_LEND=3  DS4_EXL3_LEND_AUTO=1  MAYA_DS4_DRAFT_VRAM=64",
            "Stream & Kernels:  DS4_EXL3_STREAM=2 (AUTO=1, OVH=0.0, PEER_MAX=2,2,2,2)  MAYA_EXL3_AVX2_SHUF=1  DS4_CPU_W16=1  --dspark-conf 0.60  DS4_RING_MB=512,512,384,512  DS4_X3_FAT_ROWS=64",
            "Why It Flies:      6.81 MB/expert (half of 2.9bpw) doubles VRAM residency + cuts PCIe bytes/expert in half → 1,778 tok/s @ 121K & 31.04 tok/s warm code.",
        ),
        (
            "GGUF UD-IQ3_XXS (~235 GB)  —  17.8 tok/s mean decode · 832.8 PF @ 248K · 14.2–15.0 tok/s decode @ 474K–888K ctx",
            C_VIOLET,
            "Config & Flags:    --mmap-experts off  DS4_SPLIT=5,5,6,24  DS4_TAIL_PREFILL=1  DS4_COPY_NUMA=1  DS4_ENGRAM_CACHE_MB=16384  (216.5 GB CPU-lane experts copied into RAM; 0 NVMe reads during prefill)",
            "Notes:             Higher-precision IQ3_XXS/IQ2_XS mixed layers fit full 1M context in 247 GiB host RAM; serves 474K–888K context at 14.2–15.0 tok/s with 0 swap.",
            "",
        ),
    ]

    cy = fy + 60
    for title, col, l1, l2, l3 in recipes:
        ch = 72 if l3 else 56
        out.append(f'<rect x="{fx + 16}" y="{cy}" width="{fw - 32}" height="{ch}" rx="7" fill="{SUBCARD}" stroke="{GRID}"/>')
        out.append(f'<rect x="{fx + 16}" y="{cy}" width="4" height="{ch}" rx="2" fill="{col}"/>')
        out.append(f'<text x="{fx + 30}" y="{cy + 17}" class="h3" fill="{col}">{esc(title)}</text>')
        out.append(f'<text x="{fx + 30}" y="{cy + 34}" class="mono">{esc(l1)}</text>')
        out.append(f'<text x="{fx + 30}" y="{cy + 49}" class="mono">{esc(l2)}</text>')
        if l3:
            out.append(f'<text x="{fx + 30}" y="{cy + 64}" class="mono">{esc(l3)}</text>')
        cy += ch + 8

    out.extend(svg_footer(
        W, H,
        "Sources: docs/benchmarks/2026-12-29-ds4-ud-q2kxl-parity.md, 2026-12-28-fastmaya-opt-ab.md, docs/DS4-WORK.md, docs/PREFILL-FIX.md",
    ))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Chart 2: DeepSeek-V4.1-Flash Prefill Scaling — Short Prompts & Long Context
# ---------------------------------------------------------------------------
def build_prefill_scaling() -> str:
    W, H = 1280, 838
    out = svg_header(
        W, H,
        "DeepSeek-V4.1-Flash (maya-ds4) — Short, Medium & Long Prefill Scaling",
        "Measured prompt prefill throughput (tok/s) from 78 tokens up to 450K context across all quants, plus key prefill flag breakthroughs",
    )

    # ---- Panel A (Top-Left): Short-Prompt Prefill (78 .. 3,004 tokens) ----
    ax, ay, aw, ah = 28, 86, 596, 408
    out.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="10" fill="{CARD}" stroke="{BORDER}"/>')
    out.append(f'<text x="{ax + 18}" y="{ay + 28}" class="h2">Short Prompts (78 – 3,004 tok): Throughput (tok/s)</text>')
    out.append(f'<text x="{ax + 18}" y="{ay + 46}" class="lbl">YOCO intra-chunk cut + cheapest-row CPU offload cuts short TTFT by 36%–54%</text>')

    # Legend
    lx = ax + 18
    for lbl, col, dash in [
        ("EXL3 2.9bpw (Final: YOCO_MIN+CPU_CHEAP)", C_AMBER, False),
        ("EXL3 2.9bpw (Old Baseline: CHUNK_MIN=64)", C_SLATE, True),
    ]:
        if dash:
            out.append(f'<line x1="{lx}" y1="{ay + 62}" x2="{lx + 22}" y2="{ay + 62}" stroke="{col}" stroke-width="2.5" stroke-dasharray="5 3"/>')
        else:
            out.append(f'<line x1="{lx}" y1="{ay + 62}" x2="{lx + 22}" y2="{ay + 62}" stroke="{col}" stroke-width="2.5"/>')
        out.append(f'<text x="{lx + 28}" y="{ay + 66}" class="lbl">{esc(lbl)}</text>')
        lx += 296
    out.append(f'<circle cx="{ax + 24}" cy="{ay + 80}" r="4.5" fill="{C_EMERALD}"/>')
    out.append(f'<text x="{ax + 34}" y="{ay + 84}" class="lbl">UD-Q2_K_XL (78 tok = 35.3 / 49.3 warm · 122 tok = 59.8 tok/s — +30% to +42% vs 2.9bpw)</text>')

    # Log-X plot: 70 .. 3400 tok, Y: 0 .. 360 tok/s
    px0, py0, pw, ph = ax + 54, ay + 100, aw - 78, 250
    min_x, max_x = math.log10(70), math.log10(3400)
    max_y = 360.0

    def sx(tok: float) -> float:
        return px0 + (math.log10(tok) - min_x) / (max_x - min_x) * pw

    def sy(tps: float) -> float:
        return py0 + ph - (tps / max_y) * ph

    for yv in (0, 60, 120, 180, 240, 300, 360):
        yy = sy(yv)
        out.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" class="axis" text-anchor="end">{yv}</text>')

    for xt, xlbl in [(78, "78"), (132, "132"), (260, "260"), (516, "516"), (1028, "1K"), (2052, "2K"), (3004, "3K")]:
        xx = sx(xt)
        out.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0 + ph}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{xx:.1f}" y="{py0 + ph + 16}" class="axis" text-anchor="middle">{xlbl}</text>')

    # Verified EXL3 2.9bpw curves (from docs/PREFILL-FIX.md)
    base_29 = [
        (78, 27.1),      # bench_ab 3C
        (132, 37.5),     # 3.52s
        (516, 57.7),     # 8.95s
        (1028, 76.1),    # 13.50s
        (2052, 205.2),   # 10.00s
        (3004, 208.8),   # 14.39s
    ]
    opt_29 = [
        (132, 63.8),     # 2.07s (-41%)
        (260, 73.7),     # 3.53s (-30%)
        (516, 111.4),    # 4.63s (-48%)
        (1028, 164.7),   # 6.24s (-54%)
        (1540, 207.0),   # 7.44s
        (2052, 278.4),   # 7.37s (-26%)
        (3004, 327.6),   # 9.17s (-36%)
    ]
    q2_short = [
        (78, 35.3, "35.3", 0, -10),
        (122, 59.8, "59.8", -14, -10),
    ]

    pts_b = " ".join(f"{sx(t):.1f},{sy(v):.1f}" for t, v in base_29)
    pts_o = " ".join(f"{sx(t):.1f},{sy(v):.1f}" for t, v in opt_29)
    out.append(f'<polyline points="{pts_b}" fill="none" stroke="{C_SLATE}" stroke-width="2.2" stroke-dasharray="6 4"/>')
    out.append(f'<polyline points="{pts_o}" fill="none" stroke="{C_AMBER}" stroke-width="2.8"/>')

    for t, v in base_29:
        out.append(f'<circle cx="{sx(t):.1f}" cy="{sy(v):.1f}" r="3.5" fill="{C_SLATE}" stroke="{CARD}" stroke-width="1"/>')
    base_labels = {(1028, 76.1): ("76 (13.5s)", 0, 15), (3004, 208.8): ("209 (14.4s)", -14, 16)}
    for (t, v), (txt, dx, dy) in base_labels.items():
        out.append(f'<text x="{sx(t) + dx:.1f}" y="{sy(v) + dy:.1f}" class="valsm" fill="{MUTED}" text-anchor="middle">{txt}</text>')

    opt_labels = {
        132: ("64", 12, -10),
        516: ("111", -4, -10),
        1028: ("165 (6.2s)", -4, -10),
        2052: ("278", -8, -10),
        3004: ("328 (9.2s)", -24, -10),
    }
    for t, v in opt_29:
        out.append(f'<circle cx="{sx(t):.1f}" cy="{sy(v):.1f}" r="4.2" fill="{C_AMBER}" stroke="{CARD}" stroke-width="1.2"/>')
        if t in opt_labels:
            txt, dx, dy = opt_labels[t]
            out.append(f'<text x="{sx(t) + dx:.1f}" y="{sy(v) + dy:.1f}" class="valsm" fill="{C_AMBER}" text-anchor="middle">{txt}</text>')

    for t, v, lbl, dx, dy in q2_short:
        out.append(f'<circle cx="{sx(t):.1f}" cy="{sy(v):.1f}" r="5" fill="{C_EMERALD}" stroke="{CARD}" stroke-width="1.4"/>')
        out.append(f'<text x="{sx(t) + dx:.1f}" y="{sy(v) + dy:.1f}" class="valsm" fill="{C_EMERALD}" text-anchor="middle">{lbl}</text>')

    out.append(f'<text x="{px0 + pw / 2:.1f}" y="{py0 + ph + 38}" class="lbl" text-anchor="middle">Prompt Length (tokens, log scale)</text>')

    # ---- Panel B (Top-Right): Medium & Long Context Prefill (8.1K .. 450K) ----
    bx, by, bw, bh = 642, 86, 610, 408
    out.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="{CARD}" stroke="{BORDER}"/>')
    out.append(f'<text x="{bx + 18}" y="{by + 28}" class="h2">Medium &amp; Long Context Prefill (8.1K – 450K tok, tok/s)</text>')
    out.append(f'<text x="{bx + 18}" y="{by + 46}" class="lbl">4-GPU pipeline auto-chunking + FP16 TC fat-ring + RAM-pinned experts + 20 GiB Engram cache</text>')

    # Legend (2 rows cleanly spaced)
    leg_l = [
        ("EXL3 1.60bpw (110 GB)", C_CYAN, False),
        ("UD-Q2_K_XL P3 (186 GB)", C_EMERALD, False),
        ("UD-Q2_K_XL P2 (M10)", C_TEAL, True),
        ("EXL3 2.9bpw (199 GB)", C_AMBER, False),
        ("UD-IQ3_XXS (~235 GB)", C_VIOLET, False),
    ]
    for idx, (lbl, col, dash) in enumerate(leg_l):
        row = idx // 3
        col_i = idx % 3
        lx = bx + 18 + col_i * 194
        ly = by + 62 + row * 17
        if dash:
            out.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 18}" y2="{ly}" stroke="{col}" stroke-width="2.2" stroke-dasharray="4 3"/>')
        else:
            out.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 18}" y2="{ly}" stroke="{col}" stroke-width="2.6"/>')
        out.append(f'<text x="{lx + 23}" y="{ly + 4}" class="lbl">{esc(lbl)}</text>')

    lx0, ly0, lw, lh = bx + 58, by + 100, bw - 82, 250
    lmin_x, lmax_x = math.log10(6500), math.log10(550000)
    lmax_y = 2000.0

    def lx_fn(tok: float) -> float:
        return lx0 + (math.log10(tok) - lmin_x) / (lmax_x - lmin_x) * lw

    def ly_fn(tps: float) -> float:
        return ly0 + lh - (tps / lmax_y) * lh

    for yv in (0, 400, 800, 1200, 1600, 2000):
        yy = ly_fn(yv)
        out.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0 + lw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{lx0 - 8}" y="{yy + 4:.1f}" class="axis" text-anchor="end">{yv:,}</text>')

    for xt, xlbl in [(8136, "8.1K"), (15000, "15K"), (32305, "32K"), (100000, "100K"), (248000, "248K"), (450000, "450K")]:
        xx = lx_fn(xt)
        out.append(f'<line x1="{xx:.1f}" y1="{ly0}" x2="{xx:.1f}" y2="{ly0 + lh}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{xx:.1f}" y="{ly0 + lh + 16}" class="axis" text-anchor="middle">{xlbl}</text>')

    # Verified curves
    s_160 = [(21200, 1101.0), (93500, 1678.0), (121300, 1777.9)]
    s_q2_p3 = [(8136, 730.3), (32305, 1290.5), (116000, 1850.0), (349000, 1723.0)]
    s_q2_p2 = [(8136, 482.6), (32305, 1166.6)]
    s_29 = [(8136, 544.4), (21200, 749.9), (32305, 1112.3), (100000, 1365.0), (150000, 1031.0), (450000, 1169.9)]
    s_iq3 = [(248000, 832.8)]

    for pts, col, w_px, dash in [
        (s_29, C_AMBER, 2.5, False),
        (s_q2_p2, C_TEAL, 2.0, True),
        (s_q2_p3, C_EMERALD, 3.0, False),
        (s_160, C_CYAN, 2.8, False),
    ]:
        pstr = " ".join(f"{lx_fn(t):.1f},{ly_fn(v):.1f}" for t, v in pts)
        da = ' stroke-dasharray="5 3"' if dash else ""
        out.append(f'<polyline points="{pstr}" fill="none" stroke="{col}" stroke-width="{w_px}"{da}/>')

    # Points + carefully placed non-overlapping labels
    annotations = [
        # 1.60bpw
        (21200, 1101.0, C_CYAN, "1,101", -16, -10),
        (93500, 1678.0, C_CYAN, "1,678", -20, 14),
        (121300, 1777.9, C_CYAN, "1,778", 22, 14),
        # UD-Q2_K_XL Tier A + 5-GPU RPC
        (8136, 730.3, C_EMERALD, "730 (+51%)", 42, -11),
        (32305, 1290.5, C_EMERALD, "1,291", 26, -10),
        (116000, 1850.0, C_EMERALD, "1,850 (116K)", 0, -10),
        (349000, 1723.0, C_EMERALD, "1,723 (349K)", -6, -10),
        # UD-Q2_K_XL P2
        (8136, 482.6, C_TEAL, "483 (M10)", 38, 13),
        (32305, 1166.6, C_TEAL, "", 0, 0),
        # EXL3 2.9bpw v4
        (8136, 544.4, C_AMBER, "544", 18, -9),
        (21200, 749.9, C_AMBER, "750", 16, 13),
        (32305, 1112.3, C_AMBER, "1,112", 24, 13),
        (100000, 1365.0, C_AMBER, "1,365", 10, -10),
        (150000, 1031.0, C_AMBER, "1,031", 18, 13),
        (450000, 1169.9, C_AMBER, "1,170", -12, -10),
        # UD-IQ3_XXS
        (248000, 832.8, C_VIOLET, "833 (248K)", 0, 16),
    ]
    for tok, val, col, lbl, dx, dy in annotations:
        r = 5.0 if col in (C_EMERALD, C_VIOLET) else 4.0
        out.append(f'<circle cx="{lx_fn(tok):.1f}" cy="{ly_fn(val):.1f}" r="{r}" fill="{col}" stroke="{CARD}" stroke-width="1.2"/>')
        if lbl:
            out.append(f'<text x="{lx_fn(tok) + dx:.1f}" y="{ly_fn(val) + dy:.1f}" class="valsm" fill="{col}" text-anchor="middle">{esc(lbl)}</text>')

    out.append(f'<text x="{lx0 + lw / 2:.1f}" y="{ly0 + lh + 38}" class="lbl" text-anchor="middle">Prompt Context Length (tokens, log scale)</text>')

    # ---- Panel C (Bottom): 4 Prefill Flag Breakthrough Cards ----
    cx, cy, cw, ch = 28, 512, 1224, 256
    out.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="10" fill="{CARD}" stroke="{BORDER}"/>')
    out.append(f'<text x="{cx + 18}" y="{cy + 28}" class="h2">Prefill Breakthroughs: Before vs After &amp; Exact Flags Responsible</text>')
    out.append(f'<text x="{cx + 18}" y="{cy + 46}" class="lbl">Measured wins across short (1K), medium (8.1K), and long (32.3K–100K) prompts with zero accuracy loss</text>')

    cards = [
        (
            "UD-Q2_K_XL · 8.1K Prompt",
            "482.6 → 722.9 tok/s",
            "+49.8% (+69.5% vs 2.9bpw)",
            C_EMERALD,
            482.6, 722.9, 800.0,
            ["DS4_CHUNK_AUTO=1", "DS4_CHUNK_PER_GROUP=1", "DS4_CHUNK_AUTO_MIN=1024", "DS4_PREFILL_CPU_MAX_T=8384"],
        ),
        (
            "UD-Q2_K_XL · 32.3K Prompt",
            "1,102 → 1,291 tok/s",
            "+17.1% · Tier A + KV_GROW + io_uring",
            C_TEAL,
            1102.2, 1290.5, 1350.0,
            ["DS4_FAT_RING=4096", "DS4_KV_GROW=1 (+147)", "DS4_EG_IOURING=1", "DS4_RECENT_SCORE=1"],
        ),
        (
            "EXL3 2.9bpw · 1K Short Prompt",
            "76.1 → 164.7 tok/s",
            "2.16× faster (13.5s → 6.24s)",
            C_AMBER,
            76.1, 164.7, 190.0,
            ["DS4_CHUNK_MIN=64", "DS4_YOCO_MIN=1", "DS4_YOCO_CUT_ROWS=1", "DS4_PREFILL_CPU_CHEAP=1"],
        ),
        (
            "EXL3 2.9bpw · 100K Long Prompt",
            "725 → 1,365 tok/s",
            "1.88× faster (0 disk stalls)",
            C_CYAN,
            725.2, 1365.0, 1500.0,
            ["--mmap-experts off", "pin_scales (6 GB mlock)", "DS4_ENGRAM_CACHE_MB=20480", "DS4_EXL3_LEND=3"],
        ),
    ]
    card_w = (cw - 18 * 2 - 14 * 3) / 4
    for i, (ctitle, cjump, cdelta, col, v0, v1, vmax, flags) in enumerate(cards):
        rx = cx + 18 + i * (card_w + 14)
        ry = cy + 62
        out.append(f'<rect x="{rx:.1f}" y="{ry}" width="{card_w:.1f}" height="178" rx="7" fill="{SUBCARD}" stroke="{GRID}"/>')
        out.append(f'<rect x="{rx:.1f}" y="{ry}" width="{card_w:.1f}" height="4" rx="2" fill="{col}"/>')
        out.append(f'<text x="{rx + 12:.1f}" y="{ry + 24}" class="h3">{esc(ctitle)}</text>')
        out.append(f'<text x="{rx + 12:.1f}" y="{ry + 44}" class="val" fill="{col}" style="font-size:13px">{esc(cjump)}</text>')
        out.append(f'<text x="{rx + 12:.1f}" y="{ry + 60}" class="axis">{esc(cdelta)}</text>')

        # Mini before/after bar
        mbw = card_w - 24
        out.append(f'<rect x="{rx + 12:.1f}" y="{ry + 70}" width="{(v0 / vmax) * mbw:.1f}" height="9" rx="2" fill="{C_SLATE}"/>')
        out.append(f'<rect x="{rx + 12:.1f}" y="{ry + 83}" width="{(v1 / vmax) * mbw:.1f}" height="11" rx="2" fill="{col}"/>')

        for fi, flg in enumerate(flags):
            out.append(f'<text x="{rx + 12:.1f}" y="{ry + 114 + fi * 15}" class="mono">{esc(flg)}</text>')

    out.extend(svg_footer(
        W, H,
        "Note: 150K EXL3 2.9bpw (1,031 tok/s) used an earlier 8 GiB Engram cache on diverse repo text; 100K (1,365 tok/s) & 450K (1,170 tok/s) used 20 GiB cache + pin_scales.",
    ))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Chart 3: UD-Q2_K_XL Lossless Optimization Journey (M0 -> M18) & Latency
# ---------------------------------------------------------------------------
def build_q2kxl_evolution() -> str:
    W, H = 1280, 796
    out = svg_header(
        W, H,
        "DeepSeek-V4.1-Flash UD-Q2_K_XL — Optimization Journey (M0 → Solo Tier A → 5-GPU RPC v6)",
        "From 21.00 tok/s baseline to 28.36 avg5 / 32.35 peak decode (+54%) and 1,291 tok/s 32.3K prefill — 100% lossless & VmSwap = 0 MiB",
    )

    # ---- Panel A (Top-Left): Decode & Peak Progression M0 -> RPC37 v6 ----
    ax, ay, aw, ah = 28, 86, 626, 444
    out.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="10" fill="{CARD}" stroke="{BORDER}"/>')
    out.append(f'<text x="{ax + 18}" y="{ay + 28}" class="h2">Decode Milestone Progression (M0 → Solo Tier A → 5-GPU RPC v6)</text>')
    out.append(f'<text x="{ax + 18}" y="{ay + 46}" class="lbl">5-prompt mean decode (bars), peak prompt decode (diamond), and EXL3 2.9bpw reference</text>')

    # Legend
    leg_e = [
        ("5-Prompt Mean Decode", C_EMERALD, 174),
        ("Peak Prompt Decode", C_PINK, 158),
        ("EXL3 2.9bpw 5G (26.16)", C_AMBER, 0),
    ]
    lx = ax + 18
    for lbl, col, step in leg_e:
        out.append(f'<rect x="{lx}" y="{ay + 56}" width="10" height="10" rx="2" fill="{col}"/>')
        out.append(f'<text x="{lx + 15}" y="{ay + 65}" class="lbl">{esc(lbl)}</text>')
        lx += step

    px0, py0, pw, ph = ax + 46, ay + 86, aw - 66, 250
    max_y = 35.0
    for yv in (0, 5, 10, 15, 20, 25, 30, 35):
        yy = py0 + ph - (yv / max_y) * ph
        out.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" class="axis" text-anchor="end">{yv}</text>')

    # EXL3 2.9bpw 5-GPU peak ref line (26.16)
    y29 = py0 + ph - (26.16 / max_y) * ph
    out.append(f'<line x1="{px0}" y1="{y29:.1f}" x2="{px0 + pw}" y2="{y29:.1f}" stroke="{C_AMBER}" stroke-width="1.2" stroke-dasharray="5 4" opacity="0.8"/>')
    out.append(f'<text x="{px0 + 4}" y="{y29 - 5:.1f}" class="valsm" fill="{C_AMBER}">2.9bpw 5G: 26.16</text>')

    milestones = [
        ("M0", "Baseline", 21.00, 21.90, "949 slots", C_SLATE),
        ("M3", "+Lend/Rec", 24.72, 27.29, "1,864 slots", "#38bdf8"),
        ("M8", "+AVX2 IQ", 24.99, 27.62, "F16C+Swap", "#22d3ee"),
        ("M10", "+Peers+DN", 25.69, 27.69, "7.2 GB/s", C_TEAL),
        ("M16", "Solo TierA", 26.04, 29.75, "1,291 PF", "#10b981"),
        ("RPC36", "5-GPU v1", 26.50, 28.85, "-28.4G RAM", "#60a5fa"),
        ("RPC37", "5-GPU v2", 27.51, 30.49, "87MB BF16", "#22c55e"),
        ("RPC37", "v6+DN2", 28.36, 32.35, "6-type RW4", C_EMERALD),
    ]
    mw = pw / len(milestones)
    bw = 34
    peak_pts = []
    for i, (mcode, msub, mean5, peak, mnote, col) in enumerate(milestones):
        cx = px0 + mw * (i + 0.5)
        bh = (mean5 / max_y) * ph
        by = py0 + ph - bh
        out.append(f'<rect x="{cx - bw / 2:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="4" fill="{col}" fill-opacity="0.85"/>')
        out.append(f'<text x="{cx:.1f}" y="{by + 16:.1f}" class="valsm" fill="#0f172a" text-anchor="middle">{mean5:.2f}</text>')
        py_pk = py0 + ph - (peak / max_y) * ph
        peak_pts.append((cx, py_pk, peak))
        out.append(f'<text x="{cx:.1f}" y="{py0 + ph + 16}" class="h3" text-anchor="middle">{esc(mcode)}</text>')
        out.append(f'<text x="{cx:.1f}" y="{py0 + ph + 30}" class="axis" text-anchor="middle">{esc(msub)}</text>')
        out.append(f'<text x="{cx:.1f}" y="{py0 + ph + 44}" class="axis" text-anchor="middle">{esc(mnote)}</text>')

    pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in peak_pts)
    out.append(f'<polyline points="{pstr}" fill="none" stroke="{C_PINK}" stroke-width="2.2"/>')
    for x, y, pk in peak_pts:
        out.append(f'<polygon points="{x:.1f},{y - 5.5:.1f} {x + 5.5:.1f},{y:.1f} {x:.1f},{y + 5.5:.1f} {x - 5.5:.1f},{y:.1f}" fill="{C_PINK}" stroke="{CARD}" stroke-width="1"/>')
        out.append(f'<text x="{x:.1f}" y="{y - 9:.1f}" class="valsm" fill="{C_PINK}" text-anchor="middle">{pk:.2f}</text>')

    # Note strip
    out.append(f'<rect x="{ax + 18}" y="{ay + 394}" width="{aw - 36}" height="38" rx="6" fill="{SUBCARD}" stroke="{GRID}"/>')
    out.append(
        f'<text x="{ax + 28}" y="{ay + 410}" class="lbl">'
        f'<tspan fill="{C_EMERALD}" font-weight="700">Solo Tier A:</tspan> 1,291 PF @32K · <tspan fill="{C_CYAN}" font-weight="700">5-GPU v6+DN2:</tspan> 28.36 avg5 ATH · 32.35 @8K · 30.95 reason · 29.93 @32K.</text>'
    )
    out.append(
        f'<text x="{ax + 28}" y="{ay + 425}" class="axis">'
        f'DS4_DRAFT_DENSE_Q8=1 (-529 MB DSpark VRAM) + ROUTE_PRED + Protocol v2 BF16 (87 MB wire, -23 GiB Linux RAM).</text>'
    )

    # ---- Panel B (Top-Right): Verify Round Latency (T=1..6, ms/round) ----
    rx, ry, rw, rh = 670, 86, 582, 444
    out.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="10" fill="{CARD}" stroke="{BORDER}"/>')
    out.append(f'<text x="{rx + 18}" y="{ry + 28}" class="h2">Verify Round Latency (T = 1..6, ms/round — lower is faster)</text>')
    out.append(f'<text x="{rx + 18}" y="{ry + 46}" class="lbl">Hardware round timing (ctx &lt; 8K): shows why T=2..6 bursts already reach 29.5–47.4 tok/s</text>')

    lx = rx + 18
    for lbl, col in [("M0 Baseline", C_SLATE), ("M10 Phase 2", C_CYAN), ("Phase 3 Best (M15/M16/M18)", C_EMERALD)]:
        out.append(f'<rect x="{lx}" y="{ry + 56}" width="10" height="10" rx="2" fill="{col}"/>')
        out.append(f'<text x="{lx + 15}" y="{ry + 65}" class="lbl">{esc(lbl)}</text>')
        lx += 155

    lx0, ly0, lw, lh = rx + 48, ry + 86, rw - 68, 250
    max_ms = 220.0
    for mv in (0, 40, 80, 120, 160, 200):
        yy = ly0 + lh - (mv / max_ms) * lh
        out.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0 + lw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{lx0 - 8}" y="{yy + 4:.1f}" class="axis" text-anchor="end">{mv}ms</text>')

    t_groups = [
        ("T=1", "18.3 t/s", 65.7, 58.8, 54.6),
        ("T=2", "29.5 t/s", 88.7, 72.1, 67.8),
        ("T=3", "35.6 t/s", 121.1, 95.7, 84.3),
        ("T=4", "34.7 t/s", 154.4, 133.7, 115.2),
        ("T=5", "38.6 t/s", 175.5, 134.3, 129.6),
        ("T=6", "47.4 t/s", 204.1, 153.4, 126.5),
    ]
    tgw = lw / len(t_groups)
    tbw = 20
    tgap = 4
    for gi, (tname, tps_lbl, v0, v1, v2) in enumerate(t_groups):
        cx = lx0 + tgw * (gi + 0.5)
        sx0 = cx - (3 * tbw + 2 * tgap) / 2
        for bi, (val, col) in enumerate([(v0, C_SLATE), (v1, C_CYAN), (v2, C_EMERALD)]):
            bx = sx0 + bi * (tbw + tgap)
            bh = (val / max_ms) * lh
            by = ly0 + lh - bh
            out.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{tbw}" height="{bh:.1f}" rx="3" fill="{col}" fill-opacity="0.9"/>')
            if bi in (0, 2):
                out.append(f'<text x="{bx + tbw / 2:.1f}" y="{by - 4:.1f}" class="valsm" fill="{col}" text-anchor="middle">{val:.0f}</text>')
        pct = (v2 - v0) / v0 * 100.0
        out.append(f'<text x="{cx:.1f}" y="{ly0 + lh + 16}" class="h3" text-anchor="middle">{esc(tname)}</text>')
        out.append(f'<text x="{cx:.1f}" y="{ly0 + lh + 30}" class="valsm" fill="{C_EMERALD}" text-anchor="middle">{esc(tps_lbl)}</text>')
        out.append(f'<text x="{cx:.1f}" y="{ly0 + lh + 44}" class="axis" text-anchor="middle">{pct:.0f}%</text>')

    out.append(f'<rect x="{rx + 18}" y="{ry + 394}" width="{rw - 36}" height="38" rx="6" fill="{SUBCARD}" stroke="{GRID}"/>')
    out.append(
        f'<text x="{rx + 28}" y="{ry + 410}" class="lbl">'
        f'<tspan fill="{C_PINK}" font-weight="700">30 tok/s Check:</tspan> T=2..6 bursts run 29.5–47.4 tok/s &amp; peak prompts hit 28.7 tok/s.</text>'
    )
    out.append(
        f'<text x="{rx + 28}" y="{ry + 425}" class="axis">'
        f'Cold 5-prompt mean (~26 tok/s) is now DDR4 (~80–118 GB/s, 28c) &amp; PCIe Gen3 bound.</text>'
    )

    # ---- Panel C (Bottom): Verification & Lossless Guarantees Card ----
    vx, vy, vw, vh = 28, 548, 1224, 180
    out.append(f'<rect x="{vx}" y="{vy}" width="{vw}" height="{vh}" rx="10" fill="{CARD}" stroke="{BORDER}"/>')
    out.append(f'<text x="{vx + 18}" y="{vy + 28}" class="h2">Strictly Lossless Verification &amp; Phase 1–3 Optimization Stack</text>')

    cols = [
        (
            "1. Bit-Exact CPU Kernels (own_check = 0 diffs)",
            C_EMERALD,
            [
                "IQ3_XXS v6 (40.7%): dual-acc + L1 sc32 + F16C (-20%..25%)",
                "IQ3_S v2 (8.1%): dual-acc + qh256 + F16C (-22%..25%)",
                "IQ2_XXS v4 (23.6%) & IQ2_S v4 (16.3%): F16C (118 GB/s)",
                "Every kernel verified std::memcmp == 0 vs ggml-cpu",
            ],
        ),
        (
            "2. GPU TensorCores, Fusions & NH=2 Streaming",
            C_CYAN,
            [
                "DS4_Q8MV_TC=2 & DS4_BF16_TC=1 (sm_86/sm_120 mma.sync)",
                "DS4_HC_STREAM=0 + ATTN_OL=1 + 120 fewer launches/round",
                "NH=2 SM-pull peers (7.2 GB/s) + CE prefetch MIN_TOK=2",
                "MAYA_IQ_DN_PAIR=1 + DS4_FAT_RING=4096 + CHUNK_AUTO=1",
            ],
        ),
        (
            "3. Zero-Swap & VRAM Safety Verified",
            C_AMBER,
            [
                "DS4_EXL3_LEND=3 + RECENT=32: 949 → 1,827–1,856 slots",
                "DS4_CHECK_LEND=1: 650/650 lent parts byte-exact",
                "DS4_CHECK_SWAPS=1: 8/8 NH=2 H2D/D2H swaps byte-exact",
                "Peak RSS 195 GiB · MinAvail 33+ GiB · VmSwap = 0 MiB",
            ],
        ),
    ]
    cw3 = (vw - 36 - 28) / 3
    for i, (ct, col, lines) in enumerate(cols):
        cx3 = vx + 18 + i * (cw3 + 14)
        cy3 = vy + 42
        out.append(f'<rect x="{cx3:.1f}" y="{cy3}" width="{cw3:.1f}" height="122" rx="7" fill="{SUBCARD}" stroke="{GRID}"/>')
        out.append(f'<rect x="{cx3:.1f}" y="{cy3}" width="{cw3:.1f}" height="4" rx="2" fill="{col}"/>')
        out.append(f'<text x="{cx3 + 12:.1f}" y="{cy3 + 24}" class="h3" fill="{col}">{esc(ct)}</text>')
        for li, ln in enumerate(lines):
            out.append(f'<text x="{cx3 + 12:.1f}" y="{cy3 + 46 + li * 19}" class="lbl">• {esc(ln)}</text>')

    out.extend(svg_footer(
        W, H,
        "Full A/B ablation log (M0–M18) & config: docs/benchmarks/2026-12-29-ds4-ud-q2kxl-parity.md · configs/ds4/maya-ds4-1214-ud-q2-k-xl-1m-rampin.json",
    ))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Chart 4: 5-GPU 1 Gbps Ethernet RPC (Linux 4x GPU + Windows RTX 3080 16 GB)
# ---------------------------------------------------------------------------
def build_5gpu_rpc() -> str:
    W, H = 1280, 868
    out = svg_header(
        W, H,
        "DeepSeek-V4.1-Flash UD-Q2_K_XL — 5-GPU 1 Gbps Ethernet RPC & Protocol v2",
        "Cross-OS Linux 4x GPU (40 GB) + Windows ROG Flow RTX 3080 16 GB Mobile over plain 1 Gbps LAN (1M ctx, VmSwap = 0 MiB)",
    )

    # ---- Panel A (Top-Left): Split & Protocol Decode Comparison + Linux RAM Saved ----
    ax, ay, aw, ah = 28, 86, 650, 424
    out.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="10" fill="{CARD}" stroke="{BORDER}"/>')
    out.append(f'<text x="{ax + 18}" y="{ay + 28}" class="h2">Decode Throughput &amp; Linux RAM Relief Across RPC Splits</text>')
    out.append(f'<text x="{ax + 18}" y="{ay + 46}" class="lbl">5-test mean decode (bars), peak prompt decode (diamond), and Linux Peak RSS saved vs Solo</text>')

    lx = ax + 18
    for lbl, col, step in [
        ("5-Test Avg Decode (tok/s)", C_EMERALD, 182),
        ("Peak Prompt Decode (tok/s)", C_PINK, 186),
        ("Solo 4-GPU Ref (25.69)", C_AMBER, 0),
    ]:
        out.append(f'<rect x="{lx}" y="{ay + 56}" width="10" height="10" rx="2" fill="{col}"/>')
        out.append(f'<text x="{lx + 15}" y="{ay + 65}" class="lbl">{esc(lbl)}</text>')
        lx += step

    px0, py0, pw, ph = ax + 46, ay + 86, aw - 66, 238
    max_y = 36.0
    for yv in (0, 5, 10, 15, 20, 25, 30, 35):
        yy = py0 + ph - (yv / max_y) * ph
        out.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" class="axis" text-anchor="end">{yv}</text>')

    ysolo = py0 + ph - (25.69 / max_y) * ph
    out.append(f'<line x1="{px0}" y1="{ysolo:.1f}" x2="{px0 + pw}" y2="{ysolo:.1f}" stroke="{C_AMBER}" stroke-width="1.2" stroke-dasharray="5 4" opacity="0.85"/>')
    out.append(f'<text x="{px0 + pw - 2}" y="{ysolo - 5:.1f}" class="valsm" fill="{C_AMBER}" text-anchor="end">Q2 Solo 4G: 25.69</text>')

    splits = [
        ("Q2 Solo", "195.0G", 25.69, 27.11, "0G saved", C_SLATE),
        ("part32", "RAM 52.6G", 13.99, 16.24, "-49.9G", "#475569"),
        ("part39", "Q2 15.1G", 24.45, 29.94, "-5.7G", C_CYAN),
        ("part36", "Q2 31.1G", 26.50, 28.85, "-28.4G", C_TEAL),
        ("part37", "Q2 v2", 27.51, 30.49, "-23.0G", "#10b981"),
        ("part37", "Q2 v6+DN2", 28.36, 32.35, "-23.0G", C_EMERALD),
        ("2.9 Solo", "195.5G", 22.03, 23.28, "0G saved", "#a16207"),
        ("part37", "2.9 24.8G", 23.84, 26.16, "-20.7G", C_AMBER),
    ]
    sw = pw / len(splits)
    bw = 36
    pk_pts = []
    for i, (s1, s2, avg5, pk, rss_lbl, col) in enumerate(splits):
        cx = px0 + sw * (i + 0.5)
        bh = (avg5 / max_y) * ph
        by = py0 + ph - bh
        out.append(f'<rect x="{cx - bw / 2:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="4" fill="{col}" fill-opacity="0.88"/>')
        out.append(f'<text x="{cx:.1f}" y="{by + 16:.1f}" class="valsm" fill="#0f172a" text-anchor="middle">{avg5:.2f}</text>')
        py_pk = py0 + ph - (pk / max_y) * ph
        pk_pts.append((cx, py_pk, pk))
        out.append(f'<text x="{cx:.1f}" y="{py0 + ph + 16}" class="h3" text-anchor="middle">{esc(s1)}</text>')
        out.append(f'<text x="{cx:.1f}" y="{py0 + ph + 30}" class="axis" text-anchor="middle">{esc(s2)}</text>')
        out.append(f'<text x="{cx:.1f}" y="{py0 + ph + 44}" class="valsm" fill="{C_CYAN if rss_lbl.startswith("-") else MUTED}" text-anchor="middle">{esc(rss_lbl)}</text>')

    pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pk_pts)
    out.append(f'<polyline points="{pstr}" fill="none" stroke="{C_PINK}" stroke-width="2.0"/>')
    for x, y, pk in pk_pts:
        out.append(f'<polygon points="{x:.1f},{y - 5.2:.1f} {x + 5.2:.1f},{y:.1f} {x:.1f},{y + 5.2:.1f} {x - 5.2:.1f},{y:.1f}" fill="{C_PINK}" stroke="{CARD}" stroke-width="1"/>')
        out.append(f'<text x="{x:.1f}" y="{y - 8:.1f}" class="valsm" fill="{C_PINK}" text-anchor="middle">{pk:.2f}</text>')

    out.append(f'<rect x="{ax + 18}" y="{ay + 378}" width="{aw - 36}" height="34" rx="6" fill="{SUBCARD}" stroke="{GRID}"/>')
    out.append(
        f'<text x="{ax + 28}" y="{ay + 399}" class="lbl">'
        f'<tspan fill="{C_EMERALD}" font-weight="700">Q2 v6+DN2:</tspan> 28.36 avg5 ATH (32.35 @8K, 30.95 reason, 29.93 @32K) · <tspan fill="{C_AMBER}" font-weight="700">2.9bpw part37:</tspan> 23.84 avg5 (+8.2%, 26.16 @8K)!</text>'
    )

    # ---- Panel B (Top-Right): Protocol v2 Wire Traffic & Send Latency (6-Test Suite) ----
    bx, by, bw2, bh = 696, 86, 556, 424
    out.append(f'<rect x="{bx}" y="{by}" width="{bw2}" height="{bh}" rx="10" fill="{CARD}" stroke="{BORDER}"/>')
    out.append(f'<text x="{bx + 18}" y="{by + 28}" class="h2">Protocol v2 Wire Compression &amp; 1 Gbps LAN Latency</text>')
    out.append(f'<text x="{bx + 18}" y="{by + 46}" class="lbl">Full 6-test suite (40,757 prompt + 976 decode tokens) on part37 over 1 Gbps TCP</text>')

    wire_rows = [
        ("v1 FP32 Baseline (Q2)", "92,192 B/row", 175.4, 226, "15.01s wait · 26.13 avg5", C_SLATE),
        ("v2 trim + idle-settle (Q2)", "84,000 B/row (bit-exact)", 157.5, 166, "14.83s wait · 26.71 avg5 (-26.5% send)", C_CYAN),
        ("v6 Q8+DN2 + BF16 (Q2)", "43,040 B/row (-53.3%!)", 86.2, 71, "28.36 avg5 ATH · 32.35 @8K · 30.95 reason · 29.93 @32K", C_EMERALD),
        ("v2 BF16 + DraftCost (2.9bpw)", "43,040 B/row (-53.3%!)", 83.2, 72, "23.84 avg5 (+8.2%) · 26.16 @8K · 26.05 warm · -20.7G RAM", C_AMBER),
    ]
    bar_x = bx + 18
    bar_w = bw2 - 36
    max_mb = 200.0
    max_ms = 260.0
    ry = by + 70
    for title, sub, mb, ms, note, col in wire_rows:
        out.append(f'<rect x="{bar_x}" y="{ry}" width="{bar_w}" height="74" rx="7" fill="{SUBCARD}" stroke="{GRID}"/>')
        out.append(f'<rect x="{bar_x}" y="{ry}" width="4" height="74" rx="2" fill="{col}"/>')
        out.append(f'<text x="{bar_x + 14}" y="{ry + 18}" class="h3" fill="{col}">{esc(title)}</text>')
        out.append(f'<text x="{bar_x + bar_w - 12}" y="{ry + 18}" class="axis" text-anchor="end">{esc(sub)}</text>')
        # Wire MB bar
        w1 = (mb / max_mb) * (bar_w - 175)
        out.append(f'<text x="{bar_x + 14}" y="{ry + 36}" class="axis">Wire:</text>')
        out.append(f'<rect x="{bar_x + 56}" y="{ry + 26}" width="{w1:.1f}" height="12" rx="3" fill="{col}" fill-opacity="0.88"/>')
        out.append(f'<text x="{bar_x + 62 + w1:.1f}" y="{ry + 36}" class="valsm" fill="{col}">{mb:.1f} MB</text>')
        # Send ms bar
        w2 = (ms / max_ms) * (bar_w - 175)
        out.append(f'<text x="{bar_x + 14}" y="{ry + 52}" class="axis">Send:</text>')
        out.append(f'<rect x="{bar_x + 56}" y="{ry + 42}" width="{w2:.1f}" height="10" rx="3" fill="{C_AMBER}" fill-opacity="0.85"/>')
        out.append(f'<text x="{bar_x + 62 + w2:.1f}" y="{ry + 51}" class="valsm" fill="{C_AMBER}">{ms} ms</text>')
        out.append(f'<text x="{bar_x + 14}" y="{ry + 67}" class="axis">{esc(note)}</text>')
        ry += 83

    # ---- Panel C (Bottom): 3 Cards — Hardware Fit, Protocol v2 Stack, Turnkey Launch ----
    vx, vy, vw, vh = 28, 526, 1224, 276
    out.append(f'<rect x="{vx}" y="{vy}" width="{vw}" height="{vh}" rx="10" fill="{CARD}" stroke="{BORDER}"/>')
    out.append(f'<text x="{vx + 18}" y="{vy + 28}" class="h2">5-GPU Split Architecture, Windows WDDM Findings &amp; Turnkey Commands</text>')
    out.append(f'<text x="{vx + 18}" y="{vy + 46}" class="lbl">No 200 GB copy on the remote laptop — uses compact ~25 GB HuggingFace pre-sliced packs (UD-Q2_K_XL &amp; EXL3 2.9bpw)</text>')

    c3 = [
        (
            "1. Why 1 Gbps Ethernet Never Bottlenecks",
            C_CYAN,
            [
                "Linux (10.0.0.1): L0..36 on 4 GPUs (40G) + dual Xeon RAM",
                "Win (10.0.0.2:50052): L37..39 + DSpark L40..42 + LM Head",
                "YOCO skips L21..39 on 99.6% of prefill → 1,177 @32.3K",
                "Protocol v2 BF16 cuts 40.7K traffic to 87 MB (63 ms!)",
                "DSpark stays 75.2% (exact parity with FP32 75.1%)",
                "+664 MB remote VRAM fix: caches 0.97 → 0.31 GB (+49)",
            ],
        ),
        (
            "2. Windows 16 GB GPU + 32 GB RAM Sweet Spot",
            C_EMERALD,
            [
                "RTX 3080 16 GB (409 GB/s VRAM, PCIe Gen3 x8 6.67 GB/s)",
                "WDDM cudaHostRegister ceiling on 32 GB RAM = -CopyGb 12",
                "part37 (25.8G): 11.3G VRAM + 100% spill in pinned DMA",
                "0 cold NVMe reads (-7%..-21.5% wait, 9.3 GiB RAM free)",
                "8 physical cores (-CpuThreads 8) beats 12 SMT (0.40ms)",
                "PipeSpec (opt-in): 1.29ms/abort (28×), 28.01 @32K rec",
            ],
        ),
        (
            "3. Turnkey Launch & Pre-Sliced HF Packs",
            C_AMBER,
            [
                "HF Q2 (25.8G): gopi87/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-RPC-Part37",
                "HF 2.9 (24.8G): gopi87/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw-RPC-Part37",
                "Win: tools\\ds4\\start-ds4-1214-part39-win.ps1 -PartFrom 37",
                "     -ReserveMiB 750 -DraftVram 96 (-CopyGb 12 for GGUF)",
                "Q2:  tools/ds4/start-ds4-1214-q2kxl-1m-rpc37.sh 10.0.0.2:50052",
                "2.9: tools/ds4/start-ds4-1214-2.9bpw-1m-rpc37.sh 10.0.0.2:50052",
            ],
        ),
    ]
    cw3 = (vw - 36 - 28) / 3
    for i, (ct, col, lines) in enumerate(c3):
        cx3 = vx + 18 + i * (cw3 + 14)
        cy3 = vy + 60
        out.append(f'<rect x="{cx3:.1f}" y="{cy3}" width="{cw3:.1f}" height="200" rx="7" fill="{SUBCARD}" stroke="{GRID}"/>')
        out.append(f'<rect x="{cx3:.1f}" y="{cy3}" width="{cw3:.1f}" height="4" rx="2" fill="{col}"/>')
        out.append(f'<text x="{cx3 + 12:.1f}" y="{cy3 + 24}" class="h3" fill="{col}">{esc(ct)}</text>')
        for li, ln in enumerate(lines):
            cls = "mono" if i == 2 else "lbl"
            fs = ' style="font-size:8.6px"' if i == 2 and li < 2 else ""
            out.append(f'<text x="{cx3 + 12:.1f}" y="{cy3 + 48 + li * 25}" class="{cls}"{fs}>• {esc(ln)}</text>')

    out.extend(svg_footer(
        W, H,
        "Full logs & reproducible guide: docs/benchmarks/2026-12-30-ds4-rpc-rtx3080-and-tierA.md · docs/DS4-RPC-GUIDE.md · configs/ds4/maya-ds4-1214-ud-q2-k-xl-1m-rpc37.json",
    ))
    return "\n".join(out)


def main() -> None:
    os.makedirs(DOCS, exist_ok=True)
    files = {
        "ds4-quant-overview.svg": build_quant_overview(),
        "ds4-prefill-short-long.svg": build_prefill_scaling(),
        "ds4-q2kxl-evolution.svg": build_q2kxl_evolution(),
        "ds4-5gpu-rpc-benchmarks.svg": build_5gpu_rpc(),
    }
    for name, content in files.items():
        path = os.path.join(DOCS, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content + "\n")
        print(f"wrote {path} ({len(content):,} bytes)")


if __name__ == "__main__":
    main()
