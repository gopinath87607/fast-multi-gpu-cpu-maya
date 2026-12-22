#!/usr/bin/env python3
"""Validate a DS4 DFly2 capture dump (M1: target picks + final-normed hidden).

    python tools/ds4/dfly2_dump.py /tmp/dfly2-dump.bin [--json out.json]

Layout written by the engine (little endian):
  magic[8]="DFLY2D1\\0"; u32 version=1, stages=3, dim, ix_topk, targets[3], reserved;
  i64 anchor, hidden_row, picks_row[3]; u32 npicks[3]; f32 prev_hidden[dim];
  for each stage: i32 picks[npicks[stage]].
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

MAGIC = b"DFLY2D1\x00"


def parse(path: Path) -> dict:
    b = path.read_bytes()
    off = 0
    def take(fmt: str):
        nonlocal off
        n = struct.calcsize(fmt)
        if off + n > len(b):
            raise SystemExit(f"{path}: cut short at byte {off}")
        v = struct.unpack_from(fmt, b, off)
        off += n
        return v
    magic = b[:8]
    off = 8
    if magic != MAGIC:
        raise SystemExit(f"{path}: bad magic {magic!r}")
    version, stages, dim, ix_topk = take("<4I")
    targets = take("<3I")
    (_reserved,) = take("<I")
    anchor, hidden_row = take("<2q")
    picks_row = take("<3q")
    npicks = take("<3I")
    prev_hidden = take(f"<{dim}f")
    picks = []
    for st in range(stages):
        picks.append(take(f"<{npicks[st]}i") if npicks[st] else ())
    if off != len(b):
        raise SystemExit(f"{path}: {len(b) - off} trailing bytes")
    return {"version": version, "stages": stages, "dim": dim, "ix_topk": ix_topk,
            "targets": targets, "anchor": anchor, "hidden_row": hidden_row,
            "picks_row": picks_row, "npicks": npicks, "prev_hidden": prev_hidden,
            "picks": picks}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dump")
    ap.add_argument("--json", help="write the parsed metadata (not the hidden/picks arrays)")
    a = ap.parse_args()
    d = parse(Path(a.dump))
    errs = []
    if d["version"] != 1:
        errs.append(f"version {d['version']} != 1")
    if d["stages"] != 3 or list(d["targets"]) != [28, 32, 36]:
        errs.append(f"stages/targets {d['stages']} / {d['targets']}")
    if d["anchor"] != d["hidden_row"] + 1:
        errs.append(f"anchor {d['anchor']} != hidden_row+1 ({d['hidden_row'] + 1})")
    for st in range(d["stages"]):
        row = d["picks_row"][st]
        exp = min(d["ix_topk"], row + 1)
        if row != d["hidden_row"]:
            errs.append(f"stage {st}: picks_row {row} != hidden_row {d['hidden_row']}")
        if d["npicks"][st] != exp:
            errs.append(f"stage {st}: npicks {d['npicks'][st]} != min(ix_topk, A) {exp}")
        ps = d["picks"][st]
        if len(ps) != d["npicks"][st]:
            errs.append(f"stage {st}: {len(ps)} picks != npicks {d['npicks'][st]}")
        if any(p < 0 or p > row for p in ps):
            errs.append(f"stage {st}: pick out of [0,{row}]")
        if len(set(ps)) != len(ps):
            errs.append(f"stage {st}: duplicate picks")
    h = d["prev_hidden"]
    if any(not math.isfinite(x) for x in h):
        errs.append("prev_hidden has non-finite values")
    rms = math.sqrt(sum(x * x for x in h) / max(1, len(h)))
    print(f"{a.dump}: anchor={d['anchor']} hidden_row={d['hidden_row']} targets={list(d['targets'])}")
    for st in range(d["stages"]):
        ps = d["picks"][st]
        print(f"  stage {st} target L{d['targets'][st]}: npicks={d['npicks'][st]} "
              f"picks range [{min(ps) if ps else '-'}, {max(ps) if ps else '-'}] picks_row={d['picks_row'][st]}")
    print(f"  prev_hidden: dim={d['dim']} rms={rms:.4f} min={min(h):.4f} max={max(h):.4f}")
    if errs:
        print("FAIL:")
        for e in errs:
            print("  -", e)
        return 1
    print("OK")
    if a.json:
        meta = {k: d[k] for k in ("version", "stages", "dim", "ix_topk", "targets", "anchor",
                                  "hidden_row", "picks_row", "npicks")}
        Path(a.json).write_text(json.dumps(meta, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
