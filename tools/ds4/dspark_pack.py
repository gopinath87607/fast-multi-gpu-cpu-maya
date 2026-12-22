#!/usr/bin/env python3
"""Replace a pack's 2-bit EXL3 DSpark drafter rows with a DSpark GGUF (e.g. MXFP4) without copying
target weights.

    python tools/ds4/dspark_pack.py --pack <pack dir> --dspark <dspark.gguf> --out <new pack dir>

The engine already reads GGUF-precision drafter tensors in a mixed pack (`mtp.0.attn.wq_a.weight`,
`mtp.*.ffn.experts.E.w*.weight`); this tool removes the pack's `mtp.*` rows, adds the DSpark GGUF
as one extra pack file, and writes the mapped rows from tools/ds4/drafter_from_gguf.py's manifest.
Used to test whether a higher-precision DSpark drafter (MXFP4, 8 GB) beats the 2-bit one while the
DFly2 port is in progress.
"""
from __future__ import annotations

import argparse
import math
import os
import pathlib
import re
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import drafter_from_gguf as dfg  # noqa: E402
from pack_gguf import LAYER, TYPES, Gguf  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", required=True, help="existing Maya pack directory")
    ap.add_argument("--dspark", required=True, help="DSpark GGUF (e.g. DeepSeek-V4.1-Flash-1214-DSpark-MXFP4.gguf)")
    ap.add_argument("--out", required=True, help="new pack directory")
    a = ap.parse_args()
    pack = pathlib.Path(a.pack).expanduser().resolve()
    gguf = pathlib.Path(a.dspark).expanduser().resolve()
    out = pathlib.Path(a.out).expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out}: output directory is not empty")
    if not (pack / "ds4.txt").is_file() or not (pack / "tensors.txt").is_file():
        raise SystemExit(f"{pack}: not a Maya pack")
    g = Gguf(gguf)
    kv = g.kv
    if kv.get("general.architecture") != "dflash" or kv.get("dflash.block_count") != 3:
        raise SystemExit("expected a 3-block DeepSeek-V4.1-Flash DSpark GGUF (dflash)")
    if kv.get("dflash.target_layers") != [37, 38, 39]:
        raise SystemExit("unexpected DSpark target layers (expected 37/38/39)")
    expert_count = int(kv["dflash.expert_count"])
    o_groups = int(kv["dflash.attention.output_group_count"])
    target = []
    covered = 0
    for name, typ, dims, relative in g.tensors:
        if typ not in TYPES:
            raise SystemExit(f"{name}: ggml type {typ} is not in pack_gguf.TYPES")
        tname, per, bpb = TYPES[typ]
        nel = math.prod(dims)
        if dims[0] % per:
            raise SystemExit(f"{name}: row {dims[0]} is not a whole {tname} block")
        nbytes = nel // per * bpb
        base = g.data_start + relative
        shape = list(reversed(dims))
        lm = re.fullmatch(r"blk\.(\d+)\.(.+)", name)
        if lm and int(lm.group(1)) < 3 and lm.group(2) in LAYER:
            dst = f"mtp.{lm.group(1)}.{LAYER[lm.group(2)]}"
            if dst.endswith(".attn.wo_a.slice"):
                if len(shape) != 2 or shape[0] % o_groups:
                    raise SystemExit(f"{name}: wo_a shape {shape} does not split in {o_groups} groups")
                part = nbytes // o_groups
                for gi in range(o_groups):
                    target.append((f"{dst}.{gi}.weight", tname, base + gi * part, part,
                                   [shape[0] // o_groups, shape[1]]))
                covered += 1
                continue
            if ".ffn.experts." in dst:
                if len(shape) != 3 or shape[0] != expert_count:
                    raise SystemExit(f"{name}: unexpected expert stack {shape}")
                part = nbytes // expert_count
                prefix, role = dst.rsplit(".", 1)
                for e in range(expert_count):
                    target.append((f"{prefix}.{e}.{role}.weight", tname, base + e * part, part, shape[1:]))
            else:
                target.append((dst, tname, base, nbytes, shape))
        elif name in dfg.SPECIAL:
            target.append((dfg.SPECIAL[name], tname, base, nbytes, shape))
        else:
            raise SystemExit(f"Unmapped DSpark tensor: {name}")
        covered += 1
    config = {
        "dspark_block_size": kv["dflash.block_size"],
        "dspark_noise_token_id": kv["tokenizer.ggml.mask_token_id"],
        "dspark_markov_rank": next(e[4][-1] for e in target if e[0] == "mtp.2.markov_head.embed.weight"),
        "dspark_n_routed_experts": expert_count,
        "dspark_num_experts_per_tok": kv["dflash.expert_used_count"],
        "dspark_target_layer_ids": kv["dflash.target_layers"],
    }
    target = [e for e in target if e[0].startswith("mtp.")]
    if not target:
        raise SystemExit("manifest had no mtp rows")

    ds4 = (pack / "ds4.txt").read_text(encoding="utf-8").splitlines()
    model_dir = None
    for line in ds4:
        if line.startswith("model_dir "):
            model_dir = pathlib.Path(line.split(" ", 1)[1]).expanduser().resolve()
    if model_dir is None:
        raise SystemExit(f"{pack}/ds4.txt: no model_dir")
    try:
        rel = gguf.relative_to(model_dir)
    except ValueError:
        rel = pathlib.PurePath(os.path.relpath(gguf, model_dir))
    rel_s = str(rel).replace(os.sep, "/")
    if " " in rel_s:
        raise SystemExit(f"{gguf}: path relative to model_dir contains whitespace")

    tlines = (pack / "tensors.txt").read_text(encoding="utf-8").splitlines()
    file_count = 0
    kept = []
    removed = 0
    for line in tlines:
        if line.startswith("file "):
            file_count = max(file_count, int(line.split(" ", 2)[1]) + 1)
            kept.append(line)
        elif line.startswith("t mtp."):
            removed += 1
        else:
            kept.append(line)
    dspark_file = file_count

    out.mkdir(parents=True, exist_ok=True)
    for name in ("ds4.txt", "tensors.txt", "engram.bin"):
        shutil.copy2(pack / name, out / name)
    tok = pack / "tokenizer"
    if tok.is_dir():
        shutil.copytree(tok, out / "tokenizer")

    with (out / "ds4.txt").open("a", encoding="utf-8") as f:
        for k, v in config.items():
            if isinstance(v, list):
                v = ",".join(str(x) for x in v)
            f.write(f"{k} {v}\n")
        f.write(f"dspark.file {rel_s}\n")
    with (out / "tensors.txt").open("w", encoding="utf-8") as f:
        for line in kept:
            f.write(line + "\n")
        f.write(f"file {dspark_file} {rel_s}\n")
        for name, dt, off, nb, shape in target:
            f.write(f"t {name} {dt} {dspark_file} {off} {nb} {' '.join(map(str, shape))}\n")
    last = max(e[2] + e[3] for e in target)
    print(f"wrote {out}: replaced {removed} EXL3 mtp rows with {len(target)} GGUF-precision rows; "
          f"file {dspark_file}={rel_s}; covered {covered} GGUF tensors; endpoint {last}/{gguf.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
