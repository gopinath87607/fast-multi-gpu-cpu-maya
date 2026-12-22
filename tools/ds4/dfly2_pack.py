#!/usr/bin/env python3
"""Add a DFly2 drafter GGUF to a copy of an existing Maya pack.

    python tools/ds4/dfly2_pack.py --pack <pack dir> --dfly2 <dfly2.gguf> --out <new pack dir>

The target pack stays untouched.  The new pack has the same target tensors and model_dir, plus
`dfly2.*` tensor rows pointing into the DFly2 GGUF (which is opened as an extra pack file) and
`dfly2.*` config keys from its metadata.  The engine's existing Pack loader reads the rows and
the DFly2 draft path can consume them; no target weights are copied.

The DFly2 GGUF is Q8_0/F32/BF16/MXFP4 (GGUF types 8, 0, 30, 39).  Rows use the same dtype names
as tools/ds4/pack_gguf.py; shape is torch order (reversed from ggml); expert stacks stay 3-D
[n_experts, out, in] under their GGUF names.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pack_gguf import LAYER, TYPES, Gguf  # noqa: E402

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", required=True, help="existing Maya pack directory (ds4.txt/tensors.txt/engram.bin)")
    ap.add_argument("--dfly2", required=True, help="DFly2 drafter GGUF (e.g. DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf)")
    ap.add_argument("--out", required=True, help="new pack directory (must not exist or be empty)")
    a = ap.parse_args()
    pack = pathlib.Path(a.pack).expanduser().resolve()
    gguf = pathlib.Path(a.dfly2).expanduser().resolve()
    out = pathlib.Path(a.out).expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out}: output directory is not empty")
    if not (pack / "ds4.txt").is_file() or not (pack / "tensors.txt").is_file():
        raise SystemExit(f"{pack}: not a Maya pack")
    g = Gguf(gguf)
    kv = g.kv
    if kv.get("general.architecture") != "dflash" or kv.get("dflash.kind") != "dfly2":
        raise SystemExit("expected a DeepSeek-V4.1-Flash DFly2 drafter (dflash.kind dfly2)")
    if kv.get("dflash.block_count") != 3 or kv.get("dflash.block_size") != 6:
        raise SystemExit("unexpected DFly2 geometry (expected 3 stages, block 6)")
    if kv.get("dflash.target_kv_layers") != [28, 32, 36] or kv.get("dflash.target_index_layers") != [28, 32, 36]:
        raise SystemExit("unexpected DFly2 target layers (expected 28/32/36)")

    # model_dir is where the pack's files are resolved; keep it, and reference the DFly2 GGUF relative to it.
    model_dir = None
    ds4 = (pack / "ds4.txt").read_text(encoding="utf-8").splitlines()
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

    # existing tensor rows and file count
    tlines = (pack / "tensors.txt").read_text(encoding="utf-8").splitlines()
    file_count = 0
    for line in tlines:
        if line.startswith("file "):
            file_count = max(file_count, int(line.split(" ", 2)[1]) + 1)
    df_file = file_count

    rows = []
    for name, typ, dims, off in g.tensors:
        if typ not in TYPES:
            raise SystemExit(f"{name}: ggml type {typ} is not in pack_gguf.TYPES")
        tname, per, bpb = TYPES[typ]
        nel = 1
        for d in dims:
            nel *= d
        if dims[0] % per:
            raise SystemExit(f"{name}: row length {dims[0]} is not a whole {tname} block")
        nbytes = nel // per * bpb
        shape = list(reversed(dims))   # torch order
        base_off = g.data_start + off
        m = re.fullmatch(r"blk\.(\d+)\.(.+)", name)
        if m and m.group(2) in LAYER:
            stage, role = m.group(1), LAYER[m.group(2)]
            if role.endswith("attn.wo_a.slice"):
                groups = int(kv["dflash.attention.output_group_count"])
                if len(shape) != 2 or shape[0] % groups:
                    raise SystemExit(f"{name}: wo_a shape {shape} does not split in {groups} groups")
                part = nbytes // groups
                for gi in range(groups):
                    rows.append((f"dfly2.stage.{stage}.{role}.{gi}.weight", tname, df_file,
                                 base_off + gi * part, part, [shape[0] // groups, shape[1]]))
            elif role.startswith("ffn.experts."):
                if len(shape) != 3 or shape[0] != int(kv["dflash.expert_count"]):
                    raise SystemExit(f"{name}: expected [n_experts, out, in], got {shape}")
                n_exp = shape[0]
                if nbytes % n_exp:
                    raise SystemExit(f"{name}: expert bytes do not divide evenly")
                part = nbytes // n_exp
                prefix, erole = role.rsplit(".", 1)
                for e in range(n_exp):
                    rows.append((f"dfly2.stage.{stage}.{prefix}.{e}.{erole}.weight", tname,
                                 df_file, base_off + e * part, part, shape[1:]))
            else:
                rows.append((f"dfly2.stage.{stage}.{role}", tname, df_file, base_off, nbytes, shape))
        elif m:
            rows.append((f"dfly2.stage.{m.group(1)}.{m.group(2)}", tname, df_file, base_off, nbytes, shape))
        else:
            rows.append((f"dfly2.{name}", tname, df_file, base_off, nbytes, shape))

    out.mkdir(parents=True, exist_ok=True)
    # copy the small target-pack metadata (reference the target shards by the original model_dir)
    for name in ("ds4.txt", "tensors.txt", "engram.bin"):
        shutil.copy2(pack / name, out / name)
    tok = pack / "tokenizer"
    if tok.is_dir():
        shutil.copytree(tok, out / "tokenizer")
    # append DFly2 metadata and rows
    with (out / "ds4.txt").open("a", encoding="utf-8") as f:
        for k, v in sorted(kv.items()):
            if not k.startswith("dflash."):
                continue
            if isinstance(v, list):
                v = ",".join(str(x) for x in v)
            elif isinstance(v, bool):
                v = int(v)
            f.write(f"dfly2.{k[len('dflash.'):]} {v}\n")
        f.write(f"dfly2.source {rel_s}\n")
        f.write(f"dfly2.file {rel_s}\n")
        if "tokenizer.ggml.mask_token_id" in kv:
            f.write(f"dfly2.mask_token_id {int(kv['tokenizer.ggml.mask_token_id'])}\n")
    with (out / "tensors.txt").open("a", encoding="utf-8") as f:
        f.write(f"file {df_file} {rel_s}\n")
        for name, dt, fi, off, nb, shape in rows:
            f.write(f"t {name} {dt} {fi} {off} {nb} {' '.join(map(str, shape))}\n")
    print(f"wrote {out}: {len(rows)} dfly2 rows (expert stacks split) + {file_count} target files; "
          f"dfly2 file {df_file} = {rel_s}")
    print("config: block=%d target_kv=%s target_index=%s" % (
        kv["dflash.block_size"], kv["dflash.target_kv_layers"], kv["dflash.target_index_layers"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
