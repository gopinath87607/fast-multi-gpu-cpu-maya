#!/usr/bin/env python3
"""Compare a DS4 DFly2 M3 probe dump against the NumPy DFly2 reference.

    python tools/ds4/dfly2_trace.py --gguf <dfly2.gguf> --dump-dir <probe dir> [--tol 0.05]

The probe directory is expected to contain meta.json plus raw little-endian arrays:
  meta.json: {"anchor_token": int, "anchor": int (optional), "positions": [6],
              "ctx": {"ctx_latent.0": ["f32",[n,512]], ...}, ...} or "arrays"/"keys" map.
  ctx_latent.{i}.f32  [nwin+npicks, 512]  (window rows then picked rows, as the stage reads them)
  ctx_index.{i}.i32   [6, K]              (reference ctx_index; or meta can say "build_index": true)
  prev_hidden.f32     [5120]
  anchor_emb.f32 / mask_emb.f32           (target embedding rows for the anchor and mask tokens)
  block_input.f32, attn_out.{i}.f32, ffn_out.{i}.f32, collapsed.{i}.f32,
  moe_picks.{i}.i32, draft_hidden.f32     (engine traces)

If ctx_index files are absent and meta says "build_index": true, it is built as
[0..nwin+npicks-1, nwin+npicks+0..5] for each of the 6 block queries (window + picks + block rows).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dfly2_ref as R  # noqa: E402


class EmbedRows:
    """Reference `embed` adapter for a probe dump: only anchor and mask rows are needed for M3."""

    def __init__(self, anchor_id, anchor_emb, mask_id, mask_emb):
        self.rows = {int(anchor_id): np.asarray(anchor_emb), int(mask_id): np.asarray(mask_emb)}

    def __getitem__(self, key):
        if np.isscalar(key):
            return self.rows[int(key)]
        return np.stack([self.rows[int(k)] for k in np.asarray(key).reshape(-1)])


DTYPES = {"f32": "float32", "f64": "float64", "i32": "int32", "i64": "int64", "u32": "uint32"}


def read_array(d: Path, name: str, dtype: str, shape):
    """Read name.f32 / name.i32, or a filename already including the extension (engine M3 meta keys)."""
    p = d / f"{name}.{dtype}" if not name.endswith((".f32", ".f64", ".i32", ".i64")) else d / name
    if not p.exists():
        p2 = d / name
        if p2.exists():
            p = p2
        else:
            raise SystemExit(f"{p}: missing")
    a = np.fromfile(p, dtype=np.dtype(DTYPES.get(dtype, dtype)))
    want = math.prod(shape) if shape else 1
    if a.size != want:
        raise SystemExit(f"{p}: {a.size} values, expected {want} for shape {shape}")
    return a.reshape(shape) if shape else a.reshape(())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--tol", type=float, default=0.05, help="max abs difference reported as failure")
    a = ap.parse_args()
    d = Path(a.dump_dir)
    meta = json.loads((d / "meta.json").read_text())
    keys = meta.get("keys") or meta.get("arrays") or {}
    def key_shape(name: str, dtype: str):
        for k in (f"{name}.{dtype}", name):
            if k in keys:
                return list(keys[k][1])
        return None
    def arr(name, dtype, shape=None):
        sh = list(shape) if shape is not None else key_shape(name, dtype)
        if sh is None:
            raise SystemExit(f"{name}: no shape in meta keys")
        return read_array(d, name, dtype, sh)

    for n in ("anchor_token", "positions", "prev_hidden"):
        if n in meta and n not in keys:
            pass
    anchor = int(meta["anchor_token"])
    positions = np.asarray(meta["positions"], dtype=np.int64)
    prev = arr("prev_hidden", "f32", [int(meta["dim"])])
    embed = EmbedRows(anchor, arr("anchor_emb", "f32", [int(meta["dim"])]),
                      int(meta.get("mask_token_id", meta.get("mask_id", 128799))),
                      arr("mask_emb", "f32", [int(meta["dim"])]))
    stages = int(meta.get("stages", 3))
    nwin = meta.get("nwin")
    npicks = meta.get("npicks")
    ctx_lat, ctx_idx = [], []
    for i in range(stages):
        lat = arr(f"ctx_latent.{i}", "f32")
        idx_name = f"ctx_index.{i}.i32"
        if (d / idx_name).exists() or idx_name in keys:
            idx = arr(f"ctx_index.{i}", "i32")
        elif meta.get("build_index", True):
            w = int(nwin[i]) if isinstance(nwin, list) else int(nwin)
            p = int(npicks[i]) if isinstance(npicks, list) else int(npicks)
            row = np.concatenate([np.arange(w + p, dtype=np.int32),
                                  w + p + np.arange(int(meta.get("block", 6)), dtype=np.int32)])
            idx = np.tile(row, (int(meta.get("block", 6)), 1))
        else:
            raise SystemExit(f"ctx_index.{i} missing and build_index false")
        ctx_lat.append(lat)
        ctx_idx.append(idx)
    inputs = {"anchor": anchor, "positions": positions, "prev_hidden": prev,
              "ctx_latent": ctx_lat, "ctx_index": ctx_idx}
    with R.GgufWeights(Path(a.gguf), dtype=np.float32) as w:
        args = R.gguf_args(w)
        if int(args["block"]) != int(meta.get("block", 6)):
            raise SystemExit(f"GGUF block {args['block']} != dump block {meta.get('block')}")
        w.set_cache_prefixes(())
        trace = {}
        h = R.draft(w, embed, inputs, args, R.rope_frequencies(args), trace)
        trace["draft_hidden"] = h
    # compare engine traces
    fails = []
    def cmp_float(name, ref):
        if not (d / f"{name}.f32").exists() and not (d / name).exists():
            print(f"  {name:16s} (engine trace absent)")
            return
        got = arr(name, "f32", list(ref.shape)).astype(np.float64)
        ref64 = np.asarray(ref, dtype=np.float64)
        diff = np.abs(got - ref64)
        mx = float(diff.max()) if diff.size else 0.0
        rms = float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0
        rrms = rms / max(1e-12, float(np.sqrt(np.mean(ref64 * ref64))))
        status = "OK" if mx <= a.tol or rrms <= 0.02 else "DIFF"
        if status == "DIFF":
            fails.append(name)
        print(f"  {name:16s} {status:4s} max_abs={mx:.4g} rms={rms:.4g} rel_rms={rrms:.4g} ref_rms={float(np.sqrt(np.mean(ref64*ref64))):.4g}")
    def cmp_int(name, ref):
        if not (d / f"{name}.i32").exists() and not (d / name).exists():
            print(f"  {name:16s} (engine trace absent)")
            return
        got = arr(name, "i32", list(np.asarray(ref).shape))
        ref = np.asarray(ref)
        same = np.array_equal(got, ref)
        print(f"  {name:16s} {'OK' if same else 'DIFF'} ({int((got==ref).sum())}/{ref.size} equal)")
        if not same:
            fails.append(name)
    print(f"reference draft on {d}: anchor={anchor} positions={positions.tolist()} stages={stages}")
    cmp_float("block_input", trace["block_input"])
    for i in range(stages):
        cmp_float(f"attn_out.{i}", trace[f"attn_out.{i}"])
        cmp_int(f"moe_picks.{i}", trace[f"moe_picks.{i}"])
        cmp_float(f"ffn_out.{i}", trace[f"ffn_out.{i}"])
        cmp_float(f"collapsed.{i}", trace[f"collapsed.{i}"])
    cmp_float("draft_hidden", trace["draft_hidden"])
    if fails:
        print("FAIL:", ", ".join(fails))
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
