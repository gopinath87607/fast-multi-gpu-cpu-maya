#!/usr/bin/env python3
"""Inspect a DeepSeek-V4.1-Flash DFly2 drafter GGUF (metadata/tensors; no weights loaded).

    python tools/ds4/dfly2_info.py /mnt/nvme/mxxm/DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf

The drafter is a dflash sidecar for DeepSeek-V4.1-Flash: 3 trunk-shaped stages reading target
layers 28/32/36, block size 6, mHC of 4, 128 experts with 3 active, no own KV cache, plus
fusion/correction tensors.  The target's embedding and output head are reused (not in this file).
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_gguf import Gguf  # noqa: E402


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    g = Gguf(Path(sys.argv[1]))
    kv = g.kv
    print("tensors:", len(g.tensors), "metadata:", len(kv))
    for key in (
        "general.architecture", "general.name", "dflash.kind", "dflash.block_count",
        "dflash.block_size", "dflash.embedding_length", "dflash.attention.head_count",
        "dflash.attention.head_count_kv", "dflash.attention.key_length",
        "dflash.attention.value_length", "dflash.attention.indexer.top_k",
        "dflash.attention.sliding_window", "dflash.target_kv_layers", "dflash.target_index_layers",
        "dflash.expert_count", "dflash.expert_used_count", "dflash.expert_feed_forward_length",
        "dflash.hyper_connection.count", "dflash.has_confidence_head",
        "dflash.attention.causal", "dflash.sample_from_anchor",
    ):
        if key in kv:
            print(f"  {key} = {kv[key]}")
    groups = collections.Counter()
    types = collections.Counter()
    for name, typ, dims, _off in g.tensors:
        stars = name.split(".")
        group = ".".join(stars[:2]) if name.startswith(("blk.", "corr.")) else stars[0]
        groups[group] += 1
        types[typ] += 1
    print("tensor groups:", dict(sorted(groups.items())))
    print("ggml types:", dict(sorted(types.items())), "(0=F32, 8=Q8_0, 30=BF16, 39=MXFP4)")
    print("non-expert tensors:")
    for name, typ, dims, _off in g.tensors:
        if not name.endswith(("_exps.weight",)):
            print(f"  {name:46s} type={typ:2d} dims={dims}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
