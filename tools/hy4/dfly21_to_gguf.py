#!/usr/bin/env python3
"""Convert Tencent Hy4.1-flash's DFly2.1 safetensors shard (model-00132-of-00132.safetensors)
into a standalone Q8_0 GGUF drafter file (.dfly2) for tools/hy4/pack_gguf.py and maya-hy4.

Usage:
  python3 tools/hy4/dfly21_to_gguf.py \
      --in /mnt/nvme/Hy4.1-flash-abliterated-GGUF/dfly21_raw.safetensors \
      --out /mnt/nvme/Hy4.1-flash-abliterated-GGUF/dfly21-hy41-flash-q8_0.dfly2

Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import time
from pathlib import Path

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32

# GGUF metadata value types
T_UINT32 = 4
T_INT32 = 5
T_FLOAT32 = 6
T_BOOL = 7
T_STRING = 8
T_ARRAY = 9

# GGML tensor types
GGML_F32 = 0
GGML_Q8_0 = 8
GGML_BF16 = 30

PREFIX = "model.dfly_layers."
ARCH = "hy_v4_flash_dfly"


def bf16_bytes_to_f32(raw: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def quantize_q8_0(arr_f32: np.ndarray) -> bytes:
    """Vectorized exact GGML Q8_0 quantization: 32 values -> fp16 scale + 32 int8."""
    assert arr_f32.ndim == 2 and arr_f32.shape[1] % 32 == 0
    rows, cols = arr_f32.shape
    nb = cols // 32
    x = arr_f32.reshape(rows, nb, 32)
    amax = np.max(np.abs(x), axis=-1)  # [rows, nb]
    d = (amax / 127.0).astype(np.float32)
    inv = np.where(d > 0.0, 1.0 / d, 0.0).astype(np.float32)
    q = np.rint(x * inv[..., None]).clip(-127, 127).astype(np.int8)
    d16 = d.astype(np.float16).view(np.uint16)
    out = np.empty((rows, nb, 34), dtype=np.uint8)
    out[:, :, 0:2] = d16.view(np.uint8).reshape(rows, nb, 2)
    out[:, :, 2:34] = q.view(np.uint8)
    return out.tobytes()


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_kv(key: str, vtype: int, val) -> bytes:
    out = pack_str(key) + struct.pack("<I", vtype)
    if vtype == T_STRING:
        out += pack_str(val)
    elif vtype == T_UINT32:
        out += struct.pack("<I", int(val))
    elif vtype == T_INT32:
        out += struct.pack("<i", int(val))
    elif vtype == T_FLOAT32:
        out += struct.pack("<f", float(val))
    elif vtype == T_BOOL:
        out += struct.pack("<B", 1 if val else 0)
    elif vtype == T_ARRAY:
        elem_type, items = val
        out += struct.pack("<IQ", elem_type, len(items))
        for x in items:
            if elem_type == T_INT32:
                out += struct.pack("<i", int(x))
            elif elem_type == T_UINT32:
                out += struct.pack("<I", int(x))
            else:
                raise ValueError(f"unsupported array elem type {elem_type}")
    else:
        raise ValueError(f"unsupported kv type {vtype}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Path to Hy4.1-flash DFly2.1 safetensors shard")
    ap.add_argument("--out", required=True, help="Output .dfly2 GGUF path")
    ap.add_argument("--bf16", action="store_true", help="Keep 2D matrices in BF16 instead of Q8_0")
    args = ap.parse_args()

    t0 = time.time()
    inp = Path(args.inp)
    with open(inp, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        data_off = 8 + hlen

        keys = sorted(k for k in hdr if k.startswith(PREFIX))
        if len(keys) != 91:
            raise SystemExit(f"expected 91 {PREFIX}* tensors, got {len(keys)}")

        # Sanity-check expected DFly2.1 tensors
        for req in (
            "mtp_fusion.eh_proj.weight",
            "mtp_fusion.gate",
            "mtp_fusion.gate1",
            "mtp_fusion.gate2",
            "logit_correction.gate_proj.weight",
            "logit_correction.up_proj.weight",
            "logit_correction.down_proj.weight",
            "logit_correction.out_proj.weight",
            "logit_correction.slot_scale",
            "confidence_head.proj.weight",
            "confidence_head.proj.bias",
            "final_norm.weight",
        ):
            if PREFIX + req not in hdr:
                raise SystemExit(f"missing required DFly2.1 tensor: {PREFIX + req}")

        n_layers = sum(1 for k in keys if k.endswith(".input_layernorm.weight"))
        embed_len = int(hdr[PREFIX + "final_norm.weight"]["shape"][0])
        lc_rank = int(hdr[PREFIX + "logit_correction.down_proj.weight"]["shape"][0])
        lc_slots = int(hdr[PREFIX + "logit_correction.slot_scale"]["shape"][0])

        kvs = [
            ("general.type", T_STRING, "drafter"),
            ("general.architecture", T_STRING, ARCH),
            ("general.name", T_STRING, "Hy4.1-flash-DFly2.1"),
            (f"{ARCH}.block_count", T_UINT32, n_layers),
            (f"{ARCH}.embedding_length", T_UINT32, embed_len),
            (f"{ARCH}.attention.head_count", T_UINT32, 32),
            (f"{ARCH}.attention.q_lora_rank", T_UINT32, 1024),
            (f"{ARCH}.attention.kv_lora_rank", T_UINT32, 512),
            (f"{ARCH}.target_kv_layers", T_ARRAY, (T_INT32, [25, 29, 33, 37, 41])),
            (f"{ARCH}.target_index_layers", T_ARRAY, (T_INT32, [25, 29, 33, 37, 41])),
            (f"{ARCH}.mask_token_id", T_INT32, 120009),
            (f"{ARCH}.num_speculative_tokens", T_UINT32, lc_slots),
            (f"{ARCH}.mtp_fusion", T_STRING, "fuse012"),
            (f"{ARCH}.sample_from_anchor", T_BOOL, True),
            (f"{ARCH}.hidden_correction", T_BOOL, False),
            (f"{ARCH}.logit_correction", T_BOOL, True),
            (f"{ARCH}.logit_correction_rank", T_UINT32, lc_rank),
            (f"{ARCH}.logit_correction_num_slots", T_UINT32, lc_slots),
            (f"{ARCH}.confidence_head", T_BOOL, True),
        ]

        tensors_meta = []
        blobs = []
        cur_off = 0
        for k in keys:
            info = hdr[k]
            dtype = info["dtype"]
            shape = [int(x) for x in info["shape"]]
            off0, off1 = info["data_offsets"]
            f.seek(data_off + off0)
            raw = f.read(off1 - off0)
            if dtype == "BF16":
                arr = bf16_bytes_to_f32(raw).reshape(shape)
            elif dtype == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
            else:
                raise ValueError(f"{k}: unsupported dtype {dtype}")

            # 1D vectors & confidence_head.proj.weight [1, 3200] stay exact F32.
            is_mat = len(shape) == 2 and shape[0] > 1 and shape[1] >= 32 and (shape[1] % 32 == 0)
            if is_mat:
                gguf_dims = [shape[1], shape[0]]  # GGUF ne[0]=K (in), ne[1]=N (out)
                if args.bf16 and dtype == "BF16":
                    gtype = GGML_BF16
                    blob = raw
                else:
                    gtype = GGML_Q8_0
                    blob = quantize_q8_0(arr)
            else:
                gtype = GGML_F32
                flat = arr.reshape(-1)
                gguf_dims = [int(flat.size)]
                blob = flat.astype(np.float32).tobytes()

            pad = (-cur_off) % GGUF_ALIGN
            cur_off += pad
            tensors_meta.append((k, gguf_dims, gtype, cur_off))
            blobs.append((pad, blob))
            cur_off += len(blob)

    out_path = Path(args.out)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "wb") as out:
        out.write(GGUF_MAGIC)
        out.write(struct.pack("<IQQ", GGUF_VERSION, len(tensors_meta), len(kvs)))
        for k, vt, v in kvs:
            out.write(pack_kv(k, vt, v))
        for name, dims, gtype, toff in tensors_meta:
            out.write(pack_str(name))
            out.write(struct.pack("<I", len(dims)))
            for d in dims:
                out.write(struct.pack("<Q", int(d)))
            out.write(struct.pack("<IQ", gtype, toff))
        pos = out.tell()
        hpad = (-pos) % GGUF_ALIGN
        if hpad:
            out.write(b"\x00" * hpad)
        for pad, blob in blobs:
            if pad:
                out.write(b"\x00" * pad)
            out.write(blob)
    os.replace(tmp_path, out_path)
    dt = time.time() - t0
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB, {len(tensors_meta)} tensors, Q8_0={not args.bf16}) in {dt:.2f}s")


if __name__ == "__main__":
    main()
