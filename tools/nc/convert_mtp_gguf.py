#!/usr/bin/env python3
"""Create standalone Strata MTP GGUF variants from the converted MTP safetensors.

Variants: bf16, q8 (Q8_0), q4 (Q4_K).
Tensor names match the MTP safetensors head; routed experts are stored as two
stacked GGUF tensors:
  mtp_layers.0.ffn_up_exps.weight   ne=(1536, 7168, 512)
  mtp_layers.0.ffn_down_exps.weight ne=(7168, 1536, 512)

Q8_0 / Q4_K quantization uses libggml's ggml_quantize_chunk() via ctypes so the
block layout matches llama.cpp exactly (set --ggml-lib or GGML_LIB to libggml.so).

Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
"""
import argparse
import ctypes
import hashlib
import json
import mmap
import multiprocessing as mp
import os
import pathlib
import struct
import sys
import time

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32
UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)
GGML_F32, GGML_F16, GGML_BF16, GGML_Q8_0, GGML_Q4_K = 0, 1, 30, 8, 12

_NP_VALUE_DTYPE = {
    UINT8: "<u1", INT8: "<i1", UINT16: "<u2", INT16: "<i2",
    UINT32: "<u4", INT32: "<i4", FLOAT32: "<f4", BOOL: "<u1",
    UINT64: "<u8", INT64: "<i8", FLOAT64: "<f8",
}

SOURCE = pathlib.Path("/mnt/nvme/T-NemoChonk-Flash-422B-MTP/model.safetensors")
OUT_DIR = pathlib.Path("/mnt/nvme/T-NemoChonk-Flash-422B-MTP-GGUF")
GGML_LIB = os.environ.get("GGML_LIB", "/home/gopi/llama.cpp/build/bin/libggml.so")

# Globals shared with fork workers.
_SRC_FD = -1
_SRC_DATA_START = 0
_HDR = {}
_OUT_FD = -1
_VARIANT = "bf16"
_UP_BASE = 0
_DOWN_BASE = 0
_UP_EXP_BYTES = 0
_DOWN_EXP_BYTES = 0
_LIB = None
_QFN = None

# OCP MXFP4 E2M1 LUT
_MX_LUT = np.array([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
], dtype=np.float32)


def align_up(n, a=GGUF_ALIGNMENT):
    return n + (-n % a)


def enc_str(s):
    b = s.encode("utf-8") if isinstance(s, str) else bytes(s)
    return struct.pack("<Q", len(b)) + b


def read_meta():
    global _SRC_FD, _SRC_DATA_START, _HDR
    _SRC_FD = os.open(str(SOURCE), os.O_RDONLY)
    n = struct.unpack("<Q", os.pread(_SRC_FD, 8, 0))[0]
    _HDR = json.loads(os.pread(_SRC_FD, n, 8).decode("utf-8"))
    _SRC_DATA_START = 8 + n


def read_src(name):
    t = _HDR[name]
    a, b = t["data_offsets"]
    n = b - a
    buf = bytearray()
    off = _SRC_DATA_START + a
    while len(buf) < n:
        chunk = os.pread(_SRC_FD, n - len(buf), off + len(buf))
        if not chunk:
            raise RuntimeError("short read " + name)
        buf.extend(chunk)
    return bytes(buf)


def bf16_to_f32(arr_u16):
    u = arr_u16.astype(np.uint32) << 16
    return u.view(np.float32).copy()


def f32_to_bf16(arr_f32):
    a = np.ascontiguousarray(arr_f32, dtype=np.float32)
    u = a.view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFFFFFF
    return (u >> 16).astype(np.uint16)


def e8m0_to_f32(scale_u8):
    # byte 0 -> 0.0; otherwise 2^(byte-127)
    u = (scale_u8.astype(np.uint32) << 23)
    out = u.view(np.float32).copy()
    out[scale_u8 == 0] = 0.0
    return out


def dequant_ocp_mxfp4(raw_u8, scale_u8, rows, K):
    raw = np.frombuffer(raw_u8, dtype=np.uint8).reshape(rows, K // 2)
    sc = np.frombuffer(scale_u8, dtype=np.uint8).reshape(rows, K // 32)
    codes = np.empty((rows, K), dtype=np.uint8)
    codes[:, 0::2] = raw & 0x0F
    codes[:, 1::2] = (raw >> 4) & 0x0F
    vals = _MX_LUT[codes].reshape(rows, K // 32, 32)
    scf = e8m0_to_f32(sc)
    vals *= scf[:, :, None]
    return vals.reshape(rows, K).astype(np.float32, copy=False)


def load_lib():
    global _LIB, _QFN
    if _QFN is not None:
        return
    lib = ctypes.CDLL(GGML_LIB)
    fn = lib.ggml_quantize_chunk
    fn.restype = ctypes.c_size_t
    fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                   ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    _LIB = lib
    _QFN = fn


def quantize_matrix(f32_contig, rows, K, variant):
    """Return bytes for rows x K matrix in requested GGUF storage type."""
    a = np.ascontiguousarray(f32_contig, dtype=np.float32)
    if a.shape != (rows, K):
        raise ValueError(f"shape mismatch {a.shape} != {(rows, K)}")
    if variant == "bf16":
        return f32_to_bf16(a).tobytes()
    if variant == "q8":
        tid, bs, ts = GGML_Q8_0, 32, 34
    elif variant == "q4":
        tid, bs, ts = GGML_Q4_K, 256, 144
    else:
        raise ValueError(variant)
    if K % bs != 0:
        raise ValueError(f"K={K} not divisible by {bs} for {variant}")
    out = np.empty((rows * (K // bs) * ts), dtype=np.uint8)
    load_lib()
    got = _QFN(tid, a.ctypes.data, out.ctypes.data, 0, rows, K, None)
    if got != out.nbytes:
        raise RuntimeError(f"ggml_quantize_chunk {variant} returned {got} != {out.nbytes}")
    return out.tobytes()


def expert_worker(args):
    global _LIB, _QFN
    e0, e1 = args
    load_lib()
    ep = "mtp_layers.0.experts."
    t0 = time.time()
    for e in range(e0, e1):
        # W1: [I=7168, L=1536]
        raw = read_src(f"{ep}{e}.w1.weight")
        sc = read_src(f"{ep}{e}.w1.weight_scale")
        vals = dequant_ocp_mxfp4(raw, sc, 7168, 1536)
        b1 = quantize_matrix(vals, 7168, 1536, _VARIANT)
        del vals
        os.pwrite(_OUT_FD, b1, _UP_BASE + e * _UP_EXP_BYTES)
        del b1
        # W2: [L=1536, I=7168]
        raw = read_src(f"{ep}{e}.w2.weight")
        sc = read_src(f"{ep}{e}.w2.weight_scale")
        vals = dequant_ocp_mxfp4(raw, sc, 1536, 7168)
        b2 = quantize_matrix(vals, 1536, 7168, _VARIANT)
        del vals
        os.pwrite(_OUT_FD, b2, _DOWN_BASE + e * _DOWN_EXP_BYTES)
        del b2
    return (e0, e1, time.time() - t0)


def encode_kv(key, vtype, value, subtype=None):
    out = [enc_str(key), struct.pack("<I", vtype)]
    if vtype == ARRAY:
        vals = list(value)
        out.append(struct.pack("<IQ", subtype, len(vals)))
        if subtype == STRING:
            out.extend(enc_str(str(s)) for s in vals)
        elif vals:
            out.append(np.asarray(vals, dtype=_NP_VALUE_DTYPE[subtype]).tobytes())
    elif vtype == STRING:
        out.append(enc_str(str(value)))
    else:
        out.append(np.asarray(value, dtype=_NP_VALUE_DTYPE[vtype]).tobytes())
    return b"".join(out)


def build_specs(variant):
    """Return (kv_list, tensor_specs); tensor_specs are (name, ne, tid, nbytes, kind)."""
    # Determine list of non-expert tensors from safetensors header.
    names = [k for k in _HDR if k != "__metadata__" and ".experts." not in k]
    # Preserve stable order: bigger/known scalar first etc; order doesn't matter except deterministic.
    scalar_names = [
        "mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_linear.weight", "mtp_norm.weight",
        "mtp_layers.0.attention_norm.weight", "mtp_layers.0.ffn_norm.weight",
    ]
    ordered = [n for n in scalar_names if n in names] + sorted(n for n in names if n not in scalar_names)
    specs = []
    for name in ordered:
        t = _HDR[name]
        dt = t["dtype"]
        shp = list(t["shape"])
        ne = tuple(reversed(shp))
        if dt == "F32":
            specs.append((name, ne, GGML_F32, int(t["data_offsets"][1] - t["data_offsets"][0]), "f32"))
        elif dt == "BF16":
            if len(shp) <= 1:
                specs.append((name, ne, GGML_BF16, int(t["data_offsets"][1] - t["data_offsets"][0]), "bf16"))
            else:
                # 2D matrix quantized per variant
                N, K = shp
                if variant == "bf16":
                    tid, nbytes = GGML_BF16, N * K * 2
                elif variant == "q8":
                    tid, nbytes = GGML_Q8_0, N * (K // 32) * 34
                elif variant == "q4":
                    tid, nbytes = GGML_Q4_K, N * (K // 256) * 144
                else:
                    raise ValueError(variant)
                specs.append((name, (K, N), tid, nbytes, "matrix"))
        else:
            raise ValueError(f"unsupported dtype {dt} for {name}")

    # Stacked routed experts from 512 per-expert MXFP4 tensors.
    I, L, E = 7168, 1536, 512
    if variant == "bf16":
        up_tid, down_tid = GGML_BF16, GGML_BF16
        up_eb, down_eb = I * L * 2, L * I * 2
    elif variant == "q8":
        up_tid, down_tid = GGML_Q8_0, GGML_Q8_0
        up_eb, down_eb = I * (L // 32) * 34, L * (I // 32) * 34
    elif variant == "q4":
        up_tid, down_tid = GGML_Q4_K, GGML_Q4_K
        up_eb, down_eb = I * (L // 256) * 144, L * (I // 256) * 144
    else:
        raise ValueError(variant)
    specs.append(("mtp_layers.0.ffn_up_exps.weight", (L, I, E), up_tid, up_eb * E, "up"))
    specs.append(("mtp_layers.0.ffn_down_exps.weight", (I, L, E), down_tid, down_eb * E, "down"))

    file_type = {"bf16": 32, "q8": 7, "q4": 15}[variant]
    kv = [
        ("general.architecture", STRING, "mistral-large5", None),
        ("general.type", STRING, "mtp", None),
        ("general.name", STRING, f"T-NemoChonk-Flash-422B-A24B-Preview MTP Head ({variant.upper()})", None),
        ("general.basename", STRING, f"T-NemoChonk-Flash-422B-MTP-{ {'bf16':'BF16','q8':'Q8_0','q4':'Q4_K'}[variant] }", None),
        ("general.file_type", UINT32, file_type, None),
        ("general.quantization_version", UINT32, 2, None),
        ("general.description", STRING, "Standalone Mistral Large 5 / NemoChonk Flash-422B MTP head for Strata --mtp-dir", None),
        ("strata.mtp.format", STRING, "standalone-gguf-v1", None),
        ("strata.mtp.variant", STRING, variant, None),
        ("strata.mtp.source_repo", STRING, "mlx-community/NemoChonk-Flash-422B-A24B-Preview-oQ4e-mtp", None),
        ("strata.mtp.source_revision", STRING, "c01ffa8780a21de45346f751bc9891bbb5cd7842", None),
        ("strata.mtp.hidden_size", UINT32, 5632, None),
        ("strata.mtp.latent_size", UINT32, L, None),
        ("strata.mtp.intermediate_size", UINT32, I, None),
        ("strata.mtp.expert_count", UINT32, E, None),
        ("strata.mtp.expert_used_count", UINT32, 10, None),
        ("strata.mtp.license", STRING, "Mistral 5 Ecosystem Open-Weight License", None),
        ("strata.mtp.credit", STRING, "Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya", None),
    ]
    return kv, specs


def write_variant(variant, out_path, workers):
    global _SRC_FD, _SRC_DATA_START, _HDR, _OUT_FD, _VARIANT, _UP_BASE, _DOWN_BASE, _UP_EXP_BYTES, _DOWN_EXP_BYTES
    t_start = time.time()
    read_meta()
    _VARIANT = variant
    kv, specs = build_specs(variant)
    # encode header with relative offsets
    hparts = [GGUF_MAGIC, struct.pack("<IQQ", GGUF_VERSION, len(specs), len(kv))]
    hparts.extend(encode_kv(*x) for x in kv)
    off = 0
    abs_specs = []
    for name, ne, tid, nb, kind in specs:
        hparts.append(enc_str(name))
        hparts.append(struct.pack(f"<I{len(ne)}Q", len(ne), *ne))
        hparts.append(struct.pack("<IQ", tid, off))
        abs_specs.append((name, ne, tid, nb, kind, off))
        off += align_up(nb, GGUF_ALIGNMENT)
    meta = b"".join(hparts)
    data_start = align_up(len(meta), GGUF_ALIGNMENT)
    total_size = data_start + off
    print(f"[{variant}] header={len(meta)} data_start={data_start} data={off} total={total_size} ({total_size/1e9:.3f} GB)", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    # Preallocate and write header.
    fd = os.open(str(tmp_path), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(fd, total_size)
        os.pwrite(fd, meta, 0)
        if data_start > len(meta):
            os.pwrite(fd, b"\0" * (data_start - len(meta)), len(meta))
        _OUT_FD = fd
        # Locate stack offsets.
        by_name = {s[0]: s for s in abs_specs}
        up_spec = by_name["mtp_layers.0.ffn_up_exps.weight"]
        down_spec = by_name["mtp_layers.0.ffn_down_exps.weight"]
        _UP_BASE = data_start + up_spec[5]
        _DOWN_BASE = data_start + down_spec[5]
        _UP_EXP_BYTES = up_spec[3] // 512
        _DOWN_EXP_BYTES = down_spec[3] // 512

        # Dense/small tensors.
        for idx, (name, ne, tid, nb, kind, rel_off) in enumerate(abs_specs):
            abs_off = data_start + rel_off
            if kind == "f32":
                raw = read_src(name)
                if len(raw) != nb:
                    raise RuntimeError(f"{name} size mismatch {len(raw)} != {nb}")
                os.pwrite(fd, raw, abs_off)
            elif kind == "bf16":
                raw = read_src(name)
                if len(raw) != nb:
                    raise RuntimeError(f"{name} size mismatch {len(raw)} != {nb}")
                os.pwrite(fd, raw, abs_off)
            elif kind == "matrix":
                N, K = _HDR[name]["shape"]
                raw = read_src(name)
                if variant == "bf16":
                    # exact source BF16 bytes
                    if len(raw) != nb:
                        raise RuntimeError(f"{name} size mismatch")
                    os.pwrite(fd, raw, abs_off)
                else:
                    u = np.frombuffer(raw, dtype="<u2").reshape(N, K)
                    f32 = bf16_to_f32(u)
                    q = quantize_matrix(f32, N, K, variant)
                    if len(q) != nb:
                        raise RuntimeError(f"{name} quantized size {len(q)} != {nb}")
                    os.pwrite(fd, q, abs_off)
                    del f32, q
            elif kind in ("up", "down"):
                continue
            else:
                raise RuntimeError(kind)
            if (idx + 1) % 10 == 0 or idx + 1 == len(abs_specs):
                print(f"[{variant}] dense {idx+1}/{len(abs_specs)} {name} ({time.time()-t_start:.1f}s)", flush=True)

        # Experts in parallel.
        chunk = max(1, (512 + workers - 1) // workers)
        tasks = [(e, min(512, e + chunk)) for e in range(0, 512, chunk)]
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=workers) as pool:
            done = 0
            for e0, e1, dt in pool.imap_unordered(expert_worker, tasks):
                done += e1 - e0
                print(f"[{variant}] experts {done}/512 (chunk {e0}-{e1-1} {dt:.1f}s, elapsed {time.time()-t_start:.1f}s)", flush=True)
        os.fsync(fd)
    finally:
        os.close(fd)
        _OUT_FD = -1
    os.replace(tmp_path, out_path)
    # SHA256
    h = hashlib.sha256()
    with open(out_path, "rb") as f:
        while True:
            b = f.read(64 << 20)
            if not b:
                break
            h.update(b)
    print(f"[{variant}] DONE {out_path} size={os.path.getsize(out_path)} sha256={h.hexdigest()} elapsed={time.time()-t_start:.1f}s", flush=True)
    return h.hexdigest()


def main():
    global SOURCE, OUT_DIR, GGML_LIB
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default=str(SOURCE), help="converted MTP model.safetensors")
    ap.add_argument("--variant", choices=["bf16", "q8", "q4", "all"], default="all")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ggml-lib", default=GGML_LIB, help="path to libggml.so (for Q8_0/Q4_K)")
    args = ap.parse_args()
    SOURCE = pathlib.Path(args.source)
    GGML_LIB = args.ggml_lib
    out_dir = pathlib.Path(args.out_dir)
    variants = ["bf16", "q8", "q4"] if args.variant == "all" else [args.variant]
    names = {"bf16": "T-NemoChonk-Flash-422B-MTP-BF16.gguf",
             "q8": "T-NemoChonk-Flash-422B-MTP-Q8_0.gguf",
             "q4": "T-NemoChonk-Flash-422B-MTP-Q4_K.gguf"}
    for v in variants:
        path = out_dir / names[v]
        sha = write_variant(v, path, args.workers)
        print(f"SHA256 {path.name} {sha}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
