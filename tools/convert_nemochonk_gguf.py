#!/usr/bin/env python3
"""Convert a NemoChonk-Nano-95B-A7B-Preview HuggingFace safetensors directory
into lossless Maya-L GGUF (MXFP4 routed experts + BF16 dense/MTP) and BF16 mmproj GGUF.

Safetensors source files are opened strictly read-only and never modified or removed.
"""
from __future__ import annotations

import argparse
import base64
import json
import mmap
import os
import pathlib
import struct
import sys
import time
from typing import Callable, Iterable

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32
GGML_MAX_NAME = 64

UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)

_NP_VALUE_DTYPE = {
    UINT8: "<u1", INT8: "<i1", UINT16: "<u2", INT16: "<i2",
    UINT32: "<u4", INT32: "<i4", FLOAT32: "<f4", BOOL: "<u1",
    UINT64: "<u8", INT64: "<i8", FLOAT64: "<f8",
}

GGML_F32 = 0
GGML_F16 = 1
GGML_BF16 = 30
GGML_MXFP4 = 39

GGML_TRAITS = {
    GGML_F32: ("F32", 1, 4),
    GGML_F16: ("F16", 1, 2),
    GGML_BF16: ("BF16", 1, 2),
    GGML_MXFP4: ("MXFP4", 32, 17),
}


def align_up(n: int, alignment: int = GGUF_ALIGNMENT) -> int:
    return n + (-n % alignment)


def encode_str(s: str | bytes) -> bytes:
    raw = s.encode("utf-8") if isinstance(s, str) else bytes(s)
    return struct.pack("<Q", len(raw)) + raw


def tensor_nbytes(ne: tuple[int, ...], tid: int) -> int:
    _, blck, tsize = GGML_TRAITS[tid]
    if not ne or ne[0] % blck != 0:
        raise ValueError(f"ne[0] of {ne} not divisible by {blck} for type {tid}")
    elems = 1
    for d in ne:
        elems *= d
    return (elems // blck) * tsize


class StreamingGGUFWriter:
    """Writes GGUF v3 headers upfront, then streams tensor payloads directly to disk."""

    def __init__(self, alignment: int = GGUF_ALIGNMENT):
        self.alignment = alignment
        self.kv: list[tuple[str, int, object, int | None]] = []
        self._keys: set[str] = set()
        self.tensors: list[tuple[str, tuple[int, ...], int, int, Callable[[object], int]]] = []
        self._names: set[str] = set()

    def add(self, key: str, value: object, vtype: int, subtype: int | None = None) -> None:
        if key in self._keys:
            raise ValueError(f"duplicate GGUF key: {key}")
        self._keys.add(key)
        self.kv.append((key, vtype, value, subtype))

    def add_uint32(self, k: str, v: int) -> None: self.add(k, int(v), UINT32)
    def add_int32(self, k: str, v: int) -> None: self.add(k, int(v), INT32)
    def add_float32(self, k: str, v: float) -> None: self.add(k, float(v), FLOAT32)
    def add_bool(self, k: str, v: bool) -> None: self.add(k, bool(v), BOOL)
    def add_string(self, k: str, v: str) -> None: self.add(k, str(v), STRING)
    def add_array(self, k: str, v: Iterable[object], subtype: int) -> None: self.add(k, list(v), ARRAY, subtype)

    def add_tensor_fn(self, name: str, ne: tuple[int, ...], tid: int,
                      writer_fn: Callable[[object], int]) -> None:
        if len(name.encode("utf-8")) >= GGML_MAX_NAME:
            raise ValueError(f"tensor name exceeds 63 bytes: {name!r}")
        if name in self._names:
            raise ValueError(f"duplicate tensor: {name!r}")
        nb = tensor_nbytes(ne, tid)
        self._names.add(name)
        self.tensors.append((name, ne, tid, nb, writer_fn))

    def add_bytes(self, name: str, ne: tuple[int, ...], tid: int, data_bytes: bytes | bytearray) -> None:
        buf = bytes(data_bytes)
        if len(buf) != tensor_nbytes(ne, tid):
            raise ValueError(f"{name}: expected {tensor_nbytes(ne, tid)} bytes, got {len(buf)}")
        self.add_tensor_fn(name, ne, tid, lambda f, b=buf: (f.write(b), len(b))[1])

    def _encode_kv(self, key: str, vtype: int, value: object, subtype: int | None) -> bytes:
        out = [encode_str(key), struct.pack("<I", vtype)]
        if vtype == ARRAY:
            vals = list(value)  # type: ignore[arg-type]
            out.append(struct.pack("<IQ", subtype, len(vals)))
            if subtype == STRING:
                out.extend(encode_str(str(s)) for s in vals)
            elif vals:
                out.append(np.asarray(vals, dtype=_NP_VALUE_DTYPE[subtype]).tobytes())  # type: ignore[index]
        elif vtype == STRING:
            out.append(encode_str(str(value)))
        else:
            out.append(np.asarray(value, dtype=_NP_VALUE_DTYPE[vtype]).tobytes())
        return b"".join(out)

    def total_bytes(self) -> int:
        hdr = [GGUF_MAGIC, struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.kv))]
        hdr.extend(self._encode_kv(*kv) for kv in self.kv)
        off = 0
        for name, ne, tid, nb, _ in self.tensors:
            hdr.append(encode_str(name))
            hdr.append(struct.pack(f"<I{len(ne)}Q", len(ne), *ne))
            hdr.append(struct.pack("<IQ", tid, off))
            off += align_up(nb, self.alignment)
        meta_len = sum(len(x) for x in hdr)
        return align_up(meta_len, self.alignment) + off

    def write(self, path: pathlib.Path, dry_run: bool = False) -> int:
        parts = [GGUF_MAGIC, struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.kv))]
        parts.extend(self._encode_kv(*kv) for kv in self.kv)
        off = 0
        for name, ne, tid, nb, _ in self.tensors:
            parts.append(encode_str(name))
            parts.append(struct.pack(f"<I{len(ne)}Q", len(ne), *ne))
            parts.append(struct.pack("<IQ", tid, off))
            off += align_up(nb, self.alignment)
        meta = b"".join(parts)
        total_est = align_up(len(meta), self.alignment) + off
        if dry_run:
            return total_est

        tmp = path.with_suffix(path.suffix + ".tmp")
        t0 = time.time()
        with open(tmp, "wb", buffering=16 * 1024 * 1024) as f:
            f.write(meta)
            pad0 = align_up(len(meta), self.alignment) - len(meta)
            if pad0:
                f.write(b"\0" * pad0)
            written_data = 0
            n_ten = len(self.tensors)
            for idx, (name, _, _, nb, fn) in enumerate(self.tensors, 1):
                got = fn(f)
                if got != nb:
                    raise RuntimeError(f"{name}: writer emitted {got} bytes, expected {nb}")
                pad = align_up(nb, self.alignment) - nb
                if pad:
                    f.write(b"\0" * pad)
                written_data += nb + pad
                if idx == n_ten or idx % 50 == 0:
                    dt = max(1e-6, time.time() - t0)
                    gb_done = written_data / (1 << 30)
                    gb_tot = off / (1 << 30)
                    print(f"  [{path.name}] {idx}/{n_ten} tensors  {gb_done:.2f}/{gb_tot:.2f} GiB  "
                          f"({gb_done / dt:.2f} GiB/s)", flush=True)
        os.replace(tmp, path)
        return total_est


class SafetensorsStore:
    """Read-only mmap index over all consolidated-*.safetensors shards."""

    def __init__(self, model_dir: pathlib.Path):
        self.files = []
        self.mmaps: list[mmap.mmap] = []
        self.index: dict[str, tuple[int, str, tuple[int, ...], int, int]] = {}
        for p in sorted(model_dir.glob("*.safetensors")):
            fh = open(p, "rb")
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            hlen = struct.unpack("<Q", mm[:8])[0]
            hdr = json.loads(mm[8:8 + hlen])
            base = 8 + hlen
            fid = len(self.mmaps)
            self.files.append(fh)
            self.mmaps.append(mm)
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                s0, s1 = v["data_offsets"]
                self.index[k] = (fid, v["dtype"], tuple(v["shape"]), base + s0, base + s1)

    def close(self) -> None:
        for mm in self.mmaps:
            mm.close()
        for fh in self.files:
            fh.close()

    def meta(self, name: str) -> tuple[str, tuple[int, ...]]:
        _, dt, sh, _, _ = self.index[name]
        return dt, sh

    def view(self, name: str) -> memoryview:
        fid, _, _, a, b = self.index[name]
        return memoryview(self.mmaps[fid])[a:b]

    def bf16_u16(self, name: str) -> np.ndarray:
        fid, dt, sh, a, b = self.index[name]
        if dt != "BF16":
            raise ValueError(f"{name}: expected BF16, got {dt}")
        return np.frombuffer(self.mmaps[fid], dtype="<u2", count=(b - a) // 2, offset=a).reshape(sh)

    def f32(self, name: str) -> np.ndarray:
        fid, dt, sh, a, b = self.index[name]
        if dt == "F32":
            return np.frombuffer(self.mmaps[fid], dtype="<f4", count=(b - a) // 4, offset=a).reshape(sh).copy()
        if dt == "BF16":
            u = np.frombuffer(self.mmaps[fid], dtype="<u2", count=(b - a) // 2, offset=a).astype(np.uint32) << 16
            return u.view("<f4").reshape(sh)
        raise ValueError(f"{name}: unsupported float dtype {dt}")

    def u8(self, name: str) -> np.ndarray:
        fid, dt, sh, a, b = self.index[name]
        if dt != "U8":
            raise ValueError(f"{name}: expected U8, got {dt}")
        return np.frombuffer(self.mmaps[fid], dtype=np.uint8, count=(b - a), offset=a).reshape(sh)


def bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(x) for x in cs)))


def build_tekken_vocab(tekken_path: pathlib.Path) -> tuple[list[str], list[str], list[int]]:
    t = json.loads(tekken_path.read_text(encoding="utf-8"))
    byte_enc = bytes_to_unicode()
    toks: list[str] = []
    types: list[int] = []
    for x in t["special_tokens"]:
        toks.append(x["token_str"])
        types.append(3 if x.get("is_control", True) else 4)

    ranks: dict[bytes, int] = {}
    rank_bytes: dict[int, bytes] = {}
    for x in t["vocab"]:
        b = base64.b64decode(x["token_bytes"])
        r = int(x["rank"])
        ranks[b] = r
        rank_bytes[r] = b
        toks.append("".join(byte_enc[bb] for bb in b))
        types.append(1)

    merges: list[str] = []
    for r in range(256, len(t["vocab"])):
        b = rank_bytes[r]
        best = None
        for j in range(1, len(b)):
            l, rr = b[:j], b[j:]
            if l in ranks and rr in ranks:
                cand = (ranks[l], ranks[rr], l, rr)
                if best is None or cand[:2] < best[:2]:
                    best = cand
        if best is None:
            raise ValueError(f"missing Tekken merge for rank {r}")
        s1 = "".join(byte_enc[bb] for bb in best[2])
        s2 = "".join(byte_enc[bb] for bb in best[3])
        merges.append(f"{s1} {s2}")
    return toks, merges, types


def pattern_blocks(pattern: str) -> tuple[list[list[str | None]], list[int]]:
    blocks: list[list[str | None]] = []
    sub_blocks: list[int] = []
    b = -1
    for ch in pattern:
        if ch in "M*":
            blocks.append([ch, None])
            b += 1
        elif ch in "-E":
            blocks[-1][1] = ch
        else:
            raise ValueError(f"unexpected char {ch!r} in pattern")
        sub_blocks.append(b)
    return blocks, sub_blocks


def reorder_updates(w: np.ndarray, heads: int, hh: int) -> np.ndarray:
    rows, cols = w.shape
    return np.ascontiguousarray(
        w.reshape(heads, hh, rows // (heads * hh), cols).transpose(1, 0, 2, 3).reshape(rows, cols)
    )


def pack_mxfp4_expert(raw: np.ndarray, scale: np.ndarray) -> bytes:
    """Convert HF MXFP4 [rows, K/2] + U8 scale [rows, K/32] into GGUF MXFP4 blocks."""
    rows, half_k = raw.shape
    k = half_k * 2
    nb = k // 32
    codes = np.empty((rows, k), dtype=np.uint8)
    codes[:, 0::2] = raw & 0x0F
    codes[:, 1::2] = (raw >> 4) & 0x0F
    blocks = codes.reshape(rows, nb, 32)
    out = np.empty((rows, nb, 17), dtype=np.uint8)
    out[:, :, 0] = scale
    out[:, :, 1:] = (blocks[:, :, :16] & 0x0F) | ((blocks[:, :, 16:] & 0x0F) << 4)
    return out.tobytes()


def add_bf16_raw(w: StreamingGGUFWriter, st: SafetensorsStore, dst: str, src: str) -> None:
    dt, sh = st.meta(src)
    if dt != "BF16":
        raise ValueError(f"{src}: expected BF16, got {dt}")
    ne = tuple(reversed(sh))
    w.add_tensor_fn(dst, ne, GGML_BF16, lambda f, k=src: _write_view(f, st.view(k)))


def _write_view(f: object, mv: memoryview) -> int:
    # Chunked write avoids huge single-write syscalls and releases page cache nicely
    chunk = 64 << 20
    pos = 0
    n = len(mv)
    while pos < n:
        end = min(n, pos + chunk)
        f.write(mv[pos:end])  # type: ignore[attr-defined]
        pos = end
    mv.release()
    return n


def add_f32_arr(w: StreamingGGUFWriter, dst: str, arr: np.ndarray) -> None:
    a = np.ascontiguousarray(arr, dtype="<f4")
    ne = tuple(reversed(a.shape)) or (1,)
    raw = a.tobytes()
    w.add_bytes(dst, ne, GGML_F32, raw)


def add_mxfp4_exps(w: StreamingGGUFWriter, st: SafetensorsStore, dst: str, prefix: str,
                   suffix_w: str, suffix_s: str, n_exp: int, ne: tuple[int, int, int]) -> None:
    def stream_experts(f: object, p=prefix, sw=suffix_w, ss=suffix_s, E=n_exp) -> int:
        tot = 0
        for e in range(E):
            raw = st.u8(f"{p}experts.{e}.{sw}")
            sc = st.u8(f"{p}experts.{e}.{ss}")
            b = pack_mxfp4_expert(raw, sc)
            f.write(b)  # type: ignore[attr-defined]
            tot += len(b)
        return tot

    w.add_tensor_fn(dst, ne, GGML_MXFP4, stream_experts)


def convert_main_model(st: SafetensorsStore, model_dir: pathlib.Path, out_path: pathlib.Path,
                       chat_tpl: str, dry_run: bool) -> int:
    params = json.loads((model_dir / "params.json").read_text(encoding="utf-8"))
    blocks, sub_blocks = pattern_blocks(params["hybrid_layer_pattern"])
    has_mtp = "mtp_linear.weight" in st.index and bool(params.get("mtp", {}).get("n_layers"))
    n_trunk = len(blocks)

    def key_for(bi: int, rest: str) -> str:
        for sub, b in enumerate(sub_blocks):
            if b == bi and f"layers.{sub}.{rest}" in st.index:
                return f"layers.{sub}.{rest}"
        raise KeyError((bi, rest))

    gdp = params["gdp"]
    hk, hv = int(gdp["n_qk_heads"]), int(gdp["n_v_heads"])
    dk, dv = int(gdp["qk_head_dim"]), int(gdp["v_head_dim"])
    hh, ck = int(gdp["num_householder"]), int(gdp["conv_kernel_size"])
    moe = params["moe"]
    E = int(moe["num_experts"])
    L = int(moe["expert_latent_dim"])
    F_exp = int(moe["expert_hidden_dim"])
    dsa = params["dsa"]
    streams = int(params["residual"]["wide_residual"]["num_residuals"])
    max_forget = float(params["residual"]["wide_residual"]["retention"]["max_forget"])

    w = StreamingGGUFWriter()
    w.add_string("general.architecture", "nemochonk")
    w.add_string("general.name", "NemoChonk-Nano-95B-A7B-Preview")
    w.add_uint32("general.file_type", 38)
    w.add_uint32("general.quantization_version", 2)
    w.add_uint32("nemochonk.block_count", n_trunk + (1 if has_mtp else 0))
    if has_mtp:
        w.add_uint32("nemochonk.nextn_predict_layers", 1)
    w.add_uint32("nemochonk.context_length", int(params["max_position_embeddings"]))
    w.add_uint32("nemochonk.embedding_length", int(params["dim"]))

    ff_lens = [int(params["hidden_dim"]) if b[1] == "-" else 0 for b in blocks]
    kv_heads = [0 if b[0] == "M" else int(params["n_kv_heads"]) for b in blocks]
    exp_lens = [F_exp if b[1] == "E" else 0 for b in blocks]
    if has_mtp:
        mtp_is_moe = bool(params["mtp"].get("is_moe", True))
        ff_lens.append(0 if mtp_is_moe else int(params["hidden_dim"]))
        kv_heads.append(int(params["n_kv_heads"]))
        exp_lens.append(F_exp if mtp_is_moe else 0)

    w.add_array("nemochonk.feed_forward_length", ff_lens, INT32)
    w.add_uint32("nemochonk.attention.head_count", int(params["n_heads"]))
    w.add_array("nemochonk.attention.head_count_kv", kv_heads, INT32)
    w.add_float32("nemochonk.rope.freq_base", float(params["rope_theta"]))
    w.add_float32("nemochonk.attention.layer_norm_rms_epsilon", float(params["norm_eps"]))
    w.add_uint32("nemochonk.attention.key_length", int(params["head_dim"]))
    w.add_uint32("nemochonk.attention.value_length", int(params["head_dim"]))
    w.add_uint32("nemochonk.expert_count", E)
    w.add_uint32("nemochonk.expert_used_count", int(moe["num_experts_per_tok"]))
    w.add_uint32("nemochonk.expert_shared_count", int(moe["num_shared_experts"]))
    w.add_array("nemochonk.expert_feed_forward_length", exp_lens, INT32)
    w.add_float32("nemochonk.expert_weights_scale", float(moe["routed_scale"]))
    w.add_bool("nemochonk.expert_weights_norm", True)
    w.add_uint32("nemochonk.expert_gating_func", 2)
    w.add_uint32("nemochonk.moe_latent_size", L)
    w.add_uint32("nemochonk.attention.indexer.head_count", int(dsa["n_heads"]))
    w.add_uint32("nemochonk.attention.indexer.key_length", int(dsa["head_dim"]))
    w.add_uint32("nemochonk.attention.indexer.top_k", int(dsa["topk"]))
    w.add_float32("nemochonk.attention.layer_norm_epsilon", float(dsa["norm_eps"]))
    w.add_uint32("nemochonk.ssm.conv_kernel", ck)
    w.add_uint32("nemochonk.ssm.group_count", hk)
    w.add_uint32("nemochonk.ssm.state_size", dk)
    w.add_uint32("nemochonk.ssm.time_step_rank", hv)
    w.add_uint32("nemochonk.ssm.inner_size", hv * dv)
    w.add_string("nemochonk.router_bias_space", moe["router_bias_space"])
    w.add_uint32("nemochonk.hyper_connection.count", streams)
    w.add_uint32("nemochonk.vocab_size", int(params["vocab_size"]))

    print("  Building Tekken GGUF vocabulary & merges ...", flush=True)
    toks, merges, types = build_tekken_vocab(model_dir / "tekken.json")
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "tekken-num3")
    w.add_array("tokenizer.ggml.tokens", toks, STRING)
    w.add_array("tokenizer.ggml.merges", merges, STRING)
    w.add_array("tokenizer.ggml.token_type", types, INT32)
    w.add_uint32("tokenizer.ggml.bos_token_id", 1)
    w.add_uint32("tokenizer.ggml.eos_token_id", 2)
    w.add_uint32("tokenizer.ggml.unknown_token_id", 0)
    w.add_uint32("tokenizer.ggml.padding_token_id", 11)
    w.add_bool("tokenizer.ggml.add_bos_token", True)
    w.add_bool("tokenizer.ggml.add_eos_token", False)
    w.add_string("tokenizer.chat_template", chat_tpl)

    add_bf16_raw(w, st, "token_embd.weight", "tok_embeddings.weight")
    add_bf16_raw(w, st, "output.weight", "output.weight")
    add_bf16_raw(w, st, "output_norm.weight", "norm.weight")
    add_f32_arr(w, "hc_head_read.weight", 1.0 / (1.0 + np.exp(-st.f32("wide_residual_readout.read_logit"))))

    for bi, (mix, ffn) in enumerate(blocks):
        p = f"blk.{bi}."
        add_bf16_raw(w, st, p + "attn_norm.weight", key_for(bi, "attention_norm.weight"))
        add_f32_arr(w, p + "hc_attn_read.weight", 1.0 / (1.0 + np.exp(-st.f32(key_for(bi, "attention_connection.reader.read_logit")))))
        add_f32_arr(w, p + "hc_attn_write.weight", 2.0 / (1.0 + np.exp(-st.f32(key_for(bi, "attention_connection.writer.write_logit")))))
        ret = st.f32(key_for(bi, "attention_connection.writer.discount.retention_logit"))
        add_f32_arr(w, p + "hc_attn_mix.weight", np.diag(1.0 - max_forget / (1.0 + np.exp(ret))))

        if mix == "M":
            add_bf16_raw(w, st, p + "attn_q.weight", key_for(bi, "attention.wq.weight"))
            k_name = key_for(bi, "attention.wk.weight")
            v_name = key_for(bi, "attention.wv.weight")
            b_name = key_for(bi, "attention.w_beta.weight")
            _, k_sh = st.meta(k_name)
            _, v_sh = st.meta(v_name)
            _, b_sh = st.meta(b_name)
            w.add_tensor_fn(p + "attn_k.weight", tuple(reversed(k_sh)), GGML_BF16,
                            lambda f, kn=k_name: (f.write(reorder_updates(st.bf16_u16(kn), hk, hh).tobytes()), st.bf16_u16(kn).nbytes)[1])
            w.add_tensor_fn(p + "attn_v.weight", tuple(reversed(v_sh)), GGML_BF16,
                            lambda f, vn=v_name: (f.write(reorder_updates(st.bf16_u16(vn), hv, hh).tobytes()), st.bf16_u16(vn).nbytes)[1])
            add_bf16_raw(w, st, p + "attn_gate.weight", key_for(bi, "attention.wo_gate.weight"))
            add_bf16_raw(w, st, p + "attn_output.weight", key_for(bi, "attention.wo.weight"))

            qc = st.f32(key_for(bi, "attention.q_conv1d.weight"))
            kc = reorder_updates(st.f32(key_for(bi, "attention.k_conv1d.weight")), hk, hh)
            vc = reorder_updates(st.f32(key_for(bi, "attention.v_conv1d.weight")), hv, hh)
            add_f32_arr(w, p + "ssm_conv1d.weight", np.concatenate([qc, kc, vc], axis=0))

            add_bf16_raw(w, st, p + "ssm_alpha.weight", key_for(bi, "attention.w_decay.weight"))
            w.add_tensor_fn(p + "ssm_beta.weight", tuple(reversed(b_sh)), GGML_BF16,
                            lambda f, bn=b_name: (f.write(reorder_updates(st.bf16_u16(bn), hv, hh).tobytes()), st.bf16_u16(bn).nbytes)[1])
            add_f32_arr(w, p + "ssm_a.weight", -np.exp(st.f32(key_for(bi, "attention.decay.A_log")).astype(np.float64)).astype(np.float32))
            add_bf16_raw(w, st, p + "ssm_dt.bias", key_for(bi, "attention.decay.dt_bias"))
            add_bf16_raw(w, st, p + "ssm_norm.weight", key_for(bi, "attention.o_norm.weight"))
        else:
            add_bf16_raw(w, st, p + "attn_q.weight", key_for(bi, "attention.wq.weight"))
            add_bf16_raw(w, st, p + "attn_k.weight", key_for(bi, "attention.wk.weight"))
            add_bf16_raw(w, st, p + "attn_v.weight", key_for(bi, "attention.wv.weight"))
            add_bf16_raw(w, st, p + "attn_output.weight", key_for(bi, "attention.wo.weight"))
            add_bf16_raw(w, st, p + "indexer.q_norm.weight", key_for(bi, "attention.indexer.q_input_norm.weight"))
            add_bf16_raw(w, st, p + "indexer.q_norm.bias", key_for(bi, "attention.indexer.q_input_norm.bias"))
            add_bf16_raw(w, st, p + "indexer.k_norm.weight", key_for(bi, "attention.indexer.k_norm.weight"))
            add_bf16_raw(w, st, p + "indexer.k_norm.bias", key_for(bi, "attention.indexer.k_norm.bias"))
            add_bf16_raw(w, st, p + "indexer.attn_q_b.weight", key_for(bi, "attention.indexer.wq_b.weight"))
            add_bf16_raw(w, st, p + "indexer.attn_k.weight", key_for(bi, "attention.indexer.wk.weight"))
            add_bf16_raw(w, st, p + "indexer.proj.weight", key_for(bi, "attention.indexer.weights_proj.weight"))

        if ffn is not None:
            add_bf16_raw(w, st, p + "ffn_norm.weight", key_for(bi, "ffn_norm.weight"))
            add_f32_arr(w, p + "hc_ffn_read.weight", 1.0 / (1.0 + np.exp(-st.f32(key_for(bi, "ffn_connection.reader.read_logit")))))
            add_f32_arr(w, p + "hc_ffn_write.weight", 2.0 / (1.0 + np.exp(-st.f32(key_for(bi, "ffn_connection.writer.write_logit")))))
            fret = st.f32(key_for(bi, "ffn_connection.writer.discount.retention_logit"))
            add_f32_arr(w, p + "hc_ffn_mix.weight", np.diag(1.0 - max_forget / (1.0 + np.exp(fret))))
            if ffn == "-":
                add_bf16_raw(w, st, p + "ffn_up.weight", key_for(bi, "ffn.ffn.w1.weight"))
                add_bf16_raw(w, st, p + "ffn_down.weight", key_for(bi, "ffn.ffn.w2.weight"))
            else:
                sub = next(s for s, b in enumerate(sub_blocks) if b == bi and f"layers.{s}.gate.weight" in st.index)
                lp = f"layers.{sub}."
                add_f32_arr(w, p + "hc_moe_read.weight", 1.0 / (1.0 + np.exp(-st.f32(key_for(bi, "shortcut_moe_reader.read_logit")))))
                add_bf16_raw(w, st, p + "ffn_pre_exp_norm.weight", key_for(bi, "shortcut_moe_pre_norm.weight"))
                add_bf16_raw(w, st, p + "ffn_gate_inp.weight", lp + "gate.weight")
                add_f32_arr(w, p + "exp_probs_b.bias", st.f32(lp + "router_biases"))
                add_bf16_raw(w, st, p + "ffn_latent_down.weight", lp + "routed_expert_down_proj.weight")
                add_bf16_raw(w, st, p + "ffn_latent_up.weight", lp + "routed_expert_up_proj.weight")
                add_bf16_raw(w, st, p + "ffn_routed_norm.weight", lp + "routed_expert_norm.weight")
                add_bf16_raw(w, st, p + "ffn_up_shexp.weight", lp + "shared_experts.w1.weight")
                add_bf16_raw(w, st, p + "ffn_down_shexp.weight", lp + "shared_experts.w2.weight")
                add_mxfp4_exps(w, st, p + "ffn_up_exps.weight", lp, "w1.weight", "w1.weight_scale", E, (L, F_exp, E))
                add_mxfp4_exps(w, st, p + "ffn_down_exps.weight", lp, "w2.weight", "w2.weight_scale", E, (F_exp, L, E))

    if has_mtp:
        p = f"blk.{n_trunk}."
        mp = "mtp_layers.0."
        add_bf16_raw(w, st, p + "nextn.enorm.weight", "mtp_norm_e.weight")
        add_bf16_raw(w, st, p + "nextn.hnorm.weight", "mtp_norm_h.weight")
        add_bf16_raw(w, st, p + "nextn.eh_proj.weight", "mtp_linear.weight")
        add_bf16_raw(w, st, p + "nextn.shared_head_norm.weight", "mtp_norm.weight")
        add_bf16_raw(w, st, p + "attn_norm.weight", mp + "attention_norm.weight")
        add_bf16_raw(w, st, p + "attn_q.weight", mp + "attention.wq.weight")
        add_bf16_raw(w, st, p + "attn_k.weight", mp + "attention.wk.weight")
        add_bf16_raw(w, st, p + "attn_v.weight", mp + "attention.wv.weight")
        add_bf16_raw(w, st, p + "attn_output.weight", mp + "attention.wo.weight")
        add_bf16_raw(w, st, p + "indexer.q_norm.weight", mp + "attention.indexer.q_input_norm.weight")
        add_bf16_raw(w, st, p + "indexer.q_norm.bias", mp + "attention.indexer.q_input_norm.bias")
        add_bf16_raw(w, st, p + "indexer.k_norm.weight", mp + "attention.indexer.k_norm.weight")
        add_bf16_raw(w, st, p + "indexer.k_norm.bias", mp + "attention.indexer.k_norm.bias")
        add_bf16_raw(w, st, p + "indexer.attn_q_b.weight", mp + "attention.indexer.wq_b.weight")
        add_bf16_raw(w, st, p + "indexer.attn_k.weight", mp + "attention.indexer.wk.weight")
        add_bf16_raw(w, st, p + "indexer.proj.weight", mp + "attention.indexer.weights_proj.weight")
        add_bf16_raw(w, st, p + "ffn_norm.weight", mp + "ffn_norm.weight")
        add_bf16_raw(w, st, p + "ffn_pre_exp_norm.weight", mp + "shortcut_moe_pre_norm.weight")
        add_bf16_raw(w, st, p + "ffn_gate_inp.weight", mp + "gate.weight")
        add_f32_arr(w, p + "exp_probs_b.bias", st.f32(mp + "router_biases"))
        add_bf16_raw(w, st, p + "ffn_latent_down.weight", mp + "routed_expert_down_proj.weight")
        add_bf16_raw(w, st, p + "ffn_latent_up.weight", mp + "routed_expert_up_proj.weight")
        add_bf16_raw(w, st, p + "ffn_routed_norm.weight", mp + "routed_expert_norm.weight")
        add_bf16_raw(w, st, p + "ffn_up_shexp.weight", mp + "shared_experts.w1.weight")
        add_bf16_raw(w, st, p + "ffn_down_shexp.weight", mp + "shared_experts.w2.weight")
        add_mxfp4_exps(w, st, p + "ffn_up_exps.weight", mp, "w1.weight", "w1.weight_scale", E, (L, F_exp, E))
        add_mxfp4_exps(w, st, p + "ffn_down_exps.weight", mp, "w2.weight", "w2.weight_scale", E, (F_exp, L, E))

    return w.write(out_path, dry_run=dry_run)


def convert_mmproj(st: SafetensorsStore, model_dir: pathlib.Path, out_path: pathlib.Path,
                   dry_run: bool) -> int:
    params = json.loads((model_dir / "params.json").read_text(encoding="utf-8"))
    ve = params["vision_encoder"]
    n_layers = int(ve["num_hidden_layers"])

    w = StreamingGGUFWriter()
    w.add_string("general.architecture", "clip")
    w.add_string("general.type", "mmproj")
    w.add_string("general.name", "NemoChonk-Nano-95B-A7B-Preview")
    w.add_bool("clip.has_vision_encoder", True)
    w.add_string("clip.projector_type", str(ve.get("mm_projector_id", "patch_merge")))
    w.add_uint32("clip.vision.embedding_length", int(ve["hidden_size"]))
    w.add_uint32("clip.vision.feed_forward_length", int(ve["intermediate_size"]))
    w.add_uint32("clip.vision.block_count", n_layers)
    w.add_uint32("clip.vision.attention.head_count", int(ve["num_attention_heads"]))
    w.add_uint32("clip.vision.patch_size", int(ve["patch_size"]))
    w.add_uint32("clip.vision.image_size", int(ve.get("max_image_size", ve["image_size"])))
    w.add_uint32("nemochonk.vision_encoder.max_image_size", int(ve["max_image_size"]))
    w.add_uint32("clip.vision.spatial_merge_size", int(ve["spatial_merge_size"]))
    w.add_uint32("clip.vision.projection_dim", int(params["dim"]))
    w.add_uint32("nemochonk.vision_encoder.num_channels", int(ve["num_channels"]))
    w.add_float32("clip.vision.rope.freq_base", float(ve["rope_theta"]))
    w.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-5)
    w.add_bool("nemochonk.vision_encoder.add_pre_mm_projector_layer_norm", bool(ve.get("add_pre_mm_projector_layer_norm", True)))
    w.add_bool("nemochonk.vision_encoder.adapter_bias", bool(ve.get("adapter_bias", False)))
    w.add_bool("nemochonk.vision_encoder.projector_gelu_tanh_approximate", bool(ve.get("projector_gelu_tanh_approximate", True)))
    w.add_int32("nemochonk.vision_encoder.image_token_id", int(ve["image_token_id"]))
    w.add_int32("nemochonk.vision_encoder.image_break_token_id", int(ve["image_break_token_id"]))
    w.add_int32("nemochonk.vision_encoder.image_end_token_id", int(ve["image_end_token_id"]))
    w.add_array("clip.vision.image_mean", [0.48145466, 0.4578275, 0.40821073], FLOAT32)
    w.add_array("clip.vision.image_std", [0.26862954, 0.26130258, 0.27577711], FLOAT32)

    add_bf16_raw(w, st, "vision_encoder.patch_conv.weight", "vision_encoder.patch_conv.weight")
    add_bf16_raw(w, st, "vision_encoder.ln_pre.weight", "vision_encoder.ln_pre.weight")
    for i in range(n_layers):
        p = f"vision_encoder.transformer.layers.{i}."
        for tail in (
            "attention_norm.weight",
            "attention.wq.weight", "attention.wk.weight", "attention.wv.weight", "attention.wo.weight",
            "ffn_norm.weight",
            "feed_forward.w1.weight", "feed_forward.w2.weight", "feed_forward.w3.weight",
        ):
            add_bf16_raw(w, st, p + tail, p + tail)
    add_bf16_raw(w, st, "pre_mm_projector_norm.weight", "pre_mm_projector_norm.weight")
    add_bf16_raw(w, st, "patch_merger.merging_layer.weight", "patch_merger.merging_layer.weight")
    add_bf16_raw(w, st, "vision_language_adapter.w_in.weight", "vision_language_adapter.w_in.weight")
    add_bf16_raw(w, st, "vision_language_adapter.w_out.weight", "vision_language_adapter.w_out.weight")
    return w.write(out_path, dry_run=dry_run)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="HF safetensors model directory (read-only)")
    ap.add_argument("--out-dir", required=True, help="Output directory for Maya-L GGUF + mmproj GGUF")
    ap.add_argument("--chat-template", required=True, help="Path to NemoChonk chat_template.jinja")
    ap.add_argument("--dry-run", action="store_true", help="Plan tensors and print sizes without writing")
    a = ap.parse_args()

    src_dir = pathlib.Path(a.src)
    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chat_tpl = pathlib.Path(a.chat_template).read_text(encoding="utf-8")

    st = SafetensorsStore(src_dir)
    try:
        main_gguf = out_dir / "NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4.gguf"
        mmproj_gguf = out_dir / "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"

        print(f"Converting {src_dir} -> {out_dir} (dry_run={a.dry_run}) ...", flush=True)
        sz_main = convert_main_model(st, src_dir, main_gguf, chat_tpl, a.dry_run)
        sz_vis = convert_mmproj(st, src_dir, mmproj_gguf, a.dry_run)
        print(f"DONE: main={sz_main / (1 << 30):.2f} GiB ({main_gguf.name}), "
              f"mmproj={sz_vis / (1 << 30):.2f} GiB ({mmproj_gguf.name})", flush=True)
    finally:
        st.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
