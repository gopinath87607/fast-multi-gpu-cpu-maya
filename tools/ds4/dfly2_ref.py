#!/usr/bin/env python3
"""Standalone NumPy reference forward for the DeepSeek-V4.1-Flash DFly2 drafter (AngelSpec).

This is an independent implmentation of the DFly2 block drafter math described in
llmx docs/SPECULATIVE.md section 12 and mirrored by /tmp/llmx/tools/dfly2_reference.py:
a block of 6 rows [anchor, 5 masks] goes through fusion, three trunk-shaped stages
(mHC, non-causal sparse attention over target context + block rows, grouped low-rank
output, MoE 128/3) and a serial correction over the drafts, then the target's head.

Modes
-----
tiny   reconstruct the tiny golden fixture (weights from its seed, inputs from the
       committed cases/paired cases) and compare logits, drafts, prev tokens, margins.
npz    run weights + target-side inputs from .npz files (or a dump directory written
       by this tool or by /tmp/llmx/tools/dfly2_reference.py); optionally compare
       against saved trace .npy files in that directory.
gguf   load the real DFly2 GGUF (F32 / F16 / Q8_0 / BF16 / MXFP4 tensors, lazily
       decoded one tensor at a time), validate all tensor shapes/dtypes/spans, and run
       either target-side inputs from .npz or a small synthetic target-side input.
       The correction's corr.* weights are the only ones cached (about 1.1 GB in F32).

Target-side inputs are never in the drafter GGUF: context latents, picks, prev_hidden,
anchor/positions, token embedding and output head are supplied as follows:
  * tiny mode: reconstructed from tests/data/deepseek41_dfly2.json + deepseek41_reference.json
  * npz mode:  inputs.npz + target weights in weights.npz or token_embd.weight/output.weight
  * gguf mode: --inputs/--target-npz, else --synthetic with a reduced vocabulary

input .npz keys: anchor (int), positions [rows], prev_hidden [hidden],
ctx_latent.<stage> [context_rows, head_dim], ctx_index.<stage> [rows, keys]
(entries -1 unused; block rows follow the context rows, as in the reference).
target .npz / weights .npz keys: token_embd.weight and output.weight ([vocab, hidden]).

Examples
--------
  # tiny golden + independent float64 oracle comparison
  python3 tools/ds4/dfly2_ref.py tiny --golden /tmp/llmx/tests/data/deepseek41_dfly2.json \
      --oracle /tmp/llmx/tools/dfly2_reference.py
  # real GGUF: header/tensor check + synthetic forward (reduced 1024-token target)
  python3 tools/ds4/dfly2_ref.py gguf --gguf /mnt/nvme/mxxm/DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf
  # real GGUF with real target-side inputs supplied from disk
  python3 tools/ds4/dfly2_ref.py gguf --gguf ... --inputs inputs.npz --target-npz target.npz
  # dump tiny fixture / run an existing dump
  python3 tools/ds4/dfly2_ref.py tiny --golden ... --dump-dir /tmp/dfly2-ref/tiny-dump
  python3 tools/ds4/dfly2_ref.py npz --dir /tmp/dfly2-ref/tiny-dump

Only NumPy and the standard library are used; the GGUF header parser is the repo's
tools/ds4/pack_gguf.py:Gguf (stdlib only).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import resource
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:
    from pack_gguf import Gguf
except ImportError as exc:  # pragma: no cover - only when run outside the repo tools/
    raise SystemExit("dfly2_ref.py needs tools/ds4/pack_gguf.py beside it: %s" % exc)

# ggml type id -> (name, values per block, bytes per block).  DFly2 files use
# F32 (0), Q8_0 (8), BF16 (30), MXFP4 (39); F16 (1) is accepted too.
GGML_BLOCKS = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    8: ("Q8_0", 32, 34),
    30: ("BF16", 1, 2),
    39: ("MXFP4", 32, 17),
}
# E2M1 values by 4-bit code; the sign bit (8) flips the magnitude.
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                 -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
ROUTER_EPS = 1e-20  # the reference's renormalisation epsilon
TARGET_NAMES = ("token_embd.weight", "output.weight")


# ---------------------------------------------------------------------------
# tiny scalar helpers (same formulas as the reference; dtype follows the inputs)
# ---------------------------------------------------------------------------

def rms_norm(x, weight, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * weight


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def rope_frequencies(a):
    """DeepSeek-V4's YaRN frequencies over rope_dim channels (float64, like the reference)."""
    d, theta = int(a["rope_dim"]), float(a["rope_theta"])
    base = theta ** (np.arange(0, d, 2, dtype=np.float64) / d)
    extra = 1.0 / base
    inter = 1.0 / (float(a["rope_factor"]) * base)

    def turning(rot):
        return d * math.log(float(a["rope_orig"]) / (rot * 2.0 * math.pi)) / (2.0 * math.log(theta))

    low = max(math.floor(turning(float(a["beta_fast"]))), 0)
    high = min(math.ceil(turning(float(a["beta_slow"]))), d - 1)
    if low == high:
        high += 0.001
    keep = 1.0 - np.clip((np.arange(d // 2) - low) / (high - low), 0.0, 1.0)
    return inter * (1.0 - keep) + extra * keep


def apply_rope(x, positions, frequencies, inverse=False):
    """Rotate the last rope_dim channels of x [rows, (heads,) head_dim] in adjacent pairs."""
    pos = np.asarray(positions, dtype=np.float64)
    if pos.ndim != 1 or pos.shape[0] != x.shape[0]:
        raise ValueError("rope positions must be 1-D with one entry per row")
    if x.ndim not in (2, 3):
        raise ValueError("rope expects a 2-D or 3-D array")
    ang = pos[:, None] * frequencies
    cos, sin = np.cos(ang), np.sin(ang)
    if inverse:
        sin = -sin
    if x.ndim == 3:
        cos, sin = cos[:, None, :], sin[:, None, :]
    d = frequencies.shape[0] * 2
    if d > x.shape[-1]:
        raise ValueError("rope_dim exceeds head_dim")
    cos = cos.astype(x.dtype, copy=False)
    sin = sin.astype(x.dtype, copy=False)
    re = x[..., -d::2]
    im = x[..., -d + 1::2]
    out = x.copy()
    out[..., -d::2] = re * cos - im * sin
    out[..., -d + 1::2] = re * sin + im * cos
    return out


# ---------------------------------------------------------------------------
# argument and tensor-shape map
# ---------------------------------------------------------------------------

REQUIRED_ARGS = (
    "hidden", "heads", "head_dim", "rope_dim", "q_lora", "o_groups", "o_lora",
    "experts", "experts_used", "expert_ff", "shared", "layers", "hc", "sinkhorn",
    "hc_eps", "eps", "vocab", "block", "mask_id", "target_layers", "ctx", "picks",
    "max_block_slots", "correction_ff", "rope_theta", "rope_factor", "rope_orig",
    "beta_fast", "beta_slow", "route_scale", "swiglu_limit",
)
_INT_ARGS = (
    "hidden", "heads", "head_dim", "rope_dim", "q_lora", "o_groups", "o_lora",
    "experts", "experts_used", "expert_ff", "shared", "layers", "hc", "sinkhorn",
    "vocab", "block", "mask_id", "ctx", "picks", "max_block_slots", "correction_ff",
    "rope_orig",
)
_FLOAT_ARGS = ("hc_eps", "eps", "rope_theta", "rope_factor", "beta_fast", "beta_slow",
               "route_scale", "swiglu_limit")


def normalize_args(a):
    """Validate and coerce the DFly2 argument dictionary used by the forward."""
    a = dict(a)
    missing = [k for k in REQUIRED_ARGS if k not in a]
    if missing:
        raise SystemExit("args missing keys: %s" % ", ".join(missing))
    for k in _INT_ARGS:
        a[k] = int(a[k])
    for k in _FLOAT_ARGS:
        a[k] = float(a[k])
    if "target_layers" in a:
        a["target_layers"] = [int(x) for x in a["target_layers"]]
    for k in ("hidden", "heads", "head_dim", "rope_dim", "q_lora", "o_groups", "o_lora",
              "experts", "experts_used", "expert_ff", "shared", "layers", "hc", "block",
              "correction_ff", "max_block_slots"):
        if a[k] <= 0:
            raise SystemExit("args.%s must be positive, got %r" % (k, a[k]))
    if a["rope_dim"] % 2 or a["rope_dim"] > a["head_dim"]:
        raise SystemExit("rope_dim=%d must be even and <= head_dim=%d" % (a["rope_dim"], a["head_dim"]))
    if a["experts_used"] > a["experts"]:
        raise SystemExit("experts_used=%d > experts=%d" % (a["experts_used"], a["experts"]))
    if (a["heads"] * a["head_dim"]) % a["o_groups"]:
        raise SystemExit("o_groups=%d does not divide heads*head_dim=%d" % (a["o_groups"], a["heads"] * a["head_dim"]))
    if a["block"] > a["max_block_slots"]:
        raise SystemExit("block=%d > max_block_slots=%d" % (a["block"], a["max_block_slots"]))
    if a["sinkhorn"] < 1:
        raise SystemExit("sinkhorn iterations must be >= 1")
    return a


def expected_shapes(a):
    """Every parameter name -> torch-order shape, exactly the reference's `shapes(a)`."""
    d, h, hd, n, ff, e = a["hidden"], a["heads"], a["head_dim"], a["hc"], a["expert_ff"], a["experts"]
    attn = {
        "attn_q_a.weight": (a["q_lora"], d),
        "attn_q_a_norm.weight": (a["q_lora"],),
        "attn_q_b.weight": (h * hd, a["q_lora"]),
        "attn_kv.weight": (hd, d),
        "attn_kv_a_norm.weight": (hd,),
        "attn_sinks.weight": (h,),
        "attn_output_a.weight": (a["o_groups"] * a["o_lora"], h * hd // a["o_groups"]),
        "attn_output_b.weight": (d, a["o_groups"] * a["o_lora"]),
    }
    out = {
        "token_embd.weight": (a["vocab"], d),
        "output.weight": (a["vocab"], d),
        "output_norm.weight": (d,),
        "fusion.eh_proj.weight": (d, 2 * d),
        "fusion.enorm.weight": (d,),
        "fusion.hnorm.weight": (d,),
        "fusion.gate.weight": (d,),
    }
    for i in range(a["layers"]):
        p = "blk.%d." % i
        out.update({p + k: v for k, v in attn.items()})
        out.update({
            p + "attn_norm.weight": (d,),
            p + "ffn_norm.weight": (d,),
            p + "ffn_gate_inp.weight": (e, d),
            p + "exp_probs_b.bias": (e,),
            p + "ffn_gate_exps.weight": (e, ff, d),
            p + "ffn_up_exps.weight": (e, ff, d),
            p + "ffn_down_exps.weight": (e, d, ff),
            p + "ffn_gate_shexp.weight": (ff * a["shared"], d),
            p + "ffn_up_shexp.weight": (ff * a["shared"], d),
            p + "ffn_down_shexp.weight": (d, ff * a["shared"]),
        })
        for kind in ("attn", "ffn"):
            out.update({
                p + "hc_%s_fn.weight" % kind: ((2 + n) * n, n * d),
                p + "hc_%s_base.weight" % kind: ((2 + n) * n,),
                p + "hc_%s_scale.weight" % kind: (3,),
            })
    c, cf = "corr.", a["correction_ff"]
    out.update({c + k: v for k, v in attn.items() if k not in ("attn_q_a.weight", "attn_kv.weight")})
    out.update({
        c + "attn_q_a.weight": (a["q_lora"], 2 * d),
        c + "attn_kv.weight": (hd, 2 * d),
        c + "hidden_norm.weight": (d,),
        c + "embed_norm.weight": (d,),
        c + "ffn_gate.weight": (cf, 2 * d),
        c + "ffn_up.weight": (cf, 2 * d),
        c + "ffn_down.weight": (d, cf),
        c + "block_gate.weight": (h, 2 * d),
        c + "block_gate_bias.weight": (h, a["max_block_slots"]),
        c + "block_rel_bias.weight": (h, a["max_block_slots"]),
        c + "block_sinks.weight": (h,),
    })
    return out


# ---------------------------------------------------------------------------
# GGML tensor decoding and lazy GGUF weight source
# ---------------------------------------------------------------------------

def decode_ggml(buf, typ, out_dtype=np.float32):
    """Decode one GGML tensor payload (F32/F16/Q8_0/BF16/MXFP4) to a flat array."""
    raw = np.frombuffer(buf, dtype=np.uint8)
    if typ == 0:  # F32
        v = np.frombuffer(buf, dtype="<f4").copy()
    elif typ == 1:  # F16
        v = np.frombuffer(buf, dtype="<f2").astype(np.float32)
    elif typ == 30:  # BF16: top 16 bits of an F32
        u = np.frombuffer(buf, dtype="<u2").astype(np.uint32) << 16
        v = u.view("<f4")
    elif typ == 8:  # Q8_0: fp16 scale + 32 int8 values
        blocks = raw.reshape(-1, 34)
        scale = blocks[:, :2].copy().view("<f2").reshape(-1).astype(np.float32)
        q = blocks[:, 2:].view(np.int8)
        v = q.astype(np.float32)
        v *= scale[:, None]
        v = v.reshape(-1)
    elif typ == 39:  # MXFP4: E8M0 (bias 127) scale + 16 bytes of E2M1 codes
        blocks = raw.reshape(-1, 17)
        exp = blocks[:, 0].astype(np.int32)
        scale = np.ldexp(np.float32(1.0), exp - 127).astype(np.float32, copy=False)
        codes_raw = blocks[:, 1:]
        codes = np.empty((blocks.shape[0], 32), dtype=np.uint8)
        codes[:, :16] = codes_raw & 0x0F
        codes[:, 16:] = codes_raw >> 4
        v = E2M1[codes].reshape(-1, 32) * scale[:, None]
        v = v.reshape(-1)
    else:
        raise ValueError("unsupported ggml tensor type %d" % typ)
    out_dtype = np.dtype(out_dtype)
    if v.dtype != out_dtype:
        v = v.astype(out_dtype)
    return v


class DictWeights:
    """In-memory weight dict (tiny fixture, .npz dump)."""

    is_lazy = False

    def __init__(self, weights):
        self.weights = {k: np.asarray(v) for k, v in weights.items()}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        pass

    def has(self, name):
        return name in self.weights

    def get(self, name):
        return self.weights[name]

    def get_expert(self, name, expert):
        return self.weights[name][expert]

    def set_cache_prefixes(self, prefixes):
        pass


class GgufWeights:
    """Lazy GGUF weight source: decodes only the tensor (or expert slice) asked for.

    Tensors are read from the payload with one persistent file handle; nothing is
    mmapped and only names matching `cache_prefixes` are retained.  `get_expert`
    decodes one contiguous expert slice of a 3-D routed-expert tensor.
    """

    is_lazy = True

    def __init__(self, path, dtype=np.float32):
        self.path = Path(path)
        hdr = Gguf(self.path)
        self.kv = hdr.kv
        self.data_start = int(hdr.data_start)
        self.alignment = int(hdr.kv.get("general.alignment", 32))
        self.file_size = self.path.stat().st_size
        self.dtype = np.dtype(dtype)
        self.index = {}       # name -> (typ, torch shape, relative offset)
        self.ggml_dims = {}   # name -> ggml order dims
        for name, typ, dims, off in hdr.tensors:
            if typ not in GGML_BLOCKS:
                raise SystemExit("%s: tensor %s has unsupported ggml type %d" % (self.path, name, typ))
            shape = tuple(int(x) for x in reversed(dims))
            numel = math.prod(shape)
            _type_name, block_vals, _block_bytes = GGML_BLOCKS[typ]
            if numel % block_vals:
                raise SystemExit("%s: tensor %s numel %d is not a multiple of block %d" % (self.path, name, numel, block_vals))
            if name in self.index:
                raise SystemExit("%s: duplicate tensor %s" % (self.path, name))
            self.index[name] = (typ, shape, int(off))
            self.ggml_dims[name] = tuple(int(x) for x in dims)
        self._fh = None
        self._cache = {}
        self._cache_prefixes = ()
        self._full_access = set()
        self._expert_access = {}
        self._sample_access = set()
        self.bytes_read = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        self._cache.clear()

    def _ensure_open(self):
        if self._fh is None:
            self._fh = open(self.path, "rb")

    def set_cache_prefixes(self, prefixes):
        self._cache_prefixes = tuple(prefixes)

    def reset_tracking(self):
        self._full_access.clear()
        self._expert_access.clear()
        self._sample_access.clear()
        self.bytes_read = 0

    def tracking(self):
        return {
            "full": sorted(self._full_access),
            "experts": {k: sorted(v) for k, v in sorted(self._expert_access.items())},
            "samples": sorted(self._sample_access),
        }

    def tensor_bytes(self, name):
        typ, shape, _off = self.index[name]
        _tn, block_vals, block_bytes = GGML_BLOCKS[typ]
        numel = math.prod(shape)
        return (numel // block_vals) * block_bytes

    def type_name(self, name):
        return GGML_BLOCKS[self.index[name][0]][0]

    def _read_at(self, abs_off, nbytes):
        if abs_off < 0 or nbytes < 0 or abs_off + nbytes > self.file_size:
            raise IOError("%s: read [%d, %d) outside file (%d bytes)" % (self.path, abs_off, abs_off + nbytes, self.file_size))
        self._ensure_open()
        self._fh.seek(abs_off)
        buf = self._fh.read(nbytes)
        self.bytes_read += nbytes
        if len(buf) != nbytes:
            raise IOError("%s: short read at %d (%d of %d bytes)" % (self.path, abs_off, len(buf), nbytes))
        return buf

    def decode_slice(self, name, start, count):
        """Decode values [start, start+count) of one tensor (block aligned for quant types)."""
        if name not in self.index:
            raise KeyError("no tensor %s in %s" % (name, self.path))
        typ, shape, off = self.index[name]
        _tn, block_vals, block_bytes = GGML_BLOCKS[typ]
        numel = math.prod(shape)
        if start < 0 or count < 0 or start + count > numel:
            raise ValueError("%s: slice [%d, %d) outside %d values" % (name, start, start + count, numel))
        if start % block_vals or count % block_vals:
            raise ValueError("%s: slice start/count must be multiples of %d" % (name, block_vals))
        raw_start = (start // block_vals) * block_bytes
        raw_count = (count // block_vals) * block_bytes
        buf = self._read_at(self.data_start + off + raw_start, raw_count)
        v = decode_ggml(buf, typ, self.dtype)
        if v.size != count:
            raise ValueError("%s: decoded %d values, expected %d" % (name, v.size, count))
        if not np.isfinite(v).all():
            raise ValueError("%s: non-finite values after decoding" % name)
        return v

    def get(self, name):
        if name in self._cache:
            return self._cache[name]
        typ, shape, _off = self.index[name]
        numel = math.prod(shape)
        v = self.decode_slice(name, 0, numel).reshape(shape)
        self._full_access.add(name)
        if any(name.startswith(p) for p in self._cache_prefixes):
            self._cache[name] = v
        return v

    def get_expert(self, name, expert):
        typ, shape, _off = self.index[name]
        if len(shape) < 2:
            raise ValueError("%s is not an expert tensor" % name)
        experts = shape[0]
        if not (0 <= int(expert) < experts):
            raise IndexError("%s: expert %d outside [0, %d)" % (name, expert, experts))
        per = math.prod(shape[1:])
        start = int(expert) * per
        v = self.decode_slice(name, start, per).reshape(shape[1:])
        self._expert_access.setdefault(name, set()).add(int(expert))
        return v

    def sample_decode(self, name):
        """Decode the first block (or first <=32 values for dense types) and return stats."""
        typ, shape, _off = self.index[name]
        _tn, block_vals, _block_bytes = GGML_BLOCKS[typ]
        numel = math.prod(shape)
        count = block_vals if block_vals > 1 else min(numel, 32)
        v = self.decode_slice(name, 0, count)
        self._sample_access.add(name)
        return {
            "type": self.type_name(name),
            "shape": shape,
            "sampled": int(count),
            "min": float(v.min()),
            "max": float(v.max()),
            "rms": float(np.sqrt(np.mean(v.astype(np.float64) ** 2))),
        }

    def validate_spans(self):
        """Check offsets/alignment/non-overlap and that payload fits the file."""
        align = self.alignment
        items = sorted((off, name, typ, shape) for name, (typ, shape, off) in self.index.items())
        prev_end = 0
        gaps = []
        problems = []
        for i, (off, name, typ, shape) in enumerate(items):
            nbytes = (math.prod(shape) // GGML_BLOCKS[typ][1]) * GGML_BLOCKS[typ][2]
            if off < prev_end:
                problems.append("%s starts at %d, before previous end %d" % (name, off, prev_end))
            if off % align:
                problems.append("%s offset %d is not aligned to %d" % (name, off, align))
            if i == 0 and off != 0:
                problems.append("first tensor %s starts at %d, not 0" % (name, off))
            gaps.append(off - prev_end)
            prev_end = off + nbytes
        payload = self.file_size - self.data_start
        if payload < 0:
            problems.append("data_start %d beyond file size %d" % (self.data_start, self.file_size))
        elif prev_end > payload:
            problems.append("tensor payload end %d beyond data section %d" % (prev_end, payload))
        return {
            "tensors": len(items),
            "data_start": self.data_start,
            "payload_bytes": payload,
            "end_offset": prev_end,
            "padding_bytes": int(sum(gaps)),
            "max_gap": int(max(gaps)) if gaps else 0,
            "alignment": align,
            "problems": problems,
        }


# ---------------------------------------------------------------------------
# forward math (mirrors docs/SPECULATIVE.md section 12 / llmx dfly2_reference.py)
# ---------------------------------------------------------------------------

def sparse_attention(q, latent, index, sink, scale):
    """Per-head-sink attention of q [rows, heads, D] over latent rows index [rows, K] (-1 unused)."""
    out = np.zeros_like(q)
    for r in range(q.shape[0]):
        row = index[r]
        keys = latent[row[row >= 0]]
        if len(keys) == 0:
            continue
        logits = q[r] @ keys.T * scale
        top = np.maximum(logits.max(-1, keepdims=True), sink[:, None])
        p = np.exp(logits - top)
        p /= p.sum(-1, keepdims=True) + np.exp(sink[:, None] - top)
        out[r] = p @ keys
    return out


def query(x, positions, weights, pre, a, freqs):
    qa = weights.get(pre + "attn_q_a.weight")
    q = x @ qa.T
    del qa
    q = rms_norm(q, weights.get(pre + "attn_q_a_norm.weight"), a["eps"])
    qb = weights.get(pre + "attn_q_b.weight")
    q = q @ qb.T
    del qb
    return apply_rope(q.reshape(x.shape[0], a["heads"], a["head_dim"]), positions, freqs)


def grouped_output(read, positions, weights, pre, a, freqs):
    """Inverse rope, each output group's low-rank projection, then the shared up-projection."""
    rows, groups = read.shape[0], a["o_groups"]
    x = apply_rope(read, positions, freqs, inverse=True).reshape(rows, groups, -1)
    wa = weights.get(pre + "attn_output_a.weight").reshape(groups, a["o_lora"], -1)
    mid = np.einsum("lgd,grd->lgr", x, wa)
    del wa
    b = weights.get(pre + "attn_output_b.weight")
    out = mid.reshape(rows, -1) @ b.T
    del b
    return out


def attention(x, positions, ctx_latent, ctx_index, weights, pre, a, freqs):
    """Latent MQA of the block over its context picks and every block row, non-causal."""
    kv = weights.get(pre + "attn_kv.weight")
    block = rms_norm(x @ kv.T, weights.get(pre + "attn_kv_a_norm.weight"), a["eps"])
    del kv
    block = apply_rope(block, positions, freqs)
    q = query(x, positions, weights, pre, a, freqs)
    latent = np.concatenate([ctx_latent, block], axis=0)
    read = sparse_attention(q, latent, ctx_index, weights.get(pre + "attn_sinks.weight"), a["head_dim"] ** -0.5)
    return grouped_output(read, positions, weights, pre, a, freqs)


def swiglu(x, gate, up, down, limit):
    g = x @ gate.T
    u = x @ up.T
    return (silu(np.minimum(g, limit)) * np.clip(u, -limit, limit)) @ down.T


def moe(x, weights, pre, a):
    """sqrt(softplus) router, bias for the choice only, renormalised weights times route scale."""
    gate_inp = weights.get(pre + "ffn_gate_inp.weight")
    z = x @ gate_inp.T
    del gate_inp
    scores = np.sqrt(np.logaddexp(np.asarray(0.0, dtype=z.dtype), z))
    choice = scores + weights.get(pre + "exp_probs_b.bias")
    sh_gate = weights.get(pre + "ffn_gate_shexp.weight")
    sh_up = weights.get(pre + "ffn_up_shexp.weight")
    sh_down = weights.get(pre + "ffn_down_shexp.weight")
    out = swiglu(x, sh_gate, sh_up, sh_down, a["swiglu_limit"])
    del sh_gate, sh_up, sh_down
    rows, used = x.shape[0], a["experts_used"]
    picks = np.empty((rows, used), dtype=np.int64)
    rweights = np.empty((rows, used), dtype=scores.dtype)
    for r in range(rows):
        top = np.argsort(-choice[r], kind="stable")[:used]
        picks[r] = top
        sw = scores[r, top]
        rweights[r] = sw / (sw.sum() + ROUTER_EPS) * a["route_scale"]
    # Decode each selected expert once; add its contribution to the rows that picked it.
    for e in np.unique(picks):
        row_ids, slot_ids = np.nonzero(picks == int(e))
        eg = weights.get_expert(pre + "ffn_gate_exps.weight", int(e))
        eu = weights.get_expert(pre + "ffn_up_exps.weight", int(e))
        ed = weights.get_expert(pre + "ffn_down_exps.weight", int(e))
        contrib = swiglu(x[row_ids], eg, eu, ed, a["swiglu_limit"])
        out[row_ids] += rweights[row_ids, slot_ids][:, None] * contrib
        del eg, eu, ed, contrib
    return out, picks


def hc_mixes(h, kind, weights, pre, a):
    """(pre, post, comb) of the hyper-connection copies h [rows, hc, D]; Sinkhorn column-first."""
    n = a["hc"]
    flat = h.reshape(h.shape[0], -1)
    fn = weights.get(pre + "hc_%s_fn.weight" % kind)
    m = flat @ fn.T / np.sqrt(np.mean(flat * flat, -1, keepdims=True) + a["eps"])
    del fn
    s = weights.get(pre + "hc_%s_scale.weight" % kind)
    b = weights.get(pre + "hc_%s_base.weight" % kind)
    eps = a["hc_eps"]
    p = sigmoid(m[:, :n] * s[0] + b[:n]) + eps
    q = 2.0 * sigmoid(m[:, n:2 * n] * s[1] + b[n:2 * n])
    c = (m[:, 2 * n:] * s[2] + b[2 * n:]).reshape(-1, n, n)
    c = np.exp(c - c.max(-1, keepdims=True))
    c = c / c.sum(-1, keepdims=True) + eps
    c = c / (c.sum(-2, keepdims=True) + eps)
    for _ in range(a["sinkhorn"] - 1):
        c = c / (c.sum(-1, keepdims=True) + eps)
        c = c / (c.sum(-2, keepdims=True) + eps)
    return p, q, c


def hc_pre(h, p):
    return np.einsum("rk,rkd->rd", p, h)


def hc_post(x, h, q, c):
    return q[:, :, None] * x[:, None, :] + np.einsum("rjk,rjd->rkd", c, h)


def draft(weights, embed, inputs, a, freqs, trace):
    """The block's final-normed hidden rows [block, D]."""
    block = a["block"]
    positions = inputs["positions"][:block]
    anchor = int(inputs["anchor"])
    ids = np.concatenate(([anchor], np.full(block - 1, int(a["mask_id"]), dtype=np.int64)))
    x = embed[ids].copy()
    en = rms_norm(embed[anchor], weights.get("fusion.enorm.weight"), a["eps"])
    hn = rms_norm(inputs["prev_hidden"], weights.get("fusion.hnorm.weight"), a["eps"])
    eh = weights.get("fusion.eh_proj.weight")
    fused = np.concatenate([en, hn]) @ eh.T
    del eh
    x[0] += weights.get("fusion.gate.weight") * fused
    trace["block_input"] = x.copy()
    copies = np.repeat(x[:, None, :], a["hc"], axis=1)
    collapsed = x
    for i in range(a["layers"]):
        pre = "blk.%d." % i
        pa, qa, ca = hc_mixes(copies, "attn", weights, pre, a)
        attn_in = rms_norm(collapsed, weights.get(pre + "attn_norm.weight"), a["eps"])
        out = attention(attn_in, positions, inputs["ctx_latent"][i], inputs["ctx_index"][i], weights, pre, a, freqs)
        trace["attn_out.%d" % i] = out.copy()
        hidden = hc_post(out, copies, qa, ca)
        pf, qf, cf = hc_mixes(hidden, "ffn", weights, pre, a)
        ffn_in = rms_norm(hc_pre(hidden, pa), weights.get(pre + "ffn_norm.weight"), a["eps"])
        out, picks = moe(ffn_in, weights, pre, a)
        trace["moe_picks.%d" % i] = picks
        trace["ffn_out.%d" % i] = out.copy()
        copies = hc_post(out, hidden, qf, cf)
        collapsed = hc_pre(copies, pf)
        trace["collapsed.%d" % i] = collapsed.copy()
    return rms_norm(collapsed, weights.get("output_norm.weight"), a["eps"])


def correct(h, prev, weights, embed, positions_all, ctx_latent, ctx_index, a, freqs, trace=None):
    """Correct the hidden rows h [n, D] given each slot's previous token; slot k reads block keys 0..k."""
    n = h.shape[0]
    positions = positions_all[:n]
    c = "corr."
    scale = a["head_dim"] ** -0.5
    hn = rms_norm(h, weights.get(c + "hidden_norm.weight"), a["eps"])
    en = rms_norm(embed[prev], weights.get(c + "embed_norm.weight"), a["eps"])
    x = np.concatenate([hn, en], axis=-1)
    fg = weights.get(c + "ffn_gate.weight")
    fu = weights.get(c + "ffn_up.weight")
    fd = weights.get(c + "ffn_down.weight")
    delta = (silu(x @ fg.T) * (x @ fu.T)) @ fd.T
    del fg, fu, fd
    qa = weights.get(c + "attn_q_a.weight")
    q = rms_norm(x @ qa.T, weights.get(c + "attn_q_a_norm.weight"), a["eps"])
    del qa
    qb = weights.get(c + "attn_q_b.weight")
    q = apply_rope((q @ qb.T).reshape(n, a["heads"], -1), positions, freqs)
    del qb
    idx = np.where(ctx_index < len(ctx_latent), ctx_index, -1)
    read = sparse_attention(q, ctx_latent, idx, weights.get(c + "attn_sinks.weight"), scale)
    kv = weights.get(c + "attn_kv.weight")
    keys = rms_norm(x @ kv.T, weights.get(c + "attn_kv_a_norm.weight"), a["eps"])
    del kv
    keys = apply_rope(keys, positions, freqs)
    bg = weights.get(c + "block_gate.weight")
    bb = weights.get(c + "block_gate_bias.weight")
    gate = np.tanh(x @ bg.T + bb[:, :n].T)
    del bg, bb
    rb = weights.get(c + "block_rel_bias.weight")
    bs = weights.get(c + "block_sinks.weight")
    for k in range(n):
        logits = np.einsum("hd,jd->hj", q[k], keys[:k + 1]) * scale + rb[:, k - np.arange(k + 1)]
        top = np.maximum(logits.max(-1, keepdims=True), bs[:, None])
        p = np.exp(logits - top)
        p /= p.sum(-1, keepdims=True) + np.exp(bs[:, None] - top)
        read[k] += gate[k][:, None] * (p @ keys[:k + 1])
    if trace is not None:
        trace["corr_read"] = read.copy()
    return h + delta + grouped_output(read, positions, weights, c, a, freqs)


def forward(weights, embed, head, inputs, a, trace=None):
    """Run one DFly2 block; returns trace with logits [block, vocab], drafts [block-1], etc."""
    if trace is None:
        trace = {}
    a = normalize_args(a)
    block = a["block"]
    freqs = rope_frequencies(a)
    if getattr(weights, "is_lazy", False):
        weights.set_cache_prefixes(())
    h = draft(weights, embed, inputs, a, freqs, trace)
    trace["draft_hidden"] = h.copy()
    if getattr(weights, "is_lazy", False):
        weights.set_cache_prefixes(("corr.",))
    prev = np.full(block, int(inputs["anchor"]), dtype=np.int64)
    logits_dtype = np.result_type(h.dtype, head.dtype)
    logits = np.zeros((block, a["vocab"]), dtype=logits_dtype)
    ctx_lat = inputs["ctx_latent"][-1]
    ctx_idx = inputs["ctx_index"][-1]
    positions = inputs["positions"]
    for k in range(block):
        if k >= 2:
            prev[k] = int(np.argmax(logits[k - 1]))
        ck = correct(h[:k + 1], prev[:k + 1], weights, embed, positions, ctx_lat, ctx_idx, a, freqs, None)
        logits[k] = ck[k] @ head.T
    corrected = correct(h, prev, weights, embed, positions, ctx_lat, ctx_idx, a, freqs, trace)
    trace["corrected"] = corrected
    trace["prev_tokens"] = prev
    trace["logits"] = logits
    trace["drafts"] = np.argmax(logits[1:], axis=-1)
    return trace


# ---------------------------------------------------------------------------
# tiny fixture reconstruction (from the committed golden's seeds)
# ---------------------------------------------------------------------------

def _mask64(x):
    return x & 0xFFFFFFFFFFFFFFFF


class _SplitMix64:
    """The trunk fixture's PRNG, as tests/fixture_deepseek4.py documents."""

    def __init__(self, seed):
        self.state = _mask64(seed)

    def next(self):
        self.state = _mask64(self.state + 0x9E3779B97F4A7C15)
        z = self.state
        z = _mask64((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9)
        z = _mask64((z ^ (z >> 27)) * 0x94D049BB133111EB)
        return z ^ (z >> 31)


def _uniform(seed, name, count, amp, base=0.0):
    rng = _SplitMix64(int(seed) * 1000003 + zlib.crc32(name.encode("utf-8")))
    return [base + amp * (((rng.next() >> 40) - (1 << 23)) / float(1 << 23)) for _ in range(count)]


def trunk_embed_head(ref_doc, vocab, hidden, dtype=np.float64):
    """The tiny trunk's embedding and head from deepseek41_reference.json's seed."""
    seed = int(ref_doc["seed"])
    ta = ref_doc.get("args", {})
    if ta and (int(ta.get("vocab_size", vocab)) != vocab or int(ta.get("dim", hidden)) != hidden):
        raise SystemExit("trunk reference args (vocab=%r, dim=%r) do not match tiny drafter (vocab=%d, hidden=%d)"
                         % (ta.get("vocab_size"), ta.get("dim"), vocab, hidden))
    embed = np.array(_uniform(seed, "embed.weight", vocab * hidden, 1.0), dtype=np.float32).astype(dtype).reshape(vocab, hidden)
    head = np.array(_uniform(seed, "head.weight", vocab * hidden, 2.0 ** -3), dtype=np.float32).astype(dtype).reshape(vocab, hidden)
    return embed, head


def tiny_state(a, dtype=np.float64):
    """Seeded tiny drafter weights, exactly as the reference's tiny_state draws them."""
    rng = np.random.default_rng(int(a["seed"]))
    w = {}
    shapes = expected_shapes(a)
    for name in sorted(shapes):
        shape = shapes[name]
        if "norm" in name:
            v = 1.0 + 0.1 * rng.standard_normal(shape)
        elif len(shape) == 1 or "bias" in name or name.endswith("scale.weight"):
            v = 0.5 * rng.standard_normal(shape)
        else:
            v = rng.standard_normal(shape) / math.sqrt(shape[-1])
        w[name] = v.astype(np.float32).astype(dtype)
    return w


def tiny_inputs(a, case, dtype=np.float64):
    """One synthetic tiny block at anchor position 100 (seed+1+case), as tiny_inputs draws it."""
    rng = np.random.default_rng(int(a["seed"]) + 1 + int(case))
    start = 100
    freqs = rope_frequencies(a)
    lat, idx = [], []
    for i in range(a["layers"]):
        raw = rng.standard_normal((a["ctx"], a["head_dim"]))
        lat.append(apply_rope(raw, np.arange(start - a["ctx"], start), freqs).astype(np.float32).astype(dtype))
        picks = np.stack([rng.permutation(a["ctx"])[:a["picks"]] for _ in range(a["block"])])
        picks[:, -2:] = -1
        if i == a["layers"] - 1:
            picks[3] = -1
        idx.append(np.concatenate([picks, np.tile(a["ctx"] + np.arange(a["block"]), (a["block"], 1))], axis=1).astype(np.int32))
    prev = rng.standard_normal(a["hidden"]).astype(np.float32).astype(dtype)
    return {"anchor": 7, "positions": np.arange(start, start + a["block"], dtype=np.int64),
            "prev_hidden": prev, "ctx_latent": lat, "ctx_index": idx}


def filled(salt, n, shift):
    """Exact F32 values in [-1000, 1000] / 2^shift from the reference's integer hash."""
    k = np.arange(int(n), dtype=np.uint64) + np.uint64(int(salt) * 1000003)
    return ((k * np.uint64(2654435761)) % np.uint64(2001)).astype(np.float64) / (2.0 ** int(shift)) - 1000.0 / (2.0 ** int(shift))


def paired_inputs(a, case, dtype=np.float64):
    """Runtime-shaped tiny block: window W=128, pool P=128, picks from `case`."""
    W, P = 128, 128
    D, salt, shift = a["head_dim"], int(case["salt"]), int(case["shift"])
    pool = filled(salt + 3, P * 2 * D, shift).reshape(P, 2 * D)[:, :D]
    lat, idx = [], []
    for i in range(a["layers"]):
        layer = filled(salt + i, W * D, shift).reshape(W, D)
        lat.append(np.concatenate([layer, pool], axis=0).astype(dtype))
        picks = np.array(case["picks"][i], dtype=np.int64)
        row = np.concatenate([np.arange(W), np.where(picks >= 0, W + picks, -1), W + P + np.arange(a["block"])]).astype(np.int64)
        idx.append(np.tile(row, (a["block"], 1)).astype(np.int32))
    prev = filled(salt + 4, a["hidden"], shift).astype(dtype)
    return {"anchor": int(case["anchor"]), "positions": (W + np.arange(a["block"])).astype(np.int64),
            "prev_hidden": prev, "ctx_latent": lat, "ctx_index": idx}


# ---------------------------------------------------------------------------
# .npz / dump IO and validation
# ---------------------------------------------------------------------------

def load_npz_inputs(path):
    """Read an inputs .npz; returns arrays (not yet validated against args)."""
    with np.load(path, allow_pickle=False) as z:
        files = set(z.files)
        if "anchor" not in files or "positions" not in files or "prev_hidden" not in files:
            raise SystemExit("%s: inputs npz needs anchor, positions and prev_hidden" % path)
        stages = sorted({int(k.split(".", 1)[1]) for k in files if k.startswith("ctx_latent.")})
        idx_stages = sorted({int(k.split(".", 1)[1]) for k in files if k.startswith("ctx_index.")})
        if stages != idx_stages:
            raise SystemExit("%s: ctx_latent stages %s != ctx_index stages %s" % (path, stages, idx_stages))
        raw = {
            "anchor": int(np.asarray(z["anchor"]).reshape(())),
            "positions": np.asarray(z["positions"], dtype=np.int64).reshape(-1),
            "prev_hidden": np.asarray(z["prev_hidden"], dtype=np.float64),
            "ctx_latent": [np.asarray(z["ctx_latent.%d" % i], dtype=np.float64) for i in stages],
            "ctx_index": [np.asarray(z["ctx_index.%d" % i], dtype=np.int64) for i in stages],
            "stages": stages,
        }
    return raw


def prepare_inputs(raw, a, dtype):
    """Validate input shapes/indices and cast floats to dtype. Returns normalized inputs."""
    dtype = np.dtype(dtype)
    block, D, hd, L = a["block"], a["hidden"], a["head_dim"], a["layers"]
    stages = raw.get("stages", list(range(len(raw["ctx_latent"]))))
    if stages != list(range(L)):
        raise SystemExit("inputs stages %s do not match args.layers=%d" % (stages, L))
    anchor = int(raw["anchor"])
    if not (0 <= anchor < a["vocab"]):
        raise SystemExit("anchor %d outside target vocab %d" % (anchor, a["vocab"]))
    positions = np.asarray(raw["positions"], dtype=np.int64).reshape(-1)
    if positions.shape[0] < block:
        raise SystemExit("positions has %d entries, need at least block=%d" % (positions.shape[0], block))
    prev = np.asarray(raw["prev_hidden"], dtype=dtype)
    if prev.shape != (D,):
        raise SystemExit("prev_hidden shape %s, expected (%d,)" % (prev.shape, D))
    lat_out, idx_out = [], []
    for i in range(L):
        lat = np.asarray(raw["ctx_latent"][i], dtype=dtype)
        idx = np.asarray(raw["ctx_index"][i], dtype=np.int64)
        if lat.ndim != 2 or lat.shape[1] != hd:
            raise SystemExit("ctx_latent.%d shape %s, expected (rows, %d)" % (i, lat.shape, hd))
        if idx.ndim != 2 or idx.shape[0] < block:
            raise SystemExit("ctx_index.%d shape %s, expected (>=%d, keys)" % (i, idx.shape, block))
        max_valid = lat.shape[0] + block
        bad_lo = idx < -1
        bad_hi = idx >= max_valid
        if bad_lo.any() or bad_hi.any():
            lo = int(idx.min()) if idx.size else -1
            hi = int(idx.max()) if idx.size else -1
            raise SystemExit("ctx_index.%d has indices outside [-1, %d] (min %d, max %d)" % (i, max_valid - 1, lo, hi))
        lat_out.append(np.ascontiguousarray(lat))
        idx_out.append(idx)
    return {"anchor": anchor, "positions": positions, "prev_hidden": np.ascontiguousarray(prev),
            "ctx_latent": lat_out, "ctx_index": idx_out}


def load_target_npz(path, dtype=np.float32):
    """Read token_embd.weight / output.weight from an .npz (aliases embed.weight/head.weight)."""
    with np.load(path, allow_pickle=False) as z:
        files = set(z.files)
        embed_key = "token_embd.weight" if "token_embd.weight" in files else ("embed.weight" if "embed.weight" in files else None)
        head_key = "output.weight" if "output.weight" in files else ("head.weight" if "head.weight" in files else None)
        if embed_key is None or head_key is None:
            raise SystemExit("%s: target npz needs token_embd.weight and output.weight" % path)
        embed = np.asarray(z[embed_key], dtype=dtype)
        head = np.asarray(z[head_key], dtype=dtype)
    return embed, head


def prepare_target(embed, head, a, dtype):
    """Validate target embedding/head, set vocab, check mask id."""
    dtype = np.dtype(dtype)
    embed = np.asarray(embed, dtype=dtype)
    head = np.asarray(head, dtype=dtype)
    if embed.ndim != 2 or head.ndim != 2:
        raise SystemExit("target embedding/head must be 2-D, got %s and %s" % (embed.shape, head.shape))
    if embed.shape[1] != a["hidden"] or head.shape[1] != a["hidden"]:
        raise SystemExit("target width %d/%d does not match hidden=%d" % (embed.shape[1], head.shape[1], a["hidden"]))
    if embed.shape[0] != head.shape[0] or embed.shape[0] < 1:
        raise SystemExit("target embedding rows %d != head rows %d" % (embed.shape[0], head.shape[0]))
    if not np.isfinite(embed).all() or not np.isfinite(head).all():
        raise SystemExit("target embedding/head contain non-finite values")
    a = dict(a)
    a["vocab"] = int(embed.shape[0])
    if a["mask_id"] >= a["vocab"]:
        raise SystemExit("mask_id=%d is outside target vocabulary %d (supply the real target embed/head, or use "
                         "--synthetic / a reduced target with --mask-id)" % (a["mask_id"], a["vocab"]))
    return embed, head, a


def validate_weight_dict(weights, a):
    """Check a DictWeights set against the expected names/shapes (target weights are optional)."""
    expected = expected_shapes(a)
    need = set(expected) - set(TARGET_NAMES)
    have = set(weights.weights)
    missing = sorted(need - have)
    if missing:
        raise SystemExit("weights missing %d tensors: %s" % (len(missing), ", ".join(missing[:8])))
    bad = []
    for name in sorted(need):
        got = weights.weights[name].shape
        if got != expected[name]:
            bad.append("%s: got %s expected %s" % (name, got, expected[name]))
    for name in TARGET_NAMES:
        if name in weights.weights and weights.weights[name].shape != expected[name]:
            bad.append("%s: got %s expected %s" % (name, weights.weights[name].shape, expected[name]))
    if bad:
        raise SystemExit("weight shape mismatches:\n  " + "\n  ".join(bad))


def save_inputs_npz(path, inputs):
    payload = {
        "anchor": np.int32(inputs["anchor"]),
        "positions": np.asarray(inputs["positions"], dtype=np.int32),
        "prev_hidden": np.asarray(inputs["prev_hidden"], dtype=np.float32),
    }
    for i, v in enumerate(inputs["ctx_latent"]):
        payload["ctx_latent.%d" % i] = np.asarray(v, dtype=np.float32)
    for i, v in enumerate(inputs["ctx_index"]):
        payload["ctx_index.%d" % i] = np.asarray(v, dtype=np.int32)
    np.savez(path, **payload)


def save_weights_npz(path, weights):
    np.savez(path, **{k: np.asarray(v, dtype=np.float32) for k, v in weights.items()})


def save_trace_npy(out_dir, trace):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for k, v in trace.items():
        v = np.asarray(v)
        np.save(out / (k + ".npy"), v.astype(np.float32) if v.dtype.kind == "f" else v.astype(np.int32))


def write_args_json(path, a):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(a, f, indent=1)
        f.write("\n")


def compare_trace_dir(trace, ref_dir):
    """Compare trace arrays to saved .npy files in ref_dir; returns {name: result}."""
    ref_dir = Path(ref_dir)
    names = set(trace)
    saved = {p.stem for p in ref_dir.glob("*.npy")}
    common = sorted(names & saved)
    out = {}
    for name in common:
        want = np.load(ref_dir / (name + ".npy"))
        got = np.asarray(trace[name])
        if got.shape != want.shape:
            out[name] = {"shape_mismatch": [list(got.shape), list(want.shape)]}
            continue
        if want.dtype.kind == "f":
            # compare in the saved dtype (the dumps store F32 trace arrays)
            diff = float(np.max(np.abs(got.astype(want.dtype).astype(np.float64) - want.astype(np.float64)))) if want.size else 0.0
            out[name] = {"max_abs": diff, "shape": list(want.shape)}
        else:
            eq = bool(np.array_equal(got.astype(np.int64), want.astype(np.int64)))
            out[name] = {"equal": eq, "mismatches": int(np.count_nonzero(got.astype(np.int64) != want.astype(np.int64))),
                         "shape": list(want.shape)}
    return out


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ---------------------------------------------------------------------------
# tiny golden mode
# ---------------------------------------------------------------------------

def _golden_comparison(trace, case):
    got = trace["logits"].astype(np.float64)
    want = np.asarray(case["logits"], dtype=np.float64)
    d = np.abs(got - want)
    drafts_got = trace["drafts"].tolist()
    prev_got = trace["prev_tokens"].tolist()
    top = np.sort(got[1:], axis=-1)
    margins = top[:, -1] - top[:, -2]
    res = {
        "drafts_got": drafts_got,
        "drafts_want": list(case["drafts"]),
        "drafts_ok": drafts_got == list(case["drafts"]),
        "prev_got": prev_got,
        "prev_want": list(case["prev_tokens"]),
        "prev_ok": prev_got == list(case["prev_tokens"]),
        "max_abs_all_rows": float(d.max()),
        "max_abs_draft_rows": float(d[1:].max()),
        "argmax_draft_rows_ok": bool(np.array_equal(np.argmax(got[1:], -1), np.argmax(want[1:], -1))),
        "least_margin_got": float(margins.min()),
        "least_margin_want": (float(case["least_draft_margin"]) if "least_draft_margin" in case else None),
    }
    if "margins" in case:
        res["margins_got"] = [float(x) for x in margins]
        res["margins_want"] = list(case["margins"])
        res["max_abs_margin"] = float(np.max(np.abs(margins - np.asarray(case["margins"], dtype=np.float64))))
    return res


def _load_oracle(path):
    spec = importlib.util.spec_from_file_location("dfly2_reference_oracle", str(path))
    if spec is None or spec.loader is None:
        raise SystemExit("cannot load oracle module %s" % path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cmd_tiny(ns):
    golden_path = Path(ns.golden)
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    a = normalize_args(golden["args"])
    dtype = np.dtype(ns.dtype or "float64")
    if dtype != np.float64:
        print("note: tiny golden is defined in float64; running in %s" % dtype)
    w = tiny_state(a, dtype=dtype)
    cases = golden.get("cases", [])
    if ns.cases:
        wanted = {int(x) for x in ns.cases.split(",") if x.strip()}
        cases = [c for c in cases if int(c["case"]) in wanted]
    summary = {"args": a, "compute_dtype": str(dtype), "cases": [], "paired": []}
    tmp_weights = DictWeights(w)
    for case in cases:
        inp = tiny_inputs(a, int(case["case"]), dtype=dtype)
        trace = forward(tmp_weights, w["token_embd.weight"], w["output.weight"], inp, a)
        res = _golden_comparison(trace, case)
        res["case"] = int(case["case"])
        summary["cases"].append(res)
        print("tiny case %d: max|logits| all rows %.3g, draft rows %.3g; drafts %s; prev %s; "
              "least margin %.6g (golden %.6g)"
              % (res["case"], res["max_abs_all_rows"], res["max_abs_draft_rows"],
                 "OK" if res["drafts_ok"] else "MISMATCH %s vs %s" % (res["drafts_got"], res["drafts_want"]),
                 "OK" if res["prev_ok"] else "MISMATCH %s vs %s" % (res["prev_got"], res["prev_want"]),
                 res["least_margin_got"], res["least_margin_want"]))
        if ns.oracle:
            oracle = _load_oracle(ns.oracle)
            w_ref = oracle.tiny_state(a)
            wd = max(float(np.max(np.abs(w[k] - np.asarray(w_ref[k], dtype=np.float64)))) for k in w_ref)
            inp_ref = oracle.tiny_inputs(a, int(case["case"]))
            in_max = float(np.max(np.abs(inp["prev_hidden"] - inp_ref["prev_hidden"])))
            for i in range(a["layers"]):
                in_max = max(in_max, float(np.max(np.abs(inp["ctx_latent"][i] - inp_ref["ctx_latent"][i]))))
            idx_ok = all(np.array_equal(inp["ctx_index"][i], inp_ref["ctx_index"][i]) for i in range(a["layers"]))
            trace_ref = oracle.forward(w_ref, inp_ref, a)
            ref_d = np.abs(trace["logits"].astype(np.float64) - trace_ref["logits"].astype(np.float64))
            res["oracle"] = {"weights_max_abs": wd, "inputs_max_abs": in_max, "ctx_index_equal": idx_ok,
                             "logits_max_abs": float(ref_d.max()), "draft_rows_max_abs": float(ref_d[1:].max()),
                             "drafts_equal": trace["drafts"].tolist() == np.asarray(trace_ref["drafts"]).tolist()}
            print("  oracle: weights max|d| %.3g, inputs max|d| %.3g, ctx_index equal %s; "
                  "logits max|d| %.3g (draft rows %.3g), drafts equal %s"
                  % (wd, in_max, idx_ok, float(ref_d.max()), float(ref_d[1:].max()),
                     trace["drafts"].tolist() == np.asarray(trace_ref["drafts"]).tolist()))

    paired_cases = golden.get("paired", [])
    if paired_cases:
        ref_path = Path(ns.trunk_ref) if ns.trunk_ref else golden_path.with_name("deepseek41_reference.json")
        if not ref_path.exists():
            raise SystemExit("paired cases need the tiny trunk reference: pass --trunk-ref (looked for %s)" % ref_path)
        ref_doc = json.loads(ref_path.read_text(encoding="utf-8"))
        trunk_embed, trunk_head = trunk_embed_head(ref_doc, a["vocab"], a["hidden"], dtype=dtype)
        paired_weights = dict(w)
        paired_weights["token_embd.weight"] = trunk_embed
        paired_weights["output.weight"] = trunk_head
        pweights = DictWeights(paired_weights)
        for case in paired_cases:
            inp = paired_inputs(a, case, dtype=dtype)
            trace = forward(pweights, trunk_embed, trunk_head, inp, a)
            res = _golden_comparison(trace, case)
            res["salt"] = int(case["salt"])
            summary["paired"].append(res)
            print("paired salt %d: max|logits| draft rows %.3g, all rows %.3g; drafts %s; prev %s; "
                  "margins max|d| %.3g"
                  % (res["salt"], res["max_abs_draft_rows"], res["max_abs_all_rows"],
                     "OK" if res["drafts_ok"] else "MISMATCH %s vs %s" % (res["drafts_got"], res["drafts_want"]),
                     "OK" if res["prev_ok"] else "MISMATCH",
                     res.get("max_abs_margin", float("nan"))))
            if ns.oracle:
                oracle = _load_oracle(ns.oracle)
                # compare our paired inputs to the oracle's, and full float64 forward
                inp_ref = oracle.paired_inputs(a, case)
                in_max = float(np.max(np.abs(inp["prev_hidden"] - inp_ref["prev_hidden"])))
                for i in range(a["layers"]):
                    in_max = max(in_max, float(np.max(np.abs(inp["ctx_latent"][i] - inp_ref["ctx_latent"][i]))))
                idx_ok = all(np.array_equal(inp["ctx_index"][i], inp_ref["ctx_index"][i]) for i in range(a["layers"]))
                w_ref = oracle.tiny_state(a)
                w_ref.update({"token_embd.weight": trunk_embed, "output.weight": trunk_head})
                trace_ref = oracle.forward(w_ref, inp_ref, a)
                ref_d = np.abs(trace["logits"].astype(np.float64) - trace_ref["logits"].astype(np.float64))
                res["oracle"] = {"inputs_max_abs": in_max, "ctx_index_equal": idx_ok,
                                 "logits_max_abs": float(ref_d.max()), "draft_rows_max_abs": float(ref_d[1:].max()),
                                 "drafts_equal": trace["drafts"].tolist() == np.asarray(trace_ref["drafts"]).tolist()}
                print("  oracle: inputs max|d| %.3g, ctx_index equal %s; logits max|d| %.3g (draft rows %.3g), drafts equal %s"
                      % (in_max, idx_ok, float(ref_d.max()), float(ref_d[1:].max()),
                         trace["drafts"].tolist() == np.asarray(trace_ref["drafts"]).tolist()))

    if ns.dump_dir:
        out = Path(ns.dump_dir)
        out.mkdir(parents=True, exist_ok=True)
        write_args_json(out / "args.json", a)
        save_weights_npz(out / "weights.npz", w)
        case = cases[0] if cases else {"case": 0}
        inp = tiny_inputs(a, int(case["case"]), dtype=dtype)
        save_inputs_npz(out / "inputs.npz", inp)
        # trace for the first case (or paired[0] if no cases)
        if cases:
            trace = forward(DictWeights(w), w["token_embd.weight"], w["output.weight"], inp, a)
        else:
            ref_path = Path(ns.trunk_ref) if ns.trunk_ref else golden_path.with_name("deepseek41_reference.json")
            ref_doc = json.loads(ref_path.read_text(encoding="utf-8"))
            te, th = trunk_embed_head(ref_doc, a["vocab"], a["hidden"], dtype=dtype)
            inp = paired_inputs(a, paired_cases[0], dtype=dtype)
            trace = forward(DictWeights(dict(w, **{"token_embd.weight": te, "output.weight": th})), te, th, inp, a)
        save_trace_npy(out, trace)
        print("wrote tiny fixture + trace to %s (weights.npz, inputs.npz, args.json, *.npy)" % out)

    worst = max([c["max_abs_draft_rows"] for c in summary["cases"]] +
                [p["max_abs_draft_rows"] for p in summary["paired"]], default=0.0)
    ok = all(c["drafts_ok"] and c["prev_ok"] for c in summary["cases"]) and \
         all(p["drafts_ok"] and p["prev_ok"] for p in summary["paired"])
    tol = float(ns.tolerance)
    print("tiny summary: worst draft-row |logits| error %.3g (tolerance %.3g), drafts/prev %s"
          % (worst, tol, "OK" if ok else "MISMATCH"))
    summary["worst_draft_logits_abs_error"] = worst
    summary["drafts_and_prev_ok"] = ok
    if ns.json:
        Path(ns.json).write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    if not ok or worst > tol:
        return 1
    return 0


# ---------------------------------------------------------------------------
# npz / dump mode
# ---------------------------------------------------------------------------

def cmd_npz(ns):
    dtype = np.dtype(ns.dtype or "float64")
    weights_path = Path(ns.weights) if ns.weights else None
    inputs_path = Path(ns.inputs) if ns.inputs else None
    args_path = Path(ns.args_json) if ns.args_json else None
    dump_dir = Path(ns.dir) if ns.dir else None
    if dump_dir:
        weights_path = weights_path or dump_dir / "weights.npz"
        inputs_path = inputs_path or dump_dir / "inputs.npz"
        args_path = args_path or dump_dir / "args.json"
    if weights_path is None or inputs_path is None or args_path is None:
        raise SystemExit("npz mode needs --dir or --weights, --inputs and --args-json")
    a = normalize_args(json.loads(args_path.read_text(encoding="utf-8")))
    raw_inputs = load_npz_inputs(inputs_path)
    # weights + optional target inside weights.npz
    with np.load(weights_path, allow_pickle=False) as z:
        wdict = {k: np.asarray(z[k], dtype=dtype) for k in z.files}
    target_path = Path(ns.target_npz) if ns.target_npz else None
    if "token_embd.weight" in wdict and "output.weight" in wdict:
        embed = wdict.pop("token_embd.weight")
        head = wdict.pop("output.weight")
    elif target_path is not None:
        embed, head = load_target_npz(target_path, dtype)
    elif dump_dir and (dump_dir / "target.npz").exists():
        embed, head = load_target_npz(dump_dir / "target.npz", dtype)
    else:
        raise SystemExit("weights.npz has no token_embd.weight/output.weight: pass --target-npz")
    # weights dict may contain only the 94 drafter tensors
    drafter = {k: v for k, v in wdict.items() if k not in TARGET_NAMES}
    w = DictWeights(drafter)
    embed, head, a = prepare_target(embed, head, a, dtype)
    validate_weight_dict(w, a)
    inputs = prepare_inputs(raw_inputs, a, dtype)
    t0 = time.time()
    trace = forward(w, embed, head, inputs, a)
    dt = time.time() - t0
    cmp_res = {}
    if dump_dir and any(dump_dir.glob("*.npy")):
        cmp_res = compare_trace_dir(trace, dump_dir)
    print("npz forward: logits %s, drafts %s, prev %s; %.2fs; target vocab %d; %d drafter tensors"
          % (list(trace["logits"].shape), trace["drafts"].tolist(), trace["prev_tokens"].tolist(), dt,
             a["vocab"], len(w.weights)))
    if cmp_res:
        for k in sorted(cmp_res):
            r = cmp_res[k]
            if "max_abs" in r:
                print("  vs saved %-16s max|d| %.3g" % (k, r["max_abs"]))
            elif "equal" in r:
                print("  vs saved %-16s %s" % (k, "equal" if r["equal"] else "MISMATCH (%d)" % r["mismatches"]))
            else:
                print("  vs saved %-16s shape mismatch %s" % (k, r["shape_mismatch"]))
    summary = {"args": a, "compute_dtype": str(dtype), "drafts": trace["drafts"].tolist(),
               "prev_tokens": trace["prev_tokens"].tolist(),
               "logits_shape": list(trace["logits"].shape),
               "logits_min": float(trace["logits"].min()), "logits_max": float(trace["logits"].max()),
               "seconds": dt, "compare": cmp_res}
    if ns.dump_dir:
        out = Path(ns.dump_dir)
        out.mkdir(parents=True, exist_ok=True)
        write_args_json(out / "args.json", a)
        save_weights_npz(out / "weights.npz", {**w.weights, "token_embd.weight": embed, "output.weight": head})
        save_inputs_npz(out / "inputs.npz", inputs)
        save_trace_npy(out, trace)
        print("wrote args.json, weights.npz, inputs.npz and trace *.npy to %s" % out)
    if ns.json:
        Path(ns.json).write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    worst = max([r.get("max_abs", 0.0) for r in cmp_res.values()], default=0.0)
    bad_int = any((r.get("equal") is False) or ("shape_mismatch" in r) for r in cmp_res.values())
    tol = float(ns.tolerance)
    if cmp_res and (worst > tol or bad_int):
        print("FAIL: worst saved-trace |d| %.3g (tolerance %.3g), integer/shape mismatches %s"
              % (worst, tol, bad_int))
        return 1
    return 0


# ---------------------------------------------------------------------------
# GGUF mode
# ---------------------------------------------------------------------------

def gguf_args(w, embed_rows=0):
    """Build the forward's args from the DFly2 GGUF metadata and tensor shapes."""
    kv, idx = w.kv, w.index

    def req(key):
        if key not in kv:
            raise SystemExit("%s: missing metadata key %s" % (w.path, key))
        return kv[key]

    def tshape(name):
        if name not in idx:
            raise SystemExit("%s: missing tensor %s" % (w.path, name))
        return idx[name][1]

    if kv.get("general.architecture") != "dflash":
        raise SystemExit("%s: architecture %r is not dflash" % (w.path, kv.get("general.architecture")))
    if kv.get("dflash.kind") != "dfly2":
        raise SystemExit("%s: dflash.kind %r is not dfly2" % (w.path, kv.get("dflash.kind")))
    for key, want, why in (
        ("dflash.attention.causal", False, "causal block attention is not DFly2"),
        ("dflash.sample_from_anchor", False, "sample_from_anchor must be false"),
        ("dflash.has_confidence_head", False, "has_confidence_head must be false"),
        ("dflash.hyper_connection.single_pass", True, "hyper_connection.single_pass must be true"),
        ("dflash.expert_weights_norm", True, "expert_weights_norm must be true"),
    ):
        if key in kv and bool(kv[key]) is not want:
            raise SystemExit("%s: %s (%r): %s" % (w.path, key, kv[key], why))
    for key in ("dflash.sample_from_anchor", "dflash.hyper_connection.single_pass"):
        if key not in kv:
            raise SystemExit("%s: missing metadata key %s" % (w.path, key))
    if "dflash.has_confidence_head" in kv and bool(kv["dflash.has_confidence_head"]):
        raise SystemExit("%s: has_confidence_head must be false" % w.path)
    if "dflash.attention.causal" in kv and bool(kv["dflash.attention.causal"]):
        raise SystemExit("%s: causal block attention is not DFly2" % w.path)
    if "dflash.expert_gating_func" in kv and int(kv["dflash.expert_gating_func"]) != 4:
        raise SystemExit("%s: expert_gating_func %r is not 4 (sqrt softplus)" % (w.path, kv["dflash.expert_gating_func"]))
    layers = int(req("dflash.block_count"))
    block = int(req("dflash.block_size"))
    hidden = int(req("dflash.embedding_length"))
    heads = int(req("dflash.attention.head_count"))
    head_dim = int(req("dflash.attention.key_length"))
    if int(kv.get("dflash.attention.value_length", head_dim)) != head_dim:
        raise SystemExit("%s: key_length != value_length" % w.path)
    if int(kv.get("dflash.attention.head_count_kv", 1)) != 1:
        raise SystemExit("%s: head_count_kv must be 1 (latent MQA)" % w.path)
    rope_dim = int(req("dflash.rope.dimension_count"))
    rope_theta = float(req("dflash.rope.freq_base"))
    if kv.get("dflash.rope.scaling.type") != "yarn":
        raise SystemExit("%s: rope scaling %r is not yarn" % (w.path, kv.get("dflash.rope.scaling.type")))
    rope_factor = float(req("dflash.rope.scaling.factor"))
    rope_orig = int(req("dflash.rope.scaling.original_context_length"))
    beta_fast = float(req("dflash.rope.scaling.yarn_beta_fast"))
    beta_slow = float(req("dflash.rope.scaling.yarn_beta_slow"))
    q_lora = int(req("dflash.attention.q_lora_rank"))
    o_groups = int(req("dflash.attention.output_group_count"))
    o_lora = int(req("dflash.attention.output_lora_rank"))
    experts = int(req("dflash.expert_count"))
    experts_used = int(req("dflash.expert_used_count"))
    expert_ff = int(req("dflash.expert_feed_forward_length"))
    if "dflash.feed_forward_length" in kv and int(kv["dflash.feed_forward_length"]) != expert_ff:
        raise SystemExit("%s: dflash.feed_forward_length %r != expert_feed_forward_length %d"
                         % (w.path, kv["dflash.feed_forward_length"], expert_ff))
    shared = int(kv.get("dflash.expert_shared_count", 1))
    hc = int(req("dflash.hyper_connection.count"))
    sinkhorn = int(req("dflash.hyper_connection.sinkhorn_iterations"))
    hc_eps = float(req("dflash.hyper_connection.epsilon"))
    eps = float(req("dflash.attention.layer_norm_rms_epsilon"))
    route_scale = float(req("dflash.expert_weights_scale"))
    target_kv = [int(x) for x in req("dflash.target_kv_layers")]
    target_idx = [int(x) for x in req("dflash.target_index_layers")]
    if target_kv != target_idx:
        raise SystemExit("%s: target_kv_layers %s != target_index_layers %s" % (w.path, target_kv, target_idx))
    if len(target_kv) != layers:
        raise SystemExit("%s: target_kv_layers has %d entries for %d stages" % (w.path, len(target_kv), layers))
    clamp_exp = [float(x) for x in req("dflash.swiglu_clamp_exp")]
    clamp_shexp = [float(x) for x in kv.get("dflash.swiglu_clamp_shexp", clamp_exp)]
    if len(clamp_exp) != layers or len(clamp_shexp) != layers:
        raise SystemExit("%s: swiglu clamp arrays must have one entry per stage" % w.path)
    if any(x != clamp_exp[0] for x in clamp_exp) or any(x != clamp_exp[0] for x in clamp_shexp):
        raise SystemExit("%s: swiglu clamps differ between stages (%r / %r)" % (w.path, clamp_exp, clamp_shexp))
    mask_key = "tokenizer.ggml.mask_token_id"
    mask_id = int(req(mask_key))
    corr_gate_shape = tshape("corr.ffn_gate.weight")
    correction_ff = int(corr_gate_shape[0])
    max_block_slots = int(tshape("corr.block_gate_bias.weight")[1])
    if max_block_slots < block:
        raise SystemExit("%s: max_block_slots=%d < block=%d" % (w.path, max_block_slots, block))
    a = {
        "hidden": hidden, "heads": heads, "head_dim": head_dim, "rope_dim": rope_dim,
        "q_lora": q_lora, "o_groups": o_groups, "o_lora": o_lora,
        "experts": experts, "experts_used": experts_used, "expert_ff": expert_ff,
        "shared": shared, "layers": layers, "hc": hc, "sinkhorn": sinkhorn,
        "hc_eps": hc_eps, "eps": eps, "vocab": int(embed_rows), "block": block,
        "mask_id": mask_id, "target_layers": target_kv,
        "ctx": int(kv.get("dflash.attention.sliding_window", 0)),
        "picks": int(kv.get("dflash.attention.indexer.top_k", 0)),
        "max_block_slots": max_block_slots, "correction_ff": correction_ff,
        "rope_theta": rope_theta, "rope_factor": rope_factor, "rope_orig": rope_orig,
        "beta_fast": beta_fast, "beta_slow": beta_slow,
        "route_scale": route_scale, "swiglu_limit": clamp_exp[0],
        "dflash_flags": {
            "causal": kv.get("dflash.attention.causal"),
            "sample_from_anchor": kv.get("dflash.sample_from_anchor"),
            "has_confidence_head": kv.get("dflash.has_confidence_head"),
            "single_pass": kv.get("dflash.hyper_connection.single_pass"),
            "expert_gating_func": kv.get("dflash.expert_gating_func"),
            "expert_weights_norm": kv.get("dflash.expert_weights_norm"),
            "feed_forward_length": kv.get("dflash.feed_forward_length"),
            "rope_freq_base": kv.get("dflash.rope.freq_base"),
            "mask_token_id": kv.get("tokenizer.ggml.mask_token_id"),
        },
    }
    return normalize_args(a)


def check_gguf(w, a, sample=True):
    """Validate all GGUF tensor names, shapes, types, offsets/spans and sample-decode each one."""
    expected = expected_shapes(a)
    need = set(expected) - set(TARGET_NAMES)
    have = set(w.index)
    missing = sorted(need - have)
    extra = sorted(have - need)
    if missing or extra:
        raise SystemExit("%s: tensor set mismatch: missing=%s extra=%s" % (w.path, missing[:8], extra[:8]))
    bad = []
    for name in sorted(need):
        if w.index[name][1] != expected[name]:
            bad.append("%s: GGUF dims %s -> torch shape %s, expected %s"
                       % (name, list(w.ggml_dims[name]), w.index[name][1], expected[name]))
    if bad:
        raise SystemExit("%s: tensor shape mismatches:\n  %s" % (w.path, "\n  ".join(bad)))
    spans = w.validate_spans()
    if spans["problems"]:
        raise SystemExit("%s: tensor span problems:\n  %s" % (w.path, "\n  ".join(spans["problems"])))
    types = Counter(w.type_name(n) for n in need)
    samples = {}
    if sample:
        for name in sorted(need):
            samples[name] = w.sample_decode(name)
    return {"tensors": len(need), "types": dict(sorted(types.items())), "spans": spans, "samples": samples}


def print_gguf_map(w, a):
    expected = expected_shapes(a)
    need = set(expected) - set(TARGET_NAMES)
    print("gguf tensor map (%d drafter tensors; GGUF dims are innermost-first, torch shape reversed):" % len(need))
    for name in sorted(need):
        typ, shape, off = w.index[name]
        print("  %-38s %-5s gguf=%-26s torch=%-22s bytes=%d"
              % (name, w.type_name(name), str(list(w.ggml_dims[name])), str(list(shape)), w.tensor_bytes(name)))


def synthetic_target(a, vocab, mask_id, dtype, seed):
    rng = np.random.default_rng(int(seed))
    hidden = a["hidden"]
    embed = rng.standard_normal((vocab, hidden)).astype(dtype)
    head = (rng.standard_normal((vocab, hidden)) / math.sqrt(hidden)).astype(dtype)
    return embed, head


def synthetic_inputs(a, window, pool, picks, anchor_pos, anchor, dtype, seed):
    if window < 1 or pool < 0:
        raise SystemExit("window (%d) and pool (%d) must be non-negative/positive" % (window, pool))
    if picks < 0 or picks > pool:
        raise SystemExit("picks=%d must be in [0, pool=%d]" % (picks, pool))
    rng = np.random.default_rng(int(seed) + 17)
    block, hd = a["block"], a["head_dim"]
    lat, idx = [], []
    for _ in range(a["layers"]):
        lat.append(rng.standard_normal((window + pool, hd)).astype(dtype))
        row = np.concatenate([
            np.arange(window, dtype=np.int64),
            window + np.arange(picks, dtype=np.int64),
            window + pool + np.arange(block, dtype=np.int64),
        ])
        idx.append(np.tile(row, (block, 1)).astype(np.int32))
    prev = rng.standard_normal(a["hidden"]).astype(dtype)
    return {"anchor": int(anchor), "positions": (int(anchor_pos) + np.arange(block)).astype(np.int64),
            "prev_hidden": prev, "ctx_latent": lat, "ctx_index": idx,
            "stages": list(range(a["layers"]))}


def cmd_gguf(ns):
    dtype = np.dtype(ns.dtype or "float32")
    path = Path(ns.gguf)
    t_load = time.time()
    with GgufWeights(path, dtype=dtype) as w:
        a = gguf_args(w)
        t_args = time.time() - t_load
        chk = check_gguf(w, a, sample=True)
        t_check = time.time() - t_load - t_args
        print("gguf %s: %d metadata keys, %d tensors (types %s); shapes/dtypes %d/%d OK; "
              "payload %d bytes, data_start %d, padding %d bytes (max gap %d); sample decode %d/%d finite; "
              "args %.2fs, check %.2fs"
              % (path.name, len(w.kv), len(w.index), chk["types"], chk["tensors"], chk["tensors"],
                 chk["spans"]["payload_bytes"], chk["spans"]["data_start"], chk["spans"]["padding_bytes"],
                 chk["spans"]["max_gap"], len(chk["samples"]), chk["tensors"], t_args, t_check))
        if ns.show_map:
            print_gguf_map(w, a)
        if ns.check_only:
            if ns.json:
                Path(ns.json).write_text(json.dumps({"args": a, "check": chk}, indent=1) + "\n", encoding="utf-8")
            return 0
        w.reset_tracking()
        t0 = time.time()
        if ns.inputs:
            raw = load_npz_inputs(ns.inputs)
            target_path = Path(ns.target_npz) if ns.target_npz else None
            if target_path is not None:
                embed, head = load_target_npz(target_path, dtype)
            else:
                # allow target inside the inputs npz
                with np.load(ns.inputs, allow_pickle=False) as z:
                    if "token_embd.weight" in z.files and "output.weight" in z.files:
                        embed = np.asarray(z["token_embd.weight"], dtype=dtype)
                        head = np.asarray(z["output.weight"], dtype=dtype)
                    else:
                        raise SystemExit("--inputs has no target arrays; pass --target-npz with token_embd.weight/output.weight")
            a_run = dict(a, mask_id=int(ns.mask_id)) if ns.mask_id is not None else dict(a)
            embed, head, a_run = prepare_target(embed, head, a_run, dtype)
            inputs = prepare_inputs(raw, a_run, dtype)
            source = "inputs=%s target=%s" % (ns.inputs, ns.target_npz or ("embedded" if target_path is None else str(target_path)))
        else:
            vocab = int(ns.synthetic_vocab)
            if ns.synthetic_mask_id is not None:
                mask_id = int(ns.synthetic_mask_id)
            elif ns.mask_id is not None:
                mask_id = int(ns.mask_id)
            else:
                mask_id = vocab - 1
            anchor = int(ns.synthetic_anchor)
            if not (0 <= anchor < vocab) or not (0 <= mask_id < vocab):
                raise SystemExit("synthetic anchor/mask id outside synthetic vocab %d" % vocab)
            embed, head = synthetic_target(a, vocab, mask_id, dtype, ns.synthetic_seed)
            a_run = dict(a, vocab=vocab, mask_id=mask_id)
            a_run = normalize_args(a_run)
            window = int(ns.window) if ns.window is not None else (a["ctx"] if a["ctx"] > 0 else 128)
            topk = a["picks"] if a["picks"] > 0 else 128
            pool = int(ns.pool) if ns.pool is not None else max(topk, 128)
            picks = int(ns.picks) if ns.picks is not None else topk
            if picks > pool:
                raise SystemExit("--picks %d > pool %d" % (picks, pool))
            anchor_pos = int(ns.anchor_pos) if ns.anchor_pos is not None else window
            raw = synthetic_inputs(a_run, window, pool, picks, anchor_pos, anchor, dtype, ns.synthetic_seed)
            inputs = prepare_inputs(raw, a_run, dtype)
            source = ("synthetic (vocab=%d, mask=%d, anchor=%d @ pos %d, window=%d, pool=%d, picks=%d)"
                      % (vocab, mask_id, anchor, anchor_pos, window, pool, picks))
            if mask_id != a["mask_id"]:
                print("note: synthetic target uses mask id %d (GGUF tokenizer mask id is %d); "
                      "pass --target-npz/--inputs for a real target" % (mask_id, a["mask_id"]))
        trace = forward(w, embed, head, inputs, a_run)
        dt = time.time() - t0
        logits = trace["logits"]
        finite = bool(np.isfinite(logits).all())
        cmp_res = compare_trace_dir(trace, ns.compare_dir) if ns.compare_dir else {}
        tr = w.tracking()
        full = tr["full"]
        exp_full = set(expected_shapes(a_run)) - set(TARGET_NAMES) - set(tr["experts"])
        print("gguf forward: %s" % source)
        print("  stages=%d block=%d hidden=%d heads=%d head_dim=%d rope_dim=%d experts=%d/%d; "
              "context per stage=%s rows, picks=%s; target vocab=%d; compute dtype=%s"
              % (a_run["layers"], a_run["block"], a_run["hidden"], a_run["heads"], a_run["head_dim"],
                 a_run["rope_dim"], a_run["experts_used"], a_run["experts"],
                 [len(v) for v in inputs["ctx_latent"]],
                 [int((idx >= 0).sum(axis=1).max()) for idx in inputs["ctx_index"]], a_run["vocab"], dtype))
        print("  logits %s finite=%s min=%.5g max=%.5g rms=%.5g; drafts=%s; prev=%s; %.2fs; peak RSS %.1f MiB"
              % (list(logits.shape), finite, float(logits.min()), float(logits.max()),
                 float(np.sqrt(np.mean(logits.astype(np.float64) ** 2))),
                 trace["drafts"].tolist(), trace["prev_tokens"].tolist(), dt, peak_rss_mb()))
        print("  lazy full-tensor decode: %d/%d non-target tensors (%s); routed experts decoded per tensor: %s"
              % (len(full), len(expected_shapes(a_run)) - 2 - len(tr["experts"]),
                 "all" if set(full) >= exp_full else "missing " + ",".join(sorted(exp_full - set(full)))[:80],
                 ", ".join("%s:%d/%d" % (k.split(".")[0] + "." + k.split(".")[1] + "." + k.split(".")[2], len(v), a_run["experts"])
                           for k, v in tr["experts"].items())
                 if tr["experts"] else "none"))
        print("  payload bytes read during forward: %.1f MiB of %.1f MiB (%.1f%%)"
              % (w.bytes_read / 1048576.0, (w.file_size - w.data_start) / 1048576.0,
                 100.0 * w.bytes_read / (w.file_size - w.data_start)))
        if cmp_res:
            for k in sorted(cmp_res):
                r = cmp_res[k]
                if "max_abs" in r:
                    print("  vs saved %-16s max|d| %.3g" % (k, r["max_abs"]))
                elif "equal" in r:
                    print("  vs saved %-16s %s" % (k, "equal" if r["equal"] else "MISMATCH (%d)" % r["mismatches"]))
                else:
                    print("  vs saved %-16s shape mismatch %s" % (k, r["shape_mismatch"]))
        if not finite:
            print("FAIL: non-finite logits")
            return 1
        if ns.dump_dir:
            out = Path(ns.dump_dir)
            out.mkdir(parents=True, exist_ok=True)
            write_args_json(out / "args.json", a_run)
            save_inputs_npz(out / "inputs.npz", inputs)
            with open(out / "target.npz", "wb") as fh:
                np.savez(fh, **{"token_embd.weight": np.asarray(embed, dtype=np.float32),
                                "output.weight": np.asarray(head, dtype=np.float32)})
            save_trace_npy(out, trace)
            print("  wrote args.json, inputs.npz, target.npz and trace *.npy to %s (weights stay in the GGUF)" % out)
        summary = {
            "gguf": str(path), "check": {"tensors": chk["tensors"], "types": chk["types"],
                                         "payload_bytes": chk["spans"]["payload_bytes"],
                                         "padding_bytes": chk["spans"]["padding_bytes"],
                                         "max_gap": chk["spans"]["max_gap"]},
            "args": a_run, "source": source, "compute_dtype": str(dtype),
            "seconds": dt, "peak_rss_mib": peak_rss_mb(),
            "logits_shape": list(logits.shape), "logits_finite": finite,
            "logits_min": float(logits.min()), "logits_max": float(logits.max()),
            "drafts": trace["drafts"].tolist(), "prev_tokens": trace["prev_tokens"].tolist(),
            "tracking": {"full_tensors": len(full), "experts": {k: len(v) for k, v in tr["experts"].items()}},
            "bytes_read": w.bytes_read,
            "compare": cmp_res,
        }
        if ns.json:
            Path(ns.json).write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        return 0


# ---------------------------------------------------------------------------
# self-test of the GGML decoders
# ---------------------------------------------------------------------------

def cmd_self_test(ns):
    import struct
    ok = True

    def check(cond, msg):
        nonlocal ok
        print("  %-42s %s" % (msg, "OK" if cond else "FAIL"))
        ok = ok and bool(cond)

    print("self-test: GGML dtype decoding")
    # F32 / F16 / BF16
    f32 = np.array([1.5, -2.0, 0.25, 0.0], dtype="<f4")
    v = decode_ggml(f32.tobytes(), 0)
    check(np.array_equal(v, f32), "F32 round-trip")
    f16 = np.array([0.5, -1.25, 3.0], dtype="<f2")
    v = decode_ggml(f16.tobytes(), 1)
    check(np.array_equal(v, f16.astype(np.float32)), "F16 decode")
    bf16_u16 = np.array([0x3F80, 0xC000, 0x3F00, 0x0000], dtype="<u2")
    v = decode_ggml(bf16_u16.tobytes(), 30)
    check(np.array_equal(v, np.array([1.0, -2.0, 0.5, 0.0], dtype=np.float32)), "BF16 decode")
    # Q8_0: one block, fp16 scale 0.5 and int8 values
    qs = np.array([1, -1, 127, -128, 2, -2, 0, 7] + [0] * 24, dtype=np.int8)
    raw = struct.pack("<e", 0.5) + qs.tobytes()
    v = decode_ggml(raw, 8)
    check(np.array_equal(v, qs.astype(np.float32) * np.float32(0.5)), "Q8_0 decode (scale + int8)")
    # MXFP4: E8M0 byte then 16 bytes; low nibbles are values 0..15, high nibbles 16..31.
    lut = E2M1
    low_codes = list(range(16))
    high_codes = list(reversed(range(16)))
    raw = bytes([127] + [low_codes[j] | (high_codes[j] << 4) for j in range(16)])
    v = decode_ggml(raw, 39)
    want = np.concatenate([lut[low_codes], lut[high_codes]]).astype(np.float32)
    check(np.array_equal(v, want), "MXFP4 decode (E8M0 + E2M1, nibble order)")
    # E8M0 exponent 128 means scale 2.0
    raw2 = bytes([128] + [low_codes[j] | (high_codes[j] << 4) for j in range(16)])
    v2 = decode_ggml(raw2, 39)
    check(np.array_equal(v2, want * np.float32(2.0)), "MXFP4 E8M0 exponent bias 127")
    # rope inverse
    a = {"rope_dim": 8, "head_dim": 32, "rope_theta": 160000.0, "rope_factor": 16.0, "rope_orig": 65536,
         "beta_fast": 32.0, "beta_slow": 1.0}
    x = np.random.default_rng(1).standard_normal((3, 4, 32))
    f = rope_frequencies(a)
    y = apply_rope(apply_rope(x, np.array([5, 6, 7]), f), np.array([5, 6, 7]), f, inverse=True)
    check(np.max(np.abs(x - y)) < 1e-12, "rope inverse returns the input")
    print("self-test: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        description="NumPy reference forward for the DeepSeek-V4.1-Flash DFly2 drafter.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="See the module docstring for modes and file formats.")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("tiny", help="run the llmx tiny golden fixture (and optional float64 oracle)")
    t.add_argument("--golden", required=True, help="llmx tests/data/deepseek41_dfly2.json")
    t.add_argument("--trunk-ref", default=None, help="llmx tests/data/deepseek41_reference.json (default: beside golden)")
    t.add_argument("--cases", default=None, help="comma-separated golden case numbers (default: all)")
    t.add_argument("--oracle", default=None, help="optional dfly2_reference.py path for exact float64 diff")
    t.add_argument("--dump-dir", default=None, help="write weights.npz/inputs.npz/args.json/trace *.npy")
    t.add_argument("--tolerance", type=float, default=2e-5, help="max draft-row logits error vs golden (default 2e-5)")
    t.add_argument("--dtype", choices=("float32", "float64"), default=None, help="compute dtype (default float64)")
    t.add_argument("--json", default=None, help="write a JSON summary")
    t.set_defaults(func=cmd_tiny)

    n = sub.add_parser("npz", help="run weights + inputs from an .npz dump (or dump directory)")
    n.add_argument("--dir", default=None, help="directory holding weights.npz, inputs.npz, args.json")
    n.add_argument("--weights", default=None, help="weights .npz")
    n.add_argument("--inputs", default=None, help="inputs .npz")
    n.add_argument("--args-json", default=None, help="args.json")
    n.add_argument("--target-npz", default=None, help="target token_embd.weight/output.weight .npz")
    n.add_argument("--dump-dir", default=None, help="write a dump directory")
    n.add_argument("--tolerance", type=float, default=2e-5, help="saved-trace tolerance (default 2e-5)")
    n.add_argument("--dtype", choices=("float32", "float64"), default=None, help="compute dtype (default float64)")
    n.add_argument("--json", default=None, help="write a JSON summary")
    n.set_defaults(func=cmd_npz)

    g = sub.add_parser("gguf", help="check the real DFly2 GGUF and run a forward with synthetic or .npz target inputs")
    g.add_argument("--gguf", required=True, help="DFly2 drafter GGUF path")
    g.add_argument("--inputs", default=None, help="target-side inputs .npz (omit for synthetic)")
    g.add_argument("--target-npz", default=None, help="target token_embd.weight/output.weight .npz")
    g.add_argument("--synthetic-vocab", type=int, default=1024, help="synthetic target vocabulary (default 1024)")
    g.add_argument("--synthetic-mask-id", type=int, default=None, help="synthetic mask token id (default vocab-1)")
    g.add_argument("--mask-id", type=int, default=None, help="target mask token id override (reduced target stubs)")
    g.add_argument("--synthetic-anchor", type=int, default=7, help="synthetic anchor token id (default 7)")
    g.add_argument("--synthetic-seed", type=int, default=0, help="synthetic target/input seed (default 0)")
    g.add_argument("--window", type=int, default=None, help="synthetic window rows (default metadata sliding_window)")
    g.add_argument("--pool", type=int, default=None, help="synthetic pool rows (default max(index_top_k,128))")
    g.add_argument("--picks", type=int, default=None, help="synthetic picks per row (default index_top_k, capped by pool)")
    g.add_argument("--anchor-pos", type=int, default=None, help="synthetic anchor position (default window)")
    g.add_argument("--check-only", action="store_true", help="only validate metadata/tensors, do not run forward")
    g.add_argument("--show-map", action="store_true", help="print the full 94-tensor map")
    g.add_argument("--dump-dir", default=None, help="write args.json/inputs.npz/target.npz/trace *.npy")
    g.add_argument("--compare-dir", default=None, help="compare trace arrays with saved *.npy in this directory")
    g.add_argument("--dtype", choices=("float32", "float64"), default=None, help="compute/decode dtype (default float32)")
    g.add_argument("--json", default=None, help="write a JSON summary")
    g.set_defaults(func=cmd_gguf)

    s = sub.add_parser("self-test", help="test the GGML dtype decoders and rope on known values")
    s.set_defaults(func=cmd_self_test)
    return p


def main(argv=None):
    ns = build_parser().parse_args(argv)
    return int(ns.func(ns) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
