#!/usr/bin/env python3
# Convert the MTP head from mlx-community/NemoChonk-Flash-422B-A24B-Preview-oQ4e-mtp
# into a standalone Strata NcEngine --mtp-dir safetensors directory.
# Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
"""Extract only the MTP head from mlx-community/NemoChonk-Flash-422B-A24B-Preview-oQ4e-mtp
and convert it into the standalone safetensors layout expected by Strata's --mtp-dir loader."""
import json, os, sys, time
import numpy as np
import requests

REPO = "mlx-community/NemoChonk-Flash-422B-A24B-Preview-oQ4e-mtp"
REV = "c01ffa8780a21de45346f751bc9891bbb5cd7842"
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}/"
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "/mnt/nvme/T-NemoChonk-Flash-422B-MTP"
OUT_FILE = os.path.join(OUT_DIR, "model.safetensors")

sess = requests.Session()
sess.headers.update({"User-Agent": "strata-mtp-converter/1.0"})

def get_range_bytes(file, start, end, retries=8):
    """Inclusive byte range [start, end]."""
    length = end - start + 1
    url = BASE + file
    for attempt in range(retries):
        try:
            r = sess.get(url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=120)
            if r.status_code == 206:
                buf = bytearray()
                for chunk in r.iter_content(4 << 20):
                    if chunk:
                        buf.extend(chunk)
                r.close()
                if len(buf) != length:
                    raise RuntimeError(f"range length mismatch {len(buf)} != {length} ({file} {start}-{end})")
                return bytes(buf)
            elif r.status_code == 200:
                # Server ignored range: read and skip up to start (fallback; avoid for huge ranges)
                pos = 0
                buf = bytearray()
                for chunk in r.iter_content(4 << 20):
                    if not chunk: continue
                    if pos + len(chunk) <= start:
                        pos += len(chunk); continue
                    if pos < start:
                        chunk = chunk[start - pos:]; pos = start
                    need = length - len(buf)
                    if need > 0:
                        buf.extend(chunk[:need])
                    pos += len(chunk)
                    if len(buf) >= length:
                        break
                r.close()
                if len(buf) != length:
                    raise RuntimeError(f"200 fallback length mismatch {len(buf)} != {length}")
                return bytes(buf)
            elif r.status_code in (429, 500, 502, 503, 504):
                r.close()
                time.sleep(2 + attempt * 2)
                continue
            else:
                code = r.status_code
                txt = r.text[:200]
                r.close()
                raise RuntimeError(f"HTTP {code} for {file} {start}-{end}: {txt}")
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(2 + attempt * 2)
    raise RuntimeError("unreachable")

def get_range_to_file(file, start, end, dst_f, report_every=256 << 20):
    """Stream inclusive range directly to current position / given file handle."""
    length = end - start + 1
    url = BASE + file
    done = 0
    next_rep = report_every
    for attempt in range(8):
        try:
            r = sess.get(url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=120)
            if r.status_code != 206:
                r.close()
                if r.status_code == 200:
                    raise RuntimeError(f"server ignored range for big tensor {file}; refusing 200 fallback")
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2 + attempt * 2); continue
                raise RuntimeError(f"HTTP {r.status_code} for {file} {start}-{end}")
            for chunk in r.iter_content(4 << 20):
                if not chunk: continue
                dst_f.write(chunk)
                done += len(chunk)
                if done >= next_rep:
                    print(f"  {file} {start}+... {done/(1<<30):.2f}/{length/(1<<30):.2f} GiB", flush=True)
                    next_rep += report_every
            r.close()
            if done != length:
                raise RuntimeError(f"short stream {done} != {length}")
            return
        except Exception:
            if attempt == 7: raise
            # Cannot resume safely without knowing bytes written; fail rather than corrupt.
            raise

def fetch_header(file):
    b = get_range_bytes(file, 0, 7)
    n = int.from_bytes(b, "little")
    hdr = json.loads(get_range_bytes(file, 8, 8 + n - 1).decode("utf-8"))
    return n, hdr

def bf16_to_f32(arr_u16):
    u = arr_u16.astype(np.uint32) << 16
    return u.view(np.float32)

def f32_to_bf16_bytes(arr_f32):
    a = np.ascontiguousarray(arr_f32, dtype=np.float32)
    u = a.view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFFFFFF
    bf = (u >> 16).astype(np.uint16)
    return bf.tobytes()

def dequant_mlx_affine8(file, hdr, base_key, data_start):
    """Dequant MLX affine uint32-packed 8-bit group64 tensor -> BF16 bytes."""
    wk = base_key + ".weight"
    sk = base_key + ".scales"
    bk = base_key + ".biases"
    for k in (wk, sk, bk):
        if k not in hdr:
            raise KeyError(f"missing {k} in {file}")
    wt, st, bt = hdr[wk], hdr[sk], hdr[bk]
    N = int(wt["shape"][0]); P = int(wt["shape"][1])
    K = P * 4
    scales = hdr[sk]["shape"]
    biases = hdr[bk]["shape"]
    if int(scales[0]) != N or int(scales[1]) * 64 != K or int(biases[0]) != N or int(biases[1]) * 64 != K:
        raise ValueError(f"unexpected affine geometry {base_key}: weight={wt['shape']} scales={scales} biases={biases}")
    print(f"  dequant {base_key}: [{N},{K}] from {file} ({wt['data_offsets'][1]-wt['data_offsets'][0]} B weight)", flush=True)
    wraw = get_range_bytes(file, data_start + wt["data_offsets"][0], data_start + wt["data_offsets"][1] - 1)
    sraw = get_range_bytes(file, data_start + st["data_offsets"][0], data_start + st["data_offsets"][1] - 1)
    braw = get_range_bytes(file, data_start + bt["data_offsets"][0], data_start + bt["data_offsets"][1] - 1)
    u = np.frombuffer(wraw, dtype="<u4").reshape(N, P)
    q = np.empty((N, K), dtype=np.uint8)
    q[:, 0::4] = (u & 0xFF).astype(np.uint8)
    q[:, 1::4] = ((u >> 8) & 0xFF).astype(np.uint8)
    q[:, 2::4] = ((u >> 16) & 0xFF).astype(np.uint8)
    q[:, 3::4] = ((u >> 24) & 0xFF).astype(np.uint8)
    sc = bf16_to_f32(np.frombuffer(sraw, dtype="<u2").reshape(N, K // 64))
    bi = bf16_to_f32(np.frombuffer(braw, dtype="<u2").reshape(N, K // 64))
    out = np.empty((N, K), dtype=np.uint16)
    gidx = (np.arange(K, dtype=np.int32) // 64)
    chunk = 256
    for r0 in range(0, N, chunk):
        r1 = min(N, r0 + chunk)
        f = q[r0:r1].astype(np.float32) * sc[r0:r1, gidx] + bi[r0:r1, gidx]
        out[r0:r1] = np.frombuffer(f32_to_bf16_bytes(f), dtype=np.uint16).reshape(r1 - r0, K)
    return out

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Fetching index...", flush=True)
    idx = sess.get(BASE + "model.safetensors.index.json", timeout=60).json()
    wm = idx["weight_map"]
    mtp_keys = sorted([k for k in wm if k.startswith("language_model.mtp.")])
    print(f"MTP tensors: {len(mtp_keys)}", flush=True)
    shards = sorted(set(wm[k] for k in mtp_keys))
    print("Shards:", shards, flush=True)
    headers = {}
    data_starts = {}
    for sh in shards:
        print(f"Fetching header {sh}...", flush=True)
        hn, hdr = fetch_header(sh)
        headers[sh] = hdr
        data_starts[sh] = 8 + hn
    def loc(k):
        sh = wm[k]
        return sh, headers[sh][k]

    # Output entries: list of dict(name, dtype, shape, nbytes, src)
    entries = []
    def add_raw_copy(out_name, src_name, dtype=None):
        sh, t = loc(src_name)
        entries.append({"name": out_name, "dtype": t["dtype"] if dtype is None else dtype,
                        "shape": t["shape"], "nbytes": t["data_offsets"][1] - t["data_offsets"][0], "sh": sh, "src": t, "kind": "copy"})
    def add_zeros_arr(out_name, arr):
        # arr is BF16 uint16 ndarray
        entries.append({"name": out_name, "dtype": "BF16", "shape": list(arr.shape),
                        "nbytes": arr.nbytes, "kind": "mem", "mem": arr.tobytes()})

    # raw BF16/F32 copies with renaming
    copy_map = {
        "language_model.mtp.eagle_linear.weight": "mtp_linear.weight",
        "language_model.mtp.norm_e.weight": "mtp_norm_e.weight",
        "language_model.mtp.norm_h.weight": "mtp_norm_h.weight",
        "language_model.mtp.norm.weight": "mtp_norm.weight",
        "language_model.mtp.layers.0.input_layernorm.weight": "mtp_layers.0.attention_norm.weight",
        "language_model.mtp.layers.0.post_attention_layernorm.weight": "mtp_layers.0.ffn_norm.weight",
        "language_model.mtp.layers.0.self_attn.indexer.k_norm.bias": "mtp_layers.0.attention.indexer.k_norm.bias",
        "language_model.mtp.layers.0.self_attn.indexer.k_norm.weight": "mtp_layers.0.attention.indexer.k_norm.weight",
        "language_model.mtp.layers.0.self_attn.indexer.q_input_norm.bias": "mtp_layers.0.attention.indexer.q_input_norm.bias",
        "language_model.mtp.layers.0.self_attn.indexer.q_input_norm.weight": "mtp_layers.0.attention.indexer.q_input_norm.weight",
        "language_model.mtp.layers.0.self_attn.indexer.weights_proj.weight": "mtp_layers.0.attention.indexer.weights_proj.weight",
        "language_model.mtp.layers.0.self_attn.indexer.wk.weight": "mtp_layers.0.attention.indexer.wk.weight",
        "language_model.mtp.layers.0.mlp.gate.weight": "mtp_layers.0.gate.weight",
        "language_model.mtp.layers.0.mlp.router_biases": "mtp_layers.0.router_biases",
        "language_model.mtp.layers.0.mlp.routed_expert_norm.weight": "mtp_layers.0.routed_expert_norm.weight",
    }
    for src, dst in copy_map.items():
        add_raw_copy(dst, src)

    # Dequantized affine-8 tensors
    print("Downloading/dequantizing affine-8 dense MTP tensors...", flush=True)
    qkv_sh = wm["language_model.mtp.layers.0.self_attn.qkv_proj.weight"]
    qkv = dequant_mlx_affine8(qkv_sh, headers[qkv_sh], "language_model.mtp.layers.0.self_attn.qkv_proj",
                              data_starts[qkv_sh])
    print(f"  qkv dequant done shape={qkv.shape} min={qkv.min()} max={qkv.max()}", flush=True)
    # sanity stats by converting back? just shapes/splits
    if qkv.shape != (8704, 5632):
        raise ValueError(f"unexpected qkv shape {qkv.shape}")
    add_zeros_arr("mtp_layers.0.attention.wq.weight", np.ascontiguousarray(qkv[0:8192]))
    add_zeros_arr("mtp_layers.0.attention.wk.weight", np.ascontiguousarray(qkv[8192:8448]))
    add_zeros_arr("mtp_layers.0.attention.wv.weight", np.ascontiguousarray(qkv[8448:8704]))
    del qkv

    deq_specs = [
        ("language_model.mtp.layers.0.self_attn.o_proj", "mtp_layers.0.attention.wo.weight"),
        ("language_model.mtp.layers.0.self_attn.indexer.wq_b", "mtp_layers.0.attention.indexer.wq_b.weight"),
        ("language_model.mtp.layers.0.mlp.routed_expert_down_proj", "mtp_layers.0.routed_expert_down_proj.weight"),
        ("language_model.mtp.layers.0.mlp.routed_expert_up_proj", "mtp_layers.0.routed_expert_up_proj.weight"),
        ("language_model.mtp.layers.0.mlp.shared_experts.w1", "mtp_layers.0.shared_experts.w1.weight"),
        ("language_model.mtp.layers.0.mlp.shared_experts.w2", "mtp_layers.0.shared_experts.w2.weight"),
    ]
    for base, dst in deq_specs:
        sh = wm[base + ".weight"]
        arr = dequant_mlx_affine8(sh, headers[sh], base, data_starts[sh])
        add_zeros_arr(dst, arr)
        del arr

    # Switch MLP experts: native MXFP4 raw bytes, split into 512 per-expert U8 tensors.
    sw_w1 = "language_model.mtp.layers.0.mlp.switch_mlp.w1.weight"
    sw_s1 = "language_model.mtp.layers.0.mlp.switch_mlp.w1.scales"
    sw_w2 = "language_model.mtp.layers.0.mlp.switch_mlp.w2.weight"
    sw_s2 = "language_model.mtp.layers.0.mlp.switch_mlp.w2.scales"
    for k in (sw_w1, sw_s1, sw_w2, sw_s2):
        if k not in wm:
            raise KeyError("missing " + k)
    sh41 = wm[sw_w1]
    for k in (sw_s1, sw_w2, sw_s2):
        if wm[k] != sh41: raise ValueError("switch_mlp tensors not in same shard")
    h41 = headers[sh41]
    E = 512
    exp_shapes = {
        sw_w1: (E, 7168, 192), sw_s1: (E, 7168, 48),
        sw_w2: (E, 1536, 896), sw_s2: (E, 1536, 224),
    }
    for k, shape in exp_shapes.items():
        if tuple(h41[k]["shape"]) != shape:
            raise ValueError(f"unexpected {k} shape {h41[k]['shape']} != {shape}")
    per_bytes = {
        sw_w1: 7168 * 192 * 4,
        sw_s1: 7168 * 48,
        sw_w2: 1536 * 896 * 4,
        sw_s2: 1536 * 224,
    }
    # copy source raw bytes for U32 tensors as U8 bytes (little endian in file); output tensor sizes are exact
    switch_entries = []
    for src_key, suffix, shape_per_exp, dt in [
        (sw_w1, "w1.weight", [7168, 768], "U8"),
        (sw_s1, "w1.weight_scale", [7168, 48], "U8"),
        (sw_w2, "w2.weight", [1536, 3584], "U8"),
        (sw_s2, "w2.weight_scale", [1536, 224], "U8"),
    ]:
        base_idx = len(entries)
        # all expert entries contiguous, separately stored group
        for e in range(E):
            entries.append({"name": f"mtp_layers.0.experts.{e}.{suffix}", "dtype": dt,
                            "shape": shape_per_exp, "nbytes": per_bytes[src_key], "kind": "switch", "src_key": src_key,
                            "exp": e})
        switch_entries.append((src_key, base_idx))

    # Compute data offsets
    off = 0
    for ent in entries:
        ent["data_offsets"] = [off, off + ent["nbytes"]]
        off += ent["nbytes"]
    total_data = off
    print(f"Output tensors: {len(entries)}, data bytes: {total_data} ({total_data/(1<<30):.3f} GiB)", flush=True)

    # Build header
    hdr_out = {"__metadata__": {"format": "pt"}}
    for ent in entries:
        hdr_out[ent["name"]] = {"dtype": ent["dtype"], "shape": ent["shape"], "data_offsets": ent["data_offsets"]}
    hjson = json.dumps(hdr_out, separators=(",", ":")).encode("utf-8")
    pad = (-len(hjson)) % 8
    hjson += b" " * pad
    print(f"Header bytes: {len(hjson)}", flush=True)

    tmp_file = OUT_FILE + ".tmp"
    with open(tmp_file, "wb") as f:
        f.write(len(hjson).to_bytes(8, "little"))
        f.write(hjson)
        data_base = f.tell()
        # Write dense/copy/mem entries
        for idx, ent in enumerate(entries):
            if ent["kind"] == "switch": continue
            f.seek(data_base + ent["data_offsets"][0])
            if ent["kind"] == "copy":
                print(f"[{idx+1}/{len(entries)}] copy {ent['name']} ({ent['nbytes']/(1<<20):.1f} MiB)", flush=True)
                ds = data_starts[ent["sh"]]
                raw = get_range_bytes(ent["sh"], ds + ent["src"]["data_offsets"][0], ds + ent["src"]["data_offsets"][1] - 1)
                if len(raw) != ent["nbytes"]:
                    raise RuntimeError(f"copy size mismatch {ent['name']} {len(raw)} != {ent['nbytes']}")
                f.write(raw)
            elif ent["kind"] == "mem":
                print(f"[{idx+1}/{len(entries)}] write {ent['name']} ({ent['nbytes']/(1<<20):.1f} MiB)", flush=True)
                f.write(ent["mem"])
            else:
                raise RuntimeError("unknown kind")
        # Stream the four switch_mlp source tensors into their contiguous output regions.
        for src_key, base_idx in switch_entries:
            t = h41[src_key]
            ds41 = data_starts[sh41]
            s0, s1 = ds41 + t["data_offsets"][0], ds41 + t["data_offsets"][1]
            expect = entries[base_idx]["nbytes"] * E
            if (s1 - s0) != expect:
                raise RuntimeError(f"switch source size {src_key}: {s1-s0} != {expect}")
            dst_off = data_base + entries[base_idx]["data_offsets"][0]
            f.seek(dst_off)
            print(f"Streaming {src_key} -> {len(entries[base_idx:base_idx+E])} expert tensors ({expect/(1<<30):.3f} GiB)...", flush=True)
            t0 = time.time()
            get_range_to_file(sh41, s0, s1 - 1, f)
            f.flush()
            dt = time.time() - t0
            print(f"  done {src_key} in {dt:.1f}s ({expect/dt/(1<<20):.1f} MiB/s)", flush=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_file, OUT_FILE)
    # Write tiny marker/config for convenience
    with open(os.path.join(OUT_DIR, "README_MTP.txt"), "w") as f:
        f.write("Converted MTP head from %s @ %s\n" % (REPO, REV))
        f.write("Layout: Strata NcEngine --mtp-dir standalone safetensors (mtp_linear.weight etc.)\n")
        f.write("Source: original Mistral AI NemoChonk Flash-422B MTP head (64-group affine-8 dequantized to BF16; switch_mlp native MXFP4 raw).\n")
        f.write("Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya\n")
    print("DONE:", OUT_FILE, os.path.getsize(OUT_FILE), flush=True)

if __name__ == "__main__":
    main()
