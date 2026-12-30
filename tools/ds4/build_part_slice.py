#!/usr/bin/env python3
"""Build a self-contained compact --part-from N pack for DeepSeek-V4.1-Flash RPC part servers.

Copies ONLY layers N..39, DSpark/MTP drafter weights, embed, LM head, and final norm into
part<N>.bin (~15.4 GB for --part-from 39, ~25.8 GB for --part-from 37 on UD-Q2_K_XL), pointing
unused L0..N-1 / Engram / Vision entries to a zeroed dummy.bin placeholder (default 16 MiB so
away-layer probes never read past EOF).

Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
"""
import argparse
import os
import shutil

ALIGN = 4096


def want_tensor(name: str, part_from: int) -> bool:
    if name.startswith("layers."):
        try:
            li = int(name.split(".")[1])
        except ValueError:
            return True
        if ".engram." in name:
            return False
        return li >= part_from
    if name.startswith("mtp.") or name.startswith("dspark"):
        return True
    if name.startswith("vision.") or name.startswith("aligner.") or name.startswith("image_"):
        return False
    # Root tensors: embed.weight, head.weight, norm.weight, etc.
    return True


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build a compact --part-from N RPC slice for maya-ds4 --part-serve."
    )
    ap.add_argument(
        "--model-dir",
        default="/mnt/nvme/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL",
        help="Source model directory containing GGUF/safetensors shards and maya-ds4/ pack.",
    )
    ap.add_argument(
        "--pack",
        default=None,
        help="Source maya-ds4 pack directory (defaults to <model-dir>/maya-ds4).",
    )
    ap.add_argument(
        "--out",
        required=True,
        help="Output staging directory for the compact slice.",
    )
    ap.add_argument(
        "--part-from",
        type=int,
        default=37,
        help="Lowest transformer layer to include in the slice (default: 37; 37 works for --part-from 37/38/39, 39 gives smallest ~15.4 GB pack).",
    )
    ap.add_argument(
        "--remote-dir",
        default="C:/maya-part37",
        help="Target model_dir path written into <out>/maya-ds4/ds4.txt (e.g. C:/maya-part37).",
    )
    ap.add_argument(
        "--profile",
        default="/home/gopi/strata-deepseek4/data/expert-profile-1214-2.9bpw-workload.bin",
        help="Optional expert-profile.bin to copy alongside the slice.",
    )
    ap.add_argument(
        "--dummy-mib",
        type=int,
        default=32,
        help="Size of dummy.bin placeholder in MiB (default: 32 MiB so any expert-sized away probe stays in bounds, including EXL3 2.9/3.5bpw).",
    )
    ap.add_argument(
        "--local-test-pack",
        default=None,
        help="Optional path to emit a second ds4.txt pointing to --out for local Linux smoke testing.",
    )
    args = ap.parse_args()

    src_model_dir = os.path.abspath(args.model_dir)
    src_pack_dir = os.path.abspath(args.pack) if args.pack else os.path.join(src_model_dir, "maya-ds4")
    out_root = os.path.abspath(args.out)
    part_from = args.part_from
    part_fname = f"part{part_from}.bin"

    os.makedirs(os.path.join(out_root, "maya-ds4"), exist_ok=True)

    # 1. Copy engram.bin header, tokenizer/, and optional expert-profile.bin
    engram_src = os.path.join(src_pack_dir, "engram.bin")
    if os.path.isfile(engram_src):
        shutil.copy2(engram_src, os.path.join(out_root, "maya-ds4", "engram.bin"))
    tok_src = os.path.join(src_pack_dir, "tokenizer")
    tok_dst = os.path.join(out_root, "maya-ds4", "tokenizer")
    if os.path.isdir(tok_src):
        if os.path.exists(tok_dst):
            shutil.rmtree(tok_dst)
        shutil.copytree(tok_src, tok_dst)
    if args.profile and os.path.isfile(args.profile):
        shutil.copy2(args.profile, os.path.join(out_root, "expert-profile.bin"))

    # 2. Rewrite ds4.txt with target remote model_dir
    with open(os.path.join(src_pack_dir, "ds4.txt"), "r", encoding="utf-8") as f:
        ds4_lines = f.readlines()

    def write_ds4(dst_path: str, mdir: str) -> None:
        with open(dst_path, "w", encoding="utf-8", newline="\n") as out:
            for ln in ds4_lines:
                if ln.startswith("model_dir "):
                    out.write(f"model_dir {mdir}\n")
                else:
                    out.write(ln)

    write_ds4(os.path.join(out_root, "maya-ds4", "ds4.txt"), args.remote_dir)

    # 3. Parse source tensors.txt
    src_files: dict[int, str] = {}
    entries = []
    with open(os.path.join(src_pack_dir, "tensors.txt"), "r", encoding="utf-8") as f:
        for line in f:
            p = line.strip().split()
            if not p:
                continue
            if p[0] == "file":
                src_files[int(p[1])] = p[2]
            elif p[0] == "t":
                entries.append((p[1], p[2], int(p[3]), int(p[4]), int(p[5]), p[6:]))

    # 4. Write zeroed dummy.bin (default 16 MiB)
    dummy_bytes = max(1, args.dummy_mib) * 1024 * 1024
    dummy_path = os.path.join(out_root, "dummy.bin")
    zero_mb = b"\x00" * (1024 * 1024)
    with open(dummy_path, "wb") as df:
        for _ in range(dummy_bytes // (1024 * 1024)):
            df.write(zero_mb)

    # 5. Sort wanted tensors by (file_idx, offset) for sequential NVMe reads
    wanted = []
    skipped = []
    for idx, e in enumerate(entries):
        if want_tensor(e[0], part_from):
            wanted.append((idx, e))
        else:
            skipped.append((idx, e))
    wanted.sort(key=lambda x: (x[1][2], x[1][3]))

    total_bytes = sum(e[4] for _, e in wanted)
    print(
        f"part-from={part_from}: wanted={len(wanted)} ({total_bytes / 1e9:.3f} GB), "
        f"placeholders={len(skipped)}, dummy={args.dummy_mib} MiB",
        flush=True,
    )

    open_fds = {}
    new_locs = {}
    part_path = os.path.join(out_root, part_fname)
    cur_off = 0
    copied = 0
    last_gb = -1
    buf_sz = 8 * 1024 * 1024

    try:
        with open(part_path, "wb") as pf:
            for orig_idx, (name, dt, fi, off, nb, shape) in wanted:
                pad = (ALIGN - (cur_off % ALIGN)) % ALIGN
                if pad:
                    pf.write(b"\x00" * pad)
                    cur_off += pad
                if fi not in open_fds:
                    full_p = os.path.normpath(os.path.join(src_model_dir, src_files[fi]))
                    open_fds[fi] = open(full_p, "rb")
                sf = open_fds[fi]
                sf.seek(off)
                rem = nb
                while rem > 0:
                    chunk = sf.read(min(buf_sz, rem))
                    if not chunk:
                        raise RuntimeError(f"Short read for {name} in {src_files[fi]} at {off}")
                    pf.write(chunk)
                    rem -= len(chunk)
                new_locs[orig_idx] = (0, cur_off)
                cur_off += nb
                copied += nb
                gb = copied // (2 * 1024 * 1024 * 1024)
                if gb != last_gb:
                    last_gb = gb
                    print(f"  copied {copied / 1e9:.2f} / {total_bytes / 1e9:.2f} GB ...", flush=True)
            pad = (ALIGN - (cur_off % ALIGN)) % ALIGN
            if pad:
                pf.write(b"\x00" * pad)
                cur_off += pad
    finally:
        for sf in open_fds.values():
            sf.close()

    # 6. Write rewritten tensors.txt
    t_path = os.path.join(out_root, "maya-ds4", "tensors.txt")
    with open(t_path, "w", encoding="utf-8", newline="\n") as tf:
        tf.write(f"file 0 {part_fname}\n")
        tf.write("file 1 dummy.bin\n")
        for idx, (name, dt, fi, off, nb, shape) in enumerate(entries):
            if idx in new_locs:
                nfi, noff = new_locs[idx]
            else:
                nfi, noff = 1, 0
            sh = " ".join(shape)
            tf.write(f"t {name} {dt} {nfi} {noff} {nb}" + (f" {sh}\n" if sh else "\n"))

    # 7. Optional local Linux test pack pointing to out_root
    if args.local_test_pack:
        test_pack = os.path.abspath(args.local_test_pack)
        if os.path.exists(test_pack):
            shutil.rmtree(test_pack)
        shutil.copytree(os.path.join(out_root, "maya-ds4"), test_pack)
        write_ds4(os.path.join(test_pack, "ds4.txt"), out_root)

    print(f"DONE: {part_path} = {cur_off / 1e9:.3f} GB", flush=True)


if __name__ == "__main__":
    main()
