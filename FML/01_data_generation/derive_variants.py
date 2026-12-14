#!/usr/bin/env python3
"""Ablation variants of a key's cablemix120_hj nm50 set, cut as exact slices (no new sampling).

    memory variants    cablemix120_hj nm<k>   qoi[:, :, 50-k:], ctrl[:, :, 50-k:]
    voltage-only       cablemix120 nm<k>      qoi[:, :, 50-k:], ctrl[:, :2, 50-k:]
                                              (the h*j channels dropped: Ctrl = [phi_L, phi_R])

A burst stores qoi (N, 2, nm + nr + 1) and ctrl (N, C, nm + nr + 2), with the extra
Ctrl sample at the end.  Dropping the first (50 - k) samples of both gives exactly
the layout of a native nm<k> burst whose prediction targets (the last nr qoi
samples, and the last nr + 1 ctrl samples) are bit-identical to the nm50 burst:
only the visible history is shorter, and every variant holds the same bursts.
The same holds for val (nr 15) and the complete test trajectories (nr 30000).  A
derived test trajectory therefore starts (50 - k) * 0.02 ms after the nm50 one;
no time-offset member is stored (the teacher-forced evaluation counts time from
the first sample of each rollout, see FML/03_evaluation).

Each output keeps every member of its nm50 source, with qoi, ctrl and num_memory
replaced, and appends its provenance:
    memory variants   derived_from (resolved source path), derived_from_sha256, derived_slice
    voltage-only      ctrl_channels ['phi_L', 'phi_R'], derived_from, derived_slice

Usage:
    python derive_variants.py --mesh 1 --gj strong weak [--hj-memlen 25 12 0]
                              [--vonly-memlen 50 25 12 0] [--overwrite]
Input and output folder: FML_DATA_DIR (default $FML_WORK_DIR/data); names from config.py.
Existing outputs are skipped unless --overwrite; every file written is read back
and checked against its source slice (exit status 1 on a mismatch).  A usage or
configuration error (e.g. FML_WORK_DIR missing or inside the package) exits 2.
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

# The package holds code only: never write bytecode caches into it, however this
# script is started (python -I ignores PYTHONDONTWRITEBYTECODE).
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # FML/: config.py

from config import DEFAULT_DATASET, DEFAULT_MEMLEN, GJS, MESHES, Config   # noqa: E402

SRC_DATASET = DEFAULT_DATASET        # cablemix120_hj: Ctrl = [phi_L, phi_R, 100*hj_L, 100*hj_R]
VONLY_DATASET = "cablemix120"        # the same bursts with Ctrl = [phi_L, phi_R]
SRC_NM = DEFAULT_MEMLEN              # 50
SPLITS = ("train", "val", "test")
DEFAULT_HJ_MEMLEN = (25, 12, 0)
DEFAULT_VONLY_MEMLEN = (50, 25, 12, 0)


def sha(p):
    """SHA-256 hex digest of the file `p`."""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def split_file(config, split):
    """The NPZ path of `split` (train | val | test) of a Config."""
    return Path({"train": config.TRAIN_FILE, "val": config.VAL_FILE, "test": config.TEST_FILE}[split])


def load_source(src):
    """Every member of the nm50 _hj source, in file order, after the layout checks."""
    with np.load(src, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    q, c = d["qoi"], d["ctrl"]
    if int(d["num_memory"]) != SRC_NM or c.shape[1] != 4 or c.shape[2] != q.shape[2] + 1:
        raise ValueError(f"{src}: expected an nm{SRC_NM} set with 4 Ctrl channels and "
                         f"ctrl one sample longer than qoi; got num_memory {int(d['num_memory'])}, "
                         f"qoi {q.shape}, ctrl {c.shape}")
    return d


class Source:
    """The nm50 source of one split: its members, resolved path and (lazily) its sha256."""

    def __init__(self, path):
        self.members = load_source(path)
        self.resolved = Path(path).resolve()       # symlinks resolved, as recorded in derived_from
        self._sha = None

    @property
    def sha256(self):
        if self._sha is None:
            self._sha = sha(self.resolved)
        return self._sha


def derive_memory(src, nm):
    """cablemix120_hj nm<nm>: every source member, history cut to nm, provenance appended."""
    d = src.members
    cut = SRC_NM - nm
    out = dict(d)
    q, c = d["qoi"], d["ctrl"]
    out["qoi"] = np.ascontiguousarray(q[:, :, cut:])
    out["ctrl"] = np.ascontiguousarray(c[:, :, cut:])
    out["num_memory"] = np.array(nm)
    out["derived_from"] = np.array(str(src.resolved))
    out["derived_from_sha256"] = np.array(src.sha256)
    out["derived_slice"] = np.array(f"qoi[:, :, {cut}:], ctrl[:, :, {cut}:] (memory {SRC_NM} -> {nm})")
    return out


def derive_voltage_only(src, nm):
    """cablemix120 nm<nm>: the h*j channels dropped and the history cut to nm.

    No derived_from_sha256 member is stored, as in the published files.
    """
    d = src.members
    cut = SRC_NM - nm
    out = dict(d)
    out["qoi"] = np.ascontiguousarray(d["qoi"][:, :, cut:])
    out["ctrl"] = np.ascontiguousarray(d["ctrl"][:, :2, cut:])
    out["ctrl_channels"] = np.array(["phi_L", "phi_R"])
    out["num_memory"] = np.array(nm)
    out["derived_from"] = np.array(str(src.resolved))
    out["derived_slice"] = np.array(
        f"qoi[:, :, {cut}:], ctrl[:, :2, {cut}:] (h*j dropped, memory {SRC_NM} -> {nm})")
    return out


def write(out, dst):
    """np.savez to <name>.<pid>.tmp.npz, then rename (no truncated file under the final name)."""
    tmp = dst.with_suffix(f".{os.getpid()}.tmp.npz")
    try:
        np.savez(tmp, **out)
        tmp.replace(dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def check(d, dst, nm, n_ctrl):
    """Read `dst` back: the slices, num_memory, the lengths and the other members."""
    cut = SRC_NM - nm
    nr = int(d["num_recurrent"])
    with np.load(dst, allow_pickle=False) as b:
        ok = (np.array_equal(b["qoi"], d["qoi"][:, :, cut:])
              and np.array_equal(b["ctrl"], d["ctrl"][:, :n_ctrl, cut:])
              and int(b["num_memory"]) == nm
              and b["qoi"].shape[2] == nm + nr + 1
              and b["ctrl"].shape[2] == b["qoi"].shape[2] + 1
              and all(np.array_equal(b[k], d[k]) for k in d
                      if k not in ("qoi", "ctrl", "num_memory")))
    print(f"    check {dst.name}: {'OK' if ok else 'FAIL'}")
    return ok


def unique(values):
    return list(dict.fromkeys(values))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Memory variants (cablemix120_hj nm<k>) and voltage-only variants "
                    "(cablemix120 nm<k>) cut from the cablemix120_hj nm50 set in FML_DATA_DIR.",
        epilog="Environment: FML_WORK_DIR (or FML_DATA_DIR).")
    parser.add_argument("--mesh", type=int, required=True, choices=MESHES,
                        help="FEM mesh index")
    parser.add_argument("--gj", nargs="+", required=True, choices=GJS,
                        help="gap-junction coupling(s)")
    parser.add_argument("--hj-memlen", type=int, nargs="*", default=list(DEFAULT_HJ_MEMLEN),
                        help=f"memories of the h*j variants, each in 0..{SRC_NM - 1} "
                             f"(default {' '.join(map(str, DEFAULT_HJ_MEMLEN))}; none: no h*j variants)")
    parser.add_argument("--vonly-memlen", type=int, nargs="*", default=list(DEFAULT_VONLY_MEMLEN),
                        help=f"memories of the voltage-only variants, each in 0..{SRC_NM} "
                             f"(default {' '.join(map(str, DEFAULT_VONLY_MEMLEN))}; none: no "
                             f"voltage-only variants)")
    parser.add_argument("--overwrite", action="store_true",
                        help="rewrite variants that exist")
    args = parser.parse_args(argv)
    # nm50 h*j would be the source itself
    if any(not 0 <= k < SRC_NM for k in args.hj_memlen):
        parser.error(f"--hj-memlen values must lie in 0..{SRC_NM - 1}")
    if any(not 0 <= k <= SRC_NM for k in args.vonly_memlen):
        parser.error(f"--vonly-memlen values must lie in 0..{SRC_NM}")
    args.gj = unique(args.gj)
    args.hj_memlen = unique(args.hj_memlen)
    args.vonly_memlen = unique(args.vonly_memlen)
    return args


def main(argv=None):
    args = parse_args(argv)
    good = True
    for gj in args.gj:
        try:
            src_cfg = Config(args.mesh, gj, SRC_NM, SRC_DATASET)
            # (memory, Config of the output, Ctrl channels kept, derive function)
            variants = ([(nm, Config(args.mesh, gj, nm, SRC_DATASET), 4, derive_memory)
                         for nm in args.hj_memlen]
                        + [(nm, Config(args.mesh, gj, nm, VONLY_DATASET), 2, derive_voltage_only)
                           for nm in args.vonly_memlen])
        except ValueError as exc:        # e.g. FML_WORK_DIR missing or inside the package
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(f"FEM{args.mesh} {gj}: {len(variants)} variant(s) of {SRC_DATASET} nm{SRC_NM} "
              f"in {src_cfg.DATA_DIR}")
        for split in SPLITS:
            src = split_file(src_cfg, split)
            todo = []
            for nm, cfg, n_ctrl, fn in variants:
                dst = split_file(cfg, split)
                if dst.exists() and not args.overwrite:
                    print(f"  exists, skipped: {dst.name}")
                else:
                    todo.append((nm, dst, n_ctrl, fn))
            if not todo:
                continue
            if not src.is_file():
                print(f"ERROR: source missing: {src}\n"
                      f"Build it first: generate_cablemix_data.py --mesh {args.mesh} --gj {gj}",
                      file=sys.stderr)
                return 1
            source = Source(src)
            for nm, dst, n_ctrl, fn in todo:
                write(fn(source, nm), dst)
                print(f"  wrote {dst.name}")
                good &= check(source.members, dst, nm, n_ctrl)
            del source
    if not good:
        print("ERROR: a derived file does not match its source slice (see FAIL above)",
              file=sys.stderr)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
