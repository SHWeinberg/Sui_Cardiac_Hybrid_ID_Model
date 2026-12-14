#!/usr/bin/env python3
"""Pair-clamp VC cases -> the s1s2pair_hj burst set of one key (FEM<m>, strong | weak).

Input: the pair-clamp cases of the MATLAB vc step (Dataset_generation),
    <VC_ROOT>/FEM<m>/<gj>/FEM<m>_s1s2_pair_case_<id>.mat        id = 1..300
one two-cell junction per file (400 ms saved every 0.02 ms) with its protocol
event times.  Every case is resampled onto the 0.02 ms grid (PCHIP), and h*j of
both cells is reconstructed from the clamped voltages (ORd11, Rush-Larsen).
The files are split by trajectory:
    test   20 files (default_rng(43)), each kept as one complete trajectory
    val    round(0.15 * n) of the other files (default_rng(44)), 20 bursts each
    train  every remaining file, 100 bursts each
Half of a file's bursts lie inside [event - 1 ms, event + 40 ms] of a randomly
chosen protocol event, the rest start uniformly.  Every file, test and val files
included, draws its (train, val) seed pair from default_rng(42) in sorted file
order, so the bursts depend only on the set of case files.

Output, in FML_DATA_DIR (names from config.py):
    {train,val,test}_data_FEM<m>_GJ<gj>_s1s2pair_hj_nm50_nr5_dt0p02.npz
    qoi   [N, 2, L]       Icleft, left / right side of the junction
    ctrl  [N, 4, L + 1]   phi_L, phi_R, 100*hj_L, 100*hj_R (one sample longer: Ctrl-now)
    L = 56 (train: 50 memory + 1 + 5 steps), 66 (val: 50 + 1 + 15), 20000 (test)
The train file is the VC input of generate_cablemix_data.py.

Usage:
    python generate_vc_data.py --mesh 10 --gj strong [--overwrite] [--min-cases 285]
Environment:
    FML_WORK_DIR      runtime base folder (or FML_DATA_DIR for the NPZ)
    VC_ROOT           pair-clamp case root (default $FML_WORK_DIR/fem/vc_cases);
                      read only when the NPZ must be built
    DATAGEN_WORKERS   threads that read the case files (default 32).  Reading is
                      latency-bound on a parallel filesystem; every random draw
                      stays on the main thread in file order, so the output is
                      identical for any value.
If all three NPZ exist, the step prints 'exists, skipped' and exits 0.  A usage or
configuration error (e.g. FML_WORK_DIR missing or inside the package) exits 2.
"""
import argparse
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import loadmat

# The package holds code only: never write bytecode caches into it, however this
# script is started (python -I ignores PYTHONDONTWRITEBYTECODE).
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # FML/: config.py
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))                              # data_processing.py

from config import CTRL_GATE_SCALE, DEFAULT_MEMLEN, DT, GJS, MESHES, Config, vc_case_dir   # noqa: E402
import data_processing as dp                                                             # noqa: E402

DATASET = "s1s2pair_hj"
NUM_MEMORY = DEFAULT_MEMLEN                  # 50; shorter memories are cut from cablemix120_hj (derive_variants.py)

# The pair-clamp cases of one key: ids 1..N_CASES (the MATLAB vc step).
CASE_PATTERN = "FEM{mesh}_s1s2_pair_case_*.mat"
CASE_ID = re.compile(r"_s1s2_pair_case_(\d+)\.mat$")
N_CASES = 300
MIN_CASES = 285                              # 95 % of N_CASES; fewer cases are fatal
T_VAR, CTRL_VAR, QOI_VAR = "t", "phi_axial", "Icleft"

# The recipe (the values every published s1s2pair_hj set was built with).
IGNORE_START = 0                             # first admissible burst start [samples]
SPLIT_TRAJECTORIES = True                    # test / val / train files are disjoint
TEST_FULL_TRAJECTORY = True                  # a test file is one complete trajectory
NUM_BURSTS = 100                             # train bursts per train file
NUM_BURSTS_VAL = 20                          # val bursts per val file
VAL_TRAJ_FRACTION = 0.15                     # share of the files that are val files
NUM_TEST_TRAJECTORIES = 20                   # test files
# Event-weighted burst starts: this fraction of a file's bursts lies inside
# [event - EVENT_PRE_MS, event + EVENT_POST_MS] around one of the protocol events
# stored in the case file (variable event_times, ms); the rest start uniformly.
BURST_EVENT_FRACTION = 0.5
EVENT_PRE_MS = 1.0
EVENT_POST_MS = 40.0
SPLIT_NAMES = ("train", "val", "test")

DEFAULT_WORKERS = 32
# Files loaded ahead of the consumer; bounds the memory of the prefetched cases.
PREFETCH_CHUNK = 256


def _load_and_interp(fpath):
    """Load one case file and resample it onto the fixed DT grid."""
    t_old, phi_tf, I_tf = dp.load_case_mat(fpath, T_VAR, CTRL_VAR, QOI_VAR)
    # Uniform grid that stays within [t0, t_end] (no spurious extrapolation).
    n_grid = int(np.floor((t_old[-1] - t_old[0]) / DT + 1e-9)) + 1
    t_new = t_old[0] + DT * np.arange(n_grid)
    phi_i = dp.interpolate_data_matrix(t_old, t_new, phi_tf)  # (L, Ncell)
    I_i = dp.interpolate_data_matrix(t_old, t_new, I_tf)      # (L, 2, Nj)
    # Gate channels are built on the DT grid with the same Rush-Larsen step
    # the cable solver uses, so training and deployment see the same feature.
    hj_i = dp.ina_availability(phi_i, DT) * CTRL_GATE_SCALE
    m = loadmat(fpath, variable_names=["event_times"])
    if "event_times" not in m or np.size(m["event_times"]) == 0:
        raise ValueError("no protocol events: the case file has no (or an empty) "
                         "variable 'event_times'")
    events_ms = np.asarray(m["event_times"], dtype=np.float64).ravel() - t_old[0]
    return t_new, phi_i, I_i, hj_i, events_ms


def _load_case(fpath):
    """Thread-pool worker: _load_and_interp, with the file name on any error."""
    try:
        return _load_and_interp(fpath)
    except Exception as exc:            # noqa: BLE001 - re-raised with the file name
        raise RuntimeError(
            f"{os.path.basename(fpath)}: {type(exc).__name__}: {exc}") from exc


def _burst_starts(L, source_len, n, seed, events_ms):
    """Start indices for n bursts of `source_len` samples in a trajectory of L.

    BURST_EVENT_FRACTION of the starts is drawn so the burst lies inside the
    window [event - EVENT_PRE_MS, event + EVENT_POST_MS] of a randomly chosen
    event; the rest is uniform over every admissible start.
    """
    rng = np.random.default_rng(seed)
    max_start = L - source_len
    if max_start < IGNORE_START or n <= 0:
        return np.empty(0, dtype=np.int64)
    n_ev = int(round(BURST_EVENT_FRACTION * n))
    ev_idx = np.asarray(events_ms) / DT
    starts = []
    for _ in range(n_ev):
        e = ev_idx[rng.integers(len(ev_idx))]
        lo = int(np.floor(e - EVENT_PRE_MS / DT))
        hi = int(np.ceil(e + EVENT_POST_MS / DT)) - source_len
        lo = min(max(lo, IGNORE_START), max_start)
        hi = min(max(hi, lo), max_start)
        starts.append(int(rng.integers(lo, hi + 1)))
    if n - n_ev > 0:
        starts.extend(rng.integers(IGNORE_START, max_start + 1, size=n - n_ev).tolist())
    return np.sort(np.asarray(starts, dtype=np.int64))


def _iter_loaded(files, workers, chunk):
    """Yield (f_idx, fpath, payload) in strict file order.

    Reading a case file is dominated by filesystem latency, so the files are
    loaded ahead on a thread pool.  pool.map yields in submission order and
    re-raises a worker's exception here, in the main thread, so the first
    unreadable file stops the run.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for base in range(0, len(files), chunk):
            block = files[base:base + chunk]
            for offset, payload in enumerate(pool.map(_load_case, block)):
                yield base + offset, block[offset], payload


def _datagen_workers():
    """DATAGEN_WORKERS as an integer >= 1 (default DEFAULT_WORKERS; blank counts as unset)."""
    text = os.environ.get("DATAGEN_WORKERS", "").strip()
    if not text:
        return DEFAULT_WORKERS
    try:
        workers = int(text)
    except ValueError:
        raise ValueError(f"DATAGEN_WORKERS={text!r} is not an integer") from None
    if workers < 1:
        raise ValueError(f"DATAGEN_WORKERS must be >= 1, got {workers}")
    return workers


def _case_ids(files):
    """Case ids parsed from the file names (every name must carry one)."""
    ids, bad = [], []
    for f in files:
        m = CASE_ID.search(os.path.basename(f))
        if m is None:
            bad.append(os.path.basename(f))
        else:
            ids.append(int(m.group(1)))
    if bad:
        raise ValueError(f"case files without a numeric id: {bad[:10]}")
    return ids


def _ranges(ids):
    """'1-3, 7, 9-12' for a sorted list of integers."""
    parts, start = [], None
    for k, i in enumerate(ids):
        if start is None:
            start = i
        if k + 1 == len(ids) or ids[k + 1] != i + 1:
            parts.append(str(start) if start == i else f"{start}-{i}")
            start = None
    return ", ".join(parts)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Pair-clamp VC cases -> {train,val,test}_data_FEM<m>_GJ<gj>_"
                    "s1s2pair_hj_nm50_nr5_dt0p02.npz in FML_DATA_DIR.",
        epilog="Environment: FML_WORK_DIR (or FML_DATA_DIR), VC_ROOT (default "
               "$FML_WORK_DIR/fem/vc_cases), DATAGEN_WORKERS (I/O threads, default 32).")
    parser.add_argument("--mesh", type=int, required=True, choices=MESHES,
                        help="FEM mesh index")
    parser.add_argument("--gj", required=True, choices=GJS,
                        help="gap-junction coupling")
    parser.add_argument("--overwrite", action="store_true",
                        help="rebuild the three NPZ even if they exist")
    parser.add_argument("--min-cases", type=int, default=MIN_CASES,
                        help=f"fewest case files accepted (default {MIN_CASES} "
                             f"= 95 %% of the {N_CASES} cases of a key)")
    args = parser.parse_args(argv)
    if args.min_cases < 1:
        parser.error("--min-cases must be >= 1")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        config = Config(args.mesh, args.gj, NUM_MEMORY, DATASET)
    except ValueError as exc:            # e.g. FML_WORK_DIR missing or inside the package
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    key = f"FEM{config.MESH_IDX} {config.GJ_COUPLING} {DATASET}"
    outputs = {"train": config.TRAIN_FILE, "val": config.VAL_FILE, "test": config.TEST_FILE}

    # ---- skip check: before anything reads the cases (VC_ROOT is not needed) ----
    present = [p for p in outputs.values() if os.path.exists(p)]
    if present and not args.overwrite:
        if len(present) == len(outputs):
            print(f"{key}: exists, skipped ({config.DATA_DIR})")
            return 0
        print(f"ERROR {key}: only some of the outputs exist:\n  "
              + "\n  ".join(present)
              + "\nRerun with --overwrite to rebuild all three.", file=sys.stderr)
        return 1

    try:                                 # DATAGEN_WORKERS; VC_ROOT unset or inside the package
        workers = _datagen_workers()
        source_dir = vc_case_dir(config.MESH_IDX, config.GJ_COUPLING)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if not os.path.isdir(source_dir):
        print(f"ERROR {key}: case folder not found: {source_dir}\n"
              f"VC_ROOT must hold the pair-clamp cases of the MATLAB vc step as "
              f"<VC_ROOT>/FEM<m>/<gj>/.", file=sys.stderr)
        return 1

    print("=" * 60)
    print(f"Generating train/val/test data: {key} (pair-clamp case folder)")
    t_data_start = time.time()

    t_list = time.time()
    files = dp.list_case_files(source_dir, CASE_PATTERN.format(mesh=config.MESH_IDX))
    num_files = len(files)
    ids = _case_ids(files)
    missing = sorted(set(range(1, N_CASES + 1)) - set(ids))
    extra = sorted(i for i in ids if not 1 <= i <= N_CASES)

    print("Config summary:")
    print(f"    source dir       : {source_dir}")
    print(f"    case files       : {num_files} of {N_CASES}"
          + (f", missing ids [{_ranges(missing)}]" if missing else "")
          + (f", ids outside 1..{N_CASES}: [{_ranges(extra)}]" if extra else "")
          + f" (listed in {time.time() - t_list:.2f}s)")
    if num_files < args.min_cases:
        print(f"ERROR {key}: {num_files} case files < --min-cases {args.min_cases}; "
              f"complete the MATLAB vc step first.", file=sys.stderr)
        return 1
    print(f"    load workers     : {workers} threads, prefetch {PREFETCH_CHUNK} files")
    print(f"    resample dt      : {DT}")
    print(f"    burst len train  : {config.BURST_LEN} (nM={config.NUM_MEMORY}, "
          f"nR={config.NUM_RECURRENT})")
    print(f"    burst len val    : {config.VAL_BURST_LEN} "
          f"(nR_val={config.NUM_VAL_RECURRENT}, "
          f"{config.NUM_VAL_RECURRENT * DT:g} ms)")
    print("    test contract    : complete trajectories")
    print(f"    bursts/file      : train {NUM_BURSTS} | val {NUM_BURSTS_VAL}")
    print(f"    test files       : {min(NUM_TEST_TRAJECTORIES, num_files)} "
          f"(default_rng({config.DATA_SEED + 1}))")
    print(f"    val files        : {VAL_TRAJ_FRACTION:.0%} of the files "
          f"(default_rng({config.DATA_SEED + 2}))")
    print(f"    burst seeds      : default_rng({config.DATA_SEED}), one (train, val) "
          f"pair per file")
    print(f"    event bursts     : {BURST_EVENT_FRACTION:.0%} of the bursts in "
          f"[event-{EVENT_PRE_MS:g}, event+{EVENT_POST_MS:g}] ms")
    print(f"    ctrl channels    : {config.NUM_CTRL}  [phi_L, phi_R, hj_L, hj_R] "
          f"with h*j x{CTRL_GATE_SCALE:g}")
    print("    Ctrl contract    : aligned, one sample longer than QoI")
    print("=" * 60)

    window_splits = [
        ("train", config.BURST_LEN,     NUM_BURSTS),
        ("val",   config.VAL_BURST_LEN, NUM_BURSTS_VAL),
    ]

    # Test files: whole trajectories, chosen reproducibly from every file.
    test_selection_rng = np.random.default_rng(config.DATA_SEED + 1)
    n_test_files = min(int(NUM_TEST_TRAJECTORIES), num_files)
    selected_test_file_indices = set(
        test_selection_rng.choice(num_files, size=n_test_files, replace=False).tolist()
    )

    # Validation files: a reproducible subset of the non-test files.
    n_val_files = max(1, int(round(VAL_TRAJ_FRACTION * num_files)))
    if n_val_files >= num_files - n_test_files:
        raise ValueError(
            "too few case files to leave training files: "
            f"{n_val_files} val + {n_test_files} test of {num_files}")
    pool = np.array(sorted(set(range(num_files)) - selected_test_file_indices))
    val_selection_rng = np.random.default_rng(config.DATA_SEED + 2)
    selected_val_file_indices = set(
        val_selection_rng.choice(pool, size=n_val_files, replace=False).tolist()
    )

    # Master RNG -> a (train, val) seed pair per trajectory.
    master = np.random.default_rng(config.DATA_SEED)

    buckets = {name: {"phi": [], "I": []} for name in SPLIT_NAMES}
    t0 = time.time()
    n_traj = 0
    n_test_traj = 0
    complete_test_burst_len = None
    progress_every = max(50, min(2000, num_files // 50))

    for f_idx, fpath, payload in _iter_loaded(files, workers, PREFETCH_CHUNK):
        t_new, phi_i, I_i, hj_i, events_ms = payload

        L = len(t_new)
        num_j = I_i.shape[2]

        for j in range(num_j):
            n_traj += 1

            if f_idx in selected_test_file_indices:
                # Keep the entire usable interval. The Ctrl-now contract
                # requires one more Ctrl sample than QoI, hence QoI uses
                # samples [0, L-2] and Ctrl uses [0, L-1].
                full_blen = L - 1
                if full_blen <= NUM_MEMORY + 1:
                    raise ValueError(
                        f"{os.path.basename(fpath)}: {L} samples, too short for a "
                        f"test trajectory")
                if complete_test_burst_len is None:
                    complete_test_burst_len = full_blen
                elif full_blen != complete_test_burst_len:
                    raise ValueError(
                        "Complete test trajectories have inconsistent "
                        f"resampled lengths: {full_blen} vs "
                        f"{complete_test_burst_len}."
                    )
                idx = np.array([0], dtype=np.int64)
                I_b, phi_b = dp.extract_qoi_ctrl_bursts(
                    I_i, phi_i, idx, full_blen, j, channel_first=True,
                    gate_mat=hj_i,
                )
                buckets["test"]["phi"].append(phi_b)
                buckets["test"]["I"].append(I_b)
                n_test_traj += 1

            # Drawn for every trajectory, test and val files included, so the
            # seeds of a file depend only on its position in the sorted list.
            seeds = {
                name: int(seed)
                for (name, _, _), seed in zip(
                    window_splits,
                    master.integers(0, 2**31, size=len(window_splits))
                )
            }
            for name, blen, bnum in window_splits:
                if f_idx in selected_test_file_indices:
                    continue                      # test trajectories are held out entirely
                if (name == "val") != (f_idx in selected_val_file_indices):
                    continue                      # val files give only val bursts, the rest only train bursts
                # ---- feasibility: enough samples for this burst length? ----
                source_len = blen + 1
                if L - source_len < IGNORE_START:
                    raise ValueError(
                        f"{os.path.basename(fpath)}: {L} samples, too short for a "
                        f"{name} burst of {source_len}")
                idx = _burst_starts(L, source_len, bnum, seeds[name], events_ms)
                I_b, phi_b = dp.extract_qoi_ctrl_bursts(
                    I_i, phi_i, idx, blen, j, channel_first=True,
                    gate_mat=hj_i,
                )
                buckets[name]["phi"].append(phi_b)
                buckets[name]["I"].append(I_b)

        if (f_idx + 1) % progress_every == 0 or f_idx == num_files - 1:
            done = f_idx + 1
            elapsed = time.time() - t0
            rate = done / max(elapsed, 1e-9)
            eta = (num_files - done) / max(rate, 1e-9)
            print(f"  processed {done}/{num_files} files "
                  f"({elapsed:.1f}s, {rate:.0f} files/s, ETA {eta / 60:.1f} min)",
                  flush=True)

    print(f"Loaded + bursted {n_traj} trajectories in {time.time() - t_data_start:.1f}s")
    print(f"Test split used {n_test_traj} trajectories (requested {NUM_TEST_TRAJECTORIES}).")
    if n_test_traj != n_test_files:
        raise RuntimeError(
            f"Expected {n_test_files} complete test trajectories, produced "
            f"{n_test_traj}. Check the junction count of the case files."
        )

    # ---- concatenate, save ----
    out = {}
    for name in SPLIT_NAMES:
        if not buckets[name]["I"]:
            raise ValueError(f"No '{name}' bursts produced.")
        # dtype= on concatenate writes float64 directly, and each per-file list
        # is dropped as soon as its split is packed (peak memory).
        n_bursts = sum(a.shape[0] for a in buckets[name]["I"])
        I = np.concatenate(buckets[name]["I"], axis=0, dtype=np.float64)
        buckets[name]["I"].clear()
        phi = np.concatenate(buckets[name]["phi"], axis=0, dtype=np.float64)
        buckets[name]["phi"].clear()
        out[name] = (I, phi)
        print(f"  {name:5s}: qoi {I.shape}  ctrl {phi.shape}  "
              f"({n_bursts} bursts, {(I.nbytes + phi.nbytes) / 1e9:.2f} GB)")

    TEST_BURST_LEN_ACTUAL = out["test"][0].shape[-1]
    TEST_NREC_ACTUAL = TEST_BURST_LEN_ACTUAL - NUM_MEMORY - 1
    if TEST_NREC_ACTUAL < 1:
        raise ValueError(
            "Test trajectory is too short for the requested NUM_MEMORY."
        )

    # Raw units (Icleft as computed, phi in mV, 100*h*j): nothing is normalised
    # or scaled; the keys record that for the readers of the NPZ.
    scaling_payload = {
        **dp.dataset_metadata(DT),
        "normalized": np.array(False),
        "normalization_mode": np.array("none"),
        "scaled": np.array(False),
        "scaling_mode": np.array("none"),
        "qoi_scale_factor": np.array(1.0, dtype=np.float64),
        "ctrl_scale_factor": np.array(1.0, dtype=np.float64),
    }

    # Write all three to <name>.<pid>.tmp.npz and rename them only when every
    # file is complete, so an interrupted run never leaves a truncated NPZ under
    # a name config.py loads.  np.savez stores fixed zip member dates, so the
    # bytes depend only on the arrays.
    os.makedirs(config.DATA_DIR, exist_ok=True)
    tmp = {k: f"{p[:-len('.npz')]}.{os.getpid()}.tmp.npz" for k, p in outputs.items()}
    try:
        np.savez(tmp["train"], qoi=out["train"][0], ctrl=out["train"][1],
                 num_memory=np.array(config.NUM_MEMORY),
                 num_recurrent=np.array(config.NUM_RECURRENT),
                 bursts_per_trajectory=np.array(NUM_BURSTS),
                 split_trajectories=np.array(SPLIT_TRAJECTORIES),
                 burst_event_fraction=np.array(BURST_EVENT_FRACTION),
                 **scaling_payload)
        np.savez(tmp["val"],   qoi=out["val"][0],   ctrl=out["val"][1],
                 num_memory=np.array(config.NUM_MEMORY),
                 num_recurrent=np.array(config.NUM_VAL_RECURRENT),
                 bursts_per_trajectory=np.array(NUM_BURSTS_VAL),
                 val_traj_fraction=np.array(VAL_TRAJ_FRACTION),
                 num_source_trajectories=np.array(n_val_files),
                 split_trajectories=np.array(SPLIT_TRAJECTORIES),
                 burst_event_fraction=np.array(BURST_EVENT_FRACTION),
                 **scaling_payload)
        np.savez(tmp["test"],  qoi=out["test"][0],  ctrl=out["test"][1],
                 num_memory=np.array(config.NUM_MEMORY),
                 num_recurrent=np.array(TEST_NREC_ACTUAL),
                 num_source_trajectories=np.array(n_test_traj),
                 complete_trajectory=np.array(TEST_FULL_TRAJECTORY),
                 **scaling_payload)
        for name in SPLIT_NAMES:
            os.replace(tmp[name], outputs[name])
    except BaseException:
        for p in tmp.values():
            if os.path.exists(p):
                os.remove(p)
        raise
    print("Saved:")
    for name in SPLIT_NAMES:
        print(f"  {outputs[name]}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RuntimeError as exc:          # a data error, e.g. an unreadable case file (named in the message)
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
