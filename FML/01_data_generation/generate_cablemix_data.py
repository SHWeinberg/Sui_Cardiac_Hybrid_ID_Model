#!/usr/bin/env python3
"""FEM cable runs + pair-clamp VC bursts -> the cablemix120_hj burst set of one key.

The recipe is the plan cablemix120_plan.json next to this script (its _comment
documents every choice): 120,000 training bursts = 100,000 bursts cut from
free-running FEM cable runs + 20,000 bursts drawn from the key's pair-clamp VC set
(s1s2pair_hj, built by generate_vc_data.py); 50 validation bursts and 36 complete
600-ms test rollouts come from held-out runs.  The cable runs have 50 and 10 cells
(periodic pacing at six BCLs, and S1-S2 runs sampled around the premature beat); in
the 10-cell runs every junction lies near the stimulated cell or the sealed end, so
the training data also cover the boundary conditions.

Sampling per cable source: the requested number of bursts is spread evenly over the
junctions.  Per junction, a fraction EVENT_FRACTION (the event bursts) starts among
the 15 % of start positions with the highest score, the rest uniformly over the
source window; the score of a start is the largest activity (|dIcleft| and |dCtrl|
increments, activity_scores()) in the predicted part of its burst.
Ctrl = [phi_L, phi_R, 100*hj_L, 100*hj_R], with h*j reconstructed from phi over the
whole run (data_processing.ina_availability), exactly as for the VC set.  One
default_rng(DATA_SEED = 42) drives every draw, in a fixed order: the train sources
(plan order, files sorted by name, junctions in order), the VC draw, the permutation
of the train set, then the validation set.

Inputs
    <CABLE_ROOT>/N50|N10/FEM<m>/<gj>/<run>.mat   cable runs of the MATLAB cable step
                                                 (-v7.3: t_save, phi, Icleft, stim_times, meta)
    FML_DATA_DIR/train_data_FEM<m>_GJ<gj>_s1s2pair_hj_nm50_nr5_dt0p02.npz   (VC slice)
Outputs, in FML_DATA_DIR (names from config.py)
    {train,val,test}_data_FEM<m>_GJ<gj>_cablemix120_hj_nm50_nr5_dt0p02.npz
    cablemix120_report_FEM<m>_GJ<gj>.json        QA report: counts per source, held-out
                                                 check, late-plateau phi_L - phi_R coverage
Besides qoi [N, 2, L] and ctrl [N, 4, L + 1] the NPZ record their provenance:
source names relative to CABLE_ROOT (N50/FEM10/strong/BCL400_nb4.mat), the source of
every train burst (burst_source_index / burst_source_names), the windows, the VC
slice, cablemix_root and the plan itself (plan_json).

Steps of one call: validate every input (files, meta.dt / dt_save / n_cells / mesh /
GJ, complete runs, held-out exclusion, the VC NPZ, the plan sums) -> build -> report.
When a report check fails, the three NPZ are renamed *.bad and the exit status is 1.
Memory variants and voltage-only variants are never built natively here (that would
select different bursts); derive_variants.py cuts them from this nm50 set.

Usage:
    python generate_cablemix_data.py --mesh 10 --gj strong [--validate-only] [--overwrite]
Environment: FML_WORK_DIR (or FML_DATA_DIR); CABLE_ROOT (default
$FML_WORK_DIR/fem/cable_runs), read only when the set must be built or validated.
If the three NPZ exist with a passing report, the step prints 'complete, skipped'.  A usage
or configuration error (e.g. FML_WORK_DIR or CABLE_ROOT missing) exits 2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import PchipInterpolator

# The package holds code only: never write bytecode caches into it, however this
# script is started (python -I ignores PYTHONDONTWRITEBYTECODE).
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # FML/: config.py
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))                              # data_processing.py

from config import CTRL_GATE_SCALE, DATASETS, DEFAULT_MEMLEN, GJS, MESHES, Config, cable_root   # noqa: E402
import data_processing as dp        # noqa: E402

DATASET = "cablemix120_hj"
# The set is always built at memory 50: shorter memories and the voltage-only Ctrl
# are exact slices of it (derive_variants.py).
NUM_MEMORY = DEFAULT_MEMLEN
PLAN_FILE = HERE / "cablemix120_plan.json"
EVENT_FRACTION = 0.3                 # share of a junction's bursts that start at high-score positions
# s2 window defaults: pre_ms 60 and post_ms 340 around the last onset (the plan sets them per item).
DEFAULT_PRE_MS, DEFAULT_POST_MS = 60.0, 340.0

# Late-plateau band of the coverage report (Ctrl units: mV and 100*h*j).
PLATEAU_HJ_MAX = 0.5
PLATEAU_PHI_ABS_MAX = 12.0
COVERAGE_D_THRESHOLDS = (1.0, 2.0, 4.0)

PLAN_KEYS = ("train", "vc", "val", "test", "held_out", "expect")
EXPECT_KEYS = ("dt_ms", "dt_save_ms", "train_bursts", "vc_bursts", "val_bursts", "test_rollouts")


# ---------------------------------------------------------------------------
# plan helpers
# ---------------------------------------------------------------------------

def load_plan(path: Path) -> dict:
    """The recipe JSON.  Its structure is checked here, its inputs by validate_plan()."""
    plan = json.loads(path.read_text())
    problems = [f"missing key '{k}'" for k in PLAN_KEYS if k not in plan]
    if not problems:
        items = ([("train", it) for it in plan["train"]] + [("val", plan["val"])]
                 + [("test", sp) for sp in plan["test"]])
        for role, item in items:
            root = item.get("root")
            if not isinstance(root, str) or not root or Path(root).is_absolute():
                problems.append(f"{role} item {item.get('glob')!r}: 'root' must be a folder "
                                f"relative to CABLE_ROOT")
            if not item.get("glob"):
                problems.append(f"{role} item: no 'glob'")
            if role == "train" and not isinstance(item.get("n"), int):
                problems.append(f"train item {item.get('glob')!r}: 'n' must be an integer")
            if role == "test" and "horizon_ms" not in item:
                problems.append(f"test item {item.get('glob')!r}: no 'horizon_ms'")
        for e in plan["vc"]:
            if e.get("dataset") not in DATASETS or not isinstance(e.get("n"), int):
                problems.append(f"vc entry {e}: needs 'dataset' (one of {tuple(DATASETS)}) "
                                f"and an integer 'n'")
        problems += [f"expect: missing '{k}'" for k in EXPECT_KEYS if k not in plan["expect"]]
    if problems:
        raise ValueError(f"{path.name}: " + "; ".join(problems))
    return plan


def plan_roots(plan: dict) -> list:
    """The item roots of the plan (folders below CABLE_ROOT), sorted."""
    items = list(plan["train"]) + [plan["val"]] + list(plan["test"])
    return sorted({str(it["root"]) for it in items})


def item_dir(item: dict, base_root: Path, mesh: int, gj: str) -> Path:
    """<CABLE_ROOT>/<item root>/FEM<m>/<gj>."""
    return base_root / item["root"] / f"FEM{mesh}" / gj


def resolve_files(item: dict, base_root: Path, mesh: int, gj: str, what: str) -> list:
    """Files of one plan item, sorted; FileNotFoundError when none match or their count is not n_files."""
    d = item_dir(item, base_root, mesh, gj)
    files = sorted(d.glob(item["glob"]))
    if not files:
        raise FileNotFoundError(f"{what}: glob {item['glob']!r} matches nothing in {d}"
                                + ("" if d.is_dir() else "  (directory does not exist)"))
    if "n_files" in item and len(files) != int(item["n_files"]):
        raise FileNotFoundError(f"{what}: glob {item['glob']!r} in {d} matches {len(files)} files, "
                                f"plan expects n_files={item['n_files']}: "
                                + ", ".join(f.name for f in files))
    return files


def prov_name(path: Path, base_root: Path) -> str:
    """Provenance name of a cable run: relative to CABLE_ROOT (N50/FEM46/weak/x.mat)."""
    return str(path.relative_to(base_root))


def vc_specs(plan: dict, mesh: int, gj: str, nm: int) -> list:
    """[(path, n)] of the VC slices: the train NPZ of each plan['vc'] data set of this key."""
    out = [(Path(Config(mesh, gj, nm, e["dataset"]).TRAIN_FILE), int(e["n"])) for e in plan["vc"]]
    return [(p, n) for p, n in out if n > 0]


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

def _meta_scalar(meta, key):
    """meta[key] as a Python scalar, or a str for a MATLAB char array; None when absent or empty."""
    if key not in meta:
        return None
    v = np.asarray(meta[key][()])
    if v.dtype.kind == "u" and v.dtype.itemsize == 2 and v.size > 1:      # MATLAB char
        return "".join(map(chr, v.ravel()))
    return v.ravel()[0].item() if v.size else None


def npz_member_shapes(path: Path) -> dict:
    """{key: shape} of an NPZ from the .npy headers, without loading the data."""
    out = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            if not name.endswith(".npy"):
                continue
            with zf.open(name) as fh:
                version = np.lib.format.read_magic(fh)
                shape, _, _ = np.lib.format._read_array_header(fh, version)
            out[name[:-4]] = tuple(shape)
    return out


def check_cable_file(path: Path, mesh: int, gj: str, n_cells, dt_expect, dt_save_expect) -> tuple:
    """(problems, info) for one FEM cable .mat (meta only, no data loaded)."""
    probs, info = [], {}
    try:
        with h5py.File(path, "r") as f:
            for k in ("t_save", "phi", "Icleft", "meta"):
                if k not in f:
                    probs.append(f"missing dataset/group '{k}'")
            if probs:
                return probs, info
            m = f["meta"]
            info = {k: _meta_scalar(m, k) for k in
                    ("n_cells", "dt", "dt_save", "dtS", "dt_factor", "mesh_idx", "gj_coupling",
                     "phi_finite", "T_total")}
            nt = f["t_save"].size
            t_last = float(f["t_save"][0, -1]) if f["t_save"].ndim == 2 else float(f["t_save"][-1])
            info.update(nt=int(nt), t_last=t_last, phi_shape=tuple(f["phi"].shape),
                        icleft_shape=tuple(f["Icleft"].shape))
    except Exception as exc:                                    # noqa: BLE001
        return [f"not readable with h5py: {type(exc).__name__}: {exc}"], info
    if info["phi_finite"] is None or not bool(info["phi_finite"]):
        probs.append(f"meta.phi_finite = {info['phi_finite']}")
    nc = info["n_cells"]
    if n_cells is not None and (nc is None or int(round(nc)) != int(n_cells)):
        probs.append(f"meta.n_cells = {nc}, expected {n_cells}")
    if dt_expect is not None and (info["dt"] is None or abs(info["dt"] - dt_expect) > 1e-9):
        probs.append(f"meta.dt = {info['dt']}, expected {dt_expect}")
    if dt_save_expect is not None and (info["dt_save"] is None or abs(info["dt_save"] - dt_save_expect) > 1e-9):
        probs.append(f"meta.dt_save = {info['dt_save']}, expected {dt_save_expect}")
    if info["mesh_idx"] is not None and int(round(info["mesh_idx"])) != int(mesh):
        probs.append(f"meta.mesh_idx = {info['mesh_idx']}, expected {mesh}")
    if info["gj_coupling"] is not None and str(info["gj_coupling"]).lower() != gj:
        probs.append(f"meta.gj_coupling = {info['gj_coupling']!r}, expected {gj!r}")
    ncell_data = info["phi_shape"][1] if len(info["phi_shape"]) == 2 else None
    if nc is not None and ncell_data is not None and int(round(nc)) not in info["phi_shape"]:
        probs.append(f"phi shape {info['phi_shape']} does not contain meta.n_cells {nc}")
    if info["T_total"] is not None and info["t_last"] < float(info["T_total"]) - 0.05:
        probs.append(f"incomplete run: t_save ends at {info['t_last']:g} ms < T_total {info['T_total']:g} ms")
    return probs, info


def check_vc_file(path: Path, n: int, mesh: int, gj: str, nm: int, nr: int, dt: float,
                  train_len: int, n_ctrl: int) -> tuple:
    """(problems, n_available) for one VC train NPZ (headers only + scalars)."""
    if not path.is_file():
        return [f"VC NPZ missing: {path}"], 0
    probs = []
    try:
        shapes = npz_member_shapes(path)
        with np.load(path) as z:
            scal = {k: np.asarray(z[k]).item() for k in
                    ("num_memory", "num_recurrent", "dt_ms", "mesh_idx", "gj_coupling",
                     "normalized", "scaled", "qoi_scale_factor", "ctrl_scale_factor") if k in z.files}
    except Exception as exc:                                    # noqa: BLE001
        return [f"VC NPZ not readable: {path}: {type(exc).__name__}: {exc}"], 0
    m = re.search(r"(?:^|_)FEM(\d+)_GJ(strong|weak)_", path.name)
    if "mesh_idx" in scal or "gj_coupling" in scal:
        if "mesh_idx" in scal and int(scal["mesh_idx"]) != int(mesh):
            probs.append(f"{path.name}: mesh_idx key {scal['mesh_idx']} != FEM{mesh}")
        if "gj_coupling" in scal and str(scal["gj_coupling"]).lower() != gj:
            probs.append(f"{path.name}: gj_coupling key {scal['gj_coupling']!r} != {gj!r}")
    if m is None and not ("mesh_idx" in scal and "gj_coupling" in scal):
        probs.append(f"{path.name}: cannot tell its mesh/GJ (no FEM<m>_GJ<gj>_ in the name, no keys)")
    elif m is not None and (int(m.group(1)) != int(mesh) or m.group(2) != gj):
        probs.append(f"{path.name}: file name says FEM{m.group(1)}/{m.group(2)}, building FEM{mesh}/{gj}")
    if "qoi" not in shapes or "ctrl" not in shapes:
        return probs + [f"{path.name}: no qoi/ctrl arrays"], 0
    nq, nc = shapes["qoi"], shapes["ctrl"]
    if nq[1:] != (2, train_len) or nc[1:] != (n_ctrl, train_len + 1) or nq[0] != nc[0]:
        probs.append(f"{path.name}: qoi {nq} / ctrl {nc}, expected (*, 2, {train_len}) / (*, {n_ctrl}, {train_len + 1})")
    if "num_memory" in scal and int(scal["num_memory"]) != nm:
        probs.append(f"{path.name}: num_memory {scal['num_memory']} != {nm}")
    if "num_recurrent" not in scal or int(scal["num_recurrent"]) != nr:
        probs.append(f"{path.name}: num_recurrent {scal.get('num_recurrent')} != {nr}")
    if "dt_ms" not in scal or abs(float(scal["dt_ms"]) - dt) > 1e-12:
        probs.append(f"{path.name}: dt_ms {scal.get('dt_ms')} != {dt}")
    if nq[0] < n:
        probs.append(f"{path.name}: {nq[0]} bursts < {n} requested")
    # the cable bursts are raw (normalized=False, scale 1): the VC slice must be in the same units
    for k in ("normalized", "scaled"):
        if k in scal and bool(scal[k]):
            probs.append(f"{path.name}: {k}=True, cable data are raw ({k}=False)")
    for k in ("qoi_scale_factor", "ctrl_scale_factor"):
        if k in scal and abs(float(scal[k]) - 1.0) > 1e-12:
            probs.append(f"{path.name}: {k}={scal[k]}, cable data use 1.0")
    return probs, int(nq[0])


def check_vc_units(path: Path, q: np.ndarray, c: np.ndarray) -> None:
    """Raise if the selected VC bursts are not raw mV / 100*h*j units like the cable bursts."""
    if not (np.isfinite(q).all() and np.isfinite(c).all()):
        raise ValueError(f"{path.name}: non-finite qoi/ctrl in the selected VC bursts")
    phi_max = float(np.abs(c[:, 0:2]).max())
    if phi_max >= 200.0:
        raise ValueError(f"{path.name}: |phi| up to {phi_max:g} mV (expected raw mV, < 200)")
    if c.shape[1] >= 4:
        hj = c[:, 2:4]
        if hj.min() < -1e-9 or hj.max() > 100.0 + 1e-9:
            raise ValueError(f"{path.name}: 100*h*j channel in [{hj.min():g}, {hj.max():g}], expected [0, 100]")


def validate_plan(plan: dict, base_root: Path, config, gj: str, nm: int, nr: int, dt: float,
                  train_len: int, n_val: int, verbose: bool = True) -> list:
    """All problems of the plan's inputs (empty list = ready to build)."""
    mesh = int(config.MESH_IDX)
    exp = plan.get("expect", {})
    dt_exp, dts_exp = exp.get("dt_ms"), exp.get("dt_save_ms")
    problems = []
    train_real, train_names = {}, []
    groups = ([("train", it) for it in plan["train"]] + [("val", plan["val"])]
              + [("test", sp) for sp in plan["test"]])
    seen = {}
    for role, item in groups:
        try:
            files = resolve_files(item, base_root, mesh, gj, role)
        except FileNotFoundError as exc:
            problems.append(str(exc))
            continue
        for f in files:
            name = prov_name(f, base_root)
            if role == "train":
                train_real[os.path.realpath(f)] = name
                train_names.append(f.name)
            if f in seen:
                continue
            p, info = check_cable_file(f, mesh, gj, item.get("n_cells"), dt_exp, dts_exp)
            seen[f] = (p, info)
            if verbose:
                print(f"  [{'ok ' if not p else 'BAD'}] {role:5s} {name:40s} n_cells={info.get('n_cells')} "
                      f"dt={info.get('dt')} T={info.get('t_last')}" + (f"  -> {'; '.join(p)}" if p else ""))
            problems += [f"{name}: {x}" for x in p]
    # held-out exclusion: by name (plan["held_out"]) and by real path (val/test files)
    held = set(plan.get("held_out", []))
    for nm_ in sorted(held.intersection(train_names)):
        problems.append(f"held-out file {nm_} is matched by a train glob")
    for role, item in groups:
        if role == "train":
            continue
        try:
            files = resolve_files(item, base_root, mesh, gj, role)
        except FileNotFoundError:
            continue
        for f in files[:1]:                      # the builder uses the first match
            rp = os.path.realpath(f)
            if rp in train_real:
                problems.append(f"{role} source {prov_name(f, base_root)} is also a train source "
                                f"({train_real[rp]})")
            if held and f.name not in held:
                problems.append(f"{role} source {f.name} is not listed in plan['held_out']")
    # VC slices
    n_vc_total = 0
    for p, n in vc_specs(plan, mesh, gj, nm):
        probs, n_av = check_vc_file(p, n, mesh, gj, nm, nr, dt, train_len, int(config.NUM_CTRL))
        n_vc_total += n
        if verbose:
            print(f"  [{'ok ' if not probs else 'BAD'}] vc    {p}  {n_av} available, {n} requested")
        problems += probs
    # planned counts
    n_train = sum(int(it["n"]) for it in plan["train"]) + n_vc_total
    if "train_bursts" in exp and n_train != int(exp["train_bursts"]):
        problems.append(f"plan sums to {n_train} train bursts, expect.train_bursts = {exp['train_bursts']}")
    if "vc_bursts" in exp and n_vc_total != int(exp["vc_bursts"]):
        problems.append(f"plan has {n_vc_total} VC bursts, expect.vc_bursts = {exp['vc_bursts']}")
    if "val_bursts" in exp and n_val != int(exp["val_bursts"]):
        problems.append(f"N_VAL = {n_val}, expect.val_bursts = {exp['val_bursts']}")
    if "test_rollouts" in exp:
        n_t = 0
        for sp in plan["test"]:
            js = sp.get("junctions", "all")
            if js == "all":
                nc = sp.get("n_cells")
                if nc is None:
                    n_t = None
                    break
                n_t += int(nc) - 1
            else:
                n_t += len(js)
        if n_t is not None and n_t != int(exp["test_rollouts"]):
            problems.append(f"test specs give {n_t} rollouts, expect.test_rollouts = {exp['test_rollouts']}")
    return problems


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def load_run(path: Path, dt_ms: float):
    """Return (grid_ms, qoi (T, J, 2), ctrl (T+1, J, C), onsets_ms)."""
    with h5py.File(path, "r") as f:
        t = np.asarray(f["t_save"]).reshape(-1).astype(np.float64)
        phi = np.asarray(f["phi"], dtype=np.float64)            # (Nt, Ncell) via h5py
        cleft = np.moveaxis(np.asarray(f["Icleft"], dtype=np.float64), -1, 0)  # (Nt, J, 2)
        onsets = np.asarray(f["stim_times"]).reshape(-1).astype(np.float64) if "stim_times" in f else np.array([0.0])
    if phi.shape[0] != t.size or cleft.shape[0] != t.size:
        raise ValueError(f"{path.name}: time mismatch phi={phi.shape} cleft={cleft.shape} t={t.shape}")
    n_cell = phi.shape[1]
    if cleft.shape[1] != n_cell - 1 or cleft.shape[2] != 2:
        raise ValueError(f"{path.name}: not a 1-D cable: phi={phi.shape}, Icleft={cleft.shape}")
    if t[0] > 0.0:                                   # every cable run is saved from its rest state at t = 0
        raise ValueError(f"{path.name}: t_save starts at {t[0]:g} ms, expected 0")
    native_dt = float(np.min(np.diff(t)))
    if dt_ms < native_dt - 1e-12:
        raise ValueError(f"{path.name}: saved every {native_dt:g} ms, coarser than dt={dt_ms:g}")
    n_grid = int(np.floor((t[-1] - t[0]) / dt_ms + 1e-9)) + 1
    grid = t[0] + dt_ms * np.arange(n_grid)
    phi_g = PchipInterpolator(t, phi, axis=0, extrapolate=False)(grid)
    qoi_g = PchipInterpolator(t, cleft, axis=0, extrapolate=False)(grid)
    if not (np.isfinite(phi_g).all() and np.isfinite(qoi_g).all()):
        raise ValueError(f"{path.name}: non-finite samples after interpolation")
    hj = dp.ina_availability(phi_g, dt_ms) * float(CTRL_GATE_SCALE)
    ctrl = np.stack((phi_g[:, :-1], phi_g[:, 1:], hj[:, :-1], hj[:, 1:]), axis=2)
    # Ctrl-now contract: Ctrl is one sample longer than QoI.
    return grid, qoi_g[:-1], ctrl, onsets


def activity_scores(qoi: np.ndarray, ctrl: np.ndarray, burst_len: int, history_len: int) -> np.ndarray:
    """Score of every start, (n_starts, J): the largest activity in the predicted part of the burst.

    Activity of sample n: |dIcleft|_n / q95 + 0.25 |dCtrl|_n / q95 (increments maximised over the channels, each
    term divided by its 95th percentile over the run, per junction).  The first history_len samples of a burst
    are its history; the remaining burst_len - history_len samples are predicted.
    """
    ctrl = ctrl[:qoi.shape[0]]
    dq = np.max(np.abs(np.diff(qoi, axis=0)), axis=2)
    dc = np.max(np.abs(np.diff(ctrl, axis=0)), axis=2)

    def scale(v):
        d = np.maximum(np.quantile(v, 0.95, axis=0), np.finfo(np.float64).eps)
        return v / d[None, :]

    act = np.zeros(qoi.shape[:2]); act[1:] = scale(dq) + 0.25 * scale(dc)
    n_starts = qoi.shape[0] - burst_len + 1
    future_len = burst_len - history_len
    win = np.lib.stride_tricks.sliding_window_view(act, window_shape=future_len, axis=0)
    return win[history_len:history_len + n_starts].max(axis=2)


def event_allocation(per: np.ndarray, event_fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Event bursts per junction so that the total is round(sum(per) * event_fraction) (largest remainder,
    random tie order, never more than per[j]).  Used for small sets such as the 50-burst validation set, where
    rounding per junction (1-2 bursts each over 49 junctions) leaves almost no event bursts."""
    ideal = per * event_fraction
    n_ev = np.minimum(np.floor(ideal).astype(np.int64), per)
    target = int(round(per.sum() * event_fraction))
    order = np.lexsort((rng.random(per.size), -(ideal - n_ev)))       # largest remainder first, random ties
    for j in order:
        if n_ev.sum() >= target:
            break
        if n_ev[j] < per[j]:
            n_ev[j] += 1
    return n_ev


def sample_starts(scores: np.ndarray, lo: int, hi: int, n_total: int, event_fraction: float,
                  rng: np.random.Generator, exact_event_total: bool = False) -> np.ndarray:
    """(n_total, 2) rows of (junction, start) with starts in [lo, hi), spread evenly over the junctions.

    Per junction, round(per[j] * event_fraction) event bursts start among its top 15 % scores and the rest
    uniformly over [lo, hi) (no start twice).  exact_event_total=True (validation set) allocates the event
    bursts with event_allocation() instead, so that their total matches event_fraction.
    """
    n_j = scores.shape[1]
    per = np.full(n_j, n_total // n_j); per[:n_total - per.sum()] += 1
    ev_alloc = event_allocation(per, event_fraction, rng) if exact_event_total else None
    rows = []
    cand_all = np.arange(lo, hi)
    for j in range(n_j):
        if per[j] == 0:
            continue
        sc = scores[lo:hi, j]
        n_ev = int(ev_alloc[j]) if ev_alloc is not None else int(round(per[j] * event_fraction))
        thr = np.quantile(sc, 0.85)
        ev_pool = cand_all[sc >= thr]
        if ev_pool.size < n_ev:
            ev_pool = cand_all[np.argsort(sc)[-n_ev:]]
        ev = rng.choice(ev_pool, n_ev, replace=False) if n_ev else np.empty(0, np.int64)
        rest = np.setdiff1d(cand_all, ev, assume_unique=False)
        bg = rng.choice(rest, per[j] - n_ev, replace=False)
        starts = np.concatenate((ev, bg))
        rows.append(np.stack((np.full(starts.size, j), starts), axis=1))
    return np.concatenate(rows)


def gather(qoi, ctrl, pairs, burst_len):
    """Bursts of the (junction, start) pairs: qoi (n, 2, burst_len) and ctrl (n, C, burst_len + 1)."""
    q = np.empty((pairs.shape[0], qoi.shape[2], burst_len))
    c = np.empty((pairs.shape[0], ctrl.shape[2], burst_len + 1))
    for r, (j, s) in enumerate(pairs):
        q[r] = qoi[s:s + burst_len, j].T
        c[r] = ctrl[s:s + burst_len + 1, j].T
    return q, c


def source_window(window: str, grid: np.ndarray, onsets: np.ndarray, n_starts: int, burst_len: int, dt: float,
                  pre_ms: float = DEFAULT_PRE_MS, post_ms: float = DEFAULT_POST_MS):
    """Start range [lo, hi) of a source: every start, or for window 's2' the starts from burst_len samples
    before (last onset - pre_ms) up to (last onset + post_ms)."""
    if window == "s2":
        t_on = float(onsets[-1])
        lo = max(0, int(round((t_on - pre_ms) / dt)) - burst_len)
        hi = min(n_starts, int(round((t_on + post_ms) / dt)))
    else:
        lo, hi = 0, n_starts
    if hi - lo < 10:
        raise ValueError(f"window [{lo}, {hi}) too short")
    return lo, hi


def burst_source(path: Path, n_bursts: int, window: str, burst_len: int, history_len: int,
                 event_fraction: float, dt: float, rng: np.random.Generator,
                 pre_ms: float = DEFAULT_PRE_MS, post_ms: float = DEFAULT_POST_MS, exact_event_total: bool = False):
    """n_bursts bursts of one cable run, drawn by sample_starts() in the source window.

    Returns qoi (n, 2, burst_len), ctrl (n, C, burst_len + 1), the (junction, start) pairs, the event flag of
    every burst (score >= its junction's 85th percentile in the window), the window in ms and the cell count.
    """
    grid, qoi, ctrl, onsets = load_run(path, dt)
    n_starts = qoi.shape[0] - burst_len + 1
    scores = activity_scores(qoi, ctrl, burst_len, history_len)
    lo, hi = source_window(window, grid, onsets, n_starts, burst_len, dt, pre_ms, post_ms)
    if n_bursts > (hi - lo) * qoi.shape[1]:
        raise ValueError(f"{path.name}: asked {n_bursts} bursts from {(hi-lo)*qoi.shape[1]} starts")
    pairs = sample_starts(scores, lo, hi, n_bursts, event_fraction, rng, exact_event_total=exact_event_total)
    q, c = gather(qoi, ctrl, pairs, burst_len)
    ev_thr = np.quantile(scores[lo:hi], 0.85, axis=0)
    is_event = scores[pairs[:, 1], pairs[:, 0]] >= ev_thr[pairs[:, 0]]
    return q, c, pairs, is_event, (grid[lo], grid[min(hi, grid.size - 1)]), qoi.shape[1] + 1


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def plateau_coverage(ctrl: np.ndarray, group: np.ndarray | None = None, group_names=None) -> dict:
    """Late-plateau phi_L - phi_R coverage of (N, 4, L+1) Ctrl bursts.

    Band: both 100*h*j < PLATEAU_HJ_MAX and both |phi| <= PLATEAU_PHI_ABS_MAX.
    Counts are over all (burst, sample) Ctrl points and over bursts with at
    least one such point; a burst is one training example.
    """
    def one(c):
        phl, phr, hl, hr = c[:, 0], c[:, 1], c[:, 2], c[:, 3]
        band = (hl < PLATEAU_HJ_MAX) & (hr < PLATEAU_HJ_MAX) & (np.abs(phl) <= PLATEAU_PHI_ABS_MAX) \
            & (np.abs(phr) <= PLATEAU_PHI_ABS_MAX)
        d = phl - phr
        r = {"bursts": int(c.shape[0]), "samples": int(band.size),
             "band_samples": int(band.sum()), "band_bursts": int(band.any(axis=1).sum())}
        for th in COVERAGE_D_THRESHOLDS:
            for sign, m in (("lt_-", band & (d < -th)), ("gt_+", band & (d > th))):
                key = f"d_{sign}{th:g}"
                r[f"{key}_samples"] = int(m.sum())
                r[f"{key}_bursts"] = int(m.any(axis=1).sum())
        if band.any():
            r["band_d_min"], r["band_d_max"] = float(d[band].min()), float(d[band].max())
        return r

    out = {"all": one(ctrl)}
    if group is not None:
        for g in np.unique(group):
            out[group_names[g]] = one(ctrl[group == g])
    return out


def group_of(name: str) -> str:
    """Report group of a source name: 'VC', its item root (e.g. N50, N10) or 'cable'."""
    if name.startswith("VC:"):
        return "VC"
    parts = Path(name).parts
    return parts[0] if len(parts) > 1 else "cable"


def build_report(plan: dict, out: dict, config, report_path: Path, plan_path: Path) -> int:
    """Check the built NPZ against plan['expect'] and write the QA report; 0 if every check passes."""
    exp = plan.get("expect", {})
    tr, va, te = (np.load(out[k]) for k in ("train", "val", "test"))
    checks = {}

    def chk(name, got, want):
        checks[name] = {"got": got, "expected": want, "ok": want is None or got == want}

    n_train = int(tr["qoi"].shape[0])
    vc_count = int(tr["vc_count"])
    chk("train_bursts", n_train, exp.get("train_bursts"))
    chk("vc_count", vc_count, exp.get("vc_bursts"))
    chk("val_bursts", int(va["qoi"].shape[0]), exp.get("val_bursts"))
    chk("test_rollouts", int(te["qoi"].shape[0]), exp.get("test_rollouts"))
    chk("train_len", int(tr["qoi"].shape[2]), int(config.BURST_LEN))
    chk("val_len", int(va["qoi"].shape[2]), int(config.VAL_BURST_LEN))
    chk("ctrl_channels", int(tr["ctrl"].shape[1]), int(config.NUM_CTRL))
    chk("cable_plus_vc", int(np.sum(tr["source_counts"])) + vc_count, n_train)

    src_names = [str(s) for s in tr["source_names"]]
    sources = [{"name": n, "bursts": int(c), "event_bursts": int(e), "window_ms": [float(w[0]), float(w[1])]}
               for n, c, e, w in zip(src_names, tr["source_counts"], tr["source_event_counts"],
                                     tr["source_windows_ms"])]
    if "source_n_cells" in tr.files:
        for s, nc in zip(sources, tr["source_n_cells"]):
            s["n_cells"] = int(nc)
    per_group = {}
    for s in sources:
        per_group[group_of(s["name"])] = per_group.get(group_of(s["name"]), 0) + s["bursts"]
    if vc_count:
        per_group["VC"] = vc_count

    held = sorted(set(plan.get("held_out", [])))
    train_base = {Path(n).name for n in src_names}
    val_src = [str(s) for s in va["source_names"]]
    test_src = sorted({str(s).split(":j")[0] for s in te["source_names"]})
    leaks = sorted(train_base.intersection(held)) + sorted(
        n for n in val_src + test_src if n in set(src_names))
    held_check = {"held_out": held, "train_files_matching_held_out": sorted(train_base.intersection(held)),
                  "val_sources": val_src, "test_sources": test_src, "ok": not leaks}
    checks["held_out_exclusion"] = {"got": leaks, "expected": [], "ok": not leaks}

    group = names = None
    if "burst_source_index" in tr.files:
        bnames = [str(s) for s in tr["burst_source_names"]]
        gnames = sorted({group_of(n) for n in bnames})
        gidx = np.array([gnames.index(group_of(n)) for n in bnames])
        group, names = gidx[np.asarray(tr["burst_source_index"])], gnames
    ctrl = np.asarray(tr["ctrl"])
    cov = {"band": {"hj100_lt": PLATEAU_HJ_MAX, "abs_phi_le_mV": PLATEAU_PHI_ABS_MAX,
                    "d": "phi_L - phi_R (left = lower-index cell)"},
           "train": plateau_coverage(ctrl, group, names) if ctrl.shape[1] >= 4 else "no h*j channels"}
    tc = np.asarray(te["ctrl"])
    if tc.shape[1] >= 4:
        tgroup = np.array([0 if str(s).startswith("N10/") else 1 if str(s).startswith("N50/") else 2
                           for s in te["source_names"]])
        cov["test"] = plateau_coverage(tc, tgroup, ["N10", "N50", "other"])
    del ctrl, tc

    report = {
        "dataset": config.DATASET, "mesh": int(config.MESH_IDX), "gj": str(config.GJ_COUPLING),
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "plan": {"path": str(plan_path),
                 "sha256": hashlib.sha256(Path(plan_path).read_bytes()).hexdigest(),
                 "expect": exp, "val": plan.get("val")},
        "files": {k: {"path": str(p), "bytes": p.stat().st_size} for k, p in out.items()},
        "cablemix_root": str(tr["cablemix_root"]) if "cablemix_root" in tr.files else str(tr["source_dir"]),
        "event_fraction": float(tr["event_fraction"]), "data_seed": int(tr["data_seed"]),
        "checks": checks, "ok": all(c["ok"] for c in checks.values()),
        "train_per_group": per_group, "train_sources": sources,
        "vc": {"count": vc_count, "source": str(tr["vc_source"]),
               "per_file": ({str(s): int(n) for s, n in zip(tr["vc_sources"], tr["vc_counts"])}
                            if "vc_sources" in tr.files else None)},
        "val": {"bursts": int(va["qoi"].shape[0]), "sources": val_src,
                "windows_ms": np.asarray(va["source_windows_ms"]).tolist()},
        "test": {"rollouts": int(te["qoi"].shape[0]), "steps": int(te["num_recurrent"]),
                 "names": [str(s) for s in te["source_names"]]},
        "held_out_check": held_check,
        "late_plateau_coverage": cov,
    }
    # The report decides whether a later run skips this key: write it atomically.
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = report_path.with_name(f"{report_path.name[:-len('.json')]}.{os.getpid()}.tmp.json")
    tmp.write_text(json.dumps(report, indent=1))
    os.replace(tmp, report_path)
    print("=" * 72)
    print(f"report -> {report_path}")
    for k, c in checks.items():
        print(f"  [{'ok ' if c['ok'] else 'BAD'}] {k:20s} got {c['got']}  expected {c['expected']}")
    print(f"  train per group: {per_group}")
    a = cov["train"]["all"] if isinstance(cov["train"], dict) else {}
    if a:
        print(f"  late-plateau band: {a['band_samples']} samples in {a['band_bursts']} bursts;  d<-1/-2/-4: "
              f"{a['d_lt_-1_bursts']}/{a['d_lt_-2_bursts']}/{a['d_lt_-4_bursts']} bursts,  d>+1/+2/+4: "
              f"{a['d_gt_+1_bursts']}/{a['d_gt_+2_bursts']}/{a['d_gt_+4_bursts']} bursts")
    print("=" * 72)
    return 0 if report["ok"] else 1


def report_passes(report_path: Path, config) -> bool:
    """True when the report exists and says ok for this data set and key."""
    try:
        report = json.loads(report_path.read_text())
    except (OSError, ValueError):
        return False
    return (isinstance(report, dict) and report.get("ok") is True
            and report.get("dataset") == config.DATASET
            and report.get("mesh") == config.MESH_IDX
            and report.get("gj") == config.GJ_COUPLING)


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def build(plan: dict, config, root: Path, out: dict, n_val: int) -> None:
    """Draw the train / val / test bursts and write the three NPZ."""
    dt = float(config.dt)
    nm, nr = int(config.NUM_MEMORY), int(config.NUM_RECURRENT)
    train_len, val_len = int(config.BURST_LEN), int(config.VAL_BURST_LEN)
    history_len = nm + 1
    gj = str(config.GJ_COUPLING).lower()
    mesh = int(config.MESH_IDX)
    # Recorded as source_dir (provenance only: the runs lie in the item roots N50/ and N10/).
    src_dir = root / f"FEM{mesh}" / gj
    event_fraction = EVENT_FRACTION
    seed = int(config.DATA_SEED)

    rng = np.random.default_rng(seed)
    vcs = vc_specs(plan, mesh, gj, nm)
    n_vc = sum(n for _, n in vcs)

    print("=" * 72)
    print(f"cablemix dataset  {config.DATASET}  FEM{mesh}/{gj}")
    print(f"cable root      : {root}  (item roots {', '.join(plan_roots(plan))})")
    print(f"dt / nm / nr    : {dt} / {nm} / {nr}   train L={train_len}, val L={val_len}")
    print(f"ctrl channels   : {config.NUM_CTRL}")
    print(f"VC bursts       : {n_vc} from {', '.join(p.name for p, _ in vcs) if n_vc else '-'}")
    print(f"event fraction  : {event_fraction}   seed {seed}")
    print(f"output          : {out['train'].parent}")
    print("=" * 72)

    # ---- train ---------------------------------------------------------------
    t_start = time.perf_counter()
    q_parts, c_parts, prov, burst_src = [], [], [], []
    for item in plan["train"]:
        files = resolve_files(item, root, mesh, gj, "train")
        per = np.full(len(files), item["n"] // len(files)); per[:item["n"] - per.sum()] += 1
        for f, n in zip(files, per):
            t0 = time.perf_counter()
            q, c, pairs, ev, win, n_cell = burst_source(
                f, int(n), item.get("window", "all"), train_len, history_len, event_fraction, dt, rng,
                float(item.get("pre_ms", DEFAULT_PRE_MS)), float(item.get("post_ms", DEFAULT_POST_MS)))
            q_parts.append(q); c_parts.append(c)
            burst_src.append(np.full(q.shape[0], len(prov), np.int32))
            name = prov_name(f, root)
            prov.append((name, int(n), int(ev.sum()), float(win[0]), float(win[1]), n_cell))
            print(f"  {name:32s} {n:6d} bursts ({ev.sum():5d} event)  window [{win[0]:.0f}, {win[1]:.0f}] ms"
                  f"  {n_cell} cells  {time.perf_counter() - t0:.1f} s", flush=True)
    n_cable = sum(p[1] for p in prov)
    vc_names = []
    for k, (vc_npz, n_k) in enumerate(vcs):
        with np.load(vc_npz) as z:
            zq, zc = z["qoi"], z["ctrl"]             # read each member once
            vc_nr = int(z["num_recurrent"])
        if vc_nr != nr or zq.shape[2] != train_len or zc.shape[1] != config.NUM_CTRL:
            raise ValueError(f"{vc_npz}: shape/nr mismatch with nm{nm} nr{nr} C{config.NUM_CTRL}")
        idx = rng.choice(zq.shape[0], n_k, replace=False)
        check_vc_units(vc_npz, zq[idx], zc[idx])
        q_parts.append(zq[idx]); c_parts.append(zc[idx])
        del zq, zc
        burst_src.append(np.full(n_k, len(prov) + k, np.int32))
        vc_names.append(f"VC:{vc_npz.name}")
        print(f"  {'VC ' + vc_npz.name[:29]:32s} {n_k:6d} bursts")
    train_q = np.concatenate(q_parts); train_c = np.concatenate(c_parts)
    del q_parts, c_parts
    perm = rng.permutation(train_q.shape[0]); train_q, train_c = train_q[perm], train_c[perm]
    burst_src = np.concatenate(burst_src)[perm]
    print(f"train total     : {train_q.shape[0]} ({n_cable} cable + {n_vc} VC)  "
          f"{time.perf_counter() - t_start:.1f} s")

    # ---- val -----------------------------------------------------------------
    vitem = plan["val"]
    vfile = resolve_files(vitem, root, mesh, gj, "val")
    val_q, val_c, _, val_ev, vwin, _ = burst_source(
        vfile[0], n_val, vitem.get("window", "all"), val_len, history_len, event_fraction, dt, rng,
        float(vitem.get("pre_ms", DEFAULT_PRE_MS)), float(vitem.get("post_ms", DEFAULT_POST_MS)),
        exact_event_total=True)                  # round(event_fraction * n_val) event bursts in total
    vname = prov_name(vfile[0], root)
    print(f"val             : {val_q.shape[0]} from {vname} ({val_ev.sum()} event)")

    # ---- test: complete-trajectory rollouts ---------------------------------
    specs = plan["test"]
    tq, tc, tnames = [], [], []
    test_len = None
    for sp in specs:
        tfile = resolve_files(sp, root, mesh, gj, "test")[0]
        grid, qoi, ctrl, _ = load_run(tfile, dt)
        s0 = int(round(float(sp.get("t0_ms", 0.0)) / dt))
        L = nm + 1 + int(round(float(sp["horizon_ms"]) / dt))
        if test_len is None:
            test_len = L
        elif L != test_len:
            raise ValueError("all test rollouts must share one horizon")
        if s0 + L + 1 > qoi.shape[0] + 1:
            raise ValueError(f"{tfile.name}: window {sp} exceeds the run")
        js = range(qoi.shape[1]) if sp.get("junctions", "all") == "all" else [int(j) for j in sp["junctions"]]
        tname = prov_name(tfile, root)
        for j in js:
            if not 0 <= j < qoi.shape[1]:
                raise ValueError(f"{tname}: junction {j} outside 0..{qoi.shape[1] - 1}")
            tq.append(qoi[s0:s0 + L, j].T); tc.append(ctrl[s0:s0 + L + 1, j].T)
            tnames.append(f"{tname}:j{j}@{sp.get('t0_ms', 0.0):g}ms")
        del grid, qoi, ctrl
    test_q, test_c = np.stack(tq), np.stack(tc)
    n_j = test_q.shape[0]
    test_nrec = test_len - nm - 1
    print(f"test            : {n_j} rollouts of {test_nrec} steps ({test_nrec*dt:g} ms): "
          + ", ".join(f"{sp['root']}/{sp['glob']}@{sp.get('t0_ms', 0):g}" for sp in specs))

    common = dict(num_memory=np.array(nm), dt_ms=np.array(dt),
                  normalized=np.array(False), normalization_mode=np.array("none"),
                  scaled=np.array(False), scaling_mode=np.array("none"),
                  qoi_scale_factor=np.array(1.0), ctrl_scale_factor=np.array(1.0),
                  mesh_idx=np.array(config.MESH_IDX), gj_coupling=np.array(gj),
                  source_dir=np.array(str(src_dir)), event_fraction=np.array(event_fraction),
                  data_seed=np.array(seed),
                  cablemix_root=np.array(str(root)), plan_json=np.array(json.dumps(plan)))
    extra_train = dict(burst_source_index=burst_src,
                       burst_source_names=np.array([p[0] for p in prov] + vc_names),
                       source_n_cells=np.array([p[5] for p in prov]),
                       vc_sources=np.array([str(p) for p, _ in vcs]),
                       vc_counts=np.array([n for _, n in vcs]))
    vc_source = ";".join(str(p) for p, _ in vcs)
    out["train"].parent.mkdir(parents=True, exist_ok=True)
    # Write all three to <name>.<pid>.tmp.npz and rename only when every file is complete, so an
    # interrupted job never leaves a truncated NPZ under a name config.py loads.  np.savez stores
    # fixed zip member dates, so the bytes depend only on the arrays.
    tmp = {k: p.with_name(f"{p.name[:-len('.npz')]}.{os.getpid()}.tmp.npz") for k, p in out.items()}
    try:
        np.savez(tmp["train"], qoi=train_q, ctrl=train_c, num_recurrent=np.array(nr),
                 bursts_per_trajectory=np.array(-1),
                 source_names=np.array([p[0] for p in prov]), source_counts=np.array([p[1] for p in prov]),
                 source_event_counts=np.array([p[2] for p in prov]),
                 source_windows_ms=np.array([[p[3], p[4]] for p in prov]),
                 vc_count=np.array(n_vc), vc_source=np.array(vc_source if n_vc else ""), **extra_train, **common)
        np.savez(tmp["val"], qoi=val_q, ctrl=val_c, num_recurrent=np.array(config.NUM_VAL_RECURRENT),
                 bursts_per_trajectory=np.array(-1), source_names=np.array([vname]),
                 source_windows_ms=np.array([[vwin[0], vwin[1]]]), **common)
        np.savez(tmp["test"], qoi=test_q, ctrl=test_c, num_recurrent=np.array(test_nrec),
                 complete_trajectory=np.array(True), num_source_trajectories=np.array(n_j),
                 source_names=np.array(tnames), **common)
        for k in ("train", "val", "test"):
            os.replace(tmp[k], out[k])
    except BaseException:
        for p in tmp.values():
            p.unlink(missing_ok=True)
        raise
    for k, p in out.items():
        print(f"{k:5s}: {p}  ({p.stat().st_size/1e6:.1f} MB)")
    print(f"total time {time.perf_counter() - t_start:.1f} s")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="FEM cable runs + pair-clamp VC bursts -> {train,val,test}_data_FEM<m>_GJ<gj>_"
                    "cablemix120_hj_nm50_nr5_dt0p02.npz and cablemix120_report_FEM<m>_GJ<gj>.json "
                    "in FML_DATA_DIR (recipe: cablemix120_plan.json next to this script).",
        epilog="Environment: FML_WORK_DIR (or FML_DATA_DIR); CABLE_ROOT (default "
               "$FML_WORK_DIR/fem/cable_runs, with the run folders N50/ and N10/).")
    parser.add_argument("--mesh", type=int, required=True, choices=MESHES,
                        help="FEM mesh index")
    parser.add_argument("--gj", required=True, choices=GJS,
                        help="gap-junction coupling")
    parser.add_argument("--validate-only", action="store_true",
                        help="check every input of the plan and stop; writes nothing")
    parser.add_argument("--overwrite", action="store_true",
                        help="rebuild even if the NPZ and a passing report exist")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        config = Config(args.mesh, args.gj, NUM_MEMORY, DATASET)
    except ValueError as exc:            # e.g. FML_WORK_DIR missing or inside the package
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    key = f"FEM{config.MESH_IDX} {config.GJ_COUPLING} {DATASET}"
    out = {"train": Path(config.TRAIN_FILE), "val": Path(config.VAL_FILE), "test": Path(config.TEST_FILE)}
    report_path = Path(config.REPORT_FILE)

    # ---- skip check: before anything reads the cable runs (CABLE_ROOT is not needed) ----
    if not args.validate_only and not args.overwrite:
        present = [p for p in out.values() if p.exists()]
        if len(present) == len(out) and report_passes(report_path, config):
            print(f"{key}: complete, skipped ({config.DATA_DIR})")
            return 0
        if present:
            print(f"ERROR {key}: output(s) exist without a passing report {report_path.name}:\n  "
                  + "\n  ".join(map(str, present))
                  + "\nRerun with --overwrite to rebuild.", file=sys.stderr)
            return 1

    plan = load_plan(PLAN_FILE)
    try:
        root = Path(cable_root())
    except ValueError as exc:            # CABLE_ROOT unset (no FML_WORK_DIR) or inside the package
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    missing_roots = [r for r in plan_roots(plan) if not (root / r).is_dir()]
    if missing_roots:
        print(f"ERROR {key}: CABLE_ROOT={root} has no {' or '.join(r + '/' for r in missing_roots)} "
              f"(the MATLAB cable step writes <CABLE_ROOT>/N<cells>/FEM<m>/<gj>/<run>.mat)",
              file=sys.stderr)
        return 1
    dt = float(config.dt)
    nm, nr = int(config.NUM_MEMORY), int(config.NUM_RECURRENT)
    train_len = int(config.BURST_LEN)
    gj = str(config.GJ_COUPLING).lower()
    n_val = int(plan["expect"]["val_bursts"])

    print("=" * 72)
    print(f"validating plan inputs  FEM{config.MESH_IDX}/{gj}  root {root}")
    problems = validate_plan(plan, root, config, gj, nm, nr, dt, train_len, n_val)
    if problems:
        print(f"\n{len(problems)} PROBLEM(S):", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    print("all inputs present and consistent")
    if args.validate_only:
        return 0

    build(plan, config, root, out, n_val)
    if build_report(plan, out, config, report_path, PLAN_FILE) != 0:
        # move the failed NPZ off the names config.py loads, so no training run can pick them up
        for p in out.values():
            bad = p.with_name(p.name + ".bad")
            os.replace(p, bad)
            print(f"  moved {p.name} -> {bad.name}", file=sys.stderr)
        print(f"ERROR {key}: the built NPZ do not match the plan (see {report_path})",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
