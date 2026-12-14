"""Analysis of 1-D cable runs: conduction velocity and capture of every beat, the reference traces, comparisons.

One CV definition is used everywhere in the package, the rule of the MATLAB reference code
``Dataset_generation/main_function/run_cv_restitution.m``:

* activation of a cell in a beat = its first upward crossing of 0 mV in that cycle, linearly interpolated between
  two samples;
* CV = (i2 - i1) x 100 um / (activation of cell i2 - activation of cell i1), cells i1 -> i2 (0-based) = n/5 -> 4n/5
  (10 -> 40 for 50 cells, i.e. cells 11 -> 41 of the MATLAB numbering, dx 0.3 cm; 2 -> 8 for 10 cells);
* a beat is captured when every cell i1..i2 crosses 0 mV, reaches dV/dt >= 10 mV/ms and peaks above 0 mV;
* the CV-BCL curves use the CV of the last (fifth) beat; a BCL has a CV when that beat is captured.

``beat_cv`` applies the rule to the 0.02 ms record of a run (``run1d`` stores the result in summary.json), the
other helpers apply it to any record, read the MATLAB reference cable runs (``-v7.3`` files, read with h5py) and
compare a run with them:

    beat_cv, activation, beat_metrics, pattern     the rule above (beat_metrics also gives APD90)
    find_reference, load_mat_trace, load_reference the reference cable runs
                                                   <CABLE_ROOT>/N<n>/FEM<m>/<gj>/BCL<b>_nb<k>.mat
    load_run, compare                              one run folder; RMSE and activation errors against a reference
    load_cv_reference                              the reference CV of every (GJ, mesh, BCL): the shipped table
                                                   reference/cv_bcl_reference.csv or a CV_ROOT folder of the MATLAB
                                                   step cv_reference (<root>/<Strong|Weak>/FEM<m>/cv_BCL<b>.mat)

Nothing here writes a file.
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np

GRID = 0.02                      # ms: the macro step of the runs and the save grid of the reference cable runs
CELL_UM = 100.0                  # cell length


def cv_cells(n_cells: int) -> tuple[int, int]:
    """The two CV cells (0-based) of a cable: (2, 8) for 10 cells, else (n/5, 4n/5) (10 -> 40 for 50 cells)."""
    n = int(n_cells)
    return (2, 8) if n == 10 else (n // 5, 4 * n // 5)


def beat_cv(t, v, bcl, nbeats, i1, i2, cell_um=100.0, thr=0.0, dvdt_min=10.0):
    """CV, capture and activation times of every beat of the record (t, v) (the rule of the module docstring)."""
    dx_cm = (i2 - i1) * cell_um * 1e-4
    cv, cap, acts = [], [], []
    for b in range(nbeats):
        m = (t >= b * bcl) & (t < (b + 1) * bcl)
        tb, vb = t[m], v[m]
        n = v.shape[1]
        act = np.full(n, np.nan)
        if tb.size < 3:
            cv.append(None)
            cap.append(None)
            acts.append([None] * n)
            continue
        for c in range(n):
            up = np.where((vb[:-1, c] < thr) & (vb[1:, c] >= thr))[0]
            if up.size:
                i = up[0]
                act[c] = tb[i] + (thr - vb[i, c]) * (tb[i + 1] - tb[i]) / (vb[i + 1, c] - vb[i, c])
        dvdt = (np.diff(vb, axis=0) / np.diff(tb)[:, None]).max(axis=0)
        sl = slice(i1, i2 + 1)
        ok = bool(np.all(np.isfinite(act[sl])) and np.all(dvdt[sl] >= dvdt_min) and np.all(vb.max(axis=0)[sl] > 0))
        d = act[i2] - act[i1]
        cv.append(float(dx_cm / (d * 1e-3)) if ok and d > 0 else None)
        cap.append(ok)
        acts.append([None if not np.isfinite(x) else float(x) for x in act])
    return cv, cap, acts


def activation(tb, vb, thr=0.0):
    """First upward crossing of ``thr`` of every column of vb (linear interpolation), NaN where there is none."""
    act = np.full(vb.shape[1], np.nan)
    for c in range(vb.shape[1]):
        up = np.nonzero((vb[:-1, c] < thr) & (vb[1:, c] >= thr))[0]
        if up.size:
            i = up[0]
            act[c] = tb[i] + (thr - vb[i, c]) * (tb[i + 1] - tb[i]) / (vb[i + 1, c] - vb[i, c])
    return act


def beat_metrics(t, v, bcl, nbeats, i1, i2, dvdt_min=10.0, cell_um=100.0):
    """Capture, CV and APD90 (mean over cells i1..i2) of every beat of any record: the rule of ``beat_cv``."""
    cap, cv, apd = [], [], []
    for b in range(nbeats):
        m = (t >= b * bcl) & (t < (b + 1) * bcl)
        if m.sum() < 3:
            cap.append(None)
            cv.append(None)
            apd.append(None)
            continue
        tb, vb = t[m], v[m]
        act = activation(tb, vb)
        dvdt = (np.diff(vb, axis=0) / np.diff(tb)[:, None]).max(axis=0)
        sl = slice(i1, i2 + 1)
        ok = bool(np.all(np.isfinite(act[sl])) and np.all(dvdt[sl] >= dvdt_min) and np.all(vb.max(axis=0)[sl] > 0))
        d = act[i2] - act[i1]
        cap.append(ok)
        cv.append(float((i2 - i1) * cell_um * 1e-4 / (d * 1e-3)) if ok and d > 0 else None)
        a = []
        for c in range(i1, i2 + 1):
            if not np.isfinite(act[c]):
                a.append(np.nan)
                continue
            pre = (t >= b * bcl) & (t <= act[c])
            vrest = v[pre, c].min() if pre.any() else v[np.searchsorted(t, act[c]), c]
            k0 = np.searchsorted(t, act[c])
            k1 = np.searchsorted(t, act[c] + 50.0)
            kp = k0 + int(np.argmax(v[k0:max(k1, k0 + 1), c]))
            vp = v[kp, c]
            v90 = vp - 0.9 * (vp - vrest)
            nxt = act[c] + bcl                                     # the next stimulus' activation bounds the search
            seg = np.nonzero((v[kp:-1, c] >= v90) & (v[kp + 1:, c] < v90))[0]
            if not seg.size:
                a.append(np.nan)
                continue
            j = kp + seg[0]
            tr = t[j] + (v90 - v[j, c]) * (t[j + 1] - t[j]) / (v[j + 1, c] - v[j, c])
            a.append(tr - act[c] if tr < nxt else np.nan)
        a = np.array(a)
        apd.append(float(np.nanmean(a)) if np.isfinite(a).any() else None)
    return cap, cv, apd


def pattern(cap, nbeats, bcl, div_ms):
    """Capture string of nbeats beats: 1 captured, 0 blocked, x the beat in which the run diverged, - not simulated."""
    s = []
    for b in range(nbeats):
        if div_ms is not None and b * bcl <= div_ms < (b + 1) * bcl:
            s.append("x")
        elif b >= len(cap) or cap[b] is None or (div_ms is not None and div_ms < b * bcl):
            s.append("-")
        else:
            s.append("1" if cap[b] else "0")
    return "".join(s)


def captured_text(captured) -> str:
    """'10101' from a list of booleans ('-' for a beat without a value)."""
    return "".join("-" if c is None else ("1" if c else "0") for c in (captured or []))


# ------------------------------------------------------------------ reference cable runs (MATLAB, -v7.3)
def find_reference(cable_root, n_cells: int, mesh: int, gj: str, bcl: float):
    """(path, beats) of the reference cable run <cable_root>/N<n>/FEM<m>/<gj>/BCL<b>_nb<k>.mat, None when there is
    no such file or more than one (different beat counts)."""
    if cable_root is None:
        return None
    folder = Path(cable_root) / f"N{int(n_cells)}" / f"FEM{int(mesh)}" / str(gj)
    if not folder.is_dir():
        return None
    hits = []
    for p in folder.glob(f"BCL{float(bcl):g}_nb*.mat"):
        m = re.fullmatch(rf"BCL{float(bcl):g}_nb(\d+)\.mat", p.name)
        if m and p.is_file():
            hits.append((p, int(m.group(1))))
    return hits[0] if len(hits) == 1 else None


def load_mat_trace(path: Path):
    """(dict(t, v, meta, path), None) of a reference cable run, or (None, reason) when it cannot be read."""
    try:
        import h5py
    except ImportError:
        return None, "the Python package h5py is not installed (pip install -r Numerical_simulation/requirements.txt)"
    try:
        with h5py.File(path, "r") as f:
            t = np.asarray(f["t_save" if "t_save" in f else "time"], float).ravel()
            v = np.asarray(f["phi" if "phi" in f else "phi_axial"], float)
            v = v if v.shape[0] == t.size else v.T
            meta = ({k: np.asarray(f["meta"][k]).ravel() for k in f["meta"]
                     if k in ("dt", "dt_factor", "dtS", "n_cells", "nbeats", "BCL", "phi_finite")}
                    if "meta" in f else {})
    except Exception as exc:                                           # truncated, being written, ...
        return None, f"unreadable: {type(exc).__name__}: {exc}"[:200]
    meta = {k: float(x[0]) if x.size else None for k, x in meta.items()}
    return dict(t=t, v=v, meta=meta, path=str(path)), None


def load_reference(path: Path, bcl: float, nb: int, i1: int, i2: int):
    """The first ``nb`` beats of a reference cable run with its capture pattern, CV per beat and the activation
    times of cells i1 and i2: (dict(t, v, path, pattern, cv, act, dt), None) or (None, reason)."""
    r, err = load_mat_trace(path)
    if r is None:
        return None, err
    keep = r["t"] <= nb * bcl + 1e-9
    t, v = r["t"][keep], r["v"][keep]
    if v.ndim != 2 or v.shape[1] <= i2:
        return None, f"{Path(path).name}: {v.shape[1] if v.ndim == 2 else '?'} cells, the CV cells need {i2 + 1}"
    cap, cv, _ = beat_metrics(t, v, float(bcl), nb, i1, i2)
    act = {f"cell{i1 + 1}": [], f"cell{i2 + 1}": []}
    for b in range(nb):
        mk = (t >= b * bcl) & (t < (b + 1) * bcl)
        a = activation(t[mk], v[mk][:, [i1, i2]]) if mk.sum() >= 2 else np.full(2, np.nan)
        act[f"cell{i1 + 1}"].append(None if not np.isfinite(a[0]) else float(a[0]))
        act[f"cell{i2 + 1}"].append(None if not np.isfinite(a[1]) else float(a[1]))
    return dict(t=t, v=v, path=str(path), pattern=pattern(cap, nb, float(bcl), None), cv=cv, act=act,
                dt=r["meta"].get("dt")), None


# ------------------------------------------------------------------ runs
def load_run(d: Path):
    """summary.json + simulation.npz of one run folder (t, v as float64), None when it has no summary."""
    d = Path(d)
    s_path = d / "summary.json"
    if not s_path.is_file():
        return None
    try:
        s = json.loads(s_path.read_text())
    except (OSError, ValueError):
        s = {"status": "unreadable"}
    out = dict(dir=str(d), status=s.get("status"), summary=s, t=None, v=None)
    z_path = d / "simulation.npz"
    if s.get("status") in ("ok", "diverged") and z_path.is_file():
        with np.load(z_path) as z:
            out["t"] = np.asarray(z["time_ms"], float)
            out["v"] = np.asarray(z["voltage_mv"], float)
    return out


def rmse_on(kf, vf, kr, vr, t_ref, every=1):
    """RMSE over all cells on the reference sample indices common to both records (indices = rint(t / 0.02)), keeping
    only indices divisible by ``every``; returns (rmse, max |err|, coverage of the reference window, samples)."""
    common, ia, ib = np.intersect1d(kf, kr, return_indices=True)
    keep = common % every == 0
    ia, ib = ia[keep], ib[keep]
    if not ia.size or vf.shape[1] != vr.shape[1]:
        return None, None, 0.0, 0
    d = vf[ia] - vr[ib]
    fin = np.isfinite(d).all(axis=1)
    if not fin.any():
        return None, None, 0.0, 0
    d = d[fin]
    cov = float(min(1.0, t_ref[ib][fin].max() / t_ref[-1])) if t_ref[-1] > 0 else 0.0
    return float(np.sqrt(np.mean(d ** 2))), float(np.abs(d).max()), cov, int(fin.sum())


def compare(run, ref, bcl, nb, i1=10, i2=40):
    """Metrics of one run against the reference trace over the reference's ``nb`` beats.

    rmse_0p02_mv: V RMSE over all cells on the reference 0.02 ms grid (records saved every 0.02 ms only);
    rmse_0p2_mv: the same on the common 0.2 ms grid (exact samples of both records, no interpolation);
    coverage: fraction of the reference window covered by the run (< 1 when it stopped early);
    fml_pattern: capture per beat from summary.json (the full 0.02 ms record of the run);
    act_err_cell<k>_ms: activation time run - reference at the CV cells, per beat; dcv_pct per beat.
    """
    tr, vr = ref["t"], ref["v"]
    row = dict(status=run["status"] if run else "missing")
    if run is None:
        return row
    s = run["summary"]
    div = s.get("diverged_at_ms")
    row.update(diverged_at_ms=div, run_dir=run["dir"], checkpoint=s.get("checkpoint"),
               checkpoint_sha256=s.get("checkpoint_sha256"))
    cap_s = list(s.get("captured") or [])[:nb]
    row["fml_pattern"] = pattern(cap_s, nb, bcl, div) if run["status"] in ("ok", "diverged") else "-" * nb
    if run["t"] is None:
        return row
    t, v = run["t"], run["v"]
    keep = t <= nb * bcl + 1e-9
    t, v = t[keep], v[keep]
    dt_saved = float(np.median(np.diff(t))) if t.size > 1 else None
    kf = np.rint(t / GRID).astype(np.int64)
    kr = np.rint(tr / GRID).astype(np.int64)
    fine = dt_saved is not None and abs(dt_saved - GRID) < 1e-6
    r02, mx02, cov02, n02 = rmse_on(kf, v, kr, vr, tr, every=1) if fine else (None, None, None, 0)
    r2, mx2, cov2, n2 = rmse_on(kf, v, kr, vr, tr, every=10)
    row.update(saved_grid_ms=dt_saved, rmse_0p02_mv=r02, max_abs_err_0p02_mv=mx02, rmse_0p2_mv=r2,
               max_abs_err_0p2_mv=mx2, coverage=cov02 if fine else cov2, n_samples_0p02=n02, n_samples_0p2=n2)
    acts = s.get("act_time_ms") or []
    for c in (i1, i2):
        lab = f"cell{c + 1}"
        fa = [None if b >= len(acts) or acts[b] is None or acts[b][c] is None else float(acts[b][c])
              for b in range(nb)]
        ra = ref["act"].get(lab, [None] * nb)
        row[f"act_fml_{lab}_ms"] = fa
        row[f"act_err_{lab}_ms"] = [None if (x is None or y is None) else x - y for x, y in zip(fa, ra)]
    errs = [abs(e) for c in (i1, i2) for e in row[f"act_err_cell{c + 1}_ms"] if e is not None]
    row["mean_abs_act_err_ms"] = float(np.mean(errs)) if errs else None
    row["max_abs_act_err_ms"] = float(np.max(errs)) if errs else None
    cvf = list(s.get("cv_cm_s") or [])[:nb] + [None] * max(0, nb - len(s.get("cv_cm_s") or []))
    row["cv_fml_cm_s"] = cvf
    row["dcv_pct"] = [None if (a is None or b is None) else (a / b - 1) * 100 for a, b in zip(cvf, ref["cv"])]
    row["pattern_match"] = row["fml_pattern"] == ref["pattern"]
    return row


# ------------------------------------------------------------------ reference CV (CV-BCL)
def _floats(text: str) -> list:
    """'a;b;nan' -> [a, b, None]."""
    out = []
    for item in str(text).split(";"):
        item = item.strip()
        x = float(item) if item else math.nan
        out.append(None if not math.isfinite(x) else x)
    return out


def _optional_float(text: str):
    text = str(text).strip()
    return None if not text else float(text)


def load_cv_reference(source):
    """Reference CV per (gj, mesh, BCL) from the shipped table or a CV_ROOT folder of the MATLAB step cv_reference.

    Returns ``(table, notes)``; ``table[(gj, mesh, float(bcl))]`` = dict(cv_thr=[CV per beat (MATLAB cv_thr_all),
    None where not captured], captured=[bool per beat], cv_beat5=CV of the last beat when it is captured else None,
    file=<source>,
    published=None or, from the shipped table, the published closed-loop result of that key (dict(seeds, captured,
    cv, cv_beat5))).  A folder is read as <root>/<Strong|Weak>/FEM<m>/cv_BCL<b>.mat (variables cv_thr_all,
    captured; h5py).  Unreadable entries are skipped and named in ``notes``.
    """
    source = Path(source)
    table, notes = {}, []
    if source.is_file():
        with source.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    key = (row["gj"], int(row["mesh_idx"]), float(row["bcl_ms"]))
                    cap = [c == "1" for c in row["ref_captured"].strip()]
                    published = None
                    if row.get("fml_seeds", "").strip():
                        published = dict(seeds=[int(s) for s in row["fml_seeds"].split("-")],
                                         captured=[c == "1" for c in row["fml_captured"].strip()],
                                         cv=_floats(row["fml_cv_cm_s"]),
                                         cv_beat5=_optional_float(row["fml_cv_beat5_cm_s"]))
                    table[key] = dict(cv_thr=_floats(row["ref_cv_thr_cm_s"]), captured=cap,
                                      cv_beat5=_optional_float(row["ref_cv_beat5_cm_s"]),
                                      file=str(source), published=published)
                except (KeyError, ValueError) as exc:
                    notes.append(f"{source.name}: row {row} skipped ({type(exc).__name__}: {exc})")
        return table, notes
    if not source.is_dir():
        notes.append(f"CV reference {source} not found")
        return table, notes
    try:
        import h5py
    except ImportError:
        notes.append("the Python package h5py is not installed: the CV_ROOT folder cannot be read")
        return table, notes
    for folder, gj in (("Strong", "strong"), ("Weak", "weak")):
        for p in sorted((source / folder).glob("FEM*/cv_BCL*.mat")):
            m_mesh = re.fullmatch(r"FEM(\d+)", p.parent.name)
            m_bcl = re.fullmatch(r"cv_BCL([0-9.]+)\.mat", p.name)
            if not (m_mesh and m_bcl):
                continue
            try:
                with h5py.File(p, "r") as f:
                    cv = np.atleast_1d(np.asarray(f["cv_thr_all"], float).ravel())
                    cap = np.atleast_1d(np.asarray(f["captured"]).ravel()).astype(bool)
            except Exception as exc:                                   # e.g. MATLAB still writing it
                notes.append(f"{p}: unreadable ({type(exc).__name__})")
                continue
            last = bool(cap[-1]) if cap.size else False
            table[(gj, int(m_mesh.group(1)), float(m_bcl.group(1)))] = dict(
                cv_thr=[None if not np.isfinite(x) else float(x) for x in cv], captured=[bool(c) for c in cap],
                cv_beat5=float(cv[-1]) if cv.size and np.isfinite(cv[-1]) and last else None, file=str(p),
                published=None)
    if not table:
        notes.append(f"no cv_BCL<b>.mat file under {source}/<Strong|Weak>/FEM<m>/")
    return table, notes
