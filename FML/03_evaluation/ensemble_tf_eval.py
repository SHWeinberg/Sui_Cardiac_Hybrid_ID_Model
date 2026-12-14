#!/usr/bin/env python3
"""Teacher-forced (TF) test of the FML junction maps: K-seed ensembles and single seeds.

What is evaluated
-----------------
The network alone, without the cable solver.  The true Ctrl of a FEM run (phi_L, phi_R and, for the _hj data
sets, 100 h*j_L, 100 h*j_R) drives the junction map, which predicts the QoI Icleft (left and right side of the
junction) autoregressively; the prediction is compared with the true Icleft.  A key is one mesh x GJ coupling.
Its rollouts are those of the test NPZ of the data set (config.Config(...).TEST_FILE); for the 120k recipe these
are 36 rollouts of 600 ms (10- and 50-cell cables, BCL 300 and 200 ms, several junctions).  The members are the
best_val checkpoints of the selected seeds (config.Config(...).checkpoint_path('best_val', seed)), read from
FML_MODEL_DIR or, with --shipped-models, from the package's read-only models/ folder (the published maps,
config.shipped_model_dir).

Rollout convention (M = --memlen)
  history   true QoI samples 0..M (M+1 samples) and true Ctrl samples 0..M+1 (M+2 samples);
  step t    input = (QoI window [t, t+M+1), Ctrl window [t, t+M+2)) -> QoI sample M+1+t.  The prediction joins the
            QoI history; Ctrl always comes from the data (teacher forcing).  Every step of the test set is rolled
            out (n_rec = 30000 steps of 0.02 ms for the 120k recipe).
  rel-L2    ||pred - ref||_F / ||ref||_F over both sides and all predicted steps;
  RMSE      sqrt(MSE) in uA (the NPZ holds the raw FEM Icleft: qoi_scale_factor 1, no normalisation);
  per side  rel-L2 and max |err| of the left (q1) and right (q2) side.
Summary statistics use the rollouts with a finite prediction and rel-L2; non-finite rollouts are counted.

Ensemble = Churchill, Manns, Chen & Xiu, J. Comput. Phys. 474 (2023) 111842, Eq. 3.13: at every step all K
members receive the same shared history, their K outputs are averaged and the average is appended to the shared
history (one trajectory per rollout, not the mean of K independent rollouts).  Ensemble spread = std of the K
member outputs at every step of the ensemble rollout (ddof = 1).  The same loop also rolls every member out alone
on its own history (single-seed baselines), so ensemble and seeds are scored on identical data.  The rollouts are
batched; CPU, float64, eval mode.

Outputs, in --out-dir (default <FML_EVAL_DIR>/tf/<dataset>_nm<memlen>; with --shipped-models
<FML_EVAL_DIR>/tf_shipped/<dataset>_nm<memlen>, so the results of the shipped and of retrained maps never mix).
<stem> = config.ensemble_stem: ens_FEM<m>_<gj>, followed by _seeds<k1>-<k2>-... when the seed list is not
1,2,3,4,5 (e.g. ens_FEM10_strong_seeds1), so other ensembles never overwrite the 5-seed results.
  <stem>.json          provenance (sha256 / mtime / final flag of every member checkpoint, test NPZ), per-rollout
                       metrics of the ensemble and of every seed, spread, per-key summary, timing.  Written last
                       (atomically), so its presence means the key is finished.
  <stem>.csv           one row per rollout: rel-L2 and RMSE (uA) of the ensemble and of each seed, per-side
                       ensemble rel-L2, ensemble max |err|, spread RMS / max.
  <stem>.png           per-rollout rel-L2 (ensemble vs seeds) and a few rollouts: true Icleft vs ensemble (both
                       sides) and |error| vs spread.  Headed by the junction geometry (dp / dip in nm) and the GJ
                       label; the figure text never names FEM (checked before saving).
  arrays/<stem>_arrays.npz   ensemble prediction (float64) + spread (float32) [+ seed predictions, float32, with
                       --save-arrays all]; t_ms, source names, seeds.  The reference is the test NPZ.  t_ms counts
                       from the first sample of the test rollout (see the comment at t_ms for memlen < 50).
  summary_tf<sfx>.csv / .md / .png   all keys of this data set and memory length: mean / median / max rel-L2 of
                       the ensemble and of each seed (<sfx> = the seed suffix of the stem).
  logs/<stem>.log      per-key log of a child process of the parallel driver.

Resumability: a key is skipped when its JSON belongs to the same data set and memory length, is complete, lists
the same seeds, and the sha256 of every member checkpoint in the model folder read (FML_MODEL_DIR, or models/ with
--shipped-models) still equals the recorded one; otherwise the key is stale and recomputed.  --overwrite
recomputes every key.  Finality: a member is final when its <name>_complete.json lists the same best_val sha256;
with --require-final a key with a non-final member is neither evaluated nor counted as done.  --status prints the
state of every selected key and exits 0 iff all of them are done.

Parallel driver: with --jobs J > 1 and several keys, the CPU affinity of this process is split into J disjoint
blocks of --threads cores (wrapping if there are too few), and every key runs in a child process (this script,
with an explicit argument list) pinned to one block; the summary is rebuilt once at the end, and the exit status
is 0 iff every key finished.  With one key or --jobs 1 the keys run in this process.

Reproducibility: one thread per key (--threads 1, the default) and the batched [2N]-row layout (ensemble rows
first, also for K = 1) give the published TF numbers bit for bit from the maps that made them, with torch 2.8.0 on
the same CPU type.  For FEM16 strong and FEM31 strong the published TF numbers came from another set of five maps,
which is not shipped in full, so --shipped-models gives other numbers for these two keys (models/README.md).
Other thread counts or batch sizes agree to round-off only (rel-L2 about 1e-14).  Runtime: about 70 s per key on
one core.

Usage (FML_WORK_DIR set; run_evaluation.sh is the example script)
  python ensemble_tf_eval.py --mesh 10 --gj strong
  python ensemble_tf_eval.py --jobs 12 --require-final                    # all 12 keys, one core each
  python ensemble_tf_eval.py --status --require-final                     # exit 0 iff all 12 keys are done
  python ensemble_tf_eval.py --mesh 1 --dataset cablemix120 --memlen 0 --jobs 2   # voltage-only maps, no memory
  python ensemble_tf_eval.py --mesh 16 --gj strong --seeds 1,2,3          # another ensemble, its own stem
  python ensemble_tf_eval.py --mesh 10 --gj strong --shipped-models       # the published maps in models/
  python ensemble_tf_eval.py --summary-only
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import io
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

# The package holds code only: never write bytecode caches into it, however this script is started (python -I
# ignores PYTHONDONTWRITEBYTECODE).  The children of the parallel driver run this file and set the same flag.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# DEFAULT_SEEDS, GJ_LABEL, GEOMETRY_NM (the junction geometry that labels the figures), seeds_suffix and
# ensemble_stem are shared with the numerical simulations, so they live in config.py.
from config import (DEFAULT_DATASET, DEFAULT_MEMLEN, DEFAULT_SEEDS, GEOMETRY_NM, GJ_LABEL, GJS,  # noqa: E402
                    MESHES, TRAIN_DATASETS, Config, ensemble_stem, outside_package, seed_tag, seeds_suffix)

SCRIPT = Path(__file__).resolve()
# Data sets with trained maps and a test set: the 120k recipe (Ctrl = V + h*j) and its voltage-only slice.
EVAL_DATASETS = TRAIN_DATASETS
KIND = "best_val"                                         # the members are the best-validation checkpoints
SCHEMA = 1
C_REF, C_FML, C_SEED, C_INK, C_MUTED, C_GRID = "#2a78d6", "#eb6834", "#8c8c8c", "#0b0b0b", "#5f5f5f", "#dddcd6"
_SRC_RE = re.compile(r"N(?P<cells>\d+)/[^/]+/[^/]+/BCL(?P<bcl>\d+)_nb(?P<nb>\d+)\.mat:j(?P<j>\d+)@(?P<t0>[0-9.]+)ms")

# imported lazily (after the thread environment is set): numpy, torch and the FNN of model.py
np = torch = FNN = None


# =====================================================================================================================
# small helpers (no torch)
# =====================================================================================================================

def now_iso():
    return _dt.datetime.now().isoformat(timespec="seconds")


def iso(ts):
    return _dt.datetime.fromtimestamp(ts).isoformat(timespec="seconds")


def parse_cpus(spec):
    cores = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cores.update(range(int(lo), int(hi) + 1))
        else:
            cores.add(int(part))
    if not cores:
        raise ValueError(f"empty --cpus {spec!r}")
    return sorted(cores)


def cpus_str(cores):
    return ",".join(str(c) for c in cores)


def cpus_brief(cores):
    """Compact text of a core list for log lines, e.g. '0-11,16'."""
    cores, parts, i = sorted(cores), [], 0
    while i < len(cores):
        j = i
        while j + 1 < len(cores) and cores[j + 1] == cores[j] + 1:
            j += 1
        parts.append(str(cores[i]) if i == j else f"{cores[i]}-{cores[j]}")
        i = j + 1
    return ",".join(parts)


def parse_seeds(text):
    """Seed list from e.g. '1,2,3,4,5' (commas and/or blanks): distinct integers >= 1, in the given order."""
    parts = [s for s in re.split(r"[\s,]+", str(text).strip()) if s]
    try:
        seeds = [int(s) for s in parts]
    except ValueError:
        seeds = []
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 1 for s in seeds):
        raise ValueError(f"--seeds must be distinct integers >= 1 such as 1,2,3,4,5, got {text!r}")
    return seeds


def key_name(mesh, gj):
    return f"FEM{mesh}_{gj}"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def member_is_final(cfg, seed, sha):
    """(final, completed_at): final iff the member's <name>_complete.json lists this sha256 for best_val."""
    comp = Path(cfg.manifest_path(seed))
    if not comp.exists():
        return False, None
    try:
        info = json.loads(comp.read_text())
    except (OSError, ValueError):
        return False, None
    return info.get("checkpoints", {}).get(KIND, {}).get("sha256") == sha, info.get("completed_at")


def read_member(cfg, seed):
    """Bytes + provenance of one member checkpoint.  The bytes are hashed and later deserialised from the same
    buffer, so the recorded sha256 is exactly the weights used (training replaces the file atomically)."""
    path = cfg.checkpoint_path(KIND, seed)
    with open(path, "rb") as fh:
        st = os.fstat(fh.fileno())
        blob = fh.read()
    sha = hashlib.sha256(blob).hexdigest()
    final, completed_at = member_is_final(cfg, seed, sha)
    return blob, dict(seed=seed, tag=seed_tag(seed), path=str(path), sha256=sha, size_bytes=int(st.st_size),
                      mtime=iso(st.st_mtime), final=bool(final), training_completed_at=completed_at)


def geometry(mesh):
    """(dp, dip) in nm of the junction of this mesh (GEOMETRY_NM)."""
    return GEOMETRY_NM[mesh]


def parse_source(src):
    m = _SRC_RE.search(str(src))
    if not m:
        return dict(cells=None, bcl_ms=None, n_beats=None, junction=None, t0_ms=None)
    return dict(cells=int(m["cells"]), bcl_ms=int(m["bcl"]), n_beats=int(m["nb"]), junction=int(m["j"]),
                t0_ms=float(m["t0"]))


def ctrl_channels(cfg, units=False):
    """The Ctrl channels of the data set of `cfg`, as text for the JSON and the summary."""
    text = "phi_L, phi_R (mV)" if units else "phi_L, phi_R"
    return text + (", 100 h*j_L, 100 h*j_R" if cfg.CTRL_GATES else "")


def json_safe(obj):
    """NaN/inf -> None so the file is strict JSON."""
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_atomic_text(path, text):
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_json(path, obj):
    write_atomic_text(path, json.dumps(json_safe(obj), indent=1, allow_nan=False) + "\n")


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames or list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: ("nan" if isinstance(v, float) and not math.isfinite(v) else v) for k, v in r.items()})
    os.replace(tmp, path)


def key_state(cfg, seeds, out_dir, require_final=False):
    """('done' | 'missing' | 'corrupt' | 'old_schema' | 'partial' | 'stale' | 'not_final', json or None).

    A result of another data set or memory length, of another seed list, or whose member checkpoints in the
    model folder read now (cfg.MODEL_DIR: FML_MODEL_DIR, or models/ for the shipped maps) differ from the
    recorded sha256 values is 'stale'."""
    jp = Path(out_dir) / f"{ensemble_stem(cfg.MESH_IDX, cfg.GJ_COUPLING, seeds)}.json"
    if not jp.exists():
        return "missing", None
    try:
        d = json.loads(jp.read_text())
    except (OSError, ValueError):
        return "corrupt", None
    if d.get("schema") != SCHEMA:
        return "old_schema", d
    if not d.get("complete"):
        return "partial", d
    if d.get("dataset") != cfg.DATASET or d.get("num_memory") != cfg.NUM_MEMORY:
        return "stale", d
    members = d.get("ensemble", {}).get("members", [])
    if [m.get("seed") for m in members] != list(seeds):
        return "stale", d
    for m in members:
        p = Path(cfg.checkpoint_path(KIND, m["seed"]))
        if not p.exists() or sha256_file(p) != m.get("sha256"):
            return "stale", d
    if require_final and not all(member_is_final(cfg, m["seed"], m["sha256"])[0] for m in members):
        return "not_final", d
    return "done", d


# =====================================================================================================================
# torch side
# =====================================================================================================================

def lazy_imports(threads):
    """numpy, torch and the FNN of model.py, imported once the OMP/MKL thread variables are set.  Importing
    model.py sets float64 as the torch default dtype."""
    global np, torch, FNN
    if FNN is not None:
        return
    import numpy as _np
    import torch as _torch
    _torch.set_num_threads(int(threads))
    try:
        _torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    from model import FNN as _FNN
    np, torch, FNN = _np, _torch, _FNN


def build_member(cfg, blob):
    state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    not64 = {k: str(v.dtype) for k, v in state.items() if v.dtype != torch.float64}
    if not64:
        raise ValueError(f"checkpoint tensors are not float64: {not64}")
    model = FNN(cfg)
    model.load_state_dict(state)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# Test-set loader and per-rollout metrics: they define the history / prediction split and the metrics of the
# published results.
def load_test_data(config):
    """Load config.TEST_FILE.

    Returns a dict: qoi_hist [N, Q, M+1], ctrl_hist [N, C, M+2], future_tgt (the future QoI stacked over the future
    Ctrl, [N, Q+C, n_rec]), n_rec and source_names (one per rollout; empty when the NPZ has none).
    """
    data = np.load(config.TEST_FILE)
    required = {"qoi", "ctrl", "dt_ms"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(
            f"Unsupported test NPZ; missing {sorted(missing)}. Regenerate it "
            "with the current generator."
        )
    data_dt = float(np.asarray(data["dt_ms"]).item())
    if not np.isclose(data_dt, config.dt, rtol=0.0, atol=1e-12):
        raise ValueError(f"Test NPZ dt={data_dt} does not match config dt={config.dt}")
    qoi_all = torch.tensor(data['qoi'], dtype=torch.float64)

    total_len = qoi_all.shape[2]
    n_rec = total_len - config.NUM_MEMORY - 1
    print(f"Test data: {qoi_all.shape[0]} samples, {total_len} steps, n_rec={n_rec}")

    qoi_hist = qoi_all[:, :, :config.NUM_MEMORY + 1]
    future_qoi = qoi_all[:, :, config.NUM_MEMORY + 1:]

    result = {
        'qoi_hist': qoi_hist,
        'ctrl_hist': None,
        'future_tgt': future_qoi,
        'n_rec': n_rec,
        # Provenance of every rollout (generate_cablemix_data.py writes
        # "<run>:j<junction>@<t0>ms"); empty when the NPZ has none.
        'source_names': ([str(s) for s in data['source_names']]
                         if 'source_names' in data.files
                         and len(data['source_names']) == qoi_all.shape[0] else []),
    }

    num_ctrl = getattr(config, 'NUM_CTRL', 0)
    if num_ctrl > 0 and 'ctrl' in data:
        ctrl_all = torch.tensor(data['ctrl'], dtype=torch.float64)
        if ctrl_all.shape[1] != num_ctrl:
            raise ValueError(
                f"Test NPZ has {ctrl_all.shape[1]} Ctrl channels; "
                f"config expects {num_ctrl}"
            )
        if (ctrl_all.shape[0] != qoi_all.shape[0]
                or ctrl_all.shape[2] != total_len + 1):
            raise ValueError(
                f"Ctrl must be one sample longer than QoI; got "
                f"qoi={tuple(qoi_all.shape)}, ctrl={tuple(ctrl_all.shape)}"
            )
        result['ctrl_hist'] = ctrl_all[:, :, :config.NUM_MEMORY + 2]
        future_ctrl = ctrl_all[:, :, config.NUM_MEMORY + 2:]
        result['future_tgt'] = torch.cat([future_qoi, future_ctrl], dim=1)

    return result


def evaluate_prediction(pred, reference):
    """MSE, MAE and rel-L2 (Frobenius norms) of pred against reference."""
    mse = np.mean((pred - reference) ** 2)
    mae = np.mean(np.abs(pred - reference))
    norm_ref = np.linalg.norm(reference)
    rel_l2 = np.linalg.norm(pred - reference) / norm_ref if norm_ref > 0 else float('inf')
    return {'MSE': mse, 'MAE': mae, 'Relative_L2': rel_l2}


def rollout_tf(models, qoi_hist, ctrl_full, n_rec, log=None, every=5000):
    """Teacher-forced rollouts, batched over the N rollouts.

    qoi_hist  [N, Q, M+1] true QoI history;  ctrl_full [N, C, M+2+n_rec] true Ctrl (history + teacher forcing).
    Ensemble (Eq. 3.13): at step t every member gets the shared history buf[0], the K outputs are averaged into
    buf[0].  Member k is also rolled out alone in buf[k+1].  Both halves go through the member in one [2N] batch.
    Returns ens [N, Q, n_rec], seeds [K, N, Q, n_rec], spread [N, Q, n_rec] (std over members, ddof 1; None if K=1).
    """
    K = len(models)
    N, Q, L = qoi_hist.shape
    buf = qoi_hist.new_empty((K + 1, N, Q, L + n_rec))
    buf[:, :, :, :L] = qoi_hist
    spread = qoi_hist.new_empty((N, Q, n_rec)) if K > 1 else None
    t0 = time.perf_counter()
    with torch.no_grad():
        for t in range(n_rec):
            cwin = ctrl_full[:, :, t:t + L + 1]                    # Ctrl window [t, t+M+2) of step t
            cin = torch.cat((cwin, cwin), 0)
            shared = buf[0, :, :, t:t + L]
            outs = []
            for k, model in enumerate(models):
                y = model(torch.cat((shared, buf[k + 1, :, :, t:t + L]), 0), cin)[:, :, 0]   # [2N, Q]
                outs.append(y[:N])
                buf[k + 1, :, :, L + t] = y[N:]
            stack = torch.stack(outs)                              # [K, N, Q]
            buf[0, :, :, L + t] = stack.mean(0)
            if spread is not None:
                spread[:, :, t] = stack.std(0)
            if log is not None and (t + 1) % every == 0:
                el = time.perf_counter() - t0
                log(f"step {t + 1}/{n_rec}  {el:.1f} s  ({el / (t + 1) * 1e6:.0f} us/step)")
    return buf[0, :, :, L:], buf[1:, :, :, L:], spread


def as_evaluate_layout(pred_qn):
    """pred [Q, n] as the transpose of a C-ordered (n, Q) array, the memory layout in which the published metrics
    were computed, so every numpy reduction sums in the same order."""
    return np.ascontiguousarray(np.asarray(pred_qn).T).T


def rollout_metrics(pred, ref):
    """Per-rollout metrics: evaluate_prediction, per-side rel-L2 and max |err| (left = q1, right = q2), RMSE."""
    m = evaluate_prediction(pred, ref)
    err = pred - ref
    finite = bool(np.isfinite(pred).all())
    row = {"relL2": float(m["Relative_L2"]), "rmse_uA": float(np.sqrt(m["MSE"])), "mse_uA2": float(m["MSE"]),
           "mae_uA": float(m["MAE"]), "max_abs_err_uA": float(np.max(np.abs(err))), "finite": finite}
    for q, side in enumerate(("left", "right")):
        nref = np.linalg.norm(ref[q])
        row[f"relL2_{side}"] = float(np.linalg.norm(err[q]) / nref) if nref > 0 else float("inf")
        row[f"max_abs_err_{side}_uA"] = float(np.max(np.abs(err[q])))
    return row


def stats(rows, label):
    """Summary over rollouts: finite predictions with a finite rel-L2 only; non-finite rollouts are counted."""
    ok = [r[label] for r in rows if r[label]["finite"] and math.isfinite(r[label]["relL2"])]
    rel = np.array([r["relL2"] for r in ok])
    rmse = np.array([r["rmse_uA"] for r in ok])
    f = (lambda fn, a: float(fn(a)) if a.size else None)  # noqa: E731
    return {"relL2_mean": f(np.mean, rel), "relL2_median": f(np.median, rel), "relL2_max": f(np.max, rel),
            "relL2_min": f(np.min, rel), "rmse_mean_uA": f(np.mean, rmse), "n_finite": len(ok),
            "n_nonfinite": len(rows) - len(ok)}


# =====================================================================================================================
# plots (PNG only; the figure text names the junction geometry, never FEM)
# =====================================================================================================================

def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": C_MUTED, "axes.labelcolor": C_INK,
                         "xtick.color": C_MUTED, "ytick.color": C_MUTED, "axes.titlesize": 9.5,
                         "legend.frameon": False})
    return plt


def _assert_no_fem(fig):
    from matplotlib.text import Text
    bad = [t.get_text() for t in fig.findobj(Text) if "FEM" in t.get_text()]
    if bad:
        raise RuntimeError(f"figure text names FEM: {bad}")


def _savefig(fig, path):
    _assert_no_fem(fig)
    path = Path(path)
    tmp = path.with_name(path.stem + f".tmp{os.getpid()}.png")
    fig.savefig(tmp, facecolor="white")
    os.replace(tmp, path)


def pick_rollouts(rows, n_max=4):
    """Mid-cable 50-cell junction at BCL 200 and 300, then the median and the largest ensemble error."""
    rel = np.array([r["ens"]["relL2"] if r["ens"]["finite"] and math.isfinite(r["ens"]["relL2"]) else np.inf
                    for r in rows])
    picks = []

    def add(i, why):
        if i is not None and i not in [p for p, _ in picks] and len(picks) < n_max:
            picks.append((i, why))

    for bcl in (200, 300):
        hit = [i for i, r in enumerate(rows) if r["cells"] == 50 and r["bcl_ms"] == bcl and r["junction"] == 24]
        add(hit[0] if hit else None, "mid-cable junction")
    fin = sorted((i for i in range(len(rows)) if np.isfinite(rel[i])), key=lambda i: rel[i])
    if fin:
        add(fin[len(fin) // 2], "median ensemble error")
    add(int(np.argmax(rel)), "largest ensemble error")
    for i in np.argsort(-rel):
        add(int(i), "next-largest ensemble error")
    return picks


def _desc(r):
    if r["cells"] is None:
        return f"rollout {r['rollout']}"
    return f"{r['cells']} cells, BCL {r['bcl_ms']} ms, junction {r['junction']}"


def plot_key(path, res, rows, t_ms, refs, ens, spread, seed_labels):
    plt = _style()
    from matplotlib.lines import Line2D
    picks = pick_rollouts(rows)
    nrow = len(picks)
    H = 3.3 + 2.2 * nrow                                          # figure height (in)
    fig = plt.figure(figsize=(13.0, H), dpi=150)
    gs = fig.add_gridspec(nrow + 1, 3, height_ratios=[1.25] + [1.0] * nrow, width_ratios=[1, 1, 0.85],
                          left=0.07, right=0.985, top=1 - 1.05 / H, bottom=0.55 / H, hspace=0.66, wspace=0.26)
    # ---- per-rollout rel-L2: ensemble vs seeds ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, :])
    x = np.arange(1, len(rows) + 1)
    K = len(seed_labels)
    offs = np.linspace(-0.27, 0.27, K) if K > 1 else np.zeros(1)
    for k, lab in enumerate(seed_labels):
        y = [r[lab]["relL2"] for r in rows]
        ax.plot(x + offs[k], y, "o", ms=4.2, mfc="white", mec=C_SEED, mew=1.0, ls="none", zorder=2)
    ax.plot(x, [r["ens"]["relL2"] for r in rows], "D", ms=5.2, color=C_FML, mec="white", mew=0.8, ls="none", zorder=3)
    ax.set_yscale("log")
    ax.set_xlim(0.3, len(rows) + 0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([str(r["junction"]) if r["junction"] is not None else str(r["rollout"]) for r in rows],
                       fontsize=7.5)
    ax.set_xlabel("junction (0-based) of each test rollout")
    ax.set_ylabel("rel. L2 error")
    ax.grid(axis="y", color=C_GRID, lw=0.6, which="both")
    groups, start = [], 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or (rows[i]["cells"], rows[i]["bcl_ms"]) != (rows[start]["cells"], rows[start]["bcl_ms"]):
            groups.append((start, i - 1))
            start = i
    for g0, g1 in groups:
        if g0 > 0:
            ax.axvline(g0 + 0.5, color=C_GRID, lw=1.0, zorder=1)
        r = rows[g0]
        lab = f"{r['cells']} cells, BCL {r['bcl_ms']} ms" if r["cells"] is not None else ""
        ax.text((g0 + g1) / 2 + 1, 1.02, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=8.5, color=C_INK)
    seeds_txt = ", ".join(s[1:] for s in seed_labels)
    handles = [Line2D([], [], marker="D", color=C_FML, mec="white", ls="none", ms=6),
               Line2D([], [], marker="o", mfc="white", mec=C_SEED, ls="none", ms=5),
               Line2D([], [], color=C_REF, lw=1.6),
               Line2D([], [], color=C_FML, lw=1.4, ls="--", dashes=(4, 2)),
               Line2D([], [], color=C_FML, lw=1.0),
               Line2D([], [], color=C_INK, lw=0.9, alpha=0.75)]
    names = [(f"FML surrogate ({K}-seed ensemble)" if K > 1 else f"seed {seeds_txt} (K = 1)") + ": rel. L2",
             "FML surrogate (single seeds): rel. L2", "Reference", "FML surrogate (teacher forced)",
             "|FML surrogate - Reference|", "ensemble spread (std)"]
    if spread is None:
        handles, names = handles[:-1], names[:-1]
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.07, 1 - 0.40 / H), ncol=(len(names) + 1) // 2,
               fontsize=8.3, handletextpad=0.4, columnspacing=1.3, handlelength=2.2)
    # ---- selected rollouts ---------------------------------------------------------------------------------------
    for row_i, (i, why) in enumerate(picks, start=1):
        r = rows[i]
        for q, side in enumerate(("left side", "right side")):
            a = fig.add_subplot(gs[row_i, q])
            a.plot(t_ms, refs[i][q] * 1e3, "-", color=C_REF, lw=1.3, label="Reference")
            a.plot(t_ms, ens[i][q] * 1e3, "--", color=C_FML, lw=1.2, dashes=(4, 2), label="FML surrogate (teacher forced)")
            a.set_xlim(0, t_ms[-1])
            a.grid(color=C_GRID, lw=0.5)
            a.set_ylabel(f"I_cleft, {side} (nA)")
            if row_i == nrow:
                a.set_xlabel("t (ms)")
            if q == 0:
                a.set_title(f"{_desc(r)}   ({why})", loc="left", fontsize=9.5, fontweight="bold", color=C_INK)
        a = fig.add_subplot(gs[row_i, 2])
        err = np.sqrt(np.mean((ens[i] - refs[i]) ** 2, axis=0)) * 1e3
        a.semilogy(t_ms, np.maximum(err, 1e-9), "-", color=C_FML, lw=0.8, label="|FML surrogate - Reference|")
        if spread is not None:
            sp = np.sqrt(np.mean(spread[i] ** 2, axis=0)) * 1e3
            a.semilogy(t_ms, np.maximum(sp, 1e-9), "-", color=C_INK, lw=0.7, alpha=0.75, label="ensemble spread (std)")
        a.set_xlim(0, t_ms[-1])
        a.grid(color=C_GRID, lw=0.5, which="major")
        a.set_ylabel("RMS over sides (nA)")
        if row_i == nrow:
            a.set_xlabel("t (ms)")
        seeds_rel = [r[lab]["relL2"] for lab in seed_labels]
        fin = [v for v in seeds_rel if math.isfinite(v)]
        rng = f"{min(fin):.2e} to {max(fin):.2e}" if fin else "n/a"
        a.set_title(f"rel. L2  ensemble {r['ens']['relL2']:.2e}\nseeds {rng}", loc="left", fontsize=8.3,
                    color=C_INK, linespacing=1.15)
    fig.suptitle(f"Teacher-forced I_cleft, true Ctrl input, {res['n_rec'] * res['dt_ms']:g} ms rollouts  |  "
                 f"dp = {res['dp_nm']:g} nm, "
                 f"dip = {res['dip_nm']:g} nm, {res['gj_label']}", x=0.07, y=1 - 0.12 / H, ha="left", va="top",
                 fontsize=12, fontweight="bold", color=C_INK)
    _savefig(fig, path)
    plt.close(fig)


def plot_summary(path, entries, seed_labels):
    plt = _style()
    from matplotlib.lines import Line2D
    n = len(entries)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 1.2 + 0.36 * n), dpi=150, sharey=True)
    fig.subplots_adjust(left=0.215, right=0.985, top=1 - 0.75 / (1.2 + 0.36 * n), bottom=0.55 / (1.2 + 0.36 * n),
                        wspace=0.08)
    y = np.arange(n)[::-1]
    offs = np.linspace(-0.22, 0.22, len(seed_labels)) if len(seed_labels) > 1 else np.zeros(1)
    for ax, stat, title in ((axes[0], "relL2_mean", "mean over test rollouts"),
                            (axes[1], "relL2_max", "max over test rollouts")):
        for yi, e in zip(y, entries):
            for k, lab in enumerate(seed_labels):
                v = e["summary"].get(lab, {}).get(stat)
                if v is not None:
                    ax.plot(v, yi + offs[k], "o", ms=4.5, mfc="white", mec=C_SEED, mew=1.0)
            v = e["summary"]["ens"].get(stat)
            if v is not None:
                ax.plot(v, yi, "D", ms=6, color=C_FML, mec="white", mew=0.8, zorder=3)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=10, color=C_INK)
        ax.set_xlabel("rel. L2 error of I_cleft (teacher forced)")
        ax.grid(axis="x", color=C_GRID, lw=0.6, which="both")
        ax.set_yticks(y)
        ax.set_yticklabels([f"dp {e['dp_nm']:g} / dip {e['dip_nm']:g} nm, {e['gj_label']}" for e in entries],
                           fontsize=8.5)
    for yi, e in zip(y, entries):                     # band every other geometry (its Strong + Reduced rows)
        if e["mesh_idx"] in MESHES and MESHES.index(e["mesh_idx"]) % 2 == 1:
            for ax in axes:
                ax.axhspan(yi - 0.5, yi + 0.5, color="#f4f4f1", zorder=0, lw=0)
    fig.legend([Line2D([], [], marker="D", color=C_FML, mec="white", ls="none", ms=6),
                Line2D([], [], marker="o", mfc="white", mec=C_SEED, ls="none", ms=5)],
               [f"FML surrogate ({len(seed_labels)}-seed ensemble)", "FML surrogate (single seeds)"],
               loc="upper right", ncol=2, fontsize=9)
    fig.suptitle("Teacher-forced I_cleft error per map", x=0.215, ha="left", fontsize=11.5, fontweight="bold",
                 color=C_INK)
    _savefig(fig, path)
    plt.close(fig)


# =====================================================================================================================
# one key
# =====================================================================================================================

def evaluate_key(mesh, gj, a, threads, cpus):
    cfg = Config(mesh, gj, a.memlen, a.dataset, shipped_models=a.shipped_models)
    key = key_name(mesh, gj)
    seeds = a.seed_list
    stem = ensemble_stem(mesh, gj, seeds)
    out = Path(a.out_dir)

    def log(msg):
        print(f"[{key}] {msg}", flush=True)

    if not a.overwrite:
        state, _ = key_state(cfg, seeds, out, require_final=a.require_final)
        if state == "done":
            log(f"done already ({out / (stem + '.json')}); skipped (use --overwrite to recompute)")
            return "skipped"
        if state != "missing":
            log(f"existing result is {state}; recomputing")
    t_start = time.perf_counter()
    lazy_imports(threads)
    blobs, members = [], []
    for s in seeds:
        blob, info = read_member(cfg, s)
        blobs.append(blob)
        members.append(info)
        log(f"seed {s}: {Path(info['path']).name}  sha256 {info['sha256'][:12]}  mtime {info['mtime']}  "
            f"final {info['final']}")
    all_final = all(m["final"] for m in members)
    if a.require_final and not all_final:
        log("NOT evaluated: --require-final and member(s) "
            + ", ".join(str(m["seed"]) for m in members if not m["final"]) + " are not final checkpoints")
        return "not_final"
    models = [build_member(cfg, b) for b in blobs]
    test = load_test_data(cfg)
    nq = cfg.NUM_QOI
    n = int(test["qoi_hist"].shape[0])
    n_rec = int(test["n_rec"])
    sources = test["source_names"] or [f"rollout {i}" for i in range(n)]
    qoi_hist = test["qoi_hist"].contiguous()
    ctrl_full = torch.cat((test["ctrl_hist"], test["future_tgt"][:, nq:, :]), dim=2).contiguous()
    with np.load(cfg.TEST_FILE) as z:
        qscale = float(z["qoi_scale_factor"]) if "qoi_scale_factor" in z.files else None
        normalized = bool(z["normalized"]) if "normalized" in z.files else None
    if qscale not in (None, 1.0) or normalized:
        raise RuntimeError(f"test NPZ is scaled/normalised (qoi_scale_factor {qscale}, normalized {normalized}); "
                           "the uA labels below assume raw Icleft")
    dt = float(cfg.dt)
    # Times of the predicted samples, counted from the first sample of the test rollout: the history holds samples
    # 0..M, so prediction i sits at (M + 1 + i) * dt.  The memlen < 50 test sets are slices of the nm50 set that
    # drop its first 50 - M samples, so for them these times lie (50 - M) * dt before the time of the same target
    # in the FEM run (memlen 0: 0.02 .. 600.00 ms for targets at 1.02 .. 601.00 ms).  This is the convention of the
    # published results; the metrics do not depend on it.
    t_ms = (cfg.NUM_MEMORY + 1 + np.arange(n_rec)) * dt
    log(f"{n} rollouts x {n_rec} steps, K = {len(models)}, threads {threads}, cpus {cpus_brief(cpus)}")
    t_roll = time.perf_counter()
    ens_t, seeds_t, spread_t = rollout_tf(models, qoi_hist, ctrl_full, n_rec, log=log)
    rollout_s = time.perf_counter() - t_roll
    log(f"rollout {rollout_s:.1f} s ({rollout_s / n_rec * 1e6:.0f} us/step)")
    ens = ens_t.numpy()
    seed_preds = seeds_t.numpy()
    spread = spread_t.numpy() if spread_t is not None else None
    refs = [test["future_tgt"][i, :nq].numpy() for i in range(n)]
    labels = [f"s{s}" for s in seeds]
    rows = []
    for i in range(n):
        r = {"index": i, "rollout": i + 1, "source": str(sources[i]), **parse_source(sources[i])}
        r["ens"] = rollout_metrics(as_evaluate_layout(ens[i]), refs[i])
        for k, lab in enumerate(labels):
            r[lab] = rollout_metrics(as_evaluate_layout(seed_preds[k, i]), refs[i])
        if spread is not None:
            r["spread_rms_uA"] = float(np.sqrt(np.mean(spread[i] ** 2)))
            r["spread_max_uA"] = float(np.max(spread[i]))
        seed_rel = [r[lab]["relL2"] for lab in labels]
        r["ens_beats_all_seeds"] = bool(all(r["ens"]["relL2"] < v for v in seed_rel))
        rows.append(r)
    summary = {"ens": stats(rows, "ens"), **{lab: stats(rows, lab) for lab in labels}}
    seed_means = [summary[lab]["relL2_mean"] for lab in labels if summary[lab]["relL2_mean"] is not None]
    comparison = {
        "ens_relL2_mean": summary["ens"]["relL2_mean"],
        "seed_relL2_mean_of_means": float(np.mean(seed_means)) if seed_means else None,
        "best_seed_relL2_mean": float(min(seed_means)) if seed_means else None,
        "best_seed": (labels[int(np.argmin([summary[lab]["relL2_mean"] if summary[lab]["relL2_mean"] is not None
                                            else np.inf for lab in labels]))] if seed_means else None),
        "ratio_ens_to_seed_mean": (summary["ens"]["relL2_mean"] / float(np.mean(seed_means))
                                   if seed_means and summary["ens"]["relL2_mean"] is not None else None),
        "rollouts_ens_beats_all_seeds": int(sum(r["ens_beats_all_seeds"] for r in rows)),
        "spread_rms_median_uA": (float(np.median([r["spread_rms_uA"] for r in rows])) if spread is not None else None),
    }
    # ---- files: CSV, arrays, PNG, then the JSON (its presence = key finished) ----------------------------------
    out.mkdir(parents=True, exist_ok=True)
    files = {"json": str(out / f"{stem}.json"), "csv": str(out / f"{stem}.csv")}
    csv_rows = []
    for r in rows:
        c = {"rollout": r["rollout"], "index": r["index"], "source": r["source"], "cells": r["cells"],
             "bcl_ms": r["bcl_ms"], "junction": r["junction"],
             "relL2_ens": r["ens"]["relL2"], "rmse_uA_ens": r["ens"]["rmse_uA"],
             "relL2_ens_left": r["ens"]["relL2_left"], "relL2_ens_right": r["ens"]["relL2_right"],
             "max_abs_err_uA_ens": r["ens"]["max_abs_err_uA"]}
        for lab in labels:
            c[f"relL2_{lab}"] = r[lab]["relL2"]
            c[f"rmse_uA_{lab}"] = r[lab]["rmse_uA"]
        c["relL2_seed_mean"] = float(np.mean([r[lab]["relL2"] for lab in labels]))
        c["relL2_seed_min"] = float(np.min([r[lab]["relL2"] for lab in labels]))
        c["ens_beats_all_seeds"] = int(r["ens_beats_all_seeds"])
        c["spread_rms_uA"] = r.get("spread_rms_uA", "")
        c["spread_max_uA"] = r.get("spread_max_uA", "")
        csv_rows.append(c)
    write_csv(files["csv"], csv_rows)
    if a.save_arrays != "none":
        (out / "arrays").mkdir(exist_ok=True)
        files["arrays"] = str(out / "arrays" / f"{stem}_arrays.npz")
        arrays = {"ens_pred_uA": ens, "t_ms": t_ms, "source_names": np.array([r["source"] for r in rows]),
                  "seeds": np.array(seeds), "test_npz": np.array(str(cfg.TEST_FILE))}
        if spread is not None:
            arrays["spread_uA"] = spread.astype(np.float32)
        if a.save_arrays == "all":
            arrays["seed_pred_uA"] = seed_preds.astype(np.float32)
        tmp = out / "arrays" / f"{stem}_arrays.tmp{os.getpid()}.npz"
        np.savez(tmp, **arrays)
        os.replace(tmp, files["arrays"])
    dp, dip = geometry(mesh)
    res = {
        "schema": SCHEMA, "evaluation": "teacher_forced_ensemble", "key": key, "mesh_idx": mesh, "gj": gj,
        "gj_label": GJ_LABEL[gj], "dp_nm": dp, "dip_nm": dip, "dataset": cfg.DATASET,
        "complete": True,
        "test_npz": str(cfg.TEST_FILE), "test_npz_realpath": os.path.realpath(cfg.TEST_FILE),
        "n_rollouts": n, "n_available": n, "n_rec": n_rec, "n_rec_full": n_rec, "dt_ms": dt,
        "num_memory": int(cfg.NUM_MEMORY), "prediction_t_ms": [float(t_ms[0]), float(t_ms[-1])],
        "qoi": "Icleft [left side, right side] of the junction", "qoi_unit": "uA",
        "ctrl": "true Ctrl from the test NPZ: " + ctrl_channels(cfg, units=True),
        "ensemble": {
            "definition": ("Churchill et al., J. Comput. Phys. 474 (2023) 111842, Eq. 3.13: every step all K members "
                           "get the same shared history, the K outputs are averaged and the average is appended; one "
                           "trajectory per rollout. Single seeds: each member rolled out alone on its own history."),
            "spread": "std over the K member outputs at every step of the ensemble rollout, ddof = 1",
            "K": len(models), "seeds": seeds, "checkpoint_kind": KIND, "all_final": all_final, "members": members},
        "metrics_definition": {
            "relL2": "||pred - ref||_F / ||ref||_F over both sides and all predicted steps",
            "rmse_uA": "sqrt(MSE), MSE = mean over both sides and all predicted steps",
            "relL2_left/right": "per-side rel-L2 (left = q1, right = q2)",
            "summary": "over rollouts with a finite prediction and rel-L2; non-finite counted"},
        "summary": summary, "comparison": comparison, "rollouts": rows, "files": files,
        "runtime": {"threads": threads, "cpus": cpus, "rollout_s": rollout_s, "us_per_step": rollout_s / n_rec * 1e6,
                    "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                    "torch": torch.__version__, "numpy": np.__version__, "created": now_iso(),
                    "fnn_module": str(Path(sys.modules[FNN.__module__].__file__).resolve())},
        "script": str(SCRIPT),
    }
    if not a.no_plot:
        files["png"] = str(out / f"{stem}.png")
        try:
            plot_key(files["png"], res, rows, t_ms, refs, ens, spread, labels)
        except Exception as exc:
            log(f"PLOT FAILED: {exc!r}")
            files.pop("png")
            raise
    res["runtime"]["total_s"] = time.perf_counter() - t_start
    write_json(files["json"], res)
    s = summary["ens"]
    log(f"ensemble rel-L2 mean {s['relL2_mean']:.4e} median {s['relL2_median']:.4e} max {s['relL2_max']:.4e} "
        f"({s['n_nonfinite']} non-finite); seeds mean "
        + ", ".join(f"{lab} {summary[lab]['relL2_mean']:.4e}" if summary[lab]["relL2_mean"] is not None
                    else f"{lab} n/a" for lab in labels)
        + f"  | total {res['runtime']['total_s']:.1f} s -> {files['json']}")
    return "done"


# =====================================================================================================================
# all keys: status, summary, parallel driver
# =====================================================================================================================

def build_summary(out_dir, cfg, seeds, log=print):
    """summary_tf<sfx>.csv / .md / .png over the per-key JSONs of one data set, memory length and seed list.

    cfg is a Config of that data set and memory length (any key).  JSONs of another data set or memory length in
    the same folder are listed as foreign, not summarised."""
    global np
    if np is None:                                   # the parallel parent never imported it
        import numpy as np
    dataset, memlen = cfg.DATASET, cfg.NUM_MEMORY
    out = Path(out_dir)
    entries, missing, foreign = [], [], []
    for m in MESHES:
        for g in GJS:
            jp = out / f"{ensemble_stem(m, g, seeds)}.json"
            try:
                d = json.loads(jp.read_text())
            except (OSError, ValueError):
                missing.append(key_name(m, g))
                continue
            if d.get("schema") != SCHEMA:
                missing.append(key_name(m, g))
                continue
            if d.get("dataset") != dataset or d.get("num_memory") != memlen:
                foreign.append(key_name(m, g))
                continue
            entries.append(d)
    if not entries:
        log("summary: no per-key results yet" + (f" ({len(foreign)} foreign)" if foreign else ""))
        return None
    labels = ["ens"] + [f"s{s}" for s in seeds]
    rows = []
    for d in entries:
        r = {"key": d["key"], "mesh_idx": d["mesh_idx"], "gj": d["gj"], "dp_nm": d["dp_nm"], "dip_nm": d["dip_nm"],
             "n_rollouts": d["n_rollouts"], "n_rec": d["n_rec"], "complete": int(bool(d["complete"])),
             "members_final": sum(bool(mm["final"]) for mm in d["ensemble"]["members"])}
        for lab in labels:
            s = d["summary"].get(lab, {})
            for st in ("relL2_mean", "relL2_median", "relL2_max", "rmse_mean_uA", "n_nonfinite"):
                v = s.get(st)
                r[f"{st}_{lab}"] = "" if v is None else v
        c = d.get("comparison", {})
        r["ratio_ens_to_seed_mean"] = "" if c.get("ratio_ens_to_seed_mean") is None else c["ratio_ens_to_seed_mean"]
        r["rollouts_ens_beats_all_seeds"] = c.get("rollouts_ens_beats_all_seeds", "")
        r["spread_rms_median_uA"] = "" if c.get("spread_rms_median_uA") is None else c["spread_rms_median_uA"]
        r["json"] = d["files"]["json"]
        rows.append(r)
    sfx = seeds_suffix(seeds)                        # "" or e.g. "_seeds1"
    csv_path, md_path, png_path = out / f"summary_tf{sfx}.csv", out / f"summary_tf{sfx}.md", out / f"summary_tf{sfx}.png"
    write_csv(csv_path, rows)
    seed_cols = [f"s{s}" for s in seeds]

    def fmt(v):
        return "n/a" if v in ("", None) else f"{float(v):.3e}"

    horizons = {(d["n_rec"], d["dt_ms"]) for d in entries}
    if len(horizons) == 1:
        n_rec, dt = horizons.pop()
        horizon = f"over {n_rec * dt:g} ms ({n_rec} steps of {dt:g} ms after a {memlen + 1}-sample true history)"
    else:
        horizon = f"over the whole test rollout (after a {memlen + 1}-sample true history)"
    lines = [f"# Teacher-forced ensemble vs single seeds ({dataset}, memory {memlen}, {KIND})", "",
             f"Generated {now_iso()} by `{SCRIPT}`.", "",
             f"NN forward map only: the true Ctrl ({ctrl_channels(cfg)}) of each test rollout drives the network, "
             f"which predicts Icleft (both junction sides) autoregressively {horizon}; rel-L2 = ||pred - ref||_F / "
             "||ref||_F per rollout, then mean / median / max over the test rollouts.",
             f"Ensemble = Eq. 3.13 of Churchill et al. (2023): every step all {len(seeds)} members get the same shared "
             "history and their outputs are averaged into it (one trajectory). Seeds: each member alone.", ""]
    for st, title in (("relL2_mean", "Mean"), ("relL2_median", "Median"), ("relL2_max", "Max")):
        lines += [f"## {title} rel-L2 over the test rollouts", "",
                  "| map | dp (nm) | dip (nm) | GJ | ensemble | " + " | ".join(f"seed {s}" for s in seeds)
                  + " | ens / mean of seeds | final members |",
                  "|---|---:|---:|---|---:|" + "---:|" * len(seeds) + "---:|---:|"]
        for d, r in zip(entries, rows):
            vals = [r[f"{st}_{lab}"] for lab in seed_cols]
            fin = [float(v) for v in vals if v != ""]
            ratio = (float(r[f"{st}_ens"]) / float(np.mean(fin))) if (fin and r[f"{st}_ens"] != "") else None
            flag = "" if d["complete"] else " (partial)"
            lines.append(f"| {d['key']}{flag} | {d['dp_nm']:g} | {d['dip_nm']:g} | {d['gj_label']} | "
                         f"**{fmt(r[f'{st}_ens'])}** | " + " | ".join(fmt(v) for v in vals)
                         + f" | {'n/a' if ratio is None else f'{ratio:.3f}'} | {r['members_final']}/{len(seeds)} |")
        lines.append("")
    if missing:
        lines += [f"Missing keys: {', '.join(missing)}", ""]
    if foreign:
        lines += [f"Results of another data set or memory length in this folder (not summarised): "
                  f"{', '.join(foreign)}", ""]
    lines += [f"Per-key files: ens_FEM<m>_<gj>{sfx}.json / .csv / .png and arrays/ens_FEM<m>_<gj>{sfx}_arrays.npz in "
              "this folder; the JSON records the sha256 of every member checkpoint.", ""]
    write_atomic_text(md_path, "\n".join(lines))
    try:
        plot_summary(png_path, entries, seed_cols)
    except Exception as exc:
        log(f"summary plot failed: {exc!r}")
    log(f"summary: {len(entries)} keys ({len(missing)} missing, {len(foreign)} foreign) -> {csv_path}, "
        f"{md_path.name}, {png_path.name}")
    return rows


def print_status(keys, a):
    ok = True
    for m, g in keys:
        st, d = key_state(Config(m, g, a.memlen, a.dataset, shipped_models=a.shipped_models), a.seed_list,
                          a.out_dir, require_final=a.require_final)
        extra = ""
        if d and st in ("done", "stale", "not_final", "partial"):
            s = d.get("summary", {}).get("ens", {})
            fin = sum(bool(mm.get("final")) for mm in d.get("ensemble", {}).get("members", []))
            extra = (f"ens rel-L2 mean {s.get('relL2_mean') or float('nan'):.4e}  members final (at eval) "
                     f"{fin}/{len(a.seed_list)}  created {d.get('runtime', {}).get('created')}")
        print(f"{key_name(m, g):14s} {st:10s} {extra}")
        ok &= st == "done"
    print("ALL DONE" if ok else "NOT COMPLETE")
    return 0 if ok else 1


def run_parallel(keys, a, threads):
    out = Path(a.out_dir)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    todo = []
    for m, g in keys:
        st, _ = (("missing", None) if a.overwrite
                 else key_state(Config(m, g, a.memlen, a.dataset, shipped_models=a.shipped_models), a.seed_list,
                                out, a.require_final))
        if st == "done":
            print(f"[{key_name(m, g)}] done already; skipped", flush=True)
        else:
            todo.append((m, g))
    avail = sorted(os.sched_getaffinity(0))
    J = max(1, min(a.jobs, len(todo)))
    blocks = [[avail[(j * threads + i) % len(avail)] for i in range(threads)] for j in range(J)]
    if J * threads > len(avail):
        print(f"WARNING: {J} jobs x {threads} threads > {len(avail)} cores available; blocks overlap", flush=True)
    # Every option that selects or changes a result goes to the children explicitly (nothing is inherited
    # through the environment); the children write no summary, the parent rebuilds it once at the end.
    child_args = ["--dataset", a.dataset, "--memlen", str(a.memlen), "--seeds", ",".join(map(str, a.seed_list)),
                  "--out-dir", str(out), "--threads", str(threads), "--save-arrays", a.save_arrays, "--no-summary"]
    for flag in ("require_final", "no_plot", "overwrite", "shipped_models"):
        if getattr(a, flag):
            child_args.append("--" + flag.replace("_", "-"))
    running, free, results = {}, list(range(J)), {}
    queue = list(todo)
    t0 = time.perf_counter()
    while queue or running:
        while queue and free:
            slot = free.pop(0)
            m, g = queue.pop(0)
            stem = ensemble_stem(m, g, a.seed_list)
            logf = open(out / "logs" / f"{stem}.log", "a")
            logf.write(f"\n===== {now_iso()} host {socket.gethostname()} job {os.environ.get('SLURM_JOB_ID')} "
                       f"cpus {cpus_str(blocks[slot])}\n")
            logf.flush()
            cmd = [sys.executable, str(SCRIPT), "--mesh", str(m), "--gj", g,
                   "--cpus", cpus_str(blocks[slot])] + child_args
            p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
            running[p] = (slot, m, g, logf, time.perf_counter())
            print(f"[{key_name(m, g)}] started on cpus {cpus_str(blocks[slot])} (pid {p.pid})", flush=True)
        time.sleep(0.5)
        for p in list(running):
            rc = p.poll()
            if rc is None:
                continue
            slot, m, g, logf, ts = running.pop(p)
            logf.close()
            free.append(slot)
            results[(m, g)] = rc
            print(f"[{key_name(m, g)}] exit {rc} after {time.perf_counter() - ts:.0f} s", flush=True)
            if rc != 0:
                tail = (out / "logs" / f"{ensemble_stem(m, g, a.seed_list)}.log").read_text().splitlines()[-15:]
                print("\n".join("    " + t for t in tail), flush=True)
    print(f"parallel part: {len(todo)} keys in {time.perf_counter() - t0:.0f} s", flush=True)
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="Needs FML_WORK_DIR (or FML_DATA_DIR, FML_MODEL_DIR, FML_LOG_DIR and FML_EVAL_DIR; "
                                       "FML_MODEL_DIR is not used with --shipped-models); see the module docstring "
                                       "for the outputs and the rollout convention.")
    p.add_argument("--mesh", type=int, nargs="+", choices=MESHES, default=list(MESHES), metavar="M",
                   help=f"meshes to evaluate (default: all, {' '.join(map(str, MESHES))})")
    p.add_argument("--gj", nargs="+", choices=GJS, default=list(GJS), metavar="G",
                   help="GJ couplings: strong and/or weak (default: both)")
    p.add_argument("--dataset", choices=EVAL_DATASETS, default=DEFAULT_DATASET,
                   help=f"data set of the maps and the test NPZ (default {DEFAULT_DATASET}; cablemix120 = "
                        "voltage-only Ctrl)")
    p.add_argument("--memlen", type=int, default=DEFAULT_MEMLEN,
                   help=f"memory length M of the maps (default {DEFAULT_MEMLEN})")
    p.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)),
                   help="ensemble members by the seed of the map names (the torch seed for maps of stage 3; the "
                        "shipped maps are seeds 1-5), distinct integers >= 1 (default 1,2,3,4,5); another list gets "
                        "its own output stem")
    p.add_argument("--shipped-models", action="store_true",
                   help="read the published maps from the package's models/ folder (read only) instead of "
                        "FML_MODEL_DIR; default output <FML_EVAL_DIR>/tf_shipped/<dataset>_nm<memlen>")
    p.add_argument("--out-dir", default=None,
                   help="output folder, outside the package (default <FML_EVAL_DIR>/tf/<dataset>_nm<memlen>, "
                        "tf_shipped/ instead of tf/ with --shipped-models)")
    p.add_argument("--jobs", type=int, default=1,
                   help="keys evaluated in parallel child processes, each pinned to --threads cores (default 1)")
    p.add_argument("--threads", type=int, default=1,
                   help="torch/OMP/MKL threads per key (default 1: reproduces the published numbers bit for bit)")
    p.add_argument("--save-arrays", choices=("none", "ens", "all"), default="ens",
                   help="arrays NPZ: ens = ensemble prediction + spread (default), all = + seed predictions")
    p.add_argument("--require-final", action="store_true",
                   help="evaluate / count as done only keys whose members are final (complete.json sha256)")
    p.add_argument("--overwrite", action="store_true", help="recompute keys that are already done")
    p.add_argument("--no-plot", action="store_true", help="no per-key PNG")
    p.add_argument("--status", action="store_true",
                   help="print the state of every selected key; exit 0 iff all are done")
    p.add_argument("--summary-only", action="store_true", help="only rebuild summary_tf.csv / .md / .png")
    p.add_argument("--cpus", default=None,
                   help="pin this process to these cores first, e.g. 0-3 (the parallel driver sets it for its children)")
    p.add_argument("--no-summary", action="store_true",
                   help="do not rebuild the summary at the end (used by the parallel driver for its children)")
    a = p.parse_args(argv)
    try:
        a.seed_list = parse_seeds(a.seeds)
    except ValueError as exc:
        p.error(str(exc))
    if a.memlen < 0:
        p.error(f"--memlen must be >= 0, got {a.memlen}")
    if a.jobs < 1 or a.threads < 1:
        p.error("--jobs and --threads must be >= 1")
    keys = [(m, g) for m in MESHES if m in a.mesh for g in GJS if g in a.gj]
    # Configuration (FML_* directories) and the output folder; both are checked before anything runs.
    try:
        cfg0 = Config(keys[0][0], keys[0][1], a.memlen, a.dataset, shipped_models=a.shipped_models)
        a.out_dir = cfg0.TF_EVAL_DIR if a.out_dir is None else outside_package(a.out_dir, "--out-dir")
    except ValueError as exc:
        p.error(str(exc))
    if a.shipped_models and not a.summary_only and not os.path.isdir(cfg0.MODEL_DIR):
        p.error(f"the shipped model folder {cfg0.MODEL_DIR} does not exist (incomplete copy of the package?)")
    what = f"{a.dataset}, memory {a.memlen}, seeds {','.join(map(str, a.seed_list))}"
    maps = cfg0.MODEL_DIR + (" (shipped models, read only)" if a.shipped_models else "")
    if a.status:
        print(f"TF results of {what} in {a.out_dir}")
        print(f"maps read from {maps}")
        return print_status(keys, a)
    if a.summary_only:
        build_summary(a.out_dir, cfg0, a.seed_list)
        return 0
    print(f"TF evaluation of {what}, {len(keys)} key(s) -> {a.out_dir}", flush=True)
    print(f"maps read from {maps}", flush=True)
    if a.cpus:
        os.sched_setaffinity(0, parse_cpus(a.cpus))
    cpus = sorted(os.sched_getaffinity(0))
    if a.jobs > 1 and len(keys) > 1:
        results = run_parallel(keys, a, a.threads)
        if not a.no_summary:
            build_summary(a.out_dir, cfg0, a.seed_list)
        bad = {key_name(*k): rc for k, rc in results.items() if rc != 0}
        if bad:
            print(f"FAILED keys: {bad}", flush=True)
        return 1 if bad else 0
    threads = a.threads
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(threads)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU only, whatever the node has
    status = {}
    for m, g in keys:
        try:
            status[(m, g)] = evaluate_key(m, g, a, threads, cpus)
        except Exception as exc:                     # keep going with the other keys
            import traceback
            traceback.print_exc()
            print(f"[{key_name(m, g)}] FAILED: {exc!r}", flush=True)
            status[(m, g)] = "failed"
    if not a.no_summary:
        try:
            build_summary(a.out_dir, cfg0, a.seed_list)
        except Exception as exc:
            print(f"summary failed: {exc!r}", flush=True)
    return 0 if all(s in ("done", "skipped") for s in status.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
