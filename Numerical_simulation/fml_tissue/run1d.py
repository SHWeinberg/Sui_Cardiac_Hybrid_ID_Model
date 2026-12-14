"""1-D cable: one run of ORd11 cells joined by FML junction maps.

    python Numerical_simulation/numsim.py --cpus 5 run1d --mesh 1 --gj weak --bcl 400 --out /path/to/run
    python Numerical_simulation/numsim.py --cpus 5 run1d --mesh 16 --gj strong --bcl 270 --out /path/to/run
    python Numerical_simulation/numsim.py --cpus 5 run1d --mesh 1 --gj weak --dataset cablemix120 --memlen 25 \\
        --seeds "1 2 3 4 5" --models work --out /path/to/run
    python Numerical_simulation/numsim.py run1d --mesh 1 --gj weak --checkpoint A_best_val.pth B_best_val.pth --out DIR

The cable is a row of n cells (cell 0 is paced); every connection between two cells is an FML junction and each
end is closed by an active terminal-disc patch whose area is that of the model's own mesh
(sum(FEM_data.partition_surface) of Dataset_generation/data/meshes/FEMDATA_<mesh>.mat).  The junction currents are
the per-step mean of the K member maps of one key (Churchill et al. 2023, Eq. 3.13: the members get the same shared
history and controls, the mean is committed), taken in ascending seed order.

Model selection: --mesh and --gj with --dataset (cablemix120_hj = V + h*j inputs, cablemix120 = voltage only),
--memlen (memory M x 0.02 ms: 50, 25, 12) and --seeds (default: seeds 1-5 of the key; e.g. "1 2 3", or "1" for
one map), read from the shipped models/ folder (--models shipped, read only) or from FML_MODEL_DIR (--models work).
--checkpoint PATH ... uses the given files instead (in the order given).  Every member is checked against its
training manifest (mesh, coupling, inputs, memory and SHA-256; a mismatch stops the run with exit status 3).

The defaults are the settings of the published runs: implicit scheme (macro-endpoint solve, linearized steps),
micro-step h = 0.005 ms over the whole cycle, flow-map step H = 0.02 ms, coupling tolerance 1e-3 mV (max norm),
at most 300 trials, dense LU, fixed junction orientation (cell k is always the network's left cell), a
non-converged step is counted and the run continues, hard voltage bounds [-150, 300] mV (the run stops there:
status "diverged"), 50 cells, BCL 400 ms, 5 beats, stimulus 50 uA/uF for 2 ms.  --scheme explicit takes one
predictor-corrector pass per macro step: the predictor integrates the step with the committed current held, the
networks at the predicted state give the endpoint current, and the corrector integrates the step again with the
linear ramp to that current (the predictor is kept where the correction exceeds 5 mV); the networks at the
accepted state give the committed current.

Outputs in --out (default $FML_SIM_DIR/run1d/<name>_<timestamp>):
    simulation.npz   time_ms, voltage_mv (time x cell) every --save-every-ms (float64 at 0.02 ms, else float32),
                     activation_ms (beat x cell), bcl_ms, nbeats, step_time_ms / step_vmin_mv / step_vmax_mv /
                     step_iters / step_converged / step_residual_mv (every macro step), last_ms_time /
                     last_ms_voltage (the last 50 ms at 0.02 ms)
    summary.json     settings, members and their SHA-256 and manifests, CV / capture / activation times of every
                     beat (the rule of fml_tissue/analysis/cable.py, always on the 0.02 ms record), divergence
                     time, implicit-solve statistics, wall times
    run.log          the log;  traces.png with --figures (cells 0, n/5, n/2, 4n/5; the reference cable run of the
                     same key and BCL is drawn when <CABLE_ROOT>/N<n>/FEM<m>/<gj>/BCL<b>_nb<k>.mat exists, never
                     with --no-reference)

summary.json: checkpoint_manifest is the first member's manifest record; its sha256_matches_manifest is True only
when every member's SHA-256 equals its manifest record (members[] holds the record of each member).

Step records of --scheme explicit: step_iters is 1, step_residual_mv is the size of the correction (mV) and
step_converged is False where the predictor was kept (a warning, not an error).

Exit status: 0 ok, 4 stopped on divergence (status "diverged", outputs kept), 1 failed (status "failed";
summary.json and run.log are still written), 2 configuration error, 3 manifest mismatch.  A folder that holds a
summary.json is only reused with --overwrite.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from fml_tissue import paths
from fml_tissue.analysis.cable import beat_cv, captured_text, cv_cells
from fml_tissue.paths import ConfigError

H_MS = 0.02                                   # flow-map step: the solver's macro step and the 0.02 ms record
FRAME_MS = 1.0                                # the solver's frame (frame_every_ms)
FINE_WINDOW_MS = 50.0                         # the solver's fine window after every stimulus (fine_window_ms)
SCHEMES = ("implicit", "explicit")            # coupling schemes, as the solvers name them (implicit = default)
OUTPUT_FILES = ("summary.json", "simulation.npz", "run.log", "traces.png")
# settings that define a run's result; sweep1d skips a finished run only when all of them match
RESUME_KEYS = ("mesh", "gj", "inputs", "dataset", "memlen", "n_cells", "bcl_ms", "nbeats", "stim_amp", "scheme",
               "implicit_solver", "dt_fine_ms", "adaptive_dt", "coupling_tol_mv", "orientation", "engine",
               "boundary_area_um2", "dv_envelope_mv", "save_every_ms", "seeds", "checkpoint_sha256")


def save_every_auto(bcl: float) -> float:
    """Sampling of the saved voltage of the published runs: 0.02 ms at BCL 400 and 200 ms, else 0.2 ms."""
    return 0.02 if float(bcl) in (400.0, 200.0) else 0.2


def _true_false(text: str) -> bool:
    return text == "true"


def build_parser() -> argparse.ArgumentParser:
    cfg = paths.fml_config
    ap = argparse.ArgumentParser(prog="numsim.py run1d", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("maps")
    g.add_argument("--mesh", type=int, choices=cfg.MESHES, required=True, help="key: mesh of the maps")
    g.add_argument("--gj", choices=cfg.GJS, required=True, help="key: gap-junction class (weak = reduced GJ)")
    g.add_argument("--dataset", choices=cfg.TRAIN_DATASETS, default=None,
                   help=f"data set of the maps (default {cfg.DEFAULT_DATASET}; cablemix120 = voltage-only inputs)")
    g.add_argument("--memlen", type=int, default=None,
                   help=f"memory length M in steps of 0.02 ms (default {cfg.DEFAULT_MEMLEN}; 25, 12)")
    g.add_argument("--seeds", default=None,
                   help="ensemble members: seeds such as '1 2 3' or '1' (default: seeds 1-5 of the key; distinct, "
                        "used in ascending order)")
    g.add_argument("--models", choices=("shipped", "work"), default=None,
                   help="shipped = <package>/models (default, read only); work = FML_MODEL_DIR")
    g.add_argument("--checkpoint-kind", choices=("best_val", "best_train"), default="best_val",
                   help="which checkpoint of every map (default best_val)")
    g.add_argument("--checkpoint", nargs="+", metavar="PATH", default=None,
                   help="checkpoint file(s) instead of the lookup (several = ensemble, in the order given); they "
                        "are checked against --mesh, --gj and --inputs")
    g.add_argument("--inputs", choices=("hj", "nohj"), default=None,
                   help="with --checkpoint only: hj = V + h*j maps, nohj = voltage-only maps (default: from the "
                        "first file name, '_hj_' = hj)")
    p = ap.add_argument_group("protocol")
    p.add_argument("--n-cells", type=int, default=50, help="cells in the cable (default 50)")
    p.add_argument("--bcl", type=float, default=400.0,
                   help="pacing cycle length, ms (default 400; at least 50, and --bcl x --nbeats a whole number of ms)")
    p.add_argument("--nbeats", type=int, default=5, help="paced beats (default 5)")
    p.add_argument("--stim-amp", type=float, default=50.0, help="stimulus amplitude, uA/uF (default 50)")
    p.add_argument("--stim-duration-ms", type=float, default=2.0, help="stimulus duration (default 2 ms)")
    n = ap.add_argument_group("numerics")
    n.add_argument("--scheme", choices=SCHEMES, default="implicit",
                   help="implicit = macro-endpoint solve (default, the published runs); explicit = one "
                        "predictor-corrector pass per macro step")
    n.add_argument("--implicit-solver", choices=("linearized", "picard"), default="linearized",
                   help="implicit scheme: linearized steps with line search (default) or Picard iteration")
    n.add_argument("--dt-fine-ms", type=float, default=0.005, help="micro-step h of the cells (default 0.005 ms)")
    n.add_argument("--adaptive-dt", choices=("true", "false"), default="false",
                   help="true: h only in the 50 ms after every stimulus, H = 0.02 ms otherwise (default false)")
    n.add_argument("--coupling-tol-mv", type=float, default=1.0e-3,
                   help="implicit: endpoint tolerance, max norm (default 1e-3 mV)")
    n.add_argument("--coupling-iters", type=int, default=300, help="implicit: trials per macro step (default 300)")
    n.add_argument("--fail-on-nonconvergence", choices=("true", "false"), default="false",
                   help="false (default): a non-converged macro step is counted and reported, the run continues")
    n.add_argument("--orientation", choices=("fixed", "leading"), default="fixed",
                   help="fixed (default) = cell k is always the network's left cell; leading = the cell that "
                        "activated first")
    n.add_argument("--engine", choices=("fast", "reference"), default="fast",
                   help="fast (default) = solver_fast.FastTissueSolver; reference = solver.TissueSolver")
    n.add_argument("--voltage-ceiling-mv", type=float, default=300.0,
                   help="hard upper bound; the run stops above it (default 300 mV)")
    n.add_argument("--voltage-floor-mv", type=float, default=-150.0, help="hard lower bound (default -150 mV)")
    n.add_argument("--boundary-area-um2", default="auto",
                   help="terminal-patch area, um^2 (default auto = sum(FEM_data.partition_surface) of the model's "
                        "mesh)")
    n.add_argument("--dv-envelope-mv", type=float, default=None,
                   help="optional plateau envelope (off by default): where 100 h j < --dv-envelope-hj in both "
                        "cells, the network sees the two voltages moved to within this difference and the rest "
                        "drives an ohmic gap-junction current")
    n.add_argument("--dv-envelope-hj", type=float, default=0.5, help="envelope: 100 h j threshold (default 0.5)")
    n.add_argument("--dv-envelope-after-ms", type=float, default=-1.0,
                   help="envelope: only once both cells crossed 0 mV this long ago (default -1)")
    o = ap.add_argument_group("output")
    o.add_argument("--save-every-ms", default="auto",
                   help="sampling of the saved voltage, a multiple of 0.02 ms (default auto = 0.02 at BCL 400 and "
                        "200 ms, else 0.2); the CV always uses the 0.02 ms record")
    o.add_argument("--cv-i1", type=int, default=None, help="first CV cell, 0-based (default n/5; 2 for 10 cells)")
    o.add_argument("--cv-i2", type=int, default=None, help="last CV cell, 0-based (default 4n/5; 8 for 10 cells)")
    o.add_argument("--dump-state-at-ms", type=float, nargs="*", default=[],
                   help="write the solver state after these times (whole ms) to state_t<T>.npz")
    o.add_argument("--figures", action="store_true", help="also write traces.png")
    o.add_argument("--cable-root", default=None,
                   help="reference cable runs for traces.png (default CABLE_ROOT, $FML_WORK_DIR/fem/cable_runs; "
                        "a missing folder only drops the overlay)")
    o.add_argument("--no-reference", action="store_true",
                   help="traces.png without a reference cable run, CABLE_ROOT is not looked up (the example study: "
                        "sweep1d --study example)")
    o.add_argument("--out", default=None,
                   help="output folder (default $FML_SIM_DIR/run1d/<name>_<timestamp>)")
    o.add_argument("--overwrite", action="store_true", help="reuse a folder that holds a finished run")
    return ap


# --------------------------------------------------------------------------- plan (no JAX)
def _positive(value, what):
    if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
        raise ConfigError(f"{what} must be a positive number, got {value!r}")
    return value


def num_text(value: float) -> str:
    """A number for messages: its short spelling (%g) when that is exact, else every digit (400.0001, not 400)."""
    text = f"{value:g}"
    return text if float(text) == value else repr(float(value))


def check_time_grid(bcl: float, nbeats: int, dt_fine_ms: float, adaptive_dt: bool) -> None:
    """ConfigError for a time grid the solver refuses, before anything is loaded or started.

    The checks of solver.TissueSolver, with its tolerances, for the values run() passes (H = 0.02 ms, frames of 1 ms,
    the 50 ms fine window): h must divide H, the BCL must hold the fine window, BCL x NBEATS must be a whole number of
    frames, and with --adaptive-dt true also the BCL (a frame never straddles the fine/coarse switch)."""
    h = _positive(float(dt_fine_ms), "--dt-fine-ms")
    substeps = H_MS / h
    if H_MS + 1.0e-12 < h or not np.isclose(substeps, round(substeps), rtol=0.0, atol=1e-9):
        raise ConfigError(f"--dt-fine-ms must divide the {H_MS:g} ms flow-map step (e.g. 0.02, 0.01, 0.005), got "
                          f"{num_text(h)}")
    if not 0.0 <= FINE_WINDOW_MS <= bcl:
        raise ConfigError(f"--bcl must be at least {FINE_WINDOW_MS:g} ms (the solver's fine window after every "
                          f"stimulus), got {num_text(bcl)}")
    total = bcl * nbeats
    n_steps = total / H_MS
    if not np.isclose(n_steps, round(n_steps), rtol=0.0, atol=1e-9) or round(n_steps) % round(FRAME_MS / H_MS):
        raise ConfigError(f"--bcl x --nbeats = {num_text(bcl)} x {nbeats} = {num_text(total)} ms must be a whole "
                          f"number of ms (the solver integrates frames of {FRAME_MS:g} ms on the {H_MS:g} ms flow-map "
                          "step)")
    if adaptive_dt and round(substeps) > 1:
        ratio = bcl / FRAME_MS
        if not np.isclose(ratio, round(ratio), rtol=0.0, atol=1e-9):
            raise ConfigError(f"--adaptive-dt true needs a BCL of whole ms (a {FRAME_MS:g} ms frame must not straddle "
                              f"the fine/coarse switch), got {num_text(bcl)}")


def _name_fields(path: Path) -> dict:
    """Data set, memory length and seed from a package map name (None where the name does not tell)."""
    from fml_tissue.networks import NAME_PATTERN
    m = NAME_PATTERN.match(path.name)
    if not m:
        return {"dataset": None, "memlen": None, "seed": None}
    return {"dataset": m.group("dataset"), "memlen": int(m.group("nm")),
            "seed": 1 if m.group("seed") is None else int(m.group("seed"))}


def resolve(a) -> dict:
    """Every setting of the run from the parsed options, the member files included; ConfigError when invalid.

    Nothing is loaded or computed (no JAX): sweep1d uses this to plan and to compare finished runs."""
    cfg = paths.fml_config
    mesh, gj = int(a.mesh), a.gj
    if a.checkpoint:
        given = [name for name, value in (("--dataset", a.dataset), ("--memlen", a.memlen), ("--seeds", a.seeds),
                                          ("--models", a.models)) if value is not None]
        if given:
            raise ConfigError(f"--checkpoint replaces the model lookup; drop {', '.join(given)}")
        files = [Path(os.path.abspath(os.path.expanduser(p))) for p in a.checkpoint]
        if len({str(f) for f in files}) != len(files):
            raise ConfigError("--checkpoint lists the same file twice")
        missing = [str(f) for f in files if not f.is_file()]
        if missing:
            raise ConfigError("checkpoint(s) not found: " + ", ".join(missing))
        inputs = a.inputs or ("hj" if "_hj_" in files[0].name else "nohj")
        fields = [_name_fields(f) for f in files]
        datasets = {f["dataset"] for f in fields}
        memlens = {f["memlen"] for f in fields}
        seeds = [f["seed"] for f in fields]
        dataset = datasets.pop() if len(datasets) == 1 else None
        memlen = memlens.pop() if len(memlens) == 1 else None
        seeds = None if any(s is None for s in seeds) else seeds
        source = "paths"
    else:
        if a.inputs is not None:
            raise ConfigError("--inputs goes with --checkpoint; with the lookup the inputs follow --dataset")
        dataset = a.dataset or cfg.DEFAULT_DATASET
        memlen = cfg.DEFAULT_MEMLEN if a.memlen is None else int(a.memlen)
        source = a.models or "shipped"
        seeds = paths.resolve_seeds(a.seeds)
        files = paths.model_paths(mesh, gj, dataset, memlen, seeds, kind=a.checkpoint_kind, source=source)
        inputs = paths.inputs_of(dataset)
    n = int(a.n_cells)
    if n < 2:
        raise ConfigError(f"--n-cells must be at least 2, got {n}")
    i1d, i2d = cv_cells(n)
    i1 = i1d if a.cv_i1 is None else int(a.cv_i1)
    i2 = i2d if a.cv_i2 is None else int(a.cv_i2)
    if not 0 <= i1 < i2 < n:
        raise ConfigError(f"CV cells must satisfy 0 <= i1 < i2 < n_cells = {n}; got {i1}, {i2}")
    bcl = float(_positive(float(a.bcl), "--bcl"))
    nbeats = int(a.nbeats)
    if nbeats < 1:
        raise ConfigError(f"--nbeats must be at least 1, got {nbeats}")
    check_time_grid(bcl, nbeats, a.dt_fine_ms, _true_false(a.adaptive_dt))
    if str(a.save_every_ms).strip().lower() == "auto":
        save_every = save_every_auto(bcl)
    else:
        try:
            save_every = float(a.save_every_ms)
        except ValueError:
            raise ConfigError(f"--save-every-ms must be auto or a number of ms, got {a.save_every_ms!r}") from None
        _positive(save_every, "--save-every-ms")
        if round(save_every / H_MS) < 1 or abs(save_every / H_MS - round(save_every / H_MS)) > 1e-9:
            raise ConfigError(f"--save-every-ms must be a positive multiple of {H_MS} ms, got {num_text(save_every)}")
    from fml_tissue import cell
    if str(a.boundary_area_um2).strip().lower() == "auto":
        area = cell.boundary_area_um2(mesh)
        area_source = cell.boundary_area_source(mesh)
    else:
        try:
            area = float(a.boundary_area_um2)
        except ValueError:
            raise ConfigError(f"--boundary-area-um2 must be auto or a number, got {a.boundary_area_um2!r}") from None
        _positive(area, "--boundary-area-um2")
        area_source = "command line"
    total = bcl * nbeats
    for t in a.dump_state_at_ms:
        if not (0.0 < t <= total + 1e-9) or abs(t - round(t)) > 1e-9:
            raise ConfigError(f"--dump-state-at-ms {t:g}: give whole ms in (0, {total:g}]")
    if a.no_reference and a.cable_root is not None:
        raise ConfigError("give --cable-root or --no-reference, not both")
    K = len(files)
    base = files[0].name[:-4] if files[0].name.endswith(".pth") else files[0].name
    model = base if K == 1 else f"ensemble{K}:{base}"
    return dict(
        mesh=mesh, gj=gj, dataset=dataset, memlen=memlen, seeds=seeds, models_source=source, inputs=inputs,
        files=files, model=model, base=base, ensemble_size=K, n_cells=n, cv_cells=[i1, i2], bcl=bcl, nbeats=nbeats,
        stim_amp=float(a.stim_amp), stim_duration_ms=float(a.stim_duration_ms), scheme=a.scheme,
        implicit_solver=a.implicit_solver if a.scheme == "implicit" else None,
        implicit_solver_arg=a.implicit_solver, dt_fine_ms=float(a.dt_fine_ms),
        adaptive_dt=_true_false(a.adaptive_dt), coupling_tol_mv=float(a.coupling_tol_mv),
        coupling_iters=int(a.coupling_iters), fail_on_nonconvergence=_true_false(a.fail_on_nonconvergence),
        orientation=a.orientation, engine=a.engine, voltage_ceiling_mv=float(a.voltage_ceiling_mv),
        voltage_floor_mv=float(a.voltage_floor_mv), boundary_area_um2=area, boundary_area_source=area_source,
        dv_envelope_mv=a.dv_envelope_mv, dv_envelope_hj=float(a.dv_envelope_hj),
        dv_envelope_after_ms=float(a.dv_envelope_after_ms), save_every_ms=save_every,
        dump_state_at_ms=list(a.dump_state_at_ms), figures=bool(a.figures),
        cable_root=None if a.cable_root is None else os.path.abspath(os.path.expanduser(a.cable_root)),
        no_reference=bool(a.no_reference))


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_settings(plan: dict, sha256=None) -> dict:
    """The RESUME_KEYS values that summary.json of this plan holds (``sha256``: the members' SHA-256 list, computed
    when not given)."""
    sha = sha256 if sha256 is not None else [sha256_of(f) for f in plan["files"]]
    return dict(mesh=plan["mesh"], gj=plan["gj"], inputs=plan["inputs"], dataset=plan["dataset"],
                memlen=plan["memlen"], n_cells=plan["n_cells"], bcl_ms=plan["bcl"], nbeats=plan["nbeats"],
                stim_amp=plan["stim_amp"], scheme=plan["scheme"], implicit_solver=plan["implicit_solver"],
                dt_fine_ms=plan["dt_fine_ms"], adaptive_dt=plan["adaptive_dt"],
                coupling_tol_mv=plan["coupling_tol_mv"], orientation=plan["orientation"], engine=plan["engine"],
                boundary_area_um2=plan["boundary_area_um2"], dv_envelope_mv=plan["dv_envelope_mv"],
                save_every_ms=plan["save_every_ms"], seeds=plan["seeds"], checkpoint_sha256=",".join(sha))


def settings_differences(summary: dict, expected: dict) -> list[str]:
    """Names of the RESUME_KEYS in which a finished run differs from a plan (save_every_ms only when stored)."""
    diff = []
    for key in RESUME_KEYS:
        if key == "save_every_ms" and key not in summary:
            continue
        if summary.get(key) != expected.get(key):
            diff.append(key)
    return diff


def default_out(plan: dict) -> str:
    """$FML_SIM_DIR/run1d/<data set>_nm<M>_<ensemble stem>_N<n>_BCL<b>_nb<k>_<timestamp>."""
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if plan["dataset"] is not None and plan["memlen"] is not None and plan["seeds"] is not None:
        head = (f"{paths.run_group(plan['dataset'], plan['memlen'])}_"
                f"{paths.stem(plan['mesh'], plan['gj'], plan['seeds'])}")
    else:
        head = f"checkpoints_FEM{plan['mesh']}_{plan['gj']}_K{plan['ensemble_size']}"
    return os.path.join(paths.sim_root(), "run1d",
                        f"{head}_N{plan['n_cells']}_BCL{plan['bcl']:g}_nb{plan['nbeats']}_{stamp}")


# --------------------------------------------------------------------------- run
def _write_atomic(path: Path, write) -> None:
    """write(stream) into path.tmp, then rename it to path (a reader never sees a half-written file)."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as stream:
        write(stream)
    os.replace(tmp, path)


def make_solver(plan: dict, log=print, record_cells=None):
    """(solver, members) of a plan: the cable of a run, paced at cell 0, every cell a probe.  ``record_cells``
    adds the records of the ionic and cleft currents of these cells (TissueSolver ``record_cells``; None: no
    records)."""
    from fml_tissue import networks
    from fml_tissue.cell import TissuePhysics
    from fml_tissue.geometry2d import build_cable
    from fml_tissue.solver import TissueSolver
    from fml_tissue.solver_fast import FastTissueSolver

    n = plan["n_cells"]
    model, members = networks.load_ensemble(plan["files"], plan["model"], plan["mesh"], plan["gj"], plan["inputs"],
                                            log=log)
    graph = build_cable(n, stimulus="cell0")
    physics = TissuePhysics(boundary_area_um2=plan["boundary_area_um2"], junction_scale=1.0, boundary_port_count=2.0)
    kw = dict(bcl_ms=plan["bcl"], nbeats=plan["nbeats"], scheme=plan["scheme"], stim_amp=plan["stim_amp"],
              stim_duration_ms=plan["stim_duration_ms"], dt_fine_ms=plan["dt_fine_ms"], fine_window_ms=FINE_WINDOW_MS,
              adaptive_dt=plan["adaptive_dt"], frame_every_ms=FRAME_MS, probe_cells=list(range(n)),
              voltage_ceiling_mv=plan["voltage_ceiling_mv"], voltage_floor_mv=plan["voltage_floor_mv"],
              linear_solver="dense", coupling_tol_mv=plan["coupling_tol_mv"], coupling_iters=plan["coupling_iters"],
              orientation=plan["orientation"], fail_on_nonconvergence=plan["fail_on_nonconvergence"],
              fail_on_bounds=False, dv_envelope_mv=plan["dv_envelope_mv"], dv_envelope_hj=plan["dv_envelope_hj"],
              dv_envelope_after_ms=plan["dv_envelope_after_ms"], record_cells=record_cells)
    try:
        if plan["engine"] == "fast":
            solver = FastTissueSolver(graph, model, model, physics, implicit_solver=plan["implicit_solver_arg"], **kw)
        else:
            solver = TissueSolver(graph, model, model, physics, **kw)
    except ValueError as exc:
        raise ConfigError(f"invalid protocol or numerics: {exc}") from None
    return solver, members


def run(plan: dict, out: Path, overwrite: bool) -> int:
    import jax

    from fml_tissue import networks

    lines = []

    def log(msg):
        lines.append(str(msg))
        print(msg, flush=True)

    n = plan["n_cells"]
    i1, i2 = plan["cv_cells"]
    solver, members = make_solver(plan, log)
    sha = [m["sha256"] for m in members]
    manifest = networks.ensemble_manifest(members)

    out.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for name in OUTPUT_FILES:                     # summary.json first: an interrupted rerun leaves no stale record
            (out / name).unlink(missing_ok=True)
    scheme = plan["scheme"]
    log(f"cable: {plan['model']} ({plan['base']}), {n} cells, BCL {plan['bcl']:g} x {plan['nbeats']}, scheme {scheme}"
        f"{' / ' + plan['implicit_solver'] if scheme == 'implicit' else ''}, h {plan['dt_fine_ms']:g} ms"
        f"{' (fine window only)' if plan['adaptive_dt'] else ''}, tol {plan['coupling_tol_mv']:g} mV, boundary area "
        f"{plan['boundary_area_um2']:.4f} um^2 ({plan['boundary_area_source']}), orientation {plan['orientation']}, "
        f"engine {plan['engine']}, jax {jax.__version__}")
    n_match = sum(m["sha256_matches_manifest"] is True for m in members)
    log(f"maps: {plan['dataset']}_nm{plan['memlen']}, seeds {plan['seeds']}, {plan['models_source']} models; "
        f"{plan['ensemble_size']} member(s), SHA-256 equal to the training manifest for {n_match} of them")
    for m in members:
        log(f"  member {m['name']}  sha256 {m['sha256']}")
    t0 = time.time()
    status, error, res = "ok", None, None
    try:
        dumps = {int(round(t / 1.0)): str(out / f"state_t{t:g}.npz") for t in plan["dump_state_at_ms"]}  # 1 ms frames
        res = solver.run(log=log, progress_every_s=60.0, cleft_frame_stride=10 ** 9, on_divergence="stop",
                         dump_frames=dumps or None)
    except Exception as exc:                        # non-convergence with fail=true, divergence in the first frame
        status, error, res = "failed", f"{type(exc).__name__}: {exc}"[:500], None
        log(f"FAILED {error}")
    wall = time.time() - t0
    summary = dict(
        model=plan["model"], checkpoint=",".join(str(p) for p in plan["files"]), ensemble_size=plan["ensemble_size"],
        checkpoint_sha256=",".join(sha), checkpoint_manifest=manifest, mesh=plan["mesh"], gj=plan["gj"],
        inputs=plan["inputs"], dataset=plan["dataset"], memlen=plan["memlen"], seeds=plan["seeds"],
        models_source=plan["models_source"], n_cells=n, bcl_ms=plan["bcl"], nbeats=plan["nbeats"],
        stim_amp=plan["stim_amp"], scheme=scheme, implicit_solver=plan["implicit_solver"],
        dt_fine_ms=plan["dt_fine_ms"], adaptive_dt=plan["adaptive_dt"], coupling_tol_mv=plan["coupling_tol_mv"],
        orientation=plan["orientation"], engine=plan["engine"], boundary_area_um2=plan["boundary_area_um2"],
        jax_version=jax.__version__, dv_envelope_mv=plan["dv_envelope_mv"], cv_cells=[i1, i2],
        save_every_ms=plan["save_every_ms"], status=status, error=error, wall_s=wall)
    if res is not None:
        # every cell is a probe, so the solver returns the voltage after every 0.02 ms macro step (frames: 1 ms)
        t = np.concatenate(([0.0], res.step_time_ms))
        v = np.concatenate((res.frame_voltage_mv[:1], res.probe_voltage_mv), axis=0)
        div = res.diverged_at_ms
        if div is not None:
            status = "diverged"
        cv, cap, acts = beat_cv(t, v, plan["bcl"], plan["nbeats"], i1, i2)
        it, conv = res.step_iters, res.step_converged
        # first time any cell other than the stimulated one leaves the physiological window (onset of a runaway)
        vmax_other = v[:, 1:].max(axis=1)
        vmin_all = v.min(axis=1)
        odd = np.nonzero((vmax_other > 60.0) | (vmin_all < -100.0))[0]
        summary.update(
            status=status, diverged_at_ms=div, simulated_ms=float(t[-1]), cv_cm_s=cv, captured=cap,
            cv_last_beat=cv[-1] if cv else None, v_min=float(v.min()), v_max=float(v.max()),
            v_max_not_stimulated=float(vmax_other.max()),
            first_unphysiological_ms=float(t[odd[0]]) if odd.size else None, steps=int(it.size),
            trials_mean=float(it.mean()) if it.size else None, trials_max=int(it.max()) if it.size else None,
            nonconverged_steps=int((~conv).sum()),
            max_residual_mv=float(res.step_residual_mv.max()) if it.size else None,
            compile_wall_s=res.compile_wall_s, run_wall_s=res.run_wall_s,
            wall_s_per_simulated_s=res.run_wall_s / max(float(t[-1]), 1e-9) * 1000.0, warnings=res.warnings[:8],
            max_junctions_cell_B_leading=int(res.step_n_lead_B.max()) if res.step_n_lead_B.size else 0,
            max_junctions_in_envelope=(int(res.step_n_envelope.max())
                                       if res.step_n_envelope is not None and res.step_n_envelope.size else 0))
        stride = max(1, int(round(plan["save_every_ms"] / H_MS)))
        arrays = dict(time_ms=t[::stride], voltage_mv=v[::stride].astype(np.float64 if stride == 1 else np.float32),
                      activation_ms=res.activation_ms, bcl_ms=float(plan["bcl"]), nbeats=int(plan["nbeats"]),
                      step_time_ms=res.step_time_ms.astype(np.float32),
                      step_vmin_mv=res.step_vmin_mv.astype(np.float32),
                      step_vmax_mv=res.step_vmax_mv.astype(np.float32), step_iters=it.astype(np.int16),
                      step_converged=conv, step_residual_mv=res.step_residual_mv.astype(np.float32),
                      last_ms_time=t[-2501:], last_ms_voltage=v[-2501:])        # the last 50 ms at full resolution
        _write_atomic(out / "simulation.npz", lambda f: np.savez_compressed(f, **arrays))
    summary["members"] = [{k: m[k] for k in m if k != "checkpoint_manifest"} for m in members]
    if res is not None:
        summary["act_time_ms"] = acts
    _write_atomic(out / "summary.json", lambda f: f.write((json.dumps(summary, indent=1) + "\n").encode()))
    if plan["figures"] and res is not None:
        try:
            from fml_tissue.viz.cable import run_figure
            if plan["no_reference"]:
                log(run_figure(out, reference=False))
            else:
                log(run_figure(out, plan["cable_root"] or paths.cable_root_or_none()))
        except Exception as exc:                    # the run is complete; a rerun of the sweep draws it again
            log(f"WARNING: traces.png not written ({type(exc).__name__}: {exc})")
    (out / "run.log").write_text("\n".join(lines) + "\n")
    print(f"{plan['model']} N={n} BCL {plan['bcl']:g}x{plan['nbeats']} {scheme}: status {summary['status']}"
          + (f", diverged at {summary.get('diverged_at_ms')} ms" if summary.get("diverged_at_ms") else "")
          + (f", CV {[None if c is None else round(c, 3) for c in summary.get('cv_cm_s', [])]} cm/s, captured "
             f"{captured_text(summary.get('captured'))}" if res is not None else "")
          + f", wall {wall:.1f} s", flush=True)
    return {"ok": 0, "diverged": 4}.get(summary["status"], 1)


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    from fml_tissue import networks
    try:
        plan = resolve(a)
        out = Path(paths.guard_out(a.out if a.out is not None else default_out(plan), "--out"))
        if (out / "summary.json").exists() and not a.overwrite:
            raise ConfigError(f"{out} holds a finished run (summary.json); give --overwrite or another --out")
        if out.exists() and not out.is_dir():
            raise ConfigError(f"--out {out} exists and is not a folder")
        return run(plan, out, a.overwrite)
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    except networks.ManifestMismatch as exc:
        print(f"MANIFEST MISMATCH: {exc}", file=sys.stderr, flush=True)
        return 3


if __name__ == "__main__":
    sys.exit(main())
