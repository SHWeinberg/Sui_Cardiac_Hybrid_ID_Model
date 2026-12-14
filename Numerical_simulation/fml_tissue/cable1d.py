"""numsim.py cable1d: one 1-D cable run of the example (1D_example/run.sh), written as one archive and three figures.

    numsim.py --threads 1 cable1d --out DIR [--n-cells 50] [--bcl 400] [--nbeats 5] [--stim-amp 50]
        [--stim-duration-ms 2] [--mesh 1] [--gj weak] [--inputs hj] [--memlen 50] [--seeds 1,2,3,4,5]
        [--models shipped] [--scheme implicit] [--cells 0 10 25 40] [--save-every-ms 0.02] [--overwrite]

A row of --n-cells ORd11 cells joined by the flow maps of one key (--mesh, --gj; inputs, memory and seeds as in
run1d), cell 0 paced with --stim-amp uA/uF for --stim-duration-ms at --bcl for --nbeats beats, both ends closed by
terminal patches.  The cable and every numerical setting are those of ``numsim.py run1d`` (the published 1-D runs:
h = 0.005 ms, H = 0.02 ms, implicit tolerance 1e-3 mV, fixed orientation, the fast engine), so the voltages equal
those of run1d bit for bit.  The solver also records, for the trace cells (--cells, at most 12; default 0, n/5, n/2,
4n/5), the ionic current of each cell, the cleft currents of its two discs and, at the two ends, the current into
the terminal patch, after every 0.02 ms step.

Outputs in --out (nothing else is written):
    cable1d.npz                 time_ms (T,), voltage_mv (T, n) of every cell; trace_cells (R,); iion_ua (T, R) the
                                ionic current without the stimulus (the ORd11 currents of the lateral membrane);
                                currents_ua (T, R, 15) and current_names (15,) its currents, which add up to it: the
                                14 kernel currents (iical is the Ca2+ part of the L-type current) and iicana_k, its
                                Na+ and K+ parts; cleft_left_ua, cleft_right_ua (T, R) the cleft currents of the
                                left and right disc (NaN where the cable ends), patch_ua (T, R) the current into the
                                terminal patch that closes an end (0 elsewhere), cleft_total_ua (T, R) the sum of
                                the three; stim_ua (T,) the stimulus current of cell 0; activation_ms (beats, n);
                                cv_cm_s, captured (1 / 0 / -1 = no value), cv_cells; every setting, the maps with
                                their SHA-256, the solver statistics and the run times.  Currents in uA, outward
                                positive: C dV/dt = -(I_ion + I_cleft_total + I_stim) for every cell.
    voltage_traces.png, ionic_current_traces.png, cleft_current_traces.png   the trace cells, whole run and the
                                upstroke of beat 1 (viz/cable.py cable1d_figures).

Exit status: 0 ok, 1 failed, 2 configuration error, 3 manifest mismatch, 4 the run diverged (data up to it kept).
"""
from __future__ import annotations

import argparse
import datetime
import sys
import time
from pathlib import Path

import numpy as np

from fml_tissue import paths, run1d
from fml_tissue.analysis.cable import beat_cv
from fml_tissue.cell import CURRENT_NAMES
from fml_tissue.run1d import num_text
from fml_tissue.paths import ConfigError
from fml_tissue.viz.cable import CABLE1D_FIGURES, cable1d_figures

NPZ_NAME = "cable1d.npz"
MAX_TRACE_CELLS = 12         # rows of the figures
RCG = 2.0                    # ORd11: the ionic current of a cell is Rcg * Ctot * (sum of the densities - I_stim)


def build_parser() -> argparse.ArgumentParser:
    cfg = paths.fml_config
    ap = argparse.ArgumentParser(prog="numsim.py cable1d", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("cable and pacing")
    g.add_argument("--n-cells", type=int, default=50, help="cells in the cable (default 50)")
    g.add_argument("--bcl", type=float, default=400.0, help="pacing cycle length, ms (default 400)")
    g.add_argument("--nbeats", type=int, default=5, help="paced beats (default 5)")
    g.add_argument("--stim-amp", type=float, default=50.0, help="stimulus at cell 0, uA/uF (default 50)")
    g.add_argument("--stim-duration-ms", type=float, default=2.0, help="stimulus duration, ms (default 2)")
    g = ap.add_argument_group("maps")
    g.add_argument("--mesh", type=int, choices=cfg.MESHES, default=1, help="mesh of the maps (default 1)")
    g.add_argument("--gj", choices=cfg.GJS, default="weak", help="gap-junction class (default weak = Reduced GJ)")
    g.add_argument("--inputs", choices=("hj", "nohj"), default="hj",
                   help="hj = V + h*j (gating maps, default) | nohj = V only (FEM1 maps only)")
    g.add_argument("--memlen", type=int, default=50, help="memory, steps of 0.02 ms: 50 (default), 25, 12")
    g.add_argument("--seeds", default="1,2,3,4,5",
                   help="maps per junction, their per-step mean is committed (default 1,2,3,4,5; one seed = one map)")
    g.add_argument("--models", choices=("shipped", "work"), default="shipped",
                   help="shipped = models/ (default) | work = $FML_MODEL_DIR")
    g = ap.add_argument_group("numerics")
    g.add_argument("--scheme", choices=run1d.SCHEMES, default="implicit", help="coupling scheme (default implicit)")
    g = ap.add_argument_group("output")
    g.add_argument("--cells", type=int, nargs="+", default=None,
                   help=f"trace cells, 0-based, at most {MAX_TRACE_CELLS} (default 0, n/5, n/2, 4n/5)")
    g.add_argument("--save-every-ms", type=float, default=0.02,
                   help="sampling of the archive, a multiple of 0.02 ms (default 0.02: every step)")
    g.add_argument("--out", required=True, help="output folder")
    g.add_argument("--overwrite", action="store_true", help="replace the outputs of an earlier run in --out")
    return ap


def plan_of(a) -> dict:
    """The run1d plan of these options (run1d.resolve: the same checks, maps and numerics as run1d)."""
    dataset = "cablemix120_hj" if a.inputs == "hj" else "cablemix120"
    seeds = ",".join(str(s) for s in a.seeds.replace(",", " ").split())
    argv = ["--mesh", str(a.mesh), "--gj", a.gj, "--dataset", dataset, "--memlen", str(a.memlen), "--seeds", seeds,
            "--models", a.models, "--n-cells", str(a.n_cells), "--bcl", num_text(a.bcl), "--nbeats", str(a.nbeats),
            "--stim-amp", num_text(a.stim_amp), "--stim-duration-ms", num_text(a.stim_duration_ms),
            "--scheme", a.scheme, "--save-every-ms", num_text(a.save_every_ms)]
    return run1d.resolve(run1d.build_parser().parse_args(argv))


def _disc_currents(cleft, junctions, cells):
    """(left, right) cleft currents (T, R) of the trace cells from the junction records (T, J, 2) [into A, into B]."""
    T = cleft.shape[0]
    left, right = np.full((T, len(cells)), np.nan), np.full((T, len(cells)), np.nan)
    for j, (ja, jb) in enumerate(junctions):
        for k, c in enumerate(cells):
            if jb == c:                       # the junction on the cell's left: the cell is its B side
                left[:, k] = cleft[:, j, 1]
            if ja == c:                       # the junction on the cell's right: the cell is its A side
                right[:, k] = cleft[:, j, 0]
    return left, right


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    from fml_tissue import networks
    try:
        plan = plan_of(a)
        n = plan["n_cells"]
        cells = sorted(set(a.cells) if a.cells is not None else {0, n // 5, n // 2, 4 * n // 5})
        bad = [c for c in cells if not 0 <= c < n]
        if bad:
            raise ConfigError(f"--cells: {bad} outside the cable (cells 0 to {n - 1})")
        if len(cells) > MAX_TRACE_CELLS:
            raise ConfigError(f"--cells: at most {MAX_TRACE_CELLS} trace cells (the rows of the figures), got "
                              f"{len(cells)}; the voltage of every cell is in the archive anyway")
        out = Path(paths.guard_out(a.out, "--out"))
        if out.exists() and not out.is_dir():
            raise ConfigError(f"--out {out} exists and is not a folder")
        found = [m for m in (NPZ_NAME,) + CABLE1D_FIGURES if (out / m).exists()]
        if found and not a.overwrite:
            raise ConfigError(f"{out} holds the outputs of an earlier run ({found[0]}); replace them with --overwrite "
                              "(run.sh: OVERWRITE=1) or choose another output folder")
        print(f"1-D cable: {n} cells, BCL {plan['bcl']:g} ms x {plan['nbeats']}, stimulus {plan['stim_amp']:g} uA/uF "
              f"for {plan['stim_duration_ms']:g} ms at cell 0; maps {paths.region_label(plan['mesh'], plan['gj'])}, "
              f"{plan['dataset']}_nm{plan['memlen']}, seeds {plan['seeds']}; scheme {plan['scheme']}; trace cells "
              f"{cells}; output {out}", flush=True)
        solver, members = run1d.make_solver(plan, print, record_cells=cells)
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    except networks.ManifestMismatch as exc:
        print(f"MANIFEST MISMATCH: {exc}", file=sys.stderr, flush=True)
        return 3

    import jax
    out.mkdir(parents=True, exist_ok=True)
    for m in found:
        (out / m).unlink()
    started = datetime.datetime.now().isoformat(timespec="seconds")
    t_wall = time.time()
    try:
        res = solver.run(log=print, progress_every_s=60.0, cleft_frame_stride=10 ** 9, on_divergence="stop")
    except Exception as exc:                  # e.g. a divergence in the first frame
        print(f"FAILED {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    wall = time.time() - t_wall

    # every cell is a probe: the voltage after every 0.02 ms macro step; row 0 is t = 0 (as in run1d)
    t = np.concatenate(([0.0], res.step_time_ms))
    v = np.concatenate((res.frame_voltage_mv[:1], res.probe_voltage_mv), axis=0)
    i1, i2 = plan["cv_cells"]
    cv, cap, _ = beat_cv(t, v, plan["bcl"], plan["nbeats"], i1, i2)
    status = "diverged" if res.diverged_at_ms is not None else "ok"
    rec_cells = [int(c) for c in res.record_cells]
    left, right = _disc_currents(res.record_cleft_ua, res.record_junctions, rec_cells)
    patch = res.record_patch_ua
    total = np.nan_to_num(left) + np.nan_to_num(right) + patch
    # the 14 kernel currents and the rest of I_ion, the Na+ and K+ parts of the L-type current (ICaNa + ICaK)
    currents = np.concatenate((res.record_currents_ua,
                               (res.record_iion_ua - res.record_currents_ua.sum(axis=2))[:, :, None]), axis=2)
    ctot = float(solver.P_coarse["Ctot"])
    paced = ((t % plan["bcl"]) < plan["stim_duration_ms"]) & (t < plan["nbeats"] * plan["bcl"] - 1e-9)
    stim = -RCG * ctot * plan["stim_amp"] * paced                     # outward positive (an inward current)
    stride = max(1, int(round(plan["save_every_ms"] / run1d.H_MS)))
    it, conv = res.step_iters, res.step_converged
    arrays = dict(
        time_ms=t[::stride], voltage_mv=v[::stride], trace_cells=np.asarray(rec_cells),
        iion_ua=res.record_iion_ua[::stride], currents_ua=currents[::stride],
        current_names=np.asarray(CURRENT_NAMES + ("iicana_k",)), cleft_left_ua=left[::stride],
        cleft_right_ua=right[::stride], patch_ua=patch[::stride], cleft_total_ua=total[::stride],
        stim_ua=stim[::stride], activation_ms=res.activation_ms,
        cv_cm_s=np.asarray([np.nan if c is None else c for c in cv], dtype=float),
        captured=np.asarray([-1 if c is None else int(bool(c)) for c in cap], dtype=np.int8),
        cv_cells=np.asarray([i1, i2]),
        # settings
        n_cells=n, bcl_ms=plan["bcl"], nbeats=plan["nbeats"], stim_amp_ua_per_uf=plan["stim_amp"],
        stim_duration_ms=plan["stim_duration_ms"], stim_cell=0, mesh=plan["mesh"], gj=plan["gj"],
        inputs=plan["inputs"], dataset=plan["dataset"], memlen=plan["memlen"], seeds=np.asarray(plan["seeds"]),
        models_source=plan["models_source"], scheme=plan["scheme"], implicit_solver=str(plan["implicit_solver"]),
        dt_fine_ms=plan["dt_fine_ms"], dt_fml_ms=run1d.H_MS, coupling_tol_mv=plan["coupling_tol_mv"],
        orientation=plan["orientation"], engine=plan["engine"], boundary_area_um2=plan["boundary_area_um2"],
        axial_capacitance_uf=float(solver.C), total_capacitance_uf=ctot, save_every_ms=plan["save_every_ms"],
        checkpoints=np.asarray([Path(f).name for f in plan["files"]]),
        checkpoint_sha256=np.asarray([m["sha256"] for m in members]),
        # results and run
        status=status, diverged_at_ms=np.nan if res.diverged_at_ms is None else res.diverged_at_ms,
        steps=int(it.size), trials_mean=float(it.mean()) if it.size else np.nan,
        trials_max=int(it.max()) if it.size else 0, nonconverged_steps=int((~conv).sum()),
        compile_wall_s=res.compile_wall_s, run_wall_s=res.run_wall_s, wall_s=wall, jax_version=jax.__version__,
        run_started=started)
    np.savez_compressed(out / NPZ_NAME, **arrays)

    figures = cable1d_figures(out / NPZ_NAME)
    pattern = "".join({1: "1", 0: "0"}.get(int(c), "-") for c in arrays["captured"])
    cvs = " ".join("-" if not np.isfinite(c) else f"{c:.3f}" for c in arrays["cv_cm_s"])
    print(f"status {status}{'' if res.diverged_at_ms is None else f' at {res.diverged_at_ms:g} ms'}; capture pattern "
          f"{pattern}; CV per beat (cells {i1} to {i2}) {cvs} cm/s; wall {wall:.1f} s", flush=True)
    print(f"written: {out / NPZ_NAME}" + "".join(f"\n         {f}" for f in figures), flush=True)
    return {"ok": 0, "diverged": 4}[status]


if __name__ == "__main__":
    sys.exit(main())
