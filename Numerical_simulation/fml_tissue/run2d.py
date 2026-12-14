"""2-D ORd11 tissue closed by FML cleft surrogates: the sheet driver.

A ``--nx`` x ``--ny`` Cartesian sheet, every cell joined to its left/right/up/down neighbours through an FML
junction; a disc of radius ``--radius`` (cell units, centre ``--center``, default the sheet centre) in which the
junctions use the inside maps (``--inside``, default FEM31 weak: dp/dip 50/50 nm, reduced gap junctions) while all
other junctions use the outside maps (``--outside``, default FEM1 weak: dp/dip 10/10 nm); every outer face closed by
the active terminal-disc boundary of the 1-D solver.  Each region uses one map: the map of seed ``--seed`` (default
1) of its key; the 2-D runs use no ensembles.  Figures, video and the printed output name the two regions by their
junction geometry and gap-junction class (``--region-labels``), never by a mesh number.

    numsim.py run2d                                                    # defaults (50 x 50, corner stimulus)
    numsim.py run2d --nx 20 --ny 20 --radius 4 --bcl 150 --nbeats 2    # quick test
    numsim.py run2d --scheme implicit                                  # macro-endpoint solve, h = 0.005 ms
    numsim.py run2d --seed 2                                           # the maps of seed 2
    numsim.py run2d --bcl 270 --nbeats 8 --bcl-ramp 200 4 3            # S1 train, then 4 ms shorter every 3 beats
    numsim.py run2d --bcl-schedule 270:8 230:1                         # S1-S2: one S2 230 ms after 8 S1 at 270

Numerics: ``--scheme explicit`` (default) is one predictor-corrector pass per flow-map step H = 0.02 ms: the
predictor integrates the step with the committed cleft current held, the networks at the predicted state give the
endpoint current, and the corrector integrates the step again with the linear ramp to that current.  When the
corrector moves any cell voltage by more than 5 mV from the predictor, the predictor is kept (a warning is
printed); the networks at the accepted state give the committed current.  Micro-step h = H unless
``--dt-fine-ms`` is given.  ``--scheme implicit`` is the macro-endpoint solve of the production 1-D cable,
micro-step ``--dt-fine-ms`` = 0.005 ms over the whole cycle unless given.  Both schemes commit the same current for
a given state, including the whole gap junction of the FEM port convention (``--gap-junction-share 1``) and the
optional plateau envelope (``--dv-envelope-mv``).  A non-converged implicit step is counted and reported, and the
run continues (``--fail-on-nonconvergence true`` stops it instead).

Terminal patches: every patch gets the area of the OUTSIDE network's mesh (``--boundary-area-um2 auto``,
sum(FEM_data.partition_surface) of its mesh file); a disc whose cells reach the outer faces is refused when the
inside mesh's area differs (give the area as a number to run it anyway).

Outputs (one folder per run, ``--output-dir``, default $FML_SIM_DIR/run2d/<auto name>):
tissue2d.npz (the data and every setting, one key each), region_map.png, activation_map.png,
activation_map_last_beat.png, peak_map.png, probe_traces.png, snapshots.png and tissue2d.mp4 (``--video``); the
run writes no text file: the banner, the progress and the beat analysis are printed to the console only.
``numsim.py render2d <run folder>`` rebuilds the figures and the video from the saved npz, ``numsim.py beats <run
folder>`` repeats the beat analysis that ends the printed output.

Exit status: 0 ok, 1 failed, 2 configuration error, 3 manifest mismatch, 4 stopped on divergence (everything up
to the last good frame is saved).
"""
from __future__ import annotations

import argparse
import math
import platform
import shlex
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fml_tissue import paths
from fml_tissue.cell import TissuePhysics
from fml_tissue.geometry2d import build_lattice
from fml_tissue.networks import ManifestMismatch
from fml_tissue.paths import ConfigError
from fml_tissue.runrecord import append_npz, timing_record
from fml_tissue.solver import TissueSolver
from fml_tissue.solver_fast import NET_DTYPES, FastTissueSolver
from fml_tissue.viz.render2d import geometry_record

DEFAULT_IMPLICIT_DT_FINE_MS = 0.005          # micro-step of the implicit scheme: the production 1-D setting


def _cycle_length(text: str):
    """Cycle length in ms: an int when it is a whole number (folder names keep their form), else a float."""
    x = float(text)
    return int(x) if x.is_integer() else x


def pacing_stages(args) -> list[tuple[float, int]] | None:
    """The stages (cycle length, stimuli) of --bcl-schedule or --bcl-ramp; None for uniform pacing."""
    if args.bcl_schedule is not None and args.bcl_ramp is not None:
        raise ConfigError("give --bcl-schedule or --bcl-ramp, not both")
    stages: list[tuple[float, int]] = []
    if args.bcl_schedule is not None:
        for item in args.bcl_schedule:
            try:
                bcl_text, n_text = item.split(":")
                bcl, n = _cycle_length(bcl_text), int(n_text)
            except ValueError:
                raise ConfigError(f"--bcl-schedule: {item!r} is not BCL:N") from None
            if bcl <= 0 or n < 1:
                raise ConfigError(f"--bcl-schedule: {item!r} needs a positive BCL and at least one stimulus")
            stages.append((bcl, n))
        return stages
    if args.bcl_ramp is not None:
        to, step, n = args.bcl_ramp
        n = int(round(n))
        if not (0.0 < to < args.bcl) or step <= 0.0 or n < 1:
            raise ConfigError("--bcl-ramp TO STEP N: 0 < TO < --bcl, STEP > 0 and N >= 1 are required")
        stages.append((args.bcl, args.nbeats))
        bcl = float(args.bcl)
        while bcl - step > to + 1.0e-9:
            bcl -= step
            stages.append((_cycle_length(f"{bcl:.6f}"), n))
        stages.append((_cycle_length(f"{bcl - step:.6f}"), n))       # the first BCL at or below TO
        return stages
    return None


def stage_onsets(stages, bcl, nbeats):
    """(stimulus onsets, total length) of the protocol; ``stages`` None = ``nbeats`` stimuli every ``bcl``."""
    if stages is None:
        return None, float(bcl) * int(nbeats)
    cycles = np.concatenate([np.full(n, float(b)) for b, n in stages])
    onsets = np.concatenate(([0.0], np.cumsum(cycles)[:-1]))
    return onsets, float(cycles.sum())


def stage_text(stages) -> str:
    return " ".join(f"{b:g}:{n}" for b, n in stages)


def parse_bool(value: str) -> bool:
    v = value.strip().lower()
    if v not in ("true", "false"):
        raise argparse.ArgumentTypeError("expected true or false")
    return v == "true"


def resolve_dt_fine(scheme: str, value) -> float | None:
    """Micro-step h in ms: 'auto' = 0.005 for the implicit scheme and H (None) for explicit; else the number given."""
    if value is None or (isinstance(value, str) and value.strip().lower() == "auto"):
        return DEFAULT_IMPLICIT_DT_FINE_MS if scheme == "implicit" else None
    try:
        h = float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"--dt-fine-ms must be 'auto' or a number of ms, got {value!r}") from None
    if not (h > 0.0 and math.isfinite(h)):
        raise ConfigError(f"--dt-fine-ms must be positive, got {value!r}")
    return h


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="numsim.py run2d", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    g = p.add_argument_group("tissue")
    g.add_argument("--nx", type=int, default=50, help="cells along x (columns)")
    g.add_argument("--ny", type=int, default=50, help="cells along y (rows)")
    g.add_argument("--radius", type=float, default=10.0, help="radius of the disc (junctions of --inside), cell units")
    g.add_argument("--center", type=float, nargs=2, default=None, metavar=("CX", "CY"),
                   help="disc centre in cell units (default: sheet centre)")
    g.add_argument("--band", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="replace the disc by a diagonal strip: the second network on the cells with "
                        "LO <= column + row <= HI (a band across the path of a wave from the corner)")
    g.add_argument("--junction-rule", choices=("both", "either"), default="both",
                   help="a junction belongs to the disc (--inside maps) when both / either of its cells intersect "
                        "the disc")
    g.add_argument("--lattice", choices=("fml4", "fiber"), default="fml4",
                   help="fml4: every connection is an FML junction (default, with --disc-share half); "
                        "fiber: rows are fibres with FML discs left/right and gap-junction resistors up/down")
    g.add_argument("--disc-share", choices=("half", "full"), default="half",
                   help="fml4 lattice: half = each of the four connections is half a disc (junction currents x 0.5, "
                        "terminal patches loc/4) so a cell owns two discs' worth of channels like the 1-D cable; "
                        "full = raw network currents on all four connections (double-counts the disc channels: "
                        "peaks ~150 mV, prolonged plateau).  Sets --junction-scale/--port-count.")
    g.add_argument("--g-lat-ms", type=float, default=1.5e-5,
                   help="fiber lattice: gap-junction conductance between vertically adjacent cells, mS "
                        "(1.5e-5 gives a transverse speed of ~10 cm/s, about half the longitudinal speed of a "
                        "fibre; propagation fails below ~5e-6, 4e-5 makes it isotropic)")
    g.add_argument("--junction-orientation", choices=("leading", "fixed"), default="leading",
                   help="leading: evaluate every FML junction with its leading cell in the network's 'left' slot "
                        "(the networks only saw left-first activations in training); fixed: always cell A first")
    g.add_argument("--orientation-threshold-mv", type=float, default=-80.0,
                   help="the leading cell is decided when either cell of a junction first exceeds this voltage "
                        "(a few mV above the -88 mV rest; -60 biases conduction by ~15 %% on the fibre lattice)")
    g.add_argument("--orientation-tie-mv", type=float, default=1.0e-6,
                   help="two cells that leave rest together (voltages closer than this) have no leading cell: "
                        "the junction keeps its orientation instead of letting rounding decide")
    g = p.add_argument_group("pacing")
    g.add_argument("--bcl", type=_cycle_length, default=250,
                   help="cycle length, ms; a fraction such as 216.4 is allowed if BCL x NBEATS is a whole "
                        "number of frames")
    g.add_argument("--nbeats", type=int, default=10)
    g.add_argument("--bcl-schedule", nargs="+", default=None, metavar="BCL:N",
                   help="pacing protocol with changing cycle length, as stages BCL:N (N stimuli, each BCL ms "
                        "after the previous one), e.g. '270:8 230:1' = an S1 train of 8 at 270 ms and one S2 "
                        "230 ms after the last S1; replaces --bcl/--nbeats (the first stage's BCL names the run)")
    g.add_argument("--bcl-ramp", nargs=3, type=float, default=None, metavar=("TO", "STEP", "N"),
                   help="after the S1 train --bcl x --nbeats, shorten the cycle length by STEP ms every N beats "
                        "down to TO ms (the last stage is the first BCL <= TO); a shorthand for --bcl-schedule")
    g.add_argument("--stim", choices=("left-edge", "bottom-edge", "corner", "center", "cell0", "none"),
                   default="corner",
                   help="stimulated cells (center = a block on the disc centre, i.e. on cells of disc junctions: "
                        "a direct stimulus on disc cells can drive a surrogate outside its training range)")
    g.add_argument("--stim-block", type=int, default=3, help="corner/center stimuli are block x block cells")
    g.add_argument("--stim-amp", type=float, default=25.0,
                   help="uA/uF (1-D cable: 50). 25 keeps the stimulated block near +100 mV like the cable's "
                        "stimulated cell; 50 drives a 2-D block to ~130 mV, outside the networks' training range")
    g.add_argument("--stim-duration-ms", type=float, default=2.0)
    g = p.add_argument_group("numerics")
    g.add_argument("--scheme", choices=("explicit", "implicit"), default="explicit",
                   help="explicit (default) = one predictor-corrector pass per flow-map step: the committed cleft "
                        "current held over the step, then the step again with the ramp to the networks' current at "
                        "the predicted state (the predictor is kept when the correction exceeds 5 mV); implicit = "
                        "macro-endpoint solve, the production 1-D scheme")
    g.add_argument("--engine", choices=("fast", "reference"), default="fast",
                   help="fast = fml_tissue/solver_fast.py (same scheme and results to rounding, restructured for "
                        "speed); reference = fml_tissue/solver.py")
    g.add_argument("--implicit-solver", choices=("linearized", "picard"), default="linearized",
                   help="implicit endpoint iteration: linearized uses the network's voltage Jacobian; picard uses "
                        "no derivatives (fast engine)")
    g.add_argument("--net-precision", choices=tuple(NET_DTYPES), default="fp64",
                   help="fp64 (default) or mixed: history buffers, network weights and GEMMs in float32, the cells "
                        "in float64 (fast engine; the 'mixed' preset of the 3-D GPU engine)")
    g.add_argument("--picard-relax", type=float, default=1.0,
                   help="picard: initial relaxation; halved on residual growth down to --coupling-min-relax")
    g.add_argument("--coupling-iters", type=int, default=300, help="implicit: maximum trials per macro step")
    g.add_argument("--coupling-tol-mv", type=float, default=1.0e-3, help="implicit: endpoint tolerance, max-norm")
    g.add_argument("--coupling-relax", type=float, default=0.5,
                   help="linearized: initial relaxation for the fallback fixed-point update")
    g.add_argument("--coupling-min-relax", type=float, default=1.0e-3)
    g.add_argument("--line-search-max", type=int, default=10, help="linearized: backtracking halvings")
    g.add_argument("--fail-on-nonconvergence", type=parse_bool, default=False,
                   help="false (default): a non-converged implicit step is counted, reported and the run "
                        "continues (production behaviour); true: stop the run")
    g.add_argument("--linear-solver", choices=("auto", "dense", "gmres"), default="auto",
                   help="linearized implicit system: dense LU (auto for <= 100 cells) or GMRES matvec")
    g.add_argument("--dt-fml", type=float, default=0.02, help="flow-map clock H, ms (fixed by the checkpoints)")
    g.add_argument("--dt-fine-ms", default="auto",
                   help="electrical micro-step h, ms; auto = 0.005 for the implicit scheme (the production 1-D "
                        "setting) and H = 0.02 for explicit")
    g.add_argument("--adaptive-dt", type=parse_bool, default=False,
                   help="true: --dt-fine-ms only during --fine-window-ms after each stimulus, H elsewhere; "
                        "false (default): --dt-fine-ms over the whole cycle")
    g.add_argument("--fine-window-ms", type=float, default=50.0)
    g.add_argument("--terminal-boundary", type=parse_bool, default=True,
                   help="close every outer face with an active terminal-disc patch")
    g.add_argument("--boundary-area-um2", default="auto",
                   help="terminal patch area, um^2; auto = sum(FEM_data.partition_surface) of the outside "
                        "network's mesh (refused when cells of the disc own patches and the inside mesh's area "
                        "differs); a number is used for every patch")
    g.add_argument("--rho-myo-kohm-um", type=float, default=1500.0)
    g.add_argument("--activation-threshold-mv", type=float, default=0.0)
    g.add_argument("--disc-fraction", type=float, default=None,
                   help="share s of a full disc that one connection carries: junction currents x s, terminal patches "
                        "loc * s / 2 (overrides --disc-share; 0.5 = half, 1 = full)")
    g.add_argument("--channel-budget", choices=("reduce", "conserve"), default="reduce",
                   help="with --disc-fraction s: reduce = the lateral membrane keeps 1 - loc, so the cell has "
                        "1 - loc + 2 s loc of every localised current; conserve = the lateral membrane carries "
                        "1 - 2 s loc, so the number of channels of the cell is unchanged")
    g.add_argument("--gap-junction-share", type=float, default=None,
                   help="share of the gap-junction current of a connection; default: the same as the disc share "
                        "(the whole junction current is scaled).  1 with --disc-fraction 0.5 is the convention of the "
                        "FEM model with four ports per cell: channels of a disc face halved, gap junctions full "
                        "(both schemes)")
    g.add_argument("--dump-state-at-ms", type=float, nargs="*", default=None, metavar="T",
                   help="write the complete solver state at these times (rounded to a frame) to state_t<T>.npz in "
                        "the output folder, for --replay-state")
    g.add_argument("--replay-state", type=Path, default=None,
                   help="instead of a run: load this state (same sheet, models and options) and advance "
                        "--replay-ms one macro step at a time; writes replay.npz (no figures)")
    g.add_argument("--replay-ms", type=float, default=10.0)
    g.add_argument("--replay-hook", type=Path, default=None,
                   help="python file defining analyse(solver, graph, replay, args); called after the replay with the "
                        "end state in replay['carry'] (diagnostics)")
    g.add_argument("--replay-cells", type=int, nargs="*", default=None, metavar="IX IY",
                   help="cells whose voltage and junctions the replay records (column row pairs)")
    g.add_argument("--dv-envelope-mv", type=float, default=None,
                   help="plateau envelope of the networks' voltage inputs: where 100 h j < --dv-envelope-hj in both "
                        "cells, the networks see at most this difference between the two voltages and the rest "
                        "drives an ohmic gap-junction current (both schemes; off by default)")
    g.add_argument("--dv-envelope-hj", type=float, default=0.5)
    g.add_argument("--dv-envelope-after-ms", type=float, default=0.0,
                   help="the envelope acts only once both cells crossed 0 mV more than this long ago (0 = as soon as "
                        "both are activated; < 0 = no activation condition, sodium inactivation alone)")
    g.add_argument("--stop-pacing-after-beat", type=int, default=None, metavar="K",
                   help="deliver only the first K stimuli; the rest of the run (to --nbeats x --bcl) is unpaced, "
                        "to see whether activity sustains itself (reentry)")
    g.add_argument("--fml-output-scale", type=float, default=1.0,
                   help="extra factor on the whole junction current (disc membrane and gap junction) entering the "
                        "cell KCL, on top of the disc and gap-junction shares; the networks' input history keeps "
                        "their raw outputs.  1 = unchanged")
    g.add_argument("--na-availability-scale", type=float, default=1.0,
                   help="factor on the sodium availability h j that the junction networks see (1 = the cell's "
                        "own gates; c < 1 = a disc with the fraction c of its sodium channels)")
    g.add_argument("--junction-scale", type=float, default=None,
                   help="multiplier on every junction's two currents before the cell KCL; default from --disc-share "
                        "(half: 0.5, full: 1) and 1 for the fibre lattice")
    g.add_argument("--port-count", type=float, default=None,
                   help="disc share of one terminal patch is loc/port-count; default from --disc-share "
                        "(half: 4, full: 2) and 2 for the fibre lattice")
    g.add_argument("--input-clamp-mv", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="clamp the network's voltage inputs; off by default")
    g.add_argument("--fail-on-bounds", type=parse_bool, default=True,
                   help="with --on-divergence raise: stop when V leaves the hard bounds (false: warn and continue)")
    g.add_argument("--voltage-floor-mv", type=float, default=-150.0)
    g.add_argument("--voltage-ceiling-mv", type=float, default=300.0,
                   help="hard divergence guard (default 300 mV, as in the 1-D runs): a disc surrogate's bounded "
                        "upstroke excursion can reach ~170 mV on the 4-neighbour sheet, while a real blow-up runs "
                        "away by orders of magnitude within a few ms")
    g.add_argument("--until-ms", type=float, default=None,
                   help="stop after this much simulated time (whole frames; the rest of the protocol is not run)")
    g = p.add_argument_group("models (one map per region; names from FML/config.py)")
    paths.add_region_model_args(g)
    g.add_argument("--region-labels", nargs=2, default=None, metavar=("OUTSIDE", "DISC"),
                   help="text written into the two regions in figures, video and printed output (default, or "
                        "'auto' 'auto': the junction geometry and gap-junction class of each region's maps, e.g. "
                        "'dp/dip 10/10 nm, Reduced GJ'); a mesh name is refused")
    g = p.add_argument_group("output")
    g.add_argument("--output-dir", type=Path, default=None,
                   help="default $FML_SIM_DIR/run2d/<nx>x<ny>_r<radius>_BCL<bcl>_nb<n>_<stim>_<scheme>_<stamp> "
                        "($FML_SIM_DIR defaults to Numerical_simulation/runs)")
    g.add_argument("--frame-every-ms", type=float, default=1.0, help="voltage frame spacing (video and npz)")
    g.add_argument("--frames-float32", action="store_true",
                   help="store the voltage frames in single precision (half the file size; the solver is unchanged)")
    g.add_argument("--frames-float16", action="store_true",
                   help="store the voltage frames in half precision (0.03 mV steps near 50 mV; a quarter of the size)")
    g.add_argument("--cleft-frame-every-ms", type=float, default=1.0,
                   help="spacing of the stored junction-current frames (npz only)")
    g.add_argument("--probes", type=int, nargs="*", default=None, metavar="IX IY",
                   help="probe cells as column/row pairs; default 4 cells on the middle row")
    g.add_argument("--video", type=parse_bool, default=True)
    g.add_argument("--video-fps", type=int, default=30)
    g.add_argument("--video-every-ms", type=float, default=1.0,
                   help="simulated time per video frame, the same for the whole video (rounded to a multiple of "
                        "--frame-every-ms); 1 ms at 30 fps plays 30 ms of activity per second")
    g.add_argument("--video-dense-window-ms", type=float, default=0.0,
                   help="0 = uniform video (default); > 0 = two-rate video: after each stimulus show every frame "
                        "for this long ...")
    g.add_argument("--video-sparse-every-ms", type=float, default=4.0,
                   help="... then one frame per this interval (two-rate video only)")
    g.add_argument("--figures", type=parse_bool, default=True)
    g.add_argument("--analyze", type=parse_bool, default=True,
                   help="after the figures: beat-by-beat analysis (numsim.py beats), printed")
    g.add_argument("--margin", type=parse_bool, default=False,
                   help="also print the conduction margin of every beat (numsim.py margin)")
    g.add_argument("--progress-every-s", type=float, default=5.0)
    g.add_argument("--on-divergence", choices=("stop", "raise"), default="stop",
                   help="stop: when the voltage leaves the hard bounds or is not finite, end the run at the last "
                        "complete frame, save everything computed so far and exit with status 4; "
                        "raise: abort without saving (--fail-on-bounds decides about the bounds)")
    return p


def default_probes(nx: int, ny: int, radius: float, center) -> list[tuple[int, int]]:
    cx, cy = (nx / 2.0, ny / 2.0) if center is None else center
    row = int(min(ny - 1, max(0, np.floor(cy))))
    xs = [cx - radius - max(2.0, 0.35 * (cx - radius)), cx - 0.5 * radius, cx,
          cx + radius + max(2.0, 0.35 * (nx - cx - radius))]
    cols = sorted({int(min(nx - 1, max(0, np.floor(x)))) for x in xs})
    return [(c, row) for c in cols]


def geometry_args(args) -> dict:
    return {"nx": args.nx, "ny": args.ny, "radius": args.radius, "center": args.center,
            "junction_rule": args.junction_rule, "stimulus": args.stim, "stimulus_block": args.stim_block,
            "boundary_faces": "all", "lateral": "ohmic" if args.lattice == "fiber" else "fml",
            "band": args.band}


# ------------------------------------------------------------------ the two regions' maps (shared with run3d)
def models_record(info: dict) -> dict:
    """Provenance of the two regions' maps as archive keys, one key each (tissue2d.npz / tissue3d.npz)."""
    rec = {}
    for region in paths.REGIONS:
        r = info[region]
        rec[f"{region}_checkpoints"] = np.asarray(r["names"])
        rec[f"{region}_sha256"] = np.asarray(r["sha256"])
        rec[f"{region}_seeds"] = np.asarray(r["seeds"] if r["seeds"] else [], dtype=np.int64)
        rec[f"{region}_mesh"] = int(r["mesh"])
        rec[f"{region}_gj"] = str(r["gj"])
        rec[f"{region}_ensemble_size"] = int(r["ensemble_size"])
        rec[f"{region}_manifests_ok"] = bool(r["manifests_ok"])
    first = info["outside"]
    rec["dataset"] = "" if first["dataset"] is None else str(first["dataset"])
    rec["memlen"] = -1 if first["memlen"] is None else int(first["memlen"])
    rec["models_source"] = str(first["models_source"])
    rec["manifests_ok"] = bool(info["outside"]["manifests_ok"] and info["inside"]["manifests_ok"])
    return rec


def models_text(region_info: dict) -> str:
    """One line on a region's maps: one map and its seed (an ensemble: size and seeds), data set and memory, where
    they were read."""
    r = region_info
    k = int(r["ensemble_size"])
    what = "1 map" if k == 1 else f"{k}-map ensemble"
    seeds = "" if not r["seeds"] else f" (seed{'s' if k > 1 else ''} {' '.join(str(s) for s in r['seeds'])})"
    group = "" if r["dataset"] is None else f", {r['dataset']}_nm{r['memlen']}"
    source = {"shipped": "shipped models/", "work": "FML_MODEL_DIR", "paths": "checkpoints given by path"}.get(
        r["models_source"], r["models_source"])
    return f"{what}{seeds}{group}, {source}"


def models_banner(info: dict, models: dict, names: tuple[str, str] = ("outside", "inside")) -> list[str]:
    """Banner lines of both regions: label, map and seed, checkpoint files, rest bias and drift of the network (of
    the merged network of an ensemble)."""
    lines = []
    for region, title in zip(paths.REGIONS, names, strict=True):
        r, m = info[region], models[region]
        lines.append(f"{title + ' maps':16s}: {r['label']}: {models_text(r)}")
        for name in r["names"]:
            lines.append(f"{'':16s}  {name}")
        lines.append(f"{'':16s}  rest bias {np.asarray(m.rest_bias).tolist()} uA, drift "
                     f"{m.rest_drift_mv_per_ms:+.4f} mV/ms" + (" (ensemble mean)" if r["ensemble_size"] > 1 else "")
                     + ("" if r["manifests_ok"] else "; NOT every member matches a training manifest"))
    return lines


# ------------------------------------------------------------------ driver
def prepare(args) -> SimpleNamespace:
    """Every check and every object of the run, before anything is written: options, output folder, sheet, maps,
    terminal-patch area, physics and solver.  ConfigError / ManifestMismatch on a configuration problem."""
    if args.implicit_solver == "picard" and (args.engine != "fast" or args.scheme != "implicit"):
        raise ConfigError("--implicit-solver picard requires --engine fast --scheme implicit")
    if args.bcl <= 0 or args.nbeats <= 0:
        raise ConfigError("--bcl and --nbeats must be positive")
    stages = pacing_stages(args)                  # None: uniform pacing (--bcl x --nbeats)
    if stages is not None:
        args.bcl, args.nbeats = stages[0][0], sum(n for _, n in stages)
    stim_onsets, protocol_total = stage_onsets(stages, args.bcl, args.nbeats)
    if args.lattice == "fml4":
        default_scale, default_ports = (0.5, 4) if args.disc_share == "half" else (1.0, 2)
    else:
        default_scale, default_ports = 1.0, 2
    axial_disc_scale = 1.0
    if args.disc_fraction is not None:
        if not (0.0 < args.disc_fraction <= 1.0):
            raise ConfigError("--disc-fraction must lie in (0, 1]")
        default_scale, default_ports = args.disc_fraction, 2.0 / args.disc_fraction
        if args.channel_budget == "conserve":
            axial_disc_scale = 2.0 * args.disc_fraction
    if args.junction_scale is None:
        args.junction_scale = default_scale
    if args.port_count is None:
        args.port_count = default_ports
    for name in ("frame_every_ms", "cleft_frame_every_ms", "video_fps", "video_every_ms",
                 "video_sparse_every_ms", "stim_block", "port_count"):
        if not (getattr(args, name) > 0 and np.isfinite(getattr(args, name))):
            raise ConfigError(f"--{name.replace('_', '-')} must be positive and finite")
    if not (args.video_dense_window_ms >= 0 and np.isfinite(args.video_dense_window_ms)):
        raise ConfigError("--video-dense-window-ms must be finite and not negative")
    if args.cleft_frame_every_ms + 1e-12 < args.frame_every_ms:
        raise ConfigError("--cleft-frame-every-ms must be at least --frame-every-ms")
    if args.dv_envelope_mv is not None and not args.dv_envelope_mv > 0.0:
        raise ConfigError("--dv-envelope-mv must be positive (leave it out to switch the envelope off)")
    if args.frames_float16 and args.frames_float32:
        raise ConfigError("give --frames-float16 or --frames-float32, not both")
    dt_fine = resolve_dt_fine(args.scheme, args.dt_fine_ms)

    # output folder
    if args.output_dir is None:
        if args.replay_state is not None:
            raise ConfigError("--replay-state needs --output-dir (the folder of the run whose state is replayed)")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out = Path(paths.sim_root()) / "run2d" / (
            f"{args.nx}x{args.ny}_r{args.radius:g}_BCL{args.bcl}_nb{args.nbeats}_{args.stim}_{args.scheme}_{stamp}")
    else:
        out = Path(args.output_dir)
    out = Path(paths.guard_out(out, "--output-dir"))

    graph = build_lattice(**geometry_args(args))
    load_messages: list[str] = []
    outside, inside, info = paths.load_region_models(args, log=load_messages.append)
    given = ["auto", "auto"] if args.region_labels is None else [str(x) for x in args.region_labels]
    labels = [info[region]["label"] if text.strip().lower() == "auto" else text
              for region, text in zip(paths.REGIONS, given, strict=True)]
    if any("fem" in x.lower() for x in labels):
        raise ConfigError(f"--region-labels {labels}: a region label must not name a mesh (use the junction "
                          "geometry, e.g. 'dp/dip 10/10 nm')")
    boundary_area, boundary_source = paths.boundary_area(graph, info["outside"]["mesh"], info["inside"]["mesh"],
                                                         args.boundary_area_um2)
    physics = TissuePhysics(rho_myo_kohm_um=args.rho_myo_kohm_um, boundary_area_um2=boundary_area,
                            terminal_boundary=args.terminal_boundary, boundary_port_count=args.port_count,
                            junction_scale=args.junction_scale, axial_disc_scale=axial_disc_scale,
                            gap_junction_scale=args.gap_junction_share, fml_output_scale=args.fml_output_scale)
    gap_share = args.junction_scale if args.gap_junction_share is None else args.gap_junction_share
    try:
        budget = physics.channel_budget(4)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None

    if args.probes:
        if len(args.probes) % 2:
            raise ConfigError("--probes takes column/row pairs")
        probes = [(args.probes[i], args.probes[i + 1]) for i in range(0, len(args.probes), 2)]
    else:
        probes = default_probes(args.nx, args.ny, args.radius, args.center)
        if args.band is not None:                          # along the diagonal: before, in and behind the band
            lo, hi = args.band
            far = args.nx + args.ny - 2
            ks = [lo / 4.0, lo / 2.0 + 1.0, (lo + hi) / 4.0, hi / 2.0 - 1.0, (hi + far) / 4.0]
            probes = sorted({(int(k), int(k)) for k in ks if 0 <= int(k) < min(args.nx, args.ny)})
    try:
        probe_cells = [graph.cell_index(ix, iy) for ix, iy in probes]
    except (IndexError, ValueError) as exc:
        raise ConfigError(f"--probes: {exc}") from None

    if args.engine != "fast" and args.net_precision != "fp64":
        raise ConfigError("--net-precision mixed needs the fast engine (--engine fast)")
    fast_options = (dict(implicit_solver=args.implicit_solver, picard_relax=args.picard_relax,
                         net_precision=args.net_precision)
                    if args.engine == "fast" else {})
    try:
        solver = (FastTissueSolver if args.engine == "fast" else TissueSolver)(
            graph, outside, inside, physics, bcl_ms=float(args.bcl), nbeats=args.nbeats, dt_fml_ms=args.dt_fml,
            dt_fine_ms=dt_fine, adaptive_dt=args.adaptive_dt,
            fine_window_ms=min(args.fine_window_ms, float(args.bcl),
                               *(float(b) for b, _ in (stages or []))),
            stim_onsets_ms=stim_onsets, total_ms=protocol_total if stages is not None else None,
            scheme=args.scheme, stim_amp=args.stim_amp, stim_duration_ms=args.stim_duration_ms,
            activation_threshold_mv=args.activation_threshold_mv,
            probe_cells=probe_cells, frame_every_ms=args.frame_every_ms, input_clamp_mv=args.input_clamp_mv,
            fail_on_bounds=args.fail_on_bounds, voltage_floor_mv=args.voltage_floor_mv,
            voltage_ceiling_mv=args.voltage_ceiling_mv, coupling_iters=args.coupling_iters,
            coupling_tol_mv=args.coupling_tol_mv, coupling_relax=args.coupling_relax,
            coupling_min_relax=args.coupling_min_relax, line_search_max=args.line_search_max,
            fail_on_nonconvergence=args.fail_on_nonconvergence, linear_solver=args.linear_solver,
            g_lat_ms=args.g_lat_ms, orientation=args.junction_orientation,
            orientation_threshold_mv=args.orientation_threshold_mv, orientation_tie_mv=args.orientation_tie_mv,
            na_availability_scale=args.na_availability_scale,
            dv_envelope_mv=args.dv_envelope_mv, dv_envelope_hj=args.dv_envelope_hj,
            dv_envelope_after_ms=args.dv_envelope_after_ms,
            stop_pacing_after_beat=args.stop_pacing_after_beat, **fast_options,
        )
    except (ValueError, IndexError) as exc:
        raise ConfigError(f"solver options: {exc}") from None
    max_frames = None
    if args.until_ms is not None:
        frame_ms = solver.steps_per_frame * args.dt_fml
        max_frames = int(math.floor(args.until_ms / frame_ms + 1e-9))
        if max_frames < 1:
            raise ConfigError(f"--until-ms {args.until_ms:g} is shorter than one frame ({frame_ms:g} ms)")
        max_frames = min(max_frames, solver.n_frames)
    return SimpleNamespace(out=out, graph=graph, outside=outside, inside=inside, info=info, labels=labels,
                           boundary_area=boundary_area, boundary_source=boundary_source, physics=physics,
                           gap_share=gap_share, budget=budget, probes=probes, solver=solver,
                           axial_disc_scale=axial_disc_scale, load_messages=load_messages, max_frames=max_frames,
                           stages=stages, stim_onsets=stim_onsets, protocol_total=protocol_total)


def main(argv: list[str] | None = None) -> int:
    program_start = time.perf_counter()
    run_started = time.strftime("%Y-%m-%d %H:%M:%S")
    args = build_parser().parse_args(argv)
    try:
        setup = prepare(args)
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    except ManifestMismatch as exc:
        print(f"MANIFEST MISMATCH: {exc}", file=sys.stderr, flush=True)
        return 3
    out = setup.out
    out.mkdir(parents=True, exist_ok=True)
    return run(args, setup, program_start, run_started)


def run(args, setup, program_start: float, run_started: str) -> int:
    out, graph, solver, physics = setup.out, setup.graph, setup.solver, setup.physics
    info, labels, budget = setup.info, setup.labels, setup.budget
    stim_in_disc = int(np.count_nonzero(graph.stim_mask & graph.in_circle))
    from fml_tissue.viz import video2d as _video2d
    _video2d.set_region_labels(*labels)

    cleft_stride = max(1, int(round(args.cleft_frame_every_ms / args.frame_every_ms)))
    print("=" * 76)
    print("ORd11 + FML 2-D tissue")
    print(f"command         : numsim.py run2d {shlex.join(sys.argv[1:])}")
    print(f"started         : {run_started}")
    print(graph.describe())
    for line in models_banner(info, {"outside": setup.outside, "inside": setup.inside}, ("outside", "disc")):
        print(line)
    print(f"region labels   : outside '{labels[0]}', disc '{labels[1]}'")
    for msg in setup.load_messages:
        print(f"                  {msg}")
    print(f"engine          : {args.engine}"
          + (f", ionic kernel {solver.kernel_name}" if args.engine == "fast" else "")
          + (", networks in float32 (histories, weights, GEMMs; cells float64)"
             if args.net_precision == "mixed" else ""))
    print(f"scheme          : {args.scheme}, H = {args.dt_fml:g} ms, h = {solver.dt_fine_ms:g} ms"
          + (f" in the first {solver.fine_window_ms:g} ms of each cycle, H elsewhere" if solver.adaptive_dt
             else " over the whole cycle"))
    if args.scheme == "implicit":
        print(f"implicit        : {args.implicit_solver}, tol {args.coupling_tol_mv:g} mV (max-norm), "
              f"<= {args.coupling_iters} trials; non-converged steps "
              + ("stop the run" if args.fail_on_nonconvergence else "are counted and the run continues"))
        if args.implicit_solver == "picard":
            print(f"                  no Jacobian or linear solve, relaxation {args.picard_relax:g} "
                  "(halved after residual growth)")
        else:
            print(f"                  {solver.linear_solver} linear solve, {args.line_search_max} "
                  "backtracking halvings")
    print("pacing          : "
          + (f"BCL {args.bcl} ms x {args.nbeats}" if setup.stages is None else
             f"{args.nbeats} stimuli in {len(setup.stages)} stages BCL:N = {stage_text(setup.stages)} "
             f"({setup.protocol_total:g} ms)")
          + f", stimulus {args.stim} ({args.stim_amp:g} uA/uF, {args.stim_duration_ms:g} ms)"
          + (f", pacing stops after beat {args.stop_pacing_after_beat}"
             if args.stop_pacing_after_beat is not None else "")
          + (f"; run cut at {setup.max_frames * solver.steps_per_frame * args.dt_fml:g} ms (--until-ms)"
             if setup.max_frames is not None else ""))
    if stim_in_disc:
        print(f"WARNING: {stim_in_disc} stimulated cell(s) lie inside the disc: a direct stimulus on cells of disc "
              "junctions can drive a surrogate outside its training range; let the wave enter the disc by "
              "conduction instead (e.g. --stim left-edge or --stim corner).", flush=True)
    print(f"cell            : C_ax = {physics.axial_capacitance_uf:.6e} uF, gmyo = {physics.gmyo_ms:.6e} mS")
    print(f"channel budget  : INa of an interior cell = {budget['axial'][0]:.3f} lateral + {budget['discs'][0]:.3f} "
          f"discs = {budget['total'][0]:.3f}; ICaL {budget['total'][3]:.3f}; IK1 {budget['total'][6]:.3f}; "
          f"sodium availability seen by the junctions x {args.na_availability_scale:g}; "
          f"gap-junction share per connection {setup.gap_share:g}")
    print(f"junction current: x {args.junction_scale:g} into the cell KCL"
          + (f", then x {args.fml_output_scale:g} (network output factor)" if args.fml_output_scale != 1.0 else "")
          + (f"; plateau envelope {args.dv_envelope_mv:g} mV (100 h j < {args.dv_envelope_hj:g}, "
             + (f"> {args.dv_envelope_after_ms:g} ms after activation)" if args.dv_envelope_after_ms >= 0.0
                else "no activation condition)")
             if args.dv_envelope_mv is not None else "")
          + (" (share of a full disc per connection)" if args.lattice == "fml4" else "")
          + (f", network voltage inputs clamped to {args.input_clamp_mv} mV" if args.input_clamp_mv else ""))
    left_slot = (f"the cell that first exceeds {args.orientation_threshold_mv:g} mV"
                 if args.junction_orientation == "leading" else "always cell A")
    print(f"orientation     : {args.junction_orientation} (network's left slot = {left_slot})")
    if args.lattice == "fiber":
        print(f"lateral coupling: {graph.n_lateral} gap-junction resistors, g_lat = {args.g_lat_ms:g} mS "
              f"(forward-Euler stability margin {solver.lateral_stability_margin:.2f} of 2)")
    print(f"boundary        : {'on' if args.terminal_boundary else 'off'}, area {setup.boundary_area:.6f} um^2 "
          f"({setup.boundary_source}), C_b = {physics.boundary_capacitance_uf:.6e} uF, "
          f"patch f_I = loc/{args.port_count}")
    print(f"hard bounds     : [{args.voltage_floor_mv:g}, {args.voltage_ceiling_mv:g}] mV "
          + ("(outside: the run is stopped and saved up to that time)" if args.on_divergence == "stop"
             else f"({'stop without saving' if args.fail_on_bounds else 'warn'})"))
    print(f"probes          : {setup.probes}")
    print(f"output          : {out}")
    print("=" * 76, flush=True)

    if args.replay_state is not None:
        carry, frame = solver.load_state(args.replay_state)
        pairs = args.replay_cells or []
        if len(pairs) % 2:
            raise ConfigError("--replay-cells takes column row pairs")
        cells = [int(np.nonzero((graph.cell_ix == pairs[i]) & (graph.cell_iy == pairs[i + 1]))[0][0])
                 for i in range(0, len(pairs), 2)]
        n = int(round(args.replay_ms / args.dt_fml))
        print(f"replay: {n} macro steps from frame {frame} (t = {frame * solver.steps_per_frame * args.dt_fml:g} ms), "
              f"cells {list(zip(pairs[0::2], pairs[1::2], strict=True))}", flush=True)
        rep = solver.replay(carry, frame, n, cells, log=lambda *a: print(*a, flush=True))
        if args.replay_hook is not None:
            import importlib.util
            spec = importlib.util.spec_from_file_location("replay_hook", args.replay_hook)
            hook = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(hook)
            hook.analyse(solver, graph, rep, args)
        rep.pop("carry")
        np.savez_compressed(out / "replay.npz", **rep, cell_ix=graph.cell_ix, cell_iy=graph.cell_iy)
        print(f"replay: t {rep['t'][0]:.2f} .. {rep['t'][-1]:.2f} ms, V max {rep['vmax'].max():.1f} mV -> "
              f"{out / 'replay.npz'}", flush=True)
        return 0
    dump = None
    if args.dump_state_at_ms:
        frame_ms = solver.steps_per_frame * args.dt_fml
        dump = {int(round(t / frame_ms)): str(out / f"state_t{t:g}.npz") for t in args.dump_state_at_ms}
    result = solver.run(log=lambda *a: print(*a, flush=True), progress_every_s=args.progress_every_s,
                        cleft_frame_stride=cleft_stride, on_divergence=args.on_divergence, dump_frames=dump,
                        max_frames=setup.max_frames)
    steps_done = int(result.step_time_ms.size)
    completed_ms = float(result.frame_time_ms[-1])

    # ------------------------------------------------------------- save data
    # the run time and every setting are stored with the data, one key each (see runrecord.py for the timing
    # keys); the geometry as geom_* keys, read back by viz/render2d.py
    timing = timing_record(result.run_wall_s, result.compile_wall_s, steps_done, args.dt_fml)
    none_pair = np.full(2, np.nan)
    np.savez_compressed(
        out / "tissue2d.npz",
        completed_ms=completed_ms, on_divergence=args.on_divergence,
        until_ms=np.nan if args.until_ms is None else float(args.until_ms),
        junction_scale=args.junction_scale, port_count=args.port_count, axial_disc_scale=setup.axial_disc_scale,
        na_availability_scale=args.na_availability_scale, gap_junction_scale=setup.gap_share,
        fml_output_scale=args.fml_output_scale,
        dv_envelope_mv=np.nan if args.dv_envelope_mv is None else args.dv_envelope_mv,
        dv_envelope_hj=args.dv_envelope_hj,
        dv_envelope_after_ms=args.dv_envelope_after_ms,
        stop_pacing_after_beat=-1 if args.stop_pacing_after_beat is None else args.stop_pacing_after_beat,
        channel_share_axial=budget["axial"], channel_share_discs=budget["discs"], channel_share_total=budget["total"],
        diverged_at_ms=np.nan if result.diverged_at_ms is None else result.diverged_at_ms,
        engine=args.engine, run_started=run_started, stim_amp_ua_per_uf=args.stim_amp,
        stim_duration_ms=args.stim_duration_ms, stim_block=args.stim_block, **timing,
        **geometry_record(geometry_args(args)),
        nx=args.nx, ny=args.ny, cell_ix=graph.cell_ix, cell_iy=graph.cell_iy, in_circle=graph.in_circle,
        circle_center=np.asarray(graph.circle_center), circle_radius=graph.circle_radius,
        region_labels=np.asarray(labels),
        junc_a=graph.junc_a, junc_b=graph.junc_b, junc_narrow=graph.junc_narrow, junc_orient=graph.junc_orient,
        bnd_owner=graph.bnd_owner, bnd_face=graph.bnd_face, stim_mask=graph.stim_mask,
        frame_time_ms=result.frame_time_ms,
        frame_voltage_mv=(result.frame_voltage_mv.astype(np.float16) if args.frames_float16 else
                          result.frame_voltage_mv.astype(np.float32) if args.frames_float32 else
                          result.frame_voltage_mv),
        frame_boundary_mv=result.frame_boundary_mv, cleft_frame_index=result.cleft_frame_index,
        cleft_frame_ua=result.cleft_frame_ua,
        step_time_ms=result.step_time_ms, step_fine=result.step_fine, probe_cells=result.probe_cells,
        probe_voltage_mv=result.probe_voltage_mv, step_vmin_mv=result.step_vmin_mv,
        step_vmax_mv=result.step_vmax_mv, step_residual_mv=result.step_residual_mv,
        step_iters=result.step_iters, step_converged=result.step_converged,
        step_commit_mismatch_ua=result.step_commit_mismatch_ua, step_n_lead_B=result.step_n_lead_B,
        step_n_envelope=result.step_n_envelope,
        final_lead_B=result.final_lead_B, lat_a=graph.lat_a, lat_b=graph.lat_b, g_lat_ms=solver.g_lat,
        orientation_threshold_mv=args.orientation_threshold_mv,
        activation_ms=result.activation_ms,
        final_voltage_mv=result.final_voltage_mv, final_boundary_mv=result.final_boundary_mv,
        final_gating=result.final_gating,
        dt_fml_ms=args.dt_fml, dt_fine_ms=solver.dt_fine_ms, adaptive_dt=solver.adaptive_dt,
        fine_window_ms=solver.fine_window_ms, bcl_ms=args.bcl, nbeats=args.nbeats,
        # the pacing protocol: the onset of every stimulus and the length of its beat window (uniform pacing:
        # multiples of bcl_ms); pacing_stages = (BCL, stimuli) per stage, one row for uniform pacing
        stim_onsets_ms=solver.stim_onsets_np, protocol_total_ms=solver.total_ms,
        beat_bcl_ms=np.diff(np.append(solver.stim_onsets_np, solver.total_ms)),
        pacing_stages=np.asarray(setup.stages if setup.stages is not None else [(args.bcl, args.nbeats)],
                                 dtype=np.float64),
        capacitance_uf=physics.axial_capacitance_uf, boundary_capacitance_uf=physics.boundary_capacitance_uf,
        boundary_area_um2=setup.boundary_area, gmyo_ms=physics.gmyo_ms, scheme=args.scheme,
        video_every_ms=args.video_every_ms, video_dense_window_ms=args.video_dense_window_ms,
        video_sparse_every_ms=args.video_sparse_every_ms, video_fps=args.video_fps,
        lattice=args.lattice, disc_share=args.disc_share if args.lattice == "fml4" else "full",
        disc_fraction=np.nan if args.disc_fraction is None else args.disc_fraction,
        channel_budget=args.channel_budget, junction_orientation=args.junction_orientation,
        orientation_tie_mv=args.orientation_tie_mv, ionic_kernel=getattr(solver, "kernel_name", "ord11_jax"),
        implicit_solver=args.implicit_solver, net_precision=args.net_precision,
        picard_relax=args.picard_relax, coupling_iters=args.coupling_iters, coupling_tol_mv=args.coupling_tol_mv,
        coupling_relax=args.coupling_relax, coupling_min_relax=args.coupling_min_relax,
        line_search_max=args.line_search_max, linear_solver=solver.linear_solver,
        fail_on_nonconvergence=args.fail_on_nonconvergence,
        input_clamp_mv=none_pair if args.input_clamp_mv is None else np.asarray(args.input_clamp_mv, dtype=np.float64),
        fail_on_bounds=args.fail_on_bounds, voltage_floor_mv=args.voltage_floor_mv,
        voltage_ceiling_mv=args.voltage_ceiling_mv, terminal_boundary=args.terminal_boundary,
        boundary_area_source=setup.boundary_source, rho_myo_kohm_um=args.rho_myo_kohm_um,
        activation_threshold_mv=args.activation_threshold_mv,
        **models_record(info),
        outside_rest_bias_ua=np.asarray(setup.outside.rest_bias),
        inside_rest_bias_ua=np.asarray(setup.inside.rest_bias),
        history_length=setup.outside.history_length, checkpoint_kind=args.checkpoint_kind,
        frame_every_ms=args.frame_every_ms, cleft_frame_every_ms=args.cleft_frame_every_ms,
    )
    print(f"saved {out / 'tissue2d.npz'}", flush=True)
    print_results(result, graph, args, labels, completed_ms, solver)

    render_start = time.perf_counter()
    render_error = None
    if args.figures or args.video:
        from fml_tissue.viz.render2d import render_all

        try:
            render_all(out, figures=args.figures, video=args.video, log=lambda *a: print(*a, flush=True),
                       fps=args.video_fps, every_ms=args.video_every_ms,
                       dense_window_ms=args.video_dense_window_ms, sparse_every_ms=args.video_sparse_every_ms)
        except Exception as exc:                  # the data are saved; a figure must not lose the run
            render_error = exc
            print(f"WARNING: figures/video are incomplete: {type(exc).__name__}: {exc}", flush=True)
    render_s = time.perf_counter() - render_start
    total_s = time.perf_counter() - program_start
    # the remaining times are known only now: add them to the data
    append_npz(out / "tissue2d.npz", figures_video_wall_s=render_s, total_program_wall_s=total_s)
    if args.analyze or args.margin:
        print_analysis(out, margin_table=args.margin)
    if render_error is not None and result.diverged_at_ms is None:
        raise render_error
    print(f"run time stored in tissue2d.npz: simulation {result.run_wall_s:.1f} s "
          f"({timing['ms_per_macro_step']:.2f} ms per macro step, {timing['wall_s_per_simulated_s']:.0f} s per "
          f"simulated second), compilation {result.compile_wall_s:.1f} s, figures and video {render_s:.1f} s")
    print(f"total program wall time: {total_s:.1f} s")
    if result.diverged_at_ms is not None:
        print(f"the run diverged at t = {result.diverged_at_ms:g} ms; data up to {completed_ms:g} ms were saved")
        return 4
    return 0


def print_results(result, graph, args, labels, completed_ms: float, solver) -> None:
    """Voltages, activation per beat, coupling and envelope statistics, warnings, platform."""
    import jax

    def stats(values):
        return f"median {np.median(values):.1f} mV, max {values.max():.1f} mV" if values.size else "no cells"

    peak = result.frame_voltage_mv.max(axis=0)
    print("-" * 76)
    print(f"voltage         : V in [{result.step_vmin_mv.min():.2f}, {result.step_vmax_mv.max():.2f}] mV over the run "
          f"(every macro step), final V in [{result.final_voltage_mv.min():.2f}, "
          f"{result.final_voltage_mv.max():.2f}] mV; "
          f"{completed_ms:g} of {solver.total_ms:g} ms simulated")
    print(f"peak voltage    : outside the disc ({labels[0]}) {stats(peak[~graph.in_circle])}; "
          f"disc ({labels[1]}) {stats(peak[graph.in_circle])}")
    print(f"activation      : beat  cells activated (of {graph.n_cells})  first / last crossing of "
          f"{args.activation_threshold_mv:g} mV after the stimulus")
    for b in range(args.nbeats):
        a = result.activation_ms[b]
        activated = a >= 0
        t_stim = float(solver.stim_onsets_np[b])
        when = (f"{a[activated].min() - t_stim:8.2f} / {a[activated].max() - t_stim:8.2f} ms"
                if activated.any() else "       - / -")
        print(f"                  {b + 1:4d}  {int(activated.sum()):6d}                     {when}")
    if args.scheme == "implicit" and result.step_iters.size:
        print(f"implicit solve  : trials per step mean {result.step_iters.mean():.3f}, "
              f"max {int(result.step_iters.max())}; "
              f"{int((~result.step_converged).sum())} steps not converged; residual p99 "
              f"{np.quantile(result.step_residual_mv, 0.99):.3e} mV, max {result.step_residual_mv.max():.3e} mV; "
              f"commit mismatch max {result.step_commit_mismatch_ua.max():.3e} uA")
    env = result.step_n_envelope
    if args.dv_envelope_mv is not None and env is not None and env.size:
        print(f"plateau envelope: {int(np.count_nonzero(env))} of {env.size} steps with clipped junctions "
              f"({100.0 * np.count_nonzero(env) / env.size:.1f} %), max {int(env.max())} of {graph.n_junctions} "
              f"junctions, mean {env.mean():.2f} per step")
    print(f"warnings        : {len(result.warnings) or 'none'}")
    for w in result.warnings:
        print(f"                  {w}")
    print(f"platform        : {platform.platform()}, python {sys.version.split()[0]}, jax {jax.__version__} "
          f"on {', '.join(str(d) for d in jax.devices())}, float64")
    print("-" * 76, flush=True)


def print_analysis(out: Path, margin_table: bool = False) -> None:
    """Beat-by-beat analysis (and the conduction margin) of the saved run, printed; an error is only reported."""
    from fml_tissue.analysis import beats, margin

    try:
        masks: list = []
        r = beats.analyze(out, masks=masks)
        print("beat analysis (numsim.py beats):")
        beats.print_run(r)
        if margin_table:
            print("conduction margin (numsim.py margin):")
            margin.print_margin(margin.margin(out, analysis=r, masks=masks))
    except Exception as exc:                      # the data and figures are saved; the analysis can be repeated
        print(f"WARNING: the beat analysis failed: {type(exc).__name__}: {exc}", flush=True)
    sys.stdout.flush()


if __name__ == "__main__":
    sys.exit(main())
