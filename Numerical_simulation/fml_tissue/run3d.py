"""3-D ORd11 + FML tissue: a block with an ellipsoidal second region (JAX engine, explicit or implicit scheme).

Defaults (a re-entry protocol): a 100 x 100 x 40 block, FEM1 weak maps outside (dp/dip 10/10 nm, reduced gap
junctions) and FEM31 weak maps inside the ellipsoid (dp/dip 50/50 nm; semi-axes 0.3 x the block = 30, 30, 12
cells), one map per region (seed ``--seed``, default 1; the 3-D runs use no ensembles), 25 uA/uF for 2 ms on the
whole x = 0 face (100 x 40 cells), BCL 225 ms, 8 beat windows (1800 ms) with the pacing stopped after beat 4,
no plateau envelope (``--dv-envelope-mv 3``: a 3-mV envelope, sodium inactivation alone, no activation condition),
6-port convention (disc share 1/3 per connection, gap-junction share 1/3: no current outside the networks).

    numsim.py run3d                                              # the default protocol, 1800 ms (needs a GPU)
    numsim.py run3d --until-ms 10 --output-dir X                 # first 10 ms only (smoke test)
    numsim.py run3d --nx 16 --ny 16 --nz 8 --semi-axes 4 4 2 --bcl 150 --nbeats 2 --stop-pacing-after-beat 0
    numsim.py run3d --preflight [--allow-cpu]                    # JAX backend and device; exit 2 on a CPU backend

Physics (``build_solver``): the solver is written for a generic graph (cells, junction list, boundary patches), so
the block only needs ``geometry3d``.  The FEM port convention is generalised from four ports per cell (2-D) to six
(``cell.port_convention``):

* every connection carries the share ``s = 2 / ports`` of a full disc (1/3 in 3-D), so an interior cell owns
  exactly the channels of the two discs of a 1-D cable cell: lateral membrane ``1 - loc`` plus ``6 x s x loc / 2
  = loc`` on its discs (channel budget 1.000);
* every terminal patch carries ``loc / ports`` (``boundary_port_count = 6``) and has the area of the OUTSIDE
  network's mesh (sum(FEM_data.partition_surface) of its mesh file); a region that reaches the outer faces is
  refused when the inside mesh's area differs (``--boundary-area-um2`` overrides);
* the gap junction of every connection gets the same share ``s`` (default), so the cells are coupled through the
  networks only; ``--gap-junction-share 1`` keeps the whole gap junction, as the FEM model does, and adds the
  missing share of its current (ohmic) to the scaled network output.

The tissue examples of the manuscript (``2D_example/``, ``3D_example/``, GPU engine) use a sealed block
(``--boundary-faces none``: no terminal patches, no-flux faces), the share of a disc and of the gap junction per
connection set to the disc share (``--gap-junction-share``: 1/2 in the sheet), in the block a share by direction
(``--share-axes 0.5 0.25``: x junctions 1/2, y and z junctions 1/4, the same at the faces) and a pacing protocol of
changing cycle length (``--bcl-schedule``).

Numerics: ``--scheme explicit`` (default) is one predictor-corrector pass per macro step (h = H = 0.02 ms unless
``--dt-fine-ms`` is given): the predictor integrates the step with the committed cleft current held, the networks
at the predicted state give the endpoint current, and the corrector integrates the step again with the linear ramp
to that current; when the corrector moves any cell voltage by more than 5 mV from the predictor, the predictor is
kept, and the networks at the accepted state give the committed current.  ``implicit`` is the macro-endpoint solve
of the production 1-D cable (micro-step h = 0.005 ms unless ``--dt-fine-ms`` says otherwise, GMRES above 100
cells; non-converged steps are counted, reported and the run continues).  Both schemes commit the network output
plus the extra gap-junction share and the plateau-envelope current.  ``--implicit-solver``: linearized (default),
picard or anderson (the Jacobian-free solvers; anderson = Anderson acceleration of depth ``--anderson-m`` of the
Picard map).
Engine: ``solver_fast.FastTissueSolver`` in float64 on ``jax.devices()[0]`` (the CPU, or an NVIDIA GPU with a
CUDA build of jaxlib; the full block in implicit needs an A100/H100-class GPU: consumer and A40 GPUs compute
float64 at 1/32-1/64 of the float32 rate).  On a GPU the scatter-adds are reproducible to round-off only.

Memory (the memory options of ``solver_fast``, all off by default): the implicit solve never forms a global
Jacobian (2 x 2 per junction, matrix-free GMRES), but a compiled frame of the full block holds the carry twice
(argument and result, 2.9 GiB each), the network activations of all 1.18 M junctions at once and a history-sized
copy in the orientation swap (11.1 GiB per frame, implicit, h = 0.02 ms).  ``--net-chunk ROWS`` evaluates the
networks and their Jacobian ROWS junctions at a time and swaps flipped histories in place (same coupled solve, same
iterations), ``--donate-carry true`` lets a frame write the new carry into the old one (131072 rows and donation:
4.3 GiB), ``--net-precision mixed`` keeps the histories and the network GEMMs in float32 (the networks of
``run3d_gpu``; everything else float64; 2.3 GiB).

The frames are streamed: one compiled frame (``steps_per_frame`` macro steps) at a time, its voltages written to
the memory-mapped ``frames_v.npy`` and dropped, so the run never holds the frames in memory; the initial state is
built in chunks (``initial_carry_chunked``: bounded memory for a million junctions).

Output folder (``--output-dir``, default $FML_SIM_DIR/run3d/<auto name>):
``tissue3d.npz`` (geometry, activation times per beat, probe traces, per-step V range, coupling and
plateau-envelope records, run times with the run-record keys of ``fml_tissue.runrecord``, every setting and the
provenance of the maps as their own keys), ``frames_v.npy`` (float16 cell voltages every ``--frame-every-ms``,
shape (frames, nz, ny, nx), preallocated for every frame of the run: after a stop only the first
``len(frame_time_ms)`` rows are valid, the rest stay 0); no text file: the progress is printed to the console
only.  ``numsim.py block3d <run folder>`` analyses the run.  Coupling records per step (``step_iters``,
``step_residual_mv``, ``step_converged``): implicit = trials, endpoint residual and convergence; explicit = 1, the
size of the correction max|v_c - v_p| and False where the predictor was kept.

Exit status: 0 ok, 1 failed, 2 configuration error (also: --preflight on a CPU backend without --allow-cpu),
3 manifest mismatch, 4 stopped on divergence (V outside [-150, 300] mV or not finite; everything up to the last
good frame is kept).
"""
from __future__ import annotations

import argparse
import math
import shlex
import sys
import time
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

from fml_tissue import paths  # noqa: E402
from fml_tissue.cell import TissuePhysics  # noqa: E402
from fml_tissue.geometry3d import build_lattice3d  # noqa: E402
from fml_tissue.networks import ManifestMismatch  # noqa: E402
from fml_tissue.paths import ConfigError  # noqa: E402
from fml_tissue.run2d import DEFAULT_IMPLICIT_DT_FINE_MS, models_banner, models_record, parse_bool  # noqa: E402
from fml_tissue.solver_fast import IMPLICIT_SOLVERS, NET_DTYPES, FastTissueSolver  # noqa: E402

# the default protocol of the command line and of build_solver: a re-entry test (pacing stopped after beat 4)
DEFAULTS = dict(
    nx=100, ny=100, nz=40,
    stimulus="left-face", stim_amp=25.0, stim_duration_ms=2.0,
    bcl=225.0, nbeats=8, stop_pacing_after_beat=4,
    dv_envelope_mv=None, dv_envelope_after_ms=-1.0,  # no plateau envelope (--dv-envelope-mv 3: sodium inactivation alone)
    gap_junction_share=None,                         # None = the disc share: coupling through the networks only
)
FAST_FP64_GPUS = ("A100", "H100", "H200", "H800", "A800", "GH200", "B100", "B200")   # full-rate float64


def default_semi_axes(nx: int, ny: int, nz: int) -> tuple[float, float, float]:
    """0.3 x the block size per axis (30, 30, 12 cells for the default 100 x 100 x 40 block)."""
    return (0.3 * nx, 0.3 * ny, 0.3 * nz)


def default_probes(graph) -> list[int]:
    """Cells on the x axis through the ellipsoid centre: before, at the entry, at the centre, behind."""
    cx, cy, cz = graph.center
    ax = graph.semi_axes[0]
    xs = sorted({int(np.clip(x, 0, graph.nx - 1)) for x in
                 (0.5 * (cx - ax), cx - ax + 2, cx, cx + ax + 0.5 * (graph.nx - cx - ax))})
    iy, iz = int(min(cy, graph.ny - 1)), int(min(cz, graph.nz - 1))
    return [graph.cell_index(x, iy, iz) for x in xs]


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


def load_models(outside=(1, "weak"), inside=(31, "weak"), seeds=1, dataset=None, memlen=None,
                models="shipped", checkpoint_kind="best_val", log=None):
    """(outside_model, inside_model, info) of two region keys (``paths.load_region_models`` without a parser).

    ``seeds``: one seed = one map per region, as on the command line (default 1); several (a list or a string such
    as "1 2 3") = a per-step ensemble of these members per region."""
    cfg = paths.fml_config
    ns = argparse.Namespace(outside=[str(x) for x in outside], inside=[str(x) for x in inside], seed=None,
                            dataset=cfg.DEFAULT_DATASET if dataset is None else dataset,
                            memlen=cfg.DEFAULT_MEMLEN if memlen is None else int(memlen), models=models,
                            checkpoint_kind=checkpoint_kind, outside_checkpoint=None, inside_checkpoint=None)
    return paths.load_region_models(ns, log=log, seeds=seeds)


def build_solver(nx: int = 100, ny: int = 100, nz: int = 40, semi_axes=None, center=None, *,
                 outside_model, inside_model, outside_mesh, inside_mesh,
                 stimulus: str = DEFAULTS["stimulus"], stim_block: int = 3, stim_center=None,
                 stim_amp: float = DEFAULTS["stim_amp"], stim_duration_ms: float = DEFAULTS["stim_duration_ms"],
                 bcl: float = DEFAULTS["bcl"], nbeats: int = DEFAULTS["nbeats"],
                 stop_pacing_after_beat=DEFAULTS["stop_pacing_after_beat"],
                 dv_envelope_mv=DEFAULTS["dv_envelope_mv"],
                 dv_envelope_after_ms: float = DEFAULTS["dv_envelope_after_ms"],
                 disc_fraction: float | None = None, gap_junction_share: float | None = DEFAULTS["gap_junction_share"],
                 boundary_faces: str = "all", junction_rule: str = "both", frame_every_ms: float = 1.0,
                 share_axes=None,
                 scheme: str = "explicit", dt_fine_ms="auto", boundary_area_um2="auto", probes=None,
                 **solver_kwargs):
    """(graph, solver, info) for the 3-D block: ``FastTissueSolver`` in float64, leading orientation, voltage
    ceiling 300 mV, non-converged implicit steps counted (not fatal), linear solver auto (GMRES above 100 cells).

    ``outside_model`` / ``inside_model``: ``networks.load_ensemble`` models (one map, as the drivers load, or an
    ensemble) of the two regions; ``outside_mesh`` / ``inside_mesh`` decide the terminal-patch area
    (``paths.boundary_area``).  ``scheme``: explicit (default; one predictor-corrector pass per macro step) or
    implicit (macro-endpoint solve); micro-step h = ``dt_fine_ms``, 'auto' = H = 0.02 ms for explicit and 0.005 ms
    for implicit.  ``share_axes``: (axial, lateral) disc share of an x junction and of a y / z junction, with
    2 x axial + 4 x lateral = 2 (two discs per interior cell); the same per-junction share holds at the faces (the
    GPU engine only: ``solver.kcl_by_junction``).  ConfigError for a configuration the solver refuses.
    """
    if scheme not in ("explicit", "implicit"):
        raise ConfigError(f"scheme must be explicit or implicit, got {scheme!r}")
    dv_envelope_mv = None if not dv_envelope_mv else float(dv_envelope_mv)   # None or 0 = no plateau envelope
    if semi_axes is None:
        semi_axes = default_semi_axes(nx, ny, nz)
    try:
        graph = build_lattice3d(nx, ny, nz, semi_axes, center=center, junction_rule=junction_rule,
                                stimulus=stimulus, stimulus_block=stim_block, boundary_faces=boundary_faces,
                                stim_center=stim_center)
    except ValueError as exc:
        raise ConfigError(f"block: {exc}") from None
    ports = graph.ports_per_cell
    # the FEM port convention (as cell.port_convention): disc share s per connection, terminal patches loc * s / 2
    s = 2.0 / ports if disc_fraction is None else float(disc_fraction)
    if not 0.0 < s <= 1.0:
        raise ConfigError("the disc share per connection must lie in (0, 1]")
    # gap-junction share: the disc share by default (no current outside the networks: gj_extra = 0 exactly)
    gap_junction_share = s if gap_junction_share is None else float(gap_junction_share)
    area, area_source = paths.boundary_area(graph, outside_mesh, inside_mesh, boundary_area_um2)
    physics = TissuePhysics(boundary_area_um2=area, boundary_port_count=2.0 / s, junction_scale=s,
                            axial_disc_scale=1.0, gap_junction_scale=gap_junction_share)
    budget = physics.channel_budget(ports)
    if outside_model.uses_hj != inside_model.uses_hj:
        raise ConfigError("one region's maps see h j and the other's do not: they must not share a tissue")
    h = resolve_dt_fine(scheme, dt_fine_ms)
    kwargs = dict(bcl_ms=float(bcl), nbeats=int(nbeats), dt_fml_ms=0.02, dt_fine_ms=h, adaptive_dt=False,
                  fine_window_ms=min(50.0, float(bcl)),
                  scheme=scheme, stim_amp=float(stim_amp), stim_duration_ms=float(stim_duration_ms),
                  probe_cells=default_probes(graph) if probes is None else probes, frame_every_ms=frame_every_ms,
                  voltage_ceiling_mv=300.0, orientation="leading", fail_on_nonconvergence=False,
                  dv_envelope_mv=dv_envelope_mv, dv_envelope_after_ms=dv_envelope_after_ms,
                  stop_pacing_after_beat=stop_pacing_after_beat)
    kwargs.update(solver_kwargs)
    try:
        solver = FastTissueSolver(graph, outside_model, inside_model, physics, **kwargs)
    except (ValueError, IndexError) as exc:
        raise ConfigError(f"solver options: {exc}") from None
    share_axes_used = None
    if share_axes is not None:
        ax, lat = float(share_axes[0]), float(share_axes[1])
        if ports != 6:
            raise ConfigError("--share-axes needs a block with more than one cell along every axis (6 ports)")
        if gap_junction_share is not None and abs(float(gap_junction_share) / s - 1.0) > 1e-6:
            raise ConfigError("--share-axes needs --gap-junction-share equal to the disc share 2 / ports")
        if abs(2.0 * ax + 4.0 * lat - 2.0) > 1e-6:
            raise ConfigError("--share-axes: 2 x AXIAL + 4 x LATERAL must be 2 (two discs per cell)")
        if ax <= 0.0 or lat <= 0.0:
            raise ConfigError("--share-axes: both shares must be positive")
        # the cell equations multiply the network output by kcl_scale = s; the per-junction factor makes it the share
        orient = np.asarray(graph.junc_orient, dtype=np.int64)
        solver.kcl_by_junction = np.where(orient == 0, ax / s, lat / s).astype(np.float64)
        share_axes_used = (ax, lat)
    info = dict(ports=ports, disc_fraction=s, gap_junction_share=gap_junction_share, boundary_area_um2=area,
                boundary_area_source=area_source, channel_budget_total=float(np.max(budget["total"])),
                channel_budget_min=float(np.min(budget["total"])), scheme=scheme, dt_fine_ms=float(solver.dt_fine_ms),
                share_axes=share_axes_used)
    return graph, solver, info


def probe_cells_from_xyz(xyz, nx: int, ny: int, nz: int) -> list[int]:
    """Flat cell indices of ``x y z [x y z ...]`` (cell indices), in the order given."""
    if len(xyz) % 3:
        raise ConfigError("--probes needs x y z triples")
    cells = []
    for x, y, z in zip(xyz[0::3], xyz[1::3], xyz[2::3], strict=True):
        if not (0 <= x < nx and 0 <= y < ny and 0 <= z < nz):
            raise ConfigError(f"probe {(x, y, z)} outside the {nx} x {ny} x {nz} block")
        cells.append(int((z * ny + y) * nx + x))
    return cells


def peak_host_memory_gb() -> float | None:
    """Peak resident memory of this process in GB (ru_maxrss), or None.

    It includes the pages of ``frames_v.npy`` that were written and are still resident."""
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 2 ** 30 if sys.platform == "darwin" else peak / 2 ** 20     # bytes on macOS, KiB on Linux
    except Exception:
        return None


def peak_device_memory_gb() -> float | None:
    """Peak memory in use on the JAX device (GPU backends report it; the CPU backend does not), or None."""
    try:
        stats = jax.devices()[0].memory_stats()
    except Exception:
        return None
    if not stats or "peak_bytes_in_use" not in stats:
        return None
    return float(stats["peak_bytes_in_use"]) / 2 ** 30


# ------------------------------------------------------------------ the command line (shared with run3d_gpu)
def add_tissue_args(ap) -> None:
    """Block, region, convention and model options (``numsim.py run3d`` and ``numsim.py run3d_gpu``)."""
    g = ap.add_argument_group("tissue")
    g.add_argument("--nx", type=int, default=DEFAULTS["nx"])
    g.add_argument("--ny", type=int, default=DEFAULTS["ny"])
    g.add_argument("--nz", type=int, default=DEFAULTS["nz"])
    g.add_argument("--semi-axes", type=float, nargs=3, default=None, help="ellipsoid semi-axes (cells), "
                   "default 0.3 x (nx, ny, nz)")
    g.add_argument("--center", type=float, nargs=3, default=None, help="ellipsoid centre (cells), default middle")
    g.add_argument("--disc-fraction", type=float, default=None, help="share of a disc per connection "
                   "(default 2/6 = 1/3)")
    g.add_argument("--gap-junction-share", type=float, default=DEFAULTS["gap_junction_share"],
                   help="share of the gap junction per connection (default: the disc share, so the cells are "
                        "coupled through the networks only; 1 = the whole gap junction, as the FEM model, which "
                        "adds an ohmic gap-junction current to the network output)")
    g.add_argument("--boundary-faces", choices=("all", "xy", "none"), default="all",
                   help="xy = no terminal patches on the z faces: with --nz 1 this is exactly the 2-D sheet "
                        "(4 ports per cell, disc share 1/2); none = no terminal patches on any face (sealed, "
                        "no-flux boundary)")
    g.add_argument("--share-axes", type=float, nargs=2, metavar=("AXIAL", "LATERAL"), default=None,
                   help="disc share of every x junction and of every y / z junction, 2 x AXIAL + 4 x LATERAL = 2 "
                        "(two discs per interior cell), e.g. 0.5 0.25; the faces keep the same per-junction shares; "
                        "GPU engine (run3d_gpu) only")
    g.add_argument("--boundary-area-um2", default="auto",
                   help="terminal patch area, um^2; auto = sum(FEM_data.partition_surface) of the outside network's "
                        "mesh (refused when region cells own patches and the inside mesh's area differs)")
    g = ap.add_argument_group("models (one map per region; names from FML/config.py)")
    paths.add_region_model_args(g)


def add_protocol_args(ap) -> None:
    g = ap.add_argument_group("protocol")
    g.add_argument("--stimulus", default=DEFAULTS["stimulus"], choices=("left-face", "corner", "block", "none"))
    g.add_argument("--stim-amp", type=float, default=DEFAULTS["stim_amp"])
    g.add_argument("--stim-duration-ms", type=float, default=DEFAULTS["stim_duration_ms"])
    g.add_argument("--bcl", type=float, default=DEFAULTS["bcl"])
    g.add_argument("--nbeats", type=int, default=DEFAULTS["nbeats"], help="beat windows (run length = bcl x nbeats)")
    g.add_argument("--stop-pacing-after-beat", type=int, default=DEFAULTS["stop_pacing_after_beat"],
                   help="0 = pace every beat")
    g.add_argument("--bcl-schedule", nargs="+", default=None, metavar="BCL:N",
                   help="stimuli in stages of constant cycle length, e.g. 350:1 300:1 270:1 250:1 230:1 210:1 205:4 "
                        "(N stimuli at cycle length BCL, the run ends one cycle after the last stimulus); replaces "
                        "--bcl and --nbeats")
    g.add_argument("--dv-envelope-mv", type=float, default=DEFAULTS["dv_envelope_mv"],
                   help="plateau envelope in mV (off by default; 0 = off)")
    g.add_argument("--dv-envelope-after-ms", type=float, default=DEFAULTS["dv_envelope_after_ms"])
    g.add_argument("--until-ms", type=float, default=None, help="stop early (whole frames; smoke tests)")


def add_output_args(ap) -> None:
    g = ap.add_argument_group("output")
    g.add_argument("--probes", type=int, nargs="+", default=None, metavar="X Y Z",
                   help="probe cells as x y z triples (cell indices); default: four cells on the x axis through "
                        "the ellipsoid centre (before, at the entry, at the centre, behind)")
    g.add_argument("--frame-every-ms", type=float, default=1.0)
    g.add_argument("--output-dir", type=Path, default=None,
                   help="default $FML_SIM_DIR/run3d/<size>_BCL<bcl>_nb<n>_stop<k>_<numerics>_<stamp> "
                        "($FML_SIM_DIR defaults to Numerical_simulation/runs)")
    g.add_argument("--progress-every-s", type=float, default=30.0)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="numsim.py run3d", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    add_tissue_args(ap)
    add_protocol_args(ap)
    g = ap.add_argument_group("numerics")
    g.add_argument("--scheme", choices=("explicit", "implicit"), default="explicit",
                   help="explicit (default) = one predictor-corrector pass per macro step: the committed cleft "
                        "current held over the step, then the step again with the ramp to the networks' current at "
                        "the predicted state (the predictor is kept when the correction exceeds 5 mV); implicit = "
                        "macro-endpoint solve, the production 1-D scheme")
    g.add_argument("--dt-fine-ms", default="auto",
                   help="micro-step h, ms; auto = H = 0.02 for explicit, 0.005 for implicit")
    g.add_argument("--implicit-solver", choices=IMPLICIT_SOLVERS, default="linearized",
                   help="linearized (default; Newton-like steps with the network's 2-column voltage Jacobian and "
                        "GMRES), picard (Jacobian-free, relaxed fixed-point iteration) or anderson (Jacobian-free, "
                        "Anderson acceleration of the Picard map)")
    g.add_argument("--anderson-m", type=int, default=5, help="implicit anderson: depth (stored differences)")
    g.add_argument("--linear-solver", choices=("auto", "dense", "gmres"), default="auto",
                   help="linearized implicit system: dense LU (auto for <= 100 cells) or GMRES matvec")
    g.add_argument("--coupling-tol-mv", type=float, default=1.0e-3, help="implicit: endpoint tolerance, max-norm")
    g.add_argument("--coupling-iters", type=int, default=300, help="implicit: maximum trials per macro step")
    g.add_argument("--preflight", action="store_true",
                   help="print the JAX backend and device and exit: 0 on a GPU backend (or with --allow-cpu), "
                        "2 on a CPU backend; nothing is computed or written")
    g.add_argument("--allow-cpu", action="store_true", help="with --preflight: a CPU backend is acceptable")
    g = ap.add_argument_group("memory (JAX engine; the defaults are the compiled step of the plain run)")
    g.add_argument("--net-chunk", type=int, default=0, metavar="ROWS",
                   help="evaluate the networks and their Jacobian this many junctions at a time and swap flipped "
                        "histories in place (0 = whole blocks, the default path); bounds the network temporaries, "
                        "same solve (131072 with --donate-carry true: 4.3 GiB per frame of the 100 x 100 x 40 block)")
    g.add_argument("--donate-carry", type=parse_bool, default=False, metavar="{true,false}",
                   help="true: each frame writes the new state into the buffers of the previous one (one state in "
                        "memory instead of two); same numbers")
    g.add_argument("--net-precision", choices=tuple(NET_DTYPES), default="fp64",
                   help="fp64 (default) or mixed: history buffers, weights and network GEMMs in float32 (the "
                        "'mixed' preset of run3d_gpu), cells, gates, voltages and the solve in float64")
    add_output_args(ap)
    return ap.parse_args(argv)


def preflight(allow_cpu: bool) -> int:
    """JAX backend check of ``--preflight``: 0 = a GPU (or --allow-cpu), 2 = CPU only, with instructions."""
    backend = jax.default_backend()
    devices = jax.devices()
    kind = devices[0].device_kind if devices else "none"
    print(f"jax {jax.__version__}, backend {backend}, {len(devices)} device(s): "
          + ", ".join(f"{d} ({d.device_kind})" for d in devices))
    if backend == "gpu" or backend == "cuda":
        if not any(tag in kind for tag in FAST_FP64_GPUS):
            print(f"WARNING: {kind} computes float64 at 1/32-1/64 of the float32 rate; the implicit full-size block "
                  "is meant for an A100/H100-class GPU", flush=True)
        return 0
    if allow_cpu:
        print("CPU backend accepted (--allow-cpu)")
        return 0
    print("ERROR: JAX sees no GPU (backend '%s').  The full-size 3-D block on the JAX engine needs an NVIDIA GPU with "
          "full-rate float64 (A100/H100 class) and a CUDA build of jaxlib in the Python environment:\n"
          "    pip install \"jax[cuda12]==0.10.2\"   (on a cluster, run on a GPU node, e.g. "
          "sbatch -p <gpu partition> --gpus-per-node=1 ...)\n"
          "Alternatives: a small block (e.g. --nx 16 --ny 16 --nz 8 --semi-axes 4 4 2, minutes on a CPU), the full "
          "block on the CPU (days of core time; --preflight --allow-cpu accepts a CPU backend), or the GPU engine "
          "numsim.py run3d_gpu (PyTorch with CUDA)."
          % backend,
          file=sys.stderr, flush=True)
    return 2


def numerics_label(scheme: str, solver) -> str:
    return f"{scheme}, H {solver.dt_fml_ms:g} ms, h {solver.dt_fine_ms:g} ms"


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.preflight:
        return preflight(args.allow_cpu)
    t_start = time.perf_counter()
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        if args.share_axes is not None:
            raise ConfigError("--share-axes is implemented in the GPU engine only (numsim.py run3d_gpu)")
        setup = prepare(args, engine="jax")
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    except ManifestMismatch as exc:
        print(f"MANIFEST MISMATCH: {exc}", file=sys.stderr, flush=True)
        return 3
    out = setup["out"]
    out.mkdir(parents=True, exist_ok=True)

    def log(msg):
        print(msg, flush=True)

    return _run(args, setup, log, started, t_start)


def pacing_stages(schedule) -> list[tuple[float, int]] | None:
    """The stages (cycle length, stimuli) of --bcl-schedule ``BCL:N ...``; None for uniform pacing."""
    if schedule is None:
        return None
    stages: list[tuple[float, int]] = []
    for item in schedule:
        try:
            bcl_text, n_text = str(item).split(":")
            bcl, n = float(bcl_text), int(n_text)
        except ValueError:
            raise ConfigError(f"--bcl-schedule: {item!r} is not BCL:N") from None
        if not (bcl > 0 and math.isfinite(bcl)) or n < 1:
            raise ConfigError(f"--bcl-schedule: {item!r} needs a positive BCL and at least one stimulus")
        stages.append((bcl, n))
    return stages


def stage_onsets(stages) -> tuple[np.ndarray, float]:
    """(stimulus onsets, run length) of the protocol stages: each stimulus is followed by one cycle of its stage."""
    cycles = np.concatenate([np.full(n, float(b)) for b, n in stages])
    return np.concatenate(([0.0], np.cumsum(cycles)[:-1])), float(cycles.sum())


def prepare(args, engine: str, scheme: str | None = None, dt_fine_ms=None) -> dict:
    """Options, output folder, maps and solver of a run (nothing written).  ``engine`` 'jax' or 'torch'."""
    scheme = args.scheme if scheme is None else scheme
    dt_fine = args.dt_fine_ms if dt_fine_ms is None else dt_fine_ms
    stages = pacing_stages(getattr(args, "bcl_schedule", None))
    schedule_kwargs = {}
    if stages is not None:
        onsets, total = stage_onsets(stages)
        args.bcl, args.nbeats = float(stages[0][0]), int(onsets.size)
        schedule_kwargs = dict(stim_onsets_ms=onsets, total_ms=total)
    if args.bcl <= 0 or args.nbeats <= 0:
        raise ConfigError("--bcl and --nbeats must be positive")
    if args.stop_pacing_after_beat is not None and args.stop_pacing_after_beat < 0:
        raise ConfigError("--stop-pacing-after-beat must be 0 (pace every beat) or positive")
    if args.dv_envelope_mv is not None and args.dv_envelope_mv < 0:
        raise ConfigError("--dv-envelope-mv must be 0 (off) or positive")
    stop = None if not args.stop_pacing_after_beat else int(args.stop_pacing_after_beat)
    env = None if not args.dv_envelope_mv else float(args.dv_envelope_mv)
    probes = None if args.probes is None else probe_cells_from_xyz(args.probes, args.nx, args.ny, args.nz)
    if args.output_dir is None:
        tag = f"{scheme}" if engine == "jax" else f"explicit-{args.precision}"
        out = Path(paths.sim_root()) / ("run3d" if engine == "jax" else "run3d_gpu") / (
            f"{args.nx}x{args.ny}x{args.nz}_BCL{args.bcl:g}_nb{args.nbeats}_stop{stop or 0}_{tag}_"
            f"{time.strftime('%Y%m%d_%H%M%S')}")
    else:
        out = Path(args.output_dir)
    out = Path(paths.guard_out(out, "--output-dir"))
    load_messages: list[str] = []
    outside, inside, minfo = paths.load_region_models(args, log=load_messages.append)
    solver_kwargs = {}
    if engine == "jax":
        # the memory options and the Anderson depth are read with defaults, so a namespace without them also works
        solver_kwargs = dict(implicit_solver=args.implicit_solver, linear_solver=args.linear_solver,
                             coupling_tol_mv=args.coupling_tol_mv, coupling_iters=args.coupling_iters,
                             anderson_m=getattr(args, "anderson_m", 5), net_chunk=getattr(args, "net_chunk", 0),
                             net_precision=getattr(args, "net_precision", "fp64"),
                             donate_carry=bool(getattr(args, "donate_carry", False)))
    solver_kwargs.update(schedule_kwargs)
    graph, solver, info = build_solver(
        args.nx, args.ny, args.nz, semi_axes=args.semi_axes, center=args.center,
        outside_model=outside, inside_model=inside, outside_mesh=minfo["outside"]["mesh"],
        inside_mesh=minfo["inside"]["mesh"], stimulus=args.stimulus, stim_amp=args.stim_amp,
        stim_duration_ms=args.stim_duration_ms, bcl=args.bcl, nbeats=args.nbeats, stop_pacing_after_beat=stop,
        dv_envelope_mv=env, dv_envelope_after_ms=args.dv_envelope_after_ms, disc_fraction=args.disc_fraction,
        gap_junction_share=args.gap_junction_share, frame_every_ms=args.frame_every_ms,
        boundary_faces=args.boundary_faces, share_axes=getattr(args, "share_axes", None), scheme=scheme,
        dt_fine_ms=dt_fine, boundary_area_um2=args.boundary_area_um2, probes=probes, **solver_kwargs)
    spf, dt = solver.steps_per_frame, solver.dt_fml_ms
    F = solver.n_frames
    if args.until_ms is not None:
        F = min(F, int(math.floor(args.until_ms / (spf * dt) + 1e-9)))
    if F < 1:
        raise ConfigError(f"--until-ms {args.until_ms:g} is shorter than one frame ({spf * dt:g} ms)")
    return dict(out=out, graph=graph, solver=solver, info=info, minfo=minfo, F=F, stop=stop, env=env,
                models={"outside": outside, "inside": inside}, load_messages=load_messages)


def describe_region(region_info: dict) -> str:
    """Compact text on a region's maps for the archive keys ``outside`` / ``inside`` (one line, no paths): number of
    maps (1), data set and memory, seed, where the maps were read (the region's label is the key ``region_labels``)."""
    r = region_info
    k = int(r["ensemble_size"])
    parts = [f"{k} map{'s' if k > 1 else ''}"]
    if r["dataset"] is not None:
        parts.append(f"of {r['dataset']}_nm{r['memlen']}")
    if r["seeds"]:
        parts.append(f"seed{'s' if k > 1 else ''} {' '.join(str(s) for s in r['seeds'])}")
    return " ".join(parts) + f" ({r['models_source']})"


def header_lines(args, setup, title: str, numerics: str) -> list[str]:
    graph, info, minfo, solver = setup["graph"], setup["info"], setup["minfo"], setup["solver"]
    stop, env = setup["stop"], setup["env"]
    command = "numsim.py " + Path(sys.argv[0]).stem + (" " + shlex.join(sys.argv[1:]) if sys.argv[1:] else "")
    lines = ["=" * 76, title, f"command         : {command}", graph.describe()]
    lines += models_banner(minfo, setup["models"], ("outside", "inside"))
    lines += [f"                  {m}" for m in setup["load_messages"]]
    lines += [
        f"convention      : {info['ports']} ports, disc share {info['disc_fraction']:.4f} per connection, gap-junction "
        f"share {info['gap_junction_share']}, channel budget {info['channel_budget_total']:.3f}"
        + (f"; share by axis: x junctions {info['share_axes'][0]:g}, y / z junctions {info['share_axes'][1]:g}"
           if info.get("share_axes") else ""),
        f"boundary        : area {info['boundary_area_um2']:.6f} um^2 ({info['boundary_area_source']}), "
        f"{graph.n_boundary} terminal patches (boundary faces: {args.boundary_faces})",
        f"protocol        : "
        + (f"cycle lengths {' '.join(str(s) for s in args.bcl_schedule)} (BCL:stimuli), {args.nbeats} stimuli, "
           f"{solver.total_ms:g} ms" if getattr(args, "bcl_schedule", None) else f"BCL {args.bcl:g} ms x {args.nbeats}")
        + (f", pacing stopped after beat {stop}" if stop else "")
        + f", {args.stim_amp:g} uA/uF for {args.stim_duration_ms:g} ms, envelope "
        + (f"{env:g} mV" if env else "off")
        + (f"; run cut at {setup['F'] * solver.steps_per_frame * solver.dt_fml_ms:g} ms (--until-ms)"
           if setup["F"] < solver.n_frames else ""),
        f"numerics        : {numerics}",
        "probes          : " + ", ".join(f"({graph.cell_ix[c]}, {graph.cell_iy[c]}, {graph.cell_iz[c]})"
                                         for c in solver.probe_cells),
        f"output          : {setup['out']}",
        "=" * 76,
    ]
    return lines


def settings_record(args, setup) -> dict:
    """Settings and provenance keys shared by the archives of run3d and run3d_gpu."""
    graph, info, minfo, solver = setup["graph"], setup["info"], setup["minfo"], setup["solver"]
    stop, env = setup["stop"], setup["env"]
    return dict(
        nx=graph.nx, ny=graph.ny, nz=graph.nz, n_junctions=graph.n_junctions, n_boundary=graph.n_boundary,
        in_region=graph.as_grid(graph.in_circle), stim_mask=graph.as_grid(graph.stim_mask),
        center=np.asarray(graph.center), semi_axes=np.asarray(graph.semi_axes),
        on_divergence="stop", stim_amp_ua_per_uf=float(args.stim_amp),
        bcl=float(args.bcl), nbeats=int(args.nbeats), stop_pacing_after_beat=int(stop or 0),
        stim_onsets_ms=np.asarray(solver.stim_onsets_np, dtype=np.float64), protocol_total_ms=float(solver.total_ms),
        bcl_schedule=np.asarray(getattr(args, "bcl_schedule", None) or [], dtype=str),
        share_axes=np.asarray(info.get("share_axes") or [], dtype=np.float64),
        stimulus=args.stimulus, stim_amp=float(args.stim_amp), stim_duration_ms=float(args.stim_duration_ms),
        dv_envelope_mv=float(env or 0.0), dv_envelope_after_ms=float(args.dv_envelope_after_ms),
        frame_every_ms=float(args.frame_every_ms), boundary_faces=args.boundary_faces,
        until_ms=np.nan if args.until_ms is None else float(args.until_ms),
        outside=describe_region(minfo["outside"]), inside=describe_region(minfo["inside"]),
        region_labels=np.asarray([minfo["outside"]["label"], minfo["inside"]["label"]]),
        ports=int(info["ports"]), disc_fraction=float(info["disc_fraction"]),
        gap_junction_share=np.nan if info["gap_junction_share"] is None else float(info["gap_junction_share"]),
        boundary_area_um2=float(info["boundary_area_um2"]), boundary_area_source=info["boundary_area_source"],
        channel_budget_total=info["channel_budget_total"], channel_budget_min=info["channel_budget_min"],
        scheme=info["scheme"], dt_fml_ms=float(solver.dt_fml_ms), dt_fine_ms=float(solver.dt_fine_ms),
        orientation=solver.orientation, checkpoint_kind=args.checkpoint_kind,
        history_length=int(setup["models"]["outside"].history_length),
        outside_rest_bias_ua=np.asarray(setup["models"]["outside"].rest_bias),
        inside_rest_bias_ua=np.asarray(setup["models"]["inside"].rest_bias),
        **models_record(minfo),
    )


def _run(args, setup, log, started: str, t_start: float) -> int:
    """The streaming run of ``main`` (F frames): header, frames, ``tissue3d.npz``; 4 when it diverged."""
    graph, solver, F = setup["graph"], setup["solver"], setup["F"]
    out = setup["out"]
    spf = solver.steps_per_frame
    dt = solver.dt_fml_ms
    device = str(jax.devices()[0])
    donate = solver.donate_carry
    numerics = (numerics_label(args.scheme, solver) + ", FastTissueSolver "
                + ("float64" if solver.net_precision == "fp64" else "float64 cells") + f" on {device} "
                f"({jax.default_backend()})")
    if args.scheme == "implicit":
        numerics += (f"; {args.implicit_solver} solve"
                     + (f" (depth {solver.anderson_m})" if solver.implicit_solver == "anderson" else "")
                     + f", {solver.linear_solver} linear system, tol "
                     f"{solver.coupling_tol_mv:g} mV, <= {solver.coupling_iters} trials (non-converged steps are "
                     "counted, the run continues)")
    numerics += (f"; networks {solver.net_precision}"
                 + (" (float32 histories, weights and GEMMs)" if solver.net_precision == "mixed" else "")
                 + ", net chunk " + (f"{solver.net_chunk} junctions" if solver.net_chunk else "off (whole blocks)")
                 + f", carry {'donated' if donate else 'not donated'}")
    for line in header_lines(args, setup, f"ORd11 + FML 3-D tissue (JAX, {device})", numerics):
        log(line)

    # the rest state with bounded memory (the one-batch initial_carry needs ~12 GB for a 100 x 100 x 40 block)
    carry = solver.initial_carry_chunked()
    jax.block_until_ready(carry)
    setup_s = time.perf_counter() - t_start
    frames = np.lib.format.open_memmap(out / "frames_v.npy", mode="w+", dtype=np.float16,
                                       shape=(F + 1, graph.nz, graph.ny, graph.nx))
    v = np.asarray(carry[0])
    frames[0] = graph.as_grid(v).astype(np.float16)
    probe_idx = np.asarray(solver.probe_cells)
    K = F * spf
    step_vrange = np.zeros((K, 2))
    step_iters = np.ones(K, dtype=np.int16)
    step_conv = np.ones(K, dtype=bool)
    step_resid = np.zeros(K, dtype=np.float32)
    step_mismatch = np.zeros(K, dtype=np.float32)
    step_env = np.zeros(K, dtype=np.int32)
    probe_v = np.zeros((F + 1, probe_idx.size))
    probe_v[0] = v[probe_idx]
    nonconv_logged = 0

    # The first call compiles the frame (and integrates frame 0, whose result is used below, not recomputed).
    # A frame function that is first needed later (the unpaced frames after --stop-pacing-after-beat) is
    # compiled here too, on a throw-away frame from the initial state, so the timed loop holds no compilation.
    # With --donate-carry a frame deletes the carry it is given: every frame function is compiled ahead of time
    # without running (solver.precompile), frame 0 then consumes the initial carry, and what the archive needs
    # of the last good state after a stop (its voltages and activation times) is kept as host copies taken before
    # each frame (``kept``), so no donated buffer is touched again.
    log(f"compiling ({graph.n_cells} cells, {graph.n_junctions} FML junctions [{solver.nw} outside + "
        f"{graph.n_junctions - solver.nw} inside], {solver.NB} boundary patches, {spf} steps/frame) ...")
    t0 = time.perf_counter()
    kept = None
    if donate:
        kept = (v, np.asarray(carry[6]))                     # (voltages, activation times) before frame 0
        n_functions = solver.precompile(carry, F)
        first = solver.advance(carry, 0)
        carry = None                                          # donated to frame 0
        jax.block_until_ready(first)
    else:
        first = solver.advance(carry, 0)
        jax.block_until_ready(first)
        seen = {id(solver._frame_function(0))}
        for f in range(1, F):
            fn = solver._frame_function(f)
            if id(fn) not in seen:
                seen.add(id(fn))
                jax.block_until_ready(solver.advance(carry, f))
        n_functions = len(seen)
    compile_s = time.perf_counter() - t0
    log(f"compiled in {compile_s:.1f} s ({n_functions} frame function{'s' if n_functions > 1 else ''}; includes "
        f"frame 0{'; carry donated' if donate else ''}); running {K} macro steps = {K * dt:g} ms")

    diverged_at = None
    frames_done = F
    timed_frames = 0                              # frames integrated in the timed loop (frame 0 is not one)
    run_start = time.perf_counter()
    next_report = run_start + args.progress_every_s
    for f in range(F):
        if f == 0:
            (carry_new, probes_f), first = first, None          # frame 0 came out of the compilation
        else:
            if donate:
                kept = (v, np.asarray(carry[6]))                 # v: the host copy of carry[0] (previous frame)
            carry_new, probes_f = solver.advance(carry, f)
            timed_frames += 1
        rng = np.stack((np.asarray(probes_f["vmin"], dtype=np.float64),
                        np.asarray(probes_f["vmax"], dtype=np.float64)), axis=1)          # (spf, 2)
        bad = ~(np.isfinite(rng).all(axis=1) & (rng[:, 0] >= solver.voltage_floor_mv)
                & (rng[:, 1] <= solver.voltage_ceiling_mv))
        if bad.any():
            diverged_at = (f * spf + int(np.argmax(bad)) + 1) * dt
            log(f"WARNING: diverged at t = {diverged_at:g} ms (V outside [{solver.voltage_floor_mv:g}, "
                f"{solver.voltage_ceiling_mv:g}] mV); stopped, data up to {f * spf * dt:g} ms kept")
            frames_done = f
            break
        carry = carry_new                         # the last good state (kept when the next frame diverges)
        sl = slice(f * spf, (f + 1) * spf)
        step_vrange[sl] = rng
        step_iters[sl] = np.asarray(probes_f["iters"])
        step_conv[sl] = np.asarray(probes_f["converged"])
        step_resid[sl] = np.asarray(probes_f["residual"])
        step_mismatch[sl] = np.asarray(probes_f["mismatch"])
        step_env[sl] = np.asarray(probes_f["n_envelope"])
        if not step_conv[sl].all() and nonconv_logged < 5:
            b = int(np.argmin(step_conv[sl]))
            if args.scheme == "implicit":
                log(f"WARNING: macro endpoint solve did not converge at t = {(f * spf + b) * dt:.6f} ms after "
                    f"{int(step_iters[f * spf + b])} trials (residual {float(step_resid[f * spf + b]):.3e} mV); "
                    "the run continues")
            else:
                log(f"WARNING: corrector rejected at t = {(f * spf + b) * dt:.6f} ms (it moved a voltage by "
                    f"{float(step_resid[f * spf + b]):.3f} mV > {solver.max_corrector_mv:g} mV); "
                    "the predictor was kept")
            nonconv_logged += 1
        v = np.asarray(carry[0])
        frames[f + 1] = graph.as_grid(v).astype(np.float16)
        probe_v[f + 1] = v[probe_idx]
        now = time.perf_counter()
        if now >= next_report or f == F - 1:
            done = (f + 1) / F
            eta = (now - run_start) * (1 - done) / done
            log(f"  t = {(f + 1) * spf * dt:8.1f} ms ({100 * done:5.1f} %)  V in [{rng[:, 0].min():7.2f}, "
                f"{rng[:, 1].max():6.2f}] mV  wall {now - run_start:7.1f} s, eta {eta:7.1f} s")
            next_report = now + args.progress_every_s
    carry_new = None
    run_s = time.perf_counter() - run_start
    if donate and diverged_at is not None:
        v_final, act_final = kept                 # the last good state was donated to the frame that diverged
    else:
        v_final, act_final = np.asarray(carry[0]), np.asarray(carry[6])
    carry = None
    K = frames_done * spf
    frames.flush()
    del frames
    done_ms = frames_done * spf * dt
    # speed of the timed loop: frame 0 ran inside the compilation; a frame that diverged was integrated and counts
    timed_steps = timed_frames * spf
    s_per_ms = run_s / (timed_steps * dt) if timed_steps else float("nan")
    ms_per_step = 1e3 * run_s / timed_steps if timed_steps else float("nan")
    peak = peak_host_memory_gb()
    peak_dev = peak_device_memory_gb()
    log(f"finished {K} steps ({done_ms:g} ms): "
        + (f"frames 1-{timed_frames} in {run_s:.1f} s = {s_per_ms:.3f} s per simulated ms ({ms_per_step:.2f} ms per "
           f"step)" if timed_frames else "no frame after frame 0")
        + f"; compile + frame 0 {compile_s:.1f} s; setup {setup_s:.1f} s"
        + (f"; peak host memory {peak:.2f} GB" if peak is not None else "")
        + (f"; peak device memory {peak_dev:.2f} GB" if peak_dev is not None else ""))
    if K:
        it, cv, rs, mm, en = (step_iters[:K], step_conv[:K], step_resid[:K], step_mismatch[:K], step_env[:K])
        if args.scheme == "implicit":
            log(f"implicit solve  : trials per step mean {it.mean():.3f}, max {int(it.max())}; {int((~cv).sum())} of "
                f"{K} steps not converged; max residual {float(rs.max()):.3e} mV; max commit mismatch "
                f"{float(mm.max()):.3e} uA")
        else:
            log(f"corrector       : max correction {float(rs.max()):.3f} mV; predictor kept in {int((~cv).sum())} of "
                f"{K} steps (trust radius {solver.max_corrector_mv:g} mV)")
        if setup["env"]:
            log(f"plateau envelope: {int(np.count_nonzero(en))} of {K} steps with clipped junctions "
                f"({100.0 * np.count_nonzero(en) / K:.1f} %), max {int(en.max())} of {graph.n_junctions}, "
                f"mean {en.mean():.2f} per step")
    np.savez_compressed(
        out / "tissue3d.npz",
        activation_ms=graph.as_grid(act_final), probe_cells=probe_idx,
        probe_ix=graph.cell_ix[probe_idx], probe_iy=graph.cell_iy[probe_idx],
        probe_iz=graph.cell_iz[probe_idx], probe_voltage_mv=probe_v[:frames_done + 1],
        frame_time_ms=np.arange(frames_done + 1) * args.frame_every_ms, step_vrange_mv=step_vrange[:K],
        step_iters=step_iters[:K], step_converged=step_conv[:K], step_residual_mv=step_resid[:K],
        step_commit_mismatch_ua=step_mismatch[:K], step_n_envelope=step_env[:K],
        final_voltage_mv=graph.as_grid(v_final), completed_ms=done_ms,
        diverged_at_ms=np.nan if diverged_at is None else diverged_at,
        run_wall_s=run_s, setup_wall_s=setup_s, compile_wall_s=compile_s, s_per_simulated_ms=s_per_ms,
        ms_per_macro_step=ms_per_step, peak_host_memory_gb=np.nan if peak is None else peak,
        peak_gpu_memory_gb=np.nan if peak_dev is None else peak_dev,
        run_started=started, precision=solver.net_precision, device=device, engine="jax",
        backend=jax.default_backend(),
        implicit_solver=args.implicit_solver, linear_solver=solver.linear_solver,
        coupling_tol_mv=float(solver.coupling_tol_mv), coupling_iters=int(solver.coupling_iters),
        anderson_m=int(solver.anderson_m), net_chunk=int(solver.net_chunk), net_precision=solver.net_precision,
        donate_carry=bool(donate),
        # the run-record keys shared with tissue2d.npz (runrecord.py); speed of the timed loop as above
        macro_steps=int(K), simulated_ms=float(done_ms), wall_s_per_simulated_s=1e3 * s_per_ms,
        **settings_record(args, setup))
    log(f"saved {out / 'tissue3d.npz'} and {out / 'frames_v.npy'} ({frames_done + 1} frames)")
    return 4 if diverged_at is not None else 0


if __name__ == "__main__":
    sys.exit(main())
