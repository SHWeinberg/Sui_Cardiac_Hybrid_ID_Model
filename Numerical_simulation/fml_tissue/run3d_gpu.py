"""3-D ORd11 + FML tissue on the GPU engine (torch + NVRTC CUDA kernels; explicit or implicit scheme, h = H = 0.02 ms).

The block, the regions, the maps and the protocol are those of ``numsim.py run3d`` (the same options; the solver is
built by ``run3d.prepare``); the time loop runs on the GPU engine with every step on the GPU (fused CUDA kernels for
ORd11, the voltage update, the network inputs and the commit; cuBLAS for the networks).  Each region uses one map,
the map of seed ``--seed`` (default 1) of its key.

Schemes (``--scheme``):

* ``explicit`` (default): ``engine_torch.TorchExplicitEngine``, the explicit scheme of the JAX fast engine, one
  predictor-corrector pass per macro step.  The predictor integrates the step with the committed current held; the
  networks at the predicted state give the endpoint current; the corrector integrates the step again from the start
  state with the linear ramp from the committed to the endpoint current.  When the corrector moves a cell voltage
  by more than the trust radius ``max_corrector_mv`` (5 mV) from the predictor, the predictor is kept (a warning is
  logged, the run continues).  Cost: one ORd11 evaluation, two voltage updates and two network evaluations per step.
* ``implicit``: ``engine_torch_implicit.TorchImplicitEngine``, the macro-endpoint scheme of ``FastTissueSolver``
  (``scheme="implicit"``, built with ``dt_fine_ms=0.02``: the engine needs one micro-step per macro step) with a
  Jacobian-free fixed-point solver (``--implicit-solver``): ``picard`` (default; ``FastTissueSolver._picard``,
  x <- x - omega (x - v_trial)) or ``anderson`` (Anderson acceleration of depth ``--anderson-m`` of the same map).
  Each trial is one network evaluation at the guessed endpoint and one voltage update from the start state; the
  step stops when max |v_guess - v_trial| < ``--coupling-tol-mv`` or after ``--coupling-iters`` trials
  (non-converged steps are counted and reported, the run continues).  No Jacobian is formed, so the extra GPU memory
  is a few vectors of N cells on top of the explicit engine; ``--first-layer-cache`` trades one (junctions x 80)
  buffer per region for the history part of the first layer once per step instead of once per trial.  Cost:
  (trials + 1) network evaluations per step.

Precision presets (``--precision``): fp64 (agrees with the JAX engine at rounding level), mixed (float32 networks,
float64 ORd11 and states), mixed-fast (default: float32 networks and ORd11 rates, every state stored and updated in
float64), fp32.

    numsim.py run3d_gpu --preflight                                  # torch, CUDA and NVRTC available?
    numsim.py run3d_gpu                                              # the reentry protocol, 1800 ms
    numsim.py run3d_gpu --until-ms 10 --output-dir X                 # first 10 ms only (smoke test)
    numsim.py run3d_gpu --precision fp64 --seed 2                    # the maps of seed 2, float64
    numsim.py run3d_gpu --scheme implicit                            # macro-endpoint scheme, Picard solver

Needs PyTorch >= 2.8 built for CUDA (torch.cuda._compile_kernel) and an NVIDIA GPU; JAX builds the constants and the
initial state on the host (JAX_PLATFORMS=cpu keeps it off the GPU).

Output folder (``--output-dir``, default $FML_SIM_DIR/run3d_gpu/<auto name>):
``tissue3d.npz`` (the keys of ``numsim.py run3d``: geometry, activation times per beat, probe traces, per-step V
range, run times, settings and the provenance of the maps; plus engine "torch", precision, device and the peak GPU
memory; explicit: the per-step size of the correction and whether the corrector was accepted, and the trust
radius; implicit: the per-step trials, residuals, convergence flags and commit mismatches and the solver settings),
``frames_v.npy`` (float16 cell voltages every ``--frame-every-ms``, memory-mapped); no text file: the progress is
printed to the console only.

Exit status: 0 ok, 1 failed, 2 configuration error (also: --preflight without a usable CUDA GPU), 3 manifest
mismatch, 4 stopped on divergence (V outside [-150, 300] mV or not finite; data up to the last good frame kept).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

from fml_tissue import paths
from fml_tissue.networks import ManifestMismatch
from fml_tissue.paths import ConfigError
from fml_tissue.run3d import add_output_args, add_protocol_args, add_tissue_args, header_lines, prepare, settings_record

PRECISIONS = ("mixed-fast", "mixed", "fp32", "fp64")
IMPLICIT_SOLVERS = ("picard", "anderson")          # engine_torch_implicit (the first is the default)
IMPLICIT_DT_MS = 0.02                              # the implicit GPU engine: one micro-step per macro step, h = H
NONCONV_LOGGED = 5                                 # non-converged / predictor-kept steps reported one by one


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="numsim.py run3d_gpu", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    add_tissue_args(ap)
    add_protocol_args(ap)
    g = ap.add_argument_group("numerics (h = H = 0.02 ms)")
    g.add_argument("--scheme", choices=("explicit", "implicit"), default="explicit",
                   help="explicit (default) = one predictor-corrector pass per macro step; implicit = the "
                        "macro-endpoint solve with a Jacobian-free fixed-point solver (--implicit-solver)")
    g.add_argument("--implicit-solver", choices=IMPLICIT_SOLVERS, default=IMPLICIT_SOLVERS[0],
                   help="implicit: picard (default; FastTissueSolver._picard) or anderson (Anderson acceleration of "
                        "the Picard map)")
    g.add_argument("--coupling-tol-mv", type=float, default=1.0e-3,
                   help="implicit: endpoint tolerance, max |v_guess - v_trial| in mV (default 1e-3)")
    g.add_argument("--coupling-iters", type=int, default=300, help="implicit: maximum trials per macro step")
    g.add_argument("--anderson-m", type=int, default=5, help="implicit anderson: depth (stored differences)")
    g.add_argument("--first-layer-cache", action="store_true",
                   help="implicit: compute the history part of the networks' first layer once per step (as "
                        "FastTissueSolver) instead of once per trial; one more (junctions x 80) buffer per region "
                        "(0.38 GB in float32 on the 100 x 100 x 40 block)")
    g.add_argument("--precision", default="mixed-fast", choices=PRECISIONS,
                   help="mixed-fast (default): float32 networks and ORd11 rates, float64 states; mixed: float32 "
                        "networks, float64 ORd11; fp32; fp64 (rounding-level agreement with the JAX engine)")
    g.add_argument("--preflight", action="store_true",
                   help="check torch, CUDA and NVRTC and print the GPU; exit 0 when usable, else 2 (nothing written)")
    add_output_args(ap)
    return ap.parse_args(argv)


def preflight() -> int:
    """0 when PyTorch with CUDA and NVRTC kernels is usable here, else 2 with instructions."""
    try:
        import torch
    except Exception as exc:
        print(f"ERROR: the GPU engine needs PyTorch with CUDA ({type(exc).__name__}: {exc}).  Install it with\n"
              "    pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128\n"
              "and run on a node with an NVIDIA GPU; alternative: the JAX engine, numsim.py run3d (a small block on "
              "the CPU, or the full block with a CUDA build of jaxlib).", file=sys.stderr, flush=True)
        return 2
    if not torch.cuda.is_available():
        print(f"ERROR: PyTorch {torch.__version__} sees no CUDA GPU (torch.cuda.is_available() is False).  Run on a "
              "GPU node (e.g. sbatch -p <gpu partition> --gpus-per-node=1 ...), or use the JAX engine on the CPU "
              "(numsim.py run3d with a small block).", file=sys.stderr, flush=True)
        return 2
    if not hasattr(torch.cuda, "_compile_kernel"):
        print(f"ERROR: PyTorch {torch.__version__} has no torch.cuda._compile_kernel (NVRTC kernels need torch >= "
              "2.8 built for CUDA)", file=sys.stderr, flush=True)
        return 2
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, device {torch.cuda.get_device_name(0)} "
          f"({torch.cuda.get_device_properties(0).total_memory / 2 ** 30:.0f} GB)")
    return 0


def default_implicit_out(args) -> Path:
    """$FML_SIM_DIR/run3d_gpu/<size>_BCL<bcl>_nb<n>_stop<k>_implicit-<solver>-<precision>_<stamp> (``run3d.prepare``
    names the explicit runs <...>_explicit-<precision>_<stamp>)."""
    stop = int(args.stop_pacing_after_beat or 0)
    return Path(paths.sim_root()) / "run3d_gpu" / (
        f"{args.nx}x{args.ny}x{args.nz}_BCL{args.bcl:g}_nb{args.nbeats}_stop{stop}_implicit-{args.implicit_solver}-"
        f"{args.precision}_{time.strftime('%Y%m%d_%H%M%S')}")


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.preflight:
        return preflight()
    t_start = time.perf_counter()
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    if preflight() != 0:
        return 2
    try:
        if args.scheme == "implicit":
            if not (args.coupling_tol_mv > 0.0 and math.isfinite(args.coupling_tol_mv)):
                raise ConfigError("--coupling-tol-mv must be positive")
            if args.coupling_iters < 1 or args.anderson_m < 1:
                raise ConfigError("--coupling-iters and --anderson-m must be at least 1")
            if args.output_dir is None:
                args.output_dir = default_implicit_out(args)
            setup = prepare(args, engine="torch", scheme="implicit", dt_fine_ms=IMPLICIT_DT_MS)
            if setup["solver"].substeps != 1:
                raise ConfigError("the implicit GPU engine needs one micro-step per macro step (h = H)")
        else:
            ignored = [name for name, given in (
                ("--implicit-solver", args.implicit_solver != IMPLICIT_SOLVERS[0]),
                ("--coupling-tol-mv", args.coupling_tol_mv != 1e-3), ("--coupling-iters", args.coupling_iters != 300),
                ("--anderson-m", args.anderson_m != 5), ("--first-layer-cache", args.first_layer_cache)) if given]
            if ignored:
                print(f"WARNING: {', '.join(ignored)} only act with --scheme implicit; this run is explicit",
                      file=sys.stderr, flush=True)
            setup = prepare(args, engine="torch", scheme="explicit", dt_fine_ms="auto")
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


def _run(args, setup, log, started: str, t_start: float) -> int:
    import torch

    from fml_tissue.engine_torch import TorchExplicitEngine

    graph, solver, F = setup["graph"], setup["solver"], setup["F"]
    out = setup["out"]
    device = torch.cuda.get_device_name(0)
    implicit = args.scheme == "implicit"
    if implicit:
        method = args.implicit_solver + (f" (depth m = {args.anderson_m})"
                                         if args.implicit_solver == "anderson" else "")
        numerics = (f"implicit (macro endpoint), H = h = {solver.dt_fml_ms:g} ms, Jacobian-free {method} solve, tol "
                    f"{args.coupling_tol_mv:g} mV, <= {args.coupling_iters} trials (non-converged steps are counted, "
                    f"the run continues)" + ("; first-layer cache" if args.first_layer_cache else "")
                    + f", precision {args.precision}, GPU engine on {device}")
    else:
        numerics = f"explicit, H = h = {solver.dt_fml_ms:g} ms, precision {args.precision}, GPU engine on {device}"
    for line in header_lines(args, setup, "ORd11 + FML 3-D tissue (GPU engine)", numerics):
        log(line)

    if implicit:
        from fml_tissue.engine_torch_implicit import TorchImplicitEngine
        eng = TorchImplicitEngine(solver, precision=args.precision, solver=args.implicit_solver,
                                  coupling_tol_mv=args.coupling_tol_mv, coupling_iters=args.coupling_iters,
                                  anderson_m=args.anderson_m, first_layer_cache=args.first_layer_cache)
    else:
        eng = TorchExplicitEngine(solver, precision=args.precision)
    eng.load_carry(solver.initial_carry())
    torch.cuda.synchronize()
    sizes = [k for k in eng.ensemble_sizes if k]
    log(f"networks on the GPU: {' + '.join(str(k) for k in sizes)} per evaluation (outside + inside)"
        + ("; ensemble means as in the JAX engine" if any(k > 1 for k in sizes) else "")
        + ("; implicit: (trials + 1) evaluations per step" if implicit else "; explicit: 2 evaluations per step"))
    setup_s = time.perf_counter() - t_start
    spf = solver.steps_per_frame
    frames = np.lib.format.open_memmap(out / "frames_v.npy", mode="w+", dtype=np.float16,
                                       shape=(F + 1, graph.nz, graph.ny, graph.nx))
    frames[0] = graph.as_grid(eng.voltages().double().cpu().numpy()).astype(np.float16)
    vr = torch.empty((spf, 2), dtype=eng.ion_dtype, device=eng.dev)
    probe_idx = eng.probe_idx
    K = F * spf
    step_vrange = np.zeros((K, 2))
    # per-step solver records of both schemes (the keys of numsim.py run3d)
    step_iters = np.ones(K, dtype=np.int16)
    step_conv = np.ones(K, dtype=bool)
    step_resid = np.zeros(K, dtype=np.float32)
    step_mismatch = np.zeros(K, dtype=np.float32)
    nonconv_logged = 0
    probe_v = np.zeros((F + 1, probe_idx.numel()))
    probe_v[0] = eng.voltages()[probe_idx].double().cpu().numpy()
    diverged_at = None
    frames_done = F
    run_start = time.perf_counter()
    next_report = run_start + args.progress_every_s
    for f in range(F):
        eng.run_steps(f * spf, spf, vr)
        rng = vr.double().cpu().numpy()
        bad = ~(np.isfinite(rng).all(axis=1) & (rng[:, 0] >= solver.voltage_floor_mv)
                & (rng[:, 1] <= solver.voltage_ceiling_mv))
        if bad.any():
            diverged_at = (f * spf + int(np.argmax(bad)) + 1) * solver.dt_fml_ms
            log(f"WARNING: diverged at t = {diverged_at:g} ms (V outside [{solver.voltage_floor_mv:g}, "
                f"{solver.voltage_ceiling_mv:g}] mV); stopped, data up to {f * spf * solver.dt_fml_ms:g} ms kept")
            frames_done = f
            break
        sl = slice(f * spf, (f + 1) * spf)
        step_vrange[sl] = rng
        rec = eng.records
        step_iters[sl] = rec["iters"]
        step_conv[sl] = rec["converged"]
        step_resid[sl] = rec["residual_mv"]
        step_mismatch[sl] = rec["mismatch_ua"]
        if not step_conv[sl].all() and nonconv_logged < NONCONV_LOGGED:
            b = int(np.argmin(step_conv[sl]))
            t_bad = (f * spf + b) * solver.dt_fml_ms
            if implicit:
                log(f"WARNING: macro endpoint solve did not converge at t = {t_bad:.6f} ms after "
                    f"{int(step_iters[f * spf + b])} trials (residual {float(step_resid[f * spf + b]):.3e} mV); "
                    "the run continues")
            else:
                log(f"WARNING: corrector rejected at t = {t_bad:.6f} ms (it moved a voltage by "
                    f"{float(step_resid[f * spf + b]):.3f} mV > {eng.max_corrector_mv:g} mV); the predictor was kept")
            nonconv_logged += 1
        v = eng.voltages()
        frames[f + 1] = graph.as_grid(v.double().cpu().numpy()).astype(np.float16)
        probe_v[f + 1] = v[probe_idx].double().cpu().numpy()
        now = time.perf_counter()
        if now >= next_report or f == F - 1:
            done = (f + 1) / F
            eta = (now - run_start) * (1 - done) / done
            log(f"  t = {(f + 1) * spf * solver.dt_fml_ms:8.1f} ms ({100 * done:5.1f} %)  V in "
                f"[{rng[:, 0].min():7.2f}, {rng[:, 1].max():6.2f}] mV  wall {now - run_start:7.1f} s, eta {eta:7.1f} s"
                + (f", trials/step {step_iters[:(f + 1) * spf].mean():.2f}" if implicit else ""))
            next_report = now + args.progress_every_s
    torch.cuda.synchronize()
    run_s = time.perf_counter() - run_start
    K = frames_done * spf
    frames.flush()
    del frames
    c = eng.carry_numpy()
    done_ms = frames_done * spf * solver.dt_fml_ms
    peak_gb = torch.cuda.max_memory_allocated() / 2 ** 30
    s_per_ms = run_s / max(done_ms, 1e-9)
    log(f"finished {K} steps ({done_ms:g} ms) in {run_s:.1f} s = {s_per_ms:.3f} s per simulated ms "
        f"({1e3 * run_s / max(K, 1):.2f} ms per step); setup {setup_s:.1f} s; peak GPU memory {peak_gb:.2f} GB")
    it, cv, rs, mm = step_iters[:K], step_conv[:K], step_resid[:K], step_mismatch[:K]
    if implicit:
        if K:
            log(f"implicit solve  : trials per step mean {it.mean():.3f}, max {int(it.max())}; {int((~cv).sum())} of "
                f"{K} steps not converged; max residual {float(rs.max()):.3e} mV; max commit mismatch "
                f"{float(mm.max()):.3e} uA")
        extra = dict(step_iters=it, step_converged=cv, step_residual_mv=rs, step_commit_mismatch_ua=mm,
                     implicit_solver=args.implicit_solver, coupling_tol_mv=float(eng.tol),
                     coupling_iters=int(eng.iters_max), anderson_m=int(eng.m), picard_relax=float(eng.omega0),
                     coupling_min_relax=float(eng.min_relax), first_layer_cache=bool(eng.first_layer_cache))
    else:
        if K:
            log(f"corrector       : max correction {float(rs.max()):.3f} mV; predictor kept in {int((~cv).sum())} of "
                f"{K} steps (trust radius {eng.max_corrector_mv:g} mV)")
        extra = dict(step_converged=cv, step_residual_mv=rs, max_corrector_mv=float(eng.max_corrector_mv))
    pidx = np.asarray(solver.probe_cells)
    np.savez_compressed(
        out / "tissue3d.npz",
        activation_ms=graph.as_grid(c["act"]), probe_cells=pidx,
        probe_ix=graph.cell_ix[pidx], probe_iy=graph.cell_iy[pidx],
        probe_iz=graph.cell_iz[pidx], probe_voltage_mv=probe_v[:frames_done + 1],
        frame_time_ms=np.arange(frames_done + 1) * args.frame_every_ms, step_vrange_mv=step_vrange[:K],
        final_voltage_mv=graph.as_grid(c["v"]), completed_ms=done_ms,
        diverged_at_ms=np.nan if diverged_at is None else diverged_at,
        run_wall_s=run_s, setup_wall_s=setup_s, s_per_simulated_ms=s_per_ms,
        ms_per_macro_step=1e3 * run_s / max(K, 1), run_started=started, precision=args.precision,
        device=device, engine="torch", peak_gpu_memory_gb=peak_gb,
        outside_networks_per_step=int(eng.ensemble_sizes[0]), inside_networks_per_step=int(eng.ensemble_sizes[1]),
        macro_steps=int(K), simulated_ms=float(done_ms), wall_s_per_simulated_s=1e3 * s_per_ms,
        **{**settings_record(args, setup), **extra})
    log(f"saved {out / 'tissue3d.npz'} and {out / 'frames_v.npy'} ({frames_done + 1} frames)")
    return 4 if diverged_at is not None else 0


if __name__ == "__main__":
    sys.exit(main())
