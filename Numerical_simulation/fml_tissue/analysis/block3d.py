"""Beats, block and reentry of a 3-D run of ``numsim.py run3d`` or ``numsim.py run3d_gpu`` (frames every 1 ms).

    numsim.py block3d <run folder> [--video] [--snap-times MS ...] [--out-dir DIR]

Activation = upward 0 mV crossing of a cell that was below -40 mV since its previous activation (the rule of
``numsim.py reentry2d``), timed by linear interpolation between frames.  Every activation of every cell is kept,
so a cell excited twice inside one BCL window (a returning wave) is counted.

Prints a report to the console (no text file): run and regions, numerics (scheme, implicit-solve and
plateau-envelope statistics when the run recorded them), rhythm, per paced beat the excited cells (outside / in the
ellipsoid), activation span and x reached; plausibility per beat; after the last stimulus the cells activated once /
twice / more, timing of the returning wave, where it re-exits, how long activity lasts.  Writes into the output
folder (``--out-dir``, default the run folder):
  activations.npz      every activation time of every cell (nan-padded), counts, excited cells and V range per frame
  activation_maps.png  first activation of every paced beat on the mid-planes z = nz/2 (x-y) and y = ny/2 (x-z)
  reentry_maps.png     first and second activation after the last stimulus (mid-planes + projection along z)
  activity.png         excited cells (V > -40 mV) over time, outside and inside the ellipsoid; V range
  snapshots.png        V on the two mid-planes at times after the last stimulus (``--snap-times``)
  tissue3d.mp4         (--video) the two mid-planes, 1 ms per frame

The protocol is read from the individual keys of ``tissue3d.npz`` (``bcl``, ``nbeats``, ...); an archive that holds
it as the JSON strings ``settings_json`` / ``info_json`` instead is read too.  The two regions are named by the
labels stored with the run (``region_labels``: junction geometry and gap-junction class of each region's maps),
else "outside" / "ellipsoid".
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from fml_tissue import paths
from fml_tissue.analysis.beats import solver_statistics
from fml_tissue.paths import ConfigError

ARM_MV, ACT_MV, EXCITED_MV = -40.0, 0.0, -40.0
MAX_ACT = 24
INK, MUTED, SURFACE = "#1f1f1f", "#6b6b6b", "#fcfcfb"
# settings stored as individual keys of tissue3d.npz (run3d and run3d_gpu)
SETTING_KEYS = ("bcl", "nbeats", "stop_pacing_after_beat", "stimulus", "stim_amp", "stim_duration_ms",
                "dv_envelope_mv", "dv_envelope_after_ms", "frame_every_ms", "boundary_faces", "outside", "inside",
                "ports", "disc_fraction", "gap_junction_share", "boundary_area_um2", "channel_budget_total",
                "channel_budget_min", "precision", "engine", "device", "scheme", "dt_fine_ms", "dt_fml_ms",
                "linear_solver", "implicit_solver")


def run_settings(z) -> dict:
    """Settings of a run (protocol, regions, numerics) as a dict.

    The keys of ``SETTING_KEYS`` are read where the archive holds them; an archive that holds only the JSON strings
    ``settings_json`` (command-line options) and ``info_json`` is read as a fallback (``info_json`` wins where both
    name a key).  ``stop_pacing_after_beat`` 0 = paced every beat; ``dv_envelope_mv`` 0 = off."""
    if "bcl" in z.files:
        s = {k: z[k].item() for k in SETTING_KEYS if k in z.files}
    elif "settings_json" in z.files:
        import json
        s = dict(json.loads(str(z["settings_json"])))
        if "info_json" in z.files:
            s.update(json.loads(str(z["info_json"])))
        if "precision" in z.files:
            s.setdefault("precision", str(z["precision"]))
    else:
        raise KeyError("tissue3d.npz holds neither the settings keys (bcl, nbeats, ...) nor settings_json")
    s["stop_pacing_after_beat"] = int(s.get("stop_pacing_after_beat") or 0)        # 0 = paced every beat
    s["dv_envelope_mv"] = float(s.get("dv_envelope_mv") or 0.0)                    # 0 = off
    return s


def region_names(z) -> tuple[str, str]:
    """Names of the outside region and of the ellipsoid: the ``region_labels`` stored with the run (junction
    geometry and gap-junction class), else "outside" / "ellipsoid"."""
    if z is not None and "region_labels" in getattr(z, "files", ()):
        labels = [str(x) for x in np.asarray(z["region_labels"]).reshape(-1)]
        if len(labels) == 2 and all(labels):
            return labels[0], labels[1]
    return "outside", "ellipsoid"


def all_activations(frames, t, rflat):
    """Activations and per-frame statistics of ``frames`` (F, nz, ny, nx); ``rflat``: region mask of the N cells.

    Returns the activation times (N, MAX_ACT) (nan-padded), the count per cell, per frame the excited cells (all, in
    the region), V min, V max and V max at x >= 3, the longest stay above -40 mV of every cell (frames) and per
    frame the number of cells above -40 mV for more than 330 ms."""
    F1 = frames.shape[0]
    N = int(np.prod(frames.shape[1:]))
    act = np.full((N, MAX_ACT), np.nan, dtype=np.float64)
    count = np.zeros(N, dtype=np.int64)
    prev = np.asarray(frames[0], dtype=np.float32).reshape(-1)
    armed = prev < ARM_MV
    excited = np.zeros(F1, dtype=np.int64)
    exc_in = np.zeros(F1, dtype=np.int64)
    excited[0] = int(np.count_nonzero(prev > EXCITED_MV))
    exc_in[0] = int(np.count_nonzero(prev[rflat] > EXCITED_MV))
    vmin = np.zeros(F1)
    vmax = np.zeros(F1)
    vmax_away = np.zeros(F1)
    vmin[0], vmax[0] = float(prev.min()), float(prev.max())
    away = np.tile(np.arange(frames.shape[-1]) >= 3, N // frames.shape[-1])     # x >= 3: away from the paced face
    vmax_away[0] = float(prev[away].max())
    run_above = (prev > EXCITED_MV).astype(np.int32)
    longest = run_above.copy()
    n_long = np.zeros(F1, dtype=np.int64)               # cells above -40 mV for more than 330 ms at this frame
    long_frames = int(round(330.0 / (t[1] - t[0]))) if F1 > 1 else 330
    for k in range(1, F1):
        cur = np.asarray(frames[k], dtype=np.float32).reshape(-1)
        armed |= prev < ARM_MV
        up = armed & (prev < ACT_MV) & (cur >= ACT_MV)
        if up.any():
            idx = np.nonzero(up)[0]
            frac = (ACT_MV - prev[idx]) / (cur[idx] - prev[idx])
            tt = t[k - 1] + frac * (t[k] - t[k - 1])
            slot = np.minimum(count[idx], MAX_ACT - 1)
            act[idx, slot] = tt
            count[idx] += 1
            armed[idx] = False
        hot = cur > EXCITED_MV
        excited[k] = int(np.count_nonzero(hot))
        exc_in[k] = int(np.count_nonzero(hot[rflat]))
        vmin[k], vmax[k] = float(cur.min()), float(cur.max())
        vmax_away[k] = float(cur[away].max())
        run_above = np.where(hot, run_above + 1, 0)
        np.maximum(longest, run_above, out=longest)
        n_long[k] = int(np.count_nonzero(run_above > long_frames))
        prev = cur
    return act, count, excited, exc_in, vmin, vmax, vmax_away, longest, n_long


def analyse(run: Path, z, frames, settings: dict) -> dict:
    """Every number of the report (``summary``: the run, rhythm, beats, plausibility, solver statistics) and the
    arrays of the figures."""
    nx, ny, nz = int(z["nx"]), int(z["ny"]), int(z["nz"])
    t = np.asarray(z["frame_time_ms"], dtype=np.float64)
    frames = frames[: t.size]
    region = np.asarray(z["in_region"], dtype=bool)                  # (nz, ny, nx)
    rflat = region.reshape(-1)
    bcl = float(settings["bcl"])
    nbeats = int(settings["nbeats"])
    stop = int(settings["stop_pacing_after_beat"] or 0)
    n_stim = stop if stop else nbeats
    t_last = (n_stim - 1) * bcl
    out_name, in_name = region_names(z)
    completed = float(z["completed_ms"])
    div_ms = float(z["diverged_at_ms"])
    # the beat window (b*bcl, (b+1)*bcl] in which the run diverged, as in analysis/beats.py
    diverged_beat = (None if not np.isfinite(div_ms)
                     else int(min(nbeats - 1, max(0, np.ceil(div_ms / bcl - 1e-12) - 1))))

    def simulated(b):
        """True when beat window b (0-based) was run (at least in part): up to the window of the divergence, else
        every window that starts before the end of the run."""
        return b <= diverged_beat if diverged_beat is not None else b * bcl < completed

    act, count, excited, exc_in, vmin, vmax, vmax_away, longest, n_long = all_activations(frames, t, rflat)
    dt_frame = float(t[1] - t[0]) if t.size > 1 else 1.0
    # plausibility: no cell away from the stimulus (x >= 3) above 60 mV after the first 2.5 ms of a beat,
    # no cell above -40 mV for longer than 330 ms, no divergence
    beat_vmax_away = [float(vmax_away[(t > b * bcl + 2.5) & (t <= (b + 1) * bcl)].max())
                      if np.any((t > b * bcl + 2.5) & (t <= (b + 1) * bcl)) else None for b in range(nbeats)]
    plaus = dict(max_v_away_from_stimulus_by_beat_mv=beat_vmax_away,
                 longest_above_minus40_ms=float(longest.max() * dt_frame),
                 cells_above_minus40_longer_than_330ms=int((longest * dt_frame > 330.0).sum()),
                 diverged=bool(np.isfinite(float(z["diverged_at_ms"]))))
    per_beat = []
    for b in range(nbeats):
        w = (t > b * bcl) & (t <= (b + 1) * bcl)
        long_b = int(n_long[w].max()) if w.any() else 0
        vb = beat_vmax_away[b]
        # None = the window was not simulated (after the end of the run or after the divergence)
        per_beat.append(dict(beat=b + 1, max_v_away_mv=vb, cells_above_minus40_over_330ms=long_b,
                             physiological=(bool(not plaus["diverged"] and long_b == 0 and (vb is None or vb <= 60.0))
                                            if simulated(b) else None)))
    plaus["by_beat"] = per_beat
    N = act.shape[0]
    ix = np.tile(np.arange(nx), ny * nz)

    # ---------------------------------------------------------------- paced beats
    beats = []
    for b in range(n_stim):
        lo, hi = b * bcl, (b + 1) * bcl
        first = np.where((act >= lo) & (act < hi), act, np.inf).min(axis=1)
        hit = np.isfinite(first)
        # C = every cell excited; N = the wave never left the paced face (no cell at x >= 10 excited, type 1);
        # B = the wave left the face but some cells were never excited in this window (block in the tissue, type 2);
        # D = the run diverged in this window; - = not simulated (after the divergence or the end of the run)
        initiated = bool(np.any(hit & (ix >= 10)))
        if diverged_beat is not None and b == diverged_beat:
            cls = "D"
        elif not simulated(b):
            cls = "-"
        else:
            cls = "C" if hit.all() else ("B" if initiated else "N")
        missed = ~hit
        izm, remm = np.divmod(np.nonzero(missed)[0], nx * ny)
        beats.append(dict(
            beat=b + 1, stimulus_ms=lo, cls=cls, excited=int(hit.sum()), excited_outside=int((hit & ~rflat).sum()),
            excited_inside=int((hit & rflat).sum()), inside_total=int(rflat.sum()),
            not_excited_inside=int((missed & rflat).sum()), not_excited_outside=int((missed & ~rflat).sum()),
            not_excited_x_range=[int((remm % nx).min()), int((remm % nx).max())] if (cls == "B") else None,
            first_ms=float(first[hit].min()) if hit.any() else None,
            last_ms=float(first[hit].max()) if hit.any() else None,
            max_x_reached=int(ix[hit].max()) if hit.any() else None))

    # --------------------------------------------- after the last stimulus (returning wave)
    after = np.where(act >= t_last, act, np.nan)
    n_after = np.sum(np.isfinite(after), axis=1)
    srt = np.sort(np.where(np.isfinite(after), after, np.inf), axis=1)
    a1 = np.where(np.isfinite(srt[:, 0]), srt[:, 0] - t_last, np.nan)
    a2 = np.where(np.isfinite(srt[:, 1]), srt[:, 1] - t_last, np.nan) if srt.shape[1] > 1 else np.full(N, np.nan)
    twice = np.isfinite(a2)
    windows_after = []
    for b in range(n_stim, nbeats):
        lo, hi = b * bcl, (b + 1) * bcl
        hit = np.any((act >= lo) & (act < hi), axis=1)
        windows_after.append(dict(window=b + 1, start_ms=lo, cells_activated=int(hit.sum()), simulated=simulated(b),
                                  diverged=diverged_beat is not None and b == diverged_beat))
    active_frames = np.nonzero(excited > 0)[0]
    last_activity = float(t[active_frames[-1]]) if active_frames.size else None
    reentry = dict(
        last_stimulus_ms=t_last, simulated=bool(t_last < completed),
        cells_activated_once_after=int((n_after == 1).sum()), cells_activated_twice_after=int((n_after == 2).sum()),
        cells_activated_3plus_after=int((n_after >= 3).sum()),
        twice_outside=int((twice & ~rflat).sum()), twice_inside=int((twice & rflat).sum()),
        second_activation_ms_after_stim=[float(np.nanmin(a2)), float(np.nanmax(a2))] if twice.any() else None,
        windows_after_pacing=windows_after,
        last_frame_with_excited_cell_ms=last_activity, run_end_ms=float(t[-1]),
        activity_at_end=bool(excited[-1] > 0),
    )
    if twice.any():
        # where the returning wave starts: earliest second activations
        order = np.argsort(np.where(twice, a2, np.inf))[:50]
        izz, rem = np.divmod(order, nx * ny)
        iyy, ixx = np.divmod(rem, nx)
        reentry["earliest_second_activations"] = dict(
            t_ms_after_stim=[float(a2[order[0]]), float(a2[order[-1]])], x_range=[int(ixx.min()), int(ixx.max())],
            y_range=[int(iyy.min()), int(iyy.max())], z_range=[int(izz.min()), int(izz.max())],
            inside_ellipsoid=int(rflat[order].sum()))
    solver = solver_statistics(z, n_junctions=int(z["n_junctions"]) if "n_junctions" in z.files else None)
    summary = dict(run=str(run), regions={"outside": out_name, "inside": in_name}, bcl_ms=bcl, stimuli=n_stim,
                   completed_ms=float(z["completed_ms"]), diverged_at_ms=float(z["diverged_at_ms"]),
                   run_wall_s=float(z["run_wall_s"]), s_per_simulated_ms=float(z["s_per_simulated_ms"]),
                   peak_voltage_mv=float(np.max(vmax)), min_voltage_mv=float(np.min(vmin)),
                   max_activations_per_cell=int(count.max()), rhythm="".join(b["cls"] for b in beats),
                   plausibility=plaus, paced_beats=beats, after_last_stimulus=reentry, solver=solver)
    return dict(summary=summary, t=t, frames=frames, region=region, rflat=rflat, act=act, count=count,
                excited=excited, exc_in=exc_in, vmin=vmin, vmax=vmax, a1=a1, a2=a2, twice=twice,
                bcl=bcl, nbeats=nbeats, stop=stop, n_stim=n_stim, t_last=t_last, out_name=out_name, in_name=in_name)


def _v(x, fmt: str = "{}", none: str = "-") -> str:
    return none if x is None else fmt.format(x)


def numerics_text(settings: dict) -> str:
    """Scheme, micro-step, engine and precision of a run, as far as the archive records them."""
    scheme = settings.get("scheme") or "explicit"        # default when the archive does not record the scheme
    h = settings.get("dt_fine_ms")
    parts = [f"{scheme}, H 0.02 ms" + (f", h {float(h):g} ms" if h is not None else "")]
    if settings.get("engine"):
        parts.append(f"engine {settings['engine']}")
    if settings.get("precision"):
        parts.append(f"precision {settings['precision']}")
    if settings.get("device"):
        parts.append(f"on {settings['device']}")
    return ", ".join(parts)


def solver_lines(solver: dict | None) -> list[str]:
    """Report lines of the implicit-solve, corrector and plateau-envelope statistics (none when the run did not
    record them)."""
    lines = []
    imp = (solver or {}).get("implicit")
    exp_ = (solver or {}).get("explicit")
    env = (solver or {}).get("envelope")
    if imp:
        lines.append(f"implicit solve  : trials per macro step mean {imp['trials_mean']:.3f}, max {imp['trials_max']}; "
                     f"{imp['nonconverged_steps']} of {imp['steps']} steps not converged"
                     + (f"; largest residual {imp['max_residual_mv']:.3e} mV" if imp["max_residual_mv"] is not None
                        else "")
                     + (f"; largest commit mismatch {imp['max_commit_mismatch_ua']:.3e} uA"
                        if imp["max_commit_mismatch_ua"] is not None else ""))
    if exp_:
        lines.append(f"corrector       : largest correction {exp_['max_correction_mv']:.3f} mV; predictor kept in "
                     f"{exp_['predictor_kept_steps']} of {exp_['steps']} macro steps")
    if env:
        lines.append(f"plateau envelope: {env['dv_envelope_mv']:g} mV; {env['steps_with_clipped_junctions']} of "
                     f"{env['steps']} macro steps with clipped junctions, at most {env['max_clipped']}"
                     + (f" of {env['junctions']}" if env.get("junctions") else "")
                     + f" junctions, mean {env['mean_clipped']:.2f}")
    return lines


def report(summary: dict, settings: dict) -> str:
    """The summary as readable text (header, rhythm, per-beat table, plausibility per beat, after the last stimulus)."""
    s = summary
    reg = s["regions"]
    stop = int(settings.get("stop_pacing_after_beat") or 0)
    nbeats = int(settings["nbeats"])
    div = s["diverged_at_ms"]
    L = ["=" * 100,
         f"3-D block: beats, block and reentry of {s['run']}",
         f"outside         : {reg['outside']}, {settings.get('outside', '?')}",
         f"ellipsoid       : {reg['inside']}, {settings.get('inside', '?')}",
         f"protocol        : BCL {s['bcl_ms']:g} ms, {s['stimuli']} stimul{'us' if s['stimuli'] == 1 else 'i'} in "
         f"{nbeats} beat windows" + (f" (pacing stopped after beat {stop})" if stop else " (paced every beat)"),
         f"run             : {s['completed_ms']:g} ms completed, "
         + ("no divergence" if not np.isfinite(div) else f"DIVERGED at {div:g} ms")
         + f"; {s['run_wall_s']:.1f} s = {s['s_per_simulated_ms']:.3f} s per simulated ms",
         "numerics        : " + numerics_text(settings),
         f"voltage         : min {s['min_voltage_mv']:.2f} mV, peak {s['peak_voltage_mv']:.2f} mV; "
         f"activations per cell at most {s['max_activations_per_cell']}",
         f"rhythm          : {s['rhythm']}   (C = every cell excited; N = the wave never left the paced face, no cell "
         "at x >= 10 excited, type 1; B = it left the face but some cells were never excited, block, type 2; "
         "D = the run diverged in this beat; - = not simulated, after the divergence or the end of the run)",
         *solver_lines(s.get("solver")),
         "=" * 100, "",
         "paced beats (activation = 0 mV upstroke after being below -40 mV; first / last = earliest / latest first "
         "activation in the window)",
         f"{'beat':>4} {'stim ms':>8} {'cls':>3} {'excited':>8} {'outside':>8} {'inside':>15} "
         f"{'not exc. in':>11} {'not exc. out':>12} {'x not exc.':>10} {'first ms':>10} {'last ms':>10} {'max x':>5}"]
    for b in s["paced_beats"]:
        xr = b["not_excited_x_range"]
        L.append(f"{b['beat']:>4} {b['stimulus_ms']:>8.1f} {b['cls']:>3} {b['excited']:>8} {b['excited_outside']:>8} "
                 f"{str(b['excited_inside']) + ' / ' + str(b['inside_total']):>15} {b['not_excited_inside']:>11} "
                 f"{b['not_excited_outside']:>12} {_v(xr and f'{xr[0]}-{xr[1]}'):>10} "
                 f"{_v(b['first_ms'], '{:.3f}'):>10} {_v(b['last_ms'], '{:.3f}'):>10} {_v(b['max_x_reached']):>5}")
    p = s["plausibility"]
    L += ["", "plausibility per beat window (no cell away from the stimulus (x >= 3) above 60 mV, "
              "no cell above -40 mV for more than 330 ms, no divergence)",
          f"{'beat':>4} {'max V away from stimulus (mV)':>30} {'cells > -40 mV for > 330 ms':>28} "
          f"{'physiological':>14}"]
    for b in p["by_beat"]:
        L.append(f"{b['beat']:>4} {_v(b['max_v_away_mv'], '{:.3f}'):>30} {b['cells_above_minus40_over_330ms']:>28} "
                 f"{'-' if b['physiological'] is None else ('yes' if b['physiological'] else 'NO'):>14}")
    L.append(f"longest time above -40 mV {p['longest_above_minus40_ms']:g} ms; cells above -40 mV for more than "
             f"330 ms {p['cells_above_minus40_longer_than_330ms']}; diverged {'yes' if p['diverged'] else 'no'}")
    r = s["after_last_stimulus"]
    sec = r["second_activation_ms_after_stim"]
    rows = [("cells activated once / twice / 3 or more", f"{r['cells_activated_once_after']} / "
             f"{r['cells_activated_twice_after']} / {r['cells_activated_3plus_after']}"),
            ("activated twice outside / in the region", f"{r['twice_outside']} / {r['twice_inside']}"),
            ("second activation (ms after the stimulus)", _v(sec and "{:.3f} - {:.3f}".format(*sec))),
            ("beat windows after the pacing stopped", "; ".join(
                f"window {w['window']} (from {w['start_ms']:g} ms) "
                + (f"{w['cells_activated']} cells activated" + (" (the run diverged in it)" if w["diverged"] else "")
                   if w["simulated"] else "not simulated")
                for w in r["windows_after_pacing"]) or "none (paced every beat)")]
    e = r.get("earliest_second_activations")
    if e:
        rows.append(("earliest 50 second activations",
                     f"{e['t_ms_after_stim'][0]:.3f} - {e['t_ms_after_stim'][1]:.3f} ms after the stimulus at "
                     f"x {e['x_range'][0]}-{e['x_range'][1]}, y {e['y_range'][0]}-{e['y_range'][1]}, "
                     f"z {e['z_range'][0]}-{e['z_range'][1]}; {e['inside_ellipsoid']} of them in the region"))
    rows.append(("last frame with an excited cell", f"{_v(r['last_frame_with_excited_cell_ms'], '{:g} ms')} "
                 f"(run end {r['run_end_ms']:g} ms); activity at the end: {'yes' if r['activity_at_end'] else 'no'}"))
    L += ["", f"after the last stimulus ({r['last_stimulus_ms']:g} ms)"
          + ("" if r["simulated"] else f": NOT SIMULATED (run ended at {s['completed_ms']:g} ms)")]
    L += [f"  {k:<42}: {v}" for k, v in rows]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="numsim.py block3d", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--snap-times", type=float, nargs="*", default=None,
                    help="ms after the last stimulus for snapshots.png")
    ap.add_argument("--out-dir", type=Path, default=None, help="where the arrays and figures go "
                    "(default: the run folder; the report is printed)")
    args = ap.parse_args(argv)
    run = args.run
    if not (run / "tissue3d.npz").is_file() or not (run / "frames_v.npy").is_file():
        ap.error(f"{run} holds no tissue3d.npz and frames_v.npy (a run folder of numsim.py run3d / run3d_gpu)")
    out = run if args.out_dir is None else args.out_dir
    try:                                      # absolute output folder; ConfigError when it is unset or blank
        out = Path(paths.guard_out(out, "--out-dir" if args.out_dir is not None else "run folder"))
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(run / "tissue3d.npz", allow_pickle=False)
    settings = run_settings(z)
    frames = np.load(run / "frames_v.npy", mmap_mode="r")
    nx, ny, nz = int(z["nx"]), int(z["ny"]), int(z["nz"])

    res = analyse(run, z, frames, settings)
    summary = res["summary"]
    text = report(summary, settings)
    print(text, flush=True)
    t, frames, region, rflat = res["t"], res["frames"], res["region"], res["rflat"]
    act, count, excited, exc_in = res["act"], res["count"], res["excited"], res["exc_in"]
    vmin, vmax, a1, a2, twice = res["vmin"], res["vmax"], res["a1"], res["a2"], res["twice"]
    bcl, stop, n_stim, t_last = res["bcl"], res["stop"], res["n_stim"], res["t_last"]
    out_name, in_name = res["out_name"], res["in_name"]
    beats = summary["paced_beats"]
    np.savez_compressed(out / "activations.npz", act=act.astype(np.float32), count=count, excited=excited,
                        excited_inside=exc_in, vmin=vmin, vmax=vmax, t=t)

    # ------------------------------------------------------------------ figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    from fml_tissue.viz.style import FONT_BODY, save_png

    plt.rcParams["font.family"] = [FONT_BODY]
    zc, yc = nz // 2, ny // 2
    ramp = LinearSegmentedColormap.from_list("act", ["#fde7d6", "#f5a36b", "#eb6834", "#b8431a", "#6e2410"])
    ramp.set_bad(SURFACE)
    xy_region = region[zc]
    xz_region = region[:, yc, :]

    def planes(values):
        g = values.reshape(nz, ny, nx)
        return g[zc], g[:, yc, :]

    def style(ax, title):
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
        ax.tick_params(labelsize=7.5, colors=MUTED, length=0)
        for s in ax.spines.values():
            s.set_visible(False)

    def outline(ax, mask):
        if min(mask.shape) < 2 or not mask.any() or mask.all():   # nz = 1 (no x-z outline) or nothing to outline
            return
        ax.contour(np.arange(mask.shape[1]) + 0.5, np.arange(mask.shape[0]) + 0.5, mask.astype(float),
                   levels=[0.5], colors=INK, linewidths=0.9)

    # activation maps of the paced beats
    fig, axes = plt.subplots(2, n_stim, figsize=(3.3 * n_stim, 6.2),
                             gridspec_kw=dict(height_ratios=[ny, nz * 1.6]))
    fig.patch.set_facecolor(SURFACE)
    axes = np.atleast_2d(axes).reshape(2, n_stim)
    im = None
    for b in range(n_stim):
        lo, hi = b * bcl, (b + 1) * bcl
        first = np.where((act >= lo) & (act < hi), act, np.inf).min(axis=1) - lo
        first[~np.isfinite(first)] = np.nan
        pxy, pxz = planes(first)
        im = axes[0, b].imshow(np.ma.masked_invalid(pxy), origin="lower", cmap=ramp, vmin=0, vmax=bcl * 0.6,
                               interpolation="nearest", extent=(0, nx, 0, ny))
        outline(axes[0, b], xy_region)
        note = {"-": "not simulated", "D": f"{beats[b]['excited']} cells excited; the run diverged"}.get(
            beats[b]["cls"], f"{beats[b]['excited']} cells excited")
        style(axes[0, b], f"beat {b + 1}: x-y plane z = {zc}\n{note}")
        axes[1, b].imshow(np.ma.masked_invalid(pxz), origin="lower", cmap=ramp, vmin=0, vmax=bcl * 0.6,
                          interpolation="nearest", extent=(0, nx, 0, nz), aspect=1.6)
        outline(axes[1, b], xz_region)
        style(axes[1, b], f"x-z plane y = {yc}")
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.04, pad=0.08)
    cb.set_label("activation time after the stimulus of the beat (ms); blank = not excited", fontsize=8.5, color=MUTED)
    cb.outline.set_visible(False)
    fig.suptitle(f"Paced beats, BCL {bcl:g} ms, stimulus on the x = 0 face; {out_name} outside, {in_name} ellipsoid "
                 "(outlined)", x=0.02, ha="left", fontsize=11, color=INK)
    save_png(fig, out / "activation_maps.png", dpi=140, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)

    # reentry maps
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.4), gridspec_kw=dict(height_ratios=[ny, nz * 1.6]))
    fig.patch.set_facecolor(SURFACE)
    finite = np.concatenate((a1[np.isfinite(a1)], a2[np.isfinite(a2)]))
    vtop = float(finite.max()) if finite.size else 1.0
    proj = np.where(twice.reshape(nz, ny, nx), a2.reshape(nz, ny, nx), np.inf).min(axis=0)
    proj[~np.isfinite(proj)] = np.nan
    for col, (vals, title) in enumerate(((a1, "first activation after the last stimulus"),
                                         (a2, "second activation (returning wave)"))):
        pxy, pxz = planes(vals)
        n = int(np.isfinite(vals).sum())
        im = axes[0, col].imshow(np.ma.masked_invalid(pxy), origin="lower", cmap=ramp, vmin=0, vmax=vtop,
                                 interpolation="nearest", extent=(0, nx, 0, ny))
        outline(axes[0, col], xy_region)
        style(axes[0, col], f"{title}\nx-y plane z = {zc}; {n} cells in the block")
        axes[1, col].imshow(np.ma.masked_invalid(pxz), origin="lower", cmap=ramp, vmin=0, vmax=vtop,
                            interpolation="nearest", extent=(0, nx, 0, nz), aspect=1.6)
        outline(axes[1, col], xz_region)
        style(axes[1, col], f"x-z plane y = {yc}")
    axes[0, 2].imshow(np.ma.masked_invalid(proj), origin="lower", cmap=ramp, vmin=0, vmax=vtop,
                      interpolation="nearest", extent=(0, nx, 0, ny))
    outline(axes[0, 2], region.any(axis=0))
    style(axes[0, 2], f"second activation, earliest along z\n{int(twice.sum())} cells activated twice")
    axes[1, 2].axis("off")
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.04, pad=0.08)
    cb.set_label(f"time after the last stimulus at {t_last:g} ms (ms); blank = not activated", fontsize=8.5,
                 color=MUTED)
    cb.outline.set_visible(False)
    fig.suptitle(f"Pacing stopped after beat {n_stim}: does the wave come back?  {out_name} outside, {in_name} "
                 "ellipsoid", x=0.02, ha="left", fontsize=11, color=INK)
    save_png(fig, out / "reentry_maps.png", dpi=140, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)

    # activity over time
    fig, (a0, a1x) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    fig.patch.set_facecolor(SURFACE)
    # region identities: teal outside, FML orange in the ellipsoid (the blue of the line plots marks Reference only)
    a0.plot(t, excited - exc_in, color="#1b7f79", lw=1.2, label=f"{out_name} outside ({int((~rflat).sum())} cells)")
    a0.plot(t, exc_in, color="#eb6834", lw=1.2, label=f"{in_name} ellipsoid ({int(rflat.sum())} cells)")
    for b in range(n_stim):
        a0.axvline(b * bcl, color=MUTED, lw=0.6, ls=":")
    a0.set_ylabel("cells above -40 mV", fontsize=9, color=MUTED)
    a0.legend(frameon=False, fontsize=8.5)
    a1x.fill_between(t, vmin, vmax, color="#9aa5b1", alpha=0.6, lw=0)
    a1x.set_ylabel("V range (mV)", fontsize=9, color=MUTED)
    a1x.set_xlabel("time (ms); dotted = stimuli", fontsize=9, color=MUTED)
    for ax in (a0, a1x):
        ax.tick_params(labelsize=8, colors=MUTED, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Activity of the block", x=0.02, ha="left", fontsize=11, color=INK)
    save_png(fig, out / "activity.png", dpi=140, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)

    # snapshots after the last stimulus
    snaps = args.snap_times if args.snap_times else [0, 25, 50, 75, 100, 125, 150, 175, 200, 250, 300, 350]
    snaps = [s for s in snaps if t_last + s <= t[-1]]
    if not snaps:
        snaps = [float(x) - t_last for x in np.linspace(t[0], t[-1], 6)]
    vmap = LinearSegmentedColormap.from_list("v", ["#1d3557", "#457b9d", "#a8dadc", "#f1faee", "#f4a261", "#e76f51",
                                                   "#9b2226"])
    fig, axes = plt.subplots(2, len(snaps), figsize=(1.9 * len(snaps), 3.6),
                             gridspec_kw=dict(height_ratios=[ny, nz * 1.6]), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for c, s in enumerate(snaps):
        k = int(np.argmin(np.abs(t - (t_last + s))))
        V = np.asarray(frames[k], dtype=np.float32)
        im = axes[0, c].imshow(V[zc], origin="lower", cmap=vmap, vmin=-90, vmax=40, interpolation="nearest",
                               extent=(0, nx, 0, ny))
        outline(axes[0, c], xy_region)
        axes[1, c].imshow(V[:, yc, :], origin="lower", cmap=vmap, vmin=-90, vmax=40, interpolation="nearest",
                          extent=(0, nx, 0, nz), aspect=1.6)
        outline(axes[1, c], xz_region)
        style(axes[0, c], f"{t_last + s:g} ms")
        style(axes[1, c], "")
        for ax in axes[:, c]:
            ax.set_xticks([])
            ax.set_yticks([])
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.06)
    cb.set_label("V (mV)", fontsize=8.5, color=MUTED)
    cb.outline.set_visible(False)
    fig.suptitle(f"V after the last stimulus ({t_last:g} ms): x-y plane z = {zc} (top), x-z plane y = {yc} (bottom)",
                 x=0.02, ha="left", fontsize=10.5, color=INK)
    save_png(fig, out / "snapshots.png", dpi=140, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)

    if args.video:
        import imageio.v2 as imageio
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw=dict(width_ratios=[1, 1]))
        fig.patch.set_facecolor(SURFACE)
        V0 = np.asarray(frames[0], dtype=np.float32)
        h0 = axes[0].imshow(V0[zc], origin="lower", cmap=vmap, vmin=-90, vmax=40, interpolation="nearest",
                            extent=(0, nx, 0, ny))
        h1 = axes[1].imshow(V0[:, yc, :], origin="lower", cmap=vmap, vmin=-90, vmax=40, interpolation="nearest",
                            extent=(0, nx, 0, nz), aspect=1.6)
        outline(axes[0], xy_region)
        outline(axes[1], xz_region)
        style(axes[0], f"x-y plane z = {zc}")
        style(axes[1], f"x-z plane y = {yc}")
        cb = fig.colorbar(h0, ax=axes, orientation="horizontal", fraction=0.05, pad=0.08)
        cb.set_label("V (mV)", fontsize=8.5, color=MUTED)
        cb.outline.set_visible(False)
        title = fig.suptitle("", x=0.02, ha="left", fontsize=11, color=INK)
        writer = imageio.get_writer(out / "tissue3d.mp4", fps=50, codec="libx264", quality=7, macro_block_size=1)
        for k in range(t.size):
            V = np.asarray(frames[k], dtype=np.float32)
            h0.set_data(V[zc])
            h1.set_data(V[:, yc, :])
            paced = "paced" if (stop == 0 or t[k] < stop * bcl) else "pacing stopped"
            title.set_text(f"t = {t[k]:6.0f} ms   ({paced}; {out_name} outside, {in_name} ellipsoid outlined)")
            fig.canvas.draw()
            img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
            if k == 0:
                h_, w_ = img.shape[0] - img.shape[0] % 2, img.shape[1] - img.shape[1] % 2
            writer.append_data(np.ascontiguousarray(img[:h_, :w_]))
        writer.close()
        plt.close(fig)
    written = [str(out / name) for name in ("activations.npz", "activation_maps.png",
                                            "reentry_maps.png", "activity.png", "snapshots.png")
               + (("tissue3d.mp4",) if args.video else ())]
    print("\n".join(written), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
