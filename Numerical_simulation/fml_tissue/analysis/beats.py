"""Beat-by-beat analysis of a saved 2-D run: capture, type of conduction failure, APD90, diastolic interval.

    numsim.py beats <run folder> [<run folder> ...] [--initiation-radius 10]

Every beat is put into one of these classes:

    conducted           every cell of the sheet was excited
    not initiated       the wave failed at the pacing site: nothing was excited farther than
                        ``--initiation-radius`` cells (default 10 = 1 mm) from the stimulated block
    blocked downstream  the wave left the pacing site (excited cells beyond that radius) but did
                        not excite the whole sheet
    unpaced             a cycle after the last stimulus of a run with ``--stop-pacing-after-beat`` K
                        (key ``stop_pacing_after_beat``; -1, 0 or missing = paced every beat);
                        all its excited cells are counted
    diverged            the beat in which the surrogate left the hard voltage bounds; the run was
                        stopped and saved up to that time, later beats are "not simulated"

A cell is *excited* in a beat when it crosses 0 mV upwards from a take-off potential below -40 mV (lowest voltage
between the stimulus of the beat and the crossing).  Cells that the stimulus pushes above 0 mV before they have
repolarised below -40 mV are a "plateau response", not an excitation.  The wave of a beat is the set of excited
cells connected to the stimulated block through excited cells; excited cells without such a path are counted
separately ("excited away from the wave").  For a diverged beat the excitation before the divergence is kept
(``conducted_before_divergence``) and the cells where the voltage first became unphysiological are reported.

Also reported per beat: time of the last excitation after the stimulus, reach of the wave, excited cells outside
the disc and in the disc (columns o/d, named by the region labels stored with the run, ``region_labels``, default
outside/disc), and the median peak voltage, APD90 and preceding diastolic interval of both regions.  APD90 is
measured on the saved frames, from the 0 mV crossing to the first frame below V_peak - 0.9 (V_peak - V_rest); for
the stimulated cells the peak is taken after the stimulus artefact.

Per run, over the paced beats after the first two: "1:1 capture" (no beat not initiated) and "1:1 conduction"
(every beat conducted); the highest voltage of the stimulated cells (within 5 ms of a delivered stimulus) and of
all other cells; the run time stored with the data; from the per-step solver records, when the archive holds
them, the implicit solve (trials per macro step, non-converged steps, largest endpoint residual and commit
mismatch) and the plateau envelope (steps with clipped junctions, largest number of clipped junctions in one step).

``analyze`` returns all of this as a dict and writes nothing; ``print_run`` prints it as a table (``numsim.py
run2d`` prints it at the end of a run).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

TAKE_OFF_MV = -40.0
TAKE_OFF_WINDOW_MS = 10.0
CLASSES = ("conducted", "not initiated", "blocked downstream", "diverged", "not simulated", "unpaced")
LETTER = {"conducted": "C", "not initiated": "N", "blocked downstream": "B", "diverged": "D", "not simulated": "-",
          "unpaced": "U"}


def _scalar(data, key, default=None):
    if key not in data.files:
        return default
    value = data[key]
    return value.item() if value.ndim == 0 else value.tolist()


def analyze(run_dir: Path, initiation_radius: float = 10.0, masks: list | None = None) -> dict:
    """The beat analysis of one run folder as a dict (see the module docstring).

    ``masks``: a list that receives, per beat, the cells of the wave (boolean array)."""
    run_dir = Path(run_dir)
    d = np.load(run_dir / "tissue2d.npz", allow_pickle=False)
    t, v = d["frame_time_ms"], d["frame_voltage_mv"]
    act = d["activation_ms"]                       # (nbeats, N) absolute time of the 0 mV crossing, -1 = none
    narrow = d["in_circle"].astype(bool)           # the disc ('narrow' in the result keys, the rest 'wide')
    # labels of the two regions (outside the disc, disc) stored by the driver; default outside/disc
    labels = [str(x) for x in d["region_labels"]] if "region_labels" in d.files else ["outside", "disc"]

    def lab(inside) -> str:
        return labels[1] if inside else labels[0]

    stim = d["stim_mask"].astype(bool)
    ix, iy = d["cell_ix"].astype(float), d["cell_iy"].astype(float)
    bcl, nbeats = float(d["bcl_ms"]), int(d["nbeats"])
    # the pacing protocol: the onset of every stimulus and the end of its beat window (multiples of bcl when the
    # archive stores no onsets)
    onsets = (np.asarray(d["stim_onsets_ms"], dtype=np.float64) if "stim_onsets_ms" in d.files
              else np.arange(nbeats) * bcl)
    total_ms = float(d["protocol_total_ms"]) if "protocol_total_ms" in d.files else bcl * nbeats
    cycle = np.diff(np.append(onsets, total_ms))                    # length of every beat window
    uniform = bool(np.allclose(cycle, cycle[0]))
    v_rest = float(v[0].mean())
    n = v.shape[1]
    dt = float(np.median(np.diff(t)))
    diverged_at = _scalar(d, "diverged_at_ms")
    diverged_at = None if diverged_at is None or not np.isfinite(diverged_at) else float(diverged_at)
    completed = float(t[-1])
    # the beat in which the run diverged: stimulus b at onsets[b], its cycle is (onsets[b], onsets[b + 1]]
    diverged_beat = (None if diverged_at is None
                     else int(min(nbeats - 1, max(0, np.searchsorted(onsets, diverged_at - 1e-12, side="right") - 1))))
    stim_ms = _scalar(d, "stim_duration_ms", 2.0)
    stop_after = _scalar(d, "stop_pacing_after_beat", -1)          # -1 (run2d) or 0 (3-D) = paced every beat
    paced_beats = nbeats if stop_after is None or int(stop_after) < 1 else min(nbeats, int(stop_after))
    warnings = []
    back = max(1, int(round(TAKE_OFF_WINDOW_MS / dt)))
    # distance of every cell from the stimulated block, in cell lengths
    sx, sy = ix[stim], iy[stim]
    dist = np.sqrt(((ix[:, None] - sx[None, :]) ** 2 + (iy[:, None] - sy[None, :]) ** 2).min(axis=1)) if stim.any() \
        else np.zeros(n)

    ja, jb = (d["junc_a"], d["junc_b"]) if "junc_a" in d.files else (np.zeros(0, int), np.zeros(0, int))

    def wave_of(excited: np.ndarray) -> np.ndarray:
        """Excited cells connected to the stimulated block through excited cells."""
        if ja.size == 0:
            return excited
        seed = excited & (dist <= 1.5)                        # the block and the cells next to it
        wave = seed.copy()
        both = excited[ja] & excited[jb]
        a_, b_ = ja[both], jb[both]
        while True:
            grow = np.zeros(n, dtype=bool)
            grow[b_[wave[a_]]] = True
            grow[a_[wave[b_]]] = True
            grow &= ~wave
            if not grow.any():
                return wave
            wave |= grow

    repol_prev = np.full(n, np.nan)                           # end of the previous AP of every cell
    beats = []
    for b in range(nbeats):
        a = act[b]
        crossed = a >= 0.0
        take_off = np.full(n, np.nan)
        foot_ms = np.full(n, np.nan)
        t_stim = float(onsets[b])
        k_stim = int(np.searchsorted(t, t_stim, side="left"))        # frame of this stimulus
        for c in np.nonzero(crossed)[0]:
            k = int(np.searchsorted(t, a[c], side="right")) - 1      # last frame at or before the crossing
            lo = max(0, min(k_stim, k - back))               # from the stimulus (at least 10 ms) to the crossing
            seg = v[lo:k + 1, c]
            take_off[c] = seg.min()
            foot_ms[c] = a[c] - t[lo + int(np.argmin(seg))]          # time from the lowest voltage to the crossing
        excited = crossed & (take_off <= TAKE_OFF_MV)
        plateau = crossed & ~excited

        t_next = np.full(n, t[-1] + 1.0)
        for later in range(b + 1, nbeats):                    # the AP of a cell ends before its next 0 mV crossing
            nxt = act[later]
            first = (nxt >= 0.0) & (t_next > t[-1])
            t_next[first] = nxt[first]
        apd = np.full(n, np.nan)
        peak = np.full(n, np.nan)
        repol = np.full(n, np.nan)
        k_after = int(np.searchsorted(t, t_stim + stim_ms + 3.0))   # first frame clear of the stimulus artefact
        for c in np.nonzero(crossed)[0]:                      # excited cells and plateau responses
            k0 = int(np.searchsorted(t, a[c]))
            k1 = int(np.searchsorted(t, t_next[c]))
            if stim[c]:
                k0 = min(max(k0, k_after), max(k1 - 1, 0))
            seg = v[k0:k1, c]
            if seg.size < 2:
                continue
            kp = int(np.argmax(seg))
            peak[c] = seg[kp]
            level = peak[c] - 0.9 * (peak[c] - v_rest)
            below = np.nonzero(seg[kp:] < level)[0]
            if below.size:
                repol[c] = t[k0 + kp + below[0]]
                apd[c] = repol[c] - a[c]
        di = a - repol_prev
        di[~excited] = np.nan
        peak[~excited] = np.nan                               # statistics over excited cells only
        apd[~excited] = np.nan

        def med(x, sel):
            x = x[sel & np.isfinite(x)]
            return float(np.median(x)) if x.size else None

        # excited, but not by the wave of this stimulus; an unpaced cycle has no stimulated wave: every excited
        # cell counts
        away = excited & ~wave_of(excited) if b < paced_beats else np.zeros(n, dtype=bool)
        excited = excited & ~away
        n_exc = int(excited.sum())
        if masks is not None:
            masks.append(excited.copy())
        reach = float(dist[excited].max()) if n_exc else 0.0
        if diverged_beat is not None and b == diverged_beat:
            kind = "diverged"
        elif (diverged_beat is not None and b > diverged_beat) or t_stim >= completed:
            kind = "not simulated"
        elif b >= paced_beats:
            kind = "unpaced"
        elif n_exc == n:
            kind = "conducted"
        elif reach <= initiation_radius:
            kind = "not initiated"
        else:
            kind = "blocked downstream"
        missing = ~excited
        beats.append({
            "beat": b + 1, "stimulus_ms": t_stim, "bcl_ms": float(cycle[b]), "class": kind,
            "conducted_before_divergence": bool(n_exc == n) if kind == "diverged" else None,
            "cells_excited": n_exc, "cells_plateau_response": int(plateau.sum()),
            "cells_excited_away_from_the_wave": int(away.sum()),
            "excited_wide": int((excited & ~narrow).sum()), "excited_narrow": int((excited & narrow).sum()),
            "reach_cells": reach,
            "last_excitation_after_stimulus_ms": float(a[excited].max() - t_stim) if n_exc else None,
            "not_excited": None if kind != "blocked downstream" else {
                "cells": int(missing.sum()), "wide": int((missing & ~narrow).sum()),
                "narrow": int((missing & narrow).sum()),
                "nearest_to_pacing_site_cells": float(dist[missing].min()),
                "column_range": [int(ix[missing].min()), int(ix[missing].max())],
                "row_range": [int(iy[missing].min()), int(iy[missing].max())]},
            "peak_mv": {"wide": med(peak, ~narrow & ~stim), "narrow": med(peak, narrow)},
            "apd90_ms": {"wide": med(apd, ~narrow), "narrow": med(apd, narrow)},
            "diastolic_interval_ms": {"wide": med(di, ~narrow), "narrow": med(di, narrow),
                                      "pacing_site": med(di, stim)},
            "cells_without_apd90": int(np.sum(excited & ~np.isfinite(apd))),
        })
        repol_prev = np.where(crossed, repol, repol_prev)     # NaN when the AP was cut short
        if n_exc and float(a[excited].max() - t_stim) > 0.8 * float(cycle[b]):
            warnings.append(f"beat {b + 1}: the wave needed more than 0.8 BCL to cross the sheet; late cells may be "
                            "booked in the next cycle")

    later_beats = beats[2:paced_beats]                       # the unpaced cycles are not part of the 1:1 statistics
    counts = {k: sum(1 for x in later_beats if x["class"] == k) for k in CLASSES}
    decided = bool(later_beats) and counts["diverged"] == 0 and counts["not simulated"] == 0
    one_to_one_capture = decided and counts["not initiated"] == 0
    one_to_one_conduction = decided and counts["conducted"] == len(later_beats)
    peak_all = v.max(axis=0)
    divergence = None
    if diverged_at is not None:
        # the first frame with a voltage outside [-100, 60] mV away from the pacing site, and the cell farthest
        # outside; the stimulated block and the cells next to it overshoot 60 mV during every stimulus and are left
        # out.  Only the last 20 ms before the stop are searched: earlier overshoots are not the runaway
        odd_all = (v > 60.0) | (v < -100.0)
        odd_all[t < diverged_at - 20.0] = False
        odd = odd_all.copy()
        odd[:, dist <= 1.5] = False
        frames = np.nonzero(odd.any(axis=1))[0]
        k = int(frames[0]) if frames.size else v.shape[0] - 1
        if frames.size:
            dev = np.abs(v[k] - np.clip(v[k], -100.0, 60.0))
            dev[~odd[k]] = -1.0
            c = int(np.argmax(dev))
        else:                                                 # runaway between the last two frames: largest jump
            jump = np.abs(v[-1] - v[max(0, v.shape[0] - 2)])
            jump[stim] = -1.0
            c = int(np.argmax(jump))
        # peaks of the run itself: the frames in which the instability grows are left out
        k_clean = max(1, k - 5)
        peak_all = v[:k_clean].max(axis=0)
        first_cells = [{"column": int(ix[j]), "row": int(iy[j]), "region": lab(narrow[j]),
                        "voltage_mv": float(v[k, j])} for j in np.nonzero(odd[k])[0]] if frames.size else []
        divergence = {
            "diverged_at_ms": diverged_at, "data_kept_until_ms": completed,
            "beat": diverged_beat + 1,
            "after_stimulus_ms": float(diverged_at - onsets[diverged_beat]),
            "first_unphysiological_frame_ms": float(t[k]) if frames.size else None,
            "cell": {"column": int(ix[c]), "row": int(iy[c]), "region": lab(narrow[c]),
                     "voltage_mv": float(v[k, c]), "distance_from_pacing_site_cells": float(dist[c])},
            "cells_unphysiological_in_that_frame": {"wide": int((odd[k] & ~narrow).sum()),
                                                    "narrow": int((odd[k] & narrow).sum())} if frames.size else None,
            "first_cells": first_cells,
            "diverged_beat_conducted_before": bool(beats[diverged_beat]["conducted_before_divergence"]),
            "diverged_beat_time_to_cross_ms": beats[diverged_beat]["last_excitation_after_stimulus_ms"],
        }
    timing = {k: _scalar(d, k) for k in ("run_wall_s", "compile_wall_s", "ms_per_macro_step", "macro_steps",
                                         "simulated_ms", "wall_s_per_simulated_s", "figures_video_wall_s",
                                         "total_program_wall_s", "engine", "run_started")}
    solver_stats = solver_statistics(d, n_junctions=int(ja.size))
    step_t = np.asarray(d["step_time_ms"], dtype=np.float64)
    since_stim = step_t - onsets[np.clip(np.searchsorted(onsets, step_t, side="right") - 1, 0, nbeats - 1)]
    stim_steps = (since_stim <= 5.0) & (step_t <= onsets[paced_beats - 1] + 5.0)
    stages = (np.asarray(d["pacing_stages"], dtype=np.float64).reshape(-1, 2).tolist()
              if "pacing_stages" in d.files else [[bcl, nbeats]])
    return {
        "run": run_dir.name, "scheme": str(d["scheme"]), "bcl_ms": bcl, "nbeats": nbeats,
        "uniform_pacing": uniform, "stim_onsets_ms": onsets.tolist(), "protocol_total_ms": total_ms,
        "pacing_stages": stages,
        "stim_amp_ua_per_uf": _scalar(d, "stim_amp_ua_per_uf"), "stim_duration_ms": _scalar(d, "stim_duration_ms"),
        "stop_pacing_after_beat": int(stop_after if stop_after is not None else -1),
        "region_labels": labels,                              # outside the disc, disc
        "initiation_radius_cells": float(initiation_radius),
        "classes": "".join(LETTER[x["class"]] for x in beats),
        "rhythm": "".join("1" if x["class"] == "conducted" else "0" for x in beats),
        "after_first_two_beats": {"beats": len(later_beats), **counts, "one_to_one_capture": one_to_one_capture,
                                  "one_to_one_conduction": one_to_one_conduction},
        "divergence": divergence, "warnings": warnings,
        # step_vmax_mv is the highest voltage of the sheet at every macro step (0.02 ms); within 5 ms of a
        # stimulus that maximum is reached in the stimulated cells (delivered stimuli only)
        "peak_stimulated_cells_mv": float(d["step_vmax_mv"][stim_steps].max()),
        "peak_other_cells_mv": float(peak_all[~stim].max()),
        "peak_other_cells_median_mv": float(np.median(peak_all[~stim])),
        "timing": timing,
        "solver": solver_stats,
        "beats": beats,
    }


def solver_statistics(d, n_junctions: int | None = None) -> dict:
    """Implicit-solve, corrector and plateau-envelope statistics from the per-step records of an archive (None when
    absent)."""
    out = {"implicit": None, "explicit": None, "envelope": None}
    scheme = str(d["scheme"]) if "scheme" in d.files else ""
    if scheme == "implicit" and "step_iters" in d.files and np.asarray(d["step_iters"]).size:
        it = np.asarray(d["step_iters"])
        conv = np.asarray(d["step_converged"], dtype=bool) if "step_converged" in d.files else np.ones(it.size, bool)
        res = np.asarray(d["step_residual_mv"], dtype=np.float64) if "step_residual_mv" in d.files else None
        mis = (np.asarray(d["step_commit_mismatch_ua"], dtype=np.float64)
               if "step_commit_mismatch_ua" in d.files else None)
        out["implicit"] = {"steps": int(it.size), "trials_mean": float(it.mean()), "trials_max": int(it.max()),
                           "nonconverged_steps": int((~conv).sum()),
                           "max_residual_mv": None if res is None else float(res.max()),
                           "max_commit_mismatch_ua": None if mis is None else float(mis.max())}
    if scheme == "explicit" and "step_residual_mv" in d.files and np.asarray(d["step_residual_mv"]).size:
        res = np.asarray(d["step_residual_mv"], dtype=np.float64)
        conv = np.asarray(d["step_converged"], dtype=bool) if "step_converged" in d.files else np.ones(res.size, bool)
        out["explicit"] = {"steps": int(res.size), "max_correction_mv": float(res.max()),
                           "predictor_kept_steps": int((~conv).sum())}
    env_mv = _scalar(d, "dv_envelope_mv")
    if (env_mv is not None and np.isfinite(env_mv) and env_mv > 0.0 and "step_n_envelope" in d.files
            and np.asarray(d["step_n_envelope"]).size):
        env = np.asarray(d["step_n_envelope"])
        out["envelope"] = {"dv_envelope_mv": float(env_mv), "steps": int(env.size),
                           "steps_with_clipped_junctions": int(np.count_nonzero(env)), "max_clipped": int(env.max()),
                           "mean_clipped": float(env.mean()), "junctions": n_junctions}
    return out


def fmt(x, spec=".1f"):
    return "-" if x is None else format(x, spec)


def print_run(r: dict) -> None:
    """Print the result of ``analyze``: a summary of the run, then one line per beat."""
    after = r["after_first_two_beats"]
    amp = r["stim_amp_ua_per_uf"]
    uniform = r.get("uniform_pacing", True)
    print(f"{r['run']}  (scheme {r['scheme']}, "
          + (f"BCL {r['bcl_ms']:g} ms" if uniform else
             f"{r['nbeats']} stimuli in stages BCL:N "
             + " ".join(f"{b:g}:{int(n)}" for b, n in r["pacing_stages"]))
          + (f", stimulus {amp:g} uA/uF x {r['stim_duration_ms']:g} ms" if amp is not None else "") + ")")
    print(f"  conducted beats {r['rhythm']} (classes {r['classes']}"
          + (", U = unpaced cycle after the last stimulus" if "U" in r["classes"] else "")
          + "); after the first two beats: "
          + ("1:1 capture and conduction" if after["one_to_one_conduction"] else
             f"1:1 capture, {after['blocked downstream']} of {after['beats']} blocked downstream"
             if after["one_to_one_capture"] else
             f"{after['conducted']} of {after['beats']} conducted, {after['not initiated']} not initiated, "
             f"{after['blocked downstream']} blocked downstream"
             + (", run diverged" if r.get("divergence") else ""))
          + f"; peak voltage: stimulated cells {r['peak_stimulated_cells_mv']:.1f} mV, other cells "
            f"{r['peak_other_cells_mv']:.1f} mV (median {r['peak_other_cells_median_mv']:.1f})")
    dv = r.get("divergence")
    if dv:
        c = dv["cell"]
        print(f"  DIVERGED at t = {dv['diverged_at_ms']:g} ms (beat {dv['beat']}, {dv['after_stimulus_ms']:.0f} ms "
              f"after its stimulus; that beat had "
              + ("crossed the whole sheet" if dv["diverged_beat_conducted_before"] else "not crossed the whole sheet")
              + f" before); data kept until {dv['data_kept_until_ms']:g} ms; "
              + (f"first unphysiological voltage in the saved frames at t = "
                 f"{dv['first_unphysiological_frame_ms']:g} ms, "
                 f"cell (column {c['column']}, row {c['row']}) in the {c['region']} region, {c['voltage_mv']:.0f} mV"
                 if dv["first_unphysiological_frame_ms"] is not None else
                 "no unphysiological voltage in the saved frames before the stop"))
    for w in r.get("warnings", []):
        print("  WARNING:", w)
    tm = r["timing"]
    if tm.get("run_wall_s") is not None:
        print(f"  run time stored with the data: {tm['run_wall_s']:.1f} s simulation "
              f"({tm['ms_per_macro_step']:.2f} ms per macro step, engine {tm.get('engine')})"
              + (f", whole program {tm['total_program_wall_s']:.1f} s" if tm.get("total_program_wall_s") else ""))
    sv = r.get("solver") or {}
    imp, exp_, env = sv.get("implicit"), sv.get("explicit"), sv.get("envelope")
    if imp:
        print(f"  implicit solve: trials per macro step mean {imp['trials_mean']:.3f}, max {imp['trials_max']}; "
              f"{imp['nonconverged_steps']} of {imp['steps']} steps not converged"
              + (f"; largest residual {imp['max_residual_mv']:.3e} mV" if imp["max_residual_mv"] is not None else "")
              + (f"; largest commit mismatch {imp['max_commit_mismatch_ua']:.3e} uA"
                 if imp["max_commit_mismatch_ua"] is not None else ""))
    if exp_:
        print(f"  corrector: largest correction {exp_['max_correction_mv']:.3f} mV; predictor kept in "
              f"{exp_['predictor_kept_steps']} of {exp_['steps']} macro steps")
    if env:
        print(f"  plateau envelope ({env['dv_envelope_mv']:g} mV): {env['steps_with_clipped_junctions']} of "
              f"{env['steps']} macro steps with clipped junctions, at most {env['max_clipped']}"
              + (f" of {env['junctions']}" if env.get("junctions") else "")
              + f" junctions, mean {env['mean_clipped']:.2f}")
    lab = r.get("region_labels", ["outside", "disc"])
    print(f"  regions: outside the disc = {lab[0]}, disc = {lab[1]}  (columns o/d = outside/disc)")
    print("  beat  stimulus" + ("" if uniform else "  BCL") + "  class               excited  outside/disc  reach  "
          "last exc.   peak o/d      APD90 o/d   DI at pacing site")
    for b in r["beats"]:
        print(f"  {b['beat']:4d}  {b['stimulus_ms']:7.0f}" + ("" if uniform else f"  {b.get('bcl_ms', 0.0):3.0f}")
              + f"   {b['class']:18s} {b['cells_excited']:7d}  "
              f"{b['excited_wide']:8d}/{b['excited_narrow']:<4d} {b['reach_cells']:5.1f}  "
              f"{fmt(b['last_excitation_after_stimulus_ms']):>8s}   "
              f"{fmt(b['peak_mv']['wide']):>5s}/{fmt(b['peak_mv']['narrow']):<5s}   "
              f"{fmt(b['apd90_ms']['wide'], '.0f'):>4s}/{fmt(b['apd90_ms']['narrow'], '.0f'):<4s}    "
              f"{fmt(b['diastolic_interval_ms']['pacing_site'], '.0f'):>5s}"
              + (f"    plateau response in {b['cells_plateau_response']} cells" if b["cells_plateau_response"] else ""))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="numsim.py beats", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--initiation-radius", type=float, default=10.0,
                    help="cells; a wave that excites nothing beyond this distance from the stimulated block "
                         "was not initiated")
    a = ap.parse_args(argv)
    missing = [str(run) for run in a.runs if not (run / "tissue2d.npz").is_file()]
    if missing:
        ap.error("no tissue2d.npz (a run folder of numsim.py run2d) in: " + ", ".join(missing))
    for run in a.runs:
        print_run(analyze(run, a.initiation_radius))
    return 0


if __name__ == "__main__":
    sys.exit(main())
