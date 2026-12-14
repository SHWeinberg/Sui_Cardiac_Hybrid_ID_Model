"""How close is a 2-D run to a block in the tissue?  Local conduction delays of every beat.

    numsim.py margin <run folder> [<run folder> ...]

A wave that is about to block slows down first: the delay between two neighbouring cells grows from about 1 ms to
10 ms and more before conduction fails.  For every beat whose wave left the stimulated block this tool reports

* the time the wave needs to cross the sheet;
* the largest delay across one connection and where it is (distance from the pacing site; in the disc, on its rim
  or outside it), measured between the 0 mV crossings (``activation_ms`` of the solver, 0.02 ms resolution) and
  between the -40 mV crossings (interpolated in the frames, good to about 0.3 ms).  In a depressed premature beat
  the upstroke can stall below 0 mV and cross it later on a slow ramp, so the 0 mV value overstates the delay; the
  -40 mV value is the conduction delay;
* the largest delay across a connection of the disc and across a connection on its rim (one cell inside, one
  outside), at 0 mV;
* the diastolic interval that the wave meets at the pacing site, where it enters the disc (the disc cells nearest
  to the pacing site) and at the far end of the sheet: the time from the repolarisation of a cell to -75 mV to its
  next excitation, good to about 1 ms with frames 1 ms apart.  A cell excited before it has fallen to -75 mV has
  no diastolic interval by this measure.

Distances are measured from the pacing site: the corner cell (0, 0) for a corner stimulus (and for an archive that
does not name its stimulus), else the nearest stimulated cell (``stim_mask``).  Only the cells of the wave are used
(excited cells connected to the stimulated block, see ``fml_tissue.analysis.beats``).  ``margin`` returns the
numbers as a dict and writes nothing; ``print_margin`` prints them as a table.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from fml_tissue.analysis.beats import analyze

UPSTROKE_MV = -40.0
REPOLARISED_MV = -75.0


def _num(x):
    """Float or None (instead of NaN)."""
    return float(x) if x is not None and np.isfinite(x) else None


def _nanmax(x):
    x = x[np.isfinite(x)]
    return float(x.max()) if x.size else None


def _nanmedian(x):
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else None


def upstroke_times(t, v, k0: int, k1: int, level: float) -> np.ndarray:
    """First upward crossing of ``level`` of every cell in the frames k0..k1, linear between frames (NaN: none)."""
    seg = v[k0:k1 + 1]
    up = (seg[1:] >= level) & (seg[:-1] < level)
    first = np.argmax(up, axis=0)
    has = up.any(axis=0)
    cols = np.arange(v.shape[1])
    lo, hi = seg[first, cols], seg[first + 1, cols]
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = (level - lo) / (hi - lo)
    out = t[k0 + first] + frac * (t[k0 + first + 1] - t[k0 + first])
    return np.where(has, out, np.nan)


def margin(run_dir: Path, analysis: dict | None = None, masks: list | None = None) -> dict:
    """Conduction margin of every beat.  ``analysis`` and ``masks``: the result of ``analyze(run_dir, masks=masks)``
    when the caller has it already (the beat analysis is then not repeated)."""
    run_dir = Path(run_dir)
    if analysis is None or masks is None:
        masks = []
        analysis = analyze(run_dir, masks=masks)
    r = analysis
    d = np.load(run_dir / "tissue2d.npz", allow_pickle=False)
    t, v, act = d["frame_time_ms"], d["frame_voltage_mv"], d["activation_ms"]
    ja, jb = d["junc_a"], d["junc_b"]
    narrow = d["in_circle"].astype(bool)
    stim = d["stim_mask"].astype(bool)
    ix, iy = d["cell_ix"].astype(float), d["cell_iy"].astype(float)
    bcl = float(d["bcl_ms"])
    nb_all = int(d["nbeats"])
    onsets = (np.asarray(d["stim_onsets_ms"], dtype=np.float64) if "stim_onsets_ms" in d.files
              else np.arange(nb_all) * bcl)
    ends = np.append(onsets[1:], float(d["protocol_total_ms"]) if "protocol_total_ms" in d.files else bcl * nb_all)
    inside = narrow[ja] & narrow[jb]
    rim = narrow[ja] ^ narrow[jb]
    n = v.shape[1]
    # distance from the pacing site: corner (0,0) for a corner stimulus, else the nearest stimulated cell
    corner = str(d["geom_stimulus"]) == "corner" if "geom_stimulus" in d.files else True
    if corner or not stim.any():
        dist = np.hypot(ix, iy)
        mid = np.hypot(0.5 * (ix[ja] + ix[jb]), 0.5 * (iy[ja] + iy[jb]))
    else:
        sx, sy = ix[stim], iy[stim]
        dist = np.sqrt(((ix[:, None] - sx[None, :]) ** 2 + (iy[:, None] - sy[None, :]) ** 2).min(axis=1))
        mid = 0.5 * (dist[ja] + dist[jb])
    # cells where the wave enters the disc (the disc cells closest to the pacing site) and the far end of the sheet
    entry = np.zeros(n, dtype=bool)
    if narrow.any():
        entry[np.argsort(np.where(narrow, dist, np.inf))[:6]] = True
    far = dist >= np.sort(dist)[-6]

    def last_repolarisation(before_ms: np.ndarray, since_ms: np.ndarray, cells: np.ndarray) -> np.ndarray:
        """Last fall below -75 mV of each cell between ``since_ms`` and ``before_ms`` (NaN if there is none)."""
        out = np.full(cells.sum(), np.nan)
        for j, c in enumerate(np.nonzero(cells)[0]):
            if not before_ms[j] >= 0:
                continue
            k = int(np.searchsorted(t, before_ms[j])) - 1          # last frame before the excitation
            k_since = int(np.searchsorted(t, since_ms[j])) if since_ms[j] >= 0 else 0
            below = np.nonzero(v[k_since:k + 1, c] <= REPOLARISED_MV)[0]
            if below.size == 0:
                continue
            seg = v[k_since:k_since + below[-1] + 1, c]            # up to the last frame at rest
            above = np.nonzero(seg > REPOLARISED_MV)[0]
            if above.size:
                out[j] = t[k_since + above[-1] + 1]
        return out

    def where(j: int) -> dict:
        return {"cells": [[int(ix[ja[j]]), int(iy[ja[j]])], [int(ix[jb[j]]), int(iy[jb[j]])]],
                "distance_from_pacing_site_cells": float(mid[j]),
                "where": "disc" if inside[j] else "rim of the disc" if rim[j] else "outside the disc"}

    previous = np.full(n, -1.0)                                     # last excitation of every cell before this beat
    beats = []
    for b, info in enumerate(r["beats"]):
        a = act[b]
        wave = masks[b]
        ok = wave[ja] & wave[jb]
        measured = info["class"] in ("conducted", "blocked downstream", "diverged") and bool(ok.any()) \
            and info["reach_cells"] > 0.0
        if not measured or info["class"] == "not initiated":
            beats.append({"beat": b + 1, "class": info["class"], "cells_excited": info["cells_excited"],
                          "reach_cells": info["reach_cells"]})
            previous = np.where(wave, a, previous)
            continue
        delay = np.where(ok, np.abs(a[ja] - a[jb]), np.nan)
        j = int(np.nanargmax(delay))
        # the same at the upstroke: crossing of -40 mV in the frames of this beat
        k0 = int(np.searchsorted(t, onsets[b], side="left"))
        k1 = min(int(np.searchsorted(t, ends[b], side="right")) - 1, t.size - 1)
        up = upstroke_times(t, v, k0, k1, UPSTROKE_MV)
        up[stim | ~wave] = np.nan                                   # the stimulus itself is not an upstroke
        delay_up = np.abs(up[ja] - up[jb])
        ju = int(np.nanargmax(delay_up)) if np.isfinite(delay_up).any() else None

        def di(cells, a=a, previous=previous, b=b, wave=wave):
            arrive = a[cells]
            rep = last_repolarisation(arrive, previous[cells], cells) if b > 0 else np.full(cells.sum(), np.nan)
            x = arrive - rep
            x = x[np.isfinite(x) & (arrive >= 0) & wave[cells]]
            return float(np.median(x)) if x.size else None

        slow = delay > 5.0
        beats.append({
            "beat": b + 1, "class": info["class"], "cells_excited": info["cells_excited"],
            "reach_cells": info["reach_cells"],
            "time_to_cross_ms": info["last_excitation_after_stimulus_ms"],
            "largest_delay_ms": float(delay[j]),
            "largest_delay_at": where(j),
            "largest_delay_upstroke_ms": _num(delay_up[ju]) if ju is not None else None,
            "largest_delay_upstroke_at": where(ju) if ju is not None else None,
            "connections_slower_than_5_ms": int(np.nansum(slow)),
            "of_which_in_or_at_the_disc": int(np.nansum(slow & (inside | rim))),
            "connections_slower_than_5_ms_upstroke": int(np.nansum(delay_up > 5.0)),
            "largest_delay_narrow_ms": _nanmax(delay[inside]),
            "largest_delay_rim_ms": _nanmax(delay[rim]),
            "median_delay_narrow_ms": _nanmedian(delay[inside]),
            "median_delay_wide_ms": _nanmedian(delay[~inside & ~rim]),
            "largest_delay_upstroke_narrow_ms": _nanmax(delay_up[inside | rim]),
            "diastolic_interval_ms": {"pacing_site": di(stim), "disc_entry": di(entry) if narrow.any() else None,
                                      "far_end": di(far)},
        })
        previous = np.where(wave, a, previous)
    return {"run": str(run_dir), "bcl_ms": bcl, "nbeats": int(d["nbeats"]),
            "stim_amp_ua_per_uf": float(d["stim_amp_ua_per_uf"]) if "stim_amp_ua_per_uf" in d.files else None,
            "classes": r["classes"], "divergence": r["divergence"], "beats": beats}


def _f(x, spec=".1f"):
    return "-" if x is None else format(x, spec)


def print_margin(m: dict) -> None:
    """Print the result of ``margin``: one line per beat, then the delays by region."""
    run = Path(m["run"])
    print(f"{run.parent.name}/{run.name}  BCL {m['bcl_ms']:g} ms  classes {m['classes']}"
          + (f"  (diverged at {m['divergence']['diverged_at_ms']:.0f} ms)" if m["divergence"] else ""))
    print("  beat class               cross   largest delay at 0 mV (where, cells from pacing site)   at -40 mV (where)"
          "          >5 ms 0 mV / -40 mV   disc at -40 mV   DI pacing / disc entry / far end")
    for b in m["beats"]:
        if "time_to_cross_ms" not in b:
            print(f"  {b['beat']:4d} {b['class']:18s} {b['cells_excited']} cells excited, reach {b['reach_cells']:.1f}")
            continue
        w, u = b["largest_delay_at"], b["largest_delay_upstroke_at"]
        di = b["diastolic_interval_ms"]
        print(f"  {b['beat']:4d} {b['class']:18s} {_f(b['time_to_cross_ms']):>6s}  {b['largest_delay_ms']:5.1f} ms "
              f"({w['where']}, {w['distance_from_pacing_site_cells']:.1f})"
              f"{'':6s}{_f(b['largest_delay_upstroke_ms'])} ms ({u['where'] if u else '-'}, "
              f"{_f(u['distance_from_pacing_site_cells']) if u else '-'}){'':4s}"
              f"{b['connections_slower_than_5_ms']:3d} / {b['connections_slower_than_5_ms_upstroke']:3d}{'':8s}"
              f"{_f(b['largest_delay_upstroke_narrow_ms'])}{'':10s}"
              f"{_f(di['pacing_site'], '.0f')} / {_f(di['disc_entry'], '.0f')} / {_f(di['far_end'], '.0f')}")
    # second table: delays by region (0 mV crossings)
    print("  beat  largest delay disc / rim (ms)   median delay disc / outside (ms)   >5 ms in or at the disc")
    for b in m["beats"]:
        if "time_to_cross_ms" not in b:
            continue
        print(f"  {b['beat']:4d}  {_f(b['largest_delay_narrow_ms'], '.2f'):>8s} / "
              f"{_f(b['largest_delay_rim_ms'], '.2f'):<8s}"
              f"{'':15s}{_f(b['median_delay_narrow_ms'], '.2f'):>6s} / {_f(b['median_delay_wide_ms'], '.2f'):<6s}"
              f"{'':21s}{b['of_which_in_or_at_the_disc']:4d}")


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="numsim.py margin", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="run folder(s) holding tissue2d.npz")
    a = ap.parse_args(argv)
    missing = [str(run) for run in a.runs if not (run / "tissue2d.npz").is_file()]
    if missing:
        ap.error("no tissue2d.npz (a run folder of numsim.py run2d) in: " + ", ".join(missing))
    for run in a.runs:
        print_margin(margin(run))
    return 0


if __name__ == "__main__":
    sys.exit(main())
