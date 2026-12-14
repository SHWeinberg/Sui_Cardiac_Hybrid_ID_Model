"""Activation maps of the last paced wave and of the wave that returns after pacing stopped.

    numsim.py reentry2d <run folder> [<run folder> ...]
    numsim.py reentry2d <run folder> --out /path/to/reentry.png

For a run made with --stop-pacing-after-beat K: every upward 0 mV crossing (from below -40 mV) after the last
stimulus counts as an activation.  Left: the first activation of every cell after that stimulus (the paced wave and
its way round the disc).  Right: the second activation (the wave that came back out of the disc).  Cells that were
not activated are left blank.  Writes reentry_maps.png into the run folder, or the PNG file given by ``--out``
(one run only; the name must end in .png).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from fml_tissue import paths
from fml_tissue.paths import ConfigError


def activations(z):
    """First and second activation of every cell (ms after the last stimulus, NaN: none) and the last stimulus time."""
    t = z["frame_time_ms"]
    V = z["frame_voltage_mv"].astype(np.float32)
    t_last = (int(z["stop_pacing_after_beat"]) - 1) * float(z["bcl_ms"])
    k0 = int(np.searchsorted(t, t_last))
    W, tt = V[k0:], t[k0:] - t_last
    armed = W[0] < -40.0
    count = np.zeros(W.shape[1], int)
    a1 = np.full(W.shape[1], np.nan)
    a2 = np.full(W.shape[1], np.nan)
    for k in range(1, W.shape[0]):
        armed |= W[k - 1] < -40.0
        up = armed & (W[k - 1] < 0.0) & (W[k] >= 0.0)
        if up.any():
            count[up] += 1
            a1[up & (count == 1)] = tt[k]
            a2[up & (count == 2)] = tt[k]
            armed[up] = False
    return a1, a2, t_last


def plot_reentry_maps(run: Path, out: Path | None = None) -> Path:
    """Write ``reentry_maps.png`` of the run folder ``run`` (or ``out``, a .png path) and return its path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    from fml_tissue.viz.style import FONT_BODY, save_png

    run = Path(run)
    out = run / "reentry_maps.png" if out is None else Path(out)
    if out.suffix != ".png":
        raise ConfigError(f"figures are written as PNG only: {str(out)!r} does not end in .png")
    paths.guard_out(out.parent, "the folder of the figure")
    z = np.load(run / "tissue2d.npz", allow_pickle=False)
    if "stop_pacing_after_beat" not in z.files or int(z["stop_pacing_after_beat"]) < 1:
        raise ConfigError(f"{run}: not a run with --stop-pacing-after-beat (no unpaced part to map)")
    nx, ny = int(z["nx"]), int(z["ny"])
    ix, iy = z["cell_ix"], z["cell_iy"]
    a1, a2, t_last = activations(z)
    plt.rcParams["font.family"] = [FONT_BODY]
    ink, muted, surface = "#1f1f1f", "#6b6b6b", "#fcfcfb"
    ramp = LinearSegmentedColormap.from_list("act", ["#fde7d6", "#f5a36b", "#eb6834", "#b8431a", "#6e2410"])
    ramp.set_bad(surface)
    finite = np.concatenate((a1[np.isfinite(a1)], a2[np.isfinite(a2)]))
    vmax = float(finite.max()) if finite.size else 1.0
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6))
    fig.patch.set_facecolor(surface)
    fig.subplots_adjust(top=0.84, bottom=0.2, wspace=0.18)
    disc = np.zeros((ny, nx))
    disc[iy, ix] = z["in_circle"]
    im = None
    for ax, a, title in ((axes[0], a1, "first activation after the last stimulus"),
                         (axes[1], a2, "second activation: the wave that came back")):
        g = np.full((ny, nx), np.nan)
        g[iy, ix] = a
        im = ax.imshow(np.ma.masked_invalid(g), origin="lower", extent=(0, nx, 0, ny), cmap=ramp, vmin=0, vmax=vmax,
                       interpolation="nearest")
        if disc.any() and not disc.all():
            ax.contour(np.arange(nx) + 0.5, np.arange(ny) + 0.5, disc, levels=[0.5], colors=ink, linewidths=1.0)
        n = int(np.isfinite(a).sum())
        ax.set_title(f"{title}\n{n} cells", loc="left", fontsize=10, color=ink)
        ax.set_xticks([0, nx // 2, nx])
        ax.set_yticks([0, ny // 2, ny])
        ax.tick_params(labelsize=8, colors=muted, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    cax = fig.add_axes([0.3, 0.08, 0.4, 0.025])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("time after the last stimulus (ms); blank = not activated", fontsize=8.5, color=muted)
    cb.ax.tick_params(labelsize=8, colors=muted, length=0)
    cb.outline.set_visible(False)
    fig.suptitle(f"Pacing stopped after beat {int(z['stop_pacing_after_beat'])} (last stimulus at {t_last:g} ms), "
                 f"{nx} x {ny} sheet, disc radius {float(z['circle_radius']):g}, BCL {float(z['bcl_ms']):g} ms",
                 x=0.06, ha="left", fontsize=11.5, color=ink, y=0.97)
    try:
        save_png(fig, out, dpi=150, bbox_inches="tight", facecolor=surface)
    finally:
        plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="numsim.py reentry2d", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="run folder(s) holding tissue2d.npz")
    ap.add_argument("--out", type=Path, default=None,
                    help="the figure (one run only; must end in .png); default <run folder>/reentry_maps.png")
    a = ap.parse_args(argv)
    if a.out is not None and len(a.runs) != 1:
        ap.error("--out names one figure: give one run folder")
    try:
        for run in a.runs:
            print(plot_reentry_maps(run, a.out))
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
