"""One beat of several 3-D runs side by side: activation maps on the mid-planes, region outlined.

    numsim.py compare3d --beat 4 --out /path/to/compare.png <run folder> <run folder> ...

Each run needs ``tissue3d.npz`` (from ``numsim.py run3d`` or ``numsim.py run3d_gpu``) and ``activations.npz``
(from ``numsim.py block3d``; ``--activations`` points elsewhere when the analysis was written with ``--out-dir``).
Blank = not excited in that beat (0 mV upstroke after being below -40 mV).  ``--out`` must end in .png.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from fml_tissue import paths
from fml_tissue.analysis.block3d import run_settings
from fml_tissue.paths import ConfigError


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="numsim.py compare3d", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--beat", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True, help="the figure (.png)")
    ap.add_argument("--activations", type=Path, nargs="*", default=None,
                    help="activations.npz of each run, in the order of the runs (default: <run>/activations.npz)")
    args = ap.parse_args(argv)
    if args.activations is not None and len(args.activations) != len(args.runs):
        ap.error("--activations needs one file per run")
    if args.beat < 1:
        ap.error("--beat counts from 1")
    if args.out.suffix != ".png":
        print(f"ERROR: figures are written as PNG only: {str(args.out)!r} does not end in .png", file=sys.stderr)
        return 2
    try:
        paths.guard_out(args.out.parent, "the folder of --out")
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    from fml_tissue.viz.style import FONT_BODY, save_png

    plt.rcParams["font.family"] = [FONT_BODY]
    ink, muted, surface = "#1f1f1f", "#6b6b6b", "#fcfcfb"
    ramp = LinearSegmentedColormap.from_list("act", ["#fde7d6", "#f5a36b", "#eb6834", "#b8431a", "#6e2410"])
    ramp.set_bad(surface)
    n = len(args.runs)
    fig, axes = plt.subplots(n, 2, figsize=(10.5, 3.6 * n), gridspec_kw=dict(width_ratios=[1, 1], hspace=0.55),
                             squeeze=False)
    fig.patch.set_facecolor(surface)
    im = None
    for r, run in enumerate(args.runs):
        print(f"run {r + 1}: {run}")
        z = np.load(run / "tissue3d.npz", allow_pickle=False)
        a = np.load(run / "activations.npz" if args.activations is None else args.activations[r])
        bcl = float(run_settings(z)["bcl"])
        region = np.asarray(z["in_region"], dtype=bool)
        nz, ny, nx = region.shape
        act = a["act"].astype(np.float64)
        lo, hi = (args.beat - 1) * bcl, args.beat * bcl
        first = np.where((act >= lo) & (act < hi), act, np.inf).min(axis=1) - lo
        first[~np.isfinite(first)] = np.nan
        g = first.reshape(nz, ny, nx)
        ex_in = int(np.isfinite(first)[region.reshape(-1)].sum())
        sa = tuple(float(s) for s in z["semi_axes"])
        iz, iy, ix = np.nonzero(region)
        layers = (f"clear layers above/below {iz.min()}/{nz - 1 - iz.max()}" if iz.size else "no region cells")
        for c, (img, reg, ext, title, aspect) in enumerate((
                (g[nz // 2], region[nz // 2], (0, nx, 0, ny), f"x-y plane z = {nz // 2}", 1.0),
                (g[:, ny // 2, :], region[:, ny // 2, :], (0, nx, 0, nz), f"x-z plane y = {ny // 2}", 1.0))):
            ax = axes[r, c]
            im = ax.imshow(np.ma.masked_invalid(img), origin="lower", cmap=ramp, vmin=0, vmax=0.6 * bcl,
                           interpolation="nearest", extent=ext, aspect=aspect)
            if min(reg.shape) >= 2 and reg.any() and not reg.all():
                ax.contour(np.arange(reg.shape[1]) + 0.5, np.arange(reg.shape[0]) + 0.5, reg.astype(float),
                           levels=[0.5], colors=ink, linewidths=0.9)
            ax.tick_params(labelsize=7, colors=muted, length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            if c == 0:
                ax.set_title(f"run {r + 1}: semi-axes {sa[0]:g}, {sa[1]:g}, {sa[2]:g}; {layers}\nbeat {args.beat}: "
                             f"{ex_in} of {int(region.sum())} region cells excited", loc="left", fontsize=9, color=ink)
            else:
                ax.set_title(title, loc="left", fontsize=9, color=muted)
        axes[r, 0].set_ylabel(f"x-y, z = {nz // 2}", fontsize=8, color=muted)
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.03, pad=0.06)
    cb.set_label(f"activation time after the beat-{args.beat} stimulus (ms); blank = not excited", fontsize=8.5,
                 color=muted)
    cb.outline.set_visible(False)
    fig.suptitle(f"Beat {args.beat} of {n} run{'s' if n > 1 else ''} (planar stimulus on x = 0)",
                 x=0.02, ha="left", fontsize=11, color=ink)
    try:
        save_png(fig, args.out, dpi=140, bbox_inches="tight", facecolor=surface)
    finally:
        plt.close(fig)
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
