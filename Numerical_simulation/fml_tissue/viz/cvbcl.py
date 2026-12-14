"""The paper's CV-BCL figure: Reference vs FML for the 12 keys (2 GJ classes x 6 junction geometries).

Rule (``report1d.descending`` / ``on_branch``): the CV of the fifth beat; a BCL counts when that beat is captured.
The reference curve is the descending branch from BCL 1000 ms down to its CV minimum (inclusive), so the 2:1 points
whose beat-5 CV rises again are not drawn; the FML curve is drawn at the BCLs of that branch.  All 12 panels share
one y-span (the largest data span of any panel plus ``margin`` x that span on each side), each panel centred on its
own data.  Rows: Strong GJ / Reduced GJ; columns: the junction geometries, titled by their plicate (dp) and
interplicate (dip) distance.  180 x 82 mm at 600 dpi, Nature Communications style (``style.paper_font``); PNG only.
"""
from __future__ import annotations

from pathlib import Path

from fml_tissue.viz import style

MM = 1 / 25.4
ROWS = (("strong", "Strong GJ"), ("weak", "Reduced GJ"))
MESHES = (1, 10, 16, 31, 37, 46)


def cv_bcl_figure(curves: dict, path, legend_fml: str = "FML surrogate (5-seed ensemble)",
                  margin: float = 0.08) -> tuple[float, float]:
    """Draw ``curves[(gj, mesh)] = (reference points, FML points)`` (lists of (BCL, CV)) into ``path``.

    Returns (largest data span, axis span) in cm/s."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    spans = [max(c for pts in v for _, c in pts) - min(c for pts in v for _, c in pts)
             for v in curves.values() if v[0] or v[1]]
    if not spans:
        raise ValueError("no CV-BCL point to draw")
    span = max(spans)
    half = span * (1 + 2 * margin) / 2
    font = style.paper_font()
    rc = {"font.family": "sans-serif", "font.sans-serif": [font] + ([style.FONT_BODY] if font != style.FONT_BODY
                                                                     else []),
          "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
          "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
          "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
          "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.0, "savefig.dpi": 600,
          "mathtext.default": "regular"}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 6, figsize=(180 * MM, 82 * MM), sharex=True)
        fig.subplots_adjust(left=0.115, right=0.975, top=0.83, bottom=0.135, wspace=0.45, hspace=0.34)
        letters = iter("abcdefghijkl")
        for ri, (gj, gname) in enumerate(ROWS):
            for ci, m in enumerate(MESHES):
                ax = axes[ri, ci]
                ref, fml = curves.get((gj, m), ([], []))
                allc = [c for pts in (ref, fml) for _, c in pts]
                if ref:
                    ax.plot(*zip(*ref), "-", color=style.C_REF, lw=1.1, marker="s", ms=2.4, mew=0, zorder=2)
                if fml:
                    ax.plot(*zip(*fml), "--", color=style.C_FML, lw=1.1, marker="o", ms=2.6, mfc="white", mew=0.7,
                            dashes=(3, 1.6), zorder=3)
                if allc:
                    mid = (max(allc) + min(allc)) / 2
                    ax.set_ylim(mid - half, mid + half)
                ax.set_xlim(200, 1030)
                ax.set_xticks([250, 500, 750, 1000])
                ax.yaxis.set_major_locator(MaxNLocator(4))
                ax.text(-0.33, 1.05, next(letters), transform=ax.transAxes, fontsize=8, fontweight="bold",
                        va="bottom")
                if ri == 0:
                    dp, dip = style.GEOMETRY_NM[m]
                    ax.set_title(f"dp = {dp:g} nm\ndip = {dip:g} nm", fontsize=7, pad=4)
            bb = axes[ri, 0].get_position()
            fig.text(0.012, (bb.y0 + bb.y1) / 2, gname, rotation=90, ha="center", va="center", fontsize=7.5,
                     fontweight="bold")
        fig.text(0.042, (axes[0, 0].get_position().y1 + axes[1, 0].get_position().y0) / 2, "CV (cm s$^{-1}$)",
                 rotation=90, ha="center", va="center", fontsize=7.5)
        fig.text(0.545, 0.025, "BCL (ms)", ha="center", fontsize=7.5)
        handles = [Line2D([], [], color=style.C_REF, lw=1.1, marker="s", ms=2.4, mew=0),
                   Line2D([], [], color=style.C_FML, lw=1.1, ls="--", dashes=(3, 1.6), marker="o", ms=2.6,
                          mfc="white", mew=0.7)]
        fig.legend(handles, ["Reference", legend_fml], loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.545, 1.0), handlelength=2.6, columnspacing=2.0)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        style.save_png(fig, path, facecolor="white")
        plt.close(fig)
    return span, 2 * half
