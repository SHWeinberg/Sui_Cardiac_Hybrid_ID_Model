#!/usr/bin/env python3
"""Figure 4: CV restitution of the 50-cell cable, FEM reference vs FML surrogate.  Drawn only from Figure4_data.csv of
this folder (numpy + matplotlib, nothing else).

    python make_figure.py              ->  ../Figure4.png   (A: 6 junction geometries, B: I_Na scaled to 40-160 %)
    python make_figure.py --panel B    ->  ../Figure4_panelB.png (only the I_Na block; --panel A likewise)

Figure4_data.csv, one row per curve point (BCL and CV only):
  panel        A (junction geometry varied, control I_Na) or B (I_Na scaled, mesh 1)
  gj           strong / weak (= reduced GJ coupling)
  mesh, dp_nm, dip_nm   mesh index of the files (1, 10, 16, 31, 37, 46 = meshes 1-6 of the paper) and its plicate /
               interplicate cleft widths
  ina_pct      I_Na in % of control
  bcl_ms       basic cycle length
  cv_fem_cm_s, cv_fml_cm_s   CV of the FEM reference and of the FML surrogate (nan: no captured beat)
A: CV of beat 5, the FEM curve from BCL 1000 ms down to its CV minimum.  B: CV of the last beat of runs in steady 1:1
capture, the FEM curve from BCL 1000 ms down to its first non-captured BCL.

Layout: 180 mm wide, rows Strong / Reduced GJ.  y-axes: A one y-span for the block, each panel centred on its own
data; B one y-range per row.  Reference blue squares, FML surrogate orange dashed open circles.
"""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("FML_FIGURE_OUT") or HERE.parent)       # FML_paper_figures/
MM = 1 / 25.4
C_REF, C_FML = "#2a78d6", "#eb6834"
ROWS = (("strong", "Strong GJ"), ("weak", "Reduced GJ"))
MESHES = (1, 10, 16, 31, 37, 46)            # the 6 junction geometries of block A, left to right
MARGIN = 0.08
YLAB = "CV (cm s$^{-1}$)"


def rc():
    names = {f.name for f in font_manager.fontManager.ttflist}
    fonts = (["Nimbus Sans"] if "Nimbus Sans" in names else []) + ["DejaVu Sans"]
    return {"font.family": "sans-serif", "font.sans-serif": fonts,
            "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
            "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
            "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
            "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.0, "savefig.dpi": 600,
            "mathtext.default": "regular"}


def _rows(panel):
    with open(HERE / "Figure4_data.csv") as f:
        return [r for r in csv.DictReader(f) if r["panel"] == panel]


def _curves(rows, column):
    """{(gj, column index): (bcl, FEM CV, FML CV) rows, BCL descending} for the values of `column`, in order."""
    keys = sorted({float(r[column]) for r in rows}) if column == "ina_pct" else list(MESHES)
    data = {}
    for gj, _ in ROWS:
        for ci, k in enumerate(keys):
            pts = [(float(r["bcl_ms"]), float(r["cv_fem_cm_s"]), float(r["cv_fml_cm_s"]))
                   for r in rows if r["gj"] == gj and float(r[column]) == k]
            data[gj, ci] = np.array(sorted(pts, reverse=True), dtype=float)
    return data, keys


def load_A():
    rows = _rows("A")
    data, keys = _curves(rows, "mesh")
    geom = {int(r["mesh"]): (float(r["dp_nm"]), float(r["dip_nm"])) for r in rows}
    return data, ["$d_p$ = {:g} nm\n$d_{{ip}}$ = {:g} nm".format(*geom[m]) for m in keys]


def load_B():
    data, keys = _curves(_rows("B"), "ina_pct")
    return data, ["$I_{Na}$\n%d %%" % round(s) for s in keys]


def draw(ax, d):
    ax.plot(d[:, 0], d[:, 1], "-", color=C_REF, lw=1.1, marker="s", ms=2.4, mew=0, zorder=2)
    ok = np.isfinite(d[:, 2])
    ax.plot(d[ok, 0], d[ok, 2], "--", color=C_FML, lw=1.1, marker="o", ms=2.6, mfc="white", mew=0.7,
            dashes=(3, 1.6), zorder=3)
    ax.set_xlim(200, 1030)
    ax.set_xticks([250, 500, 750, 1000])
    ax.yaxis.set_major_locator(MaxNLocator(4))
    v = d[:, 1:].ravel()
    return v[np.isfinite(v)]


def figure(panels, out_png):
    blocks = [(p, *{"A": load_A, "B": load_B}[p](), {"A": "centre", "B": "row"}[p]) for p in panels]
    nc = 6
    row_h, head, title_h, gap, foot = 28.5, 6.0, 9.0, 7.0, 11.0                      # mm
    nb = len(blocks)
    H = head + nb * (title_h + 2 * row_h) + (nb - 1) * gap + foot
    L, R = 0.115, 0.975
    with plt.rc_context(rc()):
        fig = plt.figure(figsize=(180 * MM, H * MM))
        first = None
        for bi, (letter, data, titles, ymode) in enumerate(blocks):
            top = H - head - title_h - bi * (title_h + 2 * row_h + gap)
            gs = GridSpec(2, nc, figure=fig, left=L, right=R, top=top / H, bottom=(top - 2 * row_h) / H,
                          wspace=0.45, hspace=0.34)
            spans = [np.ptp(v[np.isfinite(v)]) for d in data.values() for v in [d[:, 1:].ravel()]]
            half = max(spans) * (1 + 2 * MARGIN) / 2
            axes = np.empty((2, nc), dtype=object)
            for ri, (gj, gname) in enumerate(ROWS):
                if ymode == "row":
                    v = np.concatenate([data[gj, ci][:, 1:].ravel() for ci in range(nc)])
                    v = v[np.isfinite(v)]
                    pad = MARGIN * np.ptp(v)
                for ci in range(nc):
                    ax = axes[ri, ci] = fig.add_subplot(gs[ri, ci], sharex=first)
                    first = first or ax
                    vals = draw(ax, data[gj, ci])
                    if ymode == "row":
                        ax.set_ylim(v.min() - pad, v.max() + pad)
                        ax.tick_params(labelleft=ci == 0)
                    else:
                        mid = 0.5 * (vals.max() + vals.min())
                        ax.set_ylim(mid - half, mid + half)
                    if ri == 0:
                        ax.tick_params(labelbottom=False)
                        ax.set_title(titles[ci], fontsize=7, pad=4)
                bb = axes[ri, 0].get_position()
                fig.text(0.012, (bb.y0 + bb.y1) / 2, gname, rotation=90, ha="center", va="center", fontsize=7.5,
                         fontweight="bold")
            fig.text(0.042, (axes[0, 0].get_position().y1 + axes[1, 0].get_position().y0) / 2, YLAB,
                     rotation=90, ha="center", va="center", fontsize=7.5)
            if nb > 1:
                fig.text(0.008, (top + title_h - 1.0) / H, letter, ha="left", va="top", fontsize=11,
                         fontweight="bold")
        fig.text(0.5 * (L + R), 2.5 / H, "BCL (ms)", ha="center", fontsize=7.5)
        hs = [Line2D([], [], color=C_REF, lw=1.1, marker="s", ms=2.4, mew=0),
              Line2D([], [], color=C_FML, lw=1.1, ls="--", dashes=(3, 1.6), marker="o", ms=2.6, mfc="white",
                     mew=0.7)]
        fig.legend(hs, ["FEM reference", "FML surrogate"], loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.545, 1.0), handlelength=2.6, columnspacing=2.0)
        fig.savefig(out_png, facecolor="white")
        plt.close(fig)
    return H


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", choices=("AB", "A", "B"), default="AB")
    a = ap.parse_args()
    out = OUT / {"AB": "Figure4.png", "A": "Figure4_panelA.png", "B": "Figure4_panelB.png"}[a.panel]
    print(out, "(180 x %.0f mm)" % figure(a.panel, out))
