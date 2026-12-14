#!/usr/bin/env python3
"""Figure 2: network configuration (memory and source) against the reconstruction error of the closed-loop cable.
Drawn from Figure2_data.csv of this folder (32 RMSE values; extract_data.py).

    python make_figure.py          ->  ../Figure2.png

  a-d  RMSE of phi_m (all 50 cells, all 10 beats) vs the FEM reference for Strong / Reduced coupling x BCL 300 / 200 ms,
       source phi_m + gamma(hj) / phi_m only, memory 0.24 / 0.5 / 1 / 2 ms (mesh 1, dp = dip = 10 nm)
  e    table: mean and max over the four cases (best of each row in bold)"""
import csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figure_common as FC  # noqa: E402  (output folder, fml_tissue on sys.path)
from fml_tissue.viz import style
FC.install_fem_reference()
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

MM = 1 / 25.4
FIG = FC.OUT
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [style.paper_font(), style.FONT_BODY],
    "font.size": 6.5, "axes.titlesize": 6.3, "axes.labelsize": 6.8, "xtick.labelsize": 5.8, "ytick.labelsize": 5.8,
    "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.2, "ytick.major.size": 2.2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": style.INK, "text.color": style.INK, "axes.labelcolor": style.INK, "savefig.dpi": 600,
    "mathtext.default": "regular"})
MEMORY = (12, 25, 50, 100)
MEM_TEXT = {12: "0.24", 25: "0.5", 50: "1", 100: "2"}
MEM_COLOR = {12: "#a6c8f0", 25: "#5a98e0", 50: "#2160b4", 100: "#0c2c60"}
INPUTS = (("cablemix120_hj", "$\\phi_m + \\gamma(hj)$"), ("cablemix120", "$\\phi_m$ only"))
CASES = (("strong", 300), ("strong", 200), ("weak", 300), ("weak", 200))
COUPLING = {"strong": "Strong coupling", "weak": "Reduced coupling"}


def rmse_all():
    """{(gj, BCL, source, memory samples): RMSE of phi (mV)} from Figure2_data.csv."""
    ds = {"phi+hj": "cablemix120_hj", "phi": "cablemix120"}
    nm = {v: k for k, v in MEM_TEXT.items()}
    with open(Path(__file__).resolve().parent / "Figure2_data.csv") as f:
        return {(r["gj"], int(r["bcl_ms"]), ds[r["source"]], nm[r["memory_ms"]]): float(r["rmse_mv"])
                for r in csv.DictReader(f)}


def main():
    R = rmse_all()
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 7,
                         "ytick.labelsize": 6.5, "mathtext.default": "it"})
    fig = plt.figure(figsize=(180 * MM, 92 * MM))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.52], left=0.07, right=0.99, top=0.80, bottom=0.02,
                          wspace=0.12, hspace=0.32)
    ymax = max(R.values())
    top = float(np.ceil(ymax * 1.08 * 2) / 2)
    w, gap = 0.2, 0.008
    for c, (gj, bcl) in enumerate(CASES):
        ax = fig.add_subplot(gs[0, c])
        for g, (ds, _) in enumerate(INPUTS):
            for k, nm in enumerate(MEMORY):
                x = g + (k - (len(MEMORY) - 1) / 2) * (w + gap)
                v = R[(gj, bcl, ds, nm)]
                ax.bar(x, v, width=w, color=MEM_COLOR[nm], lw=0)
                ax.text(x, v + 0.04 * top, f"{v:.2f}", ha="center", va="bottom", fontsize=4.4, color=style.INK)
        ax.set_xticks([0, 1]); ax.set_xticklabels([lab for _, lab in INPUTS]); ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.55, 1.55); ax.set_ylim(0, top)
        ax.set_yticks(np.arange(0, top + 1e-9, 1.0))
        if c == 0: ax.set_ylabel("RMSE of $\\phi_m$ (mV)")
        else: ax.tick_params(labelleft=False)
        ax.set_title(f"{COUPLING[gj]}\nBCL {bcl} ms", pad=4)
        ax.text(-0.12 if c == 0 else -0.04, 1.16, "abcd"[c], transform=ax.transAxes, fontsize=8, fontweight="bold")
    # legend
    hx, hy = 0.40, 0.975
    fig.text(hx - 0.01, hy, "Memory", ha="right", va="center", fontsize=7)
    for k, nm in enumerate(MEMORY):
        x0 = hx + 0.085 * k
        fig.patches.append(Rectangle((x0, hy - 0.012), 0.014, 0.024, transform=fig.transFigure, color=MEM_COLOR[nm], lw=0))
        fig.text(x0 + 0.019, hy, f"{MEM_TEXT[nm]} ms", va="center", fontsize=7)
    # e: table
    tb = fig.add_subplot(gs[1, :]); tb.axis("off"); tb.set_xlim(0, 1); tb.set_ylim(0, 1)
    tb.text(-0.045, 1.02, "e", transform=tb.transAxes, fontsize=8, fontweight="bold")
    cols = [(ds, nm) for ds, _ in INPUTS for nm in MEMORY]
    stats = {cd: (np.mean([R[(g, b, *cd)] for g, b in CASES]), np.max([R[(g, b, *cd)] for g, b in CASES])) for cd in cols}
    xs = [0.0] + [0.3 + 0.08 * k for k in range(4)] + [0.68 + 0.08 * k for k in range(4)]
    y = [0.86, 0.6, 0.34, 0.12]
    kw = dict(fontsize=7, va="center")
    for yy, lw in ((0.99, 1.0), (0.47, 0.6), (-0.01, 1.0)):
        tb.plot([0, 1], [yy, yy], color=style.INK, lw=lw, clip_on=False)
    for g, (_, lab) in enumerate(INPUTS):
        a, b = xs[1 + 4 * g] - 0.03, xs[4 + 4 * g] + 0.03
        tb.text(0.5 * (a + b), y[0], lab, ha="center", **kw)
        tb.plot([a, b], [0.74, 0.74], color=style.INK, lw=0.6)
    tb.text(xs[0], y[0], "Source", ha="left", **kw)
    tb.text(xs[0], y[1], "Memory (ms)", ha="left", **kw)
    for k, (ds, nm) in enumerate(cols):
        tb.add_patch(Rectangle((xs[k + 1] - 0.03, y[1] - 0.045), 0.012, 0.09, color=MEM_COLOR[nm], lw=0))
        tb.text(xs[k + 1] - 0.012, y[1], MEM_TEXT[nm], ha="left", **kw)
    for i, name in enumerate(("Mean RMSE (mV)", "Max RMSE (mV)")):
        best = min(s[i] for s in stats.values())
        tb.text(xs[0], y[2 + i], name, ha="left", **kw)
        for k, cd in enumerate(cols):
            v = stats[cd][i]
            tb.text(xs[k + 1], y[2 + i], f"{v:.2f}", ha="center", fontweight="bold" if np.isclose(v, best) else None, **kw)
    out = style.save_png(fig, FIG / "Figure2.png", bbox_inches="tight", pad_inches=0.03)
    print(out)
    for cd in cols:
        print(cd, "mean %.3f  max %.3f" % stats[cd])
    for k in sorted(R):
        print(k, round(R[k], 3))


if __name__ == "__main__":
    main()
