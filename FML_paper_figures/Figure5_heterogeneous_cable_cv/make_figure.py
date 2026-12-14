#!/usr/bin/env python3
"""Figure 5: local conduction velocity along the 50-cell cable with heterogeneous ID geometry (a random mesh at every
junction), FEM reference vs FML surrogate.  Drawn from Figure5_data.csv of this folder (extract_data.py).

    python make_figure.py          ->  ../Figure5.png

CV_n = 2 L_cell / (t_act(n+1) - t_act(n-1)), L_cell = 100 um, for cells 2..49 (cells 1 and 50 are left out: cell 1 is
stimulated, cell 50 is the sealed end), last captured beat of each case; columns Strong / Reduced GJ, rows BCL 300 /
200 ms with the relative error below; mesh strip of the cable on top."""
import csv
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figure_common as FC  # noqa: E402  (output folder, fml_tissue on sys.path)
from fml_tissue.viz import style
FC.install_fem_reference()                         # legends: "FEM reference"
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

MM = 1 / 25.4
HERE = Path(__file__).resolve().parent
MESHES = (1, 10, 16, 31, 37, 46)                   # mesh index of the files; meshes 1-6 of the paper, in this order
GEOMETRY_NM = {1: (10, 10), 10: (10, 70), 16: (30, 30), 31: (50, 50), 37: (70, 10), 46: (70, 70)}   # (dp plicate, dip interplicate)
GJ_LABEL = {"strong": "Strong GJ", "weak": "Reduced GJ"}
MESH_COLOR = {1: "#7b2cbf", 10: "#00a676", 16: "#b15928", 31: "#e7298a", 37: "#4d4d4d", 46: "#17becf"}
LETTERS = "abcdefghijklmnopqrstuvwxyz"
DASH = (0, (3, 1.5))
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [style.paper_font(), style.FONT_BODY], "font.size": 6.5,
    "axes.titlesize": 6.5, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.4,
    "ytick.major.size": 2.4, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": style.INK,
    "text.color": style.INK, "axes.labelcolor": style.INK, "xtick.color": style.INK, "ytick.color": style.INK,
    "savefig.dpi": 600, "mathtext.default": "regular"})


def geometry_label(mesh):
    dp, dip = GEOMETRY_NM[int(mesh)]
    return f"dp/dip {dp:g}/{dip:g} nm"


def letter(ax, k, dx=-0.16, dy=1.03):
    ax.text(dx, dy, LETTERS[k], transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def mesh_strip(ax, jm, n):
    for j, m in enumerate(jm):
        ax.add_patch(Rectangle((j + 0.5, 0), 1.0, 1.0, color=MESH_COLOR[int(m)], lw=0))
    ax.set_xlim(0.5, n + 0.5)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([1, 10, 20, 30, 40, 50])
    ax.set_xlabel("cell (colour: geometry of the junction to the next cell)", labelpad=1)
    present = [m for m in MESHES if m in set(int(x) for x in jm)]
    ax.legend(handles=[Patch(color=MESH_COLOR[m], label=geometry_label(m)) for m in present], ncol=len(present),
              loc="lower center", bbox_to_anchor=(0.5, 1.05), frameon=False, handlelength=1.2, columnspacing=1.0)

REF_C, FML_C = "#1d55a3", "#e8683a"


def load():
    """{(gj, BCL): beat, cv_fem (50,), cv_fml (50,), jm (49,) mesh of the junction after each cell}"""
    out = {}
    with open(HERE / "Figure5_data.csv") as f:
        for r in csv.DictReader(f):
            d = out.setdefault((r["gj"], int(r["bcl_ms"])), dict(beat=int(r["beat"]), cv_fem=[], cv_fml=[], jm=[]))
            d["cv_fem"].append(float(r["cv_fem_cm_s"])); d["cv_fml"].append(float(r["cv_fml_cm_s"]))
            if r["mesh_next_junction"]:
                d["jm"].append(int(r["mesh_next_junction"]))
    return {k: dict(beat=d["beat"], cv_fem=np.array(d["cv_fem"]), cv_fml=np.array(d["cv_fml"]), jm=np.array(d["jm"]))
            for k, d in out.items()}


DATA = load()


def main() -> int:
    cols = ("strong", "weak")
    rows_b = ((300, 10), (200, 10))
    fig = plt.figure(figsize=(180 * MM, 150 * MM))
    gs = fig.add_gridspec(5, 2, height_ratios=[0.13, 1.0, 0.5, 1.0, 0.5], left=0.075, right=0.985, top=0.9,
                          bottom=0.06, wspace=0.16, hspace=0.38)
    k = 0
    cells = np.arange(1, 51)
    for c, gj in enumerate(cols):
        jm = None
        for r, (bcl, nb) in enumerate(rows_b):
            d = DATA[(gj, bcl)]
            jm, b = d["jm"], d["beat"] - 1
            cr, cf = {b: d["cv_fem"]}, {b: d["cv_fml"]}
            err = 100 * (cf[b] / cr[b] - 1)
            ax = fig.add_subplot(gs[1 + 2 * r, c]); ex = fig.add_subplot(gs[2 + 2 * r, c], sharex=ax)
            ax.plot(cells, cr[b], color=REF_C, lw=1.1, marker="o", ms=2.0, label="Reference")
            ax.plot(cells, cf[b], color=FML_C, lw=1.1, ls=DASH, marker="o", ms=2.0, mfc="none", mew=0.6,
                    label="FML surrogate")
            ok = np.isfinite(err)
            ax.text(0.99, 0.04, f"beat {b + 1} of {nb}\nmean |error| {np.nanmean(np.abs(err)):.2f} %, "
                    f"max {np.nanmax(np.abs(err)):.2f} %", transform=ax.transAxes, ha="right", va="bottom", fontsize=5.8)
            lo, hi = np.nanmin([cr[b], cf[b]]), np.nanmax([cr[b], cf[b]])
            ax.set_ylim(lo - 0.25 * (hi - lo), hi + 0.12 * (hi - lo))
            ax.set_title(f"{GJ_LABEL[gj]}, BCL {bcl} ms", pad=3)
            ax.tick_params(labelbottom=False)
            ax.set_ylabel("Local CV (cm/s)" if c == 0 else "")
            ex.axhline(0, color=style.MUTED, lw=0.5)
            ex.bar(cells[ok], err[ok], width=0.7, color=FML_C, lw=0)
            m = max(0.5, np.nanmax(np.abs(err)) * 1.15)
            ex.set_ylim(-m, m)
            ex.set_ylabel("Error (%)" if c == 0 else "")
            ex.set_xlim(0.5, 50.5); ex.set_xticks([1, 10, 20, 30, 40, 50])
            if r == 1: ex.set_xlabel("Cell", labelpad=1)
            letter(ax, k, dx=-0.12); k += 1
            letter(ex, k, dx=-0.12); k += 1
            print(f"{gj:6s} BCL {bcl}: beat {b + 1}, CV ref {np.nanmean(cr[b]):.2f} fml {np.nanmean(cf[b]):.2f} cm/s, "
                  f"|err| mean {np.nanmean(np.abs(err)):.3f} % max {np.nanmax(np.abs(err)):.3f} % (cell {np.nanargmax(np.abs(err)) + 1}); "
                  f"range ref {np.nanmin(cr[b]):.2f}-{np.nanmax(cr[b]):.2f}")
        st = fig.add_subplot(gs[0, c])
        mesh_strip(st, jm, 50)
        st.set_xlabel(""); st.tick_params(labelbottom=False, length=0)
        st.get_legend().remove()                          # one shared legend for the figure
        present = [m for m in MESHES if m in set(int(x) for x in jm)]
    handles = [Line2D([], [], color=REF_C, lw=1.2, marker="o", ms=2.5, label="Reference"),
               Line2D([], [], color=FML_C, lw=1.2, ls=DASH, marker="o", ms=2.5, mfc="none", label="FML surrogate")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=2, frameon=False)
    fig.legend(handles=[Patch(color=MESH_COLOR[m], label=geometry_label(m)) for m in present], ncol=len(present),
               loc="upper center", bbox_to_anchor=(0.53, 0.965), frameon=False, handlelength=1.2, columnspacing=1.2,
               title="junction geometry along the cable (strip: junction between cell n and n + 1)", title_fontsize=6)
    path = style.save_png(fig, FC.OUT / "Figure5.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
