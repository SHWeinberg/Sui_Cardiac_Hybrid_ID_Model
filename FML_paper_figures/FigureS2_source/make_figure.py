#!/usr/bin/env python3
"""Supplementary Figure S2: effect of the source (potential + gamma(hj) vs potential only), memory 1 ms.
Drawn from FigureS2_data.npz of this folder (extract_data.py lists its arrays).

    python make_figure.py          ->  ../FigureS2.png

10-beat cable runs, mesh 1 (dp = dip = 10 nm), BCL 300 ms (beat 10) and 200 ms (beat 9, the last captured beat of the
2:1 rhythm).  Each block: phi of cells 15 and 35 over that beat (FEM reference and the FML surrogates), and two zooms
beside it, marked i and ii in the phi panel:
  i   the upstroke: phi of cells 15 and 35, and the cleft currents (both sides) of the junctions feeding them,
  ii  phi during the repolarization.
RMSE = all 50 cells and the whole run (stored in the data file)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figure_common as FC  # noqa: E402  (output folder, fml_tissue on sys.path)
from fml_tissue.viz import style
FC.install_fem_reference()                         # legends: "FEM reference"
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

MM = 1 / 25.4
VARY = "input"
DATA = np.load(Path(__file__).resolve().parent / "FigureS2_data.npz")
FIG = FC.OUT
CELLS = (14, 34)                                   # cells 15 and 35 (0-based)
REF_C = ("#6aa2e0", "#1d55a3")
MEMORY = (12, 25, 50)
MEM_TEXT = {12: "0.24 ms", 25: "0.5 ms", 50: "1 ms"}
MEM_COLOR = {12: "#f0904f", 25: "#d9561f", 50: "#9c3a0c"}
MEM_LS = {12: (0, (1.0, 1.1)), 25: (0, (3.6, 1.4)), 50: (0, (6, 1.6))}
INP = {"cablemix120_hj": ("V + h·j", "#d9561f", (0, (3.6, 1.4))), "cablemix120": ("V only", "#7b3294", (0, (1.0, 1.1)))}
ROWS = (("strong", "cablemix120_hj", "V + h·j"), ("strong", "cablemix120", "V only"),
        ("weak", "cablemix120_hj", "V + h·j"), ("weak", "cablemix120", "V only"))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [style.paper_font(), style.FONT_BODY],
    "font.size": 6.5, "axes.titlesize": 6.3, "axes.labelsize": 6.8, "xtick.labelsize": 5.8, "ytick.labelsize": 5.8,
    "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.2, "ytick.major.size": 2.2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": style.INK, "text.color": style.INK, "axes.labelcolor": style.INK, "savefig.dpi": 600,
    "mathtext.default": "regular"})



CASES = ((300, 10, 9, 1), (200, 10, 8, 2))         # BCL, beats, 0-based last complete captured beat, window in BCLs


def _full(k):
    """(time, phi (n, 50), Icleft (n, 49, 2)) of one stored run; only the drawn cells / junctions are filled."""
    t = DATA[k + "time_ms"]
    v = np.full((t.size, 50), np.nan); v[:, CELLS] = DATA[k + "phi_mv"]
    ic = np.full((t.size, 49, 2), np.nan); ic[:, [c - 1 for c in CELLS]] = DATA[k + "icleft_ua"]
    return t, v, ic


def load_ref(gj, bcl, nb):
    return _full(f"ref/{gj}_BCL{bcl}/")


def load_fml(gj, ds, nm, bcl, nb):
    return _full(f"fml/{gj}_{ds}_nm{nm}_BCL{bcl}/")


def crossing(t, x, level, up):
    k = np.nonzero((x[:-1] < level) & (x[1:] >= level))[0] if up else np.nonzero((x[:-1] >= level) & (x[1:] < level))[0]
    return None if not k.size else t[k[0]]


def rmse_table():
    """{(gj, source, memory samples, BCL): RMSE of phi} over all 50 cells and the whole run."""
    out = {}
    for k in DATA.files:
        if k.endswith("/rmse_phi_mv"):
            gj, rest = k.split("/")[1].split("_", 1)
            ds, nm, bcl = rest.rsplit("_", 2)
            out[(gj, ds, int(nm[2:]), int(bcl[3:]))] = float(DATA[k])
    return out


def setup(vary):
    """rows: (gj, row label, curves); curve = (dataset, memlen, colour, linestyle, short label)."""
    if vary == "memory":
        rows = [(gj, f"{style.GJ_LABEL[gj]}\n{lab}", [(ds, nm, MEM_COLOR[nm], MEM_LS[nm], MEM_TEXT[nm]) for nm in MEMORY])
                for gj, ds, lab in ROWS]
        legend = [(MEM_COLOR[nm], MEM_LS[nm], f"FML surrogate, memory {MEM_TEXT[nm]}") for nm in MEMORY]
        note = "dp = dip = 10 nm; FML cells 15 and 35 share the colour of their memory length"
        return rows, legend, note, "FigureS1.png", 235
    rows = [(gj, style.GJ_LABEL[gj], [(ds, 50, INP[ds][1], INP[ds][2], INP[ds][0]) for ds in INP]) for gj in ("strong", "weak")]
    legend = [(INP[ds][1], INP[ds][2], f"FML surrogate, {INP[ds][0]}") for ds in INP]
    note = "dp = dip = 10 nm; memory 1 ms; FML cells 15 and 35 share the colour of their inputs"
    return rows, legend, note, "FigureS2.png", 128


def main(vary):
    RM = rmse_table()
    rows, legend, note, name, height = setup(vary)
    nrow = len(rows)
    fig = plt.figure(figsize=(180 * MM, height * MM))
    top = 1 - 18.5 / height
    outer = fig.add_gridspec(nrow, 2, left=0.105, right=0.99, top=top, bottom=0.045 * 235 / height * 0.9,
                             wspace=0.17, hspace=0.42 * (1 if nrow == 4 else 0.9))
    js = [c - 1 for c in CELLS]
    letters = iter("abcdefgh")
    icl = {}
    for r, (gj, rowlab, curves) in enumerate(rows):
        for c, (bcl, nb, lb, nw) in enumerate(CASES):
            tr, vr, icr = load_ref(gj, bcl, nb)
            runs = [(load_fml(gj, ds, nm, bcl, nb), col, ls) for ds, nm, col, ls, _ in curves]
            t0, t1 = lb * bcl, min((lb + nw) * bcl, nb * bcl)
            w = (tr >= t0) & (tr <= t1)
            # zoom windows from the reference: i upstroke (side-1 cleft current minimum), ii repolarization
            tp = [tr[w][int(np.argmin(icr[w, j, 1]))] for j in js]
            i0, i1 = min(tp) - 2.0, max(tp) + 4.0
            dn = [crossing(tr[w], vr[w, cc], 0.0, False) for cc in CELLS]
            en = [crossing(tr[w], vr[w, cc], -80.0, False) for cc in CELLS]
            q0, q1 = min(dn) - 10.0, (max(en) if None not in en else t1) + 8.0
            q1 = min(q1, t1)
            g = outer[r, c].subgridspec(3, 2, width_ratios=[1.75, 1.0], wspace=0.32, hspace=0.95)
            ax = fig.add_subplot(g[:, 0]); zv = fig.add_subplot(g[0, 1]); zi = fig.add_subplot(g[1, 1]); zq = fig.add_subplot(g[2, 1])

            def draw(a, lo, hi, what, lw_ref, lw):
                m0 = (tr >= lo) & (tr <= hi)
                for k, cc in enumerate(CELLS):
                    if what == "v":
                        a.plot(tr[m0], vr[m0, cc], color=REF_C[k], lw=lw_ref, zorder=2)
                    else:
                        for side in (0, 1):
                            a.plot(tr[m0], icr[m0, cc - 1, side], color=REF_C[k], lw=lw_ref, zorder=2)
                for (t, v, ic), col, ls in runs:
                    m = (t >= lo) & (t <= hi)
                    for cc in CELLS:
                        if what == "v":
                            a.plot(t[m], v[m, cc], color=col, ls=ls, lw=lw, zorder=3)
                        else:
                            for side in (0, 1):
                                a.plot(t[m], ic[m, cc - 1, side], color=col, ls=ls, lw=lw, zorder=3)
                a.set_xlim(lo, hi)

            # main phi panel
            draw(ax, t0, t1, "v", 1.6, 0.85)
            ax.set_ylim(-100, 62); ax.set_yticks([-80, -40, 0, 40])
            ax.set_xticks([t0, (t0 + t1) / 2, t1])
            lab_ = ax.get_xticklabels(); lab_[0].set_ha("left"); lab_[-1].set_ha("right")
            ax.set_xlabel("Time (ms)", labelpad=1.5); ax.set_ylabel("$\\phi$ (mV)", labelpad=1.5)
            ax.axvspan(i0, i1, color=style.GRID, alpha=0.9, lw=0, zorder=0)
            ax.text(0.5 * (i0 + i1), 56, "i", ha="center", va="top", fontsize=6, fontweight="bold")
            ax.add_patch(Rectangle((q0, -92), q1 - q0, 104, fill=False, lw=0.5, ec=style.INK, ls=(0, (1, 1)), zorder=5))
            ax.text(q1 + 0.01 * (t1 - t0), 8, "ii", ha="left", va="top", fontsize=6, fontweight="bold")
            rm = "   ".join(f"{short}: {RM[(gj, ds, nm, bcl)]:.2f}" for ds, nm, _, _, short in curves)
            ax.text(0.0, 1.03, f"RMSE (mV)  {rm}", transform=ax.transAxes, fontsize=5.4, ha="left", va="bottom",
                    color=style.MUTED)
            ax.text(-0.2, 1.03, next(letters), transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
            # zoom i: phi and cleft currents during the upstroke (same window)
            draw(zv, i0, i1, "v", 1.4, 0.8)
            zv.set_ylim(-95, 50); zv.set_yticks([-80, 0, 40])
            zv.set_xticks([round(tp[0]), round(tp[1])]); zv.tick_params(labelbottom=False)   # same window as below
            zv.set_title("i  upstroke, $\\phi$ (mV)", loc="left", pad=2)
            draw(zi, i0, i1, "i", 1.3, 0.75)
            zi.set_xticks([round(tp[0]), round(tp[1])])
            zi.set_title("i  upstroke, I$_{cleft}$ (µA)", loc="left", pad=2)
            icl.setdefault(gj, []).append(zi)
            # zoom ii: repolarization
            draw(zq, q0, q1, "v", 1.4, 0.8)
            zq.set_ylim(-92, 12); zq.set_yticks([-80, -40, 0])
            zq.set_xticks([round(q0 + 10), round(q1 - 8)])
            zq.set_title("ii  repolarization, $\\phi$ (mV)", loc="left", pad=2)
            zq.set_xlabel("Time (ms)", labelpad=1.5)
            if r == 0:
                ax.set_title(f"BCL {bcl} ms", pad=12, fontsize=7, fontweight="bold")
        pos = fig.axes[-4].get_position()
        fig.text(0.012, 0.5 * (pos.y0 + pos.y1), rowlab, rotation=90, ha="center", va="center", fontsize=7,
                 fontweight="bold", linespacing=1.3)
    for gj, axs in icl.items():                      # one current scale per GJ class
        lo = min(a.get_ylim()[0] for a in axs); hi = max(a.get_ylim()[1] for a in axs)
        for a in axs: a.set_ylim(lo, hi)
    hs = [Line2D([], [], color=REF_C[k], lw=1.6, label=f"FEM reference, cell {cc + 1}") for k, cc in enumerate(CELLS)] + \
         [Line2D([], [], color=col, ls=ls, lw=1.1, label=lab) for col, ls, lab in legend]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.55, 1.0), ncol=5, frameon=False,
               columnspacing=1.2, handlelength=2.6, fontsize=6.2)
    fig.text(0.55, 1 - 9.5 / height, note + "; i, ii: zoom windows; I$_{cleft}$ of the junctions feeding cells 15 and "
             "35, both sides", ha="center", fontsize=5.6, color=style.MUTED)
    out = style.save_png(fig, FIG / name, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig); print(out)


if __name__ == "__main__":
    main(VARY)
