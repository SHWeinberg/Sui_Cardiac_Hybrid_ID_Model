#!/usr/bin/env python3
"""Supplementary Figure S3: closed-loop simulation of the 50-cell cable with heterogeneous ID geometry (a random mesh at
every junction), FEM reference vs FML surrogate.  Drawn from FigureS3_data.npz of this folder (extract_data.py).

    python make_figure.py          ->  ../FigureS3.png

The last two beats of BCL 300 and 200 ms, Strong / Reduced GJ, cells 15 and 35 (marked on the mesh strip): phi, zooms
of phi on the depolarization (first upstroke of the window) and the repolarization (last action potential of the
window), and the two cleft currents of the junction feeding each cell with an inset on the first upstroke.  RMSE and
capture pattern over ALL cells and the WHOLE 10-beat run (stored in the data file)."""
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
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

DATA = np.load(HERE / "FigureS3_data.npz")
NB = 10
BCLS = (300, 200)
CELLS = (14, 34)                                   # cells 15 and 35 (0-based)
REF_C = ("#6aa2e0", "#1d55a3")
FML_C = ("#f29068", "#b8431c")
YZ = (-95.0, 50.0)                                 # phi range of both zoom boxes


def load(gj, bcl):
    """One case in the layout of the full comparison file: v (n, 50), Icleft (n, 49, 2); only the drawn cells /
    junctions are filled (NaN elsewhere)."""
    k = f"{gj}_BCL{bcl}/"
    t = DATA[k + "time_ms"]
    js = [c - 1 for c in CELLS]
    z = {"t": t}
    for name in ("ref", "fml"):
        v = np.full((t.size, 50), np.nan); v[:, CELLS] = DATA[k + f"phi_{name}_mv"]
        ic = np.full((t.size, 49, 2), np.nan); ic[:, js] = DATA[k + f"icleft_{name}_ua"]
        z[f"v_{name}"], z[f"icleft_{name}"] = v, ic
    met = dict(v_rmse_mv=float(DATA[k + "rmse_phi_mv"]), pattern_fml=str(DATA[k + "pattern_fml"]),
               icleft_pct_peak=float(DATA[k + "rmse_icleft_pct_peak"]))
    return dict(z=z, met=met)


def crossing(t, x, level, up):
    k = np.nonzero((x[:-1] < level) & (x[1:] >= level))[0] if up else np.nonzero((x[:-1] >= level) & (x[1:] < level))[0]
    return None if not k.size else t[k[0]]


def zoom_windows(t, v, t0, t1):
    """(depolarization, repolarization) windows from the reference: first upstroke of cells 15 / 35 in the window,
    and the last action potential of the window (as plot_main_fig.zoom_windows)."""
    w = (t >= t0) & (t <= t1); tt, vw = t[w], v[w]
    up = [crossing(tt, vw[:, c], -40.0, True) for c in CELLS]
    k = np.nonzero((vw[:-1, CELLS[0]] < -40) & (vw[1:, CELLS[0]] >= -40))[0]
    w2 = tt >= tt[k[-1]]
    dn = [crossing(tt[w2], vw[w2, c], 0.0, False) for c in CELLS]
    en = [crossing(tt[w2], vw[w2, c], -80.0, False) for c in CELLS]
    return (min(up) - 2.0, max(up) + 4.0), (min(dn) - 15.0, max(en) + 8.0)


def main() -> int:
    R = {(gj, b): load(gj, b) for gj in ("strong", "weak") for b in BCLS}
    fig = plt.figure(figsize=(180 * MM, 200 * MM))
    gs = fig.add_gridspec(8, 2, height_ratios=[0.2, 0.08, 1, 0.8, 1, 1, 0.8, 1], left=0.10, right=0.985, top=0.95,
                          bottom=0.09, hspace=0.6, wspace=0.14)
    from matplotlib.patches import Rectangle, ConnectionPatch
    panels = {}
    axs = fig.add_subplot(gs[0, :])
    mesh_strip(axs, DATA["junction_meshes"], 50)
    for cc in CELLS:                                  # mark the two plotted cells on the strip
        axs.plot([cc + 1], [1.18], marker="v", ms=3.2, color=style.INK, lw=0, clip_on=False)
    for c, bcl in enumerate(BCLS):
        for g, gj in enumerate(("strong", "weak")):
            r = R[(gj, bcl)]
            z, t = r["z"], r["z"]["t"]
            t1 = bcl * NB; t0 = t1 - 2 * bcl
            w = (t >= t0) & (t <= t1)
            ax = fig.add_subplot(gs[2 + 3 * g, c]); panels[(g, c, "v")] = ax
            for k, cc in enumerate(CELLS):
                ax.plot(t[w], z["v_ref"][w, cc], color=REF_C[k], lw=0.9)
                ax.plot(t[w], z["v_fml"][w, cc], color=FML_C[k], lw=0.9, ls=DASH)
            ax.set_xlim(t0, t1)
            ax.set_ylim(-100, 75)
            ax.set_yticks([-80, -40, 0, 40])
            ax.set_xticks([t0, t0 + bcl, t1])
            lab = ax.get_xticklabels(); lab[0].set_ha("left"); lab[-1].set_ha("right")
            for lb_ in ax.get_xticklabels():          # the pull-out lines pass behind the tick labels
                lb_.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.5))
            ax.tick_params(labelleft=(c == 0))
            if c == 0:
                ax.set_ylabel("$\\phi$ (mV)")
            # zooms of phi: depolarization | repolarization, pulled out of the dotted boxes
            vax = ax
            zg = gs[3 + 3 * g, c].subgridspec(1, 2, wspace=0.12)
            for i, ((a0, a1), name) in enumerate(zip(zoom_windows(t, z["v_ref"], t0, t1), ("Depolarization", "Repolarization"))):
                vax.add_patch(Rectangle((a0, YZ[0]), a1 - a0, YZ[1] - YZ[0], fill=False, lw=0.5, ec=style.INK,
                                        ls=(0, (1, 1)), zorder=5))
                zx = fig.add_subplot(zg[i])
                m = (t >= a0) & (t <= a1)
                for k, cc in enumerate(CELLS):
                    zx.plot(t[m], z["v_ref"][m, cc], color=REF_C[k], lw=0.9)
                    zx.plot(t[m], z["v_fml"][m, cc], color=FML_C[k], lw=0.9, ls=DASH)
                zx.set_xlim(a0, a1); zx.set_ylim(*YZ); zx.set_yticks([-80, -40, 0, 40])
                zx.set_xticks([round(a0 + (2 if i == 0 else 15)), round(a1 - (4 if i == 0 else 8))])
                zx.tick_params(labelsize=5, labelleft=(i == 0 and c == 0))
                zx.set_title(name, fontsize=5.5, pad=2, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
                if i == 0 and c == 0:
                    zx.set_ylabel("$\\phi$ (mV)")
                for xa, xb in ((a0, 0.0), (a1, 1.0)):
                    fig.add_artist(ConnectionPatch(xyA=(xa, YZ[0]), coordsA=vax.transData, xyB=(xb, 1.0),
                                                   coordsB=zx.transAxes, color=style.MUTED, lw=0.45, zorder=-1))
            ax.text(0.0, 1.02, f"RMSE {r['met']['v_rmse_mv']:.2f} mV  capture {r['met']['pattern_fml']}",
                    transform=ax.transAxes, ha="left", va="bottom", fontsize=6)
            if g == 0:
                ax.set_title(f"BCL {bcl} ms", pad=12)
            letter(ax, 4 * g + c)
            # cleft currents of the junctions feeding cells 15 and 35, both sides
            ax = fig.add_subplot(gs[4 + 3 * g, c]); panels[(g, c, "i")] = ax
            js = [cc - 1 for cc in CELLS]
            for k, j in enumerate(js):
                for side in (0, 1):
                    ax.plot(t[w], z["icleft_ref"][w, j, side], color=REF_C[k], lw=0.8)
                    ax.plot(t[w], z["icleft_fml"][w, j, side], color=FML_C[k], lw=0.8, ls=DASH)
            ax.set_xlim(t0, t1)
            ax.set_xticks([t0, t0 + bcl, t1])
            lab = ax.get_xticklabels(); lab[0].set_ha("left"); lab[-1].set_ha("right")
            lo_ = min(z["icleft_ref"][w, j].min() for j in js); hi_ = max(z["icleft_ref"][w, j].max() for j in js)
            ax.set_ylim(1.05 * lo_, lo_ + (hi_ - lo_) / 0.36)
            ax.set_yticks([round(lo_, 3), 0, round(hi_, 3)])
            ax.tick_params(labelleft=(c == 0))
            if c == 0:
                ax.set_ylabel("I$_{cleft}$ (µA)")
            # inset: the first upstroke of the window
            tw = t[w]
            tp = [tw[int(np.argmin(z["icleft_ref"][w, j, 1][: int(bcl / 0.02)]))] for j in js]
            m = (t >= min(tp) - 2.5) & (t <= max(tp) + 4.0)
            ins = inset_axes(ax, width="48%", height="50%", loc="upper right", borderpad=0.4)
            for k, j in enumerate(js):
                for side in (0, 1):
                    ins.plot(t[m], z["icleft_ref"][m, j, side], color=REF_C[k], lw=0.7)
                    ins.plot(t[m], z["icleft_fml"][m, j, side], color=FML_C[k], lw=0.7, ls=DASH)
            ins.set_xlim(t[m][0], t[m][-1])
            ins.set_xticks([round(tp[0]), round(tp[1])])
            ins.tick_params(labelsize=4.5, length=1.5, width=0.4, pad=1)
            for sp in ins.spines.values():
                sp.set_linewidth(0.4)
            ins.set_title("first upstroke (ms)", fontsize=4.8, pad=1.5)
            rel = r["met"]["icleft_pct_peak"]
            ax.text(0.02, 0.97, f"RMSE {rel:.1f} % of peak", transform=ax.transAxes, ha="left", va="top")
            if g == 1:
                ax.set_xlabel("Time (ms)", labelpad=1)
            letter(ax, 4 * g + 2 + c)
    for g, gj in enumerate(("strong", "weak")):
        top, bot = panels[(g, 0, "v")].get_position(), panels[(g, 0, "i")].get_position()
        fig.text(0.012, 0.5 * (top.y0 + bot.y1), GJ_LABEL[gj], rotation=90, ha="center", va="center", fontsize=7.5,
                 fontweight="bold")
    hs = [Line2D([], [], color=REF_C[k], lw=1.2, label=f"Reference, cell {cc + 1}") for k, cc in enumerate(CELLS)] + \
         [Line2D([], [], color=FML_C[k], lw=1.2, ls=DASH, label=f"FML surrogate, cell {cc + 1}")
          for k, cc in enumerate(CELLS)]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=5.8,
               columnspacing=1.2)
    out = FC.OUT / "FigureS3.png"
    style.save_png(fig, out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
