#!/usr/bin/env python3
"""Figure 3: closed-loop simulation of the 50-cell cable with mesh 1 at every junction, FEM reference vs FML
surrogate, 10 beats.  Drawn from Figure3_data.npz of this folder (extract_data.py lists its arrays).

    python make_figure.py          ->  ../Figure3.png

Columns: Strong GJ BCL 300 / 200, Reduced GJ BCL 300 / 200.  Rows:
  a  waterfall of phi over all 10 beats: the FML surrogate in all 50 cells (grey), cells 15 and 35 with the reference,
  b  phi of cells 15 and 35 over the last two beats; the dotted boxes are pulled out below: the depolarization (first
     upstroke of the window) and the repolarization (last action potential of the window),
  c  the two cleft currents of the junction feeding each cell over all 10 beats (grey = last two beats),
  d  zoom on the first upstroke of the last two beats (marked by the triangle in c).
RMSE over ALL 50 cells (phi) and ALL 49 junctions, both sides (Icleft, % of the largest reference |Icleft|), over the
WHOLE 10-beat run (stored in the data file)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figure_common as FC  # noqa: E402  (output folder, fml_tissue on sys.path)
from fml_tissue.viz import style
FC.install_fem_reference()                         # legends: "FEM reference"
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, ConnectionPatch

MM = 1 / 25.4
NB = 10
REF_C = ("#6aa2e0", "#1d55a3"); FML_C = ("#f29068", "#b8431c")
DASH = (0, (3, 1.5))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [style.paper_font(), style.FONT_BODY],
    "font.size": 6.5, "axes.titlesize": 6.5, "axes.labelsize": 7, "xtick.labelsize": 5.8, "ytick.labelsize": 5.8,
    "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.2, "ytick.major.size": 2.2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": style.INK, "text.color": style.INK, "axes.labelcolor": style.INK, "savefig.dpi": 600,
    "mathtext.default": "regular"})
DATA = np.load(Path(__file__).resolve().parent / "Figure3_data.npz")
CASES = (("strong", 300), ("strong", 200), ("weak", 300), ("weak", 200))
CELLS = (14, 34)                                   # cells 15 and 35
GREY = "#a8a8a8"
DS = 25                                            # 3D panels: every 0.5 ms
YZ = (-95.0, 50.0)                                 # phi range of both zoom boxes
FIGDIR = FC.OUT


def load(gj, bcl):
    """Reference and FML arrays of one case in the shape of the full runs, (Nt, 50) and (Nt, 49, 2); only the cells
    and junctions the figure draws are filled (NaN elsewhere)."""
    k = f"{gj}_BCL{bcl}/"
    tr, tf = DATA[k + "time_ref_ms"], DATA[k + "time_fml_ms"]
    js = [c - 1 for c in CELLS]
    vr = np.full((tr.size, 50), np.nan); vr[:, CELLS] = DATA[k + "phi_ref_mv"]
    vf = np.full((tf.size, 50), np.nan); vf[::DS] = DATA[k + "phi_fml_all_cells_mv"]; vf[:, CELLS] = DATA[k + "phi_fml_mv"]
    icr = np.full((tr.size, 49, 2), np.nan); icr[:, js] = DATA[k + "icleft_ref_ua"]
    icf = np.full((tf.size, 49, 2), np.nan); icf[:, js] = DATA[k + "icleft_fml_ua"]
    return tr, vr, icr, tf, vf, icf, {n: DATA[k + n].item() for n in
                                      ("rmse_phi_mv", "rmse_icleft_pct_peak", "pattern_ref", "pattern_fml")}


def crossing(t, x, level, up):
    k = np.nonzero((x[:-1] < level) & (x[1:] >= level))[0] if up else np.nonzero((x[:-1] >= level) & (x[1:] < level))[0]
    return None if not k.size else t[k[0]]


def tick_ends(ax):
    lab = ax.get_xticklabels(); lab[0].set_ha("left"); lab[-1].set_ha("right")


def zoom_windows(tr, vr, t0w, t1w):
    """(depolarization, repolarization) windows from the reference traces of cells 15 and 35, as in
    plot_last2beats_v2.windows: the first upstroke in the window, and the last action potential in the window."""
    w = (tr >= t0w) & (tr <= t1w); tt, vw = tr[w], vr[w]
    up = [crossing(tt, vw[:, c], -40.0, True) for c in CELLS]
    k = np.nonzero((vw[:-1, CELLS[0]] < -40) & (vw[1:, CELLS[0]] >= -40))[0]
    w2 = tt >= tt[k[-1]]
    dn = [crossing(tt[w2], vw[w2, c], 0.0, False) for c in CELLS]
    end = [crossing(tt[w2], vw[w2, c], -80.0, False) for c in CELLS]
    return (min(up) - 2.0, max(up) + 4.0), (min(dn) - 15.0, max(end) + 8.0)


def waterfall(ax, tr, vr, tf, vf, T):
    """Panel a in the style of the earlier cable figures: every cell a line, cell number receding into depth."""
    t = tf[::DS]
    for c in range(vf.shape[1] - 1, -1, -1):
        if c not in CELLS:
            ax.plot(t, np.full(t.size, c + 1.0), vf[::DS, c], color=GREY, lw=0.28, zorder=1)
    for n, c in enumerate(CELLS):                  # drawn last so the two cells stay visible
        ax.plot(tr[::DS], np.full(tr[::DS].size, c + 1.0), vr[::DS, c], color=REF_C[n], lw=0.95, zorder=3)
        ax.plot(t, np.full(t.size, c + 1.0), vf[::DS, c], color=FML_C[n], lw=0.75, ls=(0, (2, 1.5)), zorder=4)
    ax.view_init(elev=30, azim=-122)
    ax.set_box_aspect((1.8, 2.4, 0.8), zoom=1.12)
    ax.set_xlim(0, T); ax.set_ylim(1, 50); ax.set_zlim(-90, 50)
    ax.set_xticks([0, T / 2, T]); ax.set_yticks([1, 25, 50]); ax.set_zticks([-80, 0, 40])
    ax.grid(False)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.fill = False; a.pane.set_edgecolor((1, 1, 1, 0)); a.line.set_linewidth(0.6)
    ax.zaxis.set_ticks_position("upper"); ax.zaxis.set_label_position("upper")
    ax.tick_params(labelsize=4.8, pad=-2.5)
    ax.set_xlabel("Time (ms)", fontsize=5.5, labelpad=-7)
    ax.set_ylabel("Cell number", fontsize=5.5, labelpad=-7)
    ax.zaxis.set_rotate_label(False)
    ax.set_zlabel("$\\phi$ (mV)", fontsize=5.5, labelpad=-6, rotation=90)


def main():
    fig = plt.figure(figsize=(180 * MM, 172 * MM))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.3, 3.55], left=0.075, right=0.99, top=0.9, bottom=0.05, hspace=0.09)
    wr_ = dict(width_ratios=[1, 1, 0.14, 1, 1], wspace=0.28)
    g3 = outer[0].subgridspec(1, 5, **wr_)
    gs = outer[1].subgridspec(4, 5, height_ratios=[1.0, 0.78, 0.82, 0.82], hspace=0.62, **wr_)
    cols = (0, 1, 3, 4)
    A, Z = {}, {}
    for k, ((gj, bcl), col) in enumerate(zip(CASES, cols)):
        tr, vr, icr, tf, vf, icf, s = load(gj, bcl)
        rmse_v, rmse_i, pr, pf = s["rmse_phi_mv"], s["rmse_icleft_pct_peak"], s["pattern_ref"], s["pattern_fml"]
        T = NB * bcl; t0w = T - 2 * bcl
        wr, wf = (tr >= t0w) & (tr <= T), (tf >= t0w) & (tf <= T)

        # --- a: waterfall, all 10 beats
        ax = fig.add_subplot(g3[0, col], projection="3d", computed_zorder=False); A[(0, k)] = ax
        waterfall(ax, tr, vr, tf, vf, T)
        ax.set_title(f"BCL {bcl} ms", fontsize=6.5, pad=-2)

        # --- b: phi, last two beats, with the two zoom boxes
        ax = fig.add_subplot(gs[0, col]); A[(1, k)] = ax
        for n, c in enumerate(CELLS):
            ax.plot(tr[wr], vr[wr, c], color=REF_C[n], lw=0.9)
            ax.plot(tf[wf], vf[wf, c], color=FML_C[n], lw=0.9, ls=DASH)
        ax.set_xlim(t0w, T); ax.set_ylim(-100, 62); ax.set_yticks([-80, -40, 0, 40])
        ax.set_xticks([t0w, t0w + bcl, T]); tick_ends(ax)
        for lab in ax.get_xticklabels():           # the pull-out lines pass behind the tick labels
            lab.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.5))
        note = f"RMSE {rmse_v:.2f} mV" + ("" if pr == pf else f"  ({pr} / {pf})")
        ax.text(1.0, 1.03, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=5.5)
        wins = zoom_windows(tr, vr, t0w, T)
        zg = gs[1, col].subgridspec(1, 2, wspace=0.1)
        for i, ((a0, a1), name) in enumerate(zip(wins, ("Depolarization", "Repolarization"))):
            ax.add_patch(Rectangle((a0, YZ[0]), a1 - a0, YZ[1] - YZ[0], fill=False, lw=0.5, ec=style.INK,
                                   ls=(0, (1, 1)), zorder=5))
            zx = fig.add_subplot(zg[i]); Z[(k, i)] = zx
            mr, mf = (tr >= a0) & (tr <= a1), (tf >= a0) & (tf <= a1)
            for n, c in enumerate(CELLS):
                zx.plot(tr[mr], vr[mr, c], color=REF_C[n], lw=0.9)
                zx.plot(tf[mf], vf[mf, c], color=FML_C[n], lw=0.9, ls=DASH)
            zx.set_xlim(a0, a1); zx.set_ylim(*YZ); zx.set_yticks([-80, -40, 0, 40])
            zx.set_xticks([round(a0 + (2 if i == 0 else 15)), round(a1 - (4 if i == 0 else 8))])
            zx.tick_params(labelsize=5, labelleft=(i == 0 and k % 2 == 0))
            zx.set_title(name, fontsize=5.5, pad=2, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
            # pull-out lines: lower corners of the box -> upper corners of the zoom panel (behind the axes)
            for xa, xb in ((a0, 0.0), (a1, 1.0)):
                cp = ConnectionPatch(xyA=(xa, YZ[0]), coordsA=ax.transData, xyB=(xb, 1.0), coordsB=zx.transAxes,
                                     color=style.MUTED, lw=0.45, zorder=-1)
                fig.add_artist(cp)
        Z[(k, 0)].set_xlabel("Time (ms)", labelpad=1.5, x=1.05)

        # --- c: cleft currents, all 10 beats
        js = [c - 1 for c in CELLS]
        ax = fig.add_subplot(gs[2, col]); A[(2, k)] = ax
        ax.axvspan(t0w, T, color=style.GRID, alpha=0.6, lw=0, zorder=0)
        for n, j in enumerate(js):
            for side in (0, 1):
                ax.plot(tr, icr[:, j, side], color=REF_C[n], lw=0.6)
                ax.plot(tf, icf[:, j, side], color=FML_C[n], lw=0.6, ls=DASH)
        ax.set_xlim(0, T); ax.set_xticks([0, T / 2, T]); tick_ends(ax)
        ax.set_xlabel("Time (ms)", labelpad=1.5)
        # zoom window: first upstroke of the last two beats (the large negative side-1 deflection)
        tp = [tr[wr][int(np.argmin(icr[wr, j, 1][: int(bcl / 0.02)]))] for j in js]
        z0, z1 = min(tp) - 2.0, max(tp) + 4.0
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.25 * (hi - lo))
        ax.plot([0.5 * (z0 + z1)], [hi], marker="v", ms=3.2, color=style.INK, mew=0, clip_on=False)

        # --- d: zoom on that upstroke
        ax = fig.add_subplot(gs[3, col]); A[(3, k)] = ax
        zr, zf = (tr >= z0) & (tr <= z1), (tf >= z0) & (tf <= z1)
        for n, j in enumerate(js):
            for side in (0, 1):
                ax.plot(tr[zr], icr[zr, j, side], color=REF_C[n], lw=0.9)
                ax.plot(tf[zf], icf[zf, j, side], color=FML_C[n], lw=0.9, ls=DASH)
        ax.set_xlim(z0, z1)
        ax.set_xticks([round(min(tp)), round(max(tp))])
        ax.text(1.0, 1.03, f"RMSE {rmse_i:.2f} % of peak", transform=ax.transAxes, ha="right", va="bottom", fontsize=5.5)
        ax.set_xlabel("Time (ms)", labelpad=1.5)
        print(f"{gj:6s} BCL {bcl}: phi RMSE {rmse_v:.3f} mV, Icleft RMSE {rmse_i:.3f} % of peak, "
              f"ref {pr} fml {pf}, depol {wins[0][0]:.1f}-{wins[0][1]:.1f}, repol {wins[1][0]:.1f}-{wins[1][1]:.1f}, "
              f"Icleft zoom {z0:.1f}-{z1:.1f} ms")

    # Icleft limits shared within a GJ pair only (strong is ~2x reduced)
    for r in (2, 3):
        for pair in ((0, 1), (2, 3)):
            lo = min(A[(r, k)].get_ylim()[0] for k in pair); hi = max(A[(r, k)].get_ylim()[1] for k in pair)
            for k in pair: A[(r, k)].set_ylim(lo, hi)
    for r, lab in ((1, "$\\phi$ (mV)"), (2, "I$_{cleft}$ (µA)"), (3, "I$_{cleft}$ (µA)")):
        for k in (0, 2): A[(r, k)].set_ylabel(lab, labelpad=1.5)
        for k in (1, 3): A[(r, k)].tick_params(labelleft=False)
    for k in (0, 2): Z[(k, 0)].set_ylabel("$\\phi$ (mV)", labelpad=1.5)
    for k in range(4):                             # zoom markers at the final y limits
        ax = A[(2, k)]; lo, hi = ax.get_ylim()
        for ln in ax.get_lines():
            if ln.get_marker() == "v": ln.set_ydata([hi - 0.06 * (hi - lo)])

    # row letters
    for r, ltr in enumerate("abcd"):
        pos = A[(r, 0)].get_position()
        fig.text(0.008, pos.y1 + (0.005 if r else -0.01), ltr, fontsize=8, fontweight="bold", va="top")
    # GJ group headers
    for pair, gj in (((0, 1), "strong"), ((2, 3), "weak")):
        p0, p1 = A[(1, pair[0])].get_position(), A[(1, pair[1])].get_position()
        x0, x1 = p0.x0, p1.x1; y = 0.918
        fig.text(0.5 * (x0 + x1), y + 0.005, style.GJ_LABEL[gj], ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        fig.add_artist(Line2D([x0, x1], [y, y], color=style.INK, lw=0.6, transform=fig.transFigure))
    hs = [Line2D([], [], color=REF_C[n], lw=1.2, label=f"Reference, cell {c + 1}") for n, c in enumerate(CELLS)] + \
         [Line2D([], [], color=FML_C[n], lw=1.2, ls=DASH, label=f"FML surrogate, cell {c + 1}") for n, c in enumerate(CELLS)] + \
         [Line2D([], [], color=GREY, lw=1.0, label="FML surrogate, other cells")]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.53, 0.995), ncol=5, frameon=False, fontsize=6,
               columnspacing=1.2, handlelength=2.4)
    out = style.save_png(fig, FIGDIR / "Figure3.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
