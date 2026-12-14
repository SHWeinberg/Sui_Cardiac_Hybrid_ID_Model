#!/usr/bin/env python3
"""Figure 7: overview of the data generation process.

    python make_figure.py          ->  ../Figure7.png   (600 dpi)

  a  Cable runs: the stimulus onsets of every run of Dataset_generation/tasks/cable_runs.txt (the 62 runs of
     every key, 50 and 10 cells) and their role in the recipe FML/01_data_generation/cablemix120_plan.json
     (training, validation and test, test only).  The periodic runs are the same at both lengths; the S1-S2 runs
     differ in their coupling intervals.
  b  Voltage-clamp commands of two production VC cases of mesh 1, strong coupling: a shifted, perturbed copy
     (case 3) and an independent second cell (case 1).
  c  Burst sampling of one junction of a FEM cable run (10 cells, mesh 3, strong coupling, BCL400_nb4).
  d  Composition of the 120,000 training bursts per data set, from cablemix120_plan.json.
Panels a and d are read from the two files of the code package named above; the curves of panels b and c are in
Figure7_data.npz of this folder (extract_data.py)."""
import json
import os
import re
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
CODE = Path(os.environ.get("FML_PAPER") or HERE.parents[1])                # the code package
OUT = Path(os.environ.get("FML_FIGURE_OUT") or HERE.parent)                # FML_paper_figures/
TASKS = CODE / "Dataset_generation" / "tasks" / "cable_runs.txt"
PLAN = CODE / "FML" / "01_data_generation" / "cablemix120_plan.json"
DATA = np.load(HERE / "Figure7_data.npz")

mpl.rcParams.update({
    "font.family": ["Arial"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.0, "ytick.major.size": 2.0,
    "xtick.minor.size": 1.2, "ytick.minor.size": 1.2,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "axes.labelpad": 2.0,
})
FS, FS_L = 6.5, 8.0                           # text, panel letters (pt)
MM = 1 / 25.4
W, H = 180.0, 118.0                           # mm
INK = "#1a1a1a"
T_END = 390.0                                 # first beat (next stimulus at 400 ms)
# categorical slots 1-3 and 7 of the validated palette (blue, orange, aqua, violet)
C_TRAIN, C_VAL, C_S2, C_TEST = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
C_L, C_R = "#2a78d6", "#eb6834"               # cell i / cell i+1 (pre / post side)
RAMP = ["#104281", "#2a78d6", "#6da7ec", "#b7d3f6"]   # one-hue blue ramp for the four cable sources


def mm_axes(fig, x, y_top, w, h):
    """Axes at x mm from the left and y_top mm from the top of the figure."""
    return fig.add_axes([x / W, 1 - (y_top + h) / H, w / W, h / H])


def letter(fig, x, y_top, s):
    fig.text(x / W, 1 - y_top / H, s, fontsize=FS_L, fontweight="bold", va="top", ha="left")


# --------------------------------------------------------------------------- inputs
def read_runs():
    """Rows of cable_runs.txt: (n_cells, name, onsets_ms, t_total_ms)."""
    runs = []
    for line in TASKS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        n, name, bcl, nb, stim, ttot = line.split("|")
        if stim:
            on = np.array([float(s) for s in stim.split(",")])
        else:
            on = float(bcl) * np.arange(int(nb))
        runs.append((int(n), name, on, float(ttot)))
    assert len(runs) == 62, len(runs)
    return runs


def roles(plan):
    held = set(plan["held_out"])
    val = Path(plan["val"]["glob"]).name
    test = {Path(t["glob"]).name for t in plan["test"]}

    def role(name):
        f = name + ".mat"
        if f in held:
            return "val" if f == val else "test"
        assert f not in test
        return "train"
    return role


# --------------------------------------------------------------------------- panels
def panel_a(ax, runs, role):
    periodic = [r for r in runs if r[0] == 50 and not r[1].startswith("S1S2")]
    periodic.sort(key=lambda r: (role(r[1]) != "train", -float(re.search(r"BCL(\d+)", r[1]).group(1))))
    s1s2 = {n: sorted([r for r in runs if r[0] == n and r[1].startswith("S1S2")], key=lambda r: r[2][-1])
            for n in (50, 10)}
    # the periodic runs are identical at both lengths
    for r in periodic:
        twin = [q for q in runs if q[0] == 10 and q[1] == r[1]]
        assert len(twin) == 1 and np.array_equal(twin[0][2], r[2])
    col = {"train": C_TRAIN, "val": C_VAL, "test": C_TEST}
    labels, y = [], 0
    for n, name, on, _ in periodic:
        ax.vlines(on, y - 0.32, y + 0.32, color=col[role(name)], lw=1.1)
        bcl = re.search(r"BCL(\d+)", name).group(1)
        labels.append((y, f"BCL {bcl}"))
        y += 1
    y += 0.35
    ax.axhline(y - 0.67, color=INK, lw=0.4, ls=(0, (1, 2)))
    for n in (50, 10):
        rows = s1s2[n]
        s1 = rows[0][2][:-1]
        assert all(np.array_equal(r[2][:-1], s1) for r in rows)
        ax.vlines(s1, y - 0.32, y + 0.32, color=C_TRAIN, lw=1.1)
        s2 = np.array([r[2][-1] for r in rows])
        ax.vlines(s2, y - 0.32, y + 0.32, color=C_S2, lw=0.45)
        ci = s2 - s1[-1]
        labels.append((y, f"S1–S2, {n} cells"))
        ax.text(s2.max() + 25, y, f"CI {ci.min():.0f}–{ci.max():.0f} ms ({len(rows)})", va="center",
                ha="left", fontsize=FS, color=INK)
        y += 1
    ax.set_yticks([p for p, _ in labels], [s for _, s in labels])
    ax.set_ylim(y - 0.5, -0.6)
    ax.set_xlim(-30, 2050)
    ax.set_xticks([0, 500, 1000, 1500, 2000])
    ax.set_xlabel("Stimulus time (ms)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    handles = [Line2D([], [], color=C_TRAIN, lw=1.1, label="Training"),
               Line2D([], [], color=C_VAL, lw=1.1, label="Validation and test"),
               Line2D([], [], color=C_TEST, lw=1.1, label="Test"),
               Line2D([], [], color=C_S2, lw=1.1, label="S2")]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 0.98), frameon=False,
              handlelength=1.0, handletextpad=0.5, labelspacing=0.35, borderaxespad=0.0)
    ax.text(0.0, 1.02, "Periodic runs (50 and 10 cells)", transform=ax.transAxes, ha="left",
            va="bottom", fontsize=FS, color=INK)


def vc_axis(ax, case, show_x):
    t = DATA["vc/time_ms"]
    c = DATA[f"vc/case{case}_command_mv"]
    ax.plot(t, c[0], color=C_L, lw=0.9, label=r"$V_L$ (cell $i$)")
    ax.plot(t, c[1], color=C_R, lw=0.9, label=r"$V_R$ (cell $i+1$)")
    ax.set_xlim(0, 400)
    ax.set_ylim(-100, 60)
    ax.set_yticks([-80, -40, 0, 40])
    ax.set_ylabel("Command (mV)")
    if show_x:
        ax.set_xlabel("Time (ms)")
    else:
        ax.tick_params(labelbottom=False)
    mode = str(DATA[f"vc/case{case}_mode"])
    if mode == "shift":
        txt = f"Shifted copy, {float(DATA[f'vc/case{case}_delta_ms']):+.1f} ms (case {case})"
    else:
        txt = f"Independent second cell (case {case})"
    ax.text(0.0, 1.03, txt, transform=ax.transAxes, ha="left", va="bottom", fontsize=FS, color=INK)
    return mode


def panel_c(ax_i, ax_s):
    tq, ic = DATA["burst/time_ms"], DATA["burst/icleft_ua"]
    ax_i.plot(tq, 1e3 * ic[:, 0], color=C_L, lw=0.8, label="Pre-junctional side")
    ax_i.plot(tq, 1e3 * ic[:, 1], color=C_R, lw=0.8, label="Post-junctional side")
    ax_i.set_xlim(0, T_END)
    ax_i.set_ylabel(r"$I_\mathrm{cleft}$ (nA)")
    ax_i.tick_params(labelbottom=False)
    ax_i.legend(loc="lower right", frameon=False, handlelength=1.0, handletextpad=0.5, borderaxespad=0.0)
    # inset: the upstroke
    i_pk = int(np.argmax(np.abs(ic[:, 1])))
    t_pk = tq[i_pk]
    ins = ax_i.inset_axes([0.30, 0.18, 0.30, 0.74])
    w = (tq > t_pk - 2) & (tq < t_pk + 3)
    ins.plot(tq[w], 1e3 * ic[:, 0][w], color=C_L, lw=0.8)
    ins.plot(tq[w], 1e3 * ic[:, 1][w], color=C_R, lw=0.8)
    ins.set_xlim(t_pk - 2, t_pk + 3)
    ins.set_xticks([round(t_pk - 1), round(t_pk + 2)])
    ins.tick_params(labelsize=FS - 0.5, length=1.5, pad=1)
    for s in ins.spines.values():
        s.set_linewidth(0.4)
    ins.set_title("Upstroke", fontsize=FS, pad=1.5, color=INK)

    ax_s.semilogy(DATA["burst/start_ms"], np.maximum(DATA["burst/score"], 1e-3), color=INK, lw=0.7)
    thr = float(DATA["burst/threshold"])
    ax_s.axhline(thr, color=INK, lw=0.5, ls=(0, (3, 2)))
    ax_s.text(60, thr * 1.6, "85th percentile", ha="left", va="bottom", fontsize=FS, color=INK)
    ymax = 10 ** np.ceil(np.log10(float(DATA["burst/score_max"])))
    for key, color, lab in (("uniform", C_TRAIN, "Uniform starts (70%)"), ("event", C_VAL, "High-score starts (30%)")):
        ax_s.vlines(DATA[f"burst/{key}_start_ms"], ymax * 0.9, ymax * 3.0, color=color, lw=0.5, label=lab)
    ax_s.set_ylim(1e-3, ymax * 3.2)
    ax_s.set_xlim(0, T_END)
    ax_s.set_xlabel("Burst start (ms)")
    ax_s.set_ylabel(r"Score $\bar a_\ell$")
    ax_s.legend(loc="upper right", bbox_to_anchor=(1.0, 0.80), frameon=False, handlelength=1.0,
                handletextpad=0.5, borderaxespad=0.0)
    return json.loads(str(DATA["burst/info"]))


def panel_d(ax, plan):
    src = {"50-cell periodic": 0, "50-cell S1–S2": 0, "10-cell periodic": 0, "10-cell S1–S2": 0}
    for it in plan["train"]:
        n = "50" if it["root"] == "N50" else "10"
        kind = "S1–S2" if it["glob"].startswith("S1S2") else "periodic"
        src[f"{n}-cell {kind}"] += int(it["n"])
    vc = sum(int(v["n"]) for v in plan["vc"])
    total = sum(src.values()) + vc
    assert total == plan["expect"]["train_bursts"] and vc == plan["expect"]["vc_bursts"]
    segs = list(src.items()) + [("Voltage clamp", vc)]
    colors = RAMP + [C_VAL]
    x0, gap = 0.0, total * 0.004
    for (name, n), c in zip(segs, colors):
        ax.barh(0, n - gap, left=x0, height=0.55, color=c, edgecolor="none")
        x0 += n
    ax.set_xlim(0, total)
    ax.set_ylim(-0.6, 0.6)
    ax.axis("off")
    # legend rows below the bar
    for k, ((name, n), c) in enumerate(zip(segs, colors)):
        yy = -1.25 - 0.62 * k
        ax.add_patch(plt.Rectangle((0, yy - 0.18), total * 0.025, 0.36, color=c, clip_on=False))
        ax.text(total * 0.04, yy, name, va="center", ha="left", fontsize=FS, color=INK, clip_on=False)
        ax.text(total * 0.62, yy, f"{n:,}", va="center", ha="right", fontsize=FS, color=INK, clip_on=False)
        ax.text(total * 0.66, yy, f"{100 * n / total:.1f}%", va="center", ha="left", fontsize=FS,
                color=INK, clip_on=False)
    ax.text(0, 0.75, f"{total:,} training bursts per data set", ha="left", va="bottom", fontsize=FS,
            color=INK)
    return dict(segs)


def main():
    runs = read_runs()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    role = roles(plan)

    fig = plt.figure(figsize=(W * MM, H * MM))
    # a
    letter(fig, 0, 1.5, "a")
    ax_a = mm_axes(fig, 22, 6, 62, 44)
    panel_a(ax_a, runs, role)
    # b
    letter(fig, 98, 1.5, "b")
    ax_b1 = mm_axes(fig, 110, 8, 68, 18)
    ax_b2 = mm_axes(fig, 110, 32, 68, 18)
    vc_axis(ax_b1, 3, False)
    vc_axis(ax_b2, 1, True)
    ax_b1.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, handlelength=1.0,
                 handletextpad=0.5, columnspacing=1.2, borderaxespad=0.0)
    # c
    letter(fig, 0, 63.5, "c")
    ax_c1 = mm_axes(fig, 12, 68, 76, 20)
    ax_c2 = mm_axes(fig, 12, 91, 76, 18)
    info = panel_c(ax_c1, ax_c2)
    # d
    letter(fig, 98, 63.5, "d")
    ax_d = mm_axes(fig, 110, 72, 62, 7)
    segs = panel_d(ax_d, plan)

    for ext in ("png",):                                  # add "pdf" or "svg" for the vector versions
        fig.savefig(OUT / f"Figure7.{ext}", dpi=600 if ext == "png" else None)
    print("panel c:", info)
    print("panel d:", segs)
    print("wrote", OUT / "Figure7.png")


if __name__ == "__main__":
    main()
