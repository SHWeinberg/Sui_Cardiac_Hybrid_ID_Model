"""Paper figures of the 1-D closed-loop study (Nature Communications style, 180 mm wide, PNG only).

    python Numerical_simulation/numsim.py paper1d --runs RUNROOT --cable-root CABLE_ROOT --out-dir DIR

RUNROOT is a sweep1d tree holding (i) the 12 keys at BCL 400 and 200 ms with seeds 1-5
(``sweep1d --study example --mesh 1 10 16 31 37 46 --gj strong weak --bcl 400 200``, or the cv_bcl / paper
studies) and (ii) the memory study (``sweep1d --study memory``).  CABLE_ROOT holds the reference cable runs of Part 1
(N50/FEM<m>/<gj>/BCL400_nb4.mat and BCL200_nb5.mat).  Written into DIR:

    traces_12maps_bcl400.png, traces_12maps_bcl200.png
        cell 41 of 50 for the 12 maps with 1 ms memory and gating inputs (rows: Strong GJ, Reduced GJ; columns:
        junction geometry dp/dip), Reference vs FML surrogate (per-step 5-seed ensemble); RMSE in every panel
    memory_traces.png
        the dp/dip 10/10 nm maps (Strong and Reduced GJ) at BCL 400 and 200 ms: memory 0.24, 0.5 and 1 ms with gating
        inputs (V + h*j) and with voltage inputs only, against the Reference; zoom rows: repolarisation of beat 1
    memory_rmse_bars.png
        voltage RMSE of the same runs as grouped bars
    rmse_12maps.csv, rmse_memory.csv
        the plotted RMSE values

RMSE = root mean square of V(FML) - V(Reference) over all 50 cells and all samples of the reference 0.02 ms grid,
BCL 400 over the 4 beats of the reference run and BCL 200 over 5 beats (as in report1d).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from fml_tissue import paths, sweep1d
from fml_tissue.analysis import cable as AC
from fml_tissue.paths import ConfigError
from fml_tissue.viz import style

MM = 1 / 25.4
CELL = 40                                      # 0-based: cell 41 of 50, the downstream CV cell
CASES = ((400, 4), (200, 5))                   # (BCL, beats compared = beats of the reference cable run)
MEMORY = (12, 25, 50)
MEM_TEXT = {12: "0.24 ms", 25: "0.5 ms", 50: "1 ms"}
MEM_COLOR = {12: "#f0904f", 25: "#d9561f", 50: "#9c3a0c"}      # one-hue ordinal ramp, light to dark with memory
MEM_LS = {12: (0, (1.0, 1.1)), 25: (0, (3.6, 1.4)), 50: "-"}   # secondary encoding of the memory length
INPUTS = (("cablemix120_hj", "V + h·j"), ("cablemix120", "V only"))
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [style.paper_font(), style.FONT_BODY],
        "font.size": 6.5, "axes.titlesize": 6.5, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.4, "ytick.major.size": 2.4, "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": style.INK,
        "xtick.color": style.INK, "ytick.color": style.INK, "text.color": style.INK, "axes.labelcolor": style.INK,
        "savefig.dpi": 600, "mathtext.default": "regular"})
    return plt


def _letter(ax, k, dx=-0.20, dy=1.04):
    ax.text(dx, dy, LETTERS[k], transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def _time_axis(ax, tmax):
    """x axis 0..tmax: labels at 0, tmax/2 and tmax only (no overlap with the next panel), minor ticks between."""
    from matplotlib.ticker import FixedLocator
    step = 400 if tmax >= 1600 else 200
    ax.set_xlim(0, tmax)
    ax.set_xticks([0, tmax / 2, tmax])
    ax.set_xticklabels([f"{x:g}" for x in (0, tmax / 2, tmax)])
    ax.xaxis.set_minor_locator(FixedLocator(np.arange(0, tmax + 1, step)))
    ax.tick_params(axis="x", which="minor", length=1.5, width=0.5)


def _geo(m):
    dp, dip = style.GEOMETRY_NM[m]
    return f"dp {dp:g} nm, dip {dip:g} nm"


def _reference(cable_root, mesh, gj, bcl):
    hit = AC.find_reference(cable_root, 50, mesh, gj, bcl)
    if hit is None:
        raise ConfigError(f"no reference cable run N50/FEM{mesh}/{gj}/BCL{bcl:g}_nb<k>.mat below {cable_root}")
    path, nb_ref = hit
    i1, i2 = AC.cv_cells(50)
    ref, err = AC.load_reference(path, float(bcl), int(nb_ref), i1, i2)
    if ref is None:
        raise ConfigError(f"reference {path}: {err}")
    return ref, int(nb_ref)


def _run(folder: Path):
    run = AC.load_run(folder)
    if run is None or run["t"] is None:
        raise ConfigError(f"no finished run in {folder} (run sweep1d first)")
    return run


def _rmse(run, ref, bcl, nb):
    i1, i2 = AC.cv_cells(50)
    c = AC.compare(run, ref, bcl, nb, i1, i2)
    if c.get("rmse_0p02_mv") is None:
        raise ConfigError(f"{run['dir']}: no RMSE on the 0.02 ms grid (the run must be saved every 0.02 ms)")
    return c["rmse_0p02_mv"], c.get("fml_pattern"), ref["pattern"]


def _key_specs():
    """(mesh, gj, bcl) -> RunSpec of the 1 ms gating maps with seeds 1-5 (the cv_bcl study plan)."""
    return {(s.mesh, s.gj, int(s.bcl)): s for s in sweep1d.plan_study("cv_bcl") if int(s.bcl) in (400, 200)}


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- figure 1: the 12 maps
def figure_keys(root: Path, cable_root, out: Path, rows_csv: list) -> list[Path]:
    """traces_12maps_bcl400.png and traces_12maps_bcl200.png; appends one row per panel to ``rows_csv``."""
    plt = _plt()
    specs = _key_specs()
    written = []
    for bcl, nb_case in CASES:
        fig, axes = plt.subplots(2, 6, figsize=(180 * MM, 78 * MM), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.10, right=0.985, top=0.80, bottom=0.14, wspace=0.14, hspace=0.32)
        for ri, gj in enumerate(("strong", "weak")):
            for ci, m in enumerate(sweep1d.MESHES):
                ax = axes[ri, ci]
                ref, nb = _reference(cable_root, m, gj, bcl)
                spec = specs[(m, gj, bcl)]
                run = _run(spec.folder(root))
                rmse, pf, pr = _rmse(run, ref, bcl, nb)
                tmax = nb * bcl
                k = run["t"] <= tmax + 1e-9
                ax.plot(ref["t"], ref["v"][:, CELL], "-", color=style.C_REF, lw=1.1, zorder=2)
                ax.plot(run["t"][k], run["v"][k, CELL], "--", color=style.C_FML, lw=0.9, dashes=(3.0, 1.6), zorder=3)
                ax.text(0.98, 0.985, f"RMSE {rmse:.2f} mV", transform=ax.transAxes, ha="right", va="top",
                        fontsize=5.8, color=style.INK)
                _time_axis(ax, tmax)
                ax.set_ylim(-95, 72)
                ax.set_yticks([-80, -40, 0, 40])
                if ri == 0:
                    dp, dip = style.GEOMETRY_NM[m]
                    ax.set_title(f"dp = {dp:g} nm\ndip = {dip:g} nm", pad=4)
                _letter(ax, ri * 6 + ci, dx=-0.16 if ci else -0.36)
                rows_csv.append(dict(bcl_ms=bcl, beats_compared=nb, gj=style.GJ_LABEL[gj], mesh_idx=m,
                                     dp_nm=style.GEOMETRY_NM[m][0], dip_nm=style.GEOMETRY_NM[m][1],
                                     members="-".join(map(str, spec.seeds)), rmse_mv=round(rmse, 4),
                                     pattern_fml=pf, pattern_reference=pr, run=str(spec.folder(root).relative_to(root))))
                del run
            bb = axes[ri, 0].get_position()
            fig.text(0.010, (bb.y0 + bb.y1) / 2, style.GJ_LABEL[gj], rotation=90, ha="center", va="center",
                     fontsize=7, fontweight="bold")
        fig.text(0.034, 0.47, "V (mV)", rotation=90, ha="center", va="center", fontsize=7)
        fig.text(0.54, 0.03, "Time (ms)", ha="center", fontsize=7)
        from matplotlib.lines import Line2D
        h = [Line2D([], [], color=style.C_REF, lw=1.1), Line2D([], [], color=style.C_FML, lw=0.9, ls="--", dashes=(3.0, 1.6))]
        fig.legend(h, ["Reference", "FML surrogate"], loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.54, 1.0), handlelength=2.6, columnspacing=2.2)
        fig.text(0.54, 0.915, f"BCL {bcl} ms, cell 41 of 50; RMSE over all 50 cells", ha="center", va="center",
                 fontsize=6.2, color=style.MUTED)
        written.append(style.save_png(fig, out / f"traces_12maps_bcl{bcl}.png", facecolor="white"))
        plt.close(fig)
    return written


# --------------------------------------------------------------------------- figure 2: memory and gating
def _memory_runs(root: Path):
    """(gj, dataset, memlen, bcl) -> RunSpec of the memory study."""
    specs = {(s.gj, s.dataset, s.memlen, int(s.bcl)): s for s in sweep1d.plan_study("memory")}
    return specs


def figure_memory(root: Path, cable_root, out: Path, rows_csv: list) -> list[Path]:
    """memory_traces.png and memory_rmse_bars.png; appends one row per run to ``rows_csv``.

    Rows: Strong GJ full traces, Strong GJ zoom on the repolarisation of beat 1, Reduced GJ full, Reduced GJ zoom;
    columns: BCL 400 / 200 x inputs V + h*j / V only."""
    plt = _plt()
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    specs = _memory_runs(root)
    rmse = {}
    Z0, Z1, ZY0, ZY1 = 190.0, 290.0, -92.0, 12.0          # zoom window: repolarisation of beat 1
    fig, axes = plt.subplots(4, 4, figsize=(180 * MM, 150 * MM), gridspec_kw=dict(height_ratios=[1.0, 0.8, 1.0, 0.8]))
    fig.subplots_adjust(left=0.10, right=0.985, top=0.885, bottom=0.07, wspace=0.16, hspace=0.62)
    col = [(b, nb, ds, lab) for b, nb in CASES for ds, lab in INPUTS]
    k_letter = 0
    for gi, gj in enumerate(("strong", "weak")):
        refs = {b: _reference(cable_root, 1, gj, b) for b, _ in CASES}
        for ci, (b, _, ds, lab) in enumerate(col):
            ax, zx = axes[2 * gi, ci], axes[2 * gi + 1, ci]
            ref, nb = refs[b]
            tmax = nb * b
            for a_ in (ax, zx):
                a_.plot(ref["t"], ref["v"][:, CELL], "-", color=style.C_REF, lw=1.2, zorder=2)
            for nm in MEMORY:
                run = _run(specs[(gj, ds, nm, b)].folder(root))
                r, pf, pr = _rmse(run, ref, b, nb)
                rmse[(gj, ds, nm, b)] = r
                rows_csv.append(dict(gj=style.GJ_LABEL[gj], inputs=lab, memory=MEM_TEXT[nm], bcl_ms=b,
                                     beats_compared=nb, rmse_mv=round(r, 4), pattern_fml=pf, pattern_reference=pr,
                                     run=str(specs[(gj, ds, nm, b)].folder(root).relative_to(root))))
                k = run["t"] <= tmax + 1e-9
                for a_ in (ax, zx):
                    a_.plot(run["t"][k], run["v"][k, CELL], color=MEM_COLOR[nm], ls=MEM_LS[nm], lw=0.95, zorder=3)
                del run
            _time_axis(ax, tmax)
            ax.set_ylim(-95, 55)
            ax.set_yticks([-80, -40, 0, 40])
            ax.add_patch(Rectangle((Z0, ZY0), Z1 - Z0, ZY1 - ZY0, fill=False, lw=0.5, ec=style.MUTED, ls=(0, (1, 1)),
                                   zorder=4))
            zx.set_xlim(Z0, Z1)
            zx.set_ylim(ZY0, ZY1)
            zx.set_xticks([200, 240, 280])
            zx.set_yticks([-80, -40, 0])
            if ci == 0:
                ax.set_ylabel("V (mV)")
                zx.set_ylabel("V (mV)")
            if gi == 0:
                ax.set_title(f"BCL {b} ms\n{lab}", pad=4)
            zx.text(0.98, 0.95, "zoom", transform=zx.transAxes, ha="right", va="top", fontsize=5.6, color=style.MUTED)
        for row in (2 * gi, 2 * gi + 1):
            for ci in range(4):
                _letter(axes[row, ci], k_letter, dx=-0.14 if ci else -0.34)
                k_letter += 1
        y0 = axes[2 * gi + 1, 0].get_position().y0
        y1 = axes[2 * gi, 0].get_position().y1
        fig.text(0.010, (y0 + y1) / 2, style.GJ_LABEL[gj], rotation=90, ha="center", va="center", fontsize=7,
                 fontweight="bold")
    fig.text(0.54, 0.018, "Time (ms)", ha="center", fontsize=7)
    h = [Line2D([], [], color=style.C_REF, lw=1.2)] + [Line2D([], [], color=MEM_COLOR[nm], ls=MEM_LS[nm], lw=1.0)
                                                         for nm in MEMORY]
    fig.legend(h, ["Reference"] + [f"FML surrogate, memory {MEM_TEXT[nm]}" for nm in MEMORY], loc="upper center",
               ncol=4, frameon=False, bbox_to_anchor=(0.54, 1.0), handlelength=2.6, columnspacing=1.6)
    fig.text(0.54, 0.957, f"dp {style.GEOMETRY_NM[1][0]:g} nm, dip {style.GEOMETRY_NM[1][1]:g} nm; cell 41 of 50; "
             f"zoom rows: repolarisation of beat 1 ({Z0:g}-{Z1:g} ms, dotted box)", ha="center", va="center",
             fontsize=6.2, color=style.MUTED)
    p1 = style.save_png(fig, out / "memory_traces.png", facecolor="white")
    plt.close(fig)
    p2 = figure_memory_bars(rmse, out)
    return [p1, p2]


def figure_memory_bars(rmse: dict, out: Path) -> Path:
    """memory_rmse_bars.png from ``rmse[(gj, dataset, memlen, bcl)]`` (mV)."""
    plt = _plt()
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 4, figsize=(180 * MM, 62 * MM), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.72, bottom=0.14, wspace=0.12)
    top = max(rmse.values())
    ymax = float(np.ceil(top * 1.18 * 2) / 2)
    panels = [(gj, b) for gj in ("strong", "weak") for b, _ in CASES]
    w = 0.26
    for pi, (gj, b) in enumerate(panels):
        ax = axes[pi]
        for gi, (ds, lab) in enumerate(INPUTS):
            for k, nm in enumerate(MEMORY):
                x = gi + (k - 1) * (w + 0.02)
                v = rmse[(gj, ds, nm, b)]
                ax.bar(x, v, width=w, color=MEM_COLOR[nm], edgecolor="white", linewidth=0.8, zorder=2)
                ax.text(x, v + ymax * 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=5.2, color=style.INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([lab for _, lab in INPUTS])
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.55, 1.55)
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", color=style.GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(f"{style.GJ_LABEL[gj]}\nBCL {b} ms", pad=4)
        _letter(ax, pi, dx=-0.10 if pi else -0.27)
    axes[0].set_ylabel("Voltage RMSE (mV)")
    h = [Patch(facecolor=MEM_COLOR[nm], edgecolor="white", label=f"memory {MEM_TEXT[nm]}") for nm in MEMORY]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.53, 1.0),
               handlelength=1.4, columnspacing=1.8)
    fig.text(0.53, 0.875, f"FML surrogate vs Reference, dp {style.GEOMETRY_NM[1][0]:g} nm, "
             f"dip {style.GEOMETRY_NM[1][1]:g} nm; RMSE over all 50 cells", ha="center", va="center", fontsize=6.2,
             color=style.MUTED)
    p = style.save_png(fig, out / "memory_rmse_bars.png", facecolor="white")
    plt.close(fig)
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="numsim.py paper1d", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="the sweep1d run tree (12 keys at BCL 400/200 + memory study)")
    ap.add_argument("--cable-root", default=None,
                    help="reference cable runs of Part 1 (default CABLE_ROOT, $FML_WORK_DIR/fem/cable_runs)")
    ap.add_argument("--out-dir", required=True, help="output folder of the figures")
    ap.add_argument("--only", choices=("keys", "memory"), default=None, help="make one figure group only")
    a = ap.parse_args(argv)
    try:
        root = Path(a.runs).expanduser().absolute()
        if not root.is_dir():
            raise ConfigError(f"--runs {root} is not a folder")
        cable_root = (str(Path(a.cable_root).expanduser().absolute()) if a.cable_root
                      else paths.cable_root_or_none())
        if cable_root is None:
            raise ConfigError("the reference cable runs are needed: give --cable-root (or CABLE_ROOT)")
        out = Path(paths.guard_out(a.out_dir, "--out-dir"))
        out.mkdir(parents=True, exist_ok=True)
        written = []
        if a.only in (None, "keys"):
            rows = []
            written += figure_keys(root, cable_root, out, rows)
            _write_csv(out / "rmse_12maps.csv", rows)
        if a.only in (None, "memory"):
            rows = []
            written += figure_memory(root, cable_root, out, rows)
            _write_csv(out / "rmse_memory.csv", rows)
        for p in written:
            print(f"wrote {p}", flush=True)
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
