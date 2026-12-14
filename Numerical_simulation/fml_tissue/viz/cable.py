"""Figures of 1-D cable runs (run1d --figures, report1d and cable1d).

    run_figure            traces.png of one run: the voltage of cells 0, n/5, n/2 and 4n/5 over the whole run, with
                          the reference cable run of the same key and BCL when it is found (RMSE in the title);
                          reference=False (the example study): the run alone, its capture pattern in the title
    example_figure        the downstream CV cell (cell 41 of 50) per key (rows) and BCL (columns): Reference solid,
                          FML dashed, RMSE and the capture patterns in every panel; reference=False (the example
                          study): FML only, the capture pattern and the CV of the last beat
    memory_figure         one GJ class and input set: cells 0, 10, 25, 40 at BCL 400 (4 beats) and 200 (5 beats),
                          Reference and the three memory lengths 0.24, 0.5 and 1 ms
    cable1d_figures       the three figures of a ``numsim.py cable1d`` run (1D_example): the voltage, the ionic
                          current and the cleft currents of the trace cells, whole run and first upstroke

Colour roles (fml_tissue.viz.style): Reference = blue C_REF, FML = orange C_FML (the memory figure gives each
memory length its own colour and dash pattern).  Panels are labelled by the junction geometry (dp/dip) and the
gap-junction class, never by the mesh.  PNG only (style.save_png).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from fml_tissue.analysis import cable as AC
from fml_tissue.viz import style

BAD = "#b3261e"                 # panel text when the capture pattern differs from the reference
# memory length M (steps of 0.02 ms) -> (label, colour, dash pattern) of the memory figure
MEMORY_STYLE = {12: ("memory 0.24 ms", "#7b2cbf", (0, (1, 1.2))),
                25: ("memory 0.5 ms", "#00a676", (0, (6, 2))),
                50: ("memory 1 ms", style.C_FML, (0, (3, 1.5, 1, 1.5)))}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def trace_cells(n_cells: int) -> list[int]:
    """Cells 0, n/5, n/2, 4n/5 (0, 10, 25, 40 for 50 cells)."""
    n = int(n_cells)
    return sorted({0, n // 5, n // 2, 4 * n // 5} & set(range(n)))


def key_label(mesh, gj) -> str:
    """'dp/dip 10/10 nm, Reduced GJ'."""
    dp, dip = style.GEOMETRY_NM[int(mesh)]
    return f"dp/dip {dp:g}/{dip:g} nm, {style.GJ_LABEL[gj]}"


def fml_label(ensemble_size) -> str:
    k = int(ensemble_size or 1)
    return f"FML surrogate ({k}-seed ensemble)" if k > 1 else "FML surrogate"


def reference_for(run: dict, cable_root):
    """(reference dict, beats compared, comparison row) of a loaded run, or (None, None, None)."""
    s = run["summary"]
    hit = AC.find_reference(cable_root, s["n_cells"], s["mesh"], s["gj"], s["bcl_ms"])
    if hit is None or run["t"] is None:
        return None, None, None
    path, nb_ref = hit
    nb = min(int(nb_ref), int(s["nbeats"]))
    i1, i2 = s.get("cv_cells") or AC.cv_cells(s["n_cells"])
    ref, _ = AC.load_reference(path, float(s["bcl_ms"]), nb, i1, i2)
    if ref is None or ref["v"].shape[1] != run["v"].shape[1]:
        return None, None, None
    return ref, nb, AC.compare(run, ref, float(s["bcl_ms"]), nb, i1, i2)


# --------------------------------------------------------------------------- one run
def run_figure(run_dir, cable_root=None, path=None, reference: bool = True) -> str:
    """traces.png of the run folder ``run_dir`` (or ``path``); returns a one-line description.  ``reference`` False:
    no reference lookup (``cable_root`` is not used), the run's capture pattern goes into the title."""
    plt = _plt()
    run = AC.load_run(Path(run_dir))
    if run is None or run["t"] is None:
        return f"traces.png not written: no voltage record in {run_dir}"
    s = run["summary"]
    bcl, nbeats = float(s["bcl_ms"]), int(s["nbeats"])
    ref, nb, cmp = reference_for(run, cable_root) if reference else (None, None, None)
    cells = trace_cells(s["n_cells"])
    title = f"{key_label(s['mesh'], s['gj'])}, BCL {bcl:g} ms"
    if cmp is not None:
        rmse = cmp.get("rmse_0p02_mv") if cmp.get("rmse_0p02_mv") is not None else cmp.get("rmse_0p2_mv")
        grid = "0.02" if cmp.get("rmse_0p02_mv") is not None else "0.2"
        title += (f"; RMSE {rmse:.2f} mV over {nb} beat{'s' if nb > 1 else ''} ({grid} ms grid), "
                  f"Reference {ref['pattern']}, FML {cmp.get('fml_pattern')}")
    elif not reference:
        title += f"; capture pattern {AC.captured_text(s.get('captured'))}"
    with plt.rc_context({"font.family": style.FONT_BODY, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False}):
        fig, axes = plt.subplots(len(cells), 1, figsize=(11, 1.9 * len(cells) + 1.0), dpi=150, sharex=True,
                                 sharey=True, squeeze=False)
        for i, c in enumerate(cells):
            ax = axes[i, 0]
            if ref is not None:
                ax.plot(ref["t"], ref["v"][:, c], "-", color=style.C_REF, lw=1.6, label="Reference")
            ax.plot(run["t"], run["v"][:, c], ls=(0, (4, 2)), color=style.C_FML, lw=1.3,
                    label=fml_label(s.get("ensemble_size")))
            if s.get("diverged_at_ms") is not None:
                ax.axvline(float(s["diverged_at_ms"]), color=BAD, lw=0.8)
            ax.set_xlim(0, nbeats * bcl)
            ax.grid(color=style.GRID, lw=0.5)
            ax.set_title(f"cell {c}", loc="left", fontsize=10)
        fig.supxlabel("time (ms)", fontweight="bold")
        fig.supylabel("V (mV)", fontweight="bold")
        H = 1.9 * len(cells) + 1.0
        fig.suptitle(title, fontsize=10.5, y=1 - 0.06 / H, va="top")
        h, lab = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.36 / H), ncol=2, frameon=False,
                   fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.68 / H))
        out = Path(path) if path is not None else Path(run_dir) / "traces.png"
        style.save_png(fig, out, facecolor="white")
        plt.close(fig)
    if not reference:
        return f"figure: {out.name} (without reference)"
    if ref is None:
        return f"figure: {out.name} (no reference cable run found)"
    return f"figure: {out.name} (reference {Path(ref['path']).name})"


# --------------------------------------------------------------------------- the example study (sweep1d, report1d)
def example_figure(panels: dict, keys: list, bcls: list, path, cell: int, n_cells: int,
                   reference: bool = True) -> Path:
    """Reference vs FML at one cell; ``panels[(mesh, gj, bcl)]`` = dict(run, ref, cmp, nb) (any may be None).
    ``reference`` False (the example study): FML only, every panel with the capture pattern and the last beat's CV."""
    plt = _plt()
    from matplotlib.lines import Line2D
    rc = {"font.family": style.FONT_BODY, "font.size": 10, "axes.linewidth": 0.8, "axes.edgecolor": style.INK,
          "xtick.color": style.INK, "ytick.color": style.INK, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
          "xtick.major.size": 3, "ytick.major.size": 3, "axes.spines.top": False, "axes.spines.right": False}
    R, C = len(keys), len(bcls)
    W, H = 3.7 * C + 1.0, 2.2 * R + 1.1                   # inches; the margins below are fixed in inches
    ens = max([int((p.get("run") or {}).get("summary", {}).get("ensemble_size") or 1) for p in panels.values()]
              or [1])
    with plt.rc_context(rc):
        fig, axes = plt.subplots(R, C, figsize=(W, H), dpi=300, squeeze=False, sharey=True)
        fig.subplots_adjust(left=0.85 / W, right=1 - 0.15 / W, top=1 - 0.72 / H, bottom=0.55 / H,
                            wspace=0.12, hspace=0.55)
        for ri, (mesh, gj) in enumerate(keys):
            for ci, bcl in enumerate(bcls):
                ax = axes[ri, ci]
                p = panels.get((mesh, gj, bcl)) or {}
                run, ref, cmp, nb = p.get("run"), p.get("ref"), p.get("cmp"), p.get("nb")
                nbeats = nb or (int(run["summary"]["nbeats"]) if run else 1)
                if ref is not None:
                    ax.plot(ref["t"], ref["v"][:, cell], "-", color=style.C_REF, lw=1.5, zorder=2)
                if run is not None and run.get("t") is not None:
                    keep = run["t"] <= nbeats * bcl + 1e-9
                    ax.plot(run["t"][keep], run["v"][keep, cell], "--", color=style.C_FML, lw=1.3, dashes=(4, 2),
                            zorder=3)
                    div = run["summary"].get("diverged_at_ms")
                    if div is not None:
                        ax.axvline(float(div), color=BAD, lw=0.8, alpha=0.7)
                if run is None or run.get("t") is None:
                    txt, col = ("run missing" if run is None else f"run {run.get('status')}"), style.MUTED
                elif not reference:
                    cvs = run["summary"].get("cv_cm_s") or [None]
                    txt = (f"capture pattern {AC.captured_text(run['summary'].get('captured'))}\n"
                           f"CV beat {len(cvs)}: {'-' if cvs[-1] is None else f'{cvs[-1]:.2f} cm/s'}")
                    col = style.MUTED
                elif cmp is None:
                    txt = f"no reference\nFML {AC.captured_text(run['summary'].get('captured'))}"
                    col = style.MUTED
                else:
                    rmse = cmp.get("rmse_0p02_mv") if cmp.get("rmse_0p02_mv") is not None else cmp.get("rmse_0p2_mv")
                    txt = (f"RMSE {'-' if rmse is None else f'{rmse:.1f}'} mV\n"
                           f"Ref {ref['pattern']}  FML {cmp.get('fml_pattern', '?')}")
                    col = style.MUTED if cmp.get("pattern_match") else BAD
                ax.text(0.03, 0.98, txt, transform=ax.transAxes, ha="left", va="top", fontsize=7.0, color=col,
                        linespacing=1.25, family="DejaVu Sans Mono")
                ax.set_xlim(0, nbeats * bcl)
                ax.set_xticks(np.arange(0, nbeats * bcl, 400 if nbeats * bcl > 1000 else 200))
                ax.set_ylim(-98, 102)                                  # head room for the panel text
                ax.set_yticks([-80, -40, 0, 40])
                ax.grid(color=style.GRID, lw=0.5, zorder=0)
                ax.set_axisbelow(True)
                ax.tick_params(labelsize=8)
                ax.set_title(f"{key_label(mesh, gj)}, BCL {bcl:g} ms", loc="left", fontsize=9.0, fontweight="bold",
                             color=style.INK, pad=4)
        y_mid = (axes[-1, 0].get_position().y0 + axes[0, 0].get_position().y1) / 2
        fig.text(0.22 / W, y_mid, "Membrane potential (mV)", rotation=90, ha="center", va="center", fontsize=10.5,
                 fontweight="bold", color=style.INK)
        fig.text((axes[0, 0].get_position().x0 + axes[0, -1].get_position().x1) / 2, 0.08 / H, "Time (ms)",
                 ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=style.INK)
        handles = [Line2D([], [], color=style.C_REF, lw=1.5),
                   Line2D([], [], color=style.C_FML, lw=1.3, ls="--", dashes=(4, 2))]
        labels = ["Reference", fml_label(ens)]
        if not reference:
            handles, labels = handles[1:], labels[1:]
        fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.99, 1.0), ncol=2, frameon=False,
                   fontsize=9.0, handlelength=2.8, columnspacing=1.6)
        fig.text(0.012, 1 - 0.12 / H, f"Cell {cell + 1} of {n_cells}", ha="left", va="top", fontsize=9.0,
                 color=style.MUTED)
        out = style.save_png(fig, path, facecolor="white")
        plt.close(fig)
    return out


# --------------------------------------------------------------------------- memory lengths
def memory_figure(gj: str, inputs: str, cases: dict, path, cells=(0, 10, 25, 40)) -> Path:
    """One GJ class and input set: rows = cells, columns = the cases [(bcl, nb)]; ``cases[(bcl, nb)]`` =
    dict(ref=reference dict or None, runs={memlen: loaded run or None})."""
    plt = _plt()
    pre = "FML, V + h·j, " if inputs == "hj" else "FML, V only, "
    order = list(cases)
    with plt.rc_context({"font.family": style.FONT_BODY, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False}):
        fig, axes = plt.subplots(len(cells), len(order), figsize=(13, 2.2 * len(cells) + 0.8), dpi=200,
                                 sharey=True, squeeze=False)
        for j, (b, nb) in enumerate(order):
            ref, runs = cases[(b, nb)]["ref"], cases[(b, nb)]["runs"]
            for i, c in enumerate(cells):
                ax = axes[i, j]
                if ref is not None:
                    ax.plot(ref["t"], ref["v"][:, c], "-", color=style.C_REF, lw=1.8, label="Reference")
                for nm, (lab, col, ls) in MEMORY_STYLE.items():
                    r = runs.get(nm)
                    if r and r["t"] is not None:
                        k = r["t"] <= nb * b
                        ax.plot(r["t"][k], r["v"][k, c], ls=ls, color=col, lw=1.5, label=pre + lab)
                ax.set_xlim(0, nb * b)
                ax.grid(color=style.GRID, lw=0.5)
                ax.set_title(f"{style.GJ_LABEL[gj]}, BCL {b:g} ms, cell {c}", loc="left", fontsize=10)
        fig.supxlabel("time (ms)", fontweight="bold")
        fig.supylabel("V (mV)", fontweight="bold")
        h, lab = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", ncol=4, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        out = style.save_png(fig, path, facecolor="white")
        plt.close(fig)
    return out


# --------------------------------------------------------------------------- the 1-D example (numsim.py cable1d)
CABLE1D_FIGURES = ("voltage_traces.png", "ionic_current_traces.png", "cleft_current_traces.png")


def cable1d_figures(npz_path, out_dir=None) -> list[Path]:
    """The three figures of a ``numsim.py cable1d`` run, drawn from its archive (cable1d.npz) alone.

    One row per trace cell: the whole run on the left, the first activation (3 ms before to 12 ms after the 0 mV
    upstroke of beat 1) on the right.  voltage_traces.png: V; ionic_current_traces.png: I_ion without the stimulus
    (ORd11 currents of the lateral membrane); cleft_current_traces.png: the cleft currents of the left and right
    disc (flow-map outputs), the current into the terminal patch at the cable ends, and their sum.  Currents in nA,
    outward positive: C dV/dt = -(I_ion + I_cleft + I_stim).  Returns the paths written.
    """
    plt = _plt()
    path = Path(npz_path)
    out_dir = path.parent if out_dir is None else Path(out_dir)
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    t, cells = d["time_ms"], [int(c) for c in d["trace_cells"]]
    bcl, nbeats, n = float(d["bcl_ms"]), int(d["nbeats"]), int(d["n_cells"])
    act = d["activation_ms"]
    cvs = ", ".join("-" if not np.isfinite(c) else f"{c:.2f}" for c in d["cv_cm_s"]) or "-"
    pattern = "".join({1: "1", 0: "0"}.get(int(c), "-") for c in d["captured"])
    title = (f"1-D cable: {key_label(int(d['mesh']), str(d['gj']))}, {n} cells, BCL {bcl:g} ms x {nbeats}, "
             f"{fml_label(len(d['seeds']))}, {d['scheme']} scheme")
    sub = (f"capture pattern {pattern}; CV per beat (cells {int(d['cv_cells'][0])} to {int(d['cv_cells'][1])}): "
           f"{cvs} cm/s" + (f"; diverged at {float(d['diverged_at_ms']):g} ms" if np.isfinite(d["diverged_at_ms"])
                            else ""))
    k_of = {c: k for k, c in enumerate(cells)}
    curves = {
        "voltage_traces.png": ("V (mV)", [("V", d["voltage_mv"][:, cells], style.C_FML, "-", 1.3)]),
        "ionic_current_traces.png": ("I_ion (nA)", [("ionic current I_ion (lateral membrane, no stimulus)",
                                                     d["iion_ua"] * 1e3, style.C_FML, "-", 1.3)]),
        "cleft_current_traces.png": ("I_cleft (nA)", [
            ("left disc", d["cleft_left_ua"] * 1e3, style.INK, (0, (1.5, 1.5)), 1.0),
            ("right disc", d["cleft_right_ua"] * 1e3, style.MUTED, (0, (5, 2)), 1.0),
            ("terminal patch (end cells)", np.where(d["patch_ua"] != 0.0, d["patch_ua"], np.nan) * 1e3,
             style.MUTED, (0, (1, 2.5)), 1.2),
            ("sum (the cell's I_cleft)", d["cleft_total_ua"] * 1e3, style.C_FML, "-", 1.4)]),
    }
    written = []
    H = 1.75 * len(cells) + 1.25
    for name, (ylabel, series) in curves.items():
        with plt.rc_context({"font.family": style.FONT_BODY, "font.size": 9.5, "axes.spines.top": False,
                             "axes.spines.right": False}):
            fig, axes = plt.subplots(len(cells), 2, figsize=(12, H), dpi=150, squeeze=False,
                                     gridspec_kw=dict(width_ratios=(3.2, 1.0)))
            for c in cells:
                k = k_of[c]
                a0 = float(act[0, c]) if act.shape[0] and act[0, c] >= 0 else None
                zoom = (max(0.0, a0 - 3.0), a0 + 12.0) if a0 is not None else (0.0, 15.0)
                for col, (ax, xlim) in enumerate(((axes[k, 0], (0.0, nbeats * bcl)), (axes[k, 1], zoom))):
                    keep = (t >= xlim[0]) & (t <= xlim[1])
                    for label, y, color, ls, lw in series:
                        yk = y[:, k] if y.ndim == 2 else y
                        if not np.isfinite(yk).any():           # e.g. no terminal patch on an interior cell
                            continue
                        ax.plot(t[keep], yk[keep], ls=ls, color=color, lw=lw, label=label)
                    ax.set_xlim(*xlim)
                    ax.grid(color=style.GRID, lw=0.5)
                    if name != "voltage_traces.png":
                        ax.axhline(0.0, color=style.GRID, lw=0.8, zorder=0)
                end = (" (left end of the cable)" if c == 0 else " (right end of the cable)" if c == n - 1
                       else "")
                axes[k, 0].set_title(f"cell {c}{end if name == 'cleft_current_traces.png' else ''}", loc="left",
                                     fontsize=9.5)
                axes[k, 1].set_title("beat 1 upstroke" if a0 is not None else "no activation in beat 1",
                                     loc="left", fontsize=9, color=style.MUTED)
            axes[-1, 0].set_xlabel("time (ms)")
            axes[-1, 1].set_xlabel("time (ms)")
            fig.supylabel(ylabel, fontweight="bold")
            fig.suptitle(title, fontsize=10.5, y=1 - 0.05 / H, va="top")
            fig.text(0.5, 1 - 0.30 / H, sub, ha="center", va="top", fontsize=9, color=style.MUTED)
            found = {}
            for ax in axes[:, 0]:
                for hh, ll in zip(*ax.get_legend_handles_labels()):
                    found.setdefault(ll, hh)
            seen = {s[0]: found[s[0]] for s in series if s[0] in found}      # the order of the series
            fig.legend(list(seen.values()), list(seen.keys()), loc="upper center", bbox_to_anchor=(0.5, 1 - 0.50 / H),
                       ncol=len(seen), frameon=False, fontsize=9)
            fig.tight_layout(rect=(0, 0, 1, 1 - 0.80 / H))
            written.append(style.save_png(fig, out_dir / name, facecolor="white"))
            plt.close(fig)
    return written
