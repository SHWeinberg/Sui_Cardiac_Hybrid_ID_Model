"""1-D report: tables and figures of a tree of cable runs (sweep1d writes the tree and calls this at the end).

    python Numerical_simulation/numsim.py report1d --out-dir RUNROOT                    # the example study
    python Numerical_simulation/numsim.py report1d --out-dir RUNROOT --study paper
    python Numerical_simulation/numsim.py report1d --out-dir RUNROOT --study memory --cable-root DIR

Writes into RUNROOT/report (or --report-dir) what the study's runs allow:

    every study     cv_table.csv / .md     one row per run found below RUNROOT: key, maps, members, BCL, capture
                                           pattern, CV per beat, status, implicit-solve statistics, wall time; except
                                           in the example, also the beat-5 CV error against the reference CV (50
                                           cells, 5 beats) and whether the CVs equal the published closed-loop run
                                           of the same members
                    README.txt             what each file is; the settings and the members (SHA-256) of every key
    example         example_traces.png     one cell (cell 4n/5 + 1, i.e. 41 of 50) per key (rows) and BCL
                                           (columns) of the example protocol, FML only: the capture pattern and the
                                           last beat's CV in every panel
    cv_bcl          cv_bcl.png             the paper's CV-BCL figure (viz/cvbcl.py): the CV of beat 5 on the reference's
                                           descending branch (BCL 1000 ms down to its CV minimum), one common y-span
                    cv_bcl.csv             its points: gj, mesh_idx, dp_nm, dip_nm, source (reference | FML),
                                           bcl_ms, cv_beat5_cm_s (rounded to 4 decimals)
                    first_block.md / .csv  per key the first BCL (from 1000 ms down) with a blocked beat and its
                                           capture pattern, reference and FML
    memory          rmse_memory.md / .csv  V RMSE over all 50 cells on the reference 0.02 ms grid, BCL 400 over 4
                                           beats and BCL 200 over 5 beats, GJ x inputs (V + h*j | V only) x memory
                                           (0.24, 0.5, 1 ms); the best value per GJ and column in bold
                    memory_traces_<gating|voltage_only>_<strong|weak>.png   cells 0, 10, 25, 40 at BCL 400 / 200
    paper           everything of cv_bcl and memory, and example_traces.png of the Reduced GJ dp/dip 10/10 and
                    50/50 nm runs at BCL 400 and 200 ms (cv_bcl runs) against the reference cable runs: Reference
                    solid, FML dashed, RMSE and capture patterns

The example has no reference: nothing is compared and CABLE_ROOT is not looked up (--cable-root or --cv-reference
with --study example is a configuration error).  Inputs of the other studies besides the runs: the reference CV
(--cv-reference: the shipped reference/cv_bcl_reference.csv, made with MATLAB run_cv_restitution.m, or a CV_ROOT
folder of Part 1's step cv_reference) and the reference cable runs for the traces and the RMSE (--cable-root,
default CABLE_ROOT = $FML_WORK_DIR/fem/cable_runs: <root>/N<n>/FEM<m>/<gj>/BCL<b>_nb<k>.mat, MATLAB -v7.3 files
read with h5py).  A missing input only skips the parts that need it (a note is printed and written into
README.txt).

Exit status: 0 ok, 2 configuration error before anything is written (e.g. an example option that is invalid or
given with a fixed study).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from fml_tissue import paths, sweep1d
from fml_tissue.analysis import cable as AC
from fml_tissue.paths import ConfigError

GNAME = {"strong": "Strong GJ", "weak": "Reduced GJ"}
MEMORY_TEXT = {12: "0.24 ms", 25: "0.5 ms", 50: "1 ms"}
INPUTS_TEXT = {"hj": "V + h·j", "v": "V only"}
MEMORY_CASES = ((400.0, 4), (200.0, 5))           # (BCL, beats compared with the reference)
DEFAULT_SEEDS = (1, 2, 3, 4, 5)
# example_traces.png of the paper report: the protocol of its panels (Reduced GJ dp/dip 10/10 and 50/50 nm at BCL
# 400 and 200 ms; the runs are cv_bcl runs), against the reference cable runs
PAPER_EXAMPLE = dict(mesh=(1, 31), gj=("weak",), dataset="cablemix120_hj", memlen=50, seeds="1 2 3 4 5",
                     bcl=(400.0, 200.0), nbeats=5, n_cells=50, save_every_ms="auto", scheme="implicit")


# --------------------------------------------------------------------------- runs on disk
def seeds_of_stem(stem: str):
    """Members from an ensemble stem: ens_FEM<m>_<gj> = 1-5, ..._seeds1-2-3 = those; None otherwise."""
    m = re.fullmatch(r"ens_FEM\d+_(?:strong|weak)(?:_seeds([0-9-]+))?", stem)
    if not m:
        return None
    return list(DEFAULT_SEEDS) if m.group(1) is None else [int(s) for s in m.group(1).split("-")]


def discover_runs(root: Path) -> list[dict]:
    """Every run below root: <root>/<dataset>_nm<M>/<stem>/N<n>/BCL<b>_nb<k>/summary.json."""
    runs = []
    for s_path in sorted(Path(root).glob("*_nm*/ens_FEM*/N*/BCL*_nb*/summary.json")):
        folder = s_path.parent
        group, stem, ncell, bcl = folder.parts[-4], folder.parts[-3], folder.parts[-2], folder.parts[-1]
        mg = re.fullmatch(r"(.+)_nm(\d+)", group)
        mn = re.fullmatch(r"N(\d+)", ncell)
        mb = re.fullmatch(r"BCL([0-9.]+)_nb(\d+)", bcl)
        if not (mg and mn and mb):
            continue
        try:
            summary = json.loads(s_path.read_text())
        except (OSError, ValueError):
            summary = {"status": "unreadable"}
        seeds = summary.get("seeds") or seeds_of_stem(stem)
        runs.append(dict(folder=folder, group=group, dataset=mg.group(1), memlen=int(mg.group(2)), stem=stem,
                         n_cells=int(mn.group(1)), bcl=float(mb.group(1)), nbeats=int(mb.group(2)), seeds=seeds,
                         summary=summary))
    return runs


def read_summary(folder: Path):
    """summary.json of a run folder, None when it is missing; {"status": "unreadable"} when it cannot be parsed."""
    s_path = Path(folder) / "summary.json"
    if not s_path.exists():
        return None
    try:
        return json.loads(s_path.read_text())
    except (OSError, ValueError):
        return {"status": "unreadable"}


def fml_row(folder: Path):
    """The CV-BCL record of one run (the rule of the published figure): None when missing; a run that did not end
    ok has no CV."""
    d = read_summary(folder)
    if d is None:
        return None
    if d.get("status") != "ok":
        return dict(cv=None, captured=[], status=d.get("status"))
    cv = d["cv_cm_s"][-1] if d.get("cv_cm_s") else None
    return dict(cv=cv, captured=[bool(c) for c in d["captured"]], status="ok")


def descending(rows: dict) -> list:
    """[(bcl, cv)] of the beat-5 rule, from BCL 1000 down to the curve's own CV minimum (inclusive)."""
    pts = [(b, rows[b]["cv"]) for b in sweep1d.CV_BCL_BCLS
           if rows.get(b) is not None and rows[b]["cv"] is not None and rows[b]["captured"]
           and rows[b]["captured"][-1]]
    if not pts:
        return []
    k = int(np.argmin([c for _, c in pts]))
    return pts[:k + 1]


def on_branch(rows: dict, branch: list) -> list:
    """[(bcl, cv)] of the beat-5 rule at the BCLs of another curve's descending branch (the reference's), so that
    both curves of a panel are drawn on the same BCLs; a BCL whose fifth beat is not captured has no point."""
    return [(b, rows[b]["cv"]) for b, _ in branch
            if rows.get(b) is not None and rows[b]["cv"] is not None and rows[b]["captured"]
            and rows[b]["captured"][-1]]


def _fmt(x, spec="{:.3f}"):
    return "-" if x is None else spec.format(x)


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- tables
def cv_table(runs: list[dict], ref_table: dict | None, out: Path) -> list[str]:
    """cv_table.csv / .md, one row per run; ``ref_table`` None (the example study): without the reference columns."""
    rows = []
    for r in runs:
        s = r["summary"]
        cv = s.get("cv_cm_s") or []
        ref = None if ref_table is None else ref_table.get((s.get("gj"), s.get("mesh"), r["bcl"]))
        dcv5, same = "", ""
        if ref is not None and r["n_cells"] == 50 and r["nbeats"] == 5 and s.get("status") == "ok":
            if ref["cv_beat5"] is not None and cv and cv[-1] is not None:
                dcv5 = round((cv[-1] / ref["cv_beat5"] - 1) * 100, 4)
            pub = ref.get("published")
            if (pub is not None and r["dataset"] == "cablemix120_hj" and r["memlen"] == 50
                    and r["seeds"] == pub["seeds"]):
                same = int(list(cv) == pub["cv"] and [bool(c) for c in s.get("captured") or []] == pub["captured"])
        dp, dip = paths.fml_config.GEOMETRY_NM.get(s.get("mesh"), (None, None))
        row = dict(
            group=r["group"], mesh_idx=s.get("mesh"), gj=s.get("gj"), dp_nm=dp, dip_nm=dip,
            seeds="-".join(map(str, r["seeds"] or [])), n_cells=r["n_cells"], bcl_ms=f"{r['bcl']:g}",
            nbeats=r["nbeats"], status=s.get("status"), pattern=AC.captured_text(s.get("captured")),
            cv_cm_s=";".join("nan" if c is None else repr(c) for c in cv),
            cv_last_beat_cm_s="" if s.get("cv_last_beat") is None else s["cv_last_beat"],
            dcv_beat5_pct_vs_reference=dcv5, cv_identical_to_published=same,
            diverged_at_ms="" if s.get("diverged_at_ms") is None else s["diverged_at_ms"],
            trials_mean=s.get("trials_mean"), trials_max=s.get("trials_max"),
            nonconverged_steps=s.get("nonconverged_steps"), max_residual_mv=s.get("max_residual_mv"),
            scheme=s.get("scheme"), wall_s=None if s.get("wall_s") is None else round(s["wall_s"], 1),
            folder=str(r["folder"].relative_to(r["folder"].parents[3])))
        if ref_table is None:                                   # the example study: no reference columns
            del row["dcv_beat5_pct_vs_reference"], row["cv_identical_to_published"]
        rows.append(row)
    rows.sort(key=lambda x: (x["group"], x["gj"] or "", x["mesh_idx"] or 0, x["n_cells"], -float(x["bcl_ms"])))
    if not rows:
        return ["cv_table: no run found"]
    _write_csv(out / "cv_table.csv", rows)
    with_ref = ref_table is not None
    L = ["# 1-D runs: capture and conduction velocity", "",
         "CV per beat (cm/s; the MATLAB run_cv_restitution rule, cells n/5 -> 4n/5); pattern: 1 captured, 0 blocked."
         + (" dCV5 = beat-5 CV error against the reference CV (50 cells, 5 beats only). published = the CVs equal "
            "the published closed-loop run of the same members (1 = bit for bit)." if with_ref
            else " The 1-D example has no reference: no CV error, no comparison with the published runs."), "",
         "| maps | GJ | mesh | dp/dip (nm) | members | N | BCL | beats | status | pattern | CV per beat (cm/s) | "
         + ("dCV5 (%) | published | " if with_ref else "") + "trials mean / max | non-conv. | wall (s) |",
         "|---" * (16 if with_ref else 14) + "|"]
    for x in rows:
        cvs = (" ".join("-" if c == "nan" else f"{float(c):.3f}" for c in x["cv_cm_s"].split(";"))
               if x["cv_cm_s"] else "-")
        tm = "-" if x["trials_mean"] is None else f"{x['trials_mean']:.3f} / {x['trials_max']}"
        geo = "-" if x["dp_nm"] is None else f"{x['dp_nm']:g}/{x['dip_nm']:g}"
        refs = ""
        if with_ref:
            dcv = "-" if x["dcv_beat5_pct_vs_reference"] == "" else x["dcv_beat5_pct_vs_reference"]
            pub = "-" if x["cv_identical_to_published"] == "" else x["cv_identical_to_published"]
            refs = f"{dcv} | {pub} | "
        L.append(f"| {x['group']} | {GNAME.get(x['gj'], x['gj'])} | {x['mesh_idx']} | {geo} | {x['seeds']} | "
                 f"{x['n_cells']} | {x['bcl_ms']} | {x['nbeats']} | {x['status']} | {x['pattern']} | {cvs} | "
                 f"{refs}{tm} | {x['nonconverged_steps']} | {x['wall_s']} |")
    (out / "cv_table.md").write_text("\n".join(L) + "\n")
    return [f"cv_table.csv / .md: {len(rows)} runs"]


def cv_bcl_outputs(root: Path, ref_table: dict, out: Path) -> list[str]:
    """cv_bcl.png / .csv and first_block.md / .csv from the cv_bcl runs of the tree."""
    from fml_tissue.viz.cvbcl import cv_bcl_figure

    specs = {(s.mesh, s.gj, int(s.bcl)): s for s in sweep1d.plan_study("cv_bcl")}
    curves, rows_csv, fb_md, fb_csv, notes = {}, [], [], [], []
    n_runs, k_members = 0, set()
    for gj, gname in (("strong", "Strong GJ"), ("weak", "Reduced GJ")):
        for m in sweep1d.MESHES:
            R = {}
            for b in sweep1d.CV_BCL_BCLS:
                rec = ref_table.get((gj, m, float(b)))
                R[b] = None if rec is None else dict(cv=rec["cv_beat5"], captured=rec["captured"])
            S = {b: fml_row(specs[(m, gj, b)].folder(root)) for b in sweep1d.CV_BCL_BCLS}
            n_runs += sum(x is not None for x in S.values())
            k_members.add(len(specs[(m, gj, sweep1d.CV_BCL_BCLS[0])].seeds))
            ref_branch = descending(R)
            curves[(gj, m)] = (ref_branch, on_branch(S, ref_branch))
            if len(curves[(gj, m)][1]) < len(ref_branch):
                notes.append(f"{gname} FEM{m}: FML has a beat-5 CV at {len(curves[(gj, m)][1])} of the "
                             f"{len(ref_branch)} reference BCLs")
            dp, dip = paths.fml_config.GEOMETRY_NM[m]
            for src, pts in (("reference", curves[(gj, m)][0]), ("FML", curves[(gj, m)][1])):
                for b, cv in pts:
                    rows_csv.append(dict(gj=gname, mesh_idx=m, dp_nm=dp, dip_nm=dip, source=src, bcl_ms=b,
                                         cv_beat5_cm_s=round(cv, 4)))
            ref_fb = next((f"{b} ({AC.captured_text(R[b]['captured'])})" for b in sweep1d.CV_BCL_BCLS
                           if R[b] and not all(R[b]["captured"])), "none")
            ref_b = next((b for b in sweep1d.CV_BCL_BCLS if R[b] and not all(R[b]["captured"])), None)
            fm, fm_b = "none", None
            summaries = {b: read_summary(specs[(m, gj, b)].folder(root)) for b in sweep1d.CV_BCL_BCLS}
            found = sum(d is not None for d in summaries.values())
            for b in sweep1d.CV_BCL_BCLS:
                d = summaries[b]
                if d is not None:
                    cap = d.get("captured") or []
                    if cap and not all(cap):
                        fm, fm_b = f"{b} ({AC.captured_text(cap)})", b
                        break
            if found == 0:
                fm = "-"
            seeds = specs[(m, gj, 1000)].seeds
            fb_md.append(f"| {gname} | FEM{m} | {ref_fb} | {fm} |")
            fb_csv.append(dict(gj=gname, mesh_idx=m, dp_nm=dp, dip_nm=dip, fml_seeds="-".join(map(str, seeds)),
                               ref_first_block_bcl_ms="" if ref_b is None else ref_b,
                               ref_pattern="" if ref_b is None else AC.captured_text(R[ref_b]["captured"]),
                               fml_first_block_bcl_ms="" if fm_b is None else fm_b,
                               fml_pattern="" if fm_b is None else fm.split("(")[1].rstrip(")"),
                               fml_runs_found=found))
    if not ref_table:
        notes.append("cv_bcl: no reference CV: the reference curves and columns are empty")
    if n_runs == 0:
        notes.append("cv_bcl: no cv_bcl run in this tree (cablemix120_hj_nm50, 50 cells, 5 beats): cv_bcl.png, "
                     "cv_bcl.csv and first_block.* are not written")
        return notes
    k = max(k_members) if k_members else 1
    legend = f"FML surrogate ({k}-seed ensemble)" if k > 1 else "FML surrogate"
    span, axis = cv_bcl_figure(curves, out / "cv_bcl.png", legend_fml=legend)
    _write_csv(out / "cv_bcl.csv", rows_csv)
    (out / "first_block.md").write_text("\n".join(
        ["| GJ | mesh | first BCL with a blocked beat, reference | same, FML |", "|---|---|---|---|"] + fb_md) + "\n")
    _write_csv(out / "first_block.csv", fb_csv)
    return notes + [f"cv_bcl.png / .csv: {n_runs} of {len(specs)} runs found, common y-span {span:.3f} cm/s "
                    f"(axis {axis:.3f}); first_block.md / .csv"]


def _reference(cable_root, n_cells, mesh, gj, bcl, nbeats, notes):
    """Reference trace dict for (key, BCL) over min(file beats, nbeats) beats, or None (with a note)."""
    hit = AC.find_reference(cable_root, n_cells, mesh, gj, bcl)
    if hit is None:
        notes.append(f"no reference cable run N{n_cells}/FEM{mesh}/{gj}/BCL{bcl:g}_nb<k>.mat"
                     + ("" if cable_root else " (no CABLE_ROOT)"))
        return None, None
    path, nb_ref = hit
    nb = min(int(nb_ref), int(nbeats))
    i1, i2 = AC.cv_cells(n_cells)
    ref, err = AC.load_reference(path, float(bcl), nb, i1, i2)
    if ref is None:
        notes.append(f"reference {path} not used: {err}")
        return None, None
    print(f"  reference trace: {path} (first {nb} beats)", flush=True)
    return ref, nb


def memory_outputs(root: Path, cable_root, out: Path) -> list[str]:
    """rmse_memory.md / .csv and the four memory_traces_*.png from the memory runs of the tree."""
    from fml_tissue.viz.cable import memory_figure

    notes = []
    specs = {(s.gj, s.dataset, s.memlen, s.bcl): s for s in sweep1d.plan_study("memory")}
    if not any((s.folder(root) / "summary.json").exists() for s in specs.values()):
        return notes + ["memory: no memory run in this tree: rmse_memory.* and memory_traces_*.png are not written"]
    try:
        import h5py  # noqa: F401  (the reference cable runs are MATLAB -v7.3 files)
    except ImportError:
        return notes + ["memory: the Python package h5py is not installed: the reference cable runs cannot be read, "
                        "rmse_memory.* and memory_traces_*.png are skipped"]
    hits = {(gj, b): AC.find_reference(cable_root, 50, 1, gj, b) for gj in GNAME for b, _ in MEMORY_CASES}
    if not any(hits.values()):
        return notes + ["memory: the reference cable runs N50/FEM1/<gj>/BCL400_nb4.mat and BCL200_nb5.mat were not "
                        "found: rmse_memory.* and memory_traces_*.png are skipped; give --cable-root (CABLE_ROOT) "
                        "with the Part-1 cable runs"]
    rows, figs = [], []
    for gj in ("strong", "weak"):                    # one GJ class at a time: 12 runs and 2 references in memory
        refs = {b: _reference(cable_root, 50, 1, gj, b, nb, notes) for b, nb in MEMORY_CASES}
        runs = {(ds, nm, b): AC.load_run(s.folder(root)) for (g, ds, nm, b), s in specs.items() if g == gj}
        for inputs, ds in (("hj", "cablemix120_hj"), ("v", "cablemix120")):
            for nm in sweep1d.MEMORY_LENGTHS:
                row = dict(GJ=GNAME[gj], inputs=INPUTS_TEXT[inputs], memory=MEMORY_TEXT[nm])
                for b, _ in MEMORY_CASES:
                    ref, nb = refs[b]
                    run = runs[(ds, nm, b)]
                    c = AC.compare(run, ref, b, nb, 10, 40) if ref is not None and run is not None else {}
                    row[f"rmse_bcl{b:g}_mv"] = c.get("rmse_0p02_mv")
                    row[f"pattern_bcl{b:g}"] = c.get("fml_pattern")
                    row[f"ref_pattern_bcl{b:g}"] = None if ref is None else ref["pattern"]
                rows.append(row)
        for inputs, ds, tag in (("hj", "cablemix120_hj", "gating"), ("v", "cablemix120", "voltage_only")):
            cases = {(b, refs[b][1] or nb): dict(ref=refs[b][0],
                                                runs={nm: runs[(ds, nm, b)] for nm in sweep1d.MEMORY_LENGTHS})
                     for b, nb in MEMORY_CASES}
            figs.append(memory_figure(gj, inputs, cases, out / f"memory_traces_{tag}_{gj}.png").name)
        del runs, refs
    _write_csv(out / "rmse_memory.csv", rows)
    L = ["| GJ | inputs | memory | RMSE voltage trajectory, BCL 400 (mV) | RMSE voltage trajectory, BCL 200 (mV) |",
         "|---|---|---|---|---|"]
    for gname in (GNAME["strong"], GNAME["weak"]):
        rr = [r for r in rows if r["GJ"] == gname]
        best = {}
        for b in (400, 200):
            vals = [r[f"rmse_bcl{b}_mv"] for r in rr if r[f"rmse_bcl{b}_mv"] is not None]
            best[b] = min(vals) if vals else None
        for k, r in enumerate(rr):
            cells = []
            for b in (400, 200):
                v = r[f"rmse_bcl{b}_mv"]
                s = "-" if v is None else f"{v:.2f}"
                cells.append(f"**{s}**" if v is not None and abs(v - best[b]) < 1e-12 else s)
            L.append(f"| {gname if k == 0 else ''} | {r['inputs']} | {r['memory']} | {cells[0]} | {cells[1]} |")
    md = ("# FEM1 voltage RMSE vs reference, 5-seed ensembles, 120k recipe\n\n"
          "RMSE over all 50 cells on the reference 0.02 ms grid; BCL 400 over 4 beats (0-1600 ms), "
          "BCL 200 over 5 beats (0-1000 ms).  Best value per GJ and column in bold.\n\n" + "\n".join(L) + "\n")
    (out / "rmse_memory.md").write_text(md)
    return notes + ["rmse_memory.md / .csv; " + ", ".join(sorted(figs))]


def example_outputs(root: Path, protocol: dict | None, cable_root, out: Path, reference: bool = True) -> list[str]:
    """example_traces.png of the runs of an example protocol (None = sweep1d.EXAMPLE): against the reference cable
    runs below ``cable_root`` (the paper report), or FML only with ``reference`` False (the example study)."""
    from fml_tissue.viz.cable import example_figure

    notes = []
    p = dict(sweep1d.EXAMPLE, **{k: v for k, v in (protocol or {}).items() if v is not None})
    specs = {(s.mesh, s.gj, s.bcl): s for s in sweep1d.plan_study("example", protocol)}
    keys = [(int(m), g) for m in p["mesh"] for g in p["gj"]]
    bcls = [float(b) for b in p["bcl"]]
    n_cells = int(p["n_cells"])
    cell = AC.cv_cells(n_cells)[1]
    panels, found = {}, 0
    for mesh, gj in keys:
        for b in bcls:
            spec = specs[(mesh, gj, b)]
            run = AC.load_run(spec.folder(root))
            found += run is not None
            ref, nb = (None, None)
            cmp = None
            if reference and run is not None and run["t"] is not None:
                ref, nb = _reference(cable_root, n_cells, mesh, gj, b, spec.nbeats, notes)
                if ref is not None:
                    i1, i2 = AC.cv_cells(n_cells)
                    cmp = AC.compare(run, ref, b, nb, i1, i2)
            panels[(mesh, gj, b)] = dict(run=run, ref=ref, cmp=cmp, nb=nb)
    if found == 0:
        return notes + ["example: no example run in this tree: example_traces.png is not written"]
    example_figure(panels, keys, bcls, out / "example_traces.png", cell, n_cells, reference=reference)
    lines = []
    for (mesh, gj, b), pnl in panels.items():
        c = pnl["cmp"] or {}
        if c:
            lines.append(f"  FEM{mesh} {gj} BCL {b:g}: RMSE {_fmt(c.get('rmse_0p02_mv'), '{:.2f}')} mV (0.02 ms grid, "
                         f"{pnl['nb']} beats), Reference {pnl['ref']['pattern']}, FML {c.get('fml_pattern')}")
    return notes + [f"example_traces.png: {found} of {len(panels)} runs, cell {cell + 1} of {n_cells}"] + lines


def readme(root: Path, runs: list[dict], written: list[str], notes: list[str], study: str, cable_root,
           cv_source, out: Path) -> None:
    """README.txt of the report: the files in ``out``, the reference inputs, the settings and members of the runs
    and the report log."""
    L = [f"1-D report of {root}", f"study: {study}; written {time.strftime('%Y-%m-%d %H:%M:%S')}", "",
         "Files:"]
    describe = {
        "cv_table.csv": "one row per run: key, maps, members, BCL, capture pattern, CV per beat, status, "
                        "implicit-solve statistics, beat-5 CV error vs the reference, equality with the published run",
        "cv_table.md": "the same as a Markdown table",
        "example_traces.png": "the example study: Reference (solid) vs FML (dashed) at one cell, RMSE and patterns",
        "cv_bcl.png": "CV-BCL, Reference vs FML, beat-5 CV, on the reference's descending branch (down to its CV minimum)",
        "cv_bcl.csv": "the points of cv_bcl.png (cv_beat5_cm_s rounded to 4 decimals)",
        "first_block.md": "first BCL with a blocked beat per key, reference and FML",
        "first_block.csv": "the same with the members and the BCLs as numbers",
        "rmse_memory.md": "V RMSE vs the reference traces, FEM1, GJ x inputs x memory, best in bold",
        "rmse_memory.csv": "the same with the capture patterns",
    }
    if study == "example":                                  # the example study has no reference
        describe.update({
            "cv_table.csv": "one row per run: key, maps, members, BCL, capture pattern, CV per beat, status, "
                            "implicit-solve statistics",
            "example_traces.png": "the example study: FML at one cell per key and BCL, capture pattern and the last "
                                  "beat's CV"})
    for f in sorted(out.iterdir()):
        if f.is_file() and f.name != "README.txt":
            text = describe.get(f.name) or ("voltage traces of the memory study (cells 0, 10, 25, 40; BCL 400 and "
                                            "200 ms; Reference and memory 0.24 / 0.5 / 1 ms)"
                                            if f.name.startswith("memory_traces_") else "")
            L.append(f"  {f.name:42s} {text}")
    if study == "example":
        L += ["", "No reference: the example study is not compared with the reference cable runs or the reference CV "
                  "(the comparisons of the paper are the studies cv_bcl, memory and paper).", ""]
    else:
        L += ["", f"Reference CV: {cv_source}", f"Reference cable runs: {cable_root or 'none'}", ""]
    if runs:
        s0 = runs[0]["summary"]
        L.append("Settings of the runs (as stored in summary.json; first run, differences listed below):")
        keys = ("scheme", "implicit_solver", "dt_fine_ms", "adaptive_dt", "coupling_tol_mv", "orientation", "engine",
                "stim_amp", "jax_version")
        L.append("  " + ", ".join(f"{k} {s0.get(k)}" for k in keys))
        for k in keys:
            vals = sorted({json.dumps(r["summary"].get(k)) for r in runs})
            if len(vals) > 1:
                L.append(f"  NOTE: {k} differs between runs: {', '.join(vals)}")
        L += ["", "Maps and members (SHA-256 of every member checkpoint, in member order):"]
        seen = {}
        for r in runs:
            s = r["summary"]
            key = (r["group"], r["stem"])
            if key in seen:
                continue
            names = [Path(p).name for p in (s.get("checkpoint") or "").split(",") if p]
            seen[key] = True
            L.append(f"  {r['group']}/{r['stem']}: seeds {r['seeds']}, maps from {s.get('models_source', '?')}")
            for name, sha in zip(names, (s.get("checkpoint_sha256") or "").split(",")):
                L.append(f"    {sha}  {name}")
    if notes:
        L += ["", "Report log (what was written, what was skipped and why):"] + [f"  {n}" for n in notes]
    L += ["", "Written by numsim.py report1d."]
    (out / "README.txt").write_text("\n".join(L) + "\n")


def make_report(root, study: str = "example", protocol: dict | None = None, report_dir=None, cable_root=None,
                cv_reference=None) -> list[str]:
    """Write the report of ``study`` for the run tree ``root``; returns the lines it printed.  The example has no
    reference: ConfigError when ``cable_root`` or ``cv_reference`` is given with it."""
    root = Path(root)
    if study not in sweep1d.STUDIES:
        raise ConfigError(f"study must be one of {', '.join(sweep1d.STUDIES)}, got {study!r}")
    sweep1d.check_reference_options(study, cable_root, cv_reference)
    sweep1d.plan_study(study, protocol)         # protocol errors (e.g. --seeds) before anything is written, as sweep1d
    out = Path(paths.guard_out(report_dir if report_dir is not None else root / "report", "--report-dir"))
    out.mkdir(parents=True, exist_ok=True)
    print(f"report of {root} ({study}) -> {out}", flush=True)
    if study == "example":
        cv_source, ref_table, notes = None, None, []
        print("  no reference: the example study is not compared with the reference cable runs or the reference CV",
              flush=True)
    else:
        cv_source = Path(cv_reference) if cv_reference else paths.REFERENCE_CSV
        ref_table, notes = AC.load_cv_reference(cv_source)
        print(f"  reference CV: {cv_source} ({len(ref_table)} entries)", flush=True)
        print(f"  reference cable runs: {cable_root or 'none (CABLE_ROOT not set or missing)'}", flush=True)
    runs = discover_runs(root)
    written = cv_table(runs, ref_table, out)
    if study in ("cv_bcl", "paper"):
        written += cv_bcl_outputs(root, ref_table, out)
    if study in ("memory", "paper"):
        written += memory_outputs(root, cable_root, out)
    if study == "example":
        written += example_outputs(root, protocol, None, out, reference=False)
    elif study == "paper":
        written += example_outputs(root, PAPER_EXAMPLE, cable_root, out)
    msgs = [w for w in written]
    readme(root, runs, written, [n for n in notes + written if not n.startswith(" ")], study, cable_root, cv_source,
           out)
    for line in msgs:
        print(("  " if not line.startswith(" ") else "") + line, flush=True)
    return msgs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="numsim.py report1d", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True, help="the run tree (sweep1d --out-dir)")
    ap.add_argument("--study", choices=sweep1d.STUDIES, default="example",
                    help="which outputs: example (default; no reference), cv_bcl, memory, paper (all)")
    sweep1d.add_protocol_args(ap)
    ap.add_argument("--report-dir", default=None, help="output folder (default <out-dir>/report)")
    ap.add_argument("--cable-root", default=None,
                    help="reference cable runs (default CABLE_ROOT, $FML_WORK_DIR/fem/cable_runs; may be missing); "
                         "refused with --study example")
    ap.add_argument("--cv-reference", default=None,
                    help="reference CV: a CSV like reference/cv_bcl_reference.csv (default) or a CV_ROOT folder; "
                         "refused with --study example")
    a = ap.parse_args(argv)
    try:
        root = Path(a.out_dir).expanduser().absolute()
        if not root.is_dir():
            raise ConfigError(f"--out-dir {root} is not a folder")
        sweep1d.check_reference_options(a.study, a.cable_root, a.cv_reference)
        if a.study == "example":                    # no reference: CABLE_ROOT is not looked up
            cable_root = None
        else:
            cable_root = (str(Path(a.cable_root).expanduser().absolute()) if a.cable_root
                          else paths.cable_root_or_none())
        make_report(root, a.study, sweep1d.protocol_of(a), a.report_dir, cable_root, a.cv_reference)
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
