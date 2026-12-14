#!/usr/bin/env python3
"""Writes Figure5_data.csv: local conduction velocity along the heterogeneous cable, FEM reference and FML surrogate.

    FML_FIGURE_SOURCE=<full source data> python extract_data.py

Source (not in the repository): <source>/Figure5_S3_heterogeneous_cable/comparison/<gj>_BCL<bcl>_nb10.npz (activation
times act_ref / act_fml of 10 beats x 50 cells, first 0 mV upcrossing; junction_meshes).  50-cell cable, every one of
the 49 junctions with a random mesh (seed 20261017), 10 beats.

Local CV of cell n = 2 L_cell / (t_act(n+1) - t_act(n-1)), L_cell = 100 um, cells 2..49; the last captured beat of
each case (the beat the figure draws).  One row per case and cell:
  gj (strong / weak = reduced GJ coupling), bcl_ms, beat, nbeats, cell (1-based),
  cv_fem_cm_s, cv_fml_cm_s (nan for cells 1 and 50),
  mesh_next_junction, dp_nm, dip_nm: mesh of the junction between this cell and the next (empty for cell 50)."""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figure_common as FC  # noqa: E402

L_CELL_CM = 100e-4
GEOMETRY_NM = {1: (10, 10), 10: (10, 70), 16: (30, 30), 31: (50, 50), 37: (70, 10), 46: (70, 70)}   # (dp, dip)


def local_cv(act):
    cv = np.full(act.shape, np.nan)
    dt = act[:, 2:] - act[:, :-2]
    with np.errstate(invalid="ignore", divide="ignore"):
        cv[:, 1:-1] = np.where(dt > 0, 2 * L_CELL_CM / (dt * 1e-3), np.nan)
    return cv


def main():
    src = FC.source() / "Figure5_S3_heterogeneous_cable" / "comparison"
    rows = []
    for gj in ("strong", "weak"):
        for bcl in (300, 200):
            z = np.load(src / f"{gj}_BCL{bcl}_nb10.npz")
            jm = z["junction_meshes"]
            cr, cf = local_cv(z["act_ref"]), local_cv(z["act_fml"])
            b = int(np.nonzero(np.isfinite(z["act_ref"][:, 1:-1]).all(axis=1))[0][-1])     # last captured beat
            for n in range(50):
                m = int(jm[n]) if n < 49 else None
                rows.append(dict(gj=gj, bcl_ms=bcl, beat=b + 1, nbeats=10, cell=n + 1, cv_fem_cm_s=repr(float(cr[b, n])),
                                 cv_fml_cm_s=repr(float(cf[b, n])), mesh_next_junction="" if m is None else m,
                                 dp_nm="" if m is None else GEOMETRY_NM[m][0], dip_nm="" if m is None else GEOMETRY_NM[m][1]))
    with open(Path(__file__).resolve().parent / "Figure5_data.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
