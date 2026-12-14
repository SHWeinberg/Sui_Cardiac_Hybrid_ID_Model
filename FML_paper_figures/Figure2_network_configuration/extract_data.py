#!/usr/bin/env python3
"""Writes Figure2_data.csv: RMSE of the axial potential of the 32 closed-loop cable runs of the memory / source study.

    FML_FIGURE_SOURCE=<full source data> python extract_data.py

Source (not in the repository): <source>/Figure2_S1_S2_memory_source/fem_reference/FEM1_<gj>_BCL<bcl>_nb10.mat and
fml_surrogate/<gj>_<source>_nm<M>_BCL<bcl>_nb10/simulation.npz (mesh 1, 50 cells, 10 beats, saved every 0.02 ms).
RMSE over all 50 cells and the whole run.  Columns: gj (strong / weak = reduced GJ coupling), bcl_ms, source
(phi+hj = potential + gamma(hj), phi = potential only), memory_ms, rmse_mv."""
import csv
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figure_common as FC  # noqa: E402

SOURCES = (("cablemix120_hj", "phi+hj"), ("cablemix120", "phi"))
MEMORY = ((12, "0.24"), (25, "0.5"), (50, "1"), (100, "2"))


def main():
    src = FC.source() / "Figure2_S1_S2_memory_source"
    rows = []
    for gj in ("strong", "weak"):
        for bcl in (300, 200):
            with h5py.File(src / "fem_reference" / f"FEM1_{gj}_BCL{bcl}_nb10.mat", "r") as f:
                tr = np.asarray(f["t_save"]).ravel()
                vr = np.asarray(f["phi"])
                vr = vr if vr.shape[0] == tr.size else vr.T
            kr = np.rint(tr / 0.02).astype(int)
            for ds, name in SOURCES:
                for nm, mem in MEMORY:
                    z = np.load(src / "fml_surrogate" / f"{gj}_{ds}_nm{nm}_BCL{bcl}_nb10" / "simulation.npz")
                    tf, vf = z["time_ms"], z["voltage_mv"]
                    _, ia, ib = np.intersect1d(kr, np.rint(tf / 0.02).astype(int), return_indices=True)
                    assert ia.size == kr.size
                    rows.append(dict(gj=gj, bcl_ms=bcl, source=name, memory_ms=mem,
                                     rmse_mv=repr(float(np.sqrt(np.mean((vf[ib] - vr[ia]) ** 2))))))
                    print(rows[-1])
    with open(Path(__file__).resolve().parent / "Figure2_data.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
