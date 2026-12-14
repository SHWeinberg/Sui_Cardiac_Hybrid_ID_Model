#!/usr/bin/env python3
"""Cuts Figure3_data.npz from the full 10-beat cable runs (mesh 1; Strong / Reduced GJ; BCL 300 / 200 ms).

    FML_FIGURE_SOURCE=<full source data> python extract_data.py

Source (not in the repository): <source>/Figure3_cable_mesh1/fem_reference/FEM1_<gj>_BCL<bcl>_nb10.mat (FEM
reference) and fml_surrogate/FEM1_<gj>_BCL<bcl>_nb10/simulation.npz (FML surrogate), 50 cells, saved every 0.02 ms.

Kept per case <gj>_BCL<bcl> (only what the figure draws), prefix "<gj>_BCL<bcl>/":
  time_ref_ms, time_fml_ms        (Nt,)       the 0.02-ms time grids
  phi_ref_mv, phi_fml_mv          (Nt, 2)     axial potential of cells 15 and 35
  phi_fml_all_cells_mv            (Nt/25, 50) FML potential of all 50 cells every 0.5 ms (waterfall, panel a)
  icleft_ref_ua, icleft_fml_ua    (Nt, 2, 2)  cleft currents of the junctions feeding cells 15 and 35
                                              (junctions 14 and 34; side 0 pre-, 1 post-junctional)
  rmse_phi_mv                     RMSE of phi over all 50 cells and the whole run
  rmse_icleft_pct_peak            RMSE of Icleft over all 49 junctions, both sides, in % of the largest reference |Icleft|
  pattern_ref, pattern_fml        capture pattern of the 10 beats (1 captured, 0 blocked)
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figure_common as FC  # noqa: E402
from fml_tissue.analysis import cable as AC  # noqa: E402

CASES = (("strong", 300), ("strong", 200), ("weak", 300), ("weak", 200))
CELLS = (14, 34)
NB, DS = 10, 25


def pattern(t, v, bcl):
    cap, _, _ = AC.beat_metrics(t, v, bcl, NB, 10, 40)
    return "".join("-" if c is None else ("1" if c else "0") for c in cap)


def main():
    src = FC.source() / "Figure3_cable_mesh1"
    out = {}
    for gj, bcl in CASES:
        with h5py.File(src / "fem_reference" / f"FEM1_{gj}_BCL{bcl}_nb{NB}.mat", "r") as f:
            tr = np.asarray(f["t_save"]).ravel()
            vr = np.asarray(f["phi"])
            vr = vr if vr.shape[0] == tr.size else vr.T
            icr = np.transpose(np.asarray(f["Icleft"]), (2, 0, 1))
        d = src / "fml_surrogate" / f"FEM1_{gj}_BCL{bcl}_nb{NB}"
        z = np.load(d / "simulation.npz")
        assert json.loads((d / "summary.json").read_text())["status"] == "ok"
        tf, vf, icf = z["time_ms"], z["voltage_mv"], z["icleft_ua"].astype(float)
        kr, kf = np.rint(tr / 0.02).astype(int), np.rint(tf / 0.02).astype(int)
        _, ia, ib = np.intersect1d(kr, kf, return_indices=True)
        js = [c - 1 for c in CELLS]
        k = f"{gj}_BCL{bcl}/"
        out[k + "time_ref_ms"], out[k + "time_fml_ms"] = tr, tf
        out[k + "phi_ref_mv"] = vr[:, CELLS].astype(np.float32)
        out[k + "phi_fml_mv"] = vf[:, CELLS].astype(np.float32)
        out[k + "phi_fml_all_cells_mv"] = vf[::DS].astype(np.float32)
        out[k + "icleft_ref_ua"] = icr[:, js].astype(np.float32)
        out[k + "icleft_fml_ua"] = icf[:, js].astype(np.float32)
        out[k + "rmse_phi_mv"] = float(np.sqrt(np.mean((vf[ib] - vr[ia]) ** 2)))
        out[k + "rmse_icleft_pct_peak"] = float(np.sqrt(np.mean((icf[ib] - icr[ia]) ** 2)) / np.abs(icr).max() * 100)
        out[k + "pattern_ref"], out[k + "pattern_fml"] = pattern(tr, vr, bcl), pattern(tf, vf, bcl)
        print(k, out[k + "rmse_phi_mv"], out[k + "rmse_icleft_pct_peak"], out[k + "pattern_ref"], out[k + "pattern_fml"])
    path = Path(__file__).resolve().parent / "Figure3_data.npz"
    np.savez_compressed(path, **out)
    print(path, f"{path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
