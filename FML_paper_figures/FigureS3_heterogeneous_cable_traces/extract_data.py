#!/usr/bin/env python3
"""Cuts FigureS3_data.npz from the full 10-beat runs of the heterogeneous cable.

    FML_FIGURE_SOURCE=<full source data> python extract_data.py

Source (not in the repository): <source>/Figure5_S3_heterogeneous_cable/comparison/<gj>_BCL<bcl>_nb10.npz (FEM
reference and FML surrogate on one 0.02-ms grid) and <gj>_BCL<bcl>_nb10_metrics.json.

Kept (only what the figure draws): the last two beats with 10 ms on both sides, prefix "<gj>_BCL<bcl>/":
  time_ms (n,)
  phi_ref_mv, phi_fml_mv (n, 2)            axial potential of cells 15 and 35
  icleft_ref_ua, icleft_fml_ua (n, 2, 2)   cleft currents of the junctions feeding them (14 and 34; side 0 pre-,
                                           1 post-junctional)
  rmse_phi_mv            RMSE of phi over all 50 cells and the whole run
  rmse_icleft_pct_peak   RMSE of Icleft over all junctions and sides in % of the largest reference |Icleft|
  pattern_fml            capture pattern of the 10 beats of the FML surrogate
junction_meshes (49,): mesh of every junction (1, 10, 16, 31, 37, 46 = meshes 1-6 of the paper)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figure_common as FC  # noqa: E402

CELLS = (14, 34)
NB, PAD = 10, 10.0


def main():
    src = FC.source() / "Figure5_S3_heterogeneous_cable" / "comparison"
    out = {}
    for gj in ("strong", "weak"):
        for bcl in (300, 200):
            z = np.load(src / f"{gj}_BCL{bcl}_nb{NB}.npz")
            met = json.loads((src / f"{gj}_BCL{bcl}_nb{NB}_metrics.json").read_text())
            t = z["t"]
            assert np.array_equal(t, z["t_ic"])
            t1 = bcl * NB; t0 = t1 - 2 * bcl
            w = (t >= t0 - PAD) & (t <= t1 + PAD)
            js = [c - 1 for c in CELLS]
            k = f"{gj}_BCL{bcl}/"
            out[k + "time_ms"] = t[w]
            out[k + "phi_ref_mv"] = z["v_ref"][w][:, CELLS].astype(np.float32)
            out[k + "phi_fml_mv"] = z["v_fml"][w][:, CELLS].astype(np.float32)
            out[k + "icleft_ref_ua"] = z["icleft_ref"][w][:, js]
            out[k + "icleft_fml_ua"] = z["icleft_fml"][w][:, js]
            out[k + "rmse_phi_mv"] = float(met["v_rmse_mv"])
            out[k + "rmse_icleft_pct_peak"] = float(100 * np.sqrt(np.mean(z["icleft_rmse"] ** 2)) / z["icleft_peak_ref"].max())
            out[k + "pattern_fml"] = met["pattern_fml"]
            out["junction_meshes"] = z["junction_meshes"]
            assert z["v_ref"].shape[1] == 50
    path = Path(__file__).resolve().parent / "FigureS3_data.npz"
    np.savez_compressed(path, **out)
    print(path, f"{path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
