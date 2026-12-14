#!/usr/bin/env python3
"""Cuts FigureS1_data.npz from the full 10-beat cable runs of the memory / source study (mesh 1).

    FML_FIGURE_SOURCE=<full source data> python extract_data.py

Source (not in the repository): <source>/Figure2_S1_S2_memory_source/fem_reference/FEM1_<gj>_BCL<bcl>_nb10.mat and
fml_surrogate/<gj>_<source>_nm<M>_BCL<bcl>_nb10/simulation.npz (50 cells, saved every 0.02 ms); <source> =
cablemix120_hj (potential + gamma(hj)) or cablemix120 (potential only), memory M = 12 / 25 / 50 samples of 0.02 ms
(0.24 / 0.5 / 1 ms).

Kept (only what the figure draws): the last captured beat (BCL 300: beat 10, 2700-3000 ms; BCL 200: beat 9,
1600-2000 ms) with 10 ms on both sides.
  ref/<gj>_BCL<bcl>/time_ms (n,), phi_mv (n, 2), icleft_ua (n, 2, 2)      FEM reference
  fml/<gj>_<source>_nm<M>_BCL<bcl>/time_ms, phi_mv, icleft_ua               FML surrogate runs (memory 0.24 / 0.5 / 1 ms x two sources)
  .../rmse_phi_mv                                                           RMSE of phi, all 50 cells, the whole run
phi: cells 15 and 35; icleft: the junctions feeding them (14 and 34), side 0 pre-, 1 post-junctional.
"""
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figure_common as FC  # noqa: E402

CELLS = (14, 34)
CASES = ((300, 10, 9, 1), (200, 10, 8, 2))      # BCL, beats, 0-based last complete captured beat, window in BCLs
RUNS = [(ds, nm) for ds in ("cablemix120_hj", "cablemix120") for nm in (12, 25, 50)]                                # (source, memory samples)
PAD = 10.0


def cut(t, v, ic, t0, t1):
    w = (t >= t0 - PAD) & (t <= t1 + PAD)
    js = [c - 1 for c in CELLS]
    return t[w], v[w][:, CELLS].astype(np.float32), ic[w][:, js].astype(np.float32)


def main():
    src = FC.source() / "Figure2_S1_S2_memory_source"
    out = {}
    for gj in ("strong", "weak"):
        for bcl, nb, lb, nw in CASES:
            with h5py.File(src / "fem_reference" / f"FEM1_{gj}_BCL{bcl}_nb{nb}.mat", "r") as f:
                tr = np.asarray(f["t_save"]).ravel()
                vr = np.asarray(f["phi"])
                vr = vr if vr.shape[0] == tr.size else vr.T
                icr = np.transpose(np.asarray(f["Icleft"]), (2, 0, 1))
            t0, t1 = lb * bcl, min((lb + nw) * bcl, nb * bcl)
            k = f"ref/{gj}_BCL{bcl}/"
            out[k + "time_ms"], out[k + "phi_mv"], out[k + "icleft_ua"] = cut(tr, vr, icr, t0, t1)
            for ds, nm in RUNS:
                z = np.load(src / "fml_surrogate" / f"{gj}_{ds}_nm{nm}_BCL{bcl}_nb{nb}" / "simulation.npz")
                tf, vf, icf = z["time_ms"], z["voltage_mv"], z["icleft_ua"].astype(float)
                _, ia, ib = np.intersect1d(np.rint(tr / 0.02).astype(int), np.rint(tf / 0.02).astype(int),
                                           return_indices=True)
                k = f"fml/{gj}_{ds}_nm{nm}_BCL{bcl}/"
                out[k + "time_ms"], out[k + "phi_mv"], out[k + "icleft_ua"] = cut(tf, vf, icf, t0, t1)
                out[k + "rmse_phi_mv"] = float(np.sqrt(np.mean((vf[ib] - vr[ia]) ** 2)))
                print(k, round(out[k + "rmse_phi_mv"], 4))
    path = Path(__file__).resolve().parent / "FigureS1_data.npz"
    np.savez_compressed(path, **out)
    print(path, f"{path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
