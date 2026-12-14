#!/usr/bin/env python3
"""Cuts Figure6_data.npz from the tissue examples of Numerical_simulation/ (run their <case>/run.sh first).

    python extract_data.py

Source: Numerical_simulation/2D_example/Hetg_tissue/tissue2d.npz (sheet, 100 x 100 cells) and
3D_example/Hetg_tissue/{tissue3d.npz, renders/} (block, 100 x 100 x 40 cells).

Kept (only what the figure draws):
  sheet/frame_time_ms (10,), frame_voltage_mv (10, 10000)   the ten voltage maps drawn (beats 1 and 8)
  sheet/nx, ny, circle_center, circle_radius, probe_cells, stim_onsets_ms, protocol_total_ms
  sheet/step_time_ms, probe_voltage_mv                      probe traces P1-P4 of the sheet
  <block>/stim_onsets_ms, protocol_total_ms, frame_time_ms, probe_voltage_mv   probe traces P1-P4 of the block
  <block>/render_b<beat>_<k>_png   the ten PyVista cut-away renders of the block (PNG bytes, 900 x 720 px window)
  <block>/scalebar_json            end points of the scale bar in the last render
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figure_common as FC  # noqa: E402
from fml_tissue.viz import paper_tissue as PT  # noqa: E402

NS = FC.PKG / "Numerical_simulation"

SHEET_KEYS = ("nx", "ny", "stim_onsets_ms", "protocol_total_ms", "circle_center", "circle_radius", "probe_cells",
              "step_time_ms", "probe_voltage_mv")
BLOCK_KEYS = ("stim_onsets_ms", "protocol_total_ms", "frame_time_ms", "probe_voltage_mv")


def block(out, name, run):
    z = np.load(run / "tissue3d.npz")
    for k in BLOCK_KEYS:
        out[f"{name}/{k}"] = z[k]
    out[f"{name}/probe_voltage_mv"] = z["probe_voltage_mv"].astype(np.float32)
    for p in sorted((run / "renders").glob("render_b*_*.png")):
        out[f"{name}/{p.stem}_png"] = np.frombuffer(p.read_bytes(), dtype=np.uint8)
    out[f"{name}/scalebar_json"] = (run / "renders" / "scalebar.json").read_text()


def main():
    out = {}
    z = np.load(NS / "2D_example" / "Hetg_tissue" / "tissue2d.npz")
    for k in SHEET_KEYS:
        out[f"sheet/{k}"] = z[k]
    out["sheet/probe_voltage_mv"] = z["probe_voltage_mv"].astype(np.float32)
    tf, on = np.asarray(z["frame_time_ms"], float), np.asarray(z["stim_onsets_ms"], float)
    want = [on[0] + dt for dt in PT.TIMES_1] + [on[PT.BEAT_SHEET_B - 1] + dt for dt in PT.TIMES_SHEET_B]
    idx = sorted({int(np.argmin(np.abs(tf - t))) for t in want})
    out["sheet/frame_time_ms"] = tf[idx]
    out["sheet/frame_voltage_mv"] = np.asarray(z["frame_voltage_mv"])[idx]
    block(out, "block", NS / "3D_example" / "Hetg_tissue")
    path = Path(__file__).resolve().parent / "Figure6_data.npz"
    np.savez_compressed(path, **out)
    print(path, f"{path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
