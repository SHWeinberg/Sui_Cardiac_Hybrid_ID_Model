#!/bin/bash
# run.sh - 2-D example of the manuscript, homogeneous tissue (control: no wide-cleft region).
#
# Reduced gap-junctional coupling and nominal clefts (dp/dip 10/10 nm, mesh 1) at every junction; the disk is
# only marked in the figures (the site of the wide-cleft region of Hetg_tissue).
# Sheet, pacing and convention: those of the manuscript's 2-D example (2D_example/run_case.sh): 100 x 100 cells,
# disk of radius 30 cells at the centre, sealed (no-flux) edges, half a disc per connection, left-edge stimulus
# 50 uA/uF for 2 ms, cycle lengths 250 ms x 4, 220 ms x 2, 206 ms x 4; GPU engine (numsim.py run3d_gpu, nz = 1).
#
# Usage (from any folder; Linux, or Git Bash on Windows; an NVIDIA GPU and torch built for CUDA):
#   bash Numerical_simulation/2D_example/Homog_tissue/run.sh                     # the manuscript settings, about 5 min
#   OVERWRITE=1 bash Numerical_simulation/2D_example/Homog_tissue/run.sh         # replace the outputs in this folder
#   SCHEME=implicit OUT_DIR=/tmp/sheet bash Numerical_simulation/2D_example/Homog_tissue/run.sh   # implicit scheme
#   SEED=3 PRECISION=fp64 OUT_DIR=/tmp/s3 bash Numerical_simulation/2D_example/Homog_tissue/run.sh
#
# Outputs (this folder, or OUT_DIR): fig_sheet.pdf / .png (the manuscript panels: voltage maps of beats 1 and 8,
#   probe traces P1-P4), tissue2d.mp4 (the video: voltage map and probe traces, 1 ms per frame, 30 ms per second),
#   beats.txt / beats.json (beat table), tissue2d.npz (frames every 1 ms in float16, activations, probe traces),
#   tissue3d.npz (the archive of the GPU engine), region_map.png, activation_map.png, activation_map_last_beat.png,
#   peak_map.png, probe_traces.png, snapshots.png, run.log.  frames_v.npy is deleted at the end (KEEP_FRAMES=1
#   keeps it).
#
# Expected result with the manuscript settings: rhythm CNCCCCCCCC: after the non-initiated beat 2
#   every beat conducts across the whole sheet as a plane wave.
set -uo pipefail
for v in SCHEME IMPLICIT_SOLVER PRECISION SEED VIDEO OUT_DIR OVERWRITE KEEP_FRAMES PYTHON PYTHON_POST DEMO_MODELS; do
    [[ -n "${!v:-}" && -n "${!v//[[:space:]]/}" ]] || unset -v "$v"            # a blank value counts as unset
done

# ==== SETTINGS: numerical method (the defaults are those of the manuscript) =========================================
SCHEME=${SCHEME:-explicit}          # explicit: one predictor-corrector pass per macro step (the manuscript)
                                     # | implicit: macro-endpoint solve (engine_torch_implicit)
IMPLICIT_SOLVER=${IMPLICIT_SOLVER:-picard}  # implicit only: picard | anderson
PRECISION=${PRECISION:-fp32}        # GPU engine preset: fp32 (the manuscript) | mixed (float32 networks, float64
                                     # ORd11 and states) | mixed-fast | fp64
SEED=${SEED:-1}                     # map seed of both regions: 1 (the maps of the manuscript figures) .. 5
# ==== SETTINGS: outputs ===============================================================================================
VIDEO=${VIDEO:-true}                # true | false: the video tissue2d.mp4
OUT_DIR=${OUT_DIR:-}                # output folder (blank: this folder)
OVERWRITE=${OVERWRITE:-0}           # 1 = replace an earlier run's outputs in OUT_DIR (0: refused when they exist)
KEEP_FRAMES=${KEEP_FRAMES:-0}       # 1 = keep frames_v.npy (45 MB; the same frames are in tissue2d.npz)
PYTHON=${PYTHON:-python}            # Python of the simulation (torch with CUDA)
PYTHON_POST=${PYTHON_POST:-$PYTHON} # Python of the figures and the video
DEMO_MODELS=${DEMO_MODELS:-}        # folder of the cablemix120_hj maps (blank: <repository>/models/gating_mem1ms)
# ==== THE CASE (fixed) =================================================================================================
CASE_LABEL="homogeneous tissue (reduced GJ, 10/10 nm everywhere)"
OUTSIDE_MESH=1                       # mesh outside the disk: 1 = dp/dip 10/10 nm (mesh 1 of the manuscript)
INSIDE_MESH=1                        # mesh of the disk: 1 = dp/dip 10/10 nm, as outside (no region)
GJ=weak                                # gap-junction coupling: weak = reduced (73.5 nS)
FIG_TITLE="Homogeneous sheet: mesh 1 at every junction, reduced coupling"
# =======================================================================================================================
source "$(dirname -- "${BASH_SOURCE[0]}")/../run_case.sh"
