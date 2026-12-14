#!/bin/bash
# run.sh - 3-D example of the manuscript, heterogeneous tissue (fig:tissue d-f, Supplementary Video 2).
#
# Reduced gap-junctional coupling everywhere; wide clefts (dp/dip 50/50 nm, mesh 31 = mesh 4 of the manuscript)
# in the ellipsoid, nominal clefts (10/10 nm, mesh 1) elsewhere.
# Block, pacing and convention: those of the manuscript's 3-D example (3D_example/run_case.sh): 100 x 100 x 40 cells,
# ellipsoid with semi-axes 30, 30, 17 cells at the centre, sealed (no-flux) faces, half a disc per x junction and a
# quarter per y / z junction, stimulus on the x = 0 face 50 uA/uF for 2 ms, cycle lengths 350, 300, 270, 250, 230,
# 210 ms and 205 ms x 4; GPU engine (numsim.py run3d_gpu).
#
# Usage (from any folder; Linux, or Git Bash on Windows; an NVIDIA GPU with 8 GB or more and torch built for CUDA;
# PyVista for the renderings):
#   bash Numerical_simulation/3D_example/Hetg_tissue/run.sh                     # the manuscript settings, about 36 min
#   OVERWRITE=1 bash Numerical_simulation/3D_example/Hetg_tissue/run.sh         # replace the outputs in this folder
#   SCHEME=implicit OUT_DIR=/tmp/block bash Numerical_simulation/3D_example/Hetg_tissue/run.sh   # implicit scheme
#   SEED=2 PRECISION=fp64 OUT_DIR=/tmp/b2 bash Numerical_simulation/3D_example/Hetg_tissue/run.sh
#
# Outputs (this folder, or OUT_DIR): fig_block.pdf / .png (the manuscript panels d-f of fig:tissue: cut-aways after the
#   stimuli of beats 1 and 9, probe traces P1-P4), renders/ (the cut-aways and the scale bar of the panels),
#   tissue3d_3d_pyvista_probes.mp4 (the video over beats 7-10, 1610-2430 ms: cut-away, -40 mV surface and six probe
#   traces, 1 ms per frame, 50 ms per second = Supplementary Video 2), render3d_pyvista_stills.png, probe_traces_3d.png,
#   beats.txt / beats.json (beat table), tissue3d.npz (activations per beat, probe traces, every setting), run.log.
#   frames_v.npy (1.9 GB) is kept next to tissue3d.npz, so the stills and the video can be re-rendered
#   with numsim.py render3d without re-running the simulation (KEEP_FRAMES=0 deletes it instead).
#
# Expected result with the manuscript settings: rhythm CCCCCCCCBC.  Every stimulus captures; the wave
#   enters the ellipsoid later with every shorter cycle, and at the third 205-ms beat (beat 9) it blocks at the
#   centre of the ellipsoid (7,180 ellipsoid cells and 5,868 cells of the column behind it not excited), runs round
#   it and enters its distal half from behind, while the surrounding block conducts the beat as a plane wave; beat
#   10 conducts again.
set -uo pipefail
for v in SCHEME IMPLICIT_SOLVER PRECISION SEED RENDER OUT_DIR OVERWRITE KEEP_FRAMES THREADS PYTHON PYTHON_POST \
         DEMO_MODELS; do
    [[ -n "${!v:-}" && -n "${!v//[[:space:]]/}" ]] || unset -v "$v"            # a blank value counts as unset
done

# ==== SETTINGS: numerical method (the defaults are those of the manuscript) =========================================
SCHEME=${SCHEME:-explicit}          # explicit: one predictor-corrector pass per macro step (the manuscript)
                                     # | implicit: macro-endpoint solve (engine_torch_implicit)
IMPLICIT_SOLVER=${IMPLICIT_SOLVER:-picard}  # implicit only: picard | anderson
PRECISION=${PRECISION:-mixed}       # GPU engine preset: mixed (float32 networks, float64 ORd11 and states; the
                                     # manuscript) | mixed-fast | fp32 | fp64
SEED=${SEED:-1}                     # map seed of both regions: 1 (the maps of the manuscript figures) .. 5
# ==== SETTINGS: outputs ===============================================================================================
RENDER=${RENDER:-auto}              # PyVista renderings (panels, stills, video): auto | true | false
OUT_DIR=${OUT_DIR:-}                # output folder (blank: this folder)
OVERWRITE=${OVERWRITE:-0}           # 1 = replace an earlier run's outputs in OUT_DIR (0: refused when they exist)
KEEP_FRAMES=${KEEP_FRAMES:-1}       # 1 = keep frames_v.npy (1.9 GB, float16 voltages every 1 ms), so
                                     # that render3d can redo the stills and the video without
                                     # re-running the simulation | 0 = delete it after the renderings
THREADS=${THREADS:-}                # CPU cores of the run and the renderings (blank: every core, not pinned)
PYTHON=${PYTHON:-python}            # Python of the simulation (torch with CUDA)
PYTHON_POST=${PYTHON_POST:-$PYTHON} # Python of the analysis and the renderings (PyVista)
DEMO_MODELS=${DEMO_MODELS:-}        # folder of the cablemix120_hj maps (blank: <repository>/models/gating_mem1ms)
# ==== THE CASE (fixed) =================================================================================================
CASE_LABEL="heterogeneous tissue (reduced GJ, 50/50 nm ellipsoid)"
OUTSIDE_MESH=1                       # mesh outside the ellipsoid: 1 = dp/dip 10/10 nm (mesh 1 of the manuscript)
INSIDE_MESH=31                        # mesh of the ellipsoid: 31 = dp/dip 50/50 nm (mesh 4 of the manuscript)
GJ=weak                                # gap-junction coupling: weak = reduced (73.5 nS)
FIG_TITLE="3D simulation"
FIG_LETTERS=def
PROBE_NAMES=("outside, before the region"
             "slow region, proximal"
             "slow region, center"
             "slow region, distal"
             "side corridor (path around)"
             "thin layer above the region")
# =======================================================================================================================
source "$(dirname -- "${BASH_SOURCE[0]}")/../run_case.sh"
