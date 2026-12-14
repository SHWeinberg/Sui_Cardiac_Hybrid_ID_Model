#!/bin/bash
# run_case.sh - the shared part of the three 2-D examples; sourced by <case>/run.sh, which sets the SETTINGS and the
# case (CASE_LABEL, OUTSIDE_MESH, INSIDE_MESH, GJ, FIG_TITLE).  Not meant to be run on its own.
#
# The sheet of the manuscript (fig:tissue a-c, Supplementary Video 1): 100 x 100 cells, every cell joined to its
# four neighbours by an FML junction, a disk of radius 30 cells at the centre (50, 50); a junction belongs to the disk
# when both of its cells do.  Sealed sheet (no terminal patches: no-flux edges).  Each connection carries half an
# intercalated disc: both cleft currents of every junction enter the cell equations x 1/2 (--gap-junction-share 0.5,
# the disc share), so every interior cell owns the channels and the coupling of two discs, as in the 1-D cable.
# Stimulus: the left edge, 50 uA/uF for 2 ms; cycle lengths 250 ms x 4, 220 ms x 2, 206 ms x 4 (2264 ms).  GPU
# engine (numsim.py run3d_gpu with nz = 1), frames every 1 ms.
#
# Steps: 0 preflight, 1 simulation (tissue3d.npz, frames_v.npy), 2 beat table (beats.txt, beats.json), 3 the sheet
# archive in the format of run2d (tissue2d.npz), 4 the figures and the video of render2d (tissue2d.mp4,
# region_map.png, activation_map.png, activation_map_last_beat.png, peak_map.png, probe_traces.png, snapshots.png),
# 5 the manuscript panels (fig_sheet.pdf / .png), 6 frames_v.npy deleted (KEEP_FRAMES=0).
[[ -n "${CASE_LABEL:-}" ]] || { echo "ERROR: run_case.sh is sourced by 2D_example/<case>/run.sh" >&2; exit 2; }

winpath() {                                       # Git Bash: the D:/... spelling (bash and Windows programs
    if command -v cygpath > /dev/null 2>&1; then     # both accept it); elsewhere the path unchanged
        cygpath -m -- "$1"
    else
        printf '%s\n' "$1"
    fi
}
fail() {
    echo "ERROR: $*" >&2
    exit 2
}
CASE_DIR=$(winpath "$(cd -- "$(dirname -- "${BASH_SOURCE[1]}")" > /dev/null && pwd)")
NS=$(winpath "$(cd -- "$CASE_DIR/../.." > /dev/null && pwd)")
[[ -f "$NS/numsim.py" ]] || fail "$NS is not the Numerical_simulation folder; keep the example in Numerical_simulation/2D_example/<case>/."
[[ -n "${DEMO_MODELS:-}" ]] || DEMO_MODELS=$(winpath "$(cd -- "$NS/../models/gating_mem1ms" > /dev/null && pwd)")

# ---- settings ------------------------------------------------------------------------------------------------------
[[ "$SCHEME" == explicit || "$SCHEME" == implicit ]] || fail "SCHEME must be explicit or implicit (got '$SCHEME')."
[[ "$IMPLICIT_SOLVER" == picard || "$IMPLICIT_SOLVER" == anderson ]] \
    || fail "IMPLICIT_SOLVER must be picard or anderson (got '$IMPLICIT_SOLVER')."
[[ "$PRECISION" =~ ^(fp32|mixed|mixed-fast|fp64)$ ]] \
    || fail "PRECISION must be fp32, mixed, mixed-fast or fp64 (got '$PRECISION')."
[[ "$SEED" =~ ^[1-5]$ ]] || fail "SEED must be one of 1 2 3 4 5 (got '$SEED')."
[[ "$VIDEO" == true || "$VIDEO" == false ]] || fail "VIDEO must be true or false (got '$VIDEO')."
[[ "$OVERWRITE" == 0 || "$OVERWRITE" == 1 ]] || fail "OVERWRITE must be 0 or 1 (got '$OVERWRITE')."
[[ "$KEEP_FRAMES" == 0 || "$KEEP_FRAMES" == 1 ]] || fail "KEEP_FRAMES must be 0 or 1 (got '$KEEP_FRAMES')."
command -v "$PYTHON" > /dev/null 2>&1 || fail "PYTHON=$PYTHON: command not found."
command -v "$PYTHON_POST" > /dev/null 2>&1 || fail "PYTHON_POST=$PYTHON_POST: command not found."
if [[ "$SEED" == 1 ]]; then SEED_TAG=; else SEED_TAG=_seed$SEED; fi
STEM=VC_cablemix120_hj_nm50_nr5_dt0p02_FNN_hid80-80-80-80_scratch${SEED_TAG}_best_val.pth
OUTSIDE_CKPT="$DEMO_MODELS/FEM${OUTSIDE_MESH}_GJ${GJ}_$STEM"
INSIDE_CKPT="$DEMO_MODELS/FEM${INSIDE_MESH}_GJ${GJ}_$STEM"
for f in "$OUTSIDE_CKPT" "$INSIDE_CKPT"; do
    [[ -f "$f" ]] || fail "checkpoint $f not found; set DEMO_MODELS to the folder of the cablemix120_hj maps."
done
SCHEME_ARGS=(--scheme explicit)
[[ "$SCHEME" == implicit ]] && SCHEME_ARGS=(--scheme implicit --implicit-solver "$IMPLICIT_SOLVER" --first-layer-cache)
if [[ -n "${OUT_DIR:-}" ]]; then
    [[ "$OUT_DIR" == "~" || "$OUT_DIR" == "~/"* ]] && OUT_DIR="$HOME${OUT_DIR:1}"
    OUT_DIR=$(winpath "$(realpath -m -s -- "$OUT_DIR")")
else
    OUT_DIR=$CASE_DIR
fi
OUTPUTS=(tissue3d.npz frames_v.npy beats.txt beats.json run.log tissue2d.npz tissue2d.mp4 region_map.png
         activation_map.png activation_map_last_beat.png peak_map.png probe_traces.png snapshots.png fig_sheet.pdf
         fig_sheet.png)
for f in "${OUTPUTS[@]}"; do
    if [[ -e "$OUT_DIR/$f" && "$OVERWRITE" != 1 ]]; then
        fail "$OUT_DIR holds the outputs of an earlier run ($f); set OVERWRITE=1 to replace them."
    fi
done
mkdir -p "$OUT_DIR"
for f in "${OUTPUTS[@]}"; do
    rm -f -- "${OUT_DIR:?}/$f"
done
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu      # JAX only builds the constants and the initial state
LOG="$OUT_DIR/run.log"
{
echo "============================================================"
echo "  FML numerical simulation, 2-D example: $CASE_LABEL"
echo "  maps              : $OUTSIDE_CKPT (outside the disk)"
echo "                      $INSIDE_CKPT (disk)"
echo "  numerics          : $SCHEME$([[ "$SCHEME" == implicit ]] && echo " ($IMPLICIT_SOLVER solve)"), precision $PRECISION, map seed $SEED"
echo "  output folder     : $OUT_DIR"
echo "  python            : $(command -v "$PYTHON")"
echo "  started           : $(date)"
echo "============================================================"
} | tee "$LOG"

# ---- 0. preflight: the GPU engine must be able to run here ---------------------------------------------------------
"$PYTHON" "$NS/numsim.py" --threads 1 run3d_gpu --preflight 2>&1 | tee -a "$LOG"
(( PIPESTATUS[0] == 0 )) || fail "the GPU engine cannot run here (it needs an NVIDIA GPU and PyTorch built for CUDA)."

# ---- 1. simulation ---------------------------------------------------------------------------------------------------
"$PYTHON" "$NS/numsim.py" --threads 1 run3d_gpu --nx 100 --ny 100 --nz 1 --semi-axes 30 30 100 --center 50 50 0.5 \
    --boundary-faces none --outside "$OUTSIDE_MESH" "$GJ" --inside "$INSIDE_MESH" "$GJ" --seed "$SEED" \
    --outside-checkpoint "$OUTSIDE_CKPT" --inside-checkpoint "$INSIDE_CKPT" \
    --boundary-area-um2 33.17621756690813 --gap-junction-share 0.5 \
    --stimulus left-face --stim-amp 50 --stim-duration-ms 2 --stop-pacing-after-beat 0 \
    --dv-envelope-mv 0 --dv-envelope-after-ms -1 --frame-every-ms 1 --precision "$PRECISION" "${SCHEME_ARGS[@]}" \
    --bcl-schedule 250:4 220:2 206:4 --output-dir "$OUT_DIR" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
if (( rc != 0 && rc != 4 )); then
    echo "2-D example: the simulation ended with exit status $rc" | tee -a "$LOG" >&2
    exit "$rc"
fi

# ---- 2.-5. beat table, sheet archive, render2d figures and video, manuscript panels -------------------------------
{
"$PYTHON_POST" "$NS/numsim.py" --threads 1 paper_tissue beats "$OUT_DIR"
"$PYTHON_POST" "$NS/numsim.py" --threads 1 paper_tissue sheet-archive "$OUT_DIR" "$OUT_DIR"
if [[ "$VIDEO" == true ]]; then
    "$PYTHON_POST" "$NS/numsim.py" --threads 1 render2d "$OUT_DIR"
else
    "$PYTHON_POST" "$NS/numsim.py" --threads 1 render2d "$OUT_DIR" --no-video
fi
"$PYTHON_POST" "$NS/numsim.py" --threads 1 paper_tissue sheet-figure "$OUT_DIR/tissue2d.npz" "$OUT_DIR/fig_sheet" \
    --title "$FIG_TITLE" --formats pdf png
} 2>&1 | tee -a "$LOG"
post=${PIPESTATUS[0]}
if [[ "$KEEP_FRAMES" == 0 && -f "$OUT_DIR/tissue2d.npz" ]]; then
    rm -f -- "$OUT_DIR/frames_v.npy"                    # the frames live on in tissue2d.npz (float16, 1 ms)
fi
{
echo "============================================================"
echo "2-D example ($CASE_LABEL) finished at $(date): simulation exit status $rc, post-processing $post"
echo "outputs in $OUT_DIR"
echo "============================================================"
} | tee -a "$LOG"
exit "$rc"
