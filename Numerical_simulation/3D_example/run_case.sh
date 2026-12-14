#!/bin/bash
# run_case.sh - the shared part of the three 3-D examples; sourced by <case>/run.sh, which sets the SETTINGS and the
# case (CASE_LABEL, OUTSIDE_MESH, INSIDE_MESH, GJ, FIG_TITLE, FIG_LETTERS, PROBE_NAMES).  Not meant to be run alone.
#
# The block of the manuscript (fig:tissue d-f, Supplementary Video 2, Supplementary fig:controls3d): 100 x 100 x 40
# cells, every cell joined to its six neighbours by an FML junction, an ellipsoid with semi-axes 30, 30 and 17 cells
# at the centre (50, 50, 20); a junction belongs to the ellipsoid when both of its cells do.  Sealed block (no
# terminal patches: no-flux faces).  Share of a disc per junction by direction (--share-axes 0.5 0.25): x junctions
# carry half a disc, y and z junctions a quarter (the four lateral neighbours share the second disc), the same at the
# faces; with --gap-junction-share equal to the disc share 1/3 no separate gap-junction current is added.  Stimulus:
# the whole x = 0 face, 50 uA/uF for 2 ms; cycle lengths 350, 300, 270, 250, 230, 210 ms, then 205 ms x 4 (10
# stimuli, 2430 ms).  GPU engine (numsim.py run3d_gpu), frames every 1 ms.
#
# Steps: 0 preflight, 1 simulation (tissue3d.npz, frames_v.npy, 1.9 GB), 2 beat table (beats.txt, beats.json),
# 3 the cut-away renders of the manuscript (renders/) and its panels (fig_block.pdf / .png), 4 the PyVista stills
# (render3d_pyvista_stills.png, probe_traces_3d.png) and the video over beats 7-10 (tissue3d_3d_pyvista_probes.mp4),
# 5 frames_v.npy kept next to tissue3d.npz (KEEP_FRAMES=1, the default): render3d can then redo the stills
#   and the video at other times without re-running the simulation; KEEP_FRAMES=0 deletes it instead.
[[ -n "${CASE_LABEL:-}" ]] || { echo "ERROR: run_case.sh is sourced by 3D_example/<case>/run.sh" >&2; exit 2; }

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
[[ -f "$NS/numsim.py" ]] || fail "$NS is not the Numerical_simulation folder; keep the example in Numerical_simulation/3D_example/<case>/."
[[ -n "${DEMO_MODELS:-}" ]] || DEMO_MODELS=$(winpath "$(cd -- "$NS/../models/gating_mem1ms" > /dev/null && pwd)")
VIDEO_FROM_MS=1610                        # the video: beats 7-10 (the four 205-ms beats) ...
VIDEO_TO_MS=2430                          # ... to the end of the run
STILLS_MS=(1710 1915 2120 2170 2325)      # PyVista stills: 100 ms after the stimuli of beats 7-10, and beat 9 + 150 ms
VIDEO_PROBES=(10 50 20  30 50 20  50 50 20  70 50 20  50 10 20  50 50 38)

# ---- settings ------------------------------------------------------------------------------------------------------
[[ "$SCHEME" == explicit || "$SCHEME" == implicit ]] || fail "SCHEME must be explicit or implicit (got '$SCHEME')."
[[ "$IMPLICIT_SOLVER" == picard || "$IMPLICIT_SOLVER" == anderson ]] \
    || fail "IMPLICIT_SOLVER must be picard or anderson (got '$IMPLICIT_SOLVER')."
[[ "$PRECISION" =~ ^(mixed|mixed-fast|fp32|fp64)$ ]] \
    || fail "PRECISION must be mixed, mixed-fast, fp32 or fp64 (got '$PRECISION')."
[[ "$SEED" =~ ^[1-5]$ ]] || fail "SEED must be one of 1 2 3 4 5 (got '$SEED')."
[[ "$RENDER" == auto || "$RENDER" == true || "$RENDER" == false ]] || fail "RENDER must be auto, true or false (got '$RENDER')."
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
OUTPUTS=(tissue3d.npz frames_v.npy beats.txt beats.json run.log fig_block.pdf fig_block.png
         render3d_pyvista_stills.png probe_traces_3d.png tissue3d_3d_pyvista_probes.mp4)
for f in "${OUTPUTS[@]}" renders; do
    if [[ -e "$OUT_DIR/$f" && "$OVERWRITE" != 1 ]]; then
        fail "$OUT_DIR holds the outputs of an earlier run ($f); set OVERWRITE=1 to replace them."
    fi
done
mkdir -p "$OUT_DIR"
for f in "${OUTPUTS[@]}"; do
    rm -f -- "${OUT_DIR:?}/$f"
done
rm -rf -- "${OUT_DIR:?}/renders"
PIN=()
[[ -n "${THREADS:-}" ]] && PIN=(--threads "$THREADS")
[[ -z "${THREADS:-}" || "$THREADS" =~ ^[1-9][0-9]*$ ]] || fail "THREADS must be a positive integer (got '$THREADS')."
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu      # JAX only builds the constants and the initial state
ulimit -c 0                          # a crashed process would write a core file of about 800 MB
LOG="$OUT_DIR/run.log"
{
echo "============================================================"
echo "  FML numerical simulation, 3-D example: $CASE_LABEL"
echo "  maps              : $OUTSIDE_CKPT (outside the ellipsoid)"
echo "                      $INSIDE_CKPT (ellipsoid)"
echo "  numerics          : $SCHEME$([[ "$SCHEME" == implicit ]] && echo " ($IMPLICIT_SOLVER solve)"), precision $PRECISION, map seed $SEED"
echo "  output folder     : $OUT_DIR"
echo "  python            : $(command -v "$PYTHON"); renderings: RENDER=$RENDER"
echo "  started           : $(date)"
echo "============================================================"
} | tee "$LOG"

# ---- 0. preflight: the GPU engine must be able to run here ---------------------------------------------------------
"$PYTHON" "$NS/numsim.py" --threads 1 run3d_gpu --preflight 2>&1 | tee -a "$LOG"
(( PIPESTATUS[0] == 0 )) || fail "the GPU engine cannot run here (it needs an NVIDIA GPU and PyTorch built for CUDA)."

# ---- 1. simulation ---------------------------------------------------------------------------------------------------
"$PYTHON" "$NS/numsim.py" "${PIN[@]}" run3d_gpu --nx 100 --ny 100 --nz 40 --semi-axes 30 30 17 --center 50 50 20 \
    --outside "$OUTSIDE_MESH" "$GJ" --inside "$INSIDE_MESH" "$GJ" \
    --outside-checkpoint "$OUTSIDE_CKPT" --inside-checkpoint "$INSIDE_CKPT" --seed "$SEED" \
    --boundary-area-um2 33.17621756690813 --gap-junction-share 0.3333333333 \
    --stimulus left-face --stim-amp 50 --stim-duration-ms 2 --stop-pacing-after-beat 0 \
    --dv-envelope-mv 0 --dv-envelope-after-ms -1 --frame-every-ms 1 --precision "$PRECISION" "${SCHEME_ARGS[@]}" \
    --boundary-faces none --share-axes 0.5 0.25 --bcl-schedule 350:1 300:1 270:1 250:1 230:1 210:1 205:4 \
    --output-dir "$OUT_DIR" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
if (( rc != 0 && rc != 4 )); then
    echo "3-D example: the simulation ended with exit status $rc" | tee -a "$LOG" >&2
    exit "$rc"
fi

# ---- 2. beat table -----------------------------------------------------------------------------------------------
"$PYTHON_POST" "$NS/numsim.py" --threads 1 paper_tissue beats "$OUT_DIR" 2>&1 | tee -a "$LOG"
post=${PIPESTATUS[0]}

# ---- 3.-4. renderings: the manuscript cut-aways and panels, the PyVista stills and the video ------------------------
do_render=0
if [[ "$RENDER" == true ]]; then
    do_render=1
elif [[ "$RENDER" == auto ]] && "$PYTHON_POST" "$NS/numsim.py" --threads 1 render3d --probe-offscreen > /dev/null 2>&1; then
    do_render=1
fi
if (( do_render )); then
    {
    "$PYTHON_POST" "$NS/numsim.py" --threads 1 paper_tissue renders "$OUT_DIR" "$OUT_DIR/renders" \
        && "$PYTHON_POST" "$NS/numsim.py" --threads 1 paper_tissue block-figure "$OUT_DIR/tissue3d.npz" \
               "$OUT_DIR/renders" "$OUT_DIR/fig_block" --title "$FIG_TITLE" --letters "$FIG_LETTERS" --formats pdf png
    } 2>&1 | tee -a "$LOG"
    (( PIPESTATUS[0] == 0 )) || post=1
    {
    "$PYTHON_POST" "$NS/numsim.py" "${PIN[@]}" render3d "$OUT_DIR" --still "${STILLS_MS[@]}" --no-video --soft-fail \
        && "$PYTHON_POST" "$NS/numsim.py" "${PIN[@]}" render3d "$OUT_DIR" --probes "${VIDEO_PROBES[@]}" \
               --probe-names "${PROBE_NAMES[@]}" --from-ms "$VIDEO_FROM_MS" --to-ms "$VIDEO_TO_MS" --soft-fail
    } 2>&1 | tee -a "$LOG"
    (( PIPESTATUS[0] == 0 )) || post=1
else
    echo "renderings skipped (RENDER=$RENDER): the manuscript panels and the video need PyVista" | tee -a "$LOG"
fi
if [[ "$KEEP_FRAMES" == 0 && "$post" == 0 && "$do_render" == 1 ]]; then
    rm -f -- "$OUT_DIR/frames_v.npy"                    # 1.9 GB; only on KEEP_FRAMES=0, and only once the
                                                        # renderings are done, so nothing is lost silently
fi
{
echo "============================================================"
echo "3-D example ($CASE_LABEL) finished at $(date): simulation exit status $rc, post-processing $post"
echo "outputs in $OUT_DIR"
echo "============================================================"
} | tee -a "$LOG"
exit "$rc"
