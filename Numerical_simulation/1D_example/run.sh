#!/bin/bash
# run.sh - 1-D example: one cable of ORd11 cells joined by FML junction maps, paced at cell 0 (numsim.py cable1d).
#
#   The cable, the pacing and the maps are set in the SETTINGS block below or on the command line.  Defaults: 50
#   cells, 5 beats at BCL 400 ms, 50 uA/uF for 2 ms at cell 0; the gating maps of mesh 1 (dp/dip 10/10 nm, Reduced
#   GJ, 1 ms memory) at every junction, the per-step mean of seeds 1-5; implicit coupling scheme.
#
# Usage (from any folder; Linux, or Git Bash on Windows):
#   bash Numerical_simulation/1D_example/run.sh                                      # the SETTINGS below
#   N_CELLS=100 BCL=300 NBEATS=8 OUT_DIR=/tmp/cable bash Numerical_simulation/1D_example/run.sh
#   N_CELLS=100 MESH=31 GJ=strong SEEDS=1 CELLS="0 20 50 80" OUT_DIR=/tmp/cable2 \
#       bash Numerical_simulation/1D_example/run.sh
#   OVERWRITE=1 bash Numerical_simulation/1D_example/run.sh                          # replace an earlier run's outputs
# An output folder that holds the outputs of an earlier run is refused unless OVERWRITE=1.
#
# Outputs (this folder, or OUT_DIR; nothing else is written and nothing is compared with a reference):
#   cable1d.npz                 the voltage of every cell and, for the trace cells, the ionic current with its
#                               15 ORd11 currents, the cleft currents of both discs and (end cells) the current
#                               into the terminal patch, after every 0.02 ms step; activation times, capture and
#                               CV per beat; every setting and the maps' SHA-256
#   voltage_traces.png          the voltage of the trace cells           (whole run | upstroke of beat 1)
#   ionic_current_traces.png    their ionic current, without the stimulus (whole run | upstroke of beat 1)
#   cleft_current_traces.png    their cleft currents (left disc, right disc, terminal patch at an end, sum)
#
# Expected result (default SETTINGS): status ok, capture pattern 11111 (every beat propagates along the cable), CV
#   between cells 10 and 40 about 18.5 cm/s in every beat.
set -euo pipefail
for v in N_CELLS BCL NBEATS STIM_AMP STIM_DURATION_MS MESH GJ INPUTS MEMORY_MS SEEDS SCHEME CELLS SAVE_EVERY_MS \
         MODELS OUT_DIR OVERWRITE PYTHON; do
    [[ -n "${!v:-}" && -n "${!v//[[:space:]]/}" ]] || unset -v "$v"            # a blank value counts as unset
done

# ==== SETTINGS: edit a default here, or set it on the command line (N_CELLS=100 BCL=300 bash ...) ===================
# the cable and the pacing
N_CELLS=${N_CELLS:-50}         # cells in the cable (at least 2; 100 um each)
BCL=${BCL:-400}                # pacing cycle length, ms (at least 50; BCL x NBEATS a whole number of ms)
NBEATS=${NBEATS:-5}            # paced beats
STIM_AMP=${STIM_AMP:-50}       # stimulus at cell 0, uA/uF
STIM_DURATION_MS=${STIM_DURATION_MS:-2}   # stimulus duration, ms
# the maps (models/: 6 meshes x 2 gap-junction classes x 5 seeds)
MESH=${MESH:-1}                # mesh of the maps: 1 10 16 31 37 46 = dp/dip 10/10 70/10 30/30 50/50 10/70 70/70 nm
GJ=${GJ:-weak}                 # gap-junction coupling: strong | weak (= Reduced GJ)
INPUTS=${INPUTS:-hj}           # inputs of the maps: hj = V + h*j (gating maps) | nohj = V only (FEM1 maps only)
MEMORY_MS=${MEMORY_MS:-1}      # memory of the maps: 1 | 0.5 | 0.24 ms (0.5, 0.24: FEM1 maps only)
SEEDS=${SEEDS:-"1 2 3 4 5"}    # maps per junction, their per-step mean is used; one seed (e.g. 1) = one map
SCHEME=${SCHEME:-implicit}     # coupling: implicit (macro-endpoint solve; the published runs) | explicit (one
                               # predictor-corrector pass per step); see the README
# the output
CELLS=${CELLS:-}               # trace cells of the figures and current records, 0-based, at most 12
                               # (blank: 0, n/5, n/2, 4n/5)
SAVE_EVERY_MS=${SAVE_EVERY_MS:-0.02}   # sampling of cable1d.npz, a multiple of 0.02 ms (0.02 = every step)
MODELS=${MODELS:-shipped}      # shipped = the package's models/ (read only) | work = $FML_MODEL_DIR (maps you trained)
OUT_DIR=${OUT_DIR:-}           # output folder (blank: this folder)
OVERWRITE=${OVERWRITE:-0}      # 1 = replace the outputs of an earlier run in OUT_DIR (0: refused)
PYTHON=${PYTHON:-python}       # Python interpreter
# ====================================================================================================================

# Numerics (those of the published 1-D runs, numsim.py run1d): h = 0.005 ms, H = 0.02 ms, implicit tolerance
#   1e-3 mV, fixed orientation, terminal patches of the maps' mesh at both ends, the fast JAX engine in float64 on
#   one CPU core.  Cost: about 2.5 min for 5 beats of 50 cells at BCL 400 on one core (0.02 ms steps), plus the
#   figures.  Currents are outward positive: C dV/dt = -(I_ion + I_cleft + I_stim) for every cell (I_cleft: both
#   discs, or one disc and the terminal patch at an end; I_stim: cell 0).
# Exit status: 0 ok, 1 failed, 2 configuration error, 3 manifest mismatch, 4 the run diverged (data up to it kept).

# ---- the Numerical_simulation folder: the parent of this script's folder -------------------------------------------
winpath() {                                       # Git Bash: the D:/... spelling (bash and Windows programs
    if command -v cygpath > /dev/null 2>&1; then     # both accept it, with or without MSYS path conversion);
        cygpath -m -- "$1"                           # elsewhere the path unchanged
    else
        printf '%s\n' "$1"
    fi
}
HERE=$(winpath "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" > /dev/null && pwd)")
NS=$(winpath "$(cd -- "$HERE/.." > /dev/null && pwd)")
if [[ ! -f "$NS/numsim.py" || ! -f "$NS/fml_tissue/cable1d.py" ]]; then
    echo "ERROR: $NS is not the Numerical_simulation folder (numsim.py + fml_tissue/); keep this script in" >&2
    echo "       Numerical_simulation/1D_example/." >&2
    exit 2
fi

# ---- check the settings (exit status 2 before anything starts) ---------------------------------------------------
fail() {
    echo "ERROR: $*" >&2
    exit 2
}
is_int() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }                          # an integer >= 1
is_number() { [[ "$1" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]]; }    # a number >= 0 (digits, at most one point)
is_positive() { is_number "$1" && [[ "$1" =~ [1-9] ]]; }           # a number > 0
for var in N_CELLS BCL NBEATS STIM_AMP STIM_DURATION_MS MESH GJ INPUTS MEMORY_MS SCHEME SAVE_EVERY_MS MODELS \
           OVERWRITE; do
    read -r "${var?}" <<< "${!var}"                                # leading/trailing blanks dropped
done
if ! is_int "$N_CELLS" || (( N_CELLS < 2 )); then
    fail "N_CELLS must be an integer of at least 2 (got '$N_CELLS')."
fi
is_positive "$BCL" || fail "BCL must be a positive number of ms (got '$BCL')."
is_int "$NBEATS" || fail "NBEATS must be a positive integer (got '$NBEATS')."
is_number "$STIM_AMP" || fail "STIM_AMP must be a number of uA/uF (got '$STIM_AMP')."
is_positive "$STIM_DURATION_MS" || fail "STIM_DURATION_MS must be a positive number of ms (got '$STIM_DURATION_MS')."
case "$MESH" in 1|10|16|31|37|46) ;; *) fail "MESH must be one of 1 10 16 31 37 46 (got '$MESH')." ;; esac
[[ "$GJ" == strong || "$GJ" == weak ]] || fail "GJ must be strong or weak (got '$GJ')."
[[ "$INPUTS" == hj || "$INPUTS" == nohj ]] || fail "INPUTS must be hj (V + h*j) or nohj (V only) (got '$INPUTS')."
case "$MEMORY_MS" in
    1) MEMLEN=50 ;;
    0.5) MEMLEN=25 ;;
    0.24) MEMLEN=12 ;;
    *) fail "MEMORY_MS must be 1, 0.5 or 0.24 (got '$MEMORY_MS')." ;;
esac
read -r -a SEED_LIST <<< "${SEEDS//,/ }"
(( ${#SEED_LIST[@]} )) || fail "SEEDS must list seeds >= 1, e.g. '1 2 3 4 5' or 1."
for s in "${SEED_LIST[@]}"; do
    is_int "$s" || fail "SEEDS must list seeds >= 1, e.g. '1 2 3 4 5' or 1 (got '$SEEDS')."
done
SEEDS_ARG=$(IFS=,; printf '%s' "${SEED_LIST[*]}")
[[ "$SCHEME" == implicit || "$SCHEME" == explicit ]] || fail "SCHEME must be implicit or explicit (got '$SCHEME')."
read -r -a CELL_LIST <<< "${CELLS:-}"
for c in ${CELL_LIST[@]+"${CELL_LIST[@]}"}; do
    [[ "$c" =~ ^[0-9]+$ ]] && (( 10#$c < N_CELLS )) || fail "CELLS must list cells 0 to $((N_CELLS - 1)) (got '$CELLS')."
done
(( ${#CELL_LIST[@]} <= 12 )) || fail "CELLS lists at most 12 trace cells (the rows of the figures), got ${#CELL_LIST[@]}."
is_positive "$SAVE_EVERY_MS" || fail "SAVE_EVERY_MS must be a positive multiple of 0.02 ms (got '$SAVE_EVERY_MS')."
[[ "$MODELS" == shipped || "$MODELS" == work ]] || fail "MODELS must be shipped or work (got '$MODELS')."
[[ "$OVERWRITE" == 0 || "$OVERWRITE" == 1 ]] || fail "OVERWRITE must be 0 or 1 (got '$OVERWRITE')."
command -v "$PYTHON" > /dev/null 2>&1 || fail "PYTHON=$PYTHON: command not found (the Python of requirements.txt)."
if [[ -n "${OUT_DIR:-}" ]]; then                   # absolute, a leading ~ expanded
    [[ "$OUT_DIR" == "~" || "$OUT_DIR" == "~/"* ]] && OUT_DIR="$HOME${OUT_DIR:1}"
    OUT_DIR=$(winpath "$(realpath -m -s -- "$OUT_DIR")")
else
    OUT_DIR=$HERE
fi
[[ ! -e "$OUT_DIR" || -d "$OUT_DIR" ]] || fail "OUT_DIR=$OUT_DIR exists and is not a folder."
for f in cable1d.npz voltage_traces.png ionic_current_traces.png cleft_current_traces.png; do
    if [[ -e "$OUT_DIR/$f" && "$OVERWRITE" != 1 ]]; then
        fail "$OUT_DIR holds the outputs of an earlier run ($f); set OVERWRITE=1 to replace them, or choose another OUT_DIR."
    fi
done

# ---- the command ------------------------------------------------------------------------------------------------
ARGS=(--threads 1 cable1d --n-cells "$N_CELLS" --bcl "$BCL" --nbeats "$NBEATS" --stim-amp "$STIM_AMP"
      --stim-duration-ms "$STIM_DURATION_MS" --mesh "$MESH" --gj "$GJ" --inputs "$INPUTS" --memlen "$MEMLEN"
      --seeds "$SEEDS_ARG" --models "$MODELS" --scheme "$SCHEME" --save-every-ms "$SAVE_EVERY_MS"
      --out "$OUT_DIR")
if (( ${#CELL_LIST[@]} )); then
    ARGS+=(--cells)
    for c in "${CELL_LIST[@]}"; do ARGS+=("$((10#$c))"); done
fi
if [[ "$OVERWRITE" == 1 ]]; then
    ARGS+=(--overwrite)
fi

# ---- one thread, no bytecode, no core dumps (the published 1-D runs ran single-threaded) ------------------------
export OMP_NUM_THREADS=1
export XLA_FLAGS='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
export JAX_PLATFORMS=cpu
export PYTHONDONTWRITEBYTECODE=1
ulimit -c 0                          # a crashed XLA process would write a core file of about 800 MB

echo "============================================================"
echo "  FML numerical simulation, 1-D cable"
echo "  python            : $(command -v "$PYTHON")"
echo "  output folder     : $OUT_DIR"
echo "  started           : $(date)"
echo "============================================================"
rc=0
"$PYTHON" "$NS/numsim.py" "${ARGS[@]}" || rc=$?
echo "============================================================"
echo "1-D example finished at $(date): exit status $rc; outputs in $OUT_DIR"
echo "============================================================"
exit "$rc"
