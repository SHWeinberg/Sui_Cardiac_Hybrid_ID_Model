#!/bin/bash
# run_evaluation.sh -- evaluation of the trained FML junction maps (stage 4 of 4).
#
# Teacher-forced (TF) test: for every selected key (mesh x GJ coupling) the K-seed ensemble and its single seeds
# are rolled out over the test NPZ with the true Ctrl (ensemble_tf_eval.py, one core per key, keys in parallel).
# A done-test follows: --status --require-final exits 0 only if every selected key is done, fresh (its member
# checkpoints are unchanged) and final (its members have finished training).
# Exit status: 2 for a configuration error; otherwise that of the evaluation when it is not 0, else that of the
# done-test.
#
# Usage (FML_WORK_DIR lies outside the package; the maps are read from $FML_MODEL_DIR, the test NPZ from
# $FML_DATA_DIR, both below $FML_WORK_DIR unless set):
#   FML_WORK_DIR=<dir> bash FML/03_evaluation/run_evaluation.sh                          # all 12 keys
#   FML_WORK_DIR=<dir> MESHES="10" GJS="strong" bash FML/03_evaluation/run_evaluation.sh
#   Ablations of the FEM1 maps (each data set and memory length gets its own output folder):
#     FML_WORK_DIR=<dir> MESHES=1 MEMLEN=0 bash FML/03_evaluation/run_evaluation.sh                    # no memory
#     FML_WORK_DIR=<dir> MESHES=1 DATASET=cablemix120 MEMLEN=50 bash FML/03_evaluation/run_evaluation.sh  # V only
#   Another ensemble: SEEDS="1 2 3" (its files get their own stem, ens_FEM<m>_<gj>_seeds1-2-3).
#   The published maps shipped in the package's models/ folder (read only; the test NPZ still come from
#   $FML_DATA_DIR; output below $FML_EVAL_DIR/tf_shipped/, apart from the results of retrained maps):
#     FML_WORK_DIR=<dir> MODELS=shipped bash FML/03_evaluation/run_evaluation.sh
#   Existing maps and data are read in place with FML_MODEL_DIR=<dir> FML_DATA_DIR=<dir> (the evaluation only
#   reads them; its output goes to OUT_DIR or below FML_EVAL_DIR).
# Slurm (about 70 s per key on one core; create the -o folder first, Slurm does not):
#   mkdir -p "$FML_WORK_DIR/logs"
#   sbatch -c 12 --mem=24G -t 00:30:00 -o "$FML_WORK_DIR/logs/eval_%j.out" \
#          --wrap "bash $PWD/FML/03_evaluation/run_evaluation.sh"
#
# Variables (FML_WORK_DIR is required, unless FML_DATA_DIR, FML_MODEL_DIR, FML_LOG_DIR and FML_EVAL_DIR are all set;
# FML_MODEL_DIR is not needed with MODELS=shipped):
#   MODELS      work: the maps in $FML_MODEL_DIR (stage 3) | shipped: the published maps in <package>/models,
#               read only (the folder of DATASET and MEMLEN, see models/README.md)       (default work)
#   MESHES      meshes to evaluate                        (default "1 10 16 31 37 46")
#   GJS         GJ couplings                              (default "strong weak")
#   DATASET     cablemix120_hj | cablemix120 (V only)     (default cablemix120_hj)
#   MEMLEN      memory length of the maps                 (default 50)
#   SEEDS       ensemble members by the seed of the map names (the torch seed for maps of stage 3; the shipped
#               maps are seeds 1-5)                       (default "1 2 3 4 5"; blanks and/or commas)
#   JOBS        keys evaluated in parallel, one core each (default: min(available cores, number of keys))
#   OUT_DIR     output folder, outside the package        (default chosen by ensemble_tf_eval.py,
#                                                          <FML_EVAL_DIR>/tf/<DATASET>_nm<MEMLEN>; tf_shipped/
#                                                          instead of tf/ with MODELS=shipped)
#   EXTRA_ARGS  more options of ensemble_tf_eval.py, e.g. "--overwrite --no-plot"
#   PYTHON      Python interpreter                        (default python)
#   FML_ROOT    the package's FML folder (or the package root); needed only when the script cannot locate itself
#   TMPDIR      base of the default NUMBA_CACHE_DIR; must lie outside the package (default /tmp)
# FML_WORK_DIR, FML_*_DIR, OUT_DIR and MODELS: a blank value counts as unset; for the folders a literal leading ~
# is expanded, as config.py does.
# Outputs (in the output folder): ens_FEM<m>_<gj>.{json,csv,png}, arrays/ens_FEM<m>_<gj>_arrays.npz,
#   summary_tf.{csv,md,png} and logs/ (one log per key when JOBS > 1).  A rerun skips the keys that are done.
# One thread per key and the batched rollout reproduce the published TF numbers bit for bit from the maps that made
# them (torch 2.8.0 on the same CPU type); this script therefore always passes --threads 1.  For FEM16 strong and
# FEM31 strong the published TF numbers came from another set of five maps, which is not shipped in full, so
# MODELS=shipped gives other numbers for these two keys (models/README.md, section Seeds).
set -euo pipefail

PYTHON=${PYTHON:-python}

# ---- the FML folder: the first candidate that holds config.py and 03_evaluation/ensemble_tf_eval.py ------------
FML_DIR=""
for cand in "$(dirname -- "${BASH_SOURCE[0]}")/.." \
            "${FML_ROOT:-}" "${FML_ROOT:+${FML_ROOT}/FML}" \
            "${SLURM_SUBMIT_DIR:-}" "${SLURM_SUBMIT_DIR:+${SLURM_SUBMIT_DIR}/FML}" \
            "${SLURM_SUBMIT_DIR:+${SLURM_SUBMIT_DIR}/..}"; do
    if [[ -n "$cand" && -f "$cand/config.py" && -f "$cand/03_evaluation/ensemble_tf_eval.py" ]]; then
        FML_DIR=$(realpath -m -s -- "$cand")
        break
    fi
done
if [[ -z "$FML_DIR" ]]; then
    echo "ERROR: cannot locate the package's FML folder (config.py + 03_evaluation/ensemble_tf_eval.py)." >&2
    echo "       Start the script from its place in the package, e.g." >&2
    echo "         sbatch ... --wrap \"bash <package>/FML/03_evaluation/run_evaluation.sh\"," >&2
    echo "       or set FML_ROOT=<package>/FML (or the package root)." >&2
    exit 2
fi
TF_SCRIPT="$FML_DIR/03_evaluation/ensemble_tf_eval.py"

# ---- TMPDIR (base of the default NUMBA_CACHE_DIR) must lie outside the package ---------------------------------
PKG_DIR=$(realpath -e -- "$FML_DIR/..")
[[ -n "${TMPDIR:-}" && -n "${TMPDIR//[[:space:]]/}" ]] || unset -v TMPDIR   # a blank TMPDIR counts as unset
TMP_BASE=$(realpath -m -- "${TMPDIR:-/tmp}")
if [[ "$TMP_BASE" == "$PKG_DIR" || "$TMP_BASE" == "$PKG_DIR"/* ]]; then
    echo "ERROR: TMPDIR=$TMP_BASE lies inside the code package $PKG_DIR; choose a folder outside it." >&2
    exit 2
fi

# ---- every path variable that is set: absolute (symlinks kept) and exported ------------------------------------
# No cd anywhere, so a relative path means the same folder to this script and to Python.  config.py and
# ensemble_tf_eval.py refuse output folders inside the package.  A blank value counts as unset (as in config.py),
# and a literal leading ~ (a quoted assignment) is expanded as config.py does.
for var in FML_WORK_DIR FML_DATA_DIR FML_MODEL_DIR FML_LOG_DIR FML_EVAL_DIR CABLE_ROOT VC_ROOT OUT_DIR; do
    val="${!var:-}"
    if [[ -z "${val//[[:space:]]/}" ]]; then
        unset -v "$var"
        continue
    fi
    # shellcheck disable=SC2088
    [[ "$val" == "~" || "$val" == "~/"* ]] && val="$HOME${val:1}"
    printf -v "$var" '%s' "$(realpath -m -s -- "$val")"
    export "${var?}"
done

# ---- no caches inside the package; CPU only --------------------------------------------------------------------
export PYTHONDONTWRITEBYTECODE=1
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-${TMPDIR:-/tmp}/fml_numba_${USER:-$(id -un)}}"
export CUDA_VISIBLE_DEVICES=""

# ---- selection --------------------------------------------------------------------------------------------------
MESHES=${MESHES:-"1 10 16 31 37 46"}
GJS=${GJS:-"strong weak"}
DATASET=${DATASET:-cablemix120_hj}
MEMLEN=${MEMLEN:-50}
SEEDS=${SEEDS:-"1 2 3 4 5"}                 # blanks and/or commas: ensemble_tf_eval.py --seeds takes both
read -r -a MESH_LIST <<< "$MESHES"
read -r -a GJ_LIST <<< "$GJS"
read -r -a EXTRA <<< "${EXTRA_ARGS:-}"
N_KEYS=$(( ${#MESH_LIST[@]} * ${#GJ_LIST[@]} ))
if (( N_KEYS < 1 )); then
    echo "ERROR: MESHES and GJS must each name at least one value (MESHES='$MESHES', GJS='$GJS')." >&2
    exit 2
fi
if [[ -z "${JOBS:-}" ]]; then
    # nproc follows the CPU affinity (Slurm -c); OMP_* would cap it, so they are dropped for this query
    NCPU=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
    JOBS=$(( NCPU < N_KEYS ? NCPU : N_KEYS ))
fi
SELECTION=(--mesh "${MESH_LIST[@]}" --gj "${GJ_LIST[@]}" --dataset "$DATASET" --memlen "$MEMLEN" --seeds "$SEEDS")
# The maps: work = $FML_MODEL_DIR (stage 3), shipped = the package's read-only models/ folder (config.py picks
# the folder of DATASET and MEMLEN and refuses one that is not shipped).  Both calls below get the same choice.
read -r MODELS <<< "${MODELS:-}"           # leading/trailing blanks dropped; blank = unset
MODELS=${MODELS:-work}
case "$MODELS" in
    work)
        MODELS_TEXT="work, ${FML_MODEL_DIR:-<FML_WORK_DIR>/model} (FML_MODEL_DIR)"
        TF_SUB=tf ;;
    shipped)
        SELECTION+=(--shipped-models)
        MODELS_TEXT="shipped ($PKG_DIR/models, read only)"
        TF_SUB=tf_shipped ;;
    *)
        echo "ERROR: MODELS must be work or shipped (got '$MODELS')." >&2
        exit 2 ;;
esac
if [[ -n "${OUT_DIR:-}" ]]; then
    SELECTION+=(--out-dir "$OUT_DIR")
fi

echo "============================================================"
echo "  FML teacher-forced evaluation"
echo "  FML folder        : $FML_DIR"
echo "  python            : $(command -v "$PYTHON" || echo "$PYTHON (not found)")"
echo "  FML_WORK_DIR      : ${FML_WORK_DIR:-<unset>}"
echo "  FML_DATA_DIR      : ${FML_DATA_DIR:-<FML_WORK_DIR>/data}"
echo "  models (MODELS)   : $MODELS_TEXT"
echo "  FML_LOG_DIR       : ${FML_LOG_DIR:-<FML_WORK_DIR>/logs}"
echo "  FML_EVAL_DIR      : ${FML_EVAL_DIR:-<FML_WORK_DIR>/eval}"
echo "  output folder     : ${OUT_DIR:-<FML_EVAL_DIR>/$TF_SUB/${DATASET}_nm${MEMLEN} (default; printed below)}"
echo "  meshes / GJ       : ${MESH_LIST[*]} / ${GJ_LIST[*]}"
echo "  dataset / memlen  : $DATASET / $MEMLEN"
echo "  seeds             : $SEEDS"
echo "  jobs x threads    : $JOBS x 1"
echo "  extra arguments   : ${EXTRA_ARGS:-<none>}"
echo "  host / Slurm job  : $(hostname) / ${SLURM_JOB_ID:-none}"
echo "  started           : $(date)"
echo "============================================================"

# ---- 1. evaluation (keys that are done already are skipped) -----------------------------------------------------
rc=0
"$PYTHON" "$TF_SCRIPT" "${SELECTION[@]}" --jobs "$JOBS" --threads 1 --require-final \
    ${EXTRA[@]+"${EXTRA[@]}"} || rc=$?

# ---- 2. done-test: every selected key done, fresh and final ------------------------------------------------------
echo "------------------------------------------------------------"
echo "done-test (--status --require-final):"
status=0
"$PYTHON" "$TF_SCRIPT" "${SELECTION[@]}" --status --require-final ${EXTRA[@]+"${EXTRA[@]}"} || status=$?

echo "============================================================"
echo "Evaluation finished at $(date): evaluation exit $rc, done-test exit $status"
echo "============================================================"
if (( rc != 0 )); then
    exit "$rc"
fi
exit "$status"
