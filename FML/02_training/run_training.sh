#!/bin/bash
# =============================================================================
# run_training.sh -- train FML flow maps (stage 3 of 4): one train.py process
# per model, all processes on one GPU (with a private CUDA MPS daemon when
# several share it).
#
# Every combination MESHES x GJS x SEEDS is one model.  Its data set (DATASET,
# MEMLEN) must already be in FML_DATA_DIR: run
# FML/01_data_generation/run_data_generation.sh first.  The recipe, the
# defaults of the training knobs and every file name live in FML/config.py;
# this script builds no names.  It never changes directory, and every folder
# it is given is made absolute; config.py refuses folders inside the package.
#
# Usage (FML_WORK_DIR must lie outside the package):
#   FML_WORK_DIR=/path/to/work MESHES="10" bash FML/02_training/run_training.sh
#   FML_WORK_DIR=/path/to/work MESHES="1 46" GJS="strong weak" SEEDS="1 2 3 4 5" \
#       bash FML/02_training/run_training.sh
#   Memory ablation / voltage-only Ctrl (their data sets come from
#   derive_variants.py, i.e. run_data_generation.sh with VARIANTS=1):
#   FML_WORK_DIR=/path/to/work MESHES="1" MEMLEN=0 bash FML/02_training/run_training.sh
#   FML_WORK_DIR=/path/to/work MESHES="1" DATASET=cablemix120 bash FML/02_training/run_training.sh
#
# Slurm, one A100 (submit from the package root; sbatch passes the environment
# on; the -o folder must exist, and nothing is written into the package):
#   export FML_WORK_DIR=/path/to/work
#   mkdir -p "$FML_WORK_DIR/logs"
#   MESHES="10" sbatch --gpus=1 -c 16 --mem=60G -t 06:00:00 \
#       -o "$FML_WORK_DIR/logs/train_%j.out" --wrap "bash $PWD/FML/02_training/run_training.sh"
#   Chain further segments with --dependency=afterany:<jobid>: every run
#   resumes from the newest checkpoint, and finished models exit at once.
#
# Variables
#   MESHES         required, e.g. "10" or "1 46"        FEM meshes (1 10 16 31 37 46)
#   GJS            strong weak                          gap-junction couplings
#   SEEDS          1 2 3 4 5                            torch seeds = ensemble members, separated
#                                                       by blanks or commas (tag scratch for 1,
#                                                       scratch_seed<k>)
#   MEMLEN         50                                   memory length (0.02-ms steps)
#   DATASET        cablemix120_hj                       or cablemix120 (voltage-only Ctrl)
#   USE_MPS        auto                                 auto | 1 | 0; auto = MPS when
#                                                       more than one process uses CUDA
#   REQUIRE_CUDA   1                                    passed as FML_REQUIRE_CUDA: a run
#                                                       without CUDA fails (0 only for CPU tests)
#   PYTHON         python                               interpreter (torch 2.8, see requirements.txt)
#   FML_ROOT       the FML folder (or the package root); needed only when this script is
#                  not run from its own location (e.g. a plain 'sbatch run_training.sh'
#                  spool copy)
#   TMPDIR         /tmp                                 base of the default NUMBA_CACHE_DIR and
#                                                       of the MPS folder; must lie outside the
#                                                       package
#   FML_WORK_DIR, FML_DATA_DIR, FML_MODEL_DIR, FML_LOG_DIR, FML_EVAL_DIR   see config.py;
#                  a blank value counts as unset, a literal leading ~ is expanded
#   Training knobs read by config.py (defaults = the published recipe): NUM_EPOCHS 60000,
#   CHECKPOINT_EPOCH_INTERVAL 500, RESUME_TRAINING true, COLLAPSE_GUARD_FACTOR 20,
#   COLLAPSE_GUARD_PATIENCE 10.
#
# Outputs (names from config.py)
#   FML_MODEL_DIR   <model>_best_val.pth, <model>_best_train.pth / .json,
#                   <model>_epoch<N>.pth every CHECKPOINT_EPOCH_INTERVAL epochs,
#                   <model>_complete.json once NUM_EPOCHS are done, and the lock
#                   file <model>.lock
#   FML_LOG_DIR     FEM<m>/GJ<gj>/training_log_*.txt, one per run (epoch lines,
#                   tracebacks)
#   stdout          the banner, one 'Logging to:' line per model, the exit statuses
#
# Exit status: 0 when every model finished or was already complete; 1 when a
# training failed or was locked by another process (train.py exit 3), when
# USE_MPS=1 and MPS did not start, or when several processes would share a GPU
# in Exclusive_Process mode without MPS; 2 for a usage or configuration error.
#
# Runtime: about 0.25 s per epoch and process with about 10 processes under MPS
# on one A100-40GB, i.e. 4-5 h for 60,000 epochs.  Every resume re-seeds torch
# (the checkpoints hold no RNG state).  The published maps were trained in
# resumed 1-h segments, so a new run reproduces their weights bit for bit only
# up to the first resume; their sha256 are recorded in <model>_complete.json.
# =============================================================================
set -euo pipefail

PYTHON=${PYTHON:-python}
export PYTHONDONTWRITEBYTECODE=1
[[ -n "${TMPDIR:-}" && -n "${TMPDIR//[[:space:]]/}" ]] || unset -v TMPDIR   # a blank TMPDIR counts as unset
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-${TMPDIR:-/tmp}/fml_numba_${USER:-$(id -un)}}"

# ---- the FML folder (holds config.py and 02_training/train.py) -------------
# Candidates in order: this script's folder, FML_ROOT (the FML folder or the
# package root), the Slurm submit folder.
candidates=("$(dirname -- "${BASH_SOURCE[0]}")/..")
if [[ -n "${FML_ROOT:-}" ]]; then
    candidates+=("${FML_ROOT}" "${FML_ROOT}/FML")
fi
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    candidates+=("${SLURM_SUBMIT_DIR}" "${SLURM_SUBMIT_DIR}/FML" "${SLURM_SUBMIT_DIR}/..")
fi
FML_DIR=""
for candidate in "${candidates[@]}"; do
    if [[ -f "${candidate}/config.py" && -f "${candidate}/02_training/train.py" ]]; then
        FML_DIR="$(realpath -e -- "${candidate}")"
        break
    fi
done
if [[ -z "${FML_DIR}" ]]; then
    echo "ERROR: cannot find the FML folder (config.py, 02_training/train.py)." >&2
    echo "       Run the script by its path (sbatch --wrap \"bash /path/to/FML/02_training/run_training.sh\")" >&2
    echo "       or set FML_ROOT=/path/to/FML (or the package root)." >&2
    exit 2
fi

# ---- TMPDIR (base of NUMBA_CACHE_DIR and of the MPS folder) must lie outside
# the package -------------------------------------------------------------------
PKG_DIR="$(realpath -e -- "${FML_DIR}/..")"
TMP_BASE="$(realpath -m -- "${TMPDIR:-/tmp}")"
if [[ "${TMP_BASE}" == "${PKG_DIR}" || "${TMP_BASE}" == "${PKG_DIR}"/* ]]; then
    echo "ERROR: TMPDIR=${TMP_BASE} lies inside the code package ${PKG_DIR}; choose a folder outside it." >&2
    exit 2
fi

# ---- folders: absolute (symlinks kept); config.py checks them ----------------
# A blank value counts as unset (as in config.py); a literal leading ~ (a quoted
# assignment) is expanded as config.py does.
for var in FML_WORK_DIR FML_DATA_DIR FML_MODEL_DIR FML_LOG_DIR FML_EVAL_DIR; do
    val="${!var:-}"
    if [[ -z "${val//[[:space:]]/}" ]]; then
        unset -v "${var}"
        continue
    fi
    # shellcheck disable=SC2088
    [[ "${val}" == "~" || "${val}" == "~/"* ]] && val="${HOME}${val:1}"
    printf -v "${var}" '%s' "$(realpath -m -s -- "${val}")"
    export "${var?}"
done

# ---- selection ---------------------------------------------------------------
if [[ -z "${MESHES:-}" ]]; then
    echo "ERROR: MESHES is required, e.g. MESHES=\"10\" or MESHES=\"1 46\"." >&2
    exit 2
fi
GJS=${GJS:-strong weak}
SEEDS=${SEEDS:-1 2 3 4 5}
SEEDS=${SEEDS//,/ }                  # blanks or commas, as in run_evaluation.sh
MEMLEN=${MEMLEN:-50}
DATASET=${DATASET:-cablemix120_hj}
USE_MPS=${USE_MPS:-auto}
REQUIRE_CUDA=${REQUIRE_CUDA:-1}
case "${USE_MPS}" in auto|0|1) ;; *) echo "ERROR: USE_MPS must be auto, 1 or 0 (got '${USE_MPS}')." >&2; exit 2 ;; esac
case "${REQUIRE_CUDA}" in 0|1) ;; *) echo "ERROR: REQUIRE_CUDA must be 1 or 0 (got '${REQUIRE_CUDA}')." >&2; exit 2 ;; esac
read -r -a MESH_LIST <<< "${MESHES}"
read -r -a GJ_LIST <<< "${GJS}"
read -r -a SEED_LIST <<< "${SEEDS}"
N=$(( ${#MESH_LIST[@]} * ${#GJ_LIST[@]} * ${#SEED_LIST[@]} ))
(( N > 0 )) || { echo "ERROR: MESHES, GJS and SEEDS must not be empty." >&2; exit 2; }

# ---- pre-flight: config.py validates every model (mesh, coupling, seed,
# memory length, data set in TRAIN_DATASETS, training knobs, folders) and
# reports what it resolves, before any process or MPS daemon starts -----------
if ! PLAN="$("${PYTHON}" -B - "${FML_DIR}" "${MESHES}" "${GJS}" "${SEEDS}" "${MEMLEN}" "${DATASET}" <<'EOF'
import sys

sys.path.insert(0, sys.argv[1])
from config import TRAIN_DATASETS, Config

if sys.argv[6] not in TRAIN_DATASETS:
    sys.exit(f"ERROR: DATASET must be {' or '.join(TRAIN_DATASETS)} (got {sys.argv[6]!r}).")
names = ("MESHES", "GJS", "SEEDS", "MEMLEN")
lists = dict(zip(names, (text.split() for text in sys.argv[2:6])))
try:
    for name in ("MESHES", "SEEDS", "MEMLEN"):
        lists[name] = [int(token) for token in lists[name]]
except ValueError:
    sys.exit(f"ERROR: {name} must hold integers, got {sys.argv[2 + names.index(name)]!r}")
if len(lists["MEMLEN"]) != 1:
    sys.exit(f"ERROR: MEMLEN must be one integer, got {sys.argv[5]!r}")
try:
    configs = [Config(mesh, gj, lists["MEMLEN"][0], sys.argv[6], seed)
               for mesh in lists["MESHES"] for gj in lists["GJS"] for seed in lists["SEEDS"]]
except ValueError as exc:
    sys.exit(f"ERROR: {exc}")
models = [config.MODEL_NAME for config in configs]
if len(set(models)) != len(models):
    sys.exit("ERROR: MESHES, GJS and SEEDS list a model twice")
first = configs[0]
print(f"  data dir    : {first.DATA_DIR}")
print(f"  model dir   : {first.MODEL_DIR}")
print(f"  log dir     : {first.LOG_ROOT}")
print(f"  recipe      : {first.NUM_EPOCHS} epochs, checkpoint every "
      f"{first.CHECKPOINT_EPOCH_INTERVAL}, resume {first.RESUME_TRAINING}, collapse guard "
      f"{first.COLLAPSE_GUARD_FACTOR:g}x / {first.COLLAPSE_GUARD_PATIENCE} epochs")
print(f"  models      : {len(models)}")
for name in models:
    print(f"    {name}")
EOF
)"; then
    exit 2
fi

# ---- threads: the CPUs of the job, shared by the processes -------------------
# nproc follows the CPU affinity (Slurm -c); OMP_* would cap it, so they are dropped for this query
CPUS="${SLURM_CPUS_PER_TASK:-$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)}"
THREADS=$(( CPUS / N ))
(( THREADS >= 1 )) || THREADS=1
export OMP_NUM_THREADS="${THREADS}" MKL_NUM_THREADS="${THREADS}"

# Name and compute mode of the first GPU; empty without a working driver.
GPU_INFO=""
if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_INFO="$(nvidia-smi --query-gpu=name,compute_mode --format=csv,noheader 2>/dev/null)" || GPU_INFO=""
    GPU_INFO="${GPU_INFO%%$'\n'*}"
fi
echo "============================================================"
echo "  FML training   job ${SLURM_JOB_ID:-local} (restart ${SLURM_RESTART_COUNT:-0})"
echo "  node        : $(hostname)"
echo "  GPU         : ${GPU_INFO:-none}   CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES-<unset>}'"
echo "  CPUs        : ${CPUS}   threads/process ${THREADS}"
echo "  python      : $(command -v "${PYTHON}" || echo "${PYTHON} (not found)")"
echo "  FML         : ${FML_DIR}"
echo "  selection   : MESHES='${MESHES}' GJS='${GJS}' SEEDS='${SEEDS}' MEMLEN=${MEMLEN} DATASET=${DATASET}"
echo "  USE_MPS=${USE_MPS}   REQUIRE_CUDA=${REQUIRE_CUDA}"
echo "${PLAN}"
echo "============================================================"

# ---- MPS (optional) and cleanup ----------------------------------------------
MPS_DIR=""
declare -a PIDS=() LABELS=()
stop_mps() {
    if [[ -n "${MPS_DIR}" ]]; then
        echo quit | nvidia-cuda-mps-control >/dev/null 2>&1 || true
        sleep 1
        rm -rf -- "${MPS_DIR:?}"
        MPS_DIR=""
        unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
    fi
}
start_mps() {
    if ! command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
        echo "  MPS: nvidia-cuda-mps-control not found"
        return 1
    fi
    MPS_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fml_mps.XXXXXX")"
    export CUDA_MPS_PIPE_DIRECTORY="${MPS_DIR}/pipe" CUDA_MPS_LOG_DIRECTORY="${MPS_DIR}/log"
    mkdir -p -- "${CUDA_MPS_PIPE_DIRECTORY}" "${CUDA_MPS_LOG_DIRECTORY}"
    if ! nvidia-cuda-mps-control -d; then
        echo "  MPS: the control daemon did not start"
        stop_mps
        return 1
    fi
    if ! timeout -k 10 180 "${PYTHON}" -B -c 'import torch; torch.zeros(1, device="cuda")' >/dev/null 2>&1; then
        echo "  MPS: the daemon is up, but a CUDA client failed (or hung for 180 s); control.log:"
        tail -n 5 "${CUDA_MPS_LOG_DIRECTORY}/control.log" 2>/dev/null | sed 's/^/    /' || true
        stop_mps
        return 1
    fi
    echo "  MPS: running (pipe ${CUDA_MPS_PIPE_DIRECTORY})"
}
cleanup() {
    local pid
    if (( ${#PIDS[@]} > 0 )); then
        for pid in "${PIDS[@]}"; do kill -TERM "${pid}" 2>/dev/null || true; done
        wait 2>/dev/null || true
        PIDS=()
    fi
    stop_mps
}
on_signal() {
    echo "[$(date '+%F %T')] signal received: stopping ${#PIDS[@]} training process(es)" >&2
    exit 143    # the EXIT trap stops the processes and MPS
}
trap cleanup EXIT
trap on_signal TERM INT

case "${USE_MPS}" in
    1)  start_mps || { echo "ERROR: USE_MPS=1 but MPS could not be started." >&2; exit 1; } ;;
    auto)
        if (( N > 1 )) && [[ "${REQUIRE_CUDA}" == 1 ]]; then
            start_mps || echo "  MPS unavailable: the processes time-slice the GPU"
        fi ;;
esac
if [[ -z "${MPS_DIR}" ]] && (( N > 1 )) && [[ "${REQUIRE_CUDA}" == 1 && "${GPU_INFO}" == *Exclusive_Process* ]]; then
    echo "ERROR: the GPU is in Exclusive_Process mode, which admits one process without MPS; ${N} requested." >&2
    exit 1
fi

# ---- one training process per model --------------------------------------------
for mesh in "${MESH_LIST[@]}"; do
    for gj in "${GJ_LIST[@]}"; do
        for seed in "${SEED_LIST[@]}"; do
            FML_REQUIRE_CUDA="${REQUIRE_CUDA}" "${PYTHON}" "${FML_DIR}/02_training/train.py" \
                --mesh "${mesh}" --gj "${gj}" --memlen "${MEMLEN}" --dataset "${DATASET}" --seed "${seed}" &
            PIDS+=("$!")
            LABELS+=("FEM${mesh} ${gj} seed ${seed}")
            echo "  FEM${mesh} ${gj} seed ${seed}: pid $!"
        done
    done
done

FAILED=0
for i in "${!PIDS[@]}"; do
    status=0
    wait "${PIDS[$i]}" || status=$?
    case "${status}" in
        0) note="done" ;;
        3) note="locked by another process" ;;
        *) note="FAILED, see its training log" ;;
    esac
    echo "  [$(date '+%F %T')] ${LABELS[$i]}: exit ${status} (${note})"
    (( status == 0 )) || FAILED=$(( FAILED + 1 ))
done
PIDS=()
echo "Done: ${N} model(s), ${FAILED} not finished."
if (( FAILED > 0 )); then
    exit 1
fi
