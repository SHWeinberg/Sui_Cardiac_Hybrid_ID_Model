#!/bin/bash
# =============================================================================
# FML data generation (stage 2 of 4): the NPZ burst sets of the selected keys
# (FEM mesh x GJ).
#
# Per key, in order (the script stops at the first failure):
#   1. generate_vc_data.py        pair-clamp VC cases -> s1s2pair_hj nm50 set
#   2. generate_cablemix_data.py  cable runs + 20k VC bursts -> cablemix120_hj nm50 set
#                                 (validate inputs -> build -> QA report)
#   3. derive_variants.py         only with VARIANTS=1: memory variants
#                                 cablemix120_hj nm25/12/0 and voltage-only cablemix120 nm50/25/12/0
# Every step skips outputs that are already complete, so a rerun resumes and a
# rerun on finished keys returns in seconds.  Output: NPZ and QA reports in
# FML_DATA_DIR (default $FML_WORK_DIR/data); the names come from FML/config.py.
#
# Inputs, written by the MATLAB part (Dataset_generation/run_dataset_generation.sh):
#   cable runs  <CABLE_ROOT>/N50|N10/FEM<m>/<gj>/<run>.mat
#   VC cases    <VC_ROOT>/FEM<m>/<gj>/FEM<m>_s1s2_pair_case_<id>.mat
# A step reads them only when it has to build; data copied into FML_DATA_DIR need
# neither root.
#
# Usage (from the package root; FML_WORK_DIR must lie outside the package):
#   export FML_WORK_DIR=/path/to/work
#   bash FML/01_data_generation/run_data_generation.sh                      # all 12 keys
#   MESHES="10" GJS="strong" bash FML/01_data_generation/run_data_generation.sh
#   MESHES="1" VARIANTS=1 bash FML/01_data_generation/run_data_generation.sh
# Slurm (the environment is passed to the job).  About 2 min and 1.5 GB per key, most of
# it the cablemix120_hj build; VARIANTS=1 adds about a minute per key:
#   mkdir -p "$FML_WORK_DIR/logs"
#   sbatch -c 4 --mem=8G -t 04:00:00 -o "$FML_WORK_DIR/logs/datagen_%j.out" \
#       --wrap "bash $PWD/FML/01_data_generation/run_data_generation.sh"
#
# Variables (all optional except FML_WORK_DIR):
#   FML_WORK_DIR      base folder of everything written (required, outside the package)
#   CABLE_ROOT        cable runs        (default $FML_WORK_DIR/fem/cable_runs)
#   VC_ROOT           pair-clamp cases  (default $FML_WORK_DIR/fem/vc_cases)
#   FML_DATA_DIR      NPZ and reports   (default $FML_WORK_DIR/data)
#   MESHES            FEM meshes        (default "1 10 16 31 37 46")
#   GJS               GJ couplings      (default "strong weak")
#   VARIANTS          1 = also the ablation variants (default 0)
#   OVERWRITE         1 = rebuild existing outputs: --overwrite on every step (default 0)
#   DATAGEN_WORKERS   threads that read the VC case files (default 32; speed only)
#   OMP_NUM_THREADS, MKL_NUM_THREADS, OPENBLAS_NUM_THREADS, NUMBA_NUM_THREADS
#                     default SLURM_CPUS_PER_TASK, else 1
#   PYTHON            Python interpreter (default python)
#   FML_ROOT          the package's FML/ folder (or the package root), only if this
#                     script cannot find it (e.g. when the script itself is submitted
#                     with sbatch)
#   TMPDIR            base of the default NUMBA_CACHE_DIR (default /tmp); must lie
#                     outside the package
# FML_WORK_DIR, CABLE_ROOT, VC_ROOT and FML_*_DIR: a blank value counts as unset, and a
# literal leading ~ is expanded, as config.py does.
#
# Exit status: 0 on success, 2 for a usage or configuration error, otherwise that
# of the first failing step.
# =============================================================================
set -euo pipefail

PYTHON="${PYTHON:-python}"
if ! command -v "${PYTHON}" > /dev/null; then
    echo "ERROR: PYTHON=${PYTHON} not found; load the Python environment or set PYTHON." >&2
    exit 2
fi

# ---- locate the FML/ folder (config.py + this stage); never cd ----------------
FML_DIR=""
for cand in "$(dirname -- "${BASH_SOURCE[0]}")/.." "${FML_ROOT:-}" "${FML_ROOT:+${FML_ROOT}/FML}" \
            "${SLURM_SUBMIT_DIR:-}" "${SLURM_SUBMIT_DIR:+${SLURM_SUBMIT_DIR}/FML}" \
            "${SLURM_SUBMIT_DIR:+${SLURM_SUBMIT_DIR}/..}"; do
    if [[ -n "${cand}" && -f "${cand}/config.py" \
          && -f "${cand}/01_data_generation/generate_cablemix_data.py" ]]; then
        FML_DIR="$(realpath -- "${cand}")"
        break
    fi
done
if [[ -z "${FML_DIR}" ]]; then
    echo "ERROR: cannot find the package's FML/ folder (config.py and 01_data_generation/)." >&2
    echo "       Run this script by its path (with sbatch: --wrap \"bash <path>/run_data_generation.sh\")," >&2
    echo "       or set FML_ROOT=<package>/FML (or the package root)." >&2
    exit 2
fi
STAGE_DIR="${FML_DIR}/01_data_generation"

# ---- TMPDIR (base of NUMBA_CACHE_DIR) must lie outside the package -----------
PKG_DIR="$(realpath -e -- "${FML_DIR}/..")"
[[ -n "${TMPDIR:-}" && -n "${TMPDIR//[[:space:]]/}" ]] || unset -v TMPDIR   # a blank TMPDIR counts as unset
TMP_BASE="$(realpath -m -- "${TMPDIR:-/tmp}")"
if [[ "${TMP_BASE}" == "${PKG_DIR}" || "${TMP_BASE}" == "${PKG_DIR}"/* ]]; then
    echo "ERROR: TMPDIR=${TMP_BASE} lies inside the code package ${PKG_DIR}; choose a folder outside it." >&2
    exit 2
fi

# ---- absolute paths (symlinks kept), exported for the Python steps -----------
# A blank value counts as unset (as in config.py); a literal leading ~ (a quoted
# assignment) is expanded as config.py does.
for var in FML_WORK_DIR FML_DATA_DIR FML_MODEL_DIR FML_LOG_DIR FML_EVAL_DIR CABLE_ROOT VC_ROOT; do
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

# ---- no caches in the package; thread counts ---------------------------------
export PYTHONDONTWRITEBYTECODE=1
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-${TMPDIR:-/tmp}/fml_numba_${USER:-$(id -un)}}"
ncpu="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${ncpu}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${ncpu}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-${ncpu}}"
export NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-${ncpu}}"

MESHES="${MESHES:-1 10 16 31 37 46}"
GJS="${GJS:-strong weak}"
VARIANTS="${VARIANTS:-0}"
OVERWRITE="${OVERWRITE:-0}"
[[ "${VARIANTS}" == 0 || "${VARIANTS}" == 1 ]] || { echo "ERROR: VARIANTS must be 0 or 1" >&2; exit 2; }
[[ "${OVERWRITE}" == 0 || "${OVERWRITE}" == 1 ]] || { echo "ERROR: OVERWRITE must be 0 or 1" >&2; exit 2; }
step_args=()
[[ "${OVERWRITE}" == 1 ]] && step_args+=(--overwrite)

echo "============================================================"
echo "FML data generation   $(date '+%F %T')   host $(hostname)   job ${SLURM_JOB_ID:-none}"
echo "  FML folder       : ${FML_DIR}"
echo "  python           : $(command -v "${PYTHON}") ($("${PYTHON}" -c 'import sys; print(sys.version.split()[0])'))"
echo "  MESHES / GJS     : ${MESHES} / ${GJS}"
echo "  VARIANTS         : ${VARIANTS}   OVERWRITE: ${OVERWRITE}"
echo "  DATAGEN_WORKERS  : ${DATAGEN_WORKERS:-(default)}"
echo "  threads          : OMP ${OMP_NUM_THREADS}, MKL ${MKL_NUM_THREADS}, OPENBLAS ${OPENBLAS_NUM_THREADS}, NUMBA ${NUMBA_NUM_THREADS}"
echo "  NUMBA_CACHE_DIR  : ${NUMBA_CACHE_DIR}"
echo "  FML_WORK_DIR     : ${FML_WORK_DIR:-(not set)}"
# The keys and the resolved folders, as config.py sees them (fails early on a bad
# key or a missing / in-package FML_WORK_DIR).
if ! "${PYTHON}" - "${FML_DIR}" "${MESHES}" "${GJS}" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import config
try:
    meshes = [int(m) for m in sys.argv[2].split()]
    gjs = sys.argv[3].split()
    if not meshes or not gjs:
        raise ValueError("MESHES and GJS must not be empty")
    keys = [config.Config(m, g) for m in meshes for g in gjs]
except ValueError as exc:
    sys.exit(f"ERROR: {exc}")


def resolved(root):
    # Only a step that must build reads the FEM inputs, so this is not fatal here.
    try:
        return root()
    except ValueError as exc:
        return f"(unavailable: {exc})"


print(f"  FML_DATA_DIR     : {keys[0].DATA_DIR}")
print(f"  CABLE_ROOT       : {resolved(config.cable_root)}")
print(f"  VC_ROOT          : {resolved(config.vc_root)}")
PY
then
    exit 2
fi
echo "============================================================"

t_all=${SECONDS}
for mesh in ${MESHES}; do
    for gj in ${GJS}; do
        t_key=${SECONDS}
        echo
        echo "=== FEM${mesh} ${gj}: 1. pair-clamp VC set   $(date '+%F %T')"
        "${PYTHON}" -u "${STAGE_DIR}/generate_vc_data.py" --mesh "${mesh}" --gj "${gj}" \
            ${step_args[@]+"${step_args[@]}"}
        echo "=== FEM${mesh} ${gj}: 2. cablemix120_hj set   $(date '+%F %T')"
        "${PYTHON}" -u "${STAGE_DIR}/generate_cablemix_data.py" --mesh "${mesh}" --gj "${gj}" \
            ${step_args[@]+"${step_args[@]}"}
        if [[ "${VARIANTS}" == 1 ]]; then
            echo "=== FEM${mesh} ${gj}: 3. memory and voltage-only variants   $(date '+%F %T')"
            "${PYTHON}" -u "${STAGE_DIR}/derive_variants.py" --mesh "${mesh}" --gj "${gj}" \
                ${step_args[@]+"${step_args[@]}"}
        fi
        echo "=== FEM${mesh} ${gj}: done in $(( SECONDS - t_key )) s"
    done
done
echo
echo "FML data generation finished in $(( SECONDS - t_all )) s   $(date '+%F %T')"
