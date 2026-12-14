#!/bin/bash
# =============================================================================
# Part 1, the FEM dataset (MATLAB).
#
# Runs Dataset_generation/generate_cablemix_dataset.m for the selected keys
# (mesh x GJ).  Per key it makes, below roots outside the package:
#   STEP=cable     the 62 cable runs of tasks/cable_runs.txt (16 at 50 cells, 46 at 10 cells)
#                  -> $CABLE_ROOT/N<N_CELLS>/FEM<m>/<gj>/<RUN_NAME>.mat
#   STEP=template  the AP template of the pair clamp for the keys marked n10 in
#                  tasks/vc_keys.txt (FEM1 strong/weak and FEM46 strong use the shipped
#                  data/templates/ recordings instead, sha256 checked)
#                  -> $VC_ROOT/templates/FEMDATA_<m>mat_<G>GJ_BCL_400.mat
#   STEP=vc        the 300 pair-clamp VC cases
#                  -> $VC_ROOT/FEM<m>/<gj>/FEM<m>_s1s2_pair_case_<id:06d>.mat
#   STEP=all       cable, template and vc in one MATLAB session per key (default)
# and, as a separate step that STEP=all does not include, the CV reference of the
# CV-BCL curves of Numerical_simulation/ (run_cv_restitution.m):
#   STEP=cv_reference  the 18 paced 50-cell runs of tasks/cv_reference.txt (BCL 1000 ... 200 ms,
#                  5 beats; dual step 0.002 ms for 50 ms after each onset and 0.02 ms after,
#                  CV cells 11 -> 41, 0 mV crossing, dV/dt >= 10 mV/ms, no traces: the settings
#                  of the published references)
#                  -> $CV_ROOT/<Strong|Weak>/FEM<m>/cv_BCL<BCL>.mat
# Every step skips finished outputs, so a rerun resumes.  CABLE_ROOT and VC_ROOT
# are the inputs of FML/01_data_generation/run_data_generation.sh, with the same
# defaults below FML_WORK_DIR.  Numerical_simulation/ ships the published CV references
# (reference/cv_bcl_reference.csv); its 1-D studies cv_bcl, memory and paper can read a
# CV_ROOT folder instead (--cv-reference of numsim.py sweep1d and report1d; CV_ROOT has the
# same default in FML/config.py).
#
# Usage
#   FML_WORK_DIR=/path/to/work MESHES=10 GJS=strong bash Dataset_generation/run_dataset_generation.sh
#   FML_WORK_DIR=/path/to/work CHECK_ONLY=1 bash Dataset_generation/run_dataset_generation.sh
#       (all 12 keys: check the inputs and print the plan; nothing is simulated or written)
#   FML_WORK_DIR=/path/to/work MESHES=10 GJS=strong STEP=cv_reference CV_RUNS=18 \
#       bash Dataset_generation/run_dataset_generation.sh      (the BCL 200 reference of one key)
#
# Environment
#   FML_WORK_DIR           work folder outside the package; required unless CABLE_ROOT and
#                          VC_ROOT are both set (STEP=cv_reference: unless CV_ROOT is set)
#   CABLE_ROOT             cable runs; default $FML_WORK_DIR/fem/cable_runs
#   VC_ROOT                VC cases and generated templates; default $FML_WORK_DIR/fem/vc_cases
#   CV_ROOT                CV references; default $FML_WORK_DIR/fem/cv_reference
#   FEM_MESH_DIR           FEMDATA_<m>.mat; default <package>/Dataset_generation/data/meshes (shipped)
#   ARCHIVED_TEMPLATE_DIR  default <package>/Dataset_generation/data/templates (shipped)
#   MESHES                 default "1 10 16 31 37 46"
#   GJS                    default "strong weak"
#   STEP                   all | cable | template | vc | cv_reference (default all)
#   RUNS                   cable rows as a MATLAB index list, e.g. 1:16 or 17,18 (default: all 62)
#   CASES                  VC case ids, e.g. 1:15 (default 1:300)
#   CASES_PER_TASK         VC cases per Slurm array element (default 10, i.e. --array=1-30)
#   CV_RUNS                rows of tasks/cv_reference.txt as a MATLAB index list, e.g. 7 or 1:4
#                          (STEP=cv_reference only; default: all 18)
#   ARRAY_MODE             auto | 1 | 0.  auto (default): inside a Slurm array job, STEP=cable
#                          runs cable row SLURM_ARRAY_TASK_ID, STEP=vc that element's
#                          CASES_PER_TASK cases and STEP=cv_reference CV row SLURM_ARRAY_TASK_ID
#                          (of the CV_RUNS selection); 0 runs the whole selection in every element
#   CHECK_ONLY             1 = validate and print the plan only (default 0)
#   MATLAB_BIN             MATLAB executable (default matlab)
#   TMPDIR                 base of the private scratch folder of each run (default /tmp)
#   MATLAB_PREFDIR         default: a private folder per run (concurrent MATLAB processes
#                          must not share one)
#   FML_ROOT               <package>/FML (or the package root), only when the script cannot
#                          find its own folder (sbatch of the script file instead of --wrap)
# FML_WORK_DIR, CABLE_ROOT, VC_ROOT, CV_ROOT, FEM_MESH_DIR, ARCHIVED_TEMPLATE_DIR, TMPDIR: a blank
# value counts as unset, and a literal leading ~ is expanded, as config.py does.
#
# Cost (MATLAB, one core per process): about 274 core-hours per key: 50-cell runs ~139
# (the longest, BCL1000_nb3, ~19 h), 10-cell runs ~64, VC cases ~71 (~850 s per case).
# STEP=cv_reference: 1.7 h (BCL 200) to 4.7 h (BCL 1000) per run, about 41-57 core-hours
# per key.  MATLAB runs with -singleCompThread, as for the published data.
#
# Slurm: one key as three dependent array jobs, logs outside the package:
#   export FML_WORK_DIR=/path/to/work; mkdir -p "$FML_WORK_DIR/logs"
#   S="$PWD/Dataset_generation/run_dataset_generation.sh"
#   jc=$(sbatch --parsable --export=ALL,MESHES=10,GJS=strong,STEP=cable --array=1-62 -c 1 --mem=8G \
#          -t 36:00:00 -o "$FML_WORK_DIR/logs/fem_cable_%A_%a.out" --wrap "bash $S")
#   jt=$(sbatch --parsable --export=ALL,MESHES=10,GJS=strong,STEP=template \
#          --dependency=afterok:${jc}_18 -c 1 --mem=4G -t 00:10:00 \
#          -o "$FML_WORK_DIR/logs/fem_template_%j.out" --wrap "bash $S")
#   sbatch --export=ALL,MESHES=10,GJS=strong,STEP=vc --dependency=afterok:$jt --array=1-30 -c 1 \
#          --mem=4G -t 04:00:00 -o "$FML_WORK_DIR/logs/fem_vc_%A_%a.out" --wrap "bash $S"
# Cable row 18 is the 10-cell BCL400_nb4 run, the template source, so the template and
# VC jobs need not wait for the long 50-cell runs.  FEM1 strong, FEM1 weak and FEM46
# strong need no template job: submit their vc array without the dependency.
# The CV references of one key, one BCL per array element (independent of the jobs above):
#   sbatch --export=ALL,MESHES=10,GJS=strong,STEP=cv_reference --array=1-18 -c 1 --mem=8G \
#          -t 06:00:00 -o "$FML_WORK_DIR/logs/fem_cv_%A_%a.out" --wrap "bash $S"
# Add your site's account and partition options to every sbatch line.
# =============================================================================
set -euo pipefail

die() { echo "ERROR: $*" >&2; exit 2; }
is_set() { [[ -n "${1//[[:space:]]/}" ]]; }            # blank counts as unset
abs() {                                                 # absolute, symlinks kept; a literal leading ~
    local p="$1"                                        # (a quoted assignment) is expanded as config.py does
    # shellcheck disable=SC2088
    [[ "$p" == "~" || "$p" == "~/"* ]] && p="$HOME${p:1}"
    realpath -m -s -- "$p"
}

# ---- package folder (located without changing the working directory) ---------
find_dg() {
    local c
    for c in "$@"; do
        [[ -n "$c" ]] || continue
        if [[ -f "$c/generate_cablemix_dataset.m" && -f "$c/tasks/cable_runs.txt" ]]; then
            realpath -e -- "$c"
            return 0
        fi
    done
    return 1
}
if ! DG="$(find_dg "$(dirname -- "${BASH_SOURCE[0]}")" \
        "${FML_ROOT:+$FML_ROOT/../Dataset_generation}" "${FML_ROOT:+$FML_ROOT/Dataset_generation}" \
        "${SLURM_SUBMIT_DIR:-}" \
        "${SLURM_SUBMIT_DIR:+$SLURM_SUBMIT_DIR/Dataset_generation}" \
        "${SLURM_SUBMIT_DIR:+$SLURM_SUBMIT_DIR/..}")"; then
    die "cannot find Dataset_generation/ (generate_cablemix_dataset.m).  Run the script by its path," \
        "submit it with sbatch --wrap \"bash /path/to/Dataset_generation/run_dataset_generation.sh\"," \
        "or set FML_ROOT=<package>/FML (or the package root)."
fi
PKG="$(dirname -- "$DG")"                               # DG and PKG are resolved (realpath -e)
PKG_REAL="$PKG"
inside_pkg() {                                          # resolved path is the package or below it
    local r
    r="$(realpath -m -- "$1")"
    [[ "$r" == "$PKG_REAL" || "$r" == "$PKG_REAL"/* ]]
}

# ---- selection -----------------------------------------------------------------
MESHES="${MESHES:-1 10 16 31 37 46}"
GJS="${GJS:-strong weak}"
STEP="${STEP:-all}"
RUNS="${RUNS:-}"
CASES="${CASES:-}"
CASES_PER_TASK="${CASES_PER_TASK:-10}"
CV_RUNS="${CV_RUNS:-}"
ARRAY_MODE="${ARRAY_MODE:-auto}"
CHECK_ONLY="${CHECK_ONLY:-0}"
MATLAB_BIN="${MATLAB_BIN:-matlab}"

is_set "$MESHES" || die "MESHES is empty"
is_set "$GJS" || die "GJS is empty"
for m in $MESHES; do
    case "$m" in 1|10|16|31|37|46) ;; *) die "MESHES: '$m' is not one of 1 10 16 31 37 46" ;; esac
done
for g in $GJS; do
    case "$g" in strong|weak) ;; *) die "GJS: '$g' must be strong or weak" ;; esac
done
case "$STEP" in
    all|cable|template|vc|cv_reference) ;;
    *) die "STEP must be all, cable, template, vc or cv_reference (got '$STEP')" ;;
esac
case "$CHECK_ONLY" in 0|1) ;; *) die "CHECK_ONLY must be 0 or 1 (got '$CHECK_ONLY')" ;; esac
[[ "$CASES_PER_TASK" =~ ^[1-9][0-9]*$ ]] || die "CASES_PER_TASK must be a positive integer (got '$CASES_PER_TASK')"
index_list='^[0-9:, ]+$'                                 # digits, ':', ',' and spaces only
[[ -z "$RUNS" || "$RUNS" =~ $index_list ]] || die "RUNS must be a MATLAB index list such as 1:16 or 17,18 (got '$RUNS')"
[[ -z "$CASES" || "$CASES" =~ $index_list ]] || die "CASES must be a MATLAB index list such as 1:15 (got '$CASES')"
[[ -z "$CV_RUNS" || "$CV_RUNS" =~ $index_list ]] || die "CV_RUNS must be a MATLAB index list such as 7 or 1:4 (got '$CV_RUNS')"
if [[ "$STEP" == cv_reference ]]; then
    NEED_CV=1
    [[ -z "$RUNS$CASES" ]] || die "RUNS and CASES select cable rows and VC cases; STEP=cv_reference takes CV_RUNS" \
        "(rows of tasks/cv_reference.txt)"
else
    NEED_CV=0
    [[ -z "$CV_RUNS" ]] || die "CV_RUNS applies to STEP=cv_reference only (got STEP=$STEP; STEP=all does not" \
        "include cv_reference)"
fi

TASK_ID="${SLURM_ARRAY_TASK_ID:-}"
case "$ARRAY_MODE" in
    auto)
        if [[ -n "$TASK_ID" ]]; then
            case "$STEP" in
                cable|vc|cv_reference) ARRAY=1 ;;
                *) die "STEP=$STEP inside a Slurm array job would repeat the step in every element;" \
                       "use STEP=cable, STEP=vc or STEP=cv_reference, or set ARRAY_MODE=0" ;;
            esac
        else
            ARRAY=0
        fi ;;
    1)
        [[ -n "$TASK_ID" ]] || die "ARRAY_MODE=1 needs SLURM_ARRAY_TASK_ID (run inside a Slurm array job)"
        case "$STEP" in
            cable|vc|cv_reference) ARRAY=1 ;;
            *) die "ARRAY_MODE=1 applies to STEP=cable, STEP=vc or STEP=cv_reference only" ;;
        esac ;;
    0) ARRAY=0 ;;
    *) die "ARRAY_MODE must be auto, 1 or 0 (got '$ARRAY_MODE')" ;;
esac

# ---- roots: absolute, outputs outside the package ------------------------------
# STEP=cv_reference writes only CV_ROOT; every other step needs CABLE_ROOT and VC_ROOT.
# A root that is not needed is still resolved (and refused inside the package) when it
# is set or FML_WORK_DIR is set; otherwise it stays empty.
if is_set "${FML_WORK_DIR:-}"; then
    FML_WORK_DIR="$(abs "$FML_WORK_DIR")"
    inside_pkg "$FML_WORK_DIR" && die "FML_WORK_DIR=$FML_WORK_DIR lies inside the code package $PKG;" \
        "choose a folder outside it (the package holds code and shipped inputs only)"
    export FML_WORK_DIR
fi
if ! is_set "${CABLE_ROOT:-}"; then
    if is_set "${FML_WORK_DIR:-}"; then
        CABLE_ROOT="$FML_WORK_DIR/fem/cable_runs"
    elif (( NEED_CV )); then
        CABLE_ROOT=""
    else
        die "CABLE_ROOT is not set and FML_WORK_DIR is not set.  Set FML_WORK_DIR" \
            "to a folder outside the package (CABLE_ROOT then defaults to \$FML_WORK_DIR/fem/cable_runs), or set CABLE_ROOT."
    fi
fi
if ! is_set "${VC_ROOT:-}"; then
    if is_set "${FML_WORK_DIR:-}"; then
        VC_ROOT="$FML_WORK_DIR/fem/vc_cases"
    elif (( NEED_CV )); then
        VC_ROOT=""
    else
        die "VC_ROOT is not set and FML_WORK_DIR is not set.  Set FML_WORK_DIR" \
            "to a folder outside the package (VC_ROOT then defaults to \$FML_WORK_DIR/fem/vc_cases), or set VC_ROOT."
    fi
fi
if ! is_set "${CV_ROOT:-}"; then
    if is_set "${FML_WORK_DIR:-}"; then
        CV_ROOT="$FML_WORK_DIR/fem/cv_reference"
    elif (( NEED_CV )); then
        die "CV_ROOT is not set and FML_WORK_DIR is not set.  Set FML_WORK_DIR" \
            "to a folder outside the package (CV_ROOT then defaults to \$FML_WORK_DIR/fem/cv_reference), or set CV_ROOT."
    else
        CV_ROOT=""
    fi
fi
if [[ -n "$CABLE_ROOT" ]]; then
    CABLE_ROOT="$(abs "$CABLE_ROOT")"
    inside_pkg "$CABLE_ROOT" && die "CABLE_ROOT=$CABLE_ROOT lies inside the code package $PKG; choose a folder outside it"
fi
if [[ -n "$VC_ROOT" ]]; then
    VC_ROOT="$(abs "$VC_ROOT")"
    inside_pkg "$VC_ROOT" && die "VC_ROOT=$VC_ROOT lies inside the code package $PKG; choose a folder outside it"
fi
if [[ -n "$CV_ROOT" ]]; then
    CV_ROOT="$(abs "$CV_ROOT")"
    inside_pkg "$CV_ROOT" && die "CV_ROOT=$CV_ROOT lies inside the code package $PKG; choose a folder outside it"
fi
export CABLE_ROOT VC_ROOT CV_ROOT

# Inputs (read only; the defaults are the shipped files).
if is_set "${FEM_MESH_DIR:-}"; then FEM_MESH_DIR="$(abs "$FEM_MESH_DIR")"; else FEM_MESH_DIR="$DG/data/meshes"; fi
if is_set "${ARCHIVED_TEMPLATE_DIR:-}"; then
    ARCHIVED_TEMPLATE_DIR="$(abs "$ARCHIVED_TEMPLATE_DIR")"
else
    ARCHIVED_TEMPLATE_DIR="$DG/data/templates"
fi
[[ -d "$FEM_MESH_DIR" ]] || die "FEM_MESH_DIR=$FEM_MESH_DIR is not a folder"
export FEM_MESH_DIR ARCHIVED_TEMPLATE_DIR

command -v "$MATLAB_BIN" >/dev/null 2>&1 || die "MATLAB_BIN=$MATLAB_BIN not found (put matlab on the PATH or set MATLAB_BIN)"

# ---- private scratch and preferences folder of this run ------------------------
# MATLAB saves every output locally first (unique names) and then renames it into
# place; concurrent MATLAB processes must not share a preferences folder.
is_set "${TMPDIR:-}" || unset -v TMPDIR              # a blank TMPDIR counts as unset
SCRATCH_BASE="$(abs "${TMPDIR:-/tmp}")"
inside_pkg "$SCRATCH_BASE" && die "TMPDIR=$SCRATCH_BASE lies inside the code package $PKG; choose a folder outside it"
PRIV="$(mktemp -d "$SCRATCH_BASE/fml_dataset_generation.XXXXXX")" || die "cannot create a scratch folder in $SCRATCH_BASE"
cleanup() { rm -rf -- "${PRIV:?}"; }
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
mkdir -p -- "$PRIV/tmp" "$PRIV/prefs"
export TMPDIR="$PRIV/tmp"
export MATLAB_PREFDIR="${MATLAB_PREFDIR:-$PRIV/prefs}"

# ---- banner ----------------------------------------------------------------------
if (( ARRAY )); then ARRAY_TXT="on: SLURM_ARRAY_TASK_ID=$TASK_ID"; else ARRAY_TXT="off"; fi
root_txt() {                                            # value (or <unset>), marked when the step does not use it
    local v="${1:-<unset>}"
    if (( $2 )); then echo "$v"; else echo "$v   (not needed by this step)"; fi
}
echo "============================================================"
echo "  FEM dataset generation (MATLAB)   $(date '+%F %T')   host $(hostname)"
echo "  package                $PKG"
echo "  MATLAB                 $(command -v "$MATLAB_BIN")"
echo "  FML_WORK_DIR           ${FML_WORK_DIR:-<unset>}"
echo "  CABLE_ROOT             $(root_txt "$CABLE_ROOT" $(( 1 - NEED_CV )))"
echo "  VC_ROOT                $(root_txt "$VC_ROOT" $(( 1 - NEED_CV )))"
echo "  CV_ROOT                $(root_txt "$CV_ROOT" "$NEED_CV")"
echo "  FEM_MESH_DIR           $FEM_MESH_DIR"
echo "  ARCHIVED_TEMPLATE_DIR  $ARCHIVED_TEMPLATE_DIR"
echo "  MESHES                 $MESHES"
echo "  GJS                    $GJS"
echo "  STEP                   $STEP"
if (( NEED_CV )); then
    echo "  CV_RUNS                ${CV_RUNS:-all 18 rows of tasks/cv_reference.txt}"
else
    echo "  RUNS                   ${RUNS:-all}"
    echo "  CASES                  ${CASES:-1:300}   (CASES_PER_TASK $CASES_PER_TASK)"
fi
echo "  Slurm array            $ARRAY_TXT"
echo "  CHECK_ONLY             $CHECK_ONLY"
echo "  scratch                $PRIV (removed at exit)"
echo "  MATLAB_PREFDIR         $MATLAB_PREFDIR"
echo "============================================================"

# ---- one MATLAB session per key -------------------------------------------------
mq() { local s="$1"; printf "'%s'" "${s//\'/\'\'}"; }   # MATLAB char literal
if (( ARRAY )); then ARRAY_TF=true; else ARRAY_TF=false; fi
if [[ "$CHECK_ONLY" == 1 ]]; then CHECK_TF=true; else CHECK_TF=false; fi
EXTRA=""
[[ -n "$RUNS" ]] && EXTRA+=", 'runs', [$RUNS]"
[[ -n "$CASES" ]] && EXTRA+=", 'cases', [$CASES]"
(( NEED_CV )) && EXTRA+=", 'cv_root', $(mq "$CV_ROOT")"
[[ -n "$CV_RUNS" ]] && EXTRA+=", 'cv_runs', [$CV_RUNS]"

failed=()
for M in $MESHES; do
    for G in $GJS; do
        call="addpath($(mq "$DG")); generate_cablemix_dataset($M, '$G', '$STEP'"
        call+=", 'cable_root', $(mq "$CABLE_ROOT"), 'vc_root', $(mq "$VC_ROOT")"
        call+=", 'mesh_dir', $(mq "$FEM_MESH_DIR"), 'archived_template_dir', $(mq "$ARCHIVED_TEMPLATE_DIR")"
        call+=", 'tmp_dir', $(mq "$TMPDIR"), 'cases_per_task', $CASES_PER_TASK"
        call+=", 'slurm_array', $ARRAY_TF, 'check_only', $CHECK_TF$EXTRA)"
        echo "=== FEM$M $G: start $(date '+%F %T')"
        if "$MATLAB_BIN" -nodisplay -nosplash -singleCompThread -batch "$call"; then
            echo "=== FEM$M $G: done $(date '+%F %T')"
        else
            rc=$?
            echo "=== FEM$M $G: FAILED (MATLAB exit $rc) $(date '+%F %T')" >&2
            failed+=("FEM$M $G")
        fi
    done
done

if (( ${#failed[@]} > 0 )); then
    echo "FAILED keys: ${failed[*]}" >&2
    exit 1
fi
echo "All selected keys finished ($(date '+%F %T'))."
