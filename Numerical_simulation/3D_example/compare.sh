#!/bin/bash
# compare.sh - the three 3-D examples side by side (run the three <case>/run.sh first):
#   comparison_three_tissues.mp4 = the videos tissue3d_3d_pyvista_probes.mp4 of Homog_tissue, Hetg_tissue and
#   Hetg_tissue_StrongGJ next to each other (beats 7-10, 1610-2430 ms, 1 ms per frame, 50 ms per second).
#   bash Numerical_simulation/3D_example/compare.sh            [PYTHON=python]
set -uo pipefail
winpath() { if command -v cygpath > /dev/null 2>&1; then cygpath -m -- "$1"; else printf '%s\n' "$1"; fi; }
HERE=$(winpath "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" > /dev/null && pwd)")
NS=$(winpath "$(cd -- "$HERE/.." > /dev/null && pwd)")
PYTHON=${PYTHON:-python}
V=tissue3d_3d_pyvista_probes.mp4
for c in Homog_tissue Hetg_tissue Hetg_tissue_StrongGJ; do
    [[ -f "$HERE/$c/$V" ]] || { echo "ERROR: $HERE/$c/$V is missing: run $c/run.sh first" >&2; exit 2; }
done
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
"$PYTHON" "$NS/numsim.py" --threads 1 paper_tissue compare-videos "$HERE/comparison_three_tissues.mp4" \
    "$HERE/Homog_tissue/$V" "$HERE/Hetg_tissue/$V" "$HERE/Hetg_tissue_StrongGJ/$V" \
    --labels "Homogeneous tissue (reduced GJ, 10/10 nm)" "Heterogeneous tissue (reduced GJ, 50/50 nm ellipsoid)" \
             "Heterogeneous tissue, strong GJ"
