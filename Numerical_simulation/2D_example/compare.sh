#!/bin/bash
# compare.sh - the three 2-D examples side by side (run the three <case>/run.sh first):
#   comparison_three_tissues.mp4 = the voltage maps of Homog_tissue, Hetg_tissue and Hetg_tissue_StrongGJ next to each
#   other (same colour scale, disk dashed, probe cells P1-P4) and the probe traces of the three below (solid,
#   dashed, dotted), 1 ms per frame, 30 ms per second.
#   bash Numerical_simulation/2D_example/compare.sh            [PYTHON=python]
set -uo pipefail
winpath() { if command -v cygpath > /dev/null 2>&1; then cygpath -m -- "$1"; else printf '%s\n' "$1"; fi; }
HERE=$(winpath "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" > /dev/null && pwd)")
NS=$(winpath "$(cd -- "$HERE/.." > /dev/null && pwd)")
PYTHON=${PYTHON:-python}
for c in Homog_tissue Hetg_tissue Hetg_tissue_StrongGJ; do
    [[ -f "$HERE/$c/tissue2d.npz" ]] || { echo "ERROR: $HERE/$c/tissue2d.npz is missing: run $c/run.sh first" >&2; exit 2; }
done
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
"$PYTHON" "$NS/numsim.py" --threads 1 paper_tissue compare-sheets "$HERE/comparison_three_tissues.mp4" \
    "$HERE/Homog_tissue" "$HERE/Hetg_tissue" "$HERE/Hetg_tissue_StrongGJ" \
    --labels "Homogeneous tissue\n(reduced GJ, 10/10 nm everywhere)" "Heterogeneous tissue\n(reduced GJ, 50/50 nm disk)" \
             "Heterogeneous tissue, strong GJ\n(50/50 nm disk)" \
    --title "2-D sheet: homogeneous, heterogeneous and heterogeneous with strong gap junctions"
