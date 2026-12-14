#!/bin/bash
# make.sh - the tissue display items of the manuscript from the examples (run the 2-D and 3-D <case>/run.sh first):
#   fig_tissue_2d3d.pdf / .svg / .png / .tiff   fig:tissue      2D_example/Hetg_tissue (a-c), 3D_example/Hetg_tissue (d-f)
#   fig_controls3d.pdf / .svg / .png / .tiff    fig:controls3d  3D_example/Homog_tissue (a-c),
#                                                               3D_example/Hetg_tissue_StrongGJ (d-f)
#   Supplementary_Video_1.mp4                   2D_example/Hetg_tissue/tissue2d.mp4
#   Supplementary_Video_2.mp4                   3D_example/Hetg_tissue/tissue3d_3d_pyvista_probes.mp4
#   bash Numerical_simulation/paper_figures/make.sh            [PYTHON=python]
set -uo pipefail
winpath() { if command -v cygpath > /dev/null 2>&1; then cygpath -m -- "$1"; else printf '%s\n' "$1"; fi; }
HERE=$(winpath "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" > /dev/null && pwd)")
NS=$(winpath "$(cd -- "$HERE/.." > /dev/null && pwd)")
PYTHON=${PYTHON:-python}
S=$NS/2D_example/Hetg_tissue
B=$NS/3D_example
for f in "$S/tissue2d.npz" "$S/tissue2d.mp4" "$B/Hetg_tissue/tissue3d.npz" "$B/Hetg_tissue/renders/scalebar.json" \
         "$B/Hetg_tissue/tissue3d_3d_pyvista_probes.mp4" "$B/Homog_tissue/renders/scalebar.json" \
         "$B/Hetg_tissue_StrongGJ/renders/scalebar.json"; do
    [[ -f "$f" ]] || { echo "ERROR: $f is missing: run the example that writes it first" >&2; exit 2; }
done
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
"$PYTHON" "$NS/numsim.py" --threads 1 paper_tissue tissue-figure "$S/tissue2d.npz" "$B/Hetg_tissue/tissue3d.npz" \
    "$B/Hetg_tissue/renders" "$HERE/fig_tissue_2d3d" || exit 1
"$PYTHON" "$NS/numsim.py" --threads 1 paper_tissue controls-figure \
    "$B/Homog_tissue/tissue3d.npz" "$B/Homog_tissue/renders" \
    "$B/Hetg_tissue_StrongGJ/tissue3d.npz" "$B/Hetg_tissue_StrongGJ/renders" "$HERE/fig_controls3d" || exit 1
cp -f "$S/tissue2d.mp4" "$HERE/Supplementary_Video_1.mp4"
cp -f "$B/Hetg_tissue/tissue3d_3d_pyvista_probes.mp4" "$HERE/Supplementary_Video_2.mp4"
echo "manuscript tissue figures and videos in $HERE"
