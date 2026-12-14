#!/bin/bash
# Draw every figure that has a make_figure.py from the data file of its folder; the figures are written to this
# folder (or to $FML_FIGURE_OUT).  Activate the Python environment of the code package first
# (Numerical_simulation/requirements.txt).     bash make_all_figures.sh [PYTHON=python]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
PYTHON=${PYTHON:-python}
status=0
for d in Figure[0-9]*_*/ FigureS[0-9]*_*/; do
    if [[ -f "$d/make_figure.py" ]]; then
        echo "== $d"
        "$PYTHON" "$d/make_figure.py" > /dev/null || { echo "FAILED: $d" >&2; status=1; }
    fi
done
exit $status
