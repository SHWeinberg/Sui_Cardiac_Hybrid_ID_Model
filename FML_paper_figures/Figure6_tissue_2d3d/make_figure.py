#!/usr/bin/env python3
"""Figure 6: conduction block in 2D and 3D tissues with regional heterogeneity and reduced GJ coupling.
Drawn from Figure6_data.npz of this folder (extract_data.py lists its arrays) with the drawing functions of
Numerical_simulation/fml_tissue/viz/paper_tissue.py (the code that made the manuscript figure).

    python make_figure.py          ->  ../Figure6.png   (600 dpi)

The simulations themselves are the examples of Numerical_simulation/ (2D_example/Hetg_tissue, 3D_example/Hetg_tissue); their run.sh scripts
recompute them and Numerical_simulation/paper_figures/make.sh draws the same figure from the full output."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figure_common as FC  # noqa: E402  (output folder, fml_tissue on sys.path)
from fml_tissue.viz import paper_tissue as PT  # noqa: E402

DATA = np.load(Path(__file__).resolve().parent / "Figure6_data.npz")


def section(name):
    """The arrays of one tissue as a dict, keyed as in the full tissue2d.npz / tissue3d.npz."""
    return {k[len(name) + 1:]: DATA[k] for k in DATA.files if k.startswith(name + "/")}


def renders(z, folder: Path) -> Path:
    """Writes the stored renders of a block into `folder` (the drawing code reads PNG files)."""
    folder.mkdir()
    for k, v in z.items():
        if k.endswith("_png"):
            (folder / (k[:-4] + ".png")).write_bytes(v.tobytes())
    (folder / "scalebar.json").write_text(str(z["scalebar_json"]))
    return folder


def main():
    z2, z3 = section("sheet"), section("block")
    with tempfile.TemporaryDirectory() as tmp:
        rd = renders(z3, Path(tmp) / "renders")

        def build(exts, interp_map, interp_img):
            page = PT._Page(PT.TOP + PT._sheet_height() + 2 * PT.GAP_SEP + PT._block_height(PT._render_height(rd)))
            y_c = PT._draw_sheet(page, page.H - PT.TOP, z2, PT.SECTION_TITLES["sheet"], "abc", interp_map)
            y_sep = y_c - PT.XL - PT.GAP_SEP
            page.separator(y_sep)
            PT._draw_block(page, y_sep - PT.GAP_SEP, z3, rd, PT.SECTION_TITLES["block"], "def", interp_img)
            page.save(FC.OUT / "Figure6", exts)

        PT._write(build, FC.OUT / "Figure6", formats=("png",))


if __name__ == "__main__":
    main()
