#!/usr/bin/env python3
"""Supplementary Figure S8: control simulations of the 3D tissue block (homogeneous block with reduced GJ coupling;
heterogeneous block with strong GJ coupling).
Drawn from FigureS8_data.npz of this folder (extract_data.py lists its arrays) with the drawing functions of
Numerical_simulation/fml_tissue/viz/paper_tissue.py (the code that made the manuscript figure).

    python make_figure.py          ->  ../FigureS8.png   (600 dpi)

The simulations themselves are the examples of Numerical_simulation/ (3D_example/Homog_tissue, 3D_example/Hetg_tissue_StrongGJ); their run.sh scripts
recompute them and Numerical_simulation/paper_figures/make.sh draws the same figure from the full output."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figure_common as FC  # noqa: E402  (output folder, fml_tissue on sys.path)
from fml_tissue.viz import paper_tissue as PT  # noqa: E402

DATA = np.load(Path(__file__).resolve().parent / "FigureS8_data.npz")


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
    from PIL import Image
    zh, zs = section("homogeneous"), section("strong_gj")
    with tempfile.TemporaryDirectory() as tmp:
        rh, rs = renders(zh, Path(tmp) / "homogeneous"), renders(zs, Path(tmp) / "strong_gj")

        def build(exts, _interp_map, interp_img):
            size = Image.open(rh / "render_b1_0.png").size                 # both sections drawn at this size
            rh3 = PT._render_height(rh)
            page = PT._Page(PT.TOP + 2 * PT._block_height(rh3, grouped=False) + 2 * PT.GAP_SEP)
            y_f = PT._draw_block(page, page.H - PT.TOP, zh, rh, PT.SECTION_TITLES["block_hom"], "abc", interp_img, size)
            y_sep = y_f - PT.XL - PT.GAP_SEP
            page.separator(y_sep)
            PT._draw_block(page, y_sep - PT.GAP_SEP, zs, rs, PT.SECTION_TITLES["block_strong"], "def", interp_img, size)
            page.save(FC.OUT / "FigureS8", exts)

        PT._write(build, FC.OUT / "FigureS8", formats=("png",))


if __name__ == "__main__":
    main()
