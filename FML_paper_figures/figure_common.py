"""Shared setup of the paper-figure scripts (every <Figure folder>/make_figure.py imports this module first).

  FML_FIGURE_OUT     where the figures are written (default: this folder, FML_paper_figures/)
  FML_PAPER          the code package, for Numerical_simulation/fml_tissue (default: the folder that holds this one)
  FML_FIGURE_SOURCE  only for the extract_data.py scripts: the full simulation output the reduced data files were
                     cut from (not part of the repository)
"""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PKG = Path(os.environ.get("FML_PAPER") or ROOT.parent)
if not (PKG / "Numerical_simulation" / "fml_tissue").is_dir():
    raise RuntimeError(f"{PKG} has no Numerical_simulation/fml_tissue: set FML_PAPER=<the code package>")
OUT = Path(os.environ.get("FML_FIGURE_OUT") or ROOT)
OUT.mkdir(parents=True, exist_ok=True)
if str(PKG / "Numerical_simulation") not in sys.path:
    sys.path.insert(0, str(PKG / "Numerical_simulation"))


def source() -> Path:
    """The full simulation output (extract_data.py only)."""
    p = os.environ.get("FML_FIGURE_SOURCE")
    if not p or not Path(p).is_dir():
        raise RuntimeError("set FML_FIGURE_SOURCE=<folder of the full figure source data> (not in the repository)")
    return Path(p)


def install_fem_reference():
    """Legend wording of the paper figures: the reference curves are labelled "FEM reference".

    Replaces style.save_png: before saving, every figure text "Reference" becomes "FEM reference"; the package's
    guard still refuses any other "FEM" text (a mesh name such as FEM31 must never appear in a figure)."""
    import matplotlib.text
    from fml_tissue.viz import style

    allowed = "FEM reference"

    def save_png(fig, path, **kwargs):
        path = Path(path)
        if path.suffix != ".png":
            raise ValueError(f"figures are written as PNG only: {str(path)!r}")
        for t in fig.findobj(matplotlib.text.Text):
            s = t.get_text()
            if "Reference" in s:
                t.set_text(s.replace("Reference", allowed))
        bad = [t for t in style.figure_texts(fig) if style.FORBIDDEN_TEXT in t.replace(allowed, "")]
        if bad:
            raise ValueError(f"figure text names a mesh ({style.FORBIDDEN_TEXT!r} in {bad[0]!r})")
        kwargs.pop("format", None)
        fig.savefig(path, format="png", **kwargs)
        return path

    style.save_png = save_png
