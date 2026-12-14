"""Figure style of the numerical simulations: colours, fonts and the figure writer ``save_png``.

Colour roles (the same in every figure of the package):

* ``C_REF`` (blue) marks Reference curves only (MATLAB cable runs and CV references);
* ``C_FML`` (orange) marks FML curves; figures that show FML results only use the orange family and neutrals;
* ``INK``, ``MUTED``, ``GRID`` and ``SURFACE`` are the neutral text, secondary text, grid and background colours.

Fonts: ``FONT_BODY`` (DejaVu Sans, shipped with matplotlib) for the run figures; ``paper_font()`` for the paper
figures (Nimbus Sans when matplotlib knows it, else DejaVu Sans, so no font warning is printed).

Every figure is written with ``save_png``: the path must end in ``.png`` (other formats are refused with a
configuration error, exit status 2), and no text of the figure (titles, labels, tick labels, legends) may contain
the word "FEM" (a ValueError otherwise): figures name the junction geometry (dp/dip) and the gap-junction class.
"""
from __future__ import annotations

from pathlib import Path

from fml_tissue.paths import ConfigError, fml_config

C_REF = "#2a78d6"          # Reference curves only
C_FML = "#eb6834"          # FML curves
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#dddcd6"
SURFACE = "#fcfcfb"
FONT_BODY = "DejaVu Sans"

GJ_LABEL = fml_config.GJ_LABEL                  # {"strong": "Strong GJ", "weak": "Reduced GJ"}
GEOMETRY_NM = fml_config.GEOMETRY_NM            # mesh -> (dp, dip) in nm

FORBIDDEN_TEXT = "FEM"


def paper_font() -> str:
    """Nimbus Sans when matplotlib's font manager has it, else DejaVu Sans (no findfont warning either way)."""
    from matplotlib import font_manager

    names = {f.name for f in font_manager.fontManager.ttflist}
    return "Nimbus Sans" if "Nimbus Sans" in names else FONT_BODY


def figure_texts(fig) -> list[str]:
    """Every text of a figure: titles, suptitle, axis and tick labels, legends, annotations."""
    import matplotlib.text

    return [t.get_text() for t in fig.findobj(matplotlib.text.Text)]


def save_png(fig, path, **kwargs) -> Path:
    """``fig.savefig(path, **kwargs)`` for a PNG path whose figure names no mesh; returns the path.

    ConfigError (exit status 2) when ``path`` does not end in ``.png``; ValueError when a text of the figure
    contains "FEM" (nothing is written then).
    """
    path = Path(path)
    if path.suffix != ".png":
        raise ConfigError(f"figures are written as PNG only: {str(path)!r} does not end in .png")
    bad = [t for t in figure_texts(fig) if FORBIDDEN_TEXT in t]
    if bad:
        raise ValueError(f"figure text names a mesh ({FORBIDDEN_TEXT!r} in {bad[0]!r}); use the junction geometry "
                         "(dp/dip) and the gap-junction class instead")
    kwargs.pop("format", None)
    fig.savefig(path, format="png", **kwargs)
    return path
