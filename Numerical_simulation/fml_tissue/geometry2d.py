"""Lattice geometry of the 2-D tissue.

A ``nx`` x ``ny`` Cartesian sheet of cells.  Cell ``(ix, iy)`` occupies the unit
square ``[ix, ix+1] x [iy, iy+1]`` (cell units) and has flat index
``iy * nx + ix``.  Every cell is joined to its left/right/up/down neighbours
only; each of those connections is one FML junction (an intercalated-disc
cleft) with two independently predicted currents, one into each cell.

Region rule
-----------
A disc of radius ``radius`` (cell units) is centred on ``center`` (default:
the sheet centre; ``band`` replaces the disc by a diagonal strip).  A cell
belongs to the *narrow* region when its square intersects that disc
(non-empty intersection, i.e. the distance from the disc centre to the square
is <= radius).  A junction is a *narrow* junction when both of its cells are
in the narrow region (``junction_rule="both"``); with ``"either"`` one narrow
cell is enough.  Every other junction is *wide*.

Lattice type
------------
``lateral="fml"`` (default, the 4-connected sheet): all four connections of a
cell are FML junctions.  ``lateral="ohmic"`` (fibre lattice): every row of
cells is a fibre whose left/right connections are FML intercalated discs, two
per cell exactly as in the 1-D cable the networks were trained on, and the
up/down connections between neighbouring fibres are plain gap-junction
resistors (``lat_a``/``lat_b`` pairs, conductance set in the solver).  The
narrow/wide classes then apply to the disc (x) junctions only.

Boundary
--------
Every cell face that has no neighbour and is not a lateral resistor face is
closed by one active terminal-disc patch, the boundary condition of the ends
of the 1-D cable (the terminal-disc load of the cell equation, see
``solver.TissueSolver._micro``).  In the 4-connected sheet corner cells
therefore carry two patches; in the fibre lattice only the two fibre ends carry
a patch (the top/bottom faces are lateral membrane, already in the axial
compartment).  ``boundary_faces="x-ends"`` restricts the patches to the left
face of the first column and the right face of the last column, which for a
``n x 1`` strip is the 1-D cable (``build_cable``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

FACE_LEFT, FACE_RIGHT, FACE_DOWN, FACE_UP = 0, 1, 2, 3
FACE_NAMES = ("left", "right", "down", "up")
ORIENT_X, ORIENT_Y = 0, 1


@dataclass(frozen=True)
class TissueGraph:
    nx: int
    ny: int
    cell_ix: np.ndarray            # (N,) column of every cell
    cell_iy: np.ndarray            # (N,) row of every cell
    in_circle: np.ndarray          # (N,) bool, narrow region membership
    junc_a: np.ndarray             # (nj,) lower-index cell of each junction
    junc_b: np.ndarray             # (nj,) higher-index cell of each junction
    junc_narrow: np.ndarray        # (nj,) bool, True -> narrow-cleft surrogate
    junc_orient: np.ndarray        # (nj,) ORIENT_X or ORIENT_Y
    bnd_owner: np.ndarray          # (nb,) cell that owns each boundary patch
    bnd_face: np.ndarray           # (nb,) FACE_* of each boundary patch
    stim_mask: np.ndarray          # (N,) bool, stimulated cells
    circle_center: tuple[float, float]
    circle_radius: float
    junction_rule: str
    stimulus: str
    lateral: str = "fml"           # "fml": up/down are FML junctions; "ohmic": gap-junction resistors
    lat_a: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))   # (nl,) lower cell of each resistor
    lat_b: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))   # (nl,) upper cell

    @property
    def n_lateral(self) -> int:
        return int(self.lat_a.size)

    # ---------------------------------------------------------------- sizes
    @property
    def n_cells(self) -> int:
        return int(self.nx * self.ny)

    @property
    def n_junctions(self) -> int:
        return int(self.junc_a.size)

    @property
    def n_wide(self) -> int:
        return int(np.count_nonzero(~self.junc_narrow))

    @property
    def n_narrow(self) -> int:
        return int(np.count_nonzero(self.junc_narrow))

    @property
    def n_boundary(self) -> int:
        return int(self.bnd_owner.size)

    # -------------------------------------------------------------- helpers
    def cell_index(self, ix: int, iy: int) -> int:
        if not (0 <= ix < self.nx and 0 <= iy < self.ny):
            raise IndexError(f"cell ({ix}, {iy}) outside a {self.nx} x {self.ny} sheet")
        return int(iy * self.nx + ix)

    def as_grid(self, values: np.ndarray) -> np.ndarray:
        """Reshape a per-cell array (..., N) to (..., ny, nx) for imshow."""
        values = np.asarray(values)
        return values.reshape(values.shape[:-1] + (self.ny, self.nx))

    def junction_midpoints(self) -> np.ndarray:
        """(nj, 2) x/y position of every junction (cell units)."""
        ax, ay = self.cell_ix[self.junc_a] + 0.5, self.cell_iy[self.junc_a] + 0.5
        bx, by = self.cell_ix[self.junc_b] + 0.5, self.cell_iy[self.junc_b] + 0.5
        return np.stack((0.5 * (ax + bx), 0.5 * (ay + by)), axis=1)

    def describe(self) -> str:
        lines = [
            f"tissue          : {self.nx} x {self.ny} cells = {self.n_cells} cells, "
            + ("4-connected sheet, every connection an FML junction" if self.lateral == "fml" else
               f"fibre lattice: FML discs along x, {self.n_lateral} gap-junction resistors along y"),
            f"disc region     : centre {self.circle_center}, radius {self.circle_radius:g} cell units, "
            f"{int(self.in_circle.sum())} cells intersect it",
            f"FML junctions   : {self.n_junctions} total = {self.n_wide} outside + {self.n_narrow} disc "
            f"(rule: disc junction if {self.junction_rule} cells are in the disc)",
            f"boundary patches: {self.n_boundary} terminal-disc patches on the outer faces",
            f"stimulus        : {self.stimulus} -> {int(self.stim_mask.sum())} cells",
        ]
        return "\n".join(lines)


def cells_intersecting_circle(
    nx: int, ny: int, cx: float, cy: float, radius: float
) -> np.ndarray:
    """(N,) bool: does the unit square of each cell intersect the disc?"""
    iy, ix = np.divmod(np.arange(nx * ny), nx)
    # distance from the disc centre to the closed square [ix, ix+1] x [iy, iy+1]
    dx = np.maximum.reduce([ix - cx, cx - (ix + 1), np.zeros_like(ix, dtype=float)])
    dy = np.maximum.reduce([iy - cy, cy - (iy + 1), np.zeros_like(iy, dtype=float)])
    if radius <= 0.0:
        return np.zeros(nx * ny, dtype=bool)
    return dx * dx + dy * dy <= radius * radius + 1.0e-9


def stimulus_mask(
    nx: int, ny: int, stimulus: str, block: int = 3, center: Sequence[float] | None = None
) -> np.ndarray:
    """(N,) bool of stimulated cells.  ``corner`` and ``center`` are exactly
    ``block x block`` cells; ``center`` is centred on ``center`` (the disc
    centre, default the sheet centre)."""
    iy, ix = np.divmod(np.arange(nx * ny), nx)
    block = int(block)
    if block < 1:
        raise ValueError("stimulus block must be at least 1 cell")
    if stimulus == "left-edge":
        return ix == 0
    if stimulus == "bottom-edge":
        return iy == 0
    if stimulus == "corner":
        return (ix < block) & (iy < block)
    if stimulus == "center":
        cx, cy = (nx / 2.0, ny / 2.0) if center is None else (float(center[0]), float(center[1]))
        x0 = int(np.floor(cx - block / 2.0 + 0.5))
        y0 = int(np.floor(cy - block / 2.0 + 0.5))
        x0 = min(max(x0, 0), max(nx - block, 0))
        y0 = min(max(y0, 0), max(ny - block, 0))
        return (ix >= x0) & (ix < x0 + block) & (iy >= y0) & (iy < y0 + block)
    if stimulus == "cell0":
        return np.arange(nx * ny) == 0
    if stimulus == "none":
        return np.zeros(nx * ny, dtype=bool)
    raise ValueError(
        f"unknown stimulus {stimulus!r}; use left-edge, bottom-edge, corner, center, cell0 or none"
    )


def build_lattice(
    nx: int,
    ny: int,
    radius: float,
    center: Sequence[float] | None = None,
    junction_rule: str = "both",
    stimulus: str = "left-edge",
    stimulus_block: int = 3,
    boundary_faces: str = "all",
    lateral: str = "fml",
    band: Sequence[float] | None = None,
) -> TissueGraph:
    """Build the lattice, its two junction classes and boundary patches.

    ``band = (lo, hi)`` replaces the disc by a diagonal strip: the second region is the cells with
    lo <= column + row <= hi, parallel to the front of a wave paced at the corner (0, 0).  Such a wave must
    cross the strip to reach the far corner, as in a cable A | B | A.
    """
    nx, ny = int(nx), int(ny)
    if nx < 1 or ny < 1 or nx * ny < 2:
        raise ValueError("the sheet needs at least two cells")
    if junction_rule not in ("both", "either"):
        raise ValueError("junction_rule must be 'both' or 'either'")
    if boundary_faces not in ("all", "x-ends", "none"):
        raise ValueError("boundary_faces must be 'all', 'x-ends' or 'none'")
    if lateral not in ("fml", "ohmic"):
        raise ValueError("lateral must be 'fml' or 'ohmic'")
    if lateral == "ohmic" and nx < 2:
        raise ValueError("the fibre lattice needs at least two columns (one FML disc per fibre)")
    cx, cy = (nx / 2.0, ny / 2.0) if center is None else (float(center[0]), float(center[1]))
    n = nx * ny
    iy, ix = np.divmod(np.arange(n), nx)
    if band is not None:
        lo, hi = float(band[0]), float(band[1])
        if not lo <= hi:
            raise ValueError("band must be (lo, hi) with lo <= hi")
        in_circle = (ix + iy >= lo) & (ix + iy <= hi)
        cx, cy = float(ix[in_circle].mean() + 0.5), float(iy[in_circle].mean() + 0.5)
        radius = 0.0                                   # no disc outline
    else:
        in_circle = cells_intersecting_circle(nx, ny, cx, cy, float(radius))

    # junctions: all x-oriented first, then y-oriented (natural order), then
    # stably re-ordered so the wide ones form one contiguous block followed
    # by the narrow ones (the solver evaluates each class with its own network).
    # In the fibre lattice the y pairs are gap-junction resistors instead.
    a_list, b_list, orient = [], [], []
    lat_a_list, lat_b_list = [], []
    for row in range(ny):
        for col in range(nx - 1):
            a_list.append(row * nx + col)
            b_list.append(row * nx + col + 1)
            orient.append(ORIENT_X)
    for row in range(ny - 1):
        for col in range(nx):
            if lateral == "fml":
                a_list.append(row * nx + col)
                b_list.append((row + 1) * nx + col)
                orient.append(ORIENT_Y)
            else:
                lat_a_list.append(row * nx + col)
                lat_b_list.append((row + 1) * nx + col)
    junc_a = np.asarray(a_list, dtype=np.int64)
    junc_b = np.asarray(b_list, dtype=np.int64)
    junc_orient = np.asarray(orient, dtype=np.int64)
    if junction_rule == "both":
        narrow = in_circle[junc_a] & in_circle[junc_b]
    else:
        narrow = in_circle[junc_a] | in_circle[junc_b]
    order = np.argsort(narrow, kind="stable")          # False (wide) first
    junc_a, junc_b, junc_orient, narrow = junc_a[order], junc_b[order], junc_orient[order], narrow[order]

    # boundary patches: one per outer face
    owners, faces = [], []
    for cell in range(n):
        col, row = ix[cell], iy[cell]
        if boundary_faces == "none":
            continue
        if boundary_faces == "x-ends":
            if col == 0:
                owners.append(cell)
                faces.append(FACE_LEFT)
            if col == nx - 1:
                owners.append(cell)
                faces.append(FACE_RIGHT)
            continue
        if col == 0:
            owners.append(cell)
            faces.append(FACE_LEFT)
        if col == nx - 1:
            owners.append(cell)
            faces.append(FACE_RIGHT)
        if lateral == "fml":            # in the fibre lattice the top/bottom faces are lateral membrane
            if row == 0:
                owners.append(cell)
                faces.append(FACE_DOWN)
            if row == ny - 1:
                owners.append(cell)
                faces.append(FACE_UP)
    bnd_owner = np.asarray(owners, dtype=np.int64)
    bnd_face = np.asarray(faces, dtype=np.int64)

    return TissueGraph(
        nx=nx, ny=ny, cell_ix=ix, cell_iy=iy, in_circle=in_circle,
        junc_a=junc_a, junc_b=junc_b, junc_narrow=narrow, junc_orient=junc_orient,
        bnd_owner=bnd_owner, bnd_face=bnd_face,
        stim_mask=stimulus_mask(nx, ny, stimulus, stimulus_block, center=(cx, cy)),
        circle_center=(cx, cy), circle_radius=float(radius),
        junction_rule=junction_rule, stimulus=stimulus, lateral=lateral,
        lat_a=np.asarray(lat_a_list, dtype=np.int64), lat_b=np.asarray(lat_b_list, dtype=np.int64),
    )


def build_cable(n_cells: int, stimulus: str = "cell0", segment: Sequence[int] | None = None,
                stim_cells: int = 1) -> TissueGraph:
    """The 1-D cable as a degenerate ``n x 1`` sheet with one terminal patch at each end.

    ``segment = (lo, hi)``: cells lo <= i < hi form the second region (the junctions between two of its cells use
    the second network, as the junctions inside the disc of the sheet).  ``stimulus = "cell0"`` stimulates the
    first ``stim_cells`` cells (default 1).  Without a segment this is exactly the production 1-D cable (two
    terminal-disc patches; raw junction currents with ``cell.port_convention(2)``).
    """
    n_cells = int(n_cells)
    graph = build_lattice(n_cells, 1, radius=0.0, junction_rule="both", stimulus=stimulus, boundary_faces="x-ends")
    changes = {}
    if segment is not None:
        lo, hi = int(segment[0]), int(segment[1])
        if not 0 <= lo < hi <= n_cells:
            raise ValueError(f"segment must satisfy 0 <= lo < hi <= {n_cells}")
        in_seg = (graph.cell_ix >= lo) & (graph.cell_ix < hi)
        narrow = in_seg[graph.junc_a] & in_seg[graph.junc_b]
        order = np.argsort(narrow, kind="stable")          # wide block first, as the solver needs
        changes.update(in_circle=in_seg, junc_a=graph.junc_a[order], junc_b=graph.junc_b[order],
                       junc_orient=graph.junc_orient[order], junc_narrow=narrow[order],
                       circle_center=(0.5 * (lo + hi), 0.5))
    if stimulus == "cell0" and int(stim_cells) != 1:
        if not 1 <= int(stim_cells) <= n_cells:
            raise ValueError("stim_cells must lie in [1, n_cells]")
        changes["stim_mask"] = graph.cell_ix < int(stim_cells)
    if changes:
        from dataclasses import replace
        graph = replace(graph, **changes)
    return graph


def region_cells_on_boundary(graph) -> int:
    """Number of cells of the second region (``in_circle``) that own at least one terminal patch.

    The terminal patches of a sheet or block all get one area (that of the outside network's mesh), so a region
    whose cells reach the outer faces would close them with the wrong mesh's patch; ``fml_tissue.paths``
    refuses such a geometry when the two meshes' areas differ.  Works for 2-D and 3-D graphs.
    """
    owners = np.asarray(graph.bnd_owner, dtype=np.int64)
    if owners.size == 0:
        return 0
    region = np.asarray(graph.in_circle, dtype=bool)
    return int(np.unique(owners[region[owners]]).size)


def region_outline_segments(in_circle_grid: np.ndarray) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Line segments (cell units) separating narrow cells from wide cells."""
    grid = np.asarray(in_circle_grid, dtype=bool)
    ny, nx = grid.shape
    segments = []
    for iy in range(ny):
        for ix in range(nx):
            if not grid[iy, ix]:
                continue
            if ix == 0 or not grid[iy, ix - 1]:
                segments.append(((ix, iy), (ix, iy + 1)))
            if ix == nx - 1 or not grid[iy, ix + 1]:
                segments.append(((ix + 1, iy), (ix + 1, iy + 1)))
            if iy == 0 or not grid[iy - 1, ix]:
                segments.append(((ix, iy), (ix + 1, iy)))
            if iy == ny - 1 or not grid[iy + 1, ix]:
                segments.append(((ix, iy + 1), (ix + 1, iy + 1)))
    return segments
