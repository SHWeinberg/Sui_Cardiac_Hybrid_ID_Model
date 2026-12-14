"""Lattice geometry of the 3-D tissue (the 6-neighbour extension of ``geometry2d.py``).

A ``nx`` x ``ny`` x ``nz`` Cartesian block of cells.  Cell ``(ix, iy, iz)`` occupies the unit cube
``[ix, ix+1] x [iy, iy+1] x [iz, iz+1]`` (cell units) and has flat index ``(iz * ny + iy) * nx + ix``;
for ``nz = 1`` this is the 2-D index ``iy * nx + ix``.  Every cell is joined to its six face neighbours;
each connection is one FML junction (an intercalated-disc cleft) with two predicted currents, one into
each cell, exactly as the four connections of a cell of the 2-D sheet.

Region rule
-----------
An ellipsoid with semi-axes ``(ax, ay, az)`` (cell units) centred on ``center`` (default: the centre of
the block).  A cell belongs to the second region ("narrow" in the solver's vocabulary) when its cube
intersects the ellipsoid.  Scaling every axis by its semi-axis maps the ellipsoid to the unit sphere and
the cube to an axis-aligned box, so the test is exact: distance from the origin to the scaled box <= 1.
With ``ax = ay = r`` and ``nz = 1`` it is the circle test of the 2-D sheet.  A junction is narrow when
both of its cells are in the region (``junction_rule="both"``) or one is enough (``"either"``).

Junction order
--------------
x junctions first, then y, then z, each in the natural cell order, then stably partitioned into one wide
block followed by one narrow block (the solver evaluates each class with its own network).  For ``nz = 1``
the arrays equal those of ``geometry2d.build_lattice`` (``check_against_2d``).

Boundary
--------
Every cell face without a neighbour is closed by one active terminal-disc patch, as on the 2-D sheet;
``boundary_faces="xy"`` leaves the two z faces open (the 2-D sheet as a one-cell-thick block).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

FACE_LEFT, FACE_RIGHT, FACE_DOWN, FACE_UP, FACE_BACK, FACE_FRONT = 0, 1, 2, 3, 4, 5
FACE_NAMES = ("x-", "x+", "y-", "y+", "z-", "z+")
ORIENT_X, ORIENT_Y, ORIENT_Z = 0, 1, 2
STIMULI = ("left-face", "left-edge", "corner", "block", "cell0", "none")


@dataclass(frozen=True)
class TissueGraph3D:
    nx: int
    ny: int
    nz: int
    cell_ix: np.ndarray            # (N,) x index of every cell
    cell_iy: np.ndarray            # (N,) y index
    cell_iz: np.ndarray            # (N,) z index
    in_circle: np.ndarray          # (N,) bool, membership of the ellipsoid region (the field name of the 2-D graph)
    junc_a: np.ndarray             # (nj,) lower-index cell of each junction
    junc_b: np.ndarray             # (nj,) higher-index cell
    junc_narrow: np.ndarray        # (nj,) bool, True -> second-region checkpoint
    junc_orient: np.ndarray        # (nj,) ORIENT_X, ORIENT_Y or ORIENT_Z
    bnd_owner: np.ndarray          # (nb,) cell that owns each boundary patch
    bnd_face: np.ndarray           # (nb,) FACE_* of each patch
    stim_mask: np.ndarray          # (N,) bool, stimulated cells
    center: tuple[float, float, float]
    semi_axes: tuple[float, float, float]
    junction_rule: str
    stimulus: str
    boundary_faces: str = "all"
    lateral: str = "fml"           # every connection is an FML junction (no ohmic lateral resistors in 3-D)
    lat_a: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    lat_b: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    # ------------------------------------------------------------- sizes
    @property
    def n_lateral(self) -> int:
        return int(self.lat_a.size)

    @property
    def n_cells(self) -> int:
        return int(self.nx * self.ny * self.nz)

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

    @property
    def ports_per_cell(self) -> int:
        """Connections of an interior cell (2 per axis that has more than one cell)."""
        return 2 * sum(int(n > 1) for n in (self.nx, self.ny, self.nz))

    # ----------------------------------------------- compatibility with 2-D code
    @property
    def circle_center(self) -> tuple[float, float, float]:
        return self.center

    @property
    def circle_radius(self) -> float:
        return float(max(self.semi_axes))

    # ------------------------------------------------------------ helpers
    def cell_index(self, ix: int, iy: int, iz: int = 0) -> int:
        if not (0 <= ix < self.nx and 0 <= iy < self.ny and 0 <= iz < self.nz):
            raise IndexError(f"cell ({ix}, {iy}, {iz}) outside a {self.nx} x {self.ny} x {self.nz} block")
        return int((iz * self.ny + iy) * self.nx + ix)

    def as_grid(self, values: np.ndarray) -> np.ndarray:
        """Reshape a per-cell array (..., N) to (..., nz, ny, nx)."""
        values = np.asarray(values)
        return values.reshape(values.shape[:-1] + (self.nz, self.ny, self.nx))

    def describe(self) -> str:
        n_by_axis = np.bincount(self.junc_orient, minlength=3)
        return "\n".join([
            f"tissue          : {self.nx} x {self.ny} x {self.nz} cells = {self.n_cells} cells, 6-connected block, "
            "every connection an FML junction",
            f"second region   : ellipsoid centre {tuple(round(c, 3) for c in self.center)}, semi-axes "
            f"{tuple(self.semi_axes)} cell units, {int(self.in_circle.sum())} cells intersect it",
            f"FML junctions   : {self.n_junctions} total = {self.n_wide} outside + {self.n_narrow} inside "
            f"(rule: inside if {self.junction_rule} cells are in the ellipsoid); x {n_by_axis[0]}, "
            f"y {n_by_axis[1]}, z {n_by_axis[2]}",
            f"boundary patches: {self.n_boundary} terminal-disc patches on the outer faces ({self.boundary_faces})",
            f"stimulus        : {self.stimulus} -> {int(self.stim_mask.sum())} cells",
        ])


def cells_intersecting_ellipsoid(nx: int, ny: int, nz: int, center: Sequence[float],
                                 semi_axes: Sequence[float]) -> np.ndarray:
    """(N,) bool: does the unit cube of each cell intersect the ellipsoid?"""
    n = nx * ny * nz
    iz, rem = np.divmod(np.arange(n), nx * ny)
    iy, ix = np.divmod(rem, nx)
    ax, ay, az = (float(s) for s in semi_axes)
    if min(ax, ay, az) <= 0.0:
        return np.zeros(n, dtype=bool)
    cx, cy, cz = (float(c) for c in center)
    zero = np.zeros(n)
    dx = np.maximum.reduce([ix - cx, cx - (ix + 1), zero]) / ax
    dy = np.maximum.reduce([iy - cy, cy - (iy + 1), zero]) / ay
    dz = np.maximum.reduce([iz - cz, cz - (iz + 1), zero]) / az
    return dx * dx + dy * dy + dz * dz <= 1.0 + 1.0e-12


def stimulus_mask(nx: int, ny: int, nz: int, stimulus: str, block: int = 3,
                  stim_center: Sequence[float] | None = None) -> np.ndarray:
    """(N,) bool of stimulated cells.  ``left-face`` (alias ``left-edge``) = the whole x = 0 face
    (ny x nz cells), ``corner`` = a block^3 cube at the origin, ``block`` = a block^3 cube centred on
    ``stim_center`` (default the centre of the tissue)."""
    n = nx * ny * nz
    iz, rem = np.divmod(np.arange(n), nx * ny)
    iy, ix = np.divmod(rem, nx)
    block = int(block)
    if block < 1:
        raise ValueError("stimulus block must be at least 1 cell")
    if stimulus in ("left-face", "left-edge"):
        return ix == 0
    if stimulus == "corner":
        return (ix < block) & (iy < block) & (iz < block)
    if stimulus == "block":
        c = (nx / 2.0, ny / 2.0, nz / 2.0) if stim_center is None else tuple(float(x) for x in stim_center)
        lo = [min(max(int(np.floor(ci - block / 2.0 + 0.5)), 0), max(ni - block, 0))
              for ci, ni in zip(c, (nx, ny, nz), strict=True)]
        return ((ix >= lo[0]) & (ix < lo[0] + block) & (iy >= lo[1]) & (iy < lo[1] + block)
                & (iz >= lo[2]) & (iz < lo[2] + block))
    if stimulus == "cell0":
        return np.arange(n) == 0
    if stimulus == "none":
        return np.zeros(n, dtype=bool)
    raise ValueError(f"unknown stimulus {stimulus!r}; use one of {STIMULI}")


def build_lattice3d(
    nx: int,
    ny: int,
    nz: int,
    semi_axes: Sequence[float],
    center: Sequence[float] | None = None,
    junction_rule: str = "both",
    stimulus: str = "left-face",
    stimulus_block: int = 3,
    boundary_faces: str = "all",
    stim_center: Sequence[float] | None = None,
) -> TissueGraph3D:
    """Build the block, its two junction classes and its boundary patches (vectorised)."""
    nx, ny, nz = int(nx), int(ny), int(nz)
    if min(nx, ny, nz) < 1 or nx * ny * nz < 2:
        raise ValueError("the block needs at least two cells")
    if junction_rule not in ("both", "either"):
        raise ValueError("junction_rule must be 'both' or 'either'")
    if boundary_faces not in ("all", "xy", "none"):
        raise ValueError("boundary_faces must be 'all', 'xy' or 'none'")
    if len(semi_axes) != 3:
        raise ValueError("semi_axes must be (ax, ay, az)")
    cx, cy, cz = (nx / 2.0, ny / 2.0, nz / 2.0) if center is None else (float(c) for c in center)
    n = nx * ny * nz
    cell = np.arange(n, dtype=np.int64)
    iz, rem = np.divmod(cell, nx * ny)
    iy, ix = np.divmod(rem, nx)
    in_region = cells_intersecting_ellipsoid(nx, ny, nz, (cx, cy, cz), semi_axes)

    # junctions: x, then y, then z, each in natural cell order (cell index ascending)
    blocks = []
    for orient, has_next, stride in ((ORIENT_X, ix < nx - 1, 1), (ORIENT_Y, iy < ny - 1, nx),
                                     (ORIENT_Z, iz < nz - 1, nx * ny)):
        a = cell[has_next]
        blocks.append((a, a + stride, np.full(a.size, orient, dtype=np.int64)))
    junc_a = np.concatenate([b[0] for b in blocks])
    junc_b = np.concatenate([b[1] for b in blocks])
    junc_orient = np.concatenate([b[2] for b in blocks])
    if junction_rule == "both":
        narrow = in_region[junc_a] & in_region[junc_b]
    else:
        narrow = in_region[junc_a] | in_region[junc_b]
    order = np.argsort(narrow, kind="stable")          # False (outside) first
    junc_a, junc_b, junc_orient, narrow = junc_a[order], junc_b[order], junc_orient[order], narrow[order]

    # boundary patches: one per outer face, cell by cell, faces in the order x-, x+, y-, y+, z-, z+
    if boundary_faces == "none":
        bnd_owner = np.zeros(0, dtype=np.int64)
        bnd_face = np.zeros(0, dtype=np.int64)
    else:
        faces = [ix == 0, ix == nx - 1, iy == 0, iy == ny - 1]
        if boundary_faces == "all":
            faces += [iz == 0, iz == nz - 1]
        has = np.stack(faces, axis=1)                         # (N, n_faces)
        owner_idx, face_idx = np.nonzero(has)                 # row-major: cell order, then face order
        bnd_owner = owner_idx.astype(np.int64)
        bnd_face = face_idx.astype(np.int64)

    return TissueGraph3D(
        nx=nx, ny=ny, nz=nz, cell_ix=ix, cell_iy=iy, cell_iz=iz, in_circle=in_region,
        junc_a=junc_a, junc_b=junc_b, junc_narrow=narrow, junc_orient=junc_orient,
        bnd_owner=bnd_owner, bnd_face=bnd_face,
        stim_mask=stimulus_mask(nx, ny, nz, stimulus, stimulus_block, stim_center),
        center=(cx, cy, cz), semi_axes=tuple(float(s) for s in semi_axes),
        junction_rule=junction_rule, stimulus=stimulus, boundary_faces=boundary_faces,
    )


def region_cells_on_boundary(graph) -> int:
    """Number of cells of the ellipsoid region (``in_circle``) that own at least one terminal patch.

    The same definition as ``geometry2d.region_cells_on_boundary``: all patches of a block get the area of the
    outside network's mesh, so ``fml_tissue.paths`` refuses a region that reaches the outer faces when the two
    meshes' areas differ.
    """
    owners = np.asarray(graph.bnd_owner, dtype=np.int64)
    if owners.size == 0:
        return 0
    region = np.asarray(graph.in_circle, dtype=bool)
    return int(np.unique(owners[region[owners]]).size)


def cell_neighbour_tables(graph) -> dict:
    """Gather tables that replace the scatter-adds of the solver (used by the GPU engine).

    ``jq_idx[i, k]`` / ``jq_side[i, k]``: the k-th junction current entering cell i and the slot (0 = the
    cell is A, 1 = the cell is B), padded with -1.  Entries are ordered like the scatter-adds of
    ``TissueSolver._cell_q`` (all A entries in junction order, then all B entries), so a sequential sum
    reproduces its summation order.  ``patch_idx[i, k]``: the boundary patches of cell i, padded with -1.
    """
    n = graph.n_cells
    nj = graph.n_junctions
    j = np.arange(nj, dtype=np.int64)
    cells = np.concatenate((graph.junc_a, graph.junc_b))
    juncs = np.concatenate((j, j))
    sides = np.concatenate((np.zeros(nj, np.int64), np.ones(nj, np.int64)))
    key = np.lexsort((juncs, sides, cells))                   # by cell, then side, then junction
    cells, juncs, sides = cells[key], juncs[key], sides[key]
    counts = np.bincount(cells, minlength=n)
    width = int(counts.max()) if n else 0
    start = np.concatenate(([0], np.cumsum(counts)[:-1]))
    slot = np.arange(cells.size) - start[cells]
    jq_idx = np.full((n, width), -1, dtype=np.int64)
    jq_side = np.full((n, width), -1, dtype=np.int64)
    jq_idx[cells, slot] = juncs
    jq_side[cells, slot] = sides

    nb = graph.n_boundary
    pc = np.bincount(graph.bnd_owner, minlength=n) if nb else np.zeros(n, dtype=np.int64)
    pwidth = max(int(pc.max()) if nb else 0, 1)
    patch_idx = np.full((n, pwidth), -1, dtype=np.int64)
    if nb:
        order = np.argsort(graph.bnd_owner, kind="stable")
        owners = graph.bnd_owner[order]
        pstart = np.concatenate(([0], np.cumsum(pc)[:-1]))
        pslot = np.arange(nb) - pstart[owners]
        patch_idx[owners, pslot] = order
    return {"jq_idx": jq_idx, "jq_side": jq_side, "jq_count": counts, "patch_idx": patch_idx,
            "patch_count": pc}


def check_against_2d(nx: int = 30, ny: int = 20, radius: float = 6.0) -> None:
    """For nz = 1 the 3-D builder must give the arrays of ``geometry2d.build_lattice`` (raises otherwise)."""
    from fml_tissue.geometry2d import build_lattice

    g2 = build_lattice(nx, ny, radius, stimulus="left-edge")
    g3 = build_lattice3d(nx, ny, 1, (radius, radius, 1.0), stimulus="left-face", boundary_faces="xy")
    for name in ("junc_a", "junc_b", "junc_narrow", "junc_orient", "bnd_owner", "bnd_face", "stim_mask",
                 "in_circle", "cell_ix", "cell_iy"):
        a, b = np.asarray(getattr(g2, name)), np.asarray(getattr(g3, name))
        if a.shape != b.shape or not np.array_equal(a, b):
            raise AssertionError(f"nz = 1 differs from the 2-D lattice in {name}")
