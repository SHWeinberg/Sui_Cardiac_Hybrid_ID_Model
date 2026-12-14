"""The ORd11 cell: geometry, disc localisation of the currents, rest state, terminal-patch area, tissue physics.

Everything here is plain numbers (NumPy); nothing is integrated.  The values are those of the MATLAB model
that generated the training data (Part 1 of the repository), copied without change:

    Dataset_generation/config/default_config.m      disc share of INa (0.7) and of IK1, ICaL, INaK (0.2)
    Dataset_generation/models/setup_ionic_model.m   Ito, IKr, IKs on the disc by membrane area (2 Adisc / Atot)
    Dataset_generation/models/Initial_ORd11.m       the ORd11 rest state
    Dataset_generation/data/meshes/FEMDATA_<m>.mat  the terminal-patch area of each mesh
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# --------------------------------------------------------------------------- currents
# ORd11 current order of the parameter vector f_I (and of the ``iina`` ... keys of the kernel parameters)
CURRENT_NAMES = (
    "iina", "iinal", "iito", "iical", "iikr", "iiks", "iik1", "iinaca_i",
    "iinaca_ss", "iinak", "iikb", "iinab", "iicab", "iipca",
)
CURRENT_INDEX = {name: k for k, name in enumerate(CURRENT_NAMES)}

# Disc-facing share of each current (Dataset_generation/config/default_config.m: locINa 0.7, locIK1 / locICa /
# locINaK 0.2; Dataset_generation/models/setup_ionic_model.m: Ito, IKr, IKs by membrane area,
# locUniform = 2 Adisc / Atot); every other current stays on the lateral (axial) membrane.
LOC_INA, LOC_IK1, LOC_ICAL, LOC_INAK = 0.7, 0.2, 0.2, 0.2
_FIXED_DISC_FRACTIONS = {"iina": LOC_INA, "iik1": LOC_IK1, "iical": LOC_ICAL, "iinak": LOC_INAK}
_AREA_PROPORTIONAL_CURRENTS = ("iito", "iikr", "iiks")

# Terminal-patch area (um^2) of the six meshes in Dataset_generation/data/meshes/: sum(FEM_data.partition_surface)
# of FEMDATA_<m>.mat (100 partitions), stored as exact float64 values so that no MATLAB file is read at run time.
# A cable uses the value of its model's own mesh; a sheet or block uses the value of the outside network's mesh
# (fml_tissue.paths.boundary_area).
MESH_BOUNDARY_AREA_UM2 = {
    1: 30.675268414493686,
    10: 33.55480830373308,
    16: 33.17621756690813,
    31: 35.50210192799403,
    37: 34.941114580168055,
    46: 37.959908068352696,
}
# Default of TissuePhysics (the mesh-16 value); every driver passes the value of its own mesh.
BOUNDARY_AREA_UM2 = MESH_BOUNDARY_AREA_UM2[16]
BOUNDARY_AREA_SOURCE = "sum(FEM_data.partition_surface) of FEMDATA_16.mat (default)"


def boundary_area_um2(mesh: int) -> float:
    """Terminal-patch area (um^2) of mesh ``mesh``: sum(FEM_data.partition_surface) of FEMDATA_<mesh>.mat."""
    try:
        return MESH_BOUNDARY_AREA_UM2[int(mesh)]
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"no terminal-patch area for mesh {mesh!r}; known meshes: "
                         f"{sorted(MESH_BOUNDARY_AREA_UM2)}") from None


def boundary_area_source(mesh: int) -> str:
    """Text naming where ``boundary_area_um2(mesh)`` comes from."""
    return f"sum(FEM_data.partition_surface) of FEMDATA_{int(mesh)}.mat"


# ORd11 rest state (Initial_ORd11.m): V followed by the 40 other states (concentrations, gates, release fluxes,
# CaMKt) in the kernel's state order.  Initial_ORd11.m writes the vector as 1e2 * [...]; rest_state() forms the
# same product in float64.
_INITIAL_ORD11 = np.array([
    -0.879989146999539, 0.070944539841272, 0.070945359018008, 1.448320027716102, 1.448319784601420,
    0.000000851590737, 0.000000840540955, 0.016028979649317, 0.015570572412294, 0.000073463295678,
    0.006980036544213, 0.006979869883167, 0.006978935065780, 0.004548302689923, 0.006978307799113,
    0.000001883686661, 0.005011493681533, 0.002694910834916, 0.000010012992091, 0.009995539443664,
    0.005900573961157, 0.000005101890248, 0.009995539516859, 0.006425686271562, 0.000000000023424,
    0.009999999908676, 0.009093809723890, 0.009999999908675, 0.009998130840372, 0.009999751803949,
    0.000026423594695, 0.009999999908620, 0.009999999908648, 0.000000080785953, 0.004517981715199,
    0.002727141574241, 0.000001929116438, 0.009967605243606, 0.000000002422481, 0.000000003026518,
    0.000122276951936,
])
NUM_STATES = 40                 # non-voltage ORd11 states per compartment


def rest_state() -> np.ndarray:
    """(41,) float64 rest state: V (mV) and the 40 ORd11 states."""
    return 1e2 * _INITIAL_ORD11


# --------------------------------------------------------------------------- geometry
@dataclass(frozen=True)
class CellGeometry:
    """Cylindrical cell of length L and radius r (ORd11 units: um, uF)."""

    length_um: float = 100.0
    radius_um: float = 11.0
    cm_density_uf_per_um2: float = 1.0e-8

    @property
    def axial_area_um2(self) -> float:
        return 2.0 * math.pi * self.radius_um * self.length_um

    @property
    def disc_area_um2(self) -> float:
        return math.pi * self.radius_um ** 2

    @property
    def total_area_um2(self) -> float:
        return self.axial_area_um2 + 2.0 * self.disc_area_um2

    @property
    def total_capacitance_uf(self) -> float:
        return self.total_area_um2 * self.cm_density_uf_per_um2

    @property
    def axial_capacitance_uf(self) -> float:
        return self.axial_area_um2 * self.cm_density_uf_per_um2


def build_disc_fractions(disc_area_um2: float, total_area_um2: float) -> list[float]:
    """Disc-localised share ``loc`` of each current, in CURRENT_NAMES order."""
    loc_uniform = 2.0 * disc_area_um2 / total_area_um2
    disc = [0.0] * len(CURRENT_NAMES)
    for name, value in _FIXED_DISC_FRACTIONS.items():
        disc[CURRENT_INDEX[name]] = value
    for name in _AREA_PROPORTIONAL_CURRENTS:
        disc[CURRENT_INDEX[name]] = loc_uniform
    return disc


def build_axial_f_i(disc_area_um2: float, total_area_um2: float) -> list[float]:
    """Lateral (axial) membrane share of each current, ``1 - loc``."""
    return [1.0 - d for d in build_disc_fractions(disc_area_um2, total_area_um2)]


# --------------------------------------------------------------------------- tissue physics
GGAP_MS = {"strong": 7.35e-4, "weak": 7.35e-5}       # gap-junction conductance (mS): strong D = 1, weak D = 0.1


@dataclass(frozen=True)
class TissuePhysics:
    """Physical configuration of the reduced cable / sheet / block (the values of the MATLAB model)."""

    length_um: float = 100.0
    radius_um: float = 11.0
    cm_density_uf_per_um2: float = 1.0e-8
    rho_myo_kohm_um: float = 1500.0
    boundary_area_um2: float = BOUNDARY_AREA_UM2
    terminal_boundary: bool = True
    # Disc-localised channel share of one terminal patch is loc / port_count.  2 = the 1-D cable value; a
    # connection that carries the share s of a full disc has port_count = 2 / s.
    boundary_port_count: float = 2
    # Multiplier on both currents of every junction before they enter the cells' KCL: the share of a full disc
    # that one connection carries (1 = raw network output, the 1-D contract; 1/2 on the sheet; 1/3 in the block).
    junction_scale: float = 1.0
    # Share of the gap-junction current of a connection.  None = the same as junction_scale (the whole network
    # output is scaled).  The FEM model with several ports per cell divides only the channels of a disc face by
    # the port count and keeps the full gap junction of every connection: junction_scale = 2 / ports with
    # gap_junction_scale = 1.  The gap-junction current is taken from the two outputs and the two voltages,
    #   g = ggap (V_A - V_B - (q_A - q_B) / gmyo),
    # the rest of each output is the membrane current of that disc face.
    gap_junction_scale: float | None = None
    # Extra factor on the whole junction current entering the KCL (after the two shares); the networks' own
    # input history keeps their raw outputs.  1 = unchanged.
    fml_output_scale: float = 1.0
    gap_junction_ms: float = 7.35e-5          # used only for a checkpoint whose name gives no coupling class
    # The lateral membrane carries 1 - axial_disc_scale * loc of each current (1 = the reference).
    axial_disc_scale: float = 1.0

    @property
    def geometry(self) -> CellGeometry:
        return CellGeometry(self.length_um, self.radius_um, self.cm_density_uf_per_um2)

    @property
    def axial_capacitance_uf(self) -> float:
        return self.geometry.axial_capacitance_uf

    @property
    def boundary_capacitance_uf(self) -> float:
        return float(self.boundary_area_um2) * self.cm_density_uf_per_um2

    @property
    def gmyo_ms(self) -> float:
        """Myoplasmic conductance of half a cell (cell centre to disc)."""
        rmyo_kohm = self.rho_myo_kohm_um * (self.length_um / 2.0) / (math.pi * self.radius_um ** 2)
        return 1.0 / rmyo_kohm

    def disc_fractions(self) -> np.ndarray:
        g = self.geometry
        return np.asarray(build_disc_fractions(g.disc_area_um2, g.total_area_um2), dtype=np.float64)

    def axial_f_i(self) -> np.ndarray:
        if self.axial_disc_scale == 1.0:              # the reference expression, bit for bit
            g = self.geometry
            return np.asarray(build_axial_f_i(g.disc_area_um2, g.total_area_um2), dtype=np.float64)
        f = 1.0 - float(self.axial_disc_scale) * self.disc_fractions()
        if np.any(f < 0.0):
            raise ValueError("axial_disc_scale is too large: the lateral membrane would carry a negative share "
                             f"of a current (smallest share {f.min():.3f})")
        return f

    def boundary_f_i(self, cell_port_count: float | None = None) -> np.ndarray:
        ports = float(self.boundary_port_count if cell_port_count is None else cell_port_count)
        if ports <= 0:
            raise ValueError("boundary_port_count must be positive")
        return np.asarray([d / ports for d in self.disc_fractions()], dtype=np.float64)

    def channel_budget(self, connections: int = 4) -> dict:
        """Share of a cell's channels on the lateral membrane and on its discs, per current (interior cell)."""
        disc = self.disc_fractions()
        per_connection = float(self.junction_scale) * disc / 2.0        # one side of a full disc holds loc / 2
        axial = self.axial_f_i()
        return {"axial": axial, "discs": connections * per_connection, "total": axial + connections * per_connection}


def port_convention(ports: int, disc_fraction: float | None = None, gap_junction_share: float | None = 1.0,
                    **physics_kwargs) -> TissuePhysics:
    """The FEM port convention for a lattice with ``ports`` connections per interior cell.

    Every connection carries the share ``s = 2 / ports`` of a full disc (unless ``disc_fraction`` is given), so an
    interior cell owns the channels of exactly two discs, like a cable cell; every terminal patch carries
    ``loc * s / 2``; the gap junction of every connection is kept whole (``gap_junction_share = 1``).
    ports = 2 (cable): s = 1, the 1-D contract.  ports = 4 (sheet): s = 1/2.  ports = 6 (block): s = 1/3.
    """
    s = 2.0 / float(ports) if disc_fraction is None else float(disc_fraction)
    if not 0.0 < s <= 1.0:
        raise ValueError("the disc share per connection must lie in (0, 1]")
    return TissuePhysics(boundary_port_count=2.0 / s, junction_scale=s, gap_junction_scale=gap_junction_share,
                         **physics_kwargs)
