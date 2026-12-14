"""JAX solver for ORd11 cells joined by FML junction surrogates (cable, sheet or block; the reference engine).

The ORd11 kernel (``ord11_jax.py``) and the FML network (``networks.fml_forward``) are used unchanged, everything
runs inside one compiled ``lax.scan`` per output frame, and the graph (cells, junctions, boundary patches) is
generic, so the same code integrates the 1-D cable, the 2-D sheet and the 3-D block.

Coupling schemes (the flow map is evaluated and committed on its trained clock ``H = dt_fml_ms``; the history is
frozen within a macro step):

* ``implicit`` -- the macro-endpoint solve (default): the endpoint voltage is the root of
                  R(v) = v - Psi(q_right(v)), found from the held-current predictor by linearized steps with the
                  direct sensitivity dPsi/dq = -(w/C) Sigma and the network's 2-column voltage Jacobian, a
                  backtracking line search on ||R||_2 and a Picard-relaxation fallback, to
                  ||R||_inf < coupling_tol_mv.  The availability inputs use the gates of the latest trial.
* ``explicit`` -- one predictor-corrector pass: the predictor integrates the interval with the committed current
                  q_left held, the networks at the predicted state give the endpoint current q_hat, and the
                  corrector integrates the interval again with the ramp q_left -> q_hat.  When the corrector moves
                  any cell voltage by more than ``max_corrector_mv`` from the predictor, the predictor is kept.
                  Two integrations and two network evaluations per step.

Both schemes commit the current q_right of the accepted endpoint state (``_q_right``).  With the FEM port
convention of sheets and blocks (``cell.port_convention``: disc share 2 / ports per connection, the whole gap
junction kept) it is the network output plus the extra gap-junction share ``gj_extra * [g, -g]``, and the optional
plateau envelope adds an ohmic current for the voltage difference beyond ``dv_envelope_mv``.  The implicit scheme
solves with both terms and their exact voltage derivatives (``_jac_eff``); both schemes decide the envelope mask
once per step, at the endpoint of the held-current predictor.  With the 1-D contract (``port_convention(2)``:
gj_extra = 0, envelope off) neither term exists at trace time.

Electrical micro-grid: inside a macro interval the ORd11/voltage step is ``h = dt_fine_ms`` during the
``fine_window_ms`` after every stimulus (``adaptive_dt``) and ``H`` otherwise; without ``adaptive_dt`` h is used
over the whole cycle.  Voltage update per cell: forward Euler on the axial membrane,

    V+ = V - (h / C_ax) * (Iion + sum_j Icleft_j + boundary_load),

with ORd11 gates by Rush-Larsen / concentrations by forward Euler inside the kernel, ``f_I = 1 - loc`` on the
axial membrane, and every outer face closed by an active terminal-disc patch (``f_I = loc / port_count``,
capacitance ``boundary_area_um2 * Cm``, myoplasmic conductance ``gmyo``) that is eliminated implicitly
(``_micro``).

Two FML networks are used at once (each one checkpoint or the merged network of an ensemble): the *wide*
(outside) network for the wide junctions and the *narrow* (inside) network for the narrow junctions; junctions
are stored wide-block-first so each network sees one contiguous batch.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

from fml_tissue import ord11_jax as OJ  # noqa: E402
from fml_tissue.cell import CURRENT_NAMES, TissuePhysics, rest_state  # noqa: E402
from fml_tissue.geometry2d import TissueGraph  # noqa: E402
from fml_tissue.networks import GATE_SCALE, NUM_QOI, FMLModel, fml_forward  # noqa: E402

# -------------------------------------------------------------------- result
@dataclass
class TissueRunResult:
    frame_time_ms: np.ndarray        # (F+1,)
    frame_voltage_mv: np.ndarray     # (F+1, N)
    frame_boundary_mv: np.ndarray    # (F+1, nb)
    cleft_frame_index: np.ndarray    # (Fq,) indices into the frame arrays
    cleft_frame_ua: np.ndarray       # (Fq, nj, 2) float32 committed junction currents
    step_time_ms: np.ndarray         # (K,)
    step_fine: np.ndarray            # (K,) bool, micro-step h = dt_fine (else H)
    probe_cells: np.ndarray          # (P,)
    probe_voltage_mv: np.ndarray     # (K, P)
    step_vmin_mv: np.ndarray         # (K,)
    step_vmax_mv: np.ndarray         # (K,)
    step_residual_mv: np.ndarray     # (K,) implicit: endpoint residual ||R||_inf; explicit: correction max|v_c - v_p|
    step_iters: np.ndarray           # (K,) int, trials per macro step (implicit) else 1
    step_converged: np.ndarray       # (K,) bool; implicit: solve converged; explicit: corrector accepted
    step_commit_mismatch_ua: np.ndarray  # (K,) implicit: max |q_commit - q_right|; explicit: 0
    step_n_lead_B: np.ndarray        # (K,) junctions currently evaluated with cell B leading
    final_lead_B: np.ndarray         # (nj,) bool
    activation_ms: np.ndarray        # (nbeats, N), -1 = never crossed
    final_voltage_mv: np.ndarray
    final_boundary_mv: np.ndarray
    final_gating: np.ndarray
    compile_wall_s: float
    run_wall_s: float
    warnings: list
    diverged_at_ms: float | None = None   # set when the run was stopped early (on_divergence="stop")
    step_n_envelope: np.ndarray | None = None   # (K,) junctions whose inputs the plateau envelope changed
    # record_cells (opt-in): row 0 is t = 0, row k is the endpoint of macro step k (step_time_ms[k - 1])
    record_cells: np.ndarray | None = None       # (R,) the recorded cells
    record_junctions: np.ndarray | None = None   # (J, 2) cells [A, B] of the junctions that touch them
    record_iion_ua: np.ndarray | None = None     # (K+1, R) ionic current without the stimulus, uA, outward positive
    record_currents_ua: np.ndarray | None = None  # (K+1, R, 14) the currents of CURRENT_NAMES, uA
    record_cleft_ua: np.ndarray | None = None    # (K+1, J, 2) committed cleft currents [A's disc, B's disc], uA (the
    #                                              network output; it enters the KCL times kcl_scale, 1 on a cable)
    record_patch_ua: np.ndarray | None = None    # (K+1, R) current into the cell's terminal patches, uA (0: no patch)


# -------------------------------------------------------------------- solver
class TissueSolver:
    """Compile and run the coupled ORd11 + FML tissue (cable, sheet or block)."""

    def __init__(
        self,
        graph: TissueGraph,
        wide: FMLModel,
        narrow: FMLModel,
        physics: TissuePhysics,
        *,
        bcl_ms: float,
        nbeats: int,
        dt_fml_ms: float = 0.02,
        dt_fine_ms: float | None = None,
        adaptive_dt: bool = True,
        fine_window_ms: float = 50.0,
        scheme: str = "implicit",
        max_corrector_mv: float = 5.0,
        stim_amp: float = 50.0,
        stim_duration_ms: float = 2.0,
        voltage_floor_mv: float = -150.0,
        voltage_ceiling_mv: float = 150.0,
        plausible_floor_mv: float = -100.0,
        plausible_ceiling_mv: float = 60.0,
        activation_threshold_mv: float = 0.0,
        probe_cells=(),
        frame_every_ms: float = 1.0,
        subtract_rest_bias: bool = False,
        input_clamp_mv: tuple[float, float] | None = None,
        fail_on_bounds: bool = True,
        coupling_iters: int = 300,
        coupling_tol_mv: float = 1.0e-3,
        coupling_relax: float = 0.5,
        coupling_min_relax: float = 1.0e-3,
        line_search_max: int = 10,
        fail_on_nonconvergence: bool = True,
        linear_solver: str = "auto",
        g_lat_ms: float = 0.0,
        orientation: str = "leading",
        orientation_threshold_mv: float = -80.0,
        orientation_tie_mv: float = 1.0e-6,
        na_availability_scale: float = 1.0,
        dv_envelope_mv: float | None = None,
        dv_envelope_hj: float = 0.5,
        dv_envelope_after_ms: float = 0.0,
        stop_pacing_after_beat: int | None = None,
        record_cells=None,
        stim_onsets_ms=None,
        total_ms: float | None = None,
    ) -> None:
        """``scheme``: "implicit" (default) or "explicit" (module docstring); ``max_corrector_mv``: trust radius of
        the explicit corrector.  ``stim_onsets_ms``: the stimulus onsets of a pacing protocol with changing cycle
        length (sorted, one per beat, ``nbeats`` of them, on the macro grid; the first at 0), with ``total_ms`` the
        length of the run (the last beat's window ends there).  None (default): ``nbeats`` stimuli every ``bcl_ms``.
        Beat ``b`` is the window from its onset to the next (the activation table, the fine window of the adaptive
        grid)."""
        if orientation not in ("leading", "fixed"):
            raise ValueError("orientation must be 'leading' or 'fixed'")
        # The networks see the sodium availability h j of the two cells.  A factor c < 1 presents a disc
        # on which the fraction c of the sodium channels is available (fewer channels on the disc).
        if not (0.0 <= float(na_availability_scale) <= 1.0):
            raise ValueError("na_availability_scale must lie in [0, 1]")
        self.na_availability_scale = float(na_availability_scale)
        if graph.n_lateral > 0 and float(g_lat_ms) < 0.0:
            raise ValueError("g_lat_ms must be non-negative")
        self.g_lat = float(g_lat_ms) if graph.n_lateral > 0 else 0.0
        self.orientation = orientation
        self.orientation_threshold_mv = float(orientation_threshold_mv)
        if float(orientation_tie_mv) < 0.0:
            raise ValueError("orientation_tie_mv must be non-negative")
        self.orientation_tie_mv = float(orientation_tie_mv)
        if scheme not in ("implicit", "explicit"):
            raise ValueError(f"scheme {scheme!r}: use 'implicit' or 'explicit'")
        if not float(max_corrector_mv) > 0.0:
            raise ValueError("max_corrector_mv must be positive")
        self.max_corrector_mv = float(max_corrector_mv)
        if coupling_iters <= 0 or line_search_max < 0:
            raise ValueError("coupling_iters must be positive and line_search_max >= 0")
        if not (0.0 < coupling_relax <= 1.0) or not (0.0 < coupling_min_relax <= coupling_relax):
            raise ValueError("coupling_relax in (0,1] and coupling_min_relax in (0, coupling_relax] are required")
        if coupling_tol_mv <= 0.0:
            raise ValueError("coupling_tol_mv must be positive")
        if linear_solver not in ("auto", "dense", "gmres"):
            raise ValueError("linear_solver must be auto, dense or gmres")
        self.coupling_iters, self.coupling_tol_mv = int(coupling_iters), float(coupling_tol_mv)
        self.coupling_relax, self.coupling_min_relax = float(coupling_relax), float(coupling_min_relax)
        self.line_search_max = int(line_search_max)
        self.fail_on_nonconvergence = bool(fail_on_nonconvergence)
        self.linear_solver = linear_solver
        if wide.history_length != narrow.history_length:
            raise ValueError("wide and narrow checkpoints use different history lengths")
        if bcl_ms <= 0 or nbeats <= 0 or dt_fml_ms <= 0:
            raise ValueError("bcl_ms, nbeats and dt_fml_ms must be positive")
        H = float(dt_fml_ms)
        h = H if dt_fine_ms is None else float(dt_fine_ms)
        if h <= 0.0 or H + 1.0e-12 < h:
            raise ValueError(f"dt_fine_ms={h:g} must lie in (0, DT_FML={H:g}]")
        substeps = H / h
        if not np.isclose(substeps, round(substeps), rtol=0.0, atol=1e-9):
            raise ValueError("dt_fine_ms must divide DT_FML (every macro endpoint lies on the micro-grid)")
        self.substeps = int(round(substeps))
        self.stim_onsets = None                       # uniform pacing: every stimulus bcl_ms after the previous
        shortest_cycle = float(bcl_ms)
        if stim_onsets_ms is not None:
            onsets = np.asarray(stim_onsets_ms, dtype=np.float64).reshape(-1)
            if onsets.size != int(nbeats):
                raise ValueError(f"stim_onsets_ms has {onsets.size} onsets, nbeats is {nbeats}")
            if onsets[0] != 0.0 or np.any(np.diff(onsets) <= 0.0):
                raise ValueError("stim_onsets_ms must start at 0 and increase")
            if total_ms is None or float(total_ms) <= float(onsets[-1]):
                raise ValueError("total_ms must be given and lie after the last stimulus onset")
            on_grid = onsets / H
            if not np.allclose(on_grid, np.round(on_grid), rtol=0.0, atol=1e-9):
                raise ValueError("every stimulus onset must be a multiple of DT_FML")
            self.stim_onsets = jnp.asarray(onsets)
            self.stim_onsets_np = onsets
            shortest_cycle = float(np.diff(np.append(onsets, float(total_ms))).min())
            total_ms = float(total_ms)
        else:
            total_ms = float(bcl_ms) * int(nbeats)
            self.stim_onsets_np = np.arange(int(nbeats)) * float(bcl_ms)
        self.total_ms = total_ms
        if not (0.0 <= float(fine_window_ms) <= shortest_cycle):
            raise ValueError("fine_window_ms must lie in [0, the shortest cycle length]")
        n_steps = total_ms / H
        if not np.isclose(n_steps, round(n_steps), rtol=0.0, atol=1e-9):
            raise ValueError("BCL*NBEATS must be an integer multiple of DT_FML")
        spf = float(frame_every_ms) / H
        if not np.isclose(spf, round(spf), rtol=0.0, atol=1e-9) or round(spf) < 1:
            raise ValueError("frame_every_ms must be a positive integer multiple of DT_FML")
        self.n_steps = int(round(n_steps))
        self.steps_per_frame = int(round(spf))
        if self.n_steps % self.steps_per_frame != 0:
            raise ValueError("frame_every_ms must divide BCL*NBEATS")
        self.n_frames = self.n_steps // self.steps_per_frame
        self.adaptive_dt = bool(adaptive_dt) and self.substeps > 1
        self.fine_window_ms = float(fine_window_ms)
        if self.adaptive_dt:
            checks = [("fine_window_ms", self.fine_window_ms)]
            checks += ([("every stimulus onset", float(x)) for x in self.stim_onsets_np[1:]]
                       if self.stim_onsets is not None else [("bcl_ms", float(bcl_ms))])
            for name, value in checks:
                ratio = value / float(frame_every_ms)
                if not np.isclose(ratio, round(ratio), rtol=0.0, atol=1e-9):
                    raise ValueError(f"frame_every_ms must divide {name} so a frame never straddles the "
                                     "fine/coarse switch")

        self.graph, self.wide, self.narrow, self.physics = graph, wide, narrow, physics
        self.bcl_ms, self.nbeats = float(bcl_ms), int(nbeats)
        self.dt_fml_ms, self.dt_fine_ms, self.scheme = H, h, scheme
        self.stim_amp, self.stim_duration_ms = float(stim_amp), float(stim_duration_ms)
        self.voltage_floor_mv, self.voltage_ceiling_mv = float(voltage_floor_mv), float(voltage_ceiling_mv)
        self.plausible_floor_mv, self.plausible_ceiling_mv = float(plausible_floor_mv), float(plausible_ceiling_mv)
        self.activation_threshold_mv = float(activation_threshold_mv)
        self.subtract_rest_bias = bool(subtract_rest_bias)
        self.fail_on_bounds = bool(fail_on_bounds)
        # Input clamp: project the network's two voltage inputs onto [lo, hi]; the
        # committed Ctrl sample is the clamped one.  Off by default.
        self.input_clamp_mv = None
        # Plateau envelope of the networks' voltage inputs.  When the sodium channels of both cells of a
        # junction are inactivated (100 h j < dv_envelope_hj on both sides) the network sees the two
        # voltages moved symmetrically towards their mean so that they differ by at most dv_envelope_mv,
        # and the rest of the difference drives a plain ohmic gap-junction current (gap junction in series
        # with the two half-cells).  The training cables show only a few mV between neighbours in the
        # plateau; beyond that range a network can turn the junction current inward into the higher cell
        # (steep repolarisation gradients in sheets and blocks).  None = off.  Both schemes decide the mask
        # once per step, at the endpoint of the held-current predictor.
        if dv_envelope_mv is not None and not float(dv_envelope_mv) > 0.0:
            raise ValueError("dv_envelope_mv must be positive")
        self.dv_envelope_mv = None if dv_envelope_mv is None else float(dv_envelope_mv)
        self.dv_envelope_hj = float(dv_envelope_hj)
        # ... and only once both cells crossed 0 mV more than dv_envelope_after_ms ago, so that wavefronts
        # (decremental ones included) always see the raw voltages; a negative value drops this condition
        self.dv_envelope_after_ms = float(dv_envelope_after_ms)
        # Pacing stops after this many stimuli: from the frame that contains the next onset on, the frames
        # are integrated with the stimulus amplitude set to zero (the ionic kernel itself is unchanged).
        if stop_pacing_after_beat is not None and int(stop_pacing_after_beat) < 1:
            raise ValueError("stop_pacing_after_beat must be at least 1")
        self.stop_pacing_after_beat = None if stop_pacing_after_beat is None else int(stop_pacing_after_beat)
        if input_clamp_mv is not None:
            lo, hi = float(input_clamp_mv[0]), float(input_clamp_mv[1])
            if not lo < hi:
                raise ValueError("input_clamp_mv must be (lo, hi) with lo < hi")
            self.input_clamp_mv = (lo, hi)
        if float(physics.junction_scale) <= 0.0:
            raise ValueError("junction_scale must be positive")
        if not float(physics.fml_output_scale) > 0.0:
            raise ValueError("fml_output_scale must be positive")
        self.probe_cells = np.asarray(sorted(set(int(c) for c in probe_cells)), dtype=np.int64)
        if self.probe_cells.size == 0:
            self.probe_cells = np.asarray([0], dtype=np.int64)
        if self.probe_cells.min() < 0 or self.probe_cells.max() >= graph.n_cells:
            raise IndexError("probe cell outside the sheet")
        # opt-in current records (None: nothing is recorded and the traced step is unchanged)
        self.record_cells = None
        if record_cells is not None:
            cells = np.asarray(sorted(set(int(c) for c in record_cells)), dtype=np.int64)
            if cells.size == 0 or cells.min() < 0 or cells.max() >= graph.n_cells:
                raise IndexError("record_cells must be cells of the tissue")
            self.record_cells = cells
            touch = np.isin(graph.junc_a, cells) | np.isin(graph.junc_b, cells)
            self.rec_junc = np.nonzero(touch)[0]
            self.rec_idx = jnp.asarray(cells)

        self._build()

    # ------------------------------------------------------------ constants
    def _build(self) -> None:
        g, ph = self.graph, self.physics
        N, NB = g.n_cells, g.n_boundary
        self.use_boundary = bool(ph.terminal_boundary) and NB > 0
        NT = N + (NB if self.use_boundary else 0)
        self.N, self.NB, self.NT = N, (NB if self.use_boundary else 0), NT
        self.C = float(ph.axial_capacitance_uf)
        self.Cb = float(ph.boundary_capacitance_uf)
        self.gmyo = float(ph.gmyo_ms)
        self.junction_scale = float(ph.junction_scale)
        self.fml_output_scale = float(ph.fml_output_scale)
        # weight of the committed junction current in the cell equation
        self.kcl_scale = self.junction_scale * self.fml_output_scale
        # gap-junction conductance of every junction (wide junctions first): the value of the
        # checkpoint's coupling class when the checkpoint names one, else the value of the physics
        by_class = {"strong": 7.35e-4, "weak": 7.35e-5}
        self.ggap = jnp.concatenate((
            jnp.full((g.n_wide,), by_class.get(self.wide.gj_coupling, float(ph.gap_junction_ms))),
            jnp.full((g.n_narrow,), by_class.get(self.narrow.gj_coupling, float(ph.gap_junction_ms)))))
        gj = self.junction_scale if ph.gap_junction_scale is None else float(ph.gap_junction_scale)
        if gj < 0.0:
            raise ValueError("gap_junction_scale must not be negative")
        # the committed current is multiplied by junction_scale in the cell equation, so the
        # gap-junction part gets the additional weight gj / junction_scale - 1
        # (both schemes; the implicit scheme also differentiates it, see _jac_eff).  gj_extra is a Python float, so
        # with the 1-D contract (gj_extra = 0) the term is absent from the compiled step.
        self.gj_extra = gj / self.junction_scale - 1.0

        # ORd11 parameter dictionary for the combined [cells | patches] block;
        # one copy per micro-step size (dt is a compile-time constant).
        f_i = np.empty((14, NT), dtype=np.float64)
        f_i[:, :N] = ph.axial_f_i()[:, None]
        if self.NB:
            f_i[:, N:] = ph.boundary_f_i()[:, None]
        indstim = np.zeros(NT, dtype=np.float64)
        indstim[:N] = self.stim_amp * g.stim_mask.astype(np.float64)
        geo = ph.geometry
        base = {
            "N": int(NT), "L": geo.length_um, "r": geo.radius_um,
            "Ctot": geo.total_capacitance_uf, "f_I": jnp.asarray(f_i),
            "fSERCA": 1.0, "fRyR": 1.0, "ftauhL": 1.0, "fCaMKa": 1.0, "fIleak": 1.0,
            # the kernel stimulates while t mod bcl < stim_dur; with a protocol of changing cycle length the
            # kernel is given the time since the last stimulus onset (_stim_time) and a cycle it never completes
            "fJrel": 1.0, "celltype": 0, "bcl": float(self.bcl_ms) if self.stim_onsets is None else 1.0e9,
            "stim_dur": float(self.stim_duration_ms), "stim_amp": 1.0,
            "indstim": jnp.asarray(indstim),
        }
        for k, name in enumerate(CURRENT_NAMES):
            base[name] = k
        self.P_fine = dict(base, dt=float(self.dt_fine_ms))
        self.P_coarse = dict(base, dt=float(self.dt_fml_ms))
        self.S = jnp.concatenate((
            jnp.full((NT,), 140.0), jnp.full((NT,), 5.4), jnp.full((NT,), 1.8)))

        # ORd11 rest state (Initial_ORd11, float64)
        x0 = rest_state()                                                # (41,) V + 40 states
        self.rest_voltage_mv = float(x0[0])
        self.gating_rest = np.repeat(x0[1:, None], NT, axis=1).reshape(-1)   # state-major

        # graph arrays
        self.A = jnp.asarray(g.junc_a)
        self.B = jnp.asarray(g.junc_b)
        self.nw = g.n_wide
        self.n_lat = g.n_lateral
        self.LA = jnp.asarray(g.lat_a) if self.n_lat else jnp.zeros((0,), jnp.int64)
        self.LB = jnp.asarray(g.lat_b) if self.n_lat else jnp.zeros((0,), jnp.int64)
        if self.n_lat and self.g_lat > 0.0:
            # forward-Euler diffusion on the resistor graph is stable for
            # h g lambda_max(L) / C < 2 with lambda_max(L) <= 2 * max degree; the
            # largest micro-step is H whenever the adaptive coarse grid is used.
            lat_count = int(np.bincount(np.concatenate((g.lat_a, g.lat_b)), minlength=N).max())
            h_max = self.dt_fml_ms if self.adaptive_dt else self.dt_fine_ms
            margin = h_max * self.g_lat * 2.0 * lat_count / self.C
            if margin >= 2.0:
                raise ValueError(f"lateral coupling g_lat={self.g_lat:g} mS violates the forward-Euler stability "
                                 f"limit (h g 2n / C = {margin:.2f} >= 2 with h = {h_max:g} ms); reduce g_lat, "
                                 "or use --adaptive-dt false with a smaller dt_fine_ms")
            self.lateral_stability_margin = margin
        else:
            self.lateral_stability_margin = 0.0
        self.owner = jnp.asarray(g.bnd_owner[:self.NB]) if self.NB else jnp.zeros((0,), jnp.int64)
        self.nb_count = jnp.asarray(np.bincount(g.bnd_owner[:self.NB], minlength=N).astype(np.float64))
        self.probe_idx = jnp.asarray(self.probe_cells)

        self.hist = self.wide.history_length
        if self.linear_solver == "auto":
            # dense assembly + LU for small tissues; its cost grows like N^3, so matrix-free GMRES beyond 100 cells
            self.linear_solver = "dense" if N <= 100 else "gmres"
        self._rest_diagnostics()
        # fine-grid frame (h = dt_fine, `substeps` micro-steps per macro step)
        # and, when adaptive, a coarse-grid frame (h = H, one micro-step).
        self._run_frame_fine = jax.jit(self._make_run_frame(self.substeps, self.dt_fine_ms, self.P_fine))
        if self.adaptive_dt:
            self._run_frame_coarse = jax.jit(self._make_run_frame(1, self.dt_fml_ms, self.P_coarse))
        else:
            self._run_frame_coarse = self._run_frame_fine
        self._run_frame = self._run_frame_fine          # alias of the fine-grid frame function
        self.stop_frame = None
        if self.stop_pacing_after_beat is not None:
            frame_ms = self.steps_per_frame * self.dt_fml_ms
            k_off = self.stop_pacing_after_beat                        # onset of the first omitted stimulus
            onset = (float(self.stim_onsets_np[k_off]) if k_off < self.nbeats else self.total_ms) \
                if self.stim_onsets is not None else k_off * self.bcl_ms
            self.stop_frame = int(math.floor(onset / frame_ms + 1.0e-9))  # the frame holding that onset
            P_fine_off = dict(self.P_fine, stim_amp=0.0)
            P_coarse_off = dict(self.P_coarse, stim_amp=0.0)
            self._run_frame_fine_off = jax.jit(self._make_run_frame(self.substeps, self.dt_fine_ms, P_fine_off))
            self._run_frame_coarse_off = (jax.jit(self._make_run_frame(1, self.dt_fml_ms, P_coarse_off))
                                          if self.adaptive_dt else self._run_frame_fine_off)

    def _frame_function(self, f: int):
        """Compiled frame function for frame f (fine or coarse grid, paced or not)."""
        fine = self.frame_is_fine(f)
        if self.stop_frame is not None and f >= self.stop_frame:
            return self._run_frame_fine_off if fine else self._run_frame_coarse_off
        return self._run_frame_fine if fine else self._run_frame_coarse

    def advance(self, carry, f: int):
        """Integrate frame ``f`` (``steps_per_frame`` macro steps) from ``carry``: (carry, per-step probes)."""
        return self._frame_function(f)(carry, jnp.int64(f * self.steps_per_frame))

    # ------------------------------------------------------- network pieces
    def _hj(self, G):
        NT, N = self.NT, self.N
        hf = G[9 * NT: 9 * NT + N]
        hs = G[10 * NT: 10 * NT + N]
        j = G[11 * NT: 11 * NT + N]
        hj = (0.99 * hf + 0.01 * hs) * j * GATE_SCALE
        if self.na_availability_scale != 1.0:
            hj = self.na_availability_scale * hj
        return hj

    # ------------------------------------------------ junction orientation
    # The networks were trained on cables paced at cell 0, so at every junction
    # the LEFT cell always activated first.  The physical junction is symmetric
    # under swapping its two cells, so each junction is evaluated with its
    # leading cell in the network's "left" slot: ``lead_B[j]`` is True when cell
    # B (right/upper) led the latest activation.  Histories are stored in the
    # network's orientation and swapped when the flag flips.  The decision is
    # taken as soon as either cell leaves rest (default threshold -80 mV, a few
    # mV above the -88 mV resting potential), so that the history window of a
    # slowly depolarised cell is not evaluated in the wrong orientation.
    # Two cells that leave rest together (a wavefront parallel to the junction,
    # e.g. inside a stimulated column) have no leading cell: their voltages are
    # equal by symmetry and ``vB > vA`` would be decided by the last bit, so the
    # flag is changed only when the cells differ by more than
    # ``orientation_tie_mv`` (default 1e-6 mV, far above rounding).
    def _lead_inputs(self, v, G, lead_B, env=None):
        hj = self._hj(G)
        vA, vB = v[self.A], v[self.B]
        if self.input_clamp_mv is not None:
            lo, hi = self.input_clamp_mv
            vA, vB = jnp.clip(vA, lo, hi), jnp.clip(vB, lo, hi)
        v_lead = jnp.where(lead_B, vB, vA)
        v_trail = jnp.where(lead_B, vA, vB)
        hj_lead = jnp.where(lead_B, hj[self.B], hj[self.A])
        hj_trail = jnp.where(lead_B, hj[self.A], hj[self.B])
        if env is not None:
            plateau = env
            d = self.dv_envelope_mv
            mid, dv = 0.5 * (v_lead + v_trail), v_lead - v_trail
            dvc = jnp.clip(dv, -d, d)
            v_lead = jnp.where(plateau, mid + 0.5 * dvc, v_lead)
            v_trail = jnp.where(plateau, mid - 0.5 * dvc, v_trail)
        return v_lead, v_trail, hj_lead, hj_trail

    def _envelope_mask(self, v, G, act, t):
        """Junctions inside the plateau envelope at time t: sodium inactivated in both cells and both cells
        activated (0 mV crossing) more than dv_envelope_after_ms before t.  None when the envelope is off."""
        if self.dv_envelope_mv is None:
            return None
        hj = self._hj(G)
        if self.dv_envelope_after_ms < 0.0:                           # sodium inactivation alone
            return jnp.maximum(hj[self.A], hj[self.B]) < self.dv_envelope_hj
        last = jnp.max(act, axis=0)                                   # latest activation, -1 = never
        old = (last >= 0.0) & (t - last > self.dv_envelope_after_ms)
        return (jnp.maximum(hj[self.A], hj[self.B]) < self.dv_envelope_hj) & old[self.A] & old[self.B]

    def _envelope_active(self, v, env):
        """Number of junctions whose network inputs the plateau envelope changes."""
        if env is None:
            return jnp.int64(0)
        return jnp.sum(env & (jnp.abs(v[self.A] - v[self.B]) > self.dv_envelope_mv))

    def _envelope_current(self, v, env):
        """Ohmic current (cell orientation, weighted like the gap-junction share) of the voltage difference
        beyond the plateau envelope; zero where the envelope is not active."""
        vA, vB = v[self.A], v[self.B]
        if self.input_clamp_mv is not None:
            lo, hi = self.input_clamp_mv
            vA, vB = jnp.clip(vA, lo, hi), jnp.clip(vB, lo, hi)
        plateau = env
        dv = vA - vB
        excess = jnp.where(plateau, dv - jnp.clip(dv, -self.dv_envelope_mv, self.dv_envelope_mv), 0.0)
        g_series = 1.0 / (1.0 / self.ggap + 2.0 / self.gmyo)
        i = (1.0 + self.gj_extra) * g_series * excess          # from cell A to cell B
        return jnp.stack((i, -i), axis=1)

    def _ctrl_now(self, v, G, lead_B, env=None):
        v_lead, v_trail, hj_lead, hj_trail = self._lead_inputs(v, G, lead_B, env)
        return jnp.stack((v_lead, v_trail, hj_lead, hj_trail), axis=1)

    def _q_to_cells(self, q_net, lead_B):
        """Network output (lead, trail) -> (cell A, cell B)."""
        return jnp.where(lead_B[:, None], q_net[:, ::-1], q_net)

    def _orient(self, v0, lead_B, active_prev, qoi, ctrl):
        """Update the leading-cell flags at activation onsets; swap histories where a flag flips."""
        if self.orientation == "fixed":
            return lead_B, active_prev, qoi, ctrl
        thr = self.orientation_threshold_mv
        vA, vB = v0[self.A], v0[self.B]
        active = (vA > thr) | (vB > thr)
        onset = active & jnp.logical_not(active_prev)
        decided = onset & (jnp.abs(vB - vA) > self.orientation_tie_mv)
        new_lead = jnp.where(decided, vB > vA, lead_B)
        flip = new_lead != lead_B
        qoi = jnp.where(flip[:, None, None], qoi[:, ::-1, :], qoi)
        ctrl = jnp.where(flip[:, None, None], ctrl[:, jnp.asarray([1, 0, 3, 2]), :], ctrl)
        return new_lead, active, qoi, ctrl

    def _fml(self, qoi, ctrl, ctrl_now):
        """Wide network on the first block of junctions, narrow on the rest."""
        nw = self.nw
        parts = []
        if nw > 0:
            parts.append(fml_forward(qoi[:nw], ctrl[:nw], ctrl_now[:nw], self.wide.hidden, self.wide.out))
        if nw < self.graph.n_junctions:
            parts.append(fml_forward(qoi[nw:], ctrl[nw:], ctrl_now[nw:], self.narrow.hidden, self.narrow.out))
        q = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)
        if self.subtract_rest_bias:
            bias = jnp.concatenate((
                jnp.broadcast_to(jnp.asarray(self.wide.rest_bias), (nw, 2)),
                jnp.broadcast_to(jnp.asarray(self.narrow.rest_bias), (self.graph.n_junctions - nw, 2))))
            q = q - bias
        return q

    def _gap_junction_share(self, q, v):
        """Committed currents (cell orientation) with the gap-junction part weighted separately."""
        if self.gj_extra == 0.0:
            return q
        g = self.ggap * (v[self.A] - v[self.B] - (q[:, 0] - q[:, 1]) / self.gmyo)     # from cell A to cell B
        return q + self.gj_extra * jnp.stack((g, -g), axis=1)

    # ------------------------------------------------- committed current q_right and its voltage derivative
    # The current both schemes commit for an endpoint state (also q_hat of the explicit predictor and the trial
    # current of the implicit solve):
    #   q_right(v) = S(q_cells(c(v)), v) + E(v),
    # with c(v) the network inputs (inside the envelope mask m: mid +/- clip(vA - vB, -d, d) / 2), S the extra
    # gap-junction share (_gap_junction_share) and E the ohmic current beyond the envelope (_envelope_current).
    # The mask m is fixed for the whole step.  Both terms are Python-level branches: with gj_extra = 0 and the
    # envelope off, _q_right and _jac_eff return their argument unchanged and add no operation to the trace.
    def _q_right(self, q_cells, v, env):
        """Committed endpoint current q_right from the network output in cell orientation (both schemes)."""
        q = self._gap_junction_share(q_cells, v)
        if env is not None:
            q = q + self._envelope_current(v, env)
        return q

    def _clip_active(self, v, env):
        """(nj,) bool: junctions of the envelope mask whose voltage difference is clipped at v (|vA - vB| > d)."""
        vA, vB = v[self.A], v[self.B]
        if self.input_clamp_mv is not None:
            lo, hi = self.input_clamp_mv
            vA, vB = jnp.clip(vA, lo, hi), jnp.clip(vB, lo, hi)
        return env & (jnp.abs(vA - vB) > self.dv_envelope_mv)

    def _jac_eff(self, jac, v, env):
        """d q_right / d v per junction (cell orientation, ``jac[j, out, in]``) from the network's voltage Jacobian.

        ``jac`` = J_net, the network Jacobian at the (clipped) inputs c(v).  Where the clip is active the inputs
        depend on the mean voltage only, dc/dv = [[1/2, 1/2], [1/2, 1/2]], so J = J_net P has both input columns
        equal to the mean of J_net's two columns.  The gap-junction share adds
            gj_extra * ggap * [[ 1 - (J_AA - J_BA)/gmyo, -1 - (J_AB - J_BB)/gmyo],
                               [-1 + (J_AA - J_BA)/gmyo,  1 + (J_AB - J_BB)/gmyo]]
        (J_XY = d q_X / d v_Y of J), the envelope current (1 + gj_extra) gs [[1, -1], [-1, 1]] where the clip is
        active (gs = 1 / (1/ggap + 2/gmyo)).  The derivative of the optional input clamp (input_clamp_mv) is not
        included, as in the network Jacobian itself.  Returns ``jac`` itself when neither term exists.
        """
        if self.gj_extra == 0.0 and env is None:
            return jac
        if env is not None:
            clipped = self._clip_active(v, env)
            mean_in = 0.5 * (jac[:, :, 0] + jac[:, :, 1])                     # (nj, out)
            jac = jnp.where(clipped[:, None, None], jnp.stack((mean_in, mean_in), axis=2), jac)
        if self.gj_extra != 0.0:
            dq = (jac[:, 0, :] - jac[:, 1, :]) / self.gmyo                     # d (q_A - q_B) / d v_in, (nj, in)
            dg = self.ggap[:, None] * (jnp.asarray([1.0, -1.0])[None, :] - dq)  # d g / d v_in
            jac = jac + self.gj_extra * jnp.stack((dg, -dg), axis=1)
        if env is not None:
            g_series = 1.0 / (1.0 / self.ggap + 2.0 / self.gmyo)
            w = jnp.where(clipped, (1.0 + self.gj_extra) * g_series, 0.0)
            jac = jac + w[:, None, None] * jnp.asarray([[1.0, -1.0], [-1.0, 1.0]])[None, :, :]
        return jac

    def _cell_q(self, q):
        """Owner-side sum of the junction currents (cell orientation) entering each cell's KCL."""
        cell_q = jnp.zeros((self.N,)).at[self.A].add(q[:, 0]).at[self.B].add(q[:, 1])
        if self.kcl_scale != 1.0:
            cell_q = self.kcl_scale * cell_q
        return cell_q

    def _lateral_q(self, v):
        """Ohmic gap-junction current of the fibre lattice (outward-positive, per cell)."""
        if not self.n_lat or self.g_lat <= 0.0:
            return jnp.zeros((self.N,))
        i = self.g_lat * (v[self.LA] - v[self.LB])
        return jnp.zeros((self.N,)).at[self.LA].add(i).at[self.LB].add(-i)

    # ------------------------------------------------------------ implicit pieces
    def _fml_and_jac(self, qoi, ctrl, v, G, lead_B, env=None):
        """Network output and its 2-column voltage Jacobian per junction, in cell orientation.

        ``jac[j, out, in]`` = d q[j, out] / d (input voltage of cell in) of the same junction (in = 0: cell A,
        1: cell B), by forward-mode tangent propagation in the network's lead/trail orientation, mapped back.
        Evaluated at the network inputs of ``_lead_inputs`` (with the envelope mask ``env``: the clipped inputs).
        """
        v_lead, v_trail, hj_lead, hj_trail = self._lead_inputs(v, G, lead_B, env)
        nj = self.graph.n_junctions

        def f(vv):
            return self._fml(qoi, ctrl, jnp.stack((vv[:, 0], vv[:, 1], hj_lead, hj_trail), axis=1))

        vv = jnp.stack((v_lead, v_trail), axis=1)
        ones, zeros = jnp.ones((nj,)), jnp.zeros((nj,))
        q_net, d_lead = jax.jvp(f, (vv,), (jnp.stack((ones, zeros), axis=1),))
        _, d_trail = jax.jvp(f, (vv,), (jnp.stack((zeros, ones), axis=1),))
        jac_net = jnp.stack((d_lead, d_trail), axis=2)          # (nj, out[lead,trail], in[lead,trail])
        jac = jnp.where(lead_B[:, None, None], jac_net[:, ::-1, ::-1], jac_net)
        return self._q_to_cells(q_net, lead_B), q_net, jac

    def _linear_direction(self, jac, residual, weight_ms):
        """Solve (I + (w/C) Sigma dq/dv) delta = -residual (the linearized endpoint equation)."""
        c = weight_ms / self.C * self.kcl_scale
        A, B, N = self.A, self.B, self.N
        if self.linear_solver == "dense":
            M = (jnp.eye(N)
                 .at[A, A].add(c * jac[:, 0, 0]).at[A, B].add(c * jac[:, 0, 1])
                 .at[B, A].add(c * jac[:, 1, 0]).at[B, B].add(c * jac[:, 1, 1]))
            return jnp.linalg.solve(M, -residual)
        from jax.scipy.sparse.linalg import gmres

        def matvec(x):
            xa, xb = x[A], x[B]
            y = jnp.zeros((N,)).at[A].add(c * (jac[:, 0, 0] * xa + jac[:, 0, 1] * xb))
            y = y.at[B].add(c * (jac[:, 1, 0] * xa + jac[:, 1, 1] * xb))
            return x + y

        delta, _ = gmres(matvec, -residual, tol=1.0e-12, atol=0.0, restart=30, maxiter=20,
                         solve_method="batched")
        return delta

    def _macro_implicit(self, v0, vb0, G0, qoi, ctrl, q_left, t0, nsub, h, P, lead_B, act, t1):
        """One implicit macro step (the macro-endpoint solve), started from the held-current predictor.

        Returns (v, vb, G, ctrl_now, q_net, q_commit, residual, trials, converged, commit mismatch, env).  ``env``
        is the plateau-envelope mask (None when off), decided once at the predictor endpoint with the activation
        times ``act`` before the step, and kept for every trial, the line search and the commit.
        """
        tol, iters_max = self.coupling_tol_mv, self.coupling_iters
        weight_ms = h * (nsub + 1) / 2.0                     # sum_r dt_r * alpha_r
        ls_max = self.line_search_max

        def integrate(q_right):
            return self._integrate(v0, vb0, G0, q_left, q_right, t0, nsub, h, P)

        def trial(v_guess, G_latest):
            q_t, _, jac = self._fml_and_jac(qoi, ctrl, v_guess, G_latest, lead_B, env)
            q_t = self._q_right(q_t, v_guess, env)
            jac = self._jac_eff(jac, v_guess, env)
            v_t, vb_t, G_t = integrate(q_t)
            r = v_guess - v_t
            return q_t, jac, v_t, vb_t, G_t, r, jnp.max(jnp.abs(r)), jnp.linalg.norm(r)

        # held-current predictor: its endpoint is the first guess; the first trial takes h j from the start gates G0
        v_guess, _, G_p = integrate(q_left)
        env = self._envelope_mask(v_guess, G_p, act, t1)     # fixed for the whole step; None when off
        q_t, jac, v_t, vb_t, G_t, r, max_r, norm_r = trial(v_guess, G0)
        state = dict(
            it=jnp.int32(1), v_guess=v_guess, G_latest=G_t, relax=jnp.float64(self.coupling_relax),
            prev_res=jnp.float64(jnp.inf), converged=max_r < tol,
            v_acc=v_t, vb_acc=vb_t, q_acc=q_t, jac=jac, r=r, max_r=max_r, norm_r=norm_r,
        )

        def cond(s):
            # it > iters_max marks "line search after the last allowed trial done"
            return jnp.logical_and(jnp.logical_not(s["converged"]), s["it"] <= iters_max)

        def body(s):
            delta = self._linear_direction(s["jac"], s["r"], weight_ms)
            finite = jnp.all(jnp.isfinite(delta))
            delta = jnp.where(finite, delta, 0.0)

            # backtracking line search on ||R||_2 (up to ls_max halvings)
            ls = dict(scale=jnp.float64(1.0), tries=jnp.int32(0), accepted=jnp.bool_(False),
                      v_guess=s["v_guess"], G_latest=s["G_latest"], v_acc=s["v_acc"], vb_acc=s["vb_acc"],
                      q_acc=s["q_acc"], r=s["r"], max_r=s["max_r"], norm_r=s["norm_r"])

            def ls_cond(st):
                return jnp.logical_and(jnp.logical_and(st["tries"] < ls_max, jnp.logical_not(st["accepted"])), finite)

            def ls_body(st):
                guess = s["v_guess"] + st["scale"] * delta
                q_l = self._q_right(
                    self._q_to_cells(self._fml(qoi, ctrl, self._ctrl_now(guess, st["G_latest"], lead_B, env)), lead_B),
                    guess, env)
                v_l, vb_l, G_l = integrate(q_l)
                r_l = guess - v_l
                norm_l = jnp.linalg.norm(r_l)
                ok = norm_l < st["norm_r"]

                def pick(a, b):
                    return jnp.where(ok, a, b)
                return dict(
                    scale=jnp.where(ok, st["scale"], 0.5 * st["scale"]), tries=st["tries"] + 1, accepted=ok,
                    v_guess=pick(guess, st["v_guess"]), G_latest=G_l,          # ionic state of the latest trial
                    v_acc=pick(v_l, st["v_acc"]), vb_acc=pick(vb_l, st["vb_acc"]), q_acc=pick(q_l, st["q_acc"]),
                    r=pick(r_l, st["r"]), max_r=jnp.where(ok, jnp.max(jnp.abs(r_l)), st["max_r"]),
                    norm_r=jnp.where(ok, norm_l, st["norm_r"]),
                )

            lsr = lax.while_loop(ls_cond, ls_body, ls)
            converged = lsr["max_r"] < tol
            # contractive (Picard) fallback when no line-search step was accepted
            relax = jnp.where(jnp.logical_and(jnp.logical_not(lsr["accepted"]), lsr["max_r"] > 0.95 * s["prev_res"]),
                              jnp.maximum(0.5 * s["relax"], self.coupling_min_relax), s["relax"])
            v_guess = jnp.where(lsr["accepted"], lsr["v_guess"], lsr["v_guess"] - relax * lsr["r"])
            prev_res = lsr["max_r"]

            # next trial at the updated guess (unless converged or out of iterations)
            do_trial = jnp.logical_and(jnp.logical_not(converged), s["it"] < iters_max)

            def new_trial(_):
                q_t, jac, v_t, vb_t, G_t, r, max_r, norm_r = trial(v_guess, lsr["G_latest"])
                return dict(it=s["it"] + 1, v_guess=v_guess, G_latest=G_t, relax=relax, prev_res=prev_res,
                            converged=max_r < tol, v_acc=v_t, vb_acc=vb_t, q_acc=q_t, jac=jac, r=r,
                            max_r=max_r, norm_r=norm_r)

            def keep(_):
                # converged in the line search, or the iteration budget is exhausted (sentinel it = max+1)
                return dict(it=jnp.where(converged, s["it"], jnp.int32(iters_max + 1)), v_guess=v_guess,
                            G_latest=lsr["G_latest"], relax=relax, prev_res=prev_res,
                            converged=converged, v_acc=lsr["v_acc"], vb_acc=lsr["vb_acc"], q_acc=lsr["q_acc"],
                            jac=s["jac"], r=lsr["r"], max_r=lsr["max_r"], norm_r=lsr["norm_r"])

            return lax.cond(do_trial, new_trial, keep, None)

        s = lax.while_loop(cond, body, state)
        # commit at the accepted endpoint with the gates of the latest trial and the step's envelope mask; the
        # history receives the raw network output and its (clipped) inputs, as in the explicit scheme
        ctrl_now = self._ctrl_now(s["v_acc"], s["G_latest"], lead_B, env)
        q_net = self._fml(qoi, ctrl, ctrl_now)
        q_commit = self._q_right(self._q_to_cells(q_net, lead_B), s["v_acc"], env)
        mismatch = jnp.max(jnp.abs(q_commit - s["q_acc"]))
        return (s["v_acc"], s["vb_acc"], s["G_latest"], ctrl_now, q_net, q_commit, s["max_r"],
                jnp.minimum(s["it"], iters_max), s["converged"], mismatch, env)

    def _macro_explicit(self, v0, vb0, G0, qoi, ctrl, q_left, t0, nsub, h, P, lead_B, act, t1):
        """One explicit macro step: a single predictor-corrector pass.

        Predictor: the interval integrated with the committed current ``q_left`` held; the networks at the predicted
        voltages and gates give the endpoint current ``q_hat``.  Corrector: the interval integrated again from the
        start state with the ramp ``q_left`` -> ``q_hat``.  When the corrector moves any cell voltage by more than
        ``max_corrector_mv`` from the predictor, the predictor is kept (voltages, patch voltages, gates).  The
        networks are then evaluated at the accepted state and their output is committed.  Returns the tuple of
        ``_macro_implicit``: residual max|v_c - v_p|, trials 1, converged False where the predictor was kept.
        """
        v_p, vb_p, G_p = self._integrate(v0, vb0, G0, q_left, q_left, t0, nsub, h, P)
        env = self._envelope_mask(v_p, G_p, act, t1)
        q_hat = self._q_right(
            self._q_to_cells(self._fml(qoi, ctrl, self._ctrl_now(v_p, G_p, lead_B, env)), lead_B), v_p, env)
        v_c, vb_c, G_c = self._integrate(v0, vb0, G0, q_left, q_hat, t0, nsub, h, P)
        correction = jnp.max(jnp.abs(v_c - v_p))
        accept = correction <= self.max_corrector_mv
        v = jnp.where(accept, v_c, v_p)
        vb = jnp.where(accept, vb_c, vb_p)
        G = jnp.where(accept, G_c, G_p)
        ctrl_now = self._ctrl_now(v, G, lead_B, env)
        q_net = self._fml(qoi, ctrl, ctrl_now)
        q_commit = self._q_right(self._q_to_cells(q_net, lead_B), v, env)
        return v, vb, G, ctrl_now, q_net, q_commit, correction, jnp.int32(1), accept, jnp.float64(0.0), env

    def _rest_diagnostics(self) -> None:
        """Output at uniform rest (``model.rest_bias``) and rest drift of each checkpoint.

        Raises ValueError when the drift exceeds FML_MAX_REST_DRIFT_MV_PER_MS (mV/ms, default 0.5; 0 disables
        the check)."""
        limit = float(os.environ.get("FML_MAX_REST_DRIFT_MV_PER_MS", "0.5"))
        hj_rest = float(np.asarray(self._hj(jnp.asarray(self.gating_rest)))[0]) if self.N else 0.0
        ctrl_rest = jnp.asarray([[self.rest_voltage_mv, self.rest_voltage_mv, hj_rest, hj_rest]])
        qoi0 = jnp.zeros((1, NUM_QOI, self.hist))
        ctrl0 = jnp.repeat(ctrl_rest[..., None], self.hist, axis=2)
        for model in (self.wide, self.narrow):
            bias = np.asarray(fml_forward(qoi0, ctrl0, ctrl_rest, model.hidden, model.out))[0]
            model.rest_bias = bias
            # an interior cable cell (r = 11 um, L = 100 um, 1 uF/cm^2) receives one output of each of its two
            # junctions
            model.rest_drift_mv_per_ms = -float(bias.sum()) / (2.0 * math.pi * 11.0 * 100.0 * 1.0e-8)
            if limit > 0.0 and abs(model.rest_drift_mv_per_ms) > limit:
                raise ValueError(
                    f"{model.label} checkpoint injects {model.rest_drift_mv_per_ms:+.3f} mV/ms of "
                    f"spurious depolarization at uniform rest (limit {limit:g} mV/ms): {model.checkpoint}\n"
                    "  Set FML_MAX_REST_DRIFT_MV_PER_MS=0 to bypass."
                )

    # ------------------------------------------------------------ stepping
    def _micro(self, v, vb, G, cell_q, t, h, P):
        """One electrical micro-step (Forward Euler + implicit terminal patches)."""
        N, C = self.N, self.C
        state = jnp.concatenate((v, vb, G))
        Iion, _, G_new, _ = OJ.ord11_jax(self._stim_time(t), state, P, self.S)
        iion, iion_b = Iion[:N], Iion[N:]
        if self.n_lat and self.g_lat > 0.0:
            cell_q = cell_q + self._lateral_q(v)       # forward-Euler ohmic lateral coupling
        v_new = v - (h / C) * (iion + cell_q)
        if not self.use_boundary:
            return v_new, vb, G_new
        # terminal-disc patches eliminated implicitly: one exact correction step of the coupled patch equations
        a = self.Cb / h
        gm = self.gmyo
        denom = a + gm
        owner = self.owner
        vb_new = (a * vb + gm * v_new[owner] - iion_b) / denom
        load = jnp.zeros((N,)).at[owner].add(gm * (v_new[owner] - vb_new))
        residual = v_new - v + (h / C) * (iion + cell_q + load)
        diagonal = 1.0 + (h / C) * self.nb_count * (gm * a / denom)
        v_new = v_new - residual / diagonal
        vb_new = (a * vb + gm * v_new[owner] - iion_b) / denom
        return v_new, vb_new, G_new

    def _integrate(self, v, vb, G, q_left, q_right, t0, nsub, h, P):
        """One macro interval with the linear current ramp q_left -> q_right."""
        for s in range(nsub):
            alpha = (s + 1) / nsub
            q = q_left + alpha * (q_right - q_left)
            v, vb, G = self._micro(v, vb, G, self._cell_q(q), t0 + s * h, h, P)
        return v, vb, G

    def _roll(self, hist, sample):
        return jnp.concatenate((hist[:, :, 1:], sample[..., None]), axis=2)

    def _stim_time(self, t):
        """The time the ionic kernel stimulates with: ``t`` itself (uniform pacing, the kernel's own t mod bcl),
        or the time since the last stimulus onset of the protocol."""
        if self.stim_onsets is None:
            return t
        k = jnp.clip(jnp.searchsorted(self.stim_onsets, t, side="right") - 1, 0, self.nbeats - 1)
        return t - self.stim_onsets[k]

    def _activation(self, act, v_old, v_new, t_new):
        thr = self.activation_threshold_mv
        if self.stim_onsets is None:
            beat = jnp.clip(jnp.floor((t_new - 1.0e-9) / self.bcl_ms).astype(jnp.int32), 0, self.nbeats - 1)
        else:
            beat = jnp.clip(jnp.searchsorted(self.stim_onsets, t_new - 1.0e-9, side="right").astype(jnp.int32) - 1,
                            0, self.nbeats - 1)
        row = act[beat]
        cross = (v_new >= thr) & (v_old < thr) & (row < 0.0)
        return act.at[beat].set(jnp.where(cross, t_new, row))

    def _macro(self, carry, k, nsub, h, P):
        v0, vb0, G0, qoi, ctrl, q_left, act, lead_B, active_prev = carry
        H = self.dt_fml_ms
        t0 = k * H
        t1 = (k + 1) * H
        # junction orientation for this step (histories swapped where a flag flips)
        lead_B, active_prev, qoi, ctrl = self._orient(v0, lead_B, active_prev, qoi, ctrl)
        step = self._macro_explicit if self.scheme == "explicit" else self._macro_implicit
        (v, vb, G, ctrl_now, q_net, q_commit, residual, iters, converged, mismatch, env) = step(
            v0, vb0, G0, qoi, ctrl, q_left, t0, nsub, h, P, lead_B, act, t1)
        qoi = self._roll(qoi, q_net)            # histories stay in the network's orientation
        ctrl = self._roll(ctrl, ctrl_now)
        act = self._activation(act, v0, v, t1)
        probes = {
            "t": t1, "v_probe": v[self.probe_idx], "vmin": jnp.min(v), "vmax": jnp.max(v),
            "residual": residual, "iters": iters, "converged": converged,
            "mismatch": mismatch, "n_lead_B": jnp.sum(lead_B),
            "n_envelope": self._envelope_active(v, env),
        }
        probes = self._record_currents(probes, t1, v, vb, G, q_commit, P)
        return (v, vb, G, qoi, ctrl, q_commit, act, lead_B, active_prev), probes

    def _record_currents(self, probes, t, v, vb, G, q_commit, P):
        """``probes`` plus the current records of ``record_cells`` at the state (t, v, G, q_commit); unchanged
        when nothing is recorded.  The ionic current is the ORd11 kernel of the recorded cells alone, without the
        stimulus (uA, outward positive, the lateral membrane share f_I of each current); the cleft currents are the
        committed junction currents of the junctions that touch them (cell orientation [A, B], uA; the KCL weight
        is kcl_scale, 1 on a cable) and the current from each recorded cell into its terminal patches,
        gmyo (v - vb), uA (0 for a cell without a patch; the patch equation is solved exactly at the endpoint)."""
        if self.record_cells is None:
            return probes
        idx, n = self.rec_idx, int(self.record_cells.size)
        gates = G.reshape(-1, self.NT)[:, idx].reshape(-1)              # state-major, as the kernel reads it
        Pr = dict(P, N=n, f_I=P["f_I"][:, idx], indstim=jnp.zeros(n))
        Sr = self.S.reshape(3, self.NT)[:, idx].reshape(-1)
        iion, cur, _, _ = getattr(self, "_kernel", OJ.ord11_jax)(t, jnp.concatenate((v[idx], gates)), Pr, Sr)
        if self.use_boundary:
            patch = jnp.zeros((self.N,)).at[self.owner].add(self.gmyo * (v[self.owner] - vb))[idx]
        else:
            patch = jnp.zeros((n,))
        return dict(probes, iion_rec=jnp.reshape(iion, (n,)),
                    icur_rec=jnp.reshape(cur, (len(CURRENT_NAMES), n)).T, q_rec=q_commit[self.rec_junc],
                    patch_rec=patch)

    def _make_run_frame(self, nsub, h, P):
        spf = self.steps_per_frame

        def run_frame(carry, k0):
            return lax.scan(lambda c, k: self._macro(c, k, nsub, h, P), carry, k0 + jnp.arange(spf))
        return run_frame

    def frame_is_fine(self, frame_index: int) -> bool:
        """True when frame ``frame_index`` runs on the fine micro-grid: with ``adaptive_dt`` inside the fine window
        after a stimulus onset, otherwise whenever dt_fine_ms < H."""
        if not self.adaptive_dt:
            return self.substeps > 1
        t_start = frame_index * self.steps_per_frame * self.dt_fml_ms
        if self.stim_onsets is not None:
            k = max(0, int(np.searchsorted(self.stim_onsets_np, t_start + 1.0e-12, side="right")) - 1)
            phase = t_start - float(self.stim_onsets_np[k])
        else:
            phase = t_start - math.floor((t_start + 1.0e-12) / self.bcl_ms) * self.bcl_ms
        return phase < self.fine_window_ms - 1.0e-12

    # ---------------------------------------------------------------- run
    def initial_carry(self):
        N, NB, nj = self.N, self.NB, self.graph.n_junctions
        # strongly typed float64 (a Python-float fill is "weak typed" and would make
        # the jitted frame retrace once the first frame returns strong arrays)
        v = jnp.full((N,), self.rest_voltage_mv, dtype=jnp.float64)
        vb = jnp.full((NB,), self.rest_voltage_mv, dtype=jnp.float64)
        G = jnp.asarray(self.gating_rest, dtype=jnp.float64)
        lead_B = jnp.zeros((nj,), dtype=bool)
        active_prev = jnp.zeros((nj,), dtype=bool)
        ctrl_rest = self._ctrl_now(v, G, lead_B)                           # (nj, 4)
        qoi = jnp.zeros((nj, NUM_QOI, self.hist))
        ctrl = jnp.repeat(ctrl_rest[..., None], self.hist, axis=2)
        # Icleft(0) from the rest histories and phi(0), committed as the first sample
        q0 = self._fml(qoi, ctrl, ctrl_rest)
        qoi = self._roll(qoi, q0)
        ctrl = self._roll(ctrl, ctrl_rest)
        act = -jnp.ones((self.nbeats, N), dtype=jnp.float64)
        return (v, vb, G, qoi, ctrl, self._gap_junction_share(self._q_to_cells(q0, lead_B), v), act, lead_B,
                active_prev)

    # ------------------------------------------------------- state and replay
    def save_state(self, path, carry, frame: int) -> None:
        """Write the complete carry after ``frame`` frames (every array, in order) to ``path``."""
        np.savez(path, frame=np.int64(frame), engine=np.array(type(self).__name__),
                 n_parts=np.int64(len(carry)), **{f"part{i}": np.asarray(c) for i, c in enumerate(carry)})

    def load_state(self, path):
        """(carry, frame) written by ``save_state`` for a solver of the same class and sheet."""
        d = np.load(path, allow_pickle=False)
        if str(d["engine"]) != type(self).__name__:
            raise ValueError(f"state written by {d['engine']}, this solver is {type(self).__name__}")
        carry = tuple(jnp.asarray(d[f"part{i}"]) for i in range(int(d["n_parts"])))
        return carry, int(d["frame"])

    def replay(self, carry, frame: int, n_steps: int, cells, log=print) -> dict:
        """Advance ``n_steps`` macro steps from the state after ``frame`` frames, one step at a time.

        Returns per step: time, sheet voltage range, the voltage of ``cells`` and, for every junction
        touching one of them, the committed currents (cell orientation), the network inputs
        (lead voltage, trail voltage, lead h j, trail h j) and the leading flag.
        """
        cells = np.asarray(cells, dtype=np.int64)
        A, B = np.asarray(self.A), np.asarray(self.B)
        junctions = np.nonzero(np.isin(A, cells) | np.isin(B, cells))[0]
        fine = jax.jit(lambda c, k: self._macro(c, k, self.substeps, self.dt_fine_ms, self.P_fine))
        coarse = (jax.jit(lambda c, k: self._macro(c, k, 1, self.dt_fml_ms, self.P_coarse)) if self.adaptive_dt
                  else fine)
        ctrl_of = jax.jit(lambda v, G, lead: self._ctrl_now(v, G, lead))
        spf = self.steps_per_frame
        out = {k: [] for k in ("t", "vmin", "vmax", "v_cells", "q", "ctrl", "lead_B")}
        k0 = frame * spf
        for k in range(k0, k0 + n_steps):
            step = fine if self.frame_is_fine(k // spf) else coarse
            carry, probes = step(carry, jnp.int64(k))
            v, G, lead = carry[0], carry[2], carry[7]
            out["t"].append(float(probes["t"]))
            out["vmin"].append(float(probes["vmin"]))
            out["vmax"].append(float(probes["vmax"]))
            out["v_cells"].append(np.asarray(v)[cells])
            out["q"].append(np.asarray(carry[5])[junctions])
            out["ctrl"].append(np.asarray(ctrl_of(v, G, lead))[junctions])
            out["lead_B"].append(np.asarray(lead)[junctions])
            if not np.isfinite(out["vmax"][-1]) or out["vmax"][-1] > self.voltage_ceiling_mv:
                log(f"  replay: bound exceeded at t = {out['t'][-1]:.2f} ms")
                break
        res = {k: np.asarray(v) for k, v in out.items()}
        res.update(cells=cells, junctions=junctions, junc_a=A[junctions], junc_b=B[junctions],
                   junc_narrow=np.asarray(self.graph.junc_narrow)[junctions], carry=carry)
        return res

    def run(self, log=print, progress_every_s: float = 5.0, cleft_frame_stride: int = 1,
            on_divergence: str = "raise", dump_frames: dict | None = None,
            max_frames: int | None = None) -> TissueRunResult:
        """Integrate the whole protocol.

        ``on_divergence="stop"``: when the voltage leaves the hard bounds or becomes non-finite,
        the run ends at the last complete frame before that and everything computed so far is
        returned (``diverged_at_ms`` is set).  ``"raise"`` (default): a non-finite voltage raises
        FloatingPointError, a voltage outside the hard bounds RuntimeError (``fail_on_bounds``).
        ``dump_frames``: {frame index: path}; the complete state after that frame is written there
        (``save_state``), so ``replay`` can continue from it.
        ``max_frames``: integrate at most this many frames; the results end there as after a stop
        (``diverged_at_ms`` stays None).  A non-converged implicit step raises RuntimeError
        (``fail_on_nonconvergence``); a rejected explicit corrector is logged as a warning.
        """
        if on_divergence not in ("raise", "stop"):
            raise ValueError("on_divergence must be 'raise' or 'stop'")
        if max_frames is not None and int(max_frames) < 1:
            raise ValueError("max_frames must be at least 1")
        N, NB, nj = self.N, self.NB, self.graph.n_junctions
        F, spf = self.n_frames, self.steps_per_frame
        F_run = F if max_frames is None else min(F, int(max_frames))
        K = self.n_steps
        stride = max(1, int(cleft_frame_stride))
        carry = self.initial_carry()
        frame_t = np.zeros(F + 1)
        frame_v = np.zeros((F + 1, N))
        frame_vb = np.zeros((F + 1, NB))
        q_index = np.arange(0, F + 1, stride)
        if q_index[-1] != F:
            q_index = np.append(q_index, F)
        frame_q = np.zeros((q_index.size, nj, 2), dtype=np.float32)
        q_slot = {int(i): k for k, i in enumerate(q_index)}
        frame_v[0] = np.asarray(carry[0])
        frame_vb[0] = np.asarray(carry[1])
        frame_q[0] = np.asarray(carry[5])
        probe_v = np.zeros((K, self.probe_cells.size))
        step_t = np.zeros(K)
        vmin = np.zeros(K)
        vmax = np.zeros(K)
        resid = np.zeros(K)
        fine = np.zeros(K, dtype=bool)
        iters = np.ones(K, dtype=np.int64)
        converged = np.ones(K, dtype=bool)
        mismatch = np.zeros(K)
        n_lead_B = np.zeros(K, dtype=np.int64)
        n_env = np.zeros(K, dtype=np.int64)
        rec = self.record_cells is not None
        if rec:                                    # row 0: the initial state (t = 0), row k + 1: step k
            r0 = self._record_currents({}, 0.0, carry[0], carry[1], carry[2], carry[5], self.P_coarse)
            rec_iion = np.zeros((K + 1, self.record_cells.size))
            rec_cur = np.zeros((K + 1, self.record_cells.size, len(CURRENT_NAMES)))
            rec_q = np.zeros((K + 1, self.rec_junc.size, 2))
            rec_patch = np.zeros((K + 1, self.record_cells.size))
            rec_iion[0], rec_cur[0], rec_q[0], rec_patch[0] = (
                np.asarray(r0[k]) for k in ("iion_rec", "icur_rec", "q_rec", "patch_rec"))
        warnings: list[str] = []
        plausibility_warned = False

        log(f"compiling ({N} cells, {nj} FML junctions [{self.nw} outside + {nj - self.nw} inside]"
            + (f", {self.n_lat} lateral resistors g={self.g_lat:g} mS" if self.n_lat else "")
            + f", {NB} boundary patches, {spf} steps/frame, scheme={self.scheme}, orientation={self.orientation}"
            + (f" [{getattr(self, 'implicit_solver', 'linearized')} implicit solve, tol {self.coupling_tol_mv:g} mV, "
               f"<= {self.coupling_iters} trials]" if self.scheme == "implicit" else "")
            + f", h={self.dt_fine_ms:g}/{self.dt_fml_ms:g} ms"
            + (f" (fine window {self.fine_window_ms:g} ms)" if self.adaptive_dt else "")
            + f", H={self.dt_fml_ms:g} ms) ...")
        t0 = time.perf_counter()
        first_fine = self.frame_is_fine(0)
        carry_c, probes = (self._run_frame_fine if first_fine else self._run_frame_coarse)(carry, jnp.int64(0))
        jax.block_until_ready(carry_c)
        if self.adaptive_dt:      # compile the other grid too, outside the timed loop
            other = self._run_frame_coarse if first_fine else self._run_frame_fine
            jax.block_until_ready(other(carry, jnp.int64(0)))
        compile_s = time.perf_counter() - t0
        log(f"compiled in {compile_s:.1f} s (includes the first frame); running {F_run * spf} macro steps = "
            f"{F_run * spf * self.dt_fml_ms:g} ms")

        run_start = time.perf_counter()
        next_report = run_start + progress_every_s
        carry = carry_c
        good_carry = self.initial_carry()
        diverged_at = None
        frames_done = F_run
        for f in range(F_run):
            is_fine = self.frame_is_fine(f)
            if f > 0:
                run_frame = self._frame_function(f)
                carry, probes = run_frame(carry, jnp.int64(f * spf))
            v = np.asarray(carry[0])
            if on_divergence == "stop":
                lo_s, hi_s = np.asarray(probes["vmin"]), np.asarray(probes["vmax"])
                bad = ~(np.isfinite(lo_s) & np.isfinite(hi_s) & (lo_s >= self.voltage_floor_mv)
                        & (hi_s <= self.voltage_ceiling_mv))
                if bad.any() or not np.all(np.isfinite(v)):
                    k_bad = int(np.argmax(bad)) if bad.any() else spf - 1
                    diverged_at = (f * spf + k_bad + 1) * self.dt_fml_ms
                    if f == 0:
                        raise FloatingPointError(f"the run diverged in its first frame (t = {diverged_at:g} ms)")
                    msg = (f"WARNING: the run diverged at t = {diverged_at:g} ms (voltage outside "
                           f"[{self.voltage_floor_mv:g}, {self.voltage_ceiling_mv:g}] mV or not finite); stopped, "
                           f"the data up to t = {f * spf * self.dt_fml_ms:g} ms are kept.")
                    warnings.append(msg)
                    log(msg)
                    frames_done = f
                    carry = good_carry
                    break
            if not np.all(np.isfinite(v)):
                raise FloatingPointError(f"NaN/Inf voltage in frame {f + 1} "
                                         f"(t <= {(f + 1) * spf * self.dt_fml_ms:g} ms)")
            good_carry = carry
            if dump_frames and (f + 1) in dump_frames:
                self.save_state(dump_frames[f + 1], carry, f + 1)
                log(f"  state after frame {f + 1} (t = {(f + 1) * spf * self.dt_fml_ms:g} ms) -> {dump_frames[f + 1]}")
            sl = slice(f * spf, (f + 1) * spf)
            step_t[sl] = np.asarray(probes["t"])
            probe_v[sl] = np.asarray(probes["v_probe"])
            vmin[sl] = np.asarray(probes["vmin"])
            vmax[sl] = np.asarray(probes["vmax"])
            resid[sl] = np.asarray(probes["residual"])
            iters[sl] = np.asarray(probes["iters"])
            converged[sl] = np.asarray(probes["converged"])
            mismatch[sl] = np.asarray(probes["mismatch"])
            n_lead_B[sl] = np.asarray(probes["n_lead_B"])
            n_env[sl] = np.asarray(probes["n_envelope"])
            if rec:
                sl1 = slice(f * spf + 1, (f + 1) * spf + 1)
                rec_iion[sl1] = np.asarray(probes["iion_rec"])
                rec_cur[sl1] = np.asarray(probes["icur_rec"])
                rec_q[sl1] = np.asarray(probes["q_rec"])
                rec_patch[sl1] = np.asarray(probes["patch_rec"])
            fine[sl] = is_fine and self.substeps > 1
            if self.scheme == "implicit" and not converged[sl].all():
                bad = int(np.argmin(converged[sl]))
                msg = (f"WARNING: macro endpoint solve did not converge at "
                       f"t={step_t[f * spf + bad] - self.dt_fml_ms:.6f} ms "
                       f"after {iters[f * spf + bad]} trials (residual={resid[f * spf + bad]:.3e} mV).")
                if self.fail_on_nonconvergence:
                    raise RuntimeError(msg)
                if len([w for w in warnings if "did not converge" in w]) < 5:
                    warnings.append(msg)
                    log(msg)
            if self.scheme == "explicit" and not converged[sl].all():
                bad = int(np.argmin(converged[sl]))
                msg = (f"WARNING: corrector rejected at t={step_t[f * spf + bad] - self.dt_fml_ms:.6f} ms "
                       f"(it moved a voltage by {resid[f * spf + bad]:.3f} mV > {self.max_corrector_mv:g} mV); "
                       "the predictor was kept.")
                if len([w for w in warnings if "corrector rejected" in w]) < 5:
                    warnings.append(msg)
                    log(msg)
            frame_t[f + 1] = float(step_t[(f + 1) * spf - 1])
            frame_v[f + 1] = v
            frame_vb[f + 1] = np.asarray(carry[1])
            if (f + 1) in q_slot:
                frame_q[q_slot[f + 1]] = np.asarray(carry[5])
            lo, hi = float(vmin[sl].min()), float(vmax[sl].max())
            if lo < self.voltage_floor_mv or hi > self.voltage_ceiling_mv:
                msg = (
                    f"macro step diverged before t={frame_t[f + 1]:g} ms: V in [{lo:.3f}, {hi:.3f}] mV, "
                    f"hard bounds [{self.voltage_floor_mv:g}, {self.voltage_ceiling_mv:g}] mV."
                )
                if self.fail_on_bounds:
                    raise RuntimeError(msg)
                if not any(w.startswith("WARNING: macro step diverged") for w in warnings):
                    warnings.append("WARNING: " + msg)
                    log("WARNING: " + msg)
            if not plausibility_warned and (lo < self.plausible_floor_mv or hi > self.plausible_ceiling_mv):
                plausibility_warned = True
                msg = (f"WARNING: unphysiological voltage before t={frame_t[f + 1]:g} ms: V in "
                       f"[{lo:.3f}, {hi:.3f}] mV vs plausible [{self.plausible_floor_mv:g}, "
                       f"{self.plausible_ceiling_mv:g}] mV; the solve is stable, continuing.")
                warnings.append(msg)
                log(msg)
            now = time.perf_counter()
            if now >= next_report or f == F_run - 1:
                done = (f + 1) / F_run
                log(f"  t = {frame_t[f + 1]:8.2f} ms  ({100 * done:5.1f} %)  V in [{lo:8.2f}, {hi:7.2f}] mV  "
                    f"wall {now - run_start:7.1f} s, eta {(now - run_start) * (1 - done) / max(done, 1e-9):6.1f} s")
                next_report = now + progress_every_s
        run_s = time.perf_counter() - run_start
        if frames_done < F:                       # stopped early (divergence, max_frames): keep the complete frames
            K = frames_done * spf
            frame_t = frame_t[:frames_done + 1]
            frame_v, frame_vb = frame_v[:frames_done + 1], frame_vb[:frames_done + 1]
            keep = q_index <= frames_done
            q_index, frame_q = q_index[keep], frame_q[keep]
            step_t, probe_v, vmin, vmax, resid = step_t[:K], probe_v[:K], vmin[:K], vmax[:K], resid[:K]
            fine, iters, converged = fine[:K], iters[:K], converged[:K]
            mismatch, n_lead_B, n_env = mismatch[:K], n_lead_B[:K], n_env[:K]
            if rec:
                rec_iion, rec_cur, rec_q = rec_iion[:K + 1], rec_cur[:K + 1], rec_q[:K + 1]
                rec_patch = rec_patch[:K + 1]
        log(f"finished {K} steps in {run_s:.1f} s ({run_s / K * 1e6:.0f} us/step); "
            f"max residual {resid.max():.3e} mV"
            + (f"; trials per step mean {iters.mean():.3f}, max {iters.max()}; "
               f"{int((~converged).sum())} non-converged; max commit mismatch {mismatch.max():.3e} uA"
               if self.scheme == "implicit" else "")
            + (f"; plateau envelope: {int(np.count_nonzero(n_env))} steps with clipped junctions, max "
               f"{int(n_env.max())} of {nj}" if self.dv_envelope_mv is not None else "")
            + (f"; junctions evaluated with cell B leading: max {int(n_lead_B.max())} of {nj}"
               if self.orientation == "leading" else ""))
        return TissueRunResult(
            frame_time_ms=frame_t, frame_voltage_mv=frame_v, frame_boundary_mv=frame_vb,
            cleft_frame_index=q_index, cleft_frame_ua=frame_q,
            step_time_ms=step_t, step_fine=fine, probe_cells=self.probe_cells.copy(),
            probe_voltage_mv=probe_v, step_vmin_mv=vmin, step_vmax_mv=vmax, step_residual_mv=resid,
            step_iters=iters, step_converged=converged, step_commit_mismatch_ua=mismatch,
            step_n_lead_B=n_lead_B, step_n_envelope=n_env, final_lead_B=np.asarray(carry[7]),
            activation_ms=np.asarray(carry[6]),
            final_voltage_mv=np.asarray(carry[0]), final_boundary_mv=np.asarray(carry[1]),
            final_gating=np.asarray(carry[2]), compile_wall_s=compile_s, run_wall_s=run_s,
            warnings=warnings, diverged_at_ms=diverged_at,
            **(dict(record_cells=self.record_cells.copy(),
                    record_junctions=np.stack((self.graph.junc_a[self.rec_junc],
                                               self.graph.junc_b[self.rec_junc]), axis=1),
                    record_iion_ua=rec_iion, record_currents_ua=rec_cur, record_cleft_ua=rec_q,
                    record_patch_ua=rec_patch) if rec else {}),
        )
