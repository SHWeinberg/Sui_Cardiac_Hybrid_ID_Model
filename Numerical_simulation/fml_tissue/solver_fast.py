"""The solver of ``solver.py`` restructured for XLA (the default engine for cables, sheets and blocks).

Same equations and schemes (implicit, explicit) as ``TissueSolver``: only the way the work is organised changes,
and results agree with ``TissueSolver`` to rounding.  For the implicit scheme this holds for the default linearized
solver; the Picard and Anderson solvers (``implicit_solver``) use the same endpoint tolerance with other iterates
and agree at tolerance level.

What differs, and why it is exact:

1. Ionic kernel.  ``ord11_fast`` is the kernel of ``ord11_jax.py`` with its 40 slice updates replaced by one
   concatenate (the same expressions).

2. Histories as circular buffers.  ``TissueSolver`` shifts both history arrays by one sample every macro step and
   builds the (n, 310) network input from them with two more concatenates (about five passes over the histories
   per step).  Here the histories live in the layout of the network input, ``H[j, channel * (M+1) + slot]``; the
   newest sample overwrites the oldest column in place and the columns of the first-layer weight matrix are
   permuted instead of the data.

3. First layer once per macro step.  The history is frozen within a macro step, so ``z_hist = H W_hist + b`` is
   computed once; every network evaluation of that step (explicit predictor and commit, implicit trials, line
   search and commit) only adds the four target-time inputs, ``z = z_hist + ctrl_now W_now``.

4. Orientation swap only when a junction flips.  The per-junction select over the whole history runs under
   ``lax.cond(any(flip))``.

5. Implicit: lazy analytic Jacobian.  The 2-column voltage Jacobian is formed only when a trial did not converge.
   At each hidden layer the primal value and both voltage tangents share one matrix product instead of three; the
   derivative is the same, including the ReLU slope 1/2 at zero that ``jax.jvp`` gives for ``jnp.maximum``.

6. Shared first ionic evaluation.  The ORd11 kernel depends on (t, V, states) only, not on the junction currents,
   so its evaluation at the start of the macro interval is the same for the predictor, the explicit corrector and
   every implicit trial; it is computed once.  With one micro-step per macro step (h = H) a step of either scheme
   costs one kernel evaluation.

7. Implicit: shorter GMRES cycle.  The system matrix is the identity plus a small perturbation, so GMRES reaches
   the 1e-12 tolerance in about ten iterations; the batched solver always builds a full cycle, so the cycle is 12
   vectors instead of 30 (same tolerance, same total budget restart x maxiter = 600).

8. Ensembles (Churchill, Manns, Chen & Xiu, J. Comput. Phys. 474 (2023) 111842, Eq. 3.13).  A region whose model
   carries ``members`` (``networks.ensemble_model``) is evaluated by ``_FastEnsembleNet``: the K member networks
   get the same input (the shared history buffer and the current controls), are evaluated separately and
   averaged, and the average is committed to the shared history; the Jacobian is the mean of the member
   Jacobians.  ``TissueSolver`` evaluates the merged block-diagonal network of the same members (the same mean to
   rounding).

Items 2, 3, 5, 7 and 8 change results at rounding level (about 1e-13 relative); items 1, 4 and 6 do the same
operations on the same numbers.  Both schemes commit ``TissueSolver._q_right`` of the endpoint state, with the
extra gap-junction share and the plateau envelope of the sheet and block physics (``_jac_eff`` for the implicit
Jacobian; trace-time no-ops for the 1-D contract).

Memory options for blocks of a million junctions (all off by default; off, the compiled step is the one described
above, bit for bit):

9. ``net_chunk`` (junction rows).  The networks and the 2-column Jacobian are evaluated ``net_chunk`` rows at a
   time inside a ``fori_loop`` (the remainder as one static chunk), so the hidden activations and the Jacobian
   tangents exist for one chunk only; ``z_hist`` stays whole.  The orientation swap runs without a conditional on
   the history buffers (``_swap_rows_batched``), because XLA gives the result of ``lax.cond`` its own buffer.
   Rows do not interact: the same solve and iterations, rounding-level differences only where the blocking of a
   matrix product depends on the batch size; the swap is bitwise.

10. ``donate_carry``.  The frame functions are compiled with the carry donated (``donate_argnums=(0,)``), so the
    new carry reuses the buffers of the old one (one carry in memory instead of two); the caller must not touch a
    carry after passing it (``precompile`` compiles the frame functions without running one).  Same numbers.

11. ``net_precision="mixed"``: history buffers, network weights and every network GEMM in float32 (the ``mixed``
    preset of ``engine_torch``); the network outputs and Jacobian are cast to float64 and every cell, gate,
    voltage and solver operation stays float64.  Halves the history buffers; changes results at the float32
    rounding of the networks.

12. ``implicit_solver="anderson"``: Jacobian-free Anderson acceleration of the Picard map (``_anderson``; Walker &
    Ni, SIAM J. Numer. Anal. 49 (2011) 1715); same tolerance, stopping test and commit as ``picard``, different
    iterates (agreement at tolerance level).
"""
from __future__ import annotations

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

from fml_tissue.networks import NUM_CTRL, NUM_QOI, fml_forward  # noqa: E402
from fml_tissue.ord11_fast import ord11_fast  # noqa: E402
from fml_tissue.solver import TissueSolver  # noqa: E402

NUM_CH = NUM_QOI + NUM_CTRL          # history channels per junction: 2 currents + 4 controls
FLIP_ROWS = 1024                     # orientation flips swapped row by row up to this many per step and block
# network arithmetic of ``net_precision``: None = the checkpoint's float64 (the default code path), else the dtype of
# the history buffers, the weights and every network GEMM (outputs and Jacobian are returned in float64)
NET_DTYPES = {"fp64": None, "mixed": jnp.float32}
IMPLICIT_SOLVERS = ("linearized", "picard", "anderson")


class _FastNet:
    """One checkpoint prepared for the circular-buffer evaluation.

    ``dtype`` None keeps the checkpoint's float64; float32 (``net_precision="mixed"``) stores the weights in float32,
    so that with the float32 history buffer every network GEMM runs in float32; the controls are rounded to float32 on
    entry and the outputs and the Jacobian are returned in float64."""

    row_axis = 0                     # junction axis of z_hist (the chunked evaluation slices it)

    def __init__(self, model, hist: int, dtype=None) -> None:
        def arr(a):
            return jnp.asarray(a) if dtype is None else jnp.asarray(a, dtype=dtype)

        self.dtype = dtype
        W1, b1 = model.hidden[0]
        W1 = np.asarray(W1, dtype=np.float64)
        if W1.shape[1] != NUM_QOI * hist + NUM_CTRL * (hist + 1):
            raise ValueError(f"{model.label}: first layer width {W1.shape[1]} does not match history length {hist}")
        # column of the fml_forward input that holds (channel, logical sample i), i = 0 oldest
        src = np.empty((NUM_CH, hist), dtype=np.int64)
        for ch in range(NUM_CH):
            base = ch * hist if ch < NUM_QOI else NUM_QOI * hist + (ch - NUM_QOI) * (hist + 1)
            src[ch] = base + np.arange(hist)
        now = NUM_QOI * hist + np.arange(NUM_CTRL) * (hist + 1) + hist
        self.W_hist_T = arr(W1[:, src.reshape(-1)].T)                  # (6 hist, width), logical order
        self.W_now_T = arr(W1[:, now].T)                                # (4, width)
        self.b1 = arr(b1)
        self.rest = [(arr(np.asarray(W).T), arr(b)) for W, b in model.hidden[1:]]
        self.W_out_T = arr(np.asarray(model.out[0]).T)
        self.b_out = arr(model.out[1])
        self.rest_bias = jnp.asarray(model.rest_bias)                   # float64: subtracted from the float64 output

    def _in(self, ctrl_now):
        return ctrl_now if self.dtype is None else ctrl_now.astype(self.dtype)

    def _out(self, y):
        return y if self.dtype is None else y.astype(jnp.float64)

    def z_hist(self, H, perm):
        """History part of the first-layer pre-activation; ``perm`` maps buffer columns to logical rows."""
        return H @ self.W_hist_T[perm] + self.b1

    def forward(self, z_hist, ctrl_now):
        x = jnp.maximum(z_hist + self._in(ctrl_now) @ self.W_now_T, 0.0)
        for W_T, b in self.rest:
            x = jnp.maximum(x @ W_T + b, 0.0)
        return self._out(x @ self.W_out_T + self.b_out)

    def jacobian(self, z_hist, ctrl_now):
        """2-column voltage Jacobian (n, out, in) in network orientation; per layer the primal value and both
        tangents share one GEMM."""
        def slope(z):
            return jnp.where(z > 0.0, 1.0, jnp.where(z == 0.0, 0.5, 0.0))

        ctrl_now = self._in(ctrl_now)
        z = z_hist + ctrl_now @ self.W_now_T
        x = jnp.maximum(z, 0.0)
        t = slope(z)[:, None, :] * self.W_now_T[:2][None, :, :]
        n = ctrl_now.shape[0]
        for W_T, b in self.rest:
            rows = jnp.concatenate((x[:, None, :], t), axis=1)
            out = (rows.reshape(3 * n, -1) @ W_T).reshape(n, 3, -1)
            z = out[:, 0] + b
            x = jnp.maximum(z, 0.0)
            t = out[:, 1:] * slope(z)[:, None, :]
        return self._out((t.reshape(2 * n, -1) @ self.W_out_T).reshape(n, 2, -1).swapaxes(1, 2))


class _FastEnsembleNet:
    """Ensemble surrogate (Churchill, Manns, Chen & Xiu, J. Comput. Phys. 474 (2023) 111842, Eq. 3.13): the K member
    networks receive the SAME input (the shared, ensemble-averaged history and the current controls), each is evaluated
    separately, and the K outputs are averaged; the solver commits the average to the shared history.  The Jacobian is
    the mean of the member Jacobians (the consistent linearization).  ``model.members`` holds the K FMLModel
    checkpoints.  ``dtype`` as for ``_FastNet`` (float32: the member mean in float32, then cast to float64)."""

    row_axis = 1                     # z_hist is (K, nj, width): the junctions are its second axis

    def __init__(self, model, hist: int, dtype=None) -> None:
        nets = [_FastNet(m, hist, dtype) for m in model.members]
        self.dtype = dtype
        self._in, self._out = nets[0]._in, nets[0]._out
        self.K = len(nets)
        self.W_hist_T = jnp.stack([n.W_hist_T for n in nets])             # (K, 6 hist, width)
        self.W_now_T = jnp.stack([n.W_now_T for n in nets])               # (K, 4, width)
        self.b1 = jnp.stack([n.b1 for n in nets])                         # (K, width)
        self.rest = [(jnp.stack([n.rest[i][0] for n in nets]), jnp.stack([n.rest[i][1] for n in nets]))
                     for i in range(len(nets[0].rest))]
        self.W_out_T = jnp.stack([n.W_out_T for n in nets])               # (K, width, 2)
        self.b_out = jnp.stack([n.b_out for n in nets])                   # (K, 2)
        self.rest_bias = jnp.asarray(model.rest_bias)                     # rest output of the ensemble (= member mean)

    def z_hist(self, H, perm):
        """(K, nj, width): every member's history pre-activation of the same history buffer."""
        return jnp.einsum("nj,kjw->knw", H, self.W_hist_T[:, perm]) + self.b1[:, None, :]

    @staticmethod
    def _member_forward(z, ctrl_now, W_now_T, rest, W_out_T, b_out):
        x = jnp.maximum(z + ctrl_now @ W_now_T, 0.0)
        for W_T, b in rest:
            x = jnp.maximum(x @ W_T + b, 0.0)
        return x @ W_out_T + b_out

    @staticmethod
    def _member_jacobian(z_hist, ctrl_now, W_now_T, rest, W_out_T):
        def slope(z):
            return jnp.where(z > 0.0, 1.0, jnp.where(z == 0.0, 0.5, 0.0))

        z = z_hist + ctrl_now @ W_now_T
        x = jnp.maximum(z, 0.0)
        t = slope(z)[:, None, :] * W_now_T[:2][None, :, :]
        n = ctrl_now.shape[0]
        for W_T, b in rest:
            rows = jnp.concatenate((x[:, None, :], t), axis=1)
            out = (rows.reshape(3 * n, -1) @ W_T).reshape(n, 3, -1)
            z = out[:, 0] + b
            x = jnp.maximum(z, 0.0)
            t = out[:, 1:] * slope(z)[:, None, :]
        return (t.reshape(2 * n, -1) @ W_out_T).reshape(n, 2, -1).swapaxes(1, 2)

    def forward(self, z_hist, ctrl_now):
        outs = jax.vmap(self._member_forward, in_axes=(0, None, 0, 0, 0, 0))(
            z_hist, self._in(ctrl_now), self.W_now_T, self.rest, self.W_out_T, self.b_out)   # (K, nj, 2)
        return self._out(outs.mean(axis=0))

    def jacobian(self, z_hist, ctrl_now):
        jacs = jax.vmap(self._member_jacobian, in_axes=(0, None, 0, 0, 0))(
            z_hist, self._in(ctrl_now), self.W_now_T, self.rest, self.W_out_T)              # (K, nj, 2, 2)
        return self._out(jacs.mean(axis=0))


def _make_fast_net(model, hist: int, dtype=None):
    return _FastEnsembleNet(model, hist, dtype) if getattr(model, "members", None) else _FastNet(model, hist, dtype)


def _by_rows(fn, z, ctrl_now, axis: int, chunk: int):
    """``fn(z, ctrl_now)`` evaluated ``chunk`` junction rows at a time, for row-local functions (the networks and
    their Jacobian: row j of the result depends on row j of ``z`` and ``ctrl_now`` only).

    ``z`` holds the junctions on ``axis`` (0, or 1 for an ensemble's (K, nj, width)), ``ctrl_now`` on axis 0.  The
    full chunks run in a ``fori_loop`` (``dynamic_slice`` of both inputs, ``dynamic_update_slice`` into the (n, ...)
    result), the remainder as one static chunk after it, so the intermediates of ``fn`` (the hidden activations, the
    tangents) exist for one chunk at a time.  ``chunk`` <= 0 or a block of at most ``chunk`` rows: ``fn`` on the
    whole block, as without chunking.
    """
    n = ctrl_now.shape[0]
    if chunk <= 0 or n <= chunk:
        return fn(z, ctrl_now)
    full, rem = divmod(n, chunk)
    z_c = jax.ShapeDtypeStruct(z.shape[:axis] + (chunk,) + z.shape[axis + 1:], z.dtype)
    out_c = jax.eval_shape(fn, z_c, jax.ShapeDtypeStruct((chunk,) + ctrl_now.shape[1:], ctrl_now.dtype))

    def body(i, out):
        lo = i * chunk
        y = fn(lax.dynamic_slice_in_dim(z, lo, chunk, axis), lax.dynamic_slice_in_dim(ctrl_now, lo, chunk))
        return lax.dynamic_update_slice_in_dim(out, y, lo, 0)

    out = lax.fori_loop(0, full, body, jnp.zeros((n,) + out_c.shape[1:], out_c.dtype))
    if rem:
        lo = full * chunk
        out = lax.dynamic_update_slice_in_dim(out, fn(lax.slice_in_dim(z, lo, n, axis=axis), ctrl_now[lo:]), lo, 0)
    return out


class FastTissueSolver(TissueSolver):
    """``TissueSolver`` with the changes listed in the module docstring.

    Carry of the compiled frame: ``(v, vb, G, H_wide, H_narrow, q_left, act,
    lead_B, active_prev, head)``; ``head`` is the buffer slot of the oldest
    sample.  ``histories(carry)`` returns the histories in the layout of
    ``TissueSolver`` (oldest sample first).

    Options on top of ``TissueSolver`` (module docstring, items 9-12):
    ``implicit_solver`` linearized (default) | picard | anderson, ``picard_relax``,
    ``anderson_m`` (depth, default 5), ``net_chunk`` (junction rows per network
    evaluation, 0 = whole blocks), ``net_precision`` fp64 (default) | mixed and
    ``donate_carry`` (frame functions consume their carry).
    """

    def __init__(self, *args, implicit_solver="linearized", picard_relax=1.0, anderson_m=5, net_chunk=0,
                 net_precision="fp64", donate_carry=False, **kwargs):
        if implicit_solver not in IMPLICIT_SOLVERS:
            raise ValueError("implicit_solver must be linearized, picard or anderson")
        if not (0.0 < float(picard_relax) <= 1.0):
            raise ValueError("picard_relax must lie in (0, 1]")
        if kwargs.get("coupling_min_relax", 1.0e-3) > float(picard_relax):
            raise ValueError("coupling_min_relax must not exceed picard_relax")
        if int(anderson_m) < 1:
            raise ValueError("anderson_m must be at least 1")
        if int(net_chunk) < 0:
            raise ValueError("net_chunk must be 0 (whole blocks) or a positive number of junction rows")
        if net_precision not in NET_DTYPES:
            raise ValueError(f"net_precision must be one of {', '.join(NET_DTYPES)}")
        self.implicit_solver = implicit_solver
        self.picard_relax = float(picard_relax)
        self.anderson_m = int(anderson_m)
        self.net_chunk = int(net_chunk)
        self.net_precision = net_precision
        self.net_dtype = NET_DTYPES[net_precision]
        # dtype of the history buffers H_wide / H_narrow of the carry (the network's input dtype)
        self.hist_dtype = np.dtype(np.float64 if self.net_dtype is None else self.net_dtype)
        self.donate_carry = bool(donate_carry)
        self._compiled = {}                            # id(frame function) -> executable of precompile
        super().__init__(*args, **kwargs)

    def _build(self) -> None:
        # the ord11_jax kernel with a single state assembly (module docstring, item 1)
        self._kernel, self.kernel_name = ord11_fast, "ord11_fast (single state assembly of ord11_jax)"
        super()._build()
        hist = self.hist
        self.nn = self.graph.n_junctions - self.nw
        self.net_w = _make_fast_net(self.wide, hist, self.net_dtype)
        self.net_n = _make_fast_net(self.narrow, hist, self.net_dtype)
        slot = np.arange(hist)
        perm = np.empty((hist, NUM_CH * hist), dtype=np.int32)
        for head in range(hist):                       # buffer slot s holds logical sample (s - head) mod hist
            perm[head] = (np.arange(NUM_CH)[:, None] * hist + ((slot - head) % hist)[None, :]).reshape(-1)
        self.perm = jnp.asarray(perm)
        self.col0 = [ch * hist for ch in range(NUM_CH)]
        if self.donate_carry:
            self._jit_donating()

    # ------------------------------------------------------- donated carry
    def _jit_donating(self) -> None:
        """The frame functions of ``TissueSolver._build`` again, jitted with the carry donated (donate_argnums=(0,)).

        XLA may then write the new carry into the buffers of the argument (the history buffers are updated in place
        by the scan), so a frame holds one carry instead of the argument plus the result.  A donated carry is
        deleted by the call: the caller keeps copies of what it still needs, and compiles frame functions with
        ``precompile`` (lowering only) instead of running throw-away frames from a carry it still uses.  The same
        functions, the same structure (the coarse grid is the fine one without ``adaptive_dt``)."""
        def jit(nsub, h, P):
            return jax.jit(self._make_run_frame(nsub, h, P), donate_argnums=(0,))

        self._run_frame_fine = jit(self.substeps, self.dt_fine_ms, self.P_fine)
        self._run_frame_coarse = jit(1, self.dt_fml_ms, self.P_coarse) if self.adaptive_dt else self._run_frame_fine
        self._run_frame = self._run_frame_fine
        if self.stop_pacing_after_beat is not None:
            P_fine_off = dict(self.P_fine, stim_amp=0.0)
            P_coarse_off = dict(self.P_coarse, stim_amp=0.0)
            self._run_frame_fine_off = jit(self.substeps, self.dt_fine_ms, P_fine_off)
            self._run_frame_coarse_off = (jit(1, self.dt_fml_ms, P_coarse_off) if self.adaptive_dt
                                          else self._run_frame_fine_off)

    def precompile(self, carry, n_frames: int) -> int:
        """Compile every frame function that frames 0 .. ``n_frames`` - 1 use, for the shapes of ``carry``, without
        running a frame (``lower(...).compile()``: ``carry`` is neither read nor donated); ``advance`` then calls
        the compiled executables.  Returns the number of distinct frame functions."""
        self._compiled = {}
        spf = self.steps_per_frame
        for f in range(int(n_frames)):
            fn = self._frame_function(f)
            if id(fn) not in self._compiled:
                self._compiled[id(fn)] = fn.lower(carry, jnp.int64(f * spf)).compile()
        return len(self._compiled)

    def advance(self, carry, f: int):
        """``TissueSolver.advance``, through the executable of ``precompile`` when there is one."""
        exe = self._compiled.get(id(self._frame_function(f)))
        if exe is None:
            return super().advance(carry, f)
        return exe(carry, jnp.int64(f * self.steps_per_frame))

    def run(self, *args, **kwargs):
        """``TissueSolver.run``; not with ``donate_carry`` (it runs throw-away frames from a carry it reuses)."""
        if self.donate_carry:
            raise RuntimeError("donate_carry: TissueSolver.run reuses a carry after a frame consumed it; drive the "
                               "solver with precompile + advance, handing every carry over once (run3d._run)")
        return super().run(*args, **kwargs)

    # ------------------------------------------------------------ histories
    def _swap_channels(self, H):
        """Exchange the two cells of a junction: channels (0,1), (2,3), (4,5) swap, slots stay."""
        h = self.hist
        return jnp.concatenate((H[:, h:2 * h], H[:, :h], H[:, 3 * h:4 * h], H[:, 2 * h:3 * h],
                                H[:, 5 * h:], H[:, 4 * h:5 * h]), axis=1)

    def _orient_fast(self, v0, lead_B, active_prev, Hw, Hn):
        if self.orientation == "fixed":
            return lead_B, active_prev, Hw, Hn
        thr = self.orientation_threshold_mv
        vA, vB = v0[self.A], v0[self.B]
        active = (vA > thr) | (vB > thr)
        onset = active & jnp.logical_not(active_prev)
        decided = onset & (jnp.abs(vB - vA) > self.orientation_tie_mv)     # ties keep their flag
        new_lead = jnp.where(decided, vB > vA, lead_B)
        flip = new_lead != lead_B
        nw = self.nw
        if self.net_chunk > 0:
            Hw = self._swap_rows_batched(Hw, flip[:nw]) if nw > 0 else Hw
            Hn = self._swap_rows_batched(Hn, flip[nw:]) if self.nn > 0 else Hn
            return new_lead, active, Hw, Hn

        def swap_block(H, f):
            # swap only the flipped rows (gather, exchange, scatter back); a step with more than
            # FLIP_ROWS flips falls back to the whole-buffer swap.  Pure data movement, bitwise the same.
            n = H.shape[0]
            k = min(FLIP_ROWS, n)

            def few(x):
                idx = jnp.nonzero(f, size=k, fill_value=n)[0]
                rows = self._swap_channels(x[jnp.minimum(idx, n - 1)])
                return x.at[idx].set(rows, mode="drop")

            def many(x):
                return jnp.where(f[:, None], self._swap_channels(x), x)

            return lax.cond(jnp.sum(f) <= k, few, many, H)

        def swap(buffers):
            a, b = buffers
            if nw > 0:
                a = swap_block(a, flip[:nw])
            if self.nn > 0:
                b = swap_block(b, flip[nw:])
            return a, b

        Hw, Hn = lax.cond(jnp.any(flip), swap, lambda buffers: buffers, (Hw, Hn))
        return new_lead, active, Hw, Hn

    def _swap_rows_batched(self, H, f):
        """The orientation swap of the low-memory mode (``net_chunk`` > 0): the flipped rows of ``H`` exchanged
        FLIP_ROWS at a time, in place, with no conditional on the buffer.

        The default path selects between ``few`` (one gather/scatter of up to FLIP_ROWS rows) and ``many`` (a select
        over the whole buffer) under ``lax.cond(any(flip))``; XLA gives a conditional's result its own buffer, so
        that path copies the history buffer every macro step, and ``many`` adds a whole-buffer temporary.  Here the
        indices of the flipped rows (sorted, padded with n) are taken once and a ``while_loop`` runs
        ceil(flips / FLIP_ROWS) batches (none in a step without a flip): gather, exchange the channels, scatter back
        (padding dropped).  Bitwise the swap of the default path, with a temporary of FLIP_ROWS rows."""
        n = H.shape[0]
        k = min(FLIP_ROWS, n)
        rows_flipped = jnp.nonzero(f, size=-(-n // k) * k, fill_value=n)[0]
        count = jnp.sum(f)

        def body(state):
            b, x = state
            idx = lax.dynamic_slice_in_dim(rows_flipped, b * k, k)
            return b + 1, x.at[idx].set(self._swap_channels(x[jnp.minimum(idx, n - 1)]), mode="drop")

        return lax.while_loop(lambda state: state[0] * k < count, body, (jnp.int32(0), H))[1]

    def _z_hist(self, Hw, Hn, head):
        perm = self.perm[head]
        return (self.net_w.z_hist(Hw, perm) if self.nw > 0 else None,
                self.net_n.z_hist(Hn, perm) if self.nn > 0 else None)

    def _join(self, parts):
        parts = [p for p in parts if p is not None]
        return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)

    def _net(self, z, ctrl_now):
        """Network output (nj, 2) in network orientation for the frozen history ``z`` (``net_chunk`` rows at a time
        when set; float64 in every precision)."""
        nw, c = self.nw, self.net_chunk
        qw = _by_rows(self.net_w.forward, z[0], ctrl_now[:nw], self.net_w.row_axis, c) if nw > 0 else None
        qn = _by_rows(self.net_n.forward, z[1], ctrl_now[nw:], self.net_n.row_axis, c) if self.nn > 0 else None
        if self.subtract_rest_bias:
            qw = None if qw is None else qw - self.net_w.rest_bias
            qn = None if qn is None else qn - self.net_n.rest_bias
        return self._join((qw, qn))

    def _jac(self, z, ctrl_now, lead_B):
        """2-column voltage Jacobian per junction in cell orientation (see ``_fml_and_jac``; chunked as ``_net``)."""
        nw, c = self.nw, self.net_chunk
        jac_net = self._join((
            _by_rows(self.net_w.jacobian, z[0], ctrl_now[:nw], self.net_w.row_axis, c) if nw > 0 else None,
            _by_rows(self.net_n.jacobian, z[1], ctrl_now[nw:], self.net_n.row_axis, c) if self.nn > 0 else None))
        return jnp.where(lead_B[:, None, None], jac_net[:, ::-1, ::-1], jac_net)

    def _push(self, Hw, Hn, head, q_net, ctrl_now):
        """Overwrite the oldest sample of every channel with the committed one (rounded to the buffer's dtype)."""
        sample = jnp.concatenate((q_net, ctrl_now), axis=1)             # (nj, 6)
        if self.net_dtype is not None:
            sample = sample.astype(self.net_dtype)
        nw = self.nw
        for ch, col in enumerate(self.col0):
            if nw > 0:
                Hw = lax.dynamic_update_slice(Hw, sample[:nw, ch:ch + 1], (jnp.int32(0), col + head))
            if self.nn > 0:
                Hn = lax.dynamic_update_slice(Hn, sample[nw:, ch:ch + 1], (jnp.int32(0), col + head))
        return Hw, Hn

    def histories(self, carry):
        """(qoi, ctrl) of ``TissueSolver`` (shape (nj, 2, M+1) and (nj, 4, M+1), oldest first)."""
        hist, nj = self.hist, self.graph.n_junctions
        H = np.concatenate((np.asarray(carry[3]), np.asarray(carry[4])), axis=0).reshape(nj, NUM_CH, hist)
        H = np.roll(H, -int(carry[9]), axis=2)
        return H[:, :NUM_QOI], H[:, NUM_QOI:]

    # -------------------------------------------------------------- stepping
    def _ionic(self, v, vb, G, t, P):
        Iion, _, G_new, _ = self._kernel(self._stim_time(t), jnp.concatenate((v, vb, G)), P, self.S)
        return Iion[:self.N], Iion[self.N:], G_new

    def _voltage(self, v, vb, iion, iion_b, cell_q, h):
        """Voltage part of ``TissueSolver._micro`` (same operations in the same order)."""
        N, C = self.N, self.C
        if self.n_lat and self.g_lat > 0.0:
            cell_q = cell_q + self._lateral_q(v)
        v_new = v - (h / C) * (iion + cell_q)
        if not self.use_boundary:
            return v_new, vb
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
        return v_new, vb_new

    def _micro(self, v, vb, G, cell_q, t, h, P):
        iion, iion_b, G_new = self._ionic(v, vb, G, t, P)
        v_new, vb_new = self._voltage(v, vb, iion, iion_b, cell_q, h)
        return v_new, vb_new, G_new

    def _integrate_from(self, first, v, vb, q_left, q_right, t0, nsub, h, P):
        """``_integrate`` given the ionic evaluation ``first`` at the start of the interval."""
        iion, iion_b, G = first
        for s in range(nsub):
            if s > 0:
                iion, iion_b, G = self._ionic(v, vb, G, t0 + s * h, P)
            alpha = (s + 1) / nsub
            q = q_left + alpha * (q_right - q_left)
            v, vb = self._voltage(v, vb, iion, iion_b, self._cell_q(q), h)
        return v, vb, G

    def _linear_direction(self, jac, residual, weight_ms):
        """``TissueSolver._linear_direction`` with a 12-vector GMRES cycle (same tolerance and budget)."""
        if self.linear_solver == "dense":
            return super()._linear_direction(jac, residual, weight_ms)
        from jax.scipy.sparse.linalg import gmres

        c = weight_ms / self.C * self.kcl_scale
        A, B, N = self.A, self.B, self.N

        def matvec(x):
            xa, xb = x[A], x[B]
            y = jnp.zeros((N,)).at[A].add(c * (jac[:, 0, 0] * xa + jac[:, 0, 1] * xb))
            y = y.at[B].add(c * (jac[:, 1, 0] * xa + jac[:, 1, 1] * xb))
            return x + y

        delta, _ = gmres(matvec, -residual, tol=1.0e-12, atol=0.0, restart=12, maxiter=50,
                         solve_method="batched")
        return delta

    def _picard(self, v0, vb0, G0, z, q_left, t0, nsub, h, P, lead_B, act, t1):
        """Jacobian-free implicit endpoint iteration (relaxed Picard); never falls back to a linear solve.

        Starts from the held-current predictor.  History, orientation and the macro-start state stay frozen; every
        trial integrates again from that state with the current ``_q_right`` at the guess (envelope mask fixed at the
        predictor endpoint), and the gate inputs follow the latest trial, as in the linearized solver.  Update
        v_guess <- v_guess - omega r, omega = ``picard_relax`` halved (not below coupling_min_relax) after a trial
        whose residual grew.  Stopping test (max|r| < coupling_tol_mv), commit and mismatch as in the linearized solver.
        """
        first = self._ionic(v0, vb0, G0, t0, P)

        def integrate(q_right):
            return self._integrate_from(first, v0, vb0, q_left, q_right, t0, nsub, h, P)

        def trial(guess, gates):
            cn = self._ctrl_now(guess, gates, lead_B, env)
            q = self._q_right(self._q_to_cells(self._net(z, cn), lead_B), guess, env)
            v, vb, G = integrate(q)
            r = guess - v
            return v, vb, G, q, r, jnp.max(jnp.abs(r))

        guess, _, G_p = integrate(q_left)
        env = self._envelope_mask(guess, G_p, act, t1)       # fixed for the whole step; None when off
        v, vb, G, q, r, err = trial(guess, G0)
        state = dict(it=jnp.int32(1), guess=guess, v=v, vb=vb, G=G, q=q, r=r, err=err,
                     omega=jnp.float64(self.picard_relax), previous=jnp.float64(jnp.inf))

        def cond(s):
            return (s["err"] >= self.coupling_tol_mv) & jnp.isfinite(s["err"]) & (s["it"] < self.coupling_iters)

        def body(s):
            omega = jnp.where(s["err"] > s["previous"],
                              jnp.maximum(0.5 * s["omega"], self.coupling_min_relax), s["omega"])
            guess = s["guess"] - omega * s["r"]
            v, vb, G, q, r, err = trial(guess, s["G"])
            return dict(it=s["it"] + 1, guess=guess, v=v, vb=vb, G=G, q=q, r=r, err=err,
                        omega=omega, previous=s["err"])

        s = lax.while_loop(cond, body, state)
        cn = self._ctrl_now(s["v"], s["G"], lead_B, env)
        q_net = self._net(z, cn)
        q_commit = self._q_right(self._q_to_cells(q_net, lead_B), s["v"], env)
        mismatch = jnp.max(jnp.abs(q_commit - s["q"]))
        converged = jnp.isfinite(s["err"]) & (s["err"] < self.coupling_tol_mv)
        return (s["v"], s["vb"], s["G"], cn, q_net, q_commit, s["err"], s["it"], converged, mismatch, env)

    def _anderson(self, v0, vb0, G0, z, q_left, t0, nsub, h, P, lead_B, act, t1):
        """Jacobian-free implicit endpoint iteration: Anderson acceleration (type II, depth m = ``anderson_m``,
        mixing 1; Walker & Ni, SIAM J. Numer. Anal. 49 (2011) 1715) of the fixed-point map of ``_picard``.

        g(x) = v_t(x) is the endpoint cell voltage after integrating the macro step from the frozen start state with
        the trial current at the guess x, f(x) = g(x) - x its residual (= -r of the other solvers); a trial is one
        network evaluation and one integration.  From x_0 = the held-current predictor endpoint:

            buffer empty:  x_{k+1} = g_k                                   (a plain Picard step)
            else:          x_{k+1} = g_k - dG gamma,   (dF^T dF + lam I) gamma = dF^T f_k,
                           lam = 1e-12 max diag(dF^T dF) + 1e-300,

        with the stored differences dF = f_{j+1} - f_j, dG = g_{j+1} - g_j (lam only guards nearly dependent
        columns).  A trial whose max|f| grew empties the buffer (restart; that pair is not stored); otherwise the
        pair is written into slot ``pos`` (0 after a restart, then cyclically), overwriting the oldest once m are
        stored.  The buffers have the fixed shape (m, N) (2 m N numbers, no Jacobian); ``n`` slots are in use, the
        unused ones are zero and masked (gamma = 0).

        Stopping test, gates and commit as in ``_picard``: iterate while max|f| >= coupling_tol_mv, f finite and
        fewer than coupling_iters trials; the h j inputs of the first trial come from the start gates G0, those of
        every later trial from the gates of the latest trial; the accepted state is the last trial's (v_t, patch
        voltages, gates) and is committed with those gates; mismatch = max|q_commit - q of the last trial|.
        """
        m = self.anderson_m
        first = self._ionic(v0, vb0, G0, t0, P)

        def integrate(q_right):
            return self._integrate_from(first, v0, vb0, q_left, q_right, t0, nsub, h, P)

        def trial(guess, gates):
            cn = self._ctrl_now(guess, gates, lead_B, env)
            q = self._q_right(self._q_to_cells(self._net(z, cn), lead_B), guess, env)
            v, vb, G = integrate(q)
            f = v - guess
            return v, vb, G, q, f, jnp.max(jnp.abs(f))

        guess, _, G_p = integrate(q_left)
        env = self._envelope_mask(guess, G_p, act, t1)       # fixed for the whole step; None when off
        v, vb, G, q, f, err = trial(guess, G0)
        empty = jnp.zeros((m, self.N))
        state = dict(it=jnp.int32(1), v=v, vb=vb, G=G, q=q, f=f, err=err, dF=empty, dG=empty,
                     n=jnp.int32(0), pos=jnp.int32(0))
        slots = jnp.arange(m)

        def cond(s):
            return (s["err"] >= self.coupling_tol_mv) & jnp.isfinite(s["err"]) & (s["it"] < self.coupling_iters)

        def body(s):
            dF, dG = s["dF"], s["dG"]
            gram = dF @ dF.T                                                  # (m, m)
            lam = 1.0e-12 * jnp.max(jnp.diag(gram)) + 1.0e-300
            gamma = jnp.linalg.solve(gram + lam * jnp.eye(m), dF @ s["f"])
            gamma = jnp.where(slots < s["n"], gamma, 0.0)
            guess = jnp.where(s["n"] > 0, s["v"] - gamma @ dG, s["v"])
            v, vb, G, q, f, err = trial(guess, s["G"])
            grew = err > s["err"]                                             # restart: empty the buffer
            dF = jnp.where(grew, 0.0, dF.at[s["pos"]].set(f - s["f"]))
            dG = jnp.where(grew, 0.0, dG.at[s["pos"]].set(v - s["v"]))
            n = jnp.where(grew, 0, jnp.minimum(s["n"] + 1, m)).astype(jnp.int32)
            pos = jnp.where(grew, 0, (s["pos"] + 1) % m).astype(jnp.int32)
            return dict(it=s["it"] + 1, v=v, vb=vb, G=G, q=q, f=f, err=err, dF=dF, dG=dG, n=n, pos=pos)

        s = lax.while_loop(cond, body, state)
        cn = self._ctrl_now(s["v"], s["G"], lead_B, env)
        q_net = self._net(z, cn)
        q_commit = self._q_right(self._q_to_cells(q_net, lead_B), s["v"], env)
        mismatch = jnp.max(jnp.abs(q_commit - s["q"]))
        converged = jnp.isfinite(s["err"]) & (s["err"] < self.coupling_tol_mv)
        return (s["v"], s["vb"], s["G"], cn, q_net, q_commit, s["err"], s["it"], converged, mismatch, env)

    def _solve_linearized(self, v0, vb0, G0, z, q_left, t0, nsub, h, P, lead_B, act, t1):
        """``TissueSolver._macro_implicit`` with the frozen-history network and the lazy Jacobian."""
        tol, iters_max = self.coupling_tol_mv, self.coupling_iters
        weight_ms = h * (nsub + 1) / 2.0                     # sum_r dt_r * alpha_r
        ls_max = self.line_search_max
        first = self._ionic(v0, vb0, G0, t0, P)              # shared by the predictor and every trial

        def integrate(q_right):
            return self._integrate_from(first, v0, vb0, q_left, q_right, t0, nsub, h, P)

        def trial(v_guess, G_latest):
            cn = self._ctrl_now(v_guess, G_latest, lead_B, env)
            q_t = self._q_right(self._q_to_cells(self._net(z, cn), lead_B), v_guess, env)
            v_t, vb_t, G_t = integrate(q_t)
            r = v_guess - v_t
            return cn, q_t, v_t, vb_t, G_t, r, jnp.max(jnp.abs(r)), jnp.linalg.norm(r)

        # held-current predictor: its endpoint is the first guess; the first trial takes h j from the start gates G0
        v_guess, _, G_p = integrate(q_left)
        env = self._envelope_mask(v_guess, G_p, act, t1)     # fixed for the whole step; None when off
        cn, q_t, v_t, vb_t, G_t, r, max_r, norm_r = trial(v_guess, G0)
        state = dict(
            it=jnp.int32(1), v_guess=v_guess, G_latest=G_t, relax=jnp.float64(self.coupling_relax),
            prev_res=jnp.float64(jnp.inf), converged=max_r < tol,
            v_acc=v_t, vb_acc=vb_t, q_acc=q_t, cn=cn, r=r, max_r=max_r, norm_r=norm_r,
        )

        def cond(s):
            return jnp.logical_and(jnp.logical_not(s["converged"]), s["it"] <= iters_max)

        def body(s):
            # the network Jacobian at the (clipped) inputs of the latest trial, whose guess is s["v_guess"]
            jac = self._jac_eff(self._jac(z, s["cn"], lead_B), s["v_guess"], env)
            delta = self._linear_direction(jac, s["r"], weight_ms)
            finite = jnp.all(jnp.isfinite(delta))
            delta = jnp.where(finite, delta, 0.0)

            ls = dict(scale=jnp.float64(1.0), tries=jnp.int32(0), accepted=jnp.bool_(False),
                      v_guess=s["v_guess"], G_latest=s["G_latest"], v_acc=s["v_acc"], vb_acc=s["vb_acc"],
                      q_acc=s["q_acc"], r=s["r"], max_r=s["max_r"], norm_r=s["norm_r"])

            def ls_cond(st):
                return jnp.logical_and(jnp.logical_and(st["tries"] < ls_max, jnp.logical_not(st["accepted"])), finite)

            def ls_body(st):
                guess = s["v_guess"] + st["scale"] * delta
                q_l = self._q_right(
                    self._q_to_cells(self._net(z, self._ctrl_now(guess, st["G_latest"], lead_B, env)), lead_B),
                    guess, env)
                v_l, vb_l, G_l = integrate(q_l)
                r_l = guess - v_l
                norm_l = jnp.linalg.norm(r_l)
                ok = norm_l < st["norm_r"]

                def pick(a, b):
                    return jnp.where(ok, a, b)
                return dict(
                    scale=jnp.where(ok, st["scale"], 0.5 * st["scale"]), tries=st["tries"] + 1, accepted=ok,
                    v_guess=pick(guess, st["v_guess"]), G_latest=G_l,
                    v_acc=pick(v_l, st["v_acc"]), vb_acc=pick(vb_l, st["vb_acc"]), q_acc=pick(q_l, st["q_acc"]),
                    r=pick(r_l, st["r"]), max_r=jnp.where(ok, jnp.max(jnp.abs(r_l)), st["max_r"]),
                    norm_r=jnp.where(ok, norm_l, st["norm_r"]),
                )

            lsr = lax.while_loop(ls_cond, ls_body, ls)
            converged = lsr["max_r"] < tol
            relax = jnp.where(jnp.logical_and(jnp.logical_not(lsr["accepted"]), lsr["max_r"] > 0.95 * s["prev_res"]),
                              jnp.maximum(0.5 * s["relax"], self.coupling_min_relax), s["relax"])
            v_guess = jnp.where(lsr["accepted"], lsr["v_guess"], lsr["v_guess"] - relax * lsr["r"])
            prev_res = lsr["max_r"]
            do_trial = jnp.logical_and(jnp.logical_not(converged), s["it"] < iters_max)

            def new_trial(_):
                cn, q_t, v_t, vb_t, G_t, r, max_r, norm_r = trial(v_guess, lsr["G_latest"])
                return dict(it=s["it"] + 1, v_guess=v_guess, G_latest=G_t, relax=relax, prev_res=prev_res,
                            converged=max_r < tol, v_acc=v_t, vb_acc=vb_t, q_acc=q_t, cn=cn, r=r,
                            max_r=max_r, norm_r=norm_r)

            def keep(_):
                # the loop ends after this state (converged, or the sentinel it = max+1), so its cn is never used
                return dict(it=jnp.where(converged, s["it"], jnp.int32(iters_max + 1)), v_guess=v_guess,
                            G_latest=lsr["G_latest"], relax=relax, prev_res=prev_res,
                            converged=converged, v_acc=lsr["v_acc"], vb_acc=lsr["vb_acc"], q_acc=lsr["q_acc"],
                            cn=s["cn"], r=lsr["r"], max_r=lsr["max_r"], norm_r=lsr["norm_r"])

            return lax.cond(do_trial, new_trial, keep, None)

        s = lax.while_loop(cond, body, state)
        # commit: raw network output and its (clipped) inputs go to the history, as in the explicit scheme
        ctrl_now = self._ctrl_now(s["v_acc"], s["G_latest"], lead_B, env)
        q_net = self._net(z, ctrl_now)
        q_commit = self._q_right(self._q_to_cells(q_net, lead_B), s["v_acc"], env)
        mismatch = jnp.max(jnp.abs(q_commit - s["q_acc"]))
        return (s["v_acc"], s["vb_acc"], s["G_latest"], ctrl_now, q_net, q_commit, s["max_r"],
                jnp.minimum(s["it"], iters_max), s["converged"], mismatch, env)

    def _explicit(self, v0, vb0, G0, z, q_left, t0, nsub, h, P, lead_B, act, t1):
        """``TissueSolver._macro_explicit`` (one predictor-corrector pass) with the frozen-history network and the
        first ionic evaluation shared by the predictor and the corrector."""
        first = self._ionic(v0, vb0, G0, t0, P)              # shared by the predictor and the corrector
        v_p, vb_p, G_p = self._integrate_from(first, v0, vb0, q_left, q_left, t0, nsub, h, P)
        env = self._envelope_mask(v_p, G_p, act, t1)
        q_hat = self._q_right(
            self._q_to_cells(self._net(z, self._ctrl_now(v_p, G_p, lead_B, env)), lead_B), v_p, env)
        v_c, vb_c, G_c = self._integrate_from(first, v0, vb0, q_left, q_hat, t0, nsub, h, P)
        correction = jnp.max(jnp.abs(v_c - v_p))
        accept = correction <= self.max_corrector_mv
        v = jnp.where(accept, v_c, v_p)
        vb = jnp.where(accept, vb_c, vb_p)
        G = jnp.where(accept, G_c, G_p)
        ctrl_now = self._ctrl_now(v, G, lead_B, env)
        q_net = self._net(z, ctrl_now)
        q_commit = self._q_right(self._q_to_cells(q_net, lead_B), v, env)
        return v, vb, G, ctrl_now, q_net, q_commit, correction, jnp.int32(1), accept, jnp.float64(0.0), env

    def _macro(self, carry, k, nsub, h, P):
        v0, vb0, G0, Hw, Hn, q_left, act, lead_B, active_prev, head = carry
        H = self.dt_fml_ms
        t0 = k * H
        t1 = (k + 1) * H
        lead_B, active_prev, Hw, Hn = self._orient_fast(v0, lead_B, active_prev, Hw, Hn)
        z = self._z_hist(Hw, Hn, head)                      # the history is frozen within the step
        if self.scheme == "implicit":
            step = {"linearized": self._solve_linearized, "picard": self._picard,
                    "anderson": self._anderson}[self.implicit_solver]
        else:
            step = self._explicit
        (v, vb, G, ctrl_now, q_net, q_commit, residual, iters, converged, mismatch, env) = step(
            v0, vb0, G0, z, q_left, t0, nsub, h, P, lead_B, act, t1)
        Hw, Hn = self._push(Hw, Hn, head, q_net, ctrl_now)
        head = (head + 1) % self.hist
        act = self._activation(act, v0, v, t1)
        probes = {
            "t": t1, "v_probe": v[self.probe_idx], "vmin": jnp.min(v), "vmax": jnp.max(v),
            "residual": residual, "iters": iters, "converged": converged,
            "mismatch": mismatch, "n_lead_B": jnp.sum(lead_B),
            "n_envelope": self._envelope_active(v, env),
        }
        probes = self._record_currents(probes, t1, v, vb, G, q_commit, P)
        return (v, vb, G, Hw, Hn, q_commit, act, lead_B, active_prev, head), probes

    def initial_carry(self):
        v, vb, G, qoi, ctrl, q_left, act, lead_B, active_prev = super().initial_carry()
        nj, nw = self.graph.n_junctions, self.nw
        H = jnp.concatenate((qoi.reshape(nj, -1), ctrl.reshape(nj, -1)), axis=1)     # head = 0: logical order
        if self.net_dtype is not None:
            H = H.astype(self.net_dtype)            # the float64 rest state rounded into the float32 buffers
        return (v, vb, G, H[:nw], H[nw:], q_left, act, lead_B, active_prev, jnp.int32(0))

    def initial_carry_chunked(self, chunk_rows: int = 131072):
        """``initial_carry`` with bounded memory, for blocks of a million junctions on a 16 GB GPU.

        The same state: every junction starts from the rest history (zero currents, the rest controls in every
        slot), its first output q0 is committed into the newest slot.  ``initial_carry`` builds the whole
        (junctions x 310) network input at once (about 12 GB for the 100 x 100 x 40 block); here q0 is evaluated
        ``chunk_rows`` junctions at a time.  The rows of a junction do not interact, so the state equals
        ``initial_carry`` up to the rounding of the matrix products, which may depend on the batch size.  q0 is the
        float64 network output in every ``net_precision`` (mixed: rounded into the float32 buffers, as
        ``initial_carry`` and as ``engine_torch`` loads a carry); the buffers are assembled on the host in their
        dtype and copied to the device once, so the carry's arrays are the only full-size device buffers left.
        """
        N, NB, nj, nw, hist = self.N, self.NB, self.graph.n_junctions, self.nw, self.hist
        v = jnp.full((N,), self.rest_voltage_mv, dtype=jnp.float64)
        vb = jnp.full((NB,), self.rest_voltage_mv, dtype=jnp.float64)
        G = jnp.asarray(self.gating_rest, dtype=jnp.float64)
        lead_B = jnp.zeros((nj,), dtype=bool)
        active_prev = jnp.zeros((nj,), dtype=bool)
        ctrl_rest = self._ctrl_now(v, G, lead_B)                                     # (nj, 4)
        forward = jax.jit(lambda qoi, ctrl, now, hidden, out: fml_forward(qoi, ctrl, now, hidden, out))
        q0 = np.empty((nj, NUM_QOI))
        for lo, hi, model in ((0, nw, self.wide), (nw, nj, self.narrow)):
            for a in range(lo, hi, int(chunk_rows)):
                b = min(a + int(chunk_rows), hi)
                now = ctrl_rest[a:b]
                q = forward(jnp.zeros((b - a, NUM_QOI, hist)), jnp.repeat(now[..., None], hist, axis=2), now,
                            model.hidden, model.out)
                if self.subtract_rest_bias:
                    q = q - jnp.asarray(model.rest_bias)
                q0[a:b] = np.asarray(q)
        # history buffers in the layout of the network input, head = 0 (oldest sample first): channel ch fills
        # the columns ch * hist ... ch * hist + hist - 1; the currents are zero except the newest sample q0
        H = np.zeros((nj, NUM_CH * hist), dtype=self.hist_dtype)
        H[:, hist - 1] = q0[:, 0]
        H[:, 2 * hist - 1] = q0[:, 1]
        cr = np.asarray(ctrl_rest)
        for c in range(NUM_CTRL):
            H[:, (NUM_QOI + c) * hist:(NUM_QOI + c + 1) * hist] = cr[:, c:c + 1]
        q0 = jnp.asarray(q0)
        q_left = self._gap_junction_share(self._q_to_cells(q0, lead_B), v)
        act = -jnp.ones((self.nbeats, N), dtype=jnp.float64)
        return (v, vb, G, jnp.asarray(H[:nw]), jnp.asarray(H[nw:]), q_left, act, lead_B, active_prev, jnp.int32(0))
