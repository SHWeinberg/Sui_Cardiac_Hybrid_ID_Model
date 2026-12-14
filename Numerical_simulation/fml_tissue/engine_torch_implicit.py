"""GPU engine: the implicit (macro-endpoint) scheme of ``FastTissueSolver`` on CUDA, Jacobian-free (torch + NVRTC).

The implicit scheme finds, every macro step, the endpoint cell voltages v with R(v) = v - Psi(q_right(v)) = 0:
q_right(v) is the current committed at the endpoint state v (the networks at the inputs of v, the extra
gap-junction share at v, the plateau-envelope current; ``TissueSolver._q_right``), Psi integrates the step from
its start state with that current.  This engine runs the Jacobian-free solvers of the JAX engine
(``FastTissueSolver._picard`` / ``_anderson``; the linearized solver is not available here) on the kernels and
buffers of ``engine_torch.TorchExplicitEngine`` (history, network activations and states, each held once and
updated in place); ``step`` reuses its ``_begin``, ``_trial`` and ``_finish``.

Macro step k with one micro-step (h = H = 0.02 ms; the engine refuses anything else), in the order of
``FastTissueSolver._macro``:

  1. ``_begin``: orientation flags from the start voltages V0 (histories swapped where a flag flips); ORd11 once at
     (V0, G0) -> Iion, G1.  The kernel sees (t, V, states) only, not the junction currents, so with one micro-step
     every integration of the step starts with this evaluation and Psi(q) is the voltage kernel alone (cells by
     forward Euler, terminal patches implicit, the currents q in place of q_left).  The predictor, the voltage
     kernel with the held current q_left, gives the first guess x0; the plateau-envelope mask is decided there
     (end gates G1, activation times before the step) and kept for every trial and the commit.
  2. trial at the guess x (``_trial``): network inputs at x with the h j of the gates G and the fixed mask -> the
     two networks -> q = q_right(x) in cell orientation -> the voltage kernel from V0 with q -> v_t (cells and
     patches) -> r = x - v_t, err = max |r| (one device -> host copy per trial: the stopping test).  The first
     trial takes the h j inputs of the start gates G0, every later one those of G1 (as ``_picard`` with h = H).
  3. the fixed-point solver (below) until err < coupling_tol_mv, err is not finite or coupling_iters trials are done
  4. ``_finish``: the last trial's v_t is accepted (with its patch voltages, gates G1); network inputs at (v, G1)
     -> networks -> commit kernel (q_net and the inputs pushed into history slot ``head``, q_left = the committed
     current); activation times from (V0, v); head += 1, the state buffers swapped.  Commit mismatch:
     max |q_commit - q of the last trial|.

Solvers (``solver``) of the fixed-point map g(x) = v_t(x) (endpoint cell voltages), residual f = g - x = -r:

  ``picard``    ``FastTissueSolver._picard``: x <- x - omega r, omega = picard_relax (1) halved (not below
                coupling_min_relax) after a trial whose err grew.
  ``anderson``  Anderson acceleration (type II, depth m = ``anderson_m``, mixing 1; Walker & Ni, SIAM J. Numer.
                Anal. 49 (2011) 1715): with the differences dF = f_{k+1} - f_k, dG = g_{k+1} - g_k of the last
                (up to) m accepted pairs, x_{k+1} = g_k - dG gamma, (dF^T dF + lam I) gamma = dF^T f_k,
                lam = 1e-12 max diag(dF^T dF) + 1e-300; an empty buffer gives the plain Picard step x_{k+1} = g_k;
                a trial whose max |f| grew empties the buffer (restart, that pair is not stored); the oldest pair is
                overwritten when m are stored.  The m x m system is solved on the host (float64) with the stopping
                test's copy; dF, dG are 2 m N float64 on the GPU (32 MB for m = 5 on the 100 x 100 x 40 block).

Cost per step: one ORd11 evaluation, trials + 1 voltage updates and trials + 1 network evaluations (the explicit
scheme: one ORd11 evaluation, two of each).  Memory beyond ``TorchExplicitEngine``: none for Picard, 2 m + 4
vectors of N float64 for Anderson; no Jacobian, no linear solve over the tissue.  The precision presets are those
of ``TorchExplicitEngine``; the iteration vectors (guess, r) have the storage type of the voltages (float32 only in
fp32), the Anderson columns and the m x m system are float64 in every preset.  Optional ``first_layer_cache``: the
history part of the first layer once per step (``solver_fast`` item 3) for one more (nj, 80) buffer per ensemble
member.

In fp64 the engine agrees with ``FastTissueSolver(scheme="implicit", implicit_solver="picard" | "anderson",
dt_fine_ms=0.02)`` at rounding level.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from fml_tissue import ord11_cuda
from fml_tissue.engine_torch import _KERNELS, TorchExplicitEngine

IMPLICIT_SOLVERS = ("picard", "anderson")

# compiled together with engine_torch._KERNELS (same ION_T / NET_T typedefs)
_IMPLICIT_KERNELS = r"""
// implicit, first_layer_cache: z = relu(z_hist + ctrl_now W_now) on the n rows of one junction block (row-major
// (n, width); the four current-time inputs are rows now_row.. of Buf, columns c0..); NaN passes the ReLU
extern "C" __global__ void first_layer(const net_t* __restrict__ zh, const net_t* __restrict__ Buf,
                                       const net_t* __restrict__ Wn, net_t* __restrict__ z,
                                       const int n, const int width, const int nj, const int now_row, const int c0)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)n * width) return;
    const int j = (int)(i / width), c = (int)(i % width);
    net_t acc = zh[i];
    for (int k = 0; k < 4; ++k)
        acc += Buf[(long long)(now_row + k) * nj + c0 + j] * Wn[k * width + c];
    z[i] = acc < (net_t)0 ? (net_t)0 : acc;
}
"""


class TorchImplicitEngine(TorchExplicitEngine):
    """Implicit scheme of a ``FastTissueSolver`` built with ``scheme="implicit"`` and h = H (``ref``: constants,
    networks, initial state) on one GPU, with a Jacobian-free fixed-point solver (module docstring).

    ``solver`` picard | anderson; ``coupling_tol_mv``, ``coupling_iters``, ``picard_relax``, ``coupling_min_relax``
    default to the values of ``ref`` (the JAX engine's settings), ``anderson_m`` to ``ref.anderson_m`` when the
    reference has one, else 5.  After ``run_steps`` the per-step records of those steps are in ``self.records``
    (iters, residual_mv, converged, mismatch_ua: the probes of the JAX engine).

    ``first_layer_cache`` (off by default): the history part of the first layer, z_hist = b1 + H W_hist[perm[head]]
    (``solver_fast`` item 3), is computed once per step after the orientation swap (the history is frozen until
    the commit's push) and every evaluation of the step adds only the four current-time inputs, z = z_hist +
    ctrl_now W_now: one (n, 306) x (306, 80) GEMM per step instead of per evaluation, for one (n, 80) buffer per
    block and ensemble member in the network precision (0.38 GB float32 on the 100 x 100 x 40 block)."""

    SCHEMES = ("implicit",)

    def __init__(self, ref, precision: str = "fp64", device: str = "cuda", tf32: bool = False,
                 block: int = 256, fmad: bool = True, fused_epilogue: bool = True, *, solver: str = "picard",
                 coupling_tol_mv: float | None = None, coupling_iters: int | None = None,
                 picard_relax: float | None = None, coupling_min_relax: float | None = None,
                 anderson_m: int | None = None, first_layer_cache: bool = False):
        if solver not in IMPLICIT_SOLVERS:
            raise ValueError(f"solver must be one of {IMPLICIT_SOLVERS}")
        super().__init__(ref, precision=precision, device=device, tf32=tf32, block=block, fmad=fmad,
                         fused_epilogue=fused_epilogue)
        self.solver = solver
        self.tol = float(ref.coupling_tol_mv if coupling_tol_mv is None else coupling_tol_mv)
        self.iters_max = int(ref.coupling_iters if coupling_iters is None else coupling_iters)
        self.omega0 = float(getattr(ref, "picard_relax", 1.0) if picard_relax is None else picard_relax)
        self.min_relax = float(ref.coupling_min_relax if coupling_min_relax is None else coupling_min_relax)
        self.m = int(getattr(ref, "anderson_m", 5) if anderson_m is None else anderson_m)
        if not (self.tol > 0.0 and math.isfinite(self.tol)):
            raise ValueError("coupling_tol_mv must be positive")
        if self.iters_max < 1:
            raise ValueError("coupling_iters must be at least 1")
        if not (0.0 < self.omega0 <= 1.0) or not (0.0 < self.min_relax <= self.omega0):
            raise ValueError("picard_relax in (0, 1] and coupling_min_relax in (0, picard_relax] are required")
        if self.m < 1:
            raise ValueError("anderson_m must be at least 1")
        ion_c = "float" if precision == "fp32" else "double"
        net_c = "double" if precision == "fp64" else "float"
        src = (_KERNELS + _IMPLICIT_KERNELS).replace("ION_T", ion_c).replace("NET_T", net_c)
        opts = None if fmad else ["--fmad=false"]
        self._k["first_layer"] = ord11_cuda.Launcher(torch.cuda._compile_kernel(src, "first_layer", nvcc_options=opts))
        dev, f64 = self.dev, torch.float64
        if solver == "anderson":
            N, m = self.N, self.m
            self.dF = torch.zeros((m, N), dtype=f64, device=dev)          # column i = row i (contiguous)
            self.dG = torch.zeros((m, N), dtype=f64, device=dev)
            self.f_k = torch.empty(N, dtype=f64, device=dev)
            self.g_k = torch.empty(N, dtype=f64, device=dev)
            self.f_new = torch.empty(N, dtype=f64, device=dev)
            self.x_new = torch.empty(N, dtype=f64, device=dev)
            self.pack = torch.zeros(1 + 2 * m, dtype=f64, device=dev)    # err, dF^T dF[col], dF^T f (host copy)
            self.gamma_dev = torch.zeros(m, dtype=f64, device=dev)
            self.gamma_host = torch.zeros(m, dtype=f64).pin_memory()
        self.first_layer_cache = bool(first_layer_cache)
        self.zh = None
        if self.first_layer_cache:
            width = self.z[0].shape[1]
            self.zh = [None if net is None else
                       [torch.empty((net["c1"] - net["c0"], width), dtype=self.net_dtype, device=dev)
                        for _ in net["members"]] for net in self.nets]
        self.records = None

    # ------------------------------------------------------------------ pieces of a step
    def _history_layer(self, Buf, head: int) -> None:
        """first_layer_cache: z_hist = b1 + Buf[history rows]^T Wp[head][history rows], per block and member."""
        nr = self.now_row
        for net, zh in zip(self.nets, self.zh):
            if net is None:
                continue
            X = Buf[:nr, net["c0"]:net["c1"]]
            for m, z in zip(net["members"], zh):
                torch.addmm(m["b1"], X.t(), m["Wp"][head][:nr], out=z)

    def _networks(self, Buf, head: int) -> None:
        """``TorchExplicitEngine._networks``; with first_layer_cache the first layer is z_hist + ctrl_now W_now."""
        if not self.first_layer_cache:
            return super()._networks(Buf, head)
        nr, nj = self.now_row, self.nj
        for net, zh in zip(self.nets, self.zh):
            if net is None:
                continue
            c0, c1 = net["c0"], net["c1"]
            z0, z1 = self.z[0][c0:c1], self.z[1][c0:c1]
            n, width = z0.shape
            for k, (m, z) in enumerate(zip(net["members"], zh)):
                # one pass over (n, width): z_hist read, the 4 x width product added, ReLU, written
                self._k["first_layer"](n * width, [z, Buf, m["Wp"][head][nr:], z0, ("i", n), ("i", width), ("i", nj),
                                                   ("i", nr), ("i", c0)], self.block)
                src, dst = z0, z1
                for Wt, bias in m["layers"]:
                    self._linear_relu(bias, src, Wt, dst)
                    src, dst = dst, src
                torch.addmm(m["bo"], src, m["Wo"], out=self.qnet[c0:c1] if k == 0 else self.qk[c0:c1])
                if k > 0:
                    self.qnet[c0:c1].add_(self.qk[c0:c1])
            if net["K"] > 1:
                self.qnet[c0:c1].div_(net["K"])

    def _go_on(self, err: float, it: int) -> bool:
        """The loop condition of ``_picard``: not converged, finite, trials left."""
        return err >= self.tol and math.isfinite(err) and it < self.iters_max

    def _picard(self, G0, G1, V0, V1, Buf, head: int) -> tuple[int, float]:
        """``FastTissueSolver._picard``: x <- x - omega r, omega halved (>= coupling_min_relax) after a growing err."""
        x = self.X[:self.N]
        err = float(self._trial(G0, V0, V1, Buf, head))
        it, omega, previous = 1, self.omega0, math.inf
        while self._go_on(err, it):
            if err > previous:
                omega = max(0.5 * omega, self.min_relax)
            # guess - omega * r (r is recomputed by the trial; omega = 1 needs no product, 1 * r = r exactly)
            x.sub_(self.r if omega == 1.0 else self.r.mul_(omega))
            previous = err
            err = float(self._trial(G1, V0, V1, Buf, head))
            it += 1
        return it, err

    def _anderson(self, G0, G1, V0, V1, Buf, head: int) -> tuple[int, float]:
        """Anderson acceleration of g(x) = v_t(x) (type II, depth m, mixing 1, restart when max |f| grows).

        One host copy per trial, as Picard: right after a trial the candidate pair dF = f_{k+1} - f_k, dG = g_{k+1}
        - g_k is written into slot ``col`` (the next free one, or the oldest), and the dot products of the stored
        slots with dF[col] and with f_{k+1} are copied to the host together with err.  When the residual grew the
        candidate is dropped (restart: no slot is in use, the next step is x = g); else the host keeps the new
        row/column of dF^T dF (the other entries do not change) and dF^T f_{k+1} for the next solve.  The m x m
        system is solved on the host in float64 and gamma copied back without a synchronisation (pinned buffer)."""
        N, m = self.N, self.m
        x, v = self.X[:N], V1[:N]
        g, f, fn, dF, dG, pack = self.g_k, self.f_k, self.f_new, self.dF, self.dG, self.pack
        err = float(self._trial(G0, V0, V1, Buf, head))
        it = 1
        g.copy_(v)
        torch.sub(g, x, out=f)                             # f_0 = g_0 - x_0
        gram, rhs = np.zeros((m, m)), np.zeros(m)          # dF^T dF, dF^T f_k of the stored slots (host)
        stored, col = 0, 0
        while self._go_on(err, it):
            if stored == 0:
                x.copy_(g)                                 # plain Picard step
            else:
                a = gram[:stored, :stored]
                lam = 1.0e-12 * float(np.max(np.diag(a))) + 1.0e-300
                self.gamma_host[:stored] = torch.from_numpy(np.linalg.solve(a + lam * np.eye(stored), rhs[:stored]))
                gamma = self.gamma_dev[:stored]
                gamma.copy_(self.gamma_host[:stored], non_blocking=True)
                torch.addmv(g, dG[:stored].T, gamma, alpha=-1.0, out=self.x_new)    # x_{k+1} = g_k - dG gamma
                x.copy_(self.x_new)
            e = self._trial(G1, V0, V1, Buf, head)
            it += 1
            use = min(stored + 1, m)                       # the stored slots and slot col
            torch.sub(v, x, out=fn)                        # f_{k+1} = g_{k+1} - x_{k+1}
            torch.sub(fn, f, out=dF[col])                  # candidate pair
            torch.sub(v, g, out=dG[col])
            torch.mv(dF[:use], dF[col], out=pack[1:1 + use])
            torch.mv(dF[:use], fn, out=pack[1 + m:1 + m + use])
            pack[0].copy_(e)
            f.copy_(fn)
            g.copy_(v)
            host = pack.cpu().numpy()                      # the one host copy of the trial
            err_new = float(host[0])
            if err_new > err:
                stored, col = 0, 0                         # residual grew: restart, the pair is not stored
            else:
                gram[col, :use] = host[1:1 + use]
                gram[:use, col] = host[1:1 + use]
                rhs[:use] = host[1 + m:1 + m + use]
                col = (col + 1) % m                        # the oldest pair is overwritten when m are stored
                stored = use
            err = err_new
        return it, err

    # ------------------------------------------------------------------- step
    def step(self, k: int, stim_amp: float = 1.0, mismatch: torch.Tensor | None = None) -> tuple[int, float]:
        """Advance macro step k (t0 = k H -> t1 = (k + 1) H); returns (trials, final err in mV).  ``mismatch``: a
        0-d float64 tensor on the device that receives max |q_commit - q of the last trial| (no host copy)."""
        V0, V1, G0, G1, Buf, head = self._begin(k, stim_amp)
        if self.first_layer_cache:
            self._history_layer(Buf, head)                 # the history is frozen until the commit's push
        trials, err = (self._anderson if self.solver == "anderson" else self._picard)(G0, G1, V0, V1, Buf, head)
        self._finish(k, V0, V1, G1, Buf, head)             # commit at the accepted endpoint V1 with the end gates
        if mismatch is not None:
            torch.amax(self.qt.sub_(self.state["q_left"]).abs_(), out=mismatch)
        return trials, err

    # -------------------------------------------------------------------- run
    def run_steps(self, k0: int, n: int, vrange: torch.Tensor | None = None) -> None:
        """n macro steps from step k0; per-step (vmin, vmax) into ``vrange[n, 2]``; per-step records into
        ``self.records`` (numpy: iters, residual_mv, converged, mismatch_ua; one host copy for the mismatch)."""
        iters = np.zeros(n, dtype=np.int32)
        resid = np.zeros(n, dtype=np.float64)
        mm = torch.zeros(n, dtype=torch.float64, device=self.dev)
        for i in range(n):
            k = k0 + i
            iters[i], resid[i] = self.step(k, self.stim_amp_for_step(k), mismatch=mm[i])
            if vrange is not None:
                lo, hi = torch.aminmax(self.voltages())
                vrange[i, 0] = lo
                vrange[i, 1] = hi
        self.records = dict(iters=iters, residual_mv=resid, converged=np.isfinite(resid) & (resid < self.tol),
                            mismatch_ua=mm.cpu().numpy())
