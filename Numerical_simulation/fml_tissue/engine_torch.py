"""GPU engine: the explicit scheme of ``fml_tissue.solver_fast.FastTissueSolver`` on CUDA (torch + NVRTC).

The explicit scheme is one predictor-corrector pass per macro step.  ``step`` performs the operations of
``FastTissueSolver._macro`` with ``scheme="explicit"`` in the same order, with one micro-step per macro step
(h = H = 0.02 ms):

  1. orientation flags from the voltages at the start of the step; histories swapped where a flag flips
  2. ORd11 on cells + boundary patches at the start state (one fused kernel, ``ord11_cuda``) -> Iion, end gates G1;
     the kernel does not see the junction currents, so predictor and corrector share this evaluation
  3. predictor: the voltage update (cells by forward Euler, terminal patches implicit) with the committed current
     q_left held
  4. plateau-envelope mask of the step, from G1 and the activation times before the step
  5. network inputs at the predicted voltages (lead/trail voltage and 100 h j of G1, plateau envelope); the two
     networks on their junction blocks (cuBLAS: 1 + 3 + 1 GEMMs per block and member)
  6. endpoint current q_hat = q_right(predictor) in cell orientation (rest bias, gap-junction share, envelope
     current); corrector: the voltage update of 3 from the start state with the ramp q_left -> q_hat (one
     micro-step: the current q_hat); trust radius: when the corrector moves any cell voltage by more than
     ``max_corrector_mv`` (default 5 mV) from the predictor, the predictor is kept (voltages and patch voltages;
     the gates are G1 in both)
  7. networks at the accepted state (as in 5), committed currents (as in 6) and push of (q_net, inputs) into the
     circular history; activation times

Cost per step: one ORd11 evaluation, two voltage updates and two network evaluations.

Ensembles (Churchill, Manns, Chen & Xiu, J. Comput. Phys. 474 (2023) 111842, Eq. 3.13): a region whose model is
an ensemble of K maps (``solver_fast._FastEnsembleNet``) is evaluated as K separate networks on the same input
(the shared history buffer and the current controls), in the order of the members (ascending seeds); their
outputs are summed in that order and divided by K, and the mean is committed to the shared history, as in the
JAX fast engine.  A region with one map is the case K = 1.  Cost: K times the network GEMMs of the block; memory:
one more permuted first layer per member (about 5 MB in float32).  The 3-D driver ``numsim.py run3d_gpu`` runs
one map per region.

Data layout chosen for the GPU:
  * history buffer ``Buf[310, nj]``: rows ``ch * hist + slot`` (6 channels x 51 slots, circular, the
    first-layer weights are permuted per head exactly as in the fast engine) and 4 extra rows holding the
    current-time inputs, so the whole first layer is one GEMM ``Buf^T @ Wp[head]``; a network evaluation
    rewrites only the 4 current-time rows (the history rows change only at the orientation swap and the push);
    a pushed sample is one contiguous row per channel (coalesced writes);
  * the per-cell sums of junction currents are gathers over a fixed table (<= 6 junctions per cell) in the
    summation order of the JAX scatter-adds, so they are deterministic (no atomics).

Precision presets:
  ``fp64``        everything in double (agrees with the JAX engine at rounding level);
  ``mixed``       networks (history buffer, weights, GEMMs) in float32 (the maps were trained and are stored
                  in float64); ORd11, voltages, currents in double;
  ``mixed-fast``  float32 networks; ORd11 rates/currents computed in float32 but every state (voltages,
                  gates, concentrations) stored in double and updated with its double value, so increments
                  below the float32 resolution of a state (Na/K concentrations) are kept;
  ``fp32``        everything in float32, states included.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from fml_tissue import ord11_cuda
from fml_tissue.geometry3d import cell_neighbour_tables

NUM_CH = 6
NUM_NOW = 4
PRECISIONS = ("fp64", "mixed", "mixed-fast", "fp32")

_KERNELS = r"""
typedef ION_T ion_t;
typedef NET_T net_t;

// 1. orientation (uses the voltages at the start of the step)
extern "C" __global__ void orient(const ion_t* __restrict__ v, const int* __restrict__ A, const int* __restrict__ B,
                                  unsigned char* __restrict__ lead, unsigned char* __restrict__ active_prev,
                                  net_t* __restrict__ Buf, const int nj, const int hist,
                                  const double thr, const double tie)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nj) return;
    const double vA = (double)v[A[j]], vB = (double)v[B[j]];
    const bool active = (vA > thr) || (vB > thr);
    const bool onset = active && !active_prev[j];
    const bool decided = onset && (fabs(vB - vA) > tie);
    const unsigned char lb = lead[j];
    const unsigned char nl = decided ? (unsigned char)(vB > vA) : lb;
    active_prev[j] = (unsigned char)active;
    if (nl != lb) {
        lead[j] = nl;
        for (int c = 0; c < 6; c += 2) {
            for (int s = 0; s < hist; ++s) {
                const long long r0 = (long long)(c * hist + s) * nj + j;
                const long long r1 = (long long)((c + 1) * hist + s) * nj + j;
                const net_t x = Buf[r0]; Buf[r0] = Buf[r1]; Buf[r1] = x;
            }
        }
    }
}

// 3. voltage step: cells (forward Euler) + implicit terminal patches (TissueSolver._micro)
extern "C" __global__ void voltage(const ion_t* __restrict__ Vc, const ion_t* __restrict__ Iion,
                                   const double* __restrict__ q_left,
                                   const int* __restrict__ jq_idx, const int* __restrict__ jq_side, const int W,
                                   const int* __restrict__ patch_idx, const int PW,
                                   ion_t* __restrict__ Vn, const int N,
                                   const double hC, const double kcl, const int use_kcl,
                                   const int use_boundary, const double a, const double gm, const double denom,
                                   const double ga_d, const double* __restrict__ jw, const int use_jw)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double v = (double)Vc[i];
    const double iion = (double)Iion[i];
    double cq = 0.0;
    for (int k = 0; k < W; ++k) {
        const int jj = jq_idx[i * W + k];
        if (jj < 0) break;
        const double qq = q_left[2 * jj + jq_side[i * W + k]];
        cq += use_jw ? jw[jj] * qq : qq;      // share by axis: per-junction factor share / (2 / ports)
    }
    if (use_kcl) cq = kcl * cq;
    double vn = v - hC * (iion + cq);
    if (use_boundary) {
        double load = 0.0;
        int nbc = 0;
        for (int k = 0; k < PW; ++k) {
            const int p = patch_idx[i * PW + k];
            if (p < 0) break;
            const double vb = (double)Vc[N + p], ib = (double)Iion[N + p];
            const double vbn = (a * vb + gm * vn - ib) / denom;
            load += gm * (vn - vbn);
            ++nbc;
        }
        const double residual = vn - v + hC * (iion + cq + load);
        const double diagonal = 1.0 + hC * (double)nbc * ga_d;
        vn = vn - residual / diagonal;
        for (int k = 0; k < PW; ++k) {
            const int p = patch_idx[i * PW + k];
            if (p < 0) break;
            const double vb = (double)Vc[N + p], ib = (double)Iion[N + p];
            Vn[N + p] = (ion_t)((a * vb + gm * vn - ib) / denom);
        }
    }
    Vn[i] = (ion_t)vn;
}

__device__ __forceinline__ double hj_of(const ion_t* __restrict__ G, const int c, const int NT, const double na)
{
    const double hf = (double)G[9 * (long long)NT + c], hs = (double)G[10 * (long long)NT + c];
    const double jj = (double)G[11 * (long long)NT + c];
    double hj = (0.99 * hf + 0.01 * hs) * jj * 100.0;
    if (na != 1.0) hj = na * hj;
    return hj;
}

// 4. plateau-envelope mask of the step (TissueSolver._envelope_mask), decided once at the predictor from the end
// gates G1 and the activation times before the step
extern "C" __global__ void envelope_mask(const ion_t* __restrict__ G, const int* __restrict__ A,
                                         const int* __restrict__ B, unsigned char* __restrict__ env,
                                         const int nj, const int NT, const double na, const int env_mode,
                                         const double env_hj, const double* __restrict__ act, const int N,
                                         const int nbeats, const double t1, const double env_after)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nj) return;
    const int ca = A[j], cb = B[j];
    const double hA = hj_of(G, ca, NT, na), hB = hj_of(G, cb, NT, na);
    bool p = fmax(hA, hB) < env_hj;
    if (env_mode == 2) {                          // ... and both cells activated more than env_after ms ago
        double la = -1.0, lbb = -1.0;
        for (int b = 0; b < nbeats; ++b) {
            la = fmax(la, act[(long long)b * N + ca]);
            lbb = fmax(lbb, act[(long long)b * N + cb]);
        }
        p = p && (la >= 0.0) && (t1 - la > env_after) && (lbb >= 0.0) && (t1 - lbb > env_after);
    }
    env[j] = (unsigned char)p;
}

// 5. network inputs at the voltages v with h j of the gates G and the step's mask env
extern "C" __global__ void inputs_masked(const ion_t* __restrict__ v, const ion_t* __restrict__ G,
                                         const int* __restrict__ A, const int* __restrict__ B,
                                         const unsigned char* __restrict__ lead, const unsigned char* __restrict__ env,
                                         net_t* __restrict__ Buf, const int nj, const int NT, const int now_row,
                                         const double na, const int env_mode, const double env_d)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nj) return;
    const int ca = A[j], cb = B[j];
    const double vA = (double)v[ca], vB = (double)v[cb];
    const double hA = hj_of(G, ca, NT, na), hB = hj_of(G, cb, NT, na);
    const bool lb = lead[j] != 0;
    double vl = lb ? vB : vA, vt = lb ? vA : vB;
    const double hl = lb ? hB : hA, ht = lb ? hA : hB;
    if (env_mode > 0 && env[j]) {
        const double mid = 0.5 * (vl + vt), dv = vl - vt;
        const double dvc = fmin(fmax(dv, -env_d), env_d);
        vl = mid + 0.5 * dvc;
        vt = mid - 0.5 * dvc;
    }
    const long long r = (long long)now_row * nj + j;
    Buf[r] = (net_t)vl;
    Buf[r + nj] = (net_t)vt;
    Buf[r + 2 * (long long)nj] = (net_t)hl;
    Buf[r + 3 * (long long)nj] = (net_t)ht;
}

// 6. the endpoint current q_right(v) in cell orientation (TissueSolver._q_right): the arithmetic of the commit
// kernel (rest bias, orientation, gap-junction share at v, envelope current) without the history push
extern "C" __global__ void trial_current(const net_t* __restrict__ qnet, const ion_t* __restrict__ v,
                                         const int* __restrict__ A, const int* __restrict__ B,
                                         const unsigned char* __restrict__ lead, const unsigned char* __restrict__ env,
                                         double* __restrict__ q, const int nj, const int nw,
                                         const int subtract, const double rb_w0, const double rb_w1,
                                         const double rb_n0, const double rb_n1,
                                         const double ggap_w, const double ggap_n, const double gmyo,
                                         const double gj_extra, const int env_mode, const double env_d)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nj) return;
    const bool wide = j < nw;
    double q0, q1;
    if (subtract) {
        q0 = (double)(qnet[2 * j] - (net_t)(wide ? rb_w0 : rb_n0));
        q1 = (double)(qnet[2 * j + 1] - (net_t)(wide ? rb_w1 : rb_n1));
    } else {
        q0 = (double)qnet[2 * j];
        q1 = (double)qnet[2 * j + 1];
    }
    const bool lb = lead[j] != 0;
    double qa = lb ? q1 : q0, qb = lb ? q0 : q1;
    const double vA = (double)v[A[j]], vB = (double)v[B[j]];
    const double ggap = wide ? ggap_w : ggap_n;
    if (gj_extra != 0.0) {
        const double g = ggap * (vA - vB - (qa - qb) / gmyo);
        qa = qa + gj_extra * g;
        qb = qb + gj_extra * (-g);
    }
    if (env_mode > 0) {
        const double dv = vA - vB;
        const double excess = env[j] ? dv - fmin(fmax(dv, -env_d), env_d) : 0.0;
        const double g_series = 1.0 / (1.0 / ggap + 2.0 / gmyo);
        const double ii = (1.0 + gj_extra) * g_series * excess;
        qa = qa + ii;
        qb = qb + (-ii);
    }
    q[2 * j] = qa;
    q[2 * j + 1] = qb;
}

// 7. committed currents and the history push
extern "C" __global__ void commit(const net_t* __restrict__ qnet, const ion_t* __restrict__ v,
                                  const int* __restrict__ A, const int* __restrict__ B,
                                  const unsigned char* __restrict__ lead, const unsigned char* __restrict__ env,
                                  net_t* __restrict__ Buf, double* __restrict__ q_left,
                                  const int nj, const int nw, const int hist, const int head, const int now_row,
                                  const int subtract, const double rb_w0, const double rb_w1,
                                  const double rb_n0, const double rb_n1,
                                  const double ggap_w, const double ggap_n, const double gmyo, const double gj_extra,
                                  const int env_mode, const double env_d)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nj) return;
    const bool wide = j < nw;
    double q0, q1;
    if (subtract) {
        q0 = (double)(qnet[2 * j] - (net_t)(wide ? rb_w0 : rb_n0));
        q1 = (double)(qnet[2 * j + 1] - (net_t)(wide ? rb_w1 : rb_n1));
    } else {
        q0 = (double)qnet[2 * j];
        q1 = (double)qnet[2 * j + 1];
    }
    // push (network orientation): q_net and the network inputs into the oldest slot
    Buf[(long long)(0 * hist + head) * nj + j] = (net_t)q0;
    Buf[(long long)(1 * hist + head) * nj + j] = (net_t)q1;
    for (int c = 0; c < 4; ++c)
        Buf[(long long)((2 + c) * hist + head) * nj + j] = Buf[(long long)(now_row + c) * nj + j];
    // cell orientation
    const bool lb = lead[j] != 0;
    double qa = lb ? q1 : q0, qb = lb ? q0 : q1;
    const double vA = (double)v[A[j]], vB = (double)v[B[j]];
    const double ggap = wide ? ggap_w : ggap_n;
    if (gj_extra != 0.0) {
        const double g = ggap * (vA - vB - (qa - qb) / gmyo);
        qa = qa + gj_extra * g;
        qb = qb + gj_extra * (-g);
    }
    if (env_mode > 0) {
        const double dv = vA - vB;
        const double excess = env[j] ? dv - fmin(fmax(dv, -env_d), env_d) : 0.0;
        const double g_series = 1.0 / (1.0 / ggap + 2.0 / gmyo);
        const double ii = (1.0 + gj_extra) * g_series * excess;
        qa = qa + ii;
        qb = qb + (-ii);
    }
    q_left[2 * j] = qa;
    q_left[2 * j + 1] = qb;
}

// activation times (after the network inputs: the envelope test uses the times before this step)
extern "C" __global__ void activation(const ion_t* __restrict__ v0, const ion_t* __restrict__ v1,
                                      double* __restrict__ act, const int N, const int beat,
                                      const double thr, const double t1)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const long long r = (long long)beat * N + i;
    if ((double)v1[i] >= thr && (double)v0[i] < thr && act[r] < 0.0) act[r] = t1;
}
"""


def _member(array, k: int, stacked: bool) -> np.ndarray:
    """The array of ensemble member ``k`` (leading member axis) or, for a single network, the array itself."""
    return np.asarray(array)[k] if stacked else np.asarray(array)


class TorchExplicitEngine:
    """Explicit (predictor-corrector) scheme of a ``FastTissueSolver`` on one GPU (``ref``: constants, networks,
    initial state)."""

    # coupling scheme(s) of ``ref`` this engine integrates; ``engine_torch_implicit.TorchImplicitEngine`` (the
    # macro-endpoint scheme on the same kernels and buffers) sets ("implicit",)
    SCHEMES = ("explicit",)

    def __init__(self, ref, precision: str = "fp64", device: str = "cuda", tf32: bool = False,
                 block: int = 256, fmad: bool = True, fused_epilogue: bool = True):
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        if ref.scheme not in self.SCHEMES:
            raise NotImplementedError(f"the GPU engine {type(self).__name__} implements the "
                                      f"{' / '.join(self.SCHEMES)} scheme, not {ref.scheme!r}")
        if ref.substeps != 1:
            raise NotImplementedError("the GPU engine uses one micro-step per macro step (dt_fine = DT_FML)")
        if ref.n_lat and ref.g_lat > 0.0:
            raise NotImplementedError("ohmic lateral resistors are not supported")
        if ref.input_clamp_mv is not None:
            raise NotImplementedError("input_clamp_mv is not supported")
        self.ref = ref
        self.precision = precision
        self.fused_epilogue = bool(fused_epilogue)
        self.dev = torch.device(device)
        self.block = int(block)
        self.ion_dtype = torch.float32 if precision == "fp32" else torch.float64
        self.net_dtype = torch.float64 if precision == "fp64" else torch.float32
        torch.backends.cuda.matmul.allow_tf32 = bool(tf32) and precision != "fp64"
        self.tf32 = torch.backends.cuda.matmul.allow_tf32
        g = ref.graph
        self.N, self.NB, self.NT = ref.N, ref.NB, ref.NT
        self.nj, self.nw = g.n_junctions, ref.nw
        self.hist = ref.hist
        self.now_row = NUM_CH * self.hist
        self.rows = self.now_row + NUM_NOW
        self.H = float(ref.dt_fml_ms)
        h = float(ref.dt_fine_ms)
        ion_c = "float" if precision == "fp32" else "double"            # storage of states and voltages
        net_c = "double" if precision == "fp64" else "float"
        ord_real = "float" if precision in ("fp32", "mixed-fast") else "double"   # ORd11 arithmetic
        src = _KERNELS.replace("ION_T", ion_c).replace("NET_T", net_c)
        opts = None if fmad else ["--fmad=false"]
        self._k = {}
        for name in ("orient", "voltage", "envelope_mask", "inputs_masked", "trial_current", "commit", "activation"):
            self._k[name] = ord11_cuda.Launcher(torch.cuda._compile_kernel(src, name, nvcc_options=opts))
        self._ord = ord11_cuda.build(ord11_cuda.kernel_params(ref.P_coarse), ord_real, storage=ion_c)

        dev, it = self.dev, self.ion_dtype
        P = ref.P_coarse
        self.fI = torch.as_tensor(np.asarray(P["f_I"]), dtype=it, device=dev).contiguous()
        self.S = torch.as_tensor(np.asarray(ref.S), dtype=it, device=dev).contiguous()
        self.indstim = torch.as_tensor(np.asarray(P["indstim"]), dtype=it, device=dev).contiguous()
        self.A = torch.as_tensor(np.asarray(g.junc_a), dtype=torch.int32, device=dev)
        self.B = torch.as_tensor(np.asarray(g.junc_b), dtype=torch.int32, device=dev)
        tab = cell_neighbour_tables(g)
        self.W = int(tab["jq_idx"].shape[1])
        self.jq_idx = torch.as_tensor(tab["jq_idx"], dtype=torch.int32, device=dev).contiguous()
        self.jq_side = torch.as_tensor(tab["jq_side"], dtype=torch.int32, device=dev).contiguous()
        pidx = tab["patch_idx"] if ref.use_boundary else np.full((self.N, 1), -1, dtype=np.int64)
        self.PW = int(pidx.shape[1])
        self.patch_idx = torch.as_tensor(pidx, dtype=torch.int32, device=dev).contiguous()
        # scalar constants, evaluated exactly as in FastTissueSolver._voltage (Python doubles)
        C = ref.C
        self.hC = h / C
        self.kcl = float(ref.kcl_scale)
        jwv = getattr(ref, "kcl_by_junction", None)                   # share by axis (run3d --share-axes)
        self.use_jw = int(jwv is not None)
        self.jw = (torch.as_tensor(np.asarray(jwv, dtype=np.float64), device=dev).contiguous() if jwv is not None
                   else torch.zeros(1, dtype=torch.float64, device=dev))
        a = ref.Cb / h
        gm = ref.gmyo
        denom = a + gm
        self.vconst = (a, gm, denom, gm * a / denom)
        self.use_boundary = int(bool(ref.use_boundary))
        ggap = np.asarray(ref.ggap)
        self.ggap_w = float(ggap[0]) if self.nw > 0 else 0.0
        self.ggap_n = float(ggap[self.nw]) if self.nj > self.nw else 0.0
        self.gj_extra = float(ref.gj_extra)
        if ref.dv_envelope_mv is None:
            self.env_mode, self.env_d = 0, 0.0
        else:
            self.env_mode = 1 if ref.dv_envelope_after_ms < 0.0 else 2
            self.env_d = float(ref.dv_envelope_mv)
        self.env_hj = float(ref.dv_envelope_hj)
        self.env_after = float(ref.dv_envelope_after_ms)
        self.na = float(ref.na_availability_scale)
        self.subtract = int(bool(ref.subtract_rest_bias))
        self.rb = ([float(x) for x in np.asarray(ref.wide.rest_bias)]
                   + [float(x) for x in np.asarray(ref.narrow.rest_bias)])
        self.orient_on = ref.orientation == "leading"
        self.thr, self.tie = float(ref.orientation_threshold_mv), float(ref.orientation_tie_mv)
        self.act_thr = float(ref.activation_threshold_mv)
        self.bcl, self.nbeats = float(ref.bcl_ms), int(ref.nbeats)
        # a pacing protocol with changing cycle length: the kernel stimulates by the time since the last onset
        self.onsets = None if ref.stim_onsets is None else np.asarray(ref.stim_onsets_np, dtype=np.float64)
        self.probe_idx = torch.as_tensor(np.asarray(ref.probe_cells), dtype=torch.int64, device=dev)

        # networks: permuted first layer (hist, 310, 80) and the rest, per block and per ensemble member.  A block
        # whose network is an ensemble (attribute K: every array of the fast engine carries a leading member axis)
        # gets one member dict per map, in the member order; a single network is one member.
        perm = np.asarray(ref.perm)
        self.nets = []
        for net, c0, c1 in ((ref.net_w, 0, self.nw), (ref.net_n, self.nw, self.nj)):
            if c1 <= c0:
                self.nets.append(None)
                continue
            stacked = hasattr(net, "K")
            K = int(net.K) if stacked else 1
            members = []
            for k in range(K):
                Wh = _member(net.W_hist_T, k, stacked)
                Wn = _member(net.W_now_T, k, stacked)
                Wp = np.stack([np.concatenate((Wh[perm[hd]], Wn), axis=0) for hd in range(self.hist)])
                nd = self.net_dtype
                layers = [(torch.as_tensor(_member(Wt, k, stacked), dtype=nd, device=dev).contiguous(),
                           torch.as_tensor(_member(b, k, stacked), dtype=nd, device=dev).contiguous())
                          for Wt, b in net.rest]
                members.append(dict(
                    Wp=torch.as_tensor(Wp, dtype=nd, device=dev).contiguous(),
                    b1=torch.as_tensor(_member(net.b1, k, stacked), dtype=nd, device=dev).contiguous(),
                    layers=layers,
                    Wo=torch.as_tensor(_member(net.W_out_T, k, stacked), dtype=nd, device=dev).contiguous(),
                    bo=torch.as_tensor(_member(net.b_out, k, stacked), dtype=nd, device=dev).contiguous(),
                ))
            self.nets.append(dict(c0=c0, c1=c1, K=K, members=members))
        self.ensemble_sizes = [0 if n is None else n["K"] for n in self.nets]
        width = int(np.asarray(ref.net_w.b1).shape[-1])
        self.z = [torch.empty((self.nj, width), dtype=self.net_dtype, device=dev) for _ in range(2)]
        self.qnet = torch.empty((self.nj, 2), dtype=self.net_dtype, device=dev)
        # output of the members after the first one (summed into qnet), only when a block is an ensemble
        self.qk = (torch.empty((self.nj, 2), dtype=self.net_dtype, device=dev)
                   if any(k > 1 for k in self.ensemble_sizes) else None)
        self.Iion = torch.empty(self.NT, dtype=it, device=dev)
        self.env = torch.zeros(self.nj, dtype=torch.uint8, device=dev)
        self.X = torch.empty(self.NT, dtype=it, device=dev)               # predictor / guess (cells and patches)
        self.r = torch.empty(self.N, dtype=it, device=dev)                # X - v of the latest integration
        self.qt = torch.empty((self.nj, 2), dtype=torch.float64, device=dev)   # endpoint current q_right(X)
        self.max_corrector_mv = float(ref.max_corrector_mv)
        self.records = None
        self.state = None

    # ------------------------------------------------------------------ state
    def load_carry(self, carry) -> None:
        """Take the state of the JAX fast engine ``(v, vb, G, Hw, Hn, q_left, act, lead_B, active_prev, head)``."""
        dev, it, nd = self.dev, self.ion_dtype, self.net_dtype
        v, vb, G, Hw, Hn, q_left, act, lead_B, active_prev, head = carry
        Vc = torch.empty(self.NT, dtype=it, device=dev)
        Vc[:self.N] = torch.as_tensor(np.asarray(v), dtype=it, device=dev)
        if self.NB:
            Vc[self.N:] = torch.as_tensor(np.asarray(vb), dtype=it, device=dev)
        Gt = torch.as_tensor(np.asarray(G), dtype=it, device=dev).reshape(40, self.NT).contiguous()
        Buf = torch.zeros((self.rows, self.nj), dtype=nd, device=dev)
        if self.nw:
            Buf[:self.now_row, :self.nw] = torch.as_tensor(np.asarray(Hw), dtype=nd, device=dev).T
        if self.nj > self.nw:
            Buf[:self.now_row, self.nw:] = torch.as_tensor(np.asarray(Hn), dtype=nd, device=dev).T
        self.state = dict(
            Vc=[Vc, torch.empty_like(Vc)], G=[Gt, torch.empty_like(Gt)], cur=0, Buf=Buf,
            q_left=torch.as_tensor(np.asarray(q_left), dtype=torch.float64, device=dev).contiguous(),
            act=torch.as_tensor(np.asarray(act), dtype=torch.float64, device=dev).contiguous(),
            lead=torch.as_tensor(np.asarray(lead_B), dtype=torch.uint8, device=dev).contiguous(),
            active_prev=torch.as_tensor(np.asarray(active_prev), dtype=torch.uint8, device=dev).contiguous(),
            head=int(np.asarray(head)),
        )
        if self.nets[0] is not None and self.nets[1] is not None:
            # the two blocks (and every member) share the network width
            widths = {m["b1"].shape for n in self.nets for m in n["members"]}
            assert len(widths) == 1, f"the networks differ in width: {sorted(widths)}"

    def voltages(self) -> torch.Tensor:
        s = self.state
        return s["Vc"][s["cur"]][:self.N]

    def carry_numpy(self) -> dict:
        """State in the JAX engine's conventions (for comparisons)."""
        s = self.state
        Vc = s["Vc"][s["cur"]].double().cpu().numpy()
        return dict(v=Vc[:self.N], vb=Vc[self.N:], G=s["G"][s["cur"]].double().cpu().numpy().reshape(-1),
                    q_left=s["q_left"].cpu().numpy(), act=s["act"].cpu().numpy(),
                    lead_B=s["lead"].cpu().numpy().astype(bool), head=s["head"])

    # ------------------------------------------------------------------- step
    def _linear_relu(self, bias, x, W, out) -> None:
        if self.fused_epilogue:
            torch._addmm_activation(bias, x, W, out=out)
        else:
            torch.addmm(bias, x, W, out=out)
            out.relu_()

    def _networks(self, Buf, head: int) -> None:
        """Both junction blocks' network outputs into ``self.qnet`` (network orientation), from the history buffer with
        the current inputs in its last rows; an ensemble block gets the mean of its members, summed in member order."""
        for net in self.nets:
            if net is None:
                continue
            c0, c1 = net["c0"], net["c1"]
            X = Buf[:, c0:c1]                                     # (310, n) view, leading dimension nj
            z0, z1 = self.z[0][c0:c1], self.z[1][c0:c1]
            for k, m in enumerate(net["members"]):
                # Linear + ReLU with the bias and the ReLU in the cuBLASLt epilogue (one pass over the activations)
                self._linear_relu(m["b1"], X.t(), m["Wp"][head], z0)
                src, dst = z0, z1
                for Wt, bias in m["layers"]:
                    self._linear_relu(bias, src, Wt, dst)
                    src, dst = dst, src
                # member 0 writes the block's output, every further member is added to it (member order)
                torch.addmm(m["bo"], src, m["Wo"], out=self.qnet[c0:c1] if k == 0 else self.qk[c0:c1])
                if k > 0:
                    self.qnet[c0:c1].add_(self.qk[c0:c1])
            if net["K"] > 1:
                self.qnet[c0:c1].div_(net["K"])                   # the ensemble mean

    def _voltage(self, V0, q, Vn) -> None:
        """Cells (forward Euler) and terminal patches (implicit) from V0 with the junction currents q -> Vn."""
        a, gm, denom, ga_d = self.vconst
        self._k["voltage"](self.N, [V0, self.Iion, q, self.jq_idx, self.jq_side, ("i", self.W),
                                    self.patch_idx, ("i", self.PW), Vn, ("i", self.N), ("d", self.hC),
                                    ("d", self.kcl), ("i", int(self.kcl != 1.0)), ("i", self.use_boundary),
                                    ("d", a), ("d", gm), ("d", denom), ("d", ga_d), self.jw,
                                    ("i", self.use_jw)], self.block)

    def _inputs(self, v, G, Buf) -> None:
        """Network inputs (the current-time rows of ``Buf``) at the voltages v with h j of G and the step's mask."""
        s, nj = self.state, self.nj
        self._k["inputs_masked"](nj, [v, G, self.A, self.B, s["lead"], self.env, Buf, ("i", nj), ("i", self.NT),
                                      ("i", self.now_row), ("d", self.na), ("i", self.env_mode),
                                      ("d", self.env_d)], self.block)

    def _trial(self, G, V0, V1, Buf, head: int) -> torch.Tensor:
        """Networks at the voltages ``self.X`` with h j of G -> q_right(X) in ``self.qt``; the step integrated again
        from V0 with that endpoint current -> V1 (cells and patches; the corrector of the explicit scheme, a trial
        of the implicit one); r = X - V1 -> ``self.r``.  Returns max |r| as a 0-d device tensor (no host copy)."""
        s, nj, rb = self.state, self.nj, self.rb
        self._inputs(self.X, G, Buf)
        self._networks(Buf, head)
        self._k["trial_current"](nj, [self.qnet, self.X, self.A, self.B, s["lead"], self.env, self.qt, ("i", nj),
                                      ("i", self.nw), ("i", self.subtract), ("d", rb[0]), ("d", rb[1]),
                                      ("d", rb[2]), ("d", rb[3]), ("d", self.ggap_w), ("d", self.ggap_n),
                                      ("d", self.ref.gmyo), ("d", self.gj_extra), ("i", self.env_mode),
                                      ("d", self.env_d)], self.block)
        self._voltage(V0, self.qt, V1)
        torch.sub(self.X[:self.N], V1[:self.N], out=self.r)
        return torch.linalg.vector_norm(self.r, ord=math.inf)

    def _begin(self, k: int, stim_amp: float):
        """Start of macro step k: orientation, ORd11 at the start state (Iion, end gates G1), the predictor (the
        committed current held) into ``self.X`` and the step's envelope mask.  Returns (V0, V1, G0, G1, Buf, head)."""
        s = self.state
        b, nj, N, NT = self.block, self.nj, self.N, self.NT
        cur = s["cur"]
        V0, V1 = s["Vc"][cur], s["Vc"][1 - cur]
        G0, G1 = s["G"][cur], s["G"][1 - cur]
        Buf, head = s["Buf"], s["head"]
        t0 = k * self.H
        t1 = (k + 1) * self.H
        if self.orient_on:
            self._k["orient"](nj, [V0, self.A, self.B, s["lead"], s["active_prev"], Buf, ("i", nj),
                                   ("i", self.hist), ("d", self.thr), ("d", self.tie)], b)
        t_stim = t0
        if self.onsets is not None:
            last = min(max(int(np.searchsorted(self.onsets, t0, side="right")) - 1, 0), self.nbeats - 1)
            t_stim = t0 - float(self.onsets[last])
        self._ord(NT, [V0, G0, self.fI, self.S, self.indstim, ("d", t_stim), ("d", float(stim_amp)),
                       self.Iion, G1, ("i", NT)], 128)
        self._voltage(V0, s["q_left"], self.X)
        if self.env_mode > 0:
            self._k["envelope_mask"](nj, [G1, self.A, self.B, self.env, ("i", nj), ("i", NT), ("d", self.na),
                                          ("i", self.env_mode), ("d", self.env_hj), s["act"], ("i", N),
                                          ("i", self.nbeats), ("d", t1), ("d", self.env_after)], b)
        return V0, V1, G0, G1, Buf, head

    def _finish(self, k: int, V0, V1, G1, Buf, head: int) -> None:
        """End of macro step k: networks at the accepted state (V1, G1), commit and history push, activation times,
        state buffers swapped."""
        s = self.state
        b, nj, N = self.block, self.nj, self.N
        t1 = (k + 1) * self.H
        self._inputs(V1, G1, Buf)
        self._networks(Buf, head)
        rb = self.rb
        self._k["commit"](nj, [self.qnet, V1, self.A, self.B, s["lead"], self.env, Buf, s["q_left"], ("i", nj),
                               ("i", self.nw), ("i", self.hist), ("i", head), ("i", self.now_row),
                               ("i", self.subtract), ("d", rb[0]), ("d", rb[1]), ("d", rb[2]), ("d", rb[3]),
                               ("d", self.ggap_w), ("d", self.ggap_n), ("d", self.ref.gmyo), ("d", self.gj_extra),
                               ("i", self.env_mode), ("d", self.env_d)], b)
        if self.onsets is None:
            beat = min(max(int(math.floor((t1 - 1.0e-9) / self.bcl)), 0), self.nbeats - 1)
        else:
            beat = min(max(int(np.searchsorted(self.onsets, t1 - 1.0e-9, side="right")) - 1, 0), self.nbeats - 1)
        self._k["activation"](N, [V0, V1, s["act"], ("i", N), ("i", beat), ("d", self.act_thr), ("d", t1)], b)
        s["head"] = (head + 1) % self.hist
        s["cur"] = 1 - s["cur"]

    def step(self, k: int, stim_amp: float = 1.0, correction: torch.Tensor | None = None) -> None:
        """Advance macro step k (t0 = k H -> t1 = (k + 1) H) by one predictor-corrector pass.  ``correction``: a 0-d
        float64 tensor on the device that receives max |corrector - predictor| over the cells (no host copy)."""
        V0, V1, G0, G1, Buf, head = self._begin(k, stim_amp)
        err = self._trial(G1, V0, V1, Buf, head)            # corrector in V1
        torch.where(err > self.max_corrector_mv, self.X, V1, out=V1)    # trust radius: keep the predictor
        if correction is not None:
            correction.copy_(err)
        self._finish(k, V0, V1, G1, Buf, head)

    # -------------------------------------------------------------------- run
    def stim_amp_for_step(self, k: int) -> float:
        ref = self.ref
        if ref.stop_frame is None:
            return 1.0
        return 0.0 if (k // ref.steps_per_frame) >= ref.stop_frame else 1.0

    def run_steps(self, k0: int, n: int, vrange: torch.Tensor | None = None) -> None:
        """n macro steps from step k0; per-step (vmin, vmax) of the cell voltages into ``vrange[n, 2]``; per-step
        records into ``self.records`` (numpy: iters = 1, residual_mv = size of the correction max |v_c - v_p|,
        converged = False where the predictor was kept, mismatch_ua = 0)."""
        corr = torch.zeros(n, dtype=torch.float64, device=self.dev)
        for i in range(n):
            k = k0 + i
            self.step(k, self.stim_amp_for_step(k), correction=corr[i])
            if vrange is not None:
                lo, hi = torch.aminmax(self.voltages())
                vrange[i, 0] = lo
                vrange[i, 1] = hi
        resid = corr.cpu().numpy()
        self.records = dict(iters=np.ones(n, dtype=np.int32), residual_mv=resid,
                            converged=resid <= self.max_corrector_mv, mismatch_ua=np.zeros(n))

    def benchmark(self, n_steps: int, k0: int = 0, warmup: int = 3) -> dict:
        """Wall time per macro step (CUDA events), after ``warmup`` steps that are not timed."""
        self.run_steps(k0, warmup)
        torch.cuda.synchronize()
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t_wall = time.perf_counter()
        start.record()
        self.run_steps(k0 + warmup, n_steps)
        stop.record()
        torch.cuda.synchronize()
        wall = time.perf_counter() - t_wall
        gpu_ms = start.elapsed_time(stop)
        return {"steps": n_steps, "gpu_ms_per_step": gpu_ms / n_steps, "wall_ms_per_step": 1e3 * wall / n_steps,
                "s_per_simulated_ms": (1e-3 * gpu_ms / n_steps) / self.H,
                "peak_mem_gb": torch.cuda.max_memory_allocated(self.dev) / 2 ** 30}
