"""Helpers shared by the burst generators of FML/01_data_generation.

    interpolate_data_matrix   PCHIP resampling of a time-first array onto a new time grid
    extract_bursts            bursts of one junction (adjacent cell pair) at given starts
    extract_qoi_ctrl_bursts   QoI and Ctrl bursts on the aligned Ctrl-now contract
    dataset_metadata          the dt_ms member written into every NPZ
    list_case_files           the pair-clamp case files of one folder
    load_case_mat             one pair-clamp case as time-first arrays
    ina_availability          ORd11 INa availability h*j reconstructed from a voltage trace

A pair-clamp case <VC_ROOT>/FEM<m>/<gj>/FEM<m>_s1s2_pair_case_<id>.mat (MATLAB -v7, written
by Dataset_generation/pair_clamp/run_s1s2_pair_dataset.m) holds one two-cell junction:
    t            (1, Nt)        sample times [ms]
    phi_axial    (2, Nt)        axial potentials of the two cells [mV]   -> Ctrl
    Icleft       (2, 1, Nt)     cleft current of the junction            -> QoI
    event_times  (1, n_events)  protocol event times [ms]                -> burst placement
"""

import os
import fnmatch
import math
import tempfile
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.io import loadmat


def interpolate_data_matrix(t_old, t_new, data_matrix):
    """Resample a time-first array onto the time points t_new with PCHIP.

    data_matrix is (T, ...), e.g. (T, Ncell) or (T, 2, Njunction) (see _move_time_first).
    Returns an array of shape (len(t_new), ...); the other axes keep their order.
    """

    t_old           = np.asarray(t_old).squeeze()
    t_new           = np.asarray(t_new).squeeze()
    is_extrapolate  = False
    # ===== Check time vectors =====
    if not np.isfinite(t_old).all():
        raise ValueError(
            f"t_old contains NaN/Inf. "
            f"nan={np.isnan(t_old).sum()}, inf={np.isinf(t_old).sum()}"
        )

    if not np.isfinite(t_new).all():
        raise ValueError(
            f"t_new contains NaN/Inf. "
            f"nan={np.isnan(t_new).sum()}, inf={np.isinf(t_new).sum()}"
        )

    if t_old.ndim != 1:
        raise ValueError(f"t_old must be 1D after squeeze, got shape {t_old.shape}")

    if t_new.ndim != 1:
        raise ValueError(f"t_new must be 1D after squeeze, got shape {t_new.shape}")

    if len(t_old) < 2:
        raise ValueError(f"t_old must contain at least 2 points, got len(t_old)={len(t_old)}")

    if len(t_new) < 1:
        raise ValueError(f"t_new must contain at least 1 point, got len(t_new)={len(t_new)}")

    if not np.all(np.diff(t_old) > 0):
        raise ValueError("t_old must be strictly increasing for PCHIP interpolation.")

    # ===== Data: already time-first, axes kept as given =====
    data_matrix = np.asarray(data_matrix)

    # ===== Check raw data =====
    if not np.isfinite(data_matrix).all():
        raise ValueError(
            f"data_matrix contains NaN/Inf before interpolation. "
            f"shape={data_matrix.shape}, "
            f"nan={np.isnan(data_matrix).sum()}, "
            f"inf={np.isinf(data_matrix).sum()}"
        )

    if data_matrix.shape[0] != len(t_old):
        raise ValueError(
            f"Time dimension mismatch: data_matrix.shape[0] = {data_matrix.shape[0]}, "
            f"but len(t_old) = {len(t_old)}"
        )

    # ===== Prevent extrapolation NaN =====
    t_old_min = float(t_old[0])
    t_old_max = float(t_old[-1])
    t_new_min = float(np.min(t_new))
    t_new_max = float(np.max(t_new))

    tol = 1e-12

    if t_new_min < t_old_min - tol or t_new_max > t_old_max + tol:
        print(f"t_new is outside interpolation range. "
            f"t_old range = [{t_old_min}, {t_old_max}], "
            f"t_new range = [{t_new_min}, {t_new_max}]. "
            f"This would produce NaN when extrapolate=False; extrapolate=True is used"
            )
        is_extrapolate = True

    # Clean tiny floating-point overshoot at the boundaries
    t_new = np.clip(t_new, t_old_min, t_old_max)

    # ===== Interpolate =====
    interpolator = PchipInterpolator(
        t_old,
        data_matrix,
        axis=0,
        extrapolate=is_extrapolate
    )

    interpolated_matrix = interpolator(t_new)

    # ===== Check interpolated result =====
    if not np.isfinite(interpolated_matrix).all():
        raise ValueError(
            f"interpolated_matrix contains NaN/Inf after interpolation. "
            f"shape={interpolated_matrix.shape}, "
            f"nan={np.isnan(interpolated_matrix).sum()}, "
            f"inf={np.isinf(interpolated_matrix).sum()}, "
            f"t_old range = [{t_old_min}, {t_old_max}], "
            f"t_new range = [{t_new_min}, {t_new_max}]"
        )

    return interpolated_matrix


def extract_bursts(data_mat, start_indices, burst_len, traj_idx, channel_first=True):
    """Bursts of junction traj_idx of length burst_len at start_indices (Nburst,).

    data_mat is (T, Ncell), e.g. phi (columns traj_idx and traj_idx + 1 are used), or
    (T, 2, Ncell - 1), e.g. Icleft (junction traj_idx).  Returns (Nburst, 2, burst_len)
    if channel_first, else (Nburst, burst_len, 2).
    """

    data_mat = np.asarray(data_mat)
    start_indices = np.asarray(start_indices, dtype=np.int64)

    offsets = np.arange(burst_len, dtype=np.int64)

    # shape = (Nburst, burst_len)
    time_idx = start_indices[:, None] + offsets[None, :]

    if time_idx.max() >= data_mat.shape[0]:
        raise ValueError(
            f"Some bursts exceed time dimension. "
            f"max requested index = {time_idx.max()}, "
            f"data time length = {data_mat.shape[0]}"
        )

    if data_mat.ndim == 2:
        # phi_mat: shape = (T, Ncell)
        # Take adjacent cell pair: traj_idx and traj_idx+1
        if traj_idx + 1 >= data_mat.shape[1]:
            raise ValueError(
                f"traj_idx={traj_idx} is invalid for 2D data with "
                f"shape {data_mat.shape}. Need traj_idx+1 < Ncell."
            )

        # result shape: (Nburst, burst_len, 2)
        bursts = data_mat[time_idx, traj_idx:traj_idx + 2]

    elif data_mat.ndim == 3:
        # Icleft_mat: shape = (T, 2, Ncell-1)
        if traj_idx >= data_mat.shape[2]:
            raise ValueError(
                f"traj_idx={traj_idx} is invalid for 3D data with "
                f"shape {data_mat.shape}. Need traj_idx < Ncell-1."
            )

        # result shape: (Nburst, burst_len, 2)
        bursts = data_mat[time_idx, :, traj_idx]

    else:
        raise ValueError("data_mat must be either 2D or 3D.")

    if channel_first:
        # (Nburst, burst_len, 2) -> (Nburst, 2, burst_len)
        bursts = bursts.transpose(0, 2, 1)

    return bursts


def extract_qoi_ctrl_bursts(qoi_mat, ctrl_mat, start_indices,
                            burst_len, traj_idx, channel_first=True,
                            gate_mat=None):
    """QoI and Ctrl bursts of one junction on the aligned Ctrl-now contract.

    QoI and Ctrl begin at the same raw time index.  QoI contains
    ``burst_len`` samples and Ctrl contains ``burst_len + 1`` samples, so the
    known target-time control is available at every recurrent prediction.
    With gate_mat (shaped like ctrl_mat; the generators pass 100 * h*j), its bursts
    of the two cells are appended to Ctrl.
    """
    starts = np.asarray(start_indices, dtype=np.int64)
    ctrl_len = int(burst_len) + 1
    if starts.size and np.max(starts + ctrl_len - 1) >= ctrl_mat.shape[0]:
        raise ValueError(
            f"Ctrl burst exceeds source: max Ctrl index="
            f"{np.max(starts + ctrl_len - 1)}, "
            f"Ctrl time length={ctrl_mat.shape[0]}"
        )
    qoi = extract_bursts(
        qoi_mat, starts, burst_len, traj_idx, channel_first=channel_first
    )
    ctrl = extract_bursts(
        ctrl_mat, starts, ctrl_len, traj_idx,
        channel_first=channel_first
    )
    if gate_mat is not None:
        # "_hj" data sets: the INa availability of the two cells becomes Ctrl
        # channels 3-4, cut on the same windows as phi.
        gates = extract_bursts(
            gate_mat, starts, ctrl_len, traj_idx, channel_first=channel_first
        )
        ctrl = np.concatenate((ctrl, gates), axis=1 if channel_first else 2)
    return qoi, ctrl


def dataset_metadata(dt_ms):
    """The dt_ms member written into every generated NPZ."""
    return {"dt_ms": np.array(float(dt_ms), dtype=np.float64)}


# ======================================================================
# Pair-clamp cases: a folder of per-case .mat files
# ======================================================================
def list_case_files(folder, pattern):
    """Return the direct child files of `folder` that match `pattern`, sorted.

    Non-recursive: subdirectories are ignored, and only regular files (not
    symlinks) matching ``folder/pattern`` are accepted.  ``os.scandir`` returns
    the entry type with the listing, so no ``stat()`` per file is needed (each
    one is a metadata round trip on a parallel filesystem).
    """
    with os.scandir(folder) as entries:
        files = sorted(
            entry.path for entry in entries
            if fnmatch.fnmatch(entry.name, pattern)
            and entry.is_file(follow_symlinks=False)
        )
    if not files:
        raise FileNotFoundError(
            f"No files matching '{pattern}' in:\n  {folder}\n"
            f"VC_ROOT must hold the pair-clamp cases of the MATLAB vc step as "
            f"<VC_ROOT>/FEM<m>/<gj>/FEM<m>_s1s2_pair_case_<id>.mat.")
    return files


# Time-first orientation of the MATLAB arrays: the time axis is the longest one.
def _move_time_first(arr):
    """Move the time axis (the longest axis, last in the MATLAB save layout) to
    the front, keeping the order of the remaining axes.

    phi_axial (Ncell, Nt)         -> (Nt, Ncell)
    Icleft    (2, Njunction, Nt)  -> (Nt, 2, Njunction)
    The time axis is the argmax of the shape, so the (sides, junction) order is
    kept even when Njunction == 1.
    """
    arr = np.asarray(arr, dtype=np.float64)
    time_axis = int(np.argmax(arr.shape))
    return np.moveaxis(arr, time_axis, 0)


def load_case_mat(file_path, t_key="t", ctrl_key="phi_axial", qoi_key="Icleft"):
    """Load one per-case .mat (-v7) and return time-first arrays.

    Returns
    -------
    t    : (Nt,)              sample times [ms]
    phi  : (Nt, Ncell)        Ctrl source, axial potentials [mV] (from phi_axial)
    I    : (Nt, 2, Njunction) QoI (from Icleft, saved as (2, Njunction, Nt))
    """
    try:
        m = loadmat(file_path)
    except NotImplementedError as e:
        raise NotImplementedError(
            f"{os.path.basename(file_path)} looks like MATLAB v7.3 (HDF5). "
            f"The clamp driver writes -v7; load v7.3 via h5py instead. ({e})")
    required_keys = [t_key, ctrl_key, qoi_key]
    for k in required_keys:
        if k not in m:
            raise KeyError(f"{os.path.basename(file_path)}: missing variable '{k}'")

    t = np.asarray(m[t_key], dtype=np.float64).reshape(-1)

    phi = _move_time_first(m[ctrl_key])       # (Nt, Ncell)
    I = np.asarray(m[qoi_key], dtype=np.float64)
    if I.ndim != 3:
        raise ValueError(
            f"{os.path.basename(file_path)}: '{qoi_key}' has shape {I.shape}, "
            f"expected (2, Njunction, Nt)")
    I = _move_time_first(I)                    # (2, Nj, Nt) -> (Nt, 2, Nj)

    if phi.shape[0] != t.shape[0] or I.shape[0] != t.shape[0]:
        raise ValueError(
            f"{os.path.basename(file_path)}: time length mismatch "
            f"t={t.shape[0]}, phi={phi.shape[0]}, I={I.shape[0]}")
    return t, phi, I


# ---------------------------------------------------------------------------
# ORd11 (O'Hara et al. 2011) INa availability h*j reconstructed from an axial
# voltage trace.
#
# The INa gates depend on voltage alone, so a Rush-Larsen sweep over the
# recorded phi with ORd11's own hf/hs/j kinetics and the data step reproduces
# the states the cable model carries internally (MATLAB counterpart:
# Dataset_generation/pair_clamp/ord11_hj.m).  This builds Ctrl channels 3-4 of
# the "_hj" data sets; a cable solver that runs the flow map takes the same
# quantity from its live gating state.
# ---------------------------------------------------------------------------
_AHF, _AHS = 0.99, 0.01


def _ina_availability_py(v, dt, out):
    n_t, n_c = v.shape
    for c in range(n_c):
        v0 = v[0, c]
        hss0 = 1.0 / (1.0 + math.exp((v0 + 82.90) / 6.086))
        hf = hss0
        hs = hss0
        j = hss0
        for n in range(n_t):
            out[n, c] = (_AHF * hf + _AHS * hs) * j
            vn = v[n, c]
            hss = 1.0 / (1.0 + math.exp((vn + 82.90) / 6.086))
            thf = 1.0 / (1.432e-5 * math.exp(-(vn + 1.196) / 6.285)
                         + 6.149 * math.exp((vn + 0.5096) / 20.27))
            ths = 1.0 / (0.009794 * math.exp(-(vn + 17.95) / 28.05)
                         + 0.3343 * math.exp((vn + 5.730) / 56.66))
            tj = 2.038 + 1.0 / (0.02136 * math.exp(-(vn + 100.6) / 8.281)
                                + 0.3052 * math.exp((vn + 0.9941) / 38.45))
            hf = hss - (hss - hf) * math.exp(-dt / thf)
            hs = hss - (hss - hs) * math.exp(-dt / ths)
            j = hss - (hss - j) * math.exp(-dt / tj)
    return out


# numba compiles the kernel once; both versions give the same values.  cache=True
# writes the compiled code to NUMBA_CACHE_DIR, which the bash scripts set to a
# folder outside the package.  A direct call gets the same default here
# (fml_numba_<user> in the temporary folder; a blank value counts as unset), never
# numba's __pycache__ next to this file.  It must be set before numba is imported.
if not os.environ.get("NUMBA_CACHE_DIR", "").strip():
    os.environ["NUMBA_CACHE_DIR"] = os.path.join(
        tempfile.gettempdir(), "fml_numba_" + (os.environ.get("USER") or str(os.getuid())))
try:
    import numba as _numba
    _ina_availability_kernel = _numba.njit(cache=True)(_ina_availability_py)
except Exception:                       # noqa: BLE001 - pure-Python fallback
    _ina_availability_kernel = _ina_availability_py


def ina_availability(phi_mv, dt_ms):
    """h*j of the ORd11 INa gates for every column of ``phi_mv`` (T[, N]).

    Gates start at their steady state for the first sample, i.e. the rest
    state both the FEM data and the cable solver start from.  Returns an
    array shaped like ``phi_mv`` with values in (0, 1); unscaled.
    """
    phi = np.ascontiguousarray(np.asarray(phi_mv, dtype=np.float64))
    squeeze = phi.ndim == 1
    if squeeze:
        phi = phi[:, None]
    out = np.empty_like(phi)
    _ina_availability_kernel(phi, float(dt_ms), out)
    return out[:, 0] if squeeze else out
