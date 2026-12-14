"""FML (flow-map) junction networks: checkpoint reader, network evaluation, ensembles, manifest checks.

Checkpoints are the ``*_best_val.pth`` / ``*_best_train.pth`` files of the training code (FML/02_training:
PyTorch ``state_dict`` of an FNN, Linear + ReLU hidden layers, one linear output layer, no residual).  They are
read here WITHOUT PyTorch: a ``.pth`` file is a zip archive holding a pickle (``data.pkl``) whose tensors point
to raw little-endian storages (``data/<key>``).  ``read_state_dict`` unpickles it with a restricted unpickler that
only knows ``collections.OrderedDict``, the two tensor rebuild functions and the storage types, and returns plain
NumPy arrays (bit for bit the tensors of ``torch.load``).

A map is selected by its key (mesh, gap-junction class), data set, memory length and seed, with the names of
``FML/config.py`` (``fml_tissue.paths.model_paths``: the shipped ``models/<group>`` or a work FML_MODEL_DIR), or by
the path of its ``.pth`` file.  "hj" maps (data set cablemix120_hj) see the two cell voltages and the sodium
availability 100 h j of both cells (4 control channels), voltage-only maps (cablemix120) the two voltages only
(2 channels; their first layer is padded with zero weights on the h j channels, so every network takes the same
4-channel input).

Every checkpoint is checked against its training manifest ``<name>_complete.json`` (written by FML/02_training
when the run reached its last epoch; ``<name>_training_manifest.json`` is read when there is no
``_complete.json``): mesh, gap-junction class, memory length and the SHA-256 of the ``.pth`` file.  A conflict
raises ``ManifestMismatch`` (exit status 3 of the drivers).  A checkpoint without any manifest is used with a
warning (``training_complete`` False), its name being the only record.

Ensembles (Churchill, Manns, Chen & Xiu, J. Comput. Phys. 474 (2023) 111842, Eq. 3.13): the K members get the same
input at every step (the shared, ensemble-averaged history and the current controls), their outputs are averaged
and the solver commits the average to the shared history.  ``ensemble_model`` builds the exact mean as ONE
block-diagonal network (the reference engine, the rest diagnostics and the initial state use it) and keeps the
members, which the fast engine evaluates separately (``solver_fast._FastEnsembleNet``).  Members are always taken
in ascending seed order (the order changes the result at rounding level).

Cleft geometry of the meshes (``Dataset_generation/data/meshes/FEMDATA_<mesh>.mat``; width = cleft volume / membrane
area of the 100 partitions; dp and dip = 100 x the relative membrane distances of the plicate and of the
interplicate regions, in nm):

    mesh   dp / dip (nm)   mean width   range        access to the bulk
    1      10 / 10         10 nm        7 - 14 nm    0.26
    16     30 / 30         25 nm        19 - 29 nm   1.02
    10     10 / 70         29 nm        9 - 50 nm    0.82
    37     70 / 10         34 nm        7 - 54 nm    2.44
    31     50 / 50         38 nm        30 - 43 nm   2.41
    46     70 / 70         50 nm        38 - 55 nm   3.88

    numsim.py models [--group G | --models work] [--dataset D --memlen M]     # table of the maps
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import os
import pickle
import re
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import jax.numpy as jnp

from fml_tissue.paths import ConfigError, region_label

NUM_QOI, NUM_CTRL = 2, 4          # network outputs (current into cell A, into cell B); control channels
GATE_SCALE = 100.0                # control channels 3-4 carry 100 h j

# mean cleft width (nm), interplicate and plicate distance parameter, conductance from the cleft to the bulk
MESH = {1: (10.0, 0.1, 0.1, 0.26), 16: (25.0, 0.3, 0.3, 1.02), 10: (29.2, 0.7, 0.1, 0.82),
        37: (33.8, 0.1, 0.7, 2.44), 31: (38.1, 0.5, 0.5, 2.41), 46: (49.5, 0.7, 0.7, 3.88)}
GGAP_MS = {"strong": 7.35e-4, "weak": 7.35e-5}       # D = 1 and D = 0.1

# FEM<m>_GJ<gj>_VC_<dataset>_nm<M>_nr<R>_dt<tag>_FNN_hid<sizes>_<scratch | scratch_seed<k>>_<kind>.pth
NAME_PATTERN = re.compile(r"^FEM(?P<mesh>\d+)_GJ(?P<gj>strong|weak)_VC_(?P<dataset>.+?)_nm(?P<nm>\d+)_nr\d+_dt[0-9p]+"
                          r"_FNN_hid[0-9-]+_scratch(?:_seed(?P<seed>\d+))?_(?P<kind>best_val|best_train)\.pth$")


class ManifestMismatch(Exception):
    """A checkpoint does not match the requested mesh / coupling / input set, or its name, weights and training
    manifest disagree (exit status 3 of the drivers)."""


# --------------------------------------------------------------------------- .pth reader (no PyTorch)
_STORAGE_DTYPES = {
    "DoubleStorage": np.float64, "FloatStorage": np.float32, "HalfStorage": np.float16,
    "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16, "CharStorage": np.int8,
    "ByteStorage": np.uint8, "BoolStorage": np.bool_,
}


class _StorageType:
    def __init__(self, name: str) -> None:
        if name not in _STORAGE_DTYPES:
            raise pickle.UnpicklingError(f"unsupported tensor storage torch.{name}")
        self.dtype = np.dtype(_STORAGE_DTYPES[name])


def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad=False, backward_hooks=None,
                       metadata=None):
    size, stride = tuple(int(s) for s in size), tuple(int(s) for s in stride)
    off = int(storage_offset)
    # the tensor must lie inside its storage (torch.save always writes it so; as_strided would read past the buffer)
    if off < 0 or len(size) != len(stride) or any(n < 0 for n in size) or any(s < 0 for s in stride):
        raise pickle.UnpicklingError("invalid tensor size/stride/offset in checkpoint")
    if all(n > 0 for n in size) and off + sum((n - 1) * s for n, s in zip(size, stride, strict=True)) >= storage.size:
        raise pickle.UnpicklingError("tensor extends past its storage in checkpoint")
    if not size:
        return storage[off].copy()
    view = np.lib.stride_tricks.as_strided(storage[off:], shape=size,
                                           strides=tuple(s * storage.itemsize for s in stride))
    return np.array(view, copy=True)


def _rebuild_parameter(data, requires_grad=False, backward_hooks=None):
    return data


class _Unpickler(pickle.Unpickler):
    def __init__(self, stream, archive: zipfile.ZipFile, prefix: str, big_endian: bool) -> None:
        super().__init__(stream)
        self._archive, self._prefix, self._big = archive, prefix, big_endian
        self._loaded: dict = {}

    def find_class(self, module, name):
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch._utils" and name == "_rebuild_parameter":
            return _rebuild_parameter
        if module == "torch" and name.endswith("Storage"):
            return _StorageType(name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a checkpoint")

    def persistent_load(self, pid):
        kind, storage_type, key, _location, numel = pid
        if kind != "storage" or not isinstance(storage_type, _StorageType):
            raise pickle.UnpicklingError(f"unexpected persistent id {pid!r}")
        if key not in self._loaded:
            raw = self._archive.read(f"{self._prefix}data/{key}")
            dtype = storage_type.dtype.newbyteorder(">" if self._big else "<")
            arr = np.frombuffer(raw, dtype=dtype, count=int(numel))
            self._loaded[key] = arr.astype(storage_type.dtype, copy=False)
        return self._loaded[key]


def read_state_dict(path: str | os.PathLike) -> dict[str, np.ndarray]:
    """``torch.load(path, weights_only=True)`` of a zip-format ``state_dict``, as NumPy arrays."""
    path = Path(path)
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        raise ValueError(f"{path.name}: not a zip archive (a legacy non-zip PyTorch checkpoint?); re-save it once "
                         "with torch.save(torch.load(f), f)") from None
    with archive:
        names = archive.namelist()
        pkl = [n for n in names if n.endswith("data.pkl")]
        if len(pkl) != 1:
            raise ValueError(f"{path.name}: not a zip-format PyTorch checkpoint")
        prefix = pkl[0][:-len("data.pkl")]
        big = False
        if f"{prefix}byteorder" in names:
            big = archive.read(f"{prefix}byteorder").decode().strip() == "big"
        with archive.open(pkl[0]) as stream:
            state = _Unpickler(stream, archive, prefix, big).load()
    if not isinstance(state, dict):
        raise ValueError(f"{path.name}: the checkpoint is not a state_dict")
    return dict(state)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------- network
def load_fml_weights(state_dict: dict) -> tuple[list, tuple]:
    """Ordered [(W, b), ...] hidden layers and (W_out, b_out), as JAX arrays in the checkpoint's dtype."""
    idxs = sorted({int(m.group(1)) for k in state_dict for m in [re.match(r"hidden_layers\.(\d+)\.weight$", k)] if m})
    hidden = [(jnp.asarray(state_dict[f"hidden_layers.{i}.weight"]), jnp.asarray(state_dict[f"hidden_layers.{i}.bias"]))
              for i in idxs]
    return hidden, (jnp.asarray(state_dict["fc_delta_out.weight"]), jnp.asarray(state_dict["fc_delta_out.bias"]))


def fml_forward(qoi_hist, ctrl_hist, ctrl_now, hidden, out):
    """Network output (nj, 2) from the histories (nj, 2, M+1), (nj, 4, M+1) and the target-time controls (nj, 4)."""
    nj = qoi_hist.shape[0]
    ctrl_full = jnp.concatenate((ctrl_hist, ctrl_now[..., None]), axis=2)            # (nj, 4, M+2)
    x = jnp.concatenate((qoi_hist.reshape(nj, -1), ctrl_full.reshape(nj, -1)), axis=1)
    for W, b in hidden:
        x = jnp.maximum(x @ W.T + b, 0.0)                                            # Linear + ReLU
    return x @ out[0].T + out[1]                                                     # FNN: no residual


@dataclass
class FMLModel:
    """One flow-map checkpoint (or the merged network of an ensemble, see ``ensemble_model``) as JAX matrices."""

    label: str
    checkpoint: Path
    hidden: list
    out: tuple
    history_length: int
    sha256: str
    rest_bias: np.ndarray = field(default_factory=lambda: np.zeros(2))
    rest_drift_mv_per_ms: float = 0.0
    # 4 = [V_lead, V_trail, 100 h j lead, 100 h j trail]; 2 = the two voltages only ("no hj"), stored with zero
    # weights on the two availability channels so every network takes the same 4-channel input.
    num_ctrl: int = NUM_CTRL
    gj_coupling: str = ""                      # "strong" (D = 1) or "weak" (D = 0.1)
    mesh_index: int | None = None

    @property
    def num_memory(self) -> int:
        return self.history_length - 1

    @property
    def uses_hj(self) -> bool:
        return self.num_ctrl == NUM_CTRL


def _base_name(name: str) -> str:
    """File name without ``_best_val.pth`` / ``_best_train.pth``."""
    return re.sub(r"_(best_val|best_train)\.pth$", "", name)


def find_manifest(checkpoint: Path) -> Path | None:
    """The training manifest next to a checkpoint: ``<base>_complete.json``, else ``<base>_training_manifest.json``."""
    base = _base_name(checkpoint.name)
    for cand in (checkpoint.with_name(f"{base}_complete.json"), checkpoint.with_name(f"{base}_training_manifest.json")):
        if cand.is_file():
            return cand
    return None


def load_fml_model(checkpoint: str | os.PathLike, label: str) -> FMLModel:
    """Load a ``*.pth`` FNN checkpoint (a path; symlinks are not resolved) into JAX arrays."""
    checkpoint = Path(os.path.abspath(os.path.expanduser(os.fspath(checkpoint))))
    if not checkpoint.is_file():
        raise FileNotFoundError(f"FML checkpoint not found: {checkpoint}")
    state_dict = read_state_dict(checkpoint)
    if "_ResNet_" in checkpoint.name:
        raise NotImplementedError(f"{checkpoint.name}: ResNet checkpoints (residual output) are not supported")
    if any(("running_mean" in k) or ("num_batches_tracked" in k) for k in state_dict):
        raise NotImplementedError(f"{checkpoint.name}: BatchNorm layers are not supported")
    bad = [k for k, v in state_dict.items() if k.endswith(".weight") and np.ndim(v) != 2]
    if bad:
        raise NotImplementedError(f"{checkpoint.name}: unexpected non-Linear weights {bad}")
    hidden, out = load_fml_weights(state_dict)
    in_dim = int(hidden[0][0].shape[1])
    # input = NUM_QOI (M+1) + C (M+2) with C control channels.  The width alone does not decide C (310 = 4 channels
    # with M = 50 or 2 channels with M = 76), so C is taken from the name ("_hj_" = 4) and M checked against "nm<M>".
    num_ctrl = NUM_CTRL if "_hj_" in checkpoint.name else 2
    hist, rem = divmod(in_dim - num_ctrl, NUM_QOI + num_ctrl)
    if rem != 0 or hist <= 0:
        raise ValueError(f"{checkpoint.name}: first-layer width {in_dim} does not match the per-channel M+2 "
                         f"Ctrl contract with {NUM_QOI} QoI and {num_ctrl} Ctrl channels.")
    m = re.search(r"_nm(\d+)_", checkpoint.name)
    if m and int(m.group(1)) + 1 != hist:
        raise ManifestMismatch(f"{checkpoint.name}: history length {hist} from the first layer, "
                               f"{int(m.group(1)) + 1} from the name")
    gj = "strong" if "_GJstrong_" in checkpoint.name else "weak" if "_GJweak_" in checkpoint.name else ""
    mm = re.match(r"FEM(\d+)_", checkpoint.name)
    mesh = int(mm.group(1)) if mm else None
    # the training manifest next to the checkpoint (read only, when present) must agree with what the name says;
    # it also supplies the coupling class and the mesh of a checkpoint whose name does not carry them
    manifest = find_manifest(checkpoint)
    if manifest is not None:
        info = json.loads(manifest.read_text(encoding="utf-8"))
        if "num_memory" in info and int(info["num_memory"]) + 1 != hist:
            raise ManifestMismatch(f"{checkpoint.name}: history length {hist} from the first layer, "
                                   f"{int(info['num_memory']) + 1} in {manifest.name}")
        for key, value in (("gj_coupling", gj), ("mesh_idx", mesh)):
            if info.get(key) not in (None, "") and value not in (None, "") and str(info[key]) != str(value):
                raise ManifestMismatch(f"{checkpoint.name}: {key} {value!r} from the name, {info[key]!r} in "
                                       f"{manifest.name}")
        gj = gj or str(info.get("gj_coupling") or "")
        mesh = mesh if mesh is not None else (None if info.get("mesh_idx") is None else int(info["mesh_idx"]))
    if int(out[0].shape[0]) != NUM_QOI:
        raise ValueError(f"{checkpoint.name}: output width {out[0].shape[0]} != {NUM_QOI}")
    if num_ctrl < NUM_CTRL:
        # zero weights on the availability channels (history and target time): the 4-channel input of the solver
        # gives exactly the output of the 2-channel network
        W, b = hidden[0]
        pad = jnp.zeros((W.shape[0], (NUM_CTRL - num_ctrl) * (hist + 1)), dtype=W.dtype)
        hidden = [(jnp.concatenate((W, pad), axis=1), b)] + list(hidden[1:])
    return FMLModel(label=label, checkpoint=checkpoint, hidden=hidden, out=out, history_length=int(hist),
                    sha256=file_sha256(checkpoint), num_ctrl=num_ctrl, gj_coupling=gj, mesh_index=mesh)


# --------------------------------------------------------------------------- ensembles and manifests
def ensemble_model(members, label):
    """Ensemble surrogate of K FNN checkpoints (Churchill et al. 2023, Eq. 3.13): at every step the K networks get the
    same input and their outputs are averaged; the average is committed to the shared history by the solver.
    Returns an FMLModel whose hidden/out are the exact mean as ONE block-diagonal network (used by the reference engine
    and the rest diagnostics) and whose ``members`` the fast engine evaluates separately."""
    K = len(members)
    h0 = members[0]
    if any(m.history_length != h0.history_length or m.num_ctrl != h0.num_ctrl or len(m.hidden) != len(h0.hidden)
           for m in members):
        raise ConfigError("ensemble members differ in history length / ctrl channels / depth")
    hidden = [(jnp.concatenate([m.hidden[0][0] for m in members], axis=0),
               jnp.concatenate([m.hidden[0][1] for m in members], axis=0))]
    for li in range(1, len(h0.hidden)):
        Ws = [m.hidden[li][0] for m in members]
        rows = []
        for i, W in enumerate(Ws):
            rows.append(jnp.concatenate([W if j == i else jnp.zeros((W.shape[0], Ws[j].shape[1]), W.dtype)
                                         for j in range(K)], axis=1))
        hidden.append((jnp.concatenate(rows, axis=0), jnp.concatenate([m.hidden[li][1] for m in members], axis=0)))
    out = (jnp.concatenate([m.out[0] for m in members], axis=1) / K, sum(m.out[1] for m in members) / K)
    ens = dataclasses.replace(h0, label=label, hidden=hidden, out=out)
    # the fast engine evaluates the members separately on the same input and averages their outputs
    # (solver_fast._FastEnsembleNet), which is cheaper than the block-diagonal network
    ens.members = list(members)
    return ens


def checkpoint_manifest(path: Path, mesh: int, gj: str, inputs: str) -> dict:
    """Training manifest of a checkpoint, checked against the requested mesh / gj / inputs; raises ManifestMismatch
    on a conflict.

    FML/02_training writes <base>_complete.json (keys mesh_idx, gj_coupling, num_memory, checkpoints.<kind>.sha256)
    only when a run reached its last epoch; <base>_training_manifest.json (same keys) is read when there is no
    _complete.json.  Without any manifest the FEM<m>_GJ<gj>_ prefix of the file name is the only record and must match.
    """
    path = Path(path)
    name = path.name
    base = _base_name(name)
    kind = "best_val" if name.endswith("_best_val.pth") else "best_train" if name.endswith("_best_train.pth") else None
    src = find_manifest(path)
    info = None if src is None else json.loads(src.read_text(encoding="utf-8"))
    m = re.match(r"^FEM(\d+)_GJ(strong|weak)_", name)
    name_mesh, name_gj = (int(m.group(1)), m.group(2)) if m else (None, None)
    errors = []
    if info is not None:
        if int(info.get("mesh_idx", -1)) != mesh:
            errors.append(f"manifest mesh_idx {info.get('mesh_idx')} != requested mesh {mesh}")
        if str(info.get("gj_coupling", "")) != gj:
            errors.append(f"manifest gj_coupling '{info.get('gj_coupling')}' != requested gj {gj}")
    elif name_mesh is None:
        errors.append("no training manifest and no FEM<m>_GJ<gj>_ prefix in the file name: mesh and coupling "
                      "cannot be checked")
    if name_mesh is not None and (name_mesh, name_gj) != (mesh, gj):
        errors.append(f"file name says FEM{name_mesh} GJ{name_gj}, requested mesh {mesh} gj {gj}")
    if ("_hj_" in name) != (inputs == "hj"):
        errors.append(f"file name {'has' if '_hj_' in name else 'lacks'} the _hj_ (4-channel) tag, requested "
                      f"inputs {inputs}")
    if errors:
        raise ManifestMismatch(f"checkpoint {path}: " + "; ".join(errors)
                               + (f" (manifest {src})" if src else "") + "\nrefusing to run; fix the mesh, gj or "
                               "inputs (data set) of the request")
    sha_rec = (((info or {}).get("checkpoints") or {}).get(kind) or {}).get("sha256") if kind else None
    return {"manifest": str(src) if src else None, "manifest_kind": None if src is None else src.name[len(base) + 1:-5],
            "training_complete": bool(src is not None and src.name.endswith("_complete.json")
                                      or (info or {}).get("completed_at")),
            "epochs_completed": (info or {}).get("epochs_completed"), "manifest_sha256": sha_rec,
            "manifest_num_memory": (info or {}).get("num_memory")}


def load_ensemble(paths, label: str, mesh: int, gj: str, inputs: str, log=None):
    """Load the K checkpoints of one region (K >= 1, in the given order) after checking every one against its manifest.

    Returns ``(model, members_info)``.  K = 1: the plain ``FMLModel`` (no ``members``: the fast engine then runs the
    single-network code path).  K > 1: ``ensemble_model`` of the K members.  ``members_info`` holds per member:
    path, name, sha256, manifest (file name or None), manifest_kind, manifest_sha256, sha256_matches_manifest
    (None without a recorded sha256), training_complete, epochs_completed, num_memory (from the first layer),
    manifest_num_memory and ``checkpoint_manifest`` (the dict of ``checkpoint_manifest`` with
    sha256_matches_manifest, as a production summary.json stores it).  Raises ManifestMismatch (exit 3) on any
    conflict, ConfigError (exit 2) for a missing or unreadable file or members that cannot form one ensemble.
    """
    say = log if log is not None else (lambda msg: print(msg, file=sys.stderr, flush=True))
    paths = [Path(os.path.abspath(os.path.expanduser(os.fspath(p)))) for p in paths]
    if not paths:
        raise ConfigError(f"{label}: no checkpoint given")
    if len({str(p) for p in paths}) != len(paths):
        raise ConfigError(f"{label}: the same checkpoint is listed twice")
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise ConfigError(f"{label}: checkpoint(s) not found: " + ", ".join(missing))
    models, info = [], []
    for p in paths:
        manifest = checkpoint_manifest(p, mesh, gj, inputs)                  # ManifestMismatch -> exit 3
        try:
            model = load_fml_model(p, label if len(paths) == 1 else p.name[:-4])
        except (ValueError, NotImplementedError, OSError, pickle.UnpicklingError) as exc:
            raise ConfigError(f"{label}: cannot use checkpoint {p}: {exc}") from None
        num_memory = manifest["manifest_num_memory"]
        if num_memory is not None and int(num_memory) + 1 != model.history_length:
            raise ManifestMismatch(f"checkpoint {p}: history {model.history_length} from the first layer, "
                                   f"num_memory {manifest['manifest_num_memory']} + 1 in {manifest['manifest']}")
        match = None if manifest["manifest_sha256"] is None else manifest["manifest_sha256"] == model.sha256
        if match is False:
            raise ManifestMismatch(f"checkpoint {p}: SHA-256 {model.sha256} differs from {manifest['manifest_sha256']} "
                                   f"recorded in {manifest['manifest']}; the file was changed after training")
        if manifest["manifest"] is None:
            say(f"WARNING: {p.name}: no training manifest next to the checkpoint (training_complete False); "
                "only its file name could be checked")
        models.append(model)
        info.append({
            "path": str(p), "name": p.name, "sha256": model.sha256,
            "manifest": None if manifest["manifest"] is None else Path(manifest["manifest"]).name,
            "manifest_kind": manifest["manifest_kind"], "manifest_sha256": manifest["manifest_sha256"],
            "sha256_matches_manifest": match, "training_complete": manifest["training_complete"],
            "epochs_completed": manifest["epochs_completed"], "num_memory": model.num_memory,
            "manifest_num_memory": manifest["manifest_num_memory"],
            "checkpoint_manifest": dict(manifest, sha256_matches_manifest=match),
        })
    h0 = models[0]
    for p, m in zip(paths[1:], models[1:], strict=True):
        if m.history_length != h0.history_length or m.num_ctrl != h0.num_ctrl or len(m.hidden) != len(h0.hidden):
            raise ConfigError(f"{label}: {p.name} has history {m.history_length}, {m.num_ctrl} ctrl channels and "
                              f"{len(m.hidden)} hidden layers; {paths[0].name} has {h0.history_length}, "
                              f"{h0.num_ctrl} and {len(h0.hidden)}: they cannot form one ensemble")
    if len(models) == 1:
        return models[0], info
    return ensemble_model(models, label), info


def ensemble_manifest(members_info: list) -> dict:
    """The ``checkpoint_manifest`` record of an ensemble for a summary: the first member's dict, with
    sha256_matches_manifest = True when every member's SHA-256 equals its manifest record (None when a member has
    no recorded SHA-256)."""
    out = dict(members_info[0]["checkpoint_manifest"])
    matches = [m["sha256_matches_manifest"] for m in members_info]
    out["sha256_matches_manifest"] = None if any(x is None for x in matches) else all(matches)
    return out


def region_labels(outside_mesh, outside_gj, inside_mesh, inside_gj) -> list[str]:
    """Text for the two regions of a sheet or block: geometry (dp/dip) and gap-junction class, never a mesh number."""
    return [region_label(outside_mesh, outside_gj, "outside"), region_label(inside_mesh, inside_gj, "inside")]


# --------------------------------------------------------------------------- the table of maps
def _seed_of(match) -> int:
    return 1 if match.group("seed") is None else int(match.group("seed"))


def list_maps(folder: Path, group: str = "") -> list[dict]:
    """The best_val maps of a folder: key, data set, memory, inputs, seed and the manifest check of each."""
    rows = []
    for f in sorted(Path(folder).glob("*_best_val.pth")):
        m = NAME_PATTERN.match(f.name)
        if not m:
            rows.append({"group": group, "name": f.name, "mesh": None, "gj": "?", "dataset": "?", "memlen": None,
                         "inputs": "?", "seed": None, "check": "unknown name"})
            continue
        src = find_manifest(f)
        check = "no manifest"
        if src is not None:
            info = json.loads(src.read_text(encoding="utf-8"))
            rec = ((info.get("checkpoints") or {}).get("best_val") or {}).get("sha256")
            check = "no sha256" if rec is None else ("ok" if rec == file_sha256(f) else "SHA-256 MISMATCH")
        rows.append({"group": group, "name": f.name, "mesh": int(m.group("mesh")), "gj": m.group("gj"),
                     "dataset": m.group("dataset"), "memlen": int(m.group("nm")),
                     "inputs": "hj" if "_hj_" in f.name else "nohj", "seed": _seed_of(m), "check": check})
    rows.sort(key=lambda r: (r["group"], r["dataset"], r["memlen"] or 0, r["mesh"] or 0, r["gj"], r["seed"] or 0))
    return rows


def main(argv: list[str] | None = None) -> int:
    import argparse

    from fml_tissue import paths

    cfg = paths.fml_config
    groups = {group: key for key, group in cfg.SHIPPED_MODEL_GROUPS.items()}
    ap = argparse.ArgumentParser(
        prog="numsim.py models",
        description="Table of the flow maps: the shipped models/<group> folders (default: all six) or the maps "
                    "trained with this package (--models work, FML_MODEL_DIR).  The last column compares the "
                    "SHA-256 of each best_val checkpoint with its training manifest.")
    ap.add_argument("--group", choices=sorted(groups), help="one shipped group folder")
    ap.add_argument("--models", choices=("shipped", "work"), default="shipped",
                    help="shipped = <package>/models (default); work = FML_MODEL_DIR")
    ap.add_argument("--dataset", choices=cfg.TRAIN_DATASETS, help="only this data set")
    ap.add_argument("--memlen", type=int, help="only this memory length (steps of 0.02 ms)")
    a = ap.parse_args(argv)
    try:
        if a.models == "work":
            if a.group:
                raise ConfigError("--group selects a shipped folder; it cannot be combined with --models work")
            folders = [("work", Path(paths.work_model_dir()))]
        elif a.group:
            folders = [(a.group, cfg.MODELS_ROOT / a.group)]
        else:
            folders = [(group, cfg.MODELS_ROOT / group) for group in sorted(groups, key=lambda g: groups[g])]
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    rows = []
    for group, folder in folders:
        if not folder.is_dir():
            print(f"ERROR: {folder} is not a folder", file=sys.stderr)
            return 2
        rows += list_maps(folder, group)
    if a.dataset:
        rows = [r for r in rows if r["dataset"] == a.dataset]
    if a.memlen is not None:
        rows = [r for r in rows if r["memlen"] == a.memlen]
    print(f"{len(rows)} maps")
    print(f"{'group':24s} {'data set':16s} {'M':>3s} {'mem ms':>6s} {'mesh':>4s} {'gj':6s} {'inputs':6s} "
          f"{'seed':>4s}  best_val sha256 == manifest")
    for r in rows:
        mem = "-" if r["memlen"] is None else f"{r['memlen'] * cfg.DT:g}"
        print(f"{r['group']:24s} {r['dataset']:16s} {'-' if r['memlen'] is None else r['memlen']:>3} {mem:>6s} "
              f"{'-' if r['mesh'] is None else r['mesh']:>4} {r['gj']:6s} {r['inputs']:6s} "
              f"{'-' if r['seed'] is None else r['seed']:>4}  {r['check']}")
    bad = [r for r in rows if r["check"] not in ("ok", "no manifest", "no sha256")]
    if bad:
        print(f"{len(bad)} map(s) failed the manifest check", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
