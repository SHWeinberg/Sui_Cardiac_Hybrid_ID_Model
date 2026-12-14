"""Folders, model selection and region labels of the numerical simulations (built on FML/config.py).

``FML/config.py`` is the only place that builds names (map names, ensemble stems) and resolves folders; this module
loads it by its path (no change of ``sys.path``) and adds what the simulation drivers need:

* output folders: ``sim_root()`` ($FML_SIM_DIR, default Numerical_simulation/runs) and ``guard_out()`` (the
  absolute spelling of an output folder; the examples write into their own folders);
* the reference roots (MATLAB output): ``cable_root_or_none()`` and ``cv_root_or_none()`` (None when unset or
  missing: the drivers then skip the reference overlays);
* model selection: ``resolve_seeds`` (the default members, seeds 1-5 of every key, or a given list; always distinct
  and ascending), ``model_paths`` (the shipped ``models/<group>`` folder or a work FML_MODEL_DIR) and
  ``maps_available`` (the keys and seeds in that folder);
* the two regions of a sheet or block: ``add_region_model_args`` / ``load_region_models`` (one map per region, the
  seed ``--seed`` of its key, checked against the training manifests; the 2-D and 3-D runs use no ensembles) and
  ``boundary_area`` (the terminal-patch area of the outside network's mesh; refused when region cells own boundary
  patches and the two meshes' areas differ);
* labels: ``region_label`` ("dp/dip 10/10 nm, Reduced GJ"), never a mesh number.

Configuration errors raise ``ConfigError``; the drivers print ``ERROR: <message>`` and exit with status 2.
Nothing here imports JAX or touches the disk at import time except reading FML/config.py.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

NUMSIM_ROOT = Path(__file__).resolve().parents[1]                  # <package>/Numerical_simulation
PACKAGE_ROOT = NUMSIM_ROOT.parent                                  # <package>
REFERENCE_CSV = NUMSIM_ROOT / "reference" / "cv_bcl_reference.csv"
_CONFIG_FILE = PACKAGE_ROOT / "FML" / "config.py"


class ConfigError(Exception):
    """A configuration error (bad option, missing input): exit status 2."""


def _load_config():
    """FML/config.py as the module ``fml_config`` (loaded once, cached in ``sys.modules``)."""
    module = sys.modules.get("fml_config")
    if module is not None:
        return module
    if not _CONFIG_FILE.is_file():
        raise ImportError(f"{_CONFIG_FILE} not found: Numerical_simulation/ must stay inside the package next to FML/")
    spec = importlib.util.spec_from_file_location("fml_config", _CONFIG_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["fml_config"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules["fml_config"]
        raise
    return module


fml_config = _load_config()


# --------------------------------------------------------------------------- folders
def sim_root() -> str:
    """Output root of runs started without an output folder: $FML_SIM_DIR, else Numerical_simulation/runs."""
    text = os.environ.get("FML_SIM_DIR", "").strip()
    return guard_out(text if text else NUMSIM_ROOT / "runs", "FML_SIM_DIR")


def guard_out(path, what: str) -> str:
    """Absolute spelling of an output folder or file (symlinks kept); ConfigError when it is unset or empty."""
    if path is None or not os.fspath(path).strip():
        raise ConfigError(f"{what} is not set")
    return os.path.abspath(os.path.expanduser(os.fspath(path)))


def work_model_dir() -> str:
    """FML_MODEL_DIR (default $FML_WORK_DIR/model): the maps trained with this package."""
    try:
        return fml_config.runtime_dir("MODEL")
    except ValueError as exc:
        raise ConfigError(str(exc)) from None


def _existing_root(getter) -> str | None:
    try:
        root = getter()
    except ValueError:
        return None
    return root if os.path.isdir(root) else None


def cable_root_or_none() -> str | None:
    """CABLE_ROOT (default $FML_WORK_DIR/fem/cable_runs), or None when it is unset, invalid or missing."""
    return _existing_root(fml_config.cable_root)


def cv_root_or_none() -> str | None:
    """CV_ROOT (default $FML_WORK_DIR/fem/cv_reference), or None when it is unset, invalid or missing."""
    return _existing_root(fml_config.cv_root)


# --------------------------------------------------------------------------- model selection
def inputs_of(dataset: str) -> str:
    """Control inputs of a data set's maps: "hj" (V and 100 h j of both cells) or "nohj" (the two voltages)."""
    return "hj" if str(dataset).endswith("_hj") else "nohj"


def run_group(dataset: str, memlen: int) -> str:
    """Folder of one data set and memory length in the output tree: <dataset>_nm<M> (the vocabulary of Part 2)."""
    return f"{dataset}_nm{int(memlen)}"


def _seed_list(spec) -> list[int]:
    if isinstance(spec, str):
        items = spec.replace(",", " ").split()
    else:
        try:
            items = list(spec)
        except TypeError:
            items = [spec]
    seeds = []
    for item in items:
        if isinstance(item, bool):
            raise ConfigError(f"seeds must be integers >= 1, got {item!r}")
        try:
            value = int(str(item).strip()) if isinstance(item, str) else int(item)
        except (TypeError, ValueError):
            raise ConfigError(f"seeds must be integers >= 1, got {item!r}") from None
        if value != item and not isinstance(item, str):
            raise ConfigError(f"seeds must be integers >= 1, got {item!r}")
        seeds.append(value)
    if not seeds:
        raise ConfigError("no seed given")
    if min(seeds) < 1:
        raise ConfigError(f"seeds must be >= 1, got {seeds}")
    if len(set(seeds)) != len(seeds):
        raise ConfigError(f"a seed is listed twice: {seeds}")
    return sorted(seeds)


def resolve_seeds(spec=None) -> list[int]:
    """Ensemble members of one key, ascending.

    ``spec`` None: the default members, seeds 1-5 (FML/config.py DEFAULT_SEEDS; the shipped maps of every key).
    Otherwise integers given as a string (blanks or commas) or an iterable.  They must be distinct and >= 1 and are
    returned in ascending order (the member order changes the result at rounding level).
    """
    if spec is None:
        return list(fml_config.DEFAULT_SEEDS)
    try:
        return _seed_list(spec)
    except ConfigError as exc:
        raise ConfigError(f"{exc} (members are seeds, e.g. '1 2 3' or 1; default: seeds 1-5)") from None


def stem(mesh: int, gj: str, seeds) -> str:
    """Folder stem of an ensemble: ens_FEM<m>_<gj> for seeds 1-5, else ..._seeds<k1>-<k2>-... (FML/config.py)."""
    return fml_config.ensemble_stem(mesh, gj, list(seeds))


def _model_folder(dataset: str, memlen: int, source: str) -> str:
    """Folder of the maps of one data set and memory length: shipped models/<group> or the work FML_MODEL_DIR."""
    if source == "shipped":
        try:
            return fml_config.shipped_model_dir(dataset, memlen)
        except ValueError:
            raise ConfigError(f"{dataset}_nm{memlen} is not shipped in models/ (shipped: "
                              + ", ".join(f"{d}_nm{m}" for d, m in fml_config.SHIPPED_MODEL_GROUPS)
                              + "); use --models work (MODELS=work) for maps trained with this package") from None
    if source == "work":
        return work_model_dir()
    raise ConfigError(f"models source must be shipped or work, got {source!r}")


def model_paths(mesh: int, gj: str, dataset: str, memlen: int, seeds, kind: str = "best_val",
                source: str = "shipped") -> list[Path]:
    """Checkpoint files of the given members (ascending seeds) of one key.

    ``source`` = "shipped": <package>/models/<group> (FML/config.py shipped_model_dir; read only); "work":
    FML_MODEL_DIR (default $FML_WORK_DIR/model), the maps trained with this package.  Names come from
    FML/config.py model_name.  ConfigError for a data set / memory that is not shipped, an invalid key or a
    missing file (the message names the seeds of that key in the folder).
    """
    if kind not in ("best_val", "best_train"):
        raise ConfigError(f"checkpoint kind must be best_val or best_train, got {kind!r}")
    seeds = _seed_list(seeds)
    folder = _model_folder(dataset, memlen, source)
    try:
        names = [fml_config.model_name(mesh, gj, memlen, dataset, seed) for seed in seeds]
    except ValueError as exc:
        raise ConfigError(str(exc)) from None
    files = [Path(folder) / f"{name}_{kind}.pth" for name in names]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        found = maps_available(dataset, memlen, kind=kind, source=source).get((int(mesh), gj), [])
        raise ConfigError(f"{len(missing)} of {len(files)} checkpoint(s) not found ({source} models): "
                          + ", ".join(missing) + "; "
                          + (f"seeds available for this key: {' '.join(map(str, found))}" if found
                             else "this key has no map there"))
    return files


def maps_available(dataset: str, memlen: int, kind: str = "best_val", source: str = "shipped") -> dict:
    """{(mesh, gj): seeds} of the ``kind`` checkpoints of one data set and memory length in the models folder of
    ``source`` (the folder of ``model_paths``), keys and seeds ascending; only files named exactly as FML/config.py
    model_name names them count."""
    from fml_tissue.networks import NAME_PATTERN
    if kind not in ("best_val", "best_train"):
        raise ConfigError(f"checkpoint kind must be best_val or best_train, got {kind!r}")
    folder = Path(_model_folder(dataset, memlen, source))
    found: dict = {}
    for f in sorted(folder.glob(f"*_{kind}.pth")) if folder.is_dir() else ():
        m = NAME_PATTERN.match(f.name)
        if m is None:
            continue
        mesh, gj = int(m.group("mesh")), m.group("gj")
        seed = 1 if m.group("seed") is None else int(m.group("seed"))
        try:
            name = fml_config.model_name(mesh, gj, memlen, dataset, seed)
        except ValueError:                        # a key, data set or seed the package does not know
            continue
        if f.name == f"{name}_{kind}.pth":
            found.setdefault((mesh, gj), []).append(seed)
    return {key: sorted(seeds) for key, seeds in sorted(found.items())}


# --------------------------------------------------------------------------- labels and areas
def region_label(mesh, gj, fallback: str = "outside") -> str:
    """'dp/dip 10/10 nm, Reduced GJ': the junction geometry and the gap-junction class (fallback when unknown)."""
    parts = []
    if mesh is not None and int(mesh) in fml_config.GEOMETRY_NM:
        dp, dip = fml_config.GEOMETRY_NM[int(mesh)]
        parts.append(f"dp/dip {dp:g}/{dip:g} nm")
    if gj in fml_config.GJ_LABEL:
        parts.append(fml_config.GJ_LABEL[gj])
    return ", ".join(parts) if parts else fallback


def _region_cells_on_boundary(graph) -> int:
    from fml_tissue import geometry2d, geometry3d
    if isinstance(graph, geometry3d.TissueGraph3D):
        return geometry3d.region_cells_on_boundary(graph)
    return geometry2d.region_cells_on_boundary(graph)


def boundary_area(graph, outside_mesh, inside_mesh, value="auto") -> tuple[float, str]:
    """Terminal-patch area (um^2) of every boundary patch of a sheet or block, and where it comes from.

    "auto" (or None): the area of the OUTSIDE network's mesh (sum(FEM_data.partition_surface) of its FEMDATA file).
    Refused (ConfigError) when cells of the inside region own boundary patches and the inside mesh's area differs
    (or is unknown): those patches would get another mesh's area.  A number is used for every patch as given.
    """
    from fml_tissue import cell
    if value is not None and not (isinstance(value, str) and value.strip().lower() == "auto"):
        try:
            area = float(value)
        except (TypeError, ValueError):
            raise ConfigError(f"boundary area must be 'auto' or a number of um^2, got {value!r}") from None
        if not 0.0 < area < float("inf"):
            raise ConfigError(f"boundary area must be a positive number of um^2, got {value!r}")
        return area, "command line"
    if outside_mesh is None or int(outside_mesh) not in cell.MESH_BOUNDARY_AREA_UM2:
        raise ConfigError(f"the terminal-patch area of the outside network's mesh ({outside_mesh!r}) is unknown; "
                          "give --boundary-area-um2")
    area = cell.boundary_area_um2(outside_mesh)
    n_region = _region_cells_on_boundary(graph)
    if n_region > 0:
        if inside_mesh is None or int(inside_mesh) not in cell.MESH_BOUNDARY_AREA_UM2:
            raise ConfigError(f"{n_region} cells of the inside region own terminal patches on the outer faces and "
                              f"the inside network's mesh ({inside_mesh!r}) is unknown; shrink the region or give "
                              "--boundary-area-um2")
        inside_area = cell.boundary_area_um2(inside_mesh)
        if inside_area != area:
            raise ConfigError(f"{n_region} cells of the inside region own terminal patches on the outer faces, but "
                              f"the inside mesh's patch area ({inside_area:.4f} um^2, FEM{int(inside_mesh)}) differs "
                              f"from the outside mesh's ({area:.4f} um^2, FEM{int(outside_mesh)}) that every patch "
                              "gets; shrink the region (it must not reach the outer faces) or give "
                              "--boundary-area-um2")
    return area, f"{cell.boundary_area_source(outside_mesh)} (the outside network's mesh)"


# --------------------------------------------------------------------------- the two regions
REGIONS = ("outside", "inside")
DEFAULT_REGION_KEYS = {"outside": ("1", "weak"), "inside": ("31", "weak")}


def seed_arg(text) -> int:
    """argparse type of ``--seed``: one integer >= 1 (anything else exits with status 2)."""
    value = str(text).strip()
    if not (value.isascii() and value.isdigit()) or int(value) < 1:
        raise argparse.ArgumentTypeError(f"one integer >= 1 (one map per region, no ensembles), got {text!r}")
    return int(value)


def add_region_model_args(group) -> None:
    """Model options of a sheet or block (outside region = the tissue, inside = the circle / ellipsoid): one map
    per region, the seed ``--seed`` of its key."""
    group.add_argument("--outside", nargs=2, metavar=("MESH", "GJ"), default=list(DEFAULT_REGION_KEYS["outside"]),
                       help="key of the outside (tissue) maps, e.g. 1 weak (default)")
    group.add_argument("--inside", nargs=2, metavar=("MESH", "GJ"), default=list(DEFAULT_REGION_KEYS["inside"]),
                       help="key of the inside (circle / ellipsoid) maps, e.g. 31 weak (default)")
    group.add_argument("--outside-checkpoint", metavar="PATH", default=None,
                       help="checkpoint file of the outside region instead of the lookup; checked against --outside")
    group.add_argument("--inside-checkpoint", metavar="PATH", default=None,
                       help="checkpoint file of the inside region instead of the lookup; checked against --inside")
    group.add_argument("--dataset", choices=fml_config.TRAIN_DATASETS, default=fml_config.DEFAULT_DATASET,
                       help="cablemix120_hj = V + h*j inputs (default), cablemix120 = voltage only")
    group.add_argument("--memlen", type=int, default=fml_config.DEFAULT_MEMLEN,
                       help="memory length M in steps of 0.02 ms (50 = 1 ms, default; 25, 12)")
    group.add_argument("--seed", type=seed_arg, default=1, metavar="K",
                       help="one map per region: the map of seed K of each region's key (default 1; shipped: seeds "
                            "1-5 of every key); the 2-D and 3-D runs use no ensembles")
    group.add_argument("--models", choices=("shipped", "work"), default="shipped",
                       help="shipped = <package>/models (default, read only); work = FML_MODEL_DIR (maps trained "
                            "with this package)")
    group.add_argument("--checkpoint-kind", choices=("best_val", "best_train"), default="best_val",
                       help="which checkpoint of every map (default best_val)")


def _region_key(values, what: str) -> tuple[int, str]:
    try:
        mesh_text, gj = values
        mesh = int(mesh_text)
    except (TypeError, ValueError):
        raise ConfigError(f"--{what} needs MESH GJ, e.g. 1 weak; got {values!r}") from None
    if mesh not in fml_config.MESHES:
        raise ConfigError(f"--{what}: mesh must be one of {fml_config.MESHES}, got {mesh}")
    if gj not in fml_config.GJS:
        raise ConfigError(f"--{what}: gj must be one of {fml_config.GJS}, got {gj!r}")
    return mesh, gj


def _name_fields(path: Path) -> dict:
    """Data set, memory length and seed read from a package map name (None where the name does not tell)."""
    from fml_tissue.networks import NAME_PATTERN
    m = NAME_PATTERN.match(path.name)
    if not m:
        return {"dataset": None, "memlen": None, "seed": None}
    return {"dataset": m.group("dataset"), "memlen": int(m.group("nm")),
            "seed": 1 if m.group("seed") is None else int(m.group("seed"))}


def _no_map_text(region: str, mesh: int, gj: str, absent: list[int], found: dict, dataset: str, memlen: int,
                 kind: str, source: str) -> str:
    """Error text for seeds of a region's key without a map: the seeds of that key, else the keys of the folder."""
    seeds = found.get((mesh, gj), [])
    text = (f"--{region} {mesh} {gj}: no {kind} map of seed{'s' if len(absent) > 1 else ''} "
            f"{' '.join(map(str, absent))} in {_model_folder(dataset, memlen, source)} ({dataset}_nm{memlen}, "
            f"{source} models); ")
    if seeds:
        return text + f"seeds available for this key: {' '.join(map(str, seeds))}"
    keys = ", ".join(f"{m} {g}" for m, g in found)
    return text + "this key has no map there" + (f" (keys there: {keys})" if keys else " (no map at all)")


def load_region_models(args, log=None, seeds=None):
    """The outside and inside maps of a sheet or block from the options of ``add_region_model_args``.

    One map per region: the map of seed ``args.seed`` (``--seed``) of each region's key, or the checkpoint file
    given for that region (``--outside-checkpoint`` / ``--inside-checkpoint``).  ``seeds`` (Python API only)
    replaces ``args.seed`` by these members of each key; several give a per-step ensemble per region
    (``networks.load_ensemble``).  The command line has no ensembles.

    Returns ``(outside_model, inside_model, info)`` with ``info[region]`` (region "outside" / "inside") = dict(mesh,
    gj, dataset, memlen, seeds (a list; None when the name of a given file does not tell), inputs, models_source
    ("shipped" | "work" | "paths"), checkpoints (paths as str), names, sha256 (lists, member order), members
    (``networks.load_ensemble`` records), ensemble_size (1 = one map), label, manifests_ok).  ConfigError for bad
    options, a seed without a map (the message names the seeds of that key), missing files or regions with different
    inputs or memory; ManifestMismatch for a checkpoint that does not match its key or manifest.
    """
    from fml_tissue import networks

    wanted = _seed_list([args.seed] if seeds is None else seeds)
    models, info = {}, {}
    for region in REGIONS:
        mesh, gj = _region_key(getattr(args, region), region)
        given = getattr(args, f"{region}_checkpoint", None)
        if given:
            files = [Path(os.path.abspath(os.path.expanduser(os.fspath(given))))]
            fields = _name_fields(files[0])
            inputs = "hj" if "_hj_" in files[0].name else "nohj"
            dataset, memlen = fields["dataset"], fields["memlen"]
            region_seeds = None if fields["seed"] is None else [fields["seed"]]
            source = "paths"
        else:
            dataset, memlen = args.dataset, int(args.memlen)
            found = maps_available(dataset, memlen, kind=args.checkpoint_kind, source=args.models)
            absent = [s for s in wanted if s not in found.get((mesh, gj), [])]
            if absent:
                raise ConfigError(_no_map_text(region, mesh, gj, absent, found, dataset, memlen, args.checkpoint_kind,
                                               args.models))
            region_seeds = wanted
            files = model_paths(mesh, gj, dataset, memlen, wanted, kind=args.checkpoint_kind, source=args.models)
            inputs = inputs_of(dataset)
            source = args.models
        label = region_label(mesh, gj, region)
        model, members = networks.load_ensemble(files, label, mesh, gj, inputs, log=log)
        models[region] = model
        info[region] = {
            "mesh": mesh, "gj": gj, "dataset": dataset, "memlen": memlen, "seeds": region_seeds, "inputs": inputs,
            "models_source": source, "checkpoints": [str(f) for f in files], "names": [f.name for f in files],
            "sha256": [m["sha256"] for m in members], "members": members, "ensemble_size": len(files),
            "label": label,
            "manifests_ok": all(m["sha256_matches_manifest"] is True for m in members),
        }
    if info["outside"]["inputs"] != info["inside"]["inputs"]:
        raise ConfigError("the outside and inside maps must use the same inputs (both V + h*j or both voltage "
                          f"only); got {info['outside']['inputs']} outside and {info['inside']['inputs']} inside")
    if models["outside"].history_length != models["inside"].history_length:
        raise ConfigError("the outside and inside maps must have the same memory length; got "
                          f"{models['outside'].num_memory} and {models['inside'].num_memory} steps")
    return models["outside"], models["inside"], info
