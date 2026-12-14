"""Recipe, names and folders of the FML part of the package.

Pure Python (os and pathlib only): no torch, no command line, no side effects at
import or construction, and no directory is created here.  Every entry script
puts the FML folder on sys.path and imports this module:

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from config import Config

(Numerical_simulation/ loads this file by its path, without changing sys.path.)

It holds
  * the fixed recipe: flow-map step, recurrence, network, optimiser and seeds;
  * the naming scheme of every data file, report, checkpoint, manifest, lock file,
    training log and ensemble (no other file and no bash script builds these
    names; model_name() and ensemble_stem() give them without any environment);
  * the shipped models: models/ at the package root holds the published maps,
    read only, one folder per data set and memory length (SHIPPED_MODEL_GROUPS,
    shipped_model_dir());
  * the runtime directories and the FEM input roots.  They come from environment
    variables, are made absolute (symlinks kept, so stored strings keep the user's
    spelling) and are refused when they lie inside the package, which holds code
    and shipped inputs only (the MATLAB inputs and the models, read only).

Data contract: QoI and Ctrl bursts start at the same time, and every Ctrl burst
holds one more sample than its QoI burst.  The extra sample is the known
target-time input of the flow map.

Environment
-----------
FML_WORK_DIR    Base folder of everything the pipeline writes; it must lie outside
                the package.  Required unless every variable below that is needed
                is set.  Each of them defaults to a folder below FML_WORK_DIR and
                can be set on its own, e.g. to read existing data:
                  FML_DATA_DIR    $FML_WORK_DIR/data             NPZ data sets, reports
                  FML_MODEL_DIR   $FML_WORK_DIR/model            checkpoints, manifests, locks
                  FML_LOG_DIR     $FML_WORK_DIR/logs             training logs, in FEM<m>/GJ<gj>/
                  FML_EVAL_DIR    $FML_WORK_DIR/eval             evaluation output
                  FML_SIM_DIR     $FML_WORK_DIR/numsim           runtime_dir("SIM") only; see runtime_dir()
                  CABLE_ROOT      $FML_WORK_DIR/fem/cable_runs   FEM cable runs (MATLAB output)
                  VC_ROOT         $FML_WORK_DIR/fem/vc_cases     pair-clamp VC cases (MATLAB output)
                  CV_ROOT         $FML_WORK_DIR/fem/cv_reference CV references (MATLAB output)
Training settings read by Config(); the defaults are the production values:
  NUM_EPOCHS 60000, CHECKPOINT_EPOCH_INTERVAL 500, RESUME_TRAINING true,
  COLLAPSE_GUARD_FACTOR 20, COLLAPSE_GUARD_PATIENCE 10 (>= 1: the guard is always on).

Shipped models (read only)
--------------------------
Config(..., shipped_models=True) reads the maps of its data set and memory
length from models/<group> (shipped_model_dir()) instead of FML_MODEL_DIR, which
it then does not need.  Its TF_EVAL_DIR is <FML_EVAL_DIR>/tf_shipped/<dataset>_nm<nm>,
so results of the shipped maps and of retrained maps never mix, and its
lock_path() refuses (training never writes into models/).  Every folder the
pipeline writes stays refused inside the package.

Names
-----
m = mesh, nm = memory length, <tag> = seed_tag(seed):
  data     {train,val,test}_data_FEM<m>_GJ<gj>_<dataset>_nm<nm>_nr5_dt0p02.npz
  report   cablemix120_report_FEM<m>_GJ<gj>.json
  model    FEM<m>_GJ<gj>_VC_<dataset>_nm<nm>_nr5_dt0p02_FNN_hid80-80-80-80_<tag>
           + _best_val.pth | _best_train.pth | _best_train.json | _epoch<N>.pth
           | _complete.json | .lock
  log      training_log_<dataset>_nm<nm>_nr5_dt0p02_<tag>_FNN_<YYYYmmdd_HHMMSS>.txt
  <tag>    scratch for seed 1, scratch_seed<k> for seed k
  ensemble ens_FEM<m>_<gj> for seeds 1-5, else ens_FEM<m>_<gj>_seeds<k1>-<k2>-...
           (ensemble_stem(); evaluation results and closed-loop run folders)
'VC_' and the scratch tags are fixed parts of the names; every published
checkpoint carries them.
"""
import os
from pathlib import Path


# The package root (this file is <root>/FML/config.py).  Nothing the pipeline
# writes may lie below it.
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


# ============================================================================
# The fixed recipe
# ============================================================================
DT = 0.02                    # ms; flow-map step = NPZ sample interval
DT_TAG = "0p02"              # DT as it appears in names
NUM_RECURRENT = 5            # recurrent training steps per burst
# Validation always rolls ten steps farther than the training recurrence; the
# validation loss of this rollout selects best_val.
NUM_VAL_RECURRENT = NUM_RECURRENT + 10
NUM_QOI = 2                  # Icleft on the left / right side of the junction
# The h*j Ctrl channels are stored as 100 * h*j, so that they have the mV
# magnitude of phi (the pipeline does not normalise its inputs).
CTRL_GATE_SCALE = 100.0
HIDDEN_LAYER_SIZES = (80, 80, 80, 80)
MODEL_TYPE = "FNN"
BATCH_SIZE = 4096
LEARNING_RATE = 5e-4         # Adam with its default betas and eps
LR_GAMMA = 0.9999            # ExponentialLR factor per epoch
# Gradient-norm clipping, always applied.  The recurrent loss produces rare
# batches whose gradient is orders of magnitude above the median; with Adam such
# a batch can push a whole hidden layer into dead ReLUs.  The threshold is about
# 3x the median gradient norm, so ordinary batches are untouched.
CLIP_GRAD_NORM = 5e-4
# Data sampling seed.  VC set: master default_rng(42), test-file choice 43,
# validation-file choice 44.  cablemix set: one default_rng(42).
DATA_SEED = 42

MESHES = (1, 10, 16, 31, 37, 46)
GJS = ("strong", "weak")
# The only dataset tags -> number of Ctrl channels.  A tag ending in "_hj"
# appends 100 * h*j (ORd11 INa availability) of the two cells next to the
# junction: Ctrl = [phi_L, phi_R, hj_L, hj_R].
DATASETS = {
    "cablemix120_hj": 4,     # the 120k recipe (cable bursts + 20k pair-clamp VC bursts)
    "cablemix120": 2,        # its voltage-only slice: Ctrl = [phi_L, phi_R]
    "s1s2pair_hj": 4,        # the pair-clamp VC set, an input of cablemix120_hj
}
# The data sets flow maps are trained and tested on (s1s2pair_hj is only an
# input of cablemix120_hj).
TRAIN_DATASETS = ("cablemix120_hj", "cablemix120")
DEFAULT_DATASET = "cablemix120_hj"
DEFAULT_MEMLEN = 50

# Ensembles.  The default members of every key are the seeds 1-5 (the five maps
# of every key in models/, used by the published closed-loop runs);
# seeds_suffix() compares a seed list with this list.
DEFAULT_SEEDS = [1, 2, 3, 4, 5]

# Labels of the figures and tables.
GJ_LABEL = {"strong": "Strong GJ", "weak": "Reduced GJ"}
# Junction geometry of every mesh, (dp, dip) in nm: 100 x
# mesh_parameters.plicate_distance (dp, plicate) and 100 x
# mesh_parameters.int_plicate_distance (dip, interplicate) of
# Dataset_generation/data/meshes/FEMDATA_<m>.mat.  Figures are labelled by
# this geometry, never by the mesh number; the JSON and the summary tables carry
# it as dp_nm / dip_nm.
GEOMETRY_NM = {1: (10.0, 10.0), 10: (10.0, 70.0), 16: (30.0, 30.0), 31: (50.0, 50.0),
               37: (70.0, 10.0), 46: (70.0, 70.0)}

# The shipped models: <package>/models/<group>/<model name>_{best_val.pth,
# best_train.pth, best_train.json, complete.json}, read only.  This is the only
# mapping between the group folders and (dataset, memory length); M = 50, 25
# and 12 steps of 0.02 ms are 1, 0.5 and 0.24 ms of memory.
MODELS_ROOT = PACKAGE_ROOT / "models"
SHIPPED_MODEL_GROUPS = {
    ("cablemix120_hj", 50): "gating_mem1ms",
    ("cablemix120_hj", 25): "gating_mem0p5ms",
    ("cablemix120_hj", 12): "gating_mem0p24ms",
    ("cablemix120", 50): "voltage_only_mem1ms",
    ("cablemix120", 25): "voltage_only_mem0p5ms",
    ("cablemix120", 12): "voltage_only_mem0p24ms",
}

# Training settings (environment variable -> production default).
#   Collapse guard (train.py): if the epoch training loss exceeds
#   COLLAPSE_GUARD_FACTOR x the best training loss for COLLAPSE_GUARD_PATIENCE
#   consecutive epochs, the best_train weights are reloaded, the learning rate
#   is halved and Adam is reset.  A network with dead ReLUs sits at the target
#   variance with zero gradient and cannot recover on its own.
_DEFAULT_NUM_EPOCHS = 60000
_DEFAULT_CHECKPOINT_EPOCH_INTERVAL = 500
_DEFAULT_RESUME_TRAINING = True
_DEFAULT_COLLAPSE_GUARD_FACTOR = 20.0
_DEFAULT_COLLAPSE_GUARD_PATIENCE = 10

# FML_<kind>_DIR -> sub-folder of FML_WORK_DIR.  Config never resolves SIM;
# Numerical_simulation/ reads FML_SIM_DIR itself (see runtime_dir()).
_RUNTIME_SUBDIRS = {"DATA": "data", "MODEL": "model", "LOG": "logs", "EVAL": "eval",
                    "SIM": "numsim"}
# FEM input roots -> sub-folder of FML_WORK_DIR (the same defaults as the
# MATLAB example script Dataset_generation/run_dataset_generation.sh).
_FEM_ROOTS = {"CABLE_ROOT": ("fem", "cable_runs"), "VC_ROOT": ("fem", "vc_cases"),
              "CV_ROOT": ("fem", "cv_reference")}


# ============================================================================
# Helpers
# ============================================================================
def _env(name):
    """Value of an environment variable, or None when it is unset or blank."""
    value = os.environ.get(name, "").strip()
    return value or None


def _env_int(name, default, minimum):
    text = _env(name)
    if text is None:
        return default
    try:
        value = int(text)
    except ValueError:
        raise ValueError(f"{name}={text!r} is not an integer") from None
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _env_float(name, default, minimum):
    text = _env(name)
    if text is None:
        return default
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{name}={text!r} is not a number") from None
    if not minimum <= value < float("inf"):    # also rejects nan
        raise ValueError(f"{name} must be a finite number >= {minimum:g}, got {text!r}")
    return value


def _env_bool(name, default):
    text = _env(name)
    if text is None:
        return default
    if text.lower() in ("1", "true", "yes"):
        return True
    if text.lower() in ("0", "false", "no"):
        return False
    raise ValueError(f"{name} must be true or false, got {text!r}")


def _as_int(value, what, minimum=None):
    """`value` as a plain int; ValueError for bools, strings and non-integers."""
    if isinstance(value, bool):
        raise ValueError(f"{what} must be an integer, got {value!r}")
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be an integer, got {value!r}") from None
    if number != value:
        raise ValueError(f"{what} must be an integer, got {value!r}")
    if minimum is not None and number < minimum:
        raise ValueError(f"{what} must be >= {minimum}, got {number}")
    return number


def _check_key(mesh, gj):
    """Validated (mesh, gj) of one key."""
    mesh = _as_int(mesh, "mesh")
    if mesh not in MESHES:
        raise ValueError(f"mesh must be one of {MESHES}, got {mesh}")
    if gj not in GJS:
        raise ValueError(f"gj must be one of {GJS}, got {gj!r}")
    return mesh, gj


def _check_map(mesh, gj, memlen, dataset):
    """Validated (mesh, gj, memlen, dataset) of one map / data set (Config's checks)."""
    mesh, gj = _check_key(mesh, gj)
    memlen = _as_int(memlen, "memlen", minimum=0)
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {tuple(DATASETS)}, got {dataset!r}")
    return mesh, gj, memlen, dataset


def seed_tag(seed):
    """Name tag of a torch seed: 'scratch' for seed 1, 'scratch_seed<k>' for seed k.

    The tag is always derived from the seed, never chosen separately.
    """
    seed = _as_int(seed, "seed", minimum=1)
    return "scratch" if seed == 1 else f"scratch_seed{seed}"


def _model_stem(mesh, gj, memlen, dataset):
    """Model name without the seed tag (arguments already validated)."""
    return (f"FEM{mesh}_GJ{gj}_VC_{dataset}_nm{memlen}_nr{NUM_RECURRENT}_dt{DT_TAG}_"
            f"{MODEL_TYPE}_hid{'-'.join(map(str, HIDDEN_LAYER_SIZES))}")


def model_name(mesh, gj, memlen=DEFAULT_MEMLEN, dataset=DEFAULT_DATASET, seed=1):
    """Name of one map: the same string as Config(mesh, gj, memlen, dataset, seed).MODEL_NAME.

    No folder is resolved, so no environment is needed.  The arguments are
    validated as Config validates them (ValueError).  Example:
    FEM10_GJstrong_VC_cablemix120_hj_nm50_nr5_dt0p02_FNN_hid80-80-80-80_scratch
    """
    mesh, gj, memlen, dataset = _check_map(mesh, gj, memlen, dataset)
    return f"{_model_stem(mesh, gj, memlen, dataset)}_{seed_tag(seed)}"


def seeds_suffix(seeds):
    """'' for the default members 1-5, else '_seeds' + the seeds joined by '-'.

    E.g. _seeds1 or _seeds1-2-3.  The separator keeps different lists apart:
    [1, 12] and [11, 2] would both read '112' without it.
    """
    return "" if list(seeds) == DEFAULT_SEEDS else "_seeds" + "-".join(str(s) for s in seeds)


def ensemble_stem(mesh, gj, seeds):
    """Stem of the files or folder of one ensemble: ens_FEM<m>_<gj> + seeds_suffix(seeds)."""
    return f"ens_FEM{mesh}_{gj}{seeds_suffix(seeds)}"


def shipped_model_dir(dataset, memlen):
    """Folder of the shipped maps of one data set and memory length: <package>/models/<group>.

    Absolute str; the folder is read only (reading models from the package is
    allowed, writing never is).  ValueError when this data set and memory length
    is not shipped (e.g. memlen 0, another memory length or s1s2pair_hj).
    """
    memlen = _as_int(memlen, "memlen", minimum=0)
    group = SHIPPED_MODEL_GROUPS.get((dataset, memlen))
    if group is None:
        shipped = ", ".join(f"{name}_nm{length}" for name, length in SHIPPED_MODEL_GROUPS)
        raise ValueError(
            f"{dataset}_nm{memlen} maps are not shipped in {MODELS_ROOT.name}/ "
            f"(shipped: {shipped}); read maps trained with this package from "
            f"FML_MODEL_DIR instead")
    return str(MODELS_ROOT / group)


def outside_package(path, what):
    """Absolute spelling of `path`, refused when it lies inside the package.

    Returns os.path.abspath(os.path.expanduser(path)) as a str; symlinks are
    kept, so stored strings keep the user's spelling.  Raises ValueError naming
    `what` when the resolved path (os.path.realpath) is the package root or lies
    below it, so a symlink that points into the package is refused as well.
    """
    if path is None:
        raise ValueError(f"{what} is not set")
    text = os.fspath(path)
    if not text.strip():
        raise ValueError(f"{what} is empty")
    absolute = os.path.abspath(os.path.expanduser(text))
    real = os.path.realpath(absolute)
    root = str(PACKAGE_ROOT)
    if os.path.commonpath([real, root]) == root:
        raise ValueError(
            f"{what}={text!r} resolves to {real}, inside the code package "
            f"{root}.  Choose a folder outside the package: it holds code and "
            f"shipped inputs only, never runtime data.")
    return absolute


def work_dir():
    """Absolute FML_WORK_DIR (refused inside the package), or None when unset."""
    text = _env("FML_WORK_DIR")
    return None if text is None else outside_package(text, "FML_WORK_DIR")


def _derived_dir(var, parts):
    """$var, or $FML_WORK_DIR/<parts> when var is unset; absolute, outside the package."""
    text = _env(var)
    if text is not None:
        return outside_package(text, var)
    default = "$FML_WORK_DIR/" + "/".join(parts)
    base = work_dir()
    if base is None:
        raise ValueError(
            f"{var} is not set and FML_WORK_DIR is not set.  Set FML_WORK_DIR "
            f"to a folder outside the code package ({var} then defaults to "
            f"{default}), or set {var} itself.")
    return outside_package(os.path.join(base, *parts), f"{var} (default {default})")


def runtime_dir(kind):
    """FML_<kind>_DIR for kind DATA | MODEL | LOG | EVAL | SIM.

    Default $FML_WORK_DIR/data | model | logs | eval | numsim.  Absolute, outside
    the package; ValueError naming both variables when neither is set.  Config
    never resolves SIM: Numerical_simulation/ reads FML_SIM_DIR itself
    (fml_tissue.paths.sim_root(), default Numerical_simulation/runs).
    """
    key = str(kind).upper()
    if key not in _RUNTIME_SUBDIRS:
        raise ValueError(f"kind must be one of {tuple(_RUNTIME_SUBDIRS)}, got {kind!r}")
    return _derived_dir(f"FML_{key}_DIR", (_RUNTIME_SUBDIRS[key],))


def cable_root():
    """CABLE_ROOT, the FEM cable runs <root>/N50|N10/FEM<m>/<gj>/<run>.mat.

    Default $FML_WORK_DIR/fem/cable_runs.  Absolute (symlinks kept, so the
    stored cablemix_root / source_dir strings keep the user's spelling) and
    outside the package; ValueError naming both variables when neither is set.
    """
    return _derived_dir("CABLE_ROOT", _FEM_ROOTS["CABLE_ROOT"])


def vc_root():
    """VC_ROOT, the pair-clamp cases <root>/FEM<m>/<gj>/FEM<m>_s1s2_pair_case_<id>.mat.

    Default $FML_WORK_DIR/fem/vc_cases.  Absolute and outside the package;
    ValueError naming both variables when neither is set.
    """
    return _derived_dir("VC_ROOT", _FEM_ROOTS["VC_ROOT"])


def cv_root():
    """CV_ROOT, the CV references <root>/<Strong|Weak>/FEM<m>/cv_BCL<b>.mat.

    The MATLAB step cv_reference (Dataset_generation/run_dataset_generation.sh)
    writes them; the numerical simulations read them.  Default
    $FML_WORK_DIR/fem/cv_reference.  Absolute and outside the package;
    ValueError naming both variables when neither is set.
    """
    return _derived_dir("CV_ROOT", _FEM_ROOTS["CV_ROOT"])


def vc_case_dir(mesh, gj):
    """Folder of the pair-clamp cases of one key: <VC_ROOT>/FEM<m>/<gj>."""
    mesh, gj = _check_key(mesh, gj)
    return os.path.join(vc_root(), f"FEM{mesh}", gj)


def _check_kind(kind):
    """Checkpoint kind: best_val | best_train | epoch<N> (N >= 1)."""
    if kind in ("best_val", "best_train"):
        return kind
    digits = kind[5:] if isinstance(kind, str) and kind.startswith("epoch") else ""
    if digits.isascii() and digits.isdigit() and not digits.startswith("0"):
        return kind
    raise ValueError(f"checkpoint kind must be best_val, best_train or epoch<N>, got {kind!r}")


# ============================================================================
# One map / data set
# ============================================================================
class Config:
    """Recipe, directories and names of one map / data set.

    Config(mesh, gj, memlen=50, dataset="cablemix120_hj", seed=1, shipped_models=False)

    mesh in MESHES, gj in GJS, dataset in DATASETS, memlen >= 0, seed >= 1;
    anything else raises ValueError.  The runtime directories are resolved here
    (see the module docstring), so a missing FML_WORK_DIR or a directory inside
    the package raises ValueError at construction.  Every path is an absolute
    str.  DEVICE is not part of the config: train.py sets config.DEVICE.

    shipped_models=True is the reader mode of the published maps: MODEL_DIR is
    shipped_model_dir(dataset, memlen) inside the package (FML_MODEL_DIR is not
    resolved; ValueError when this data set and memory length is not shipped),
    TF_EVAL_DIR lies below <FML_EVAL_DIR>/tf_shipped and lock_path() raises
    ValueError.  The other folders are resolved and guarded as always.
    """

    # True only in the reader mode of the shipped models.  A class default, so
    # an ordinary Config does not carry it as an instance attribute.
    SHIPPED_MODELS = False

    def __init__(self, mesh, gj, memlen=DEFAULT_MEMLEN, dataset=DEFAULT_DATASET, seed=1,
                 shipped_models=False):
        mesh, gj, memlen, dataset = _check_map(mesh, gj, memlen, dataset)
        seed = _as_int(seed, "seed", minimum=1)
        if not isinstance(shipped_models, bool):
            raise ValueError(f"shipped_models must be True or False, got {shipped_models!r}")

        # Identity
        self.MESH_IDX = mesh
        self.GJ_COUPLING = gj
        self.DATASET = dataset
        self.NUM_MEMORY = memlen
        self.SEED = seed
        self.TORCH_SEED = seed           # torch.manual_seed(TORCH_SEED) in train.py

        # Shapes
        self.dt = DT
        self.DT_TAG = DT_TAG
        self.NUM_QOI = NUM_QOI
        self.NUM_CTRL = DATASETS[dataset]
        self.CTRL_GATES = dataset.endswith("_hj")
        self.CTRL_GATE_SCALE = CTRL_GATE_SCALE
        self.NUM_RECURRENT = NUM_RECURRENT
        self.NUM_VAL_RECURRENT = NUM_VAL_RECURRENT
        self.BURST_LEN = memlen + 1 + NUM_RECURRENT
        self.VAL_BURST_LEN = memlen + 1 + NUM_VAL_RECURRENT
        self.HIDDEN_LAYER_SIZES = HIDDEN_LAYER_SIZES
        self.MODEL_TYPE = MODEL_TYPE

        # Training
        self.BATCH_SIZE = BATCH_SIZE
        self.LEARNING_RATE = LEARNING_RATE
        self.LR_GAMMA = LR_GAMMA
        self.CLIP_GRAD_NORM = CLIP_GRAD_NORM
        self.DATA_SEED = DATA_SEED
        self.NUM_EPOCHS = _env_int("NUM_EPOCHS", _DEFAULT_NUM_EPOCHS, minimum=1)
        self.CHECKPOINT_EPOCH_INTERVAL = _env_int(
            "CHECKPOINT_EPOCH_INTERVAL", _DEFAULT_CHECKPOINT_EPOCH_INTERVAL, minimum=1)
        self.RESUME_TRAINING = _env_bool("RESUME_TRAINING", _DEFAULT_RESUME_TRAINING)
        self.COLLAPSE_GUARD_FACTOR = _env_float(
            "COLLAPSE_GUARD_FACTOR", _DEFAULT_COLLAPSE_GUARD_FACTOR, minimum=0.0)
        self.COLLAPSE_GUARD_PATIENCE = _env_int(
            "COLLAPSE_GUARD_PATIENCE", _DEFAULT_COLLAPSE_GUARD_PATIENCE, minimum=1)

        # Runtime directories: absolute, never inside the package (the shipped
        # models are the one folder inside it, and they are only read)
        work_dir()                       # a set FML_WORK_DIR must lie outside the package
        self.DATA_DIR = runtime_dir("DATA")
        if shipped_models:
            self.SHIPPED_MODELS = True
            self.MODEL_DIR = shipped_model_dir(dataset, memlen)
        else:
            self.MODEL_DIR = runtime_dir("MODEL")
        self.LOG_ROOT = runtime_dir("LOG")
        self.LOG_DIR = os.path.join(self.LOG_ROOT, f"FEM{mesh}", f"GJ{gj}")
        self.EVAL_DIR = runtime_dir("EVAL")

        # Names (see the module docstring)
        self.RUN_TAG = f"FEM{mesh}_GJ{gj}_{dataset}_nm{memlen}_nr{NUM_RECURRENT}_dt{DT_TAG}"
        self.TRAIN_FILE = os.path.join(self.DATA_DIR, f"train_data_{self.RUN_TAG}.npz")
        self.VAL_FILE = os.path.join(self.DATA_DIR, f"val_data_{self.RUN_TAG}.npz")
        self.TEST_FILE = os.path.join(self.DATA_DIR, f"test_data_{self.RUN_TAG}.npz")
        self.REPORT_FILE = os.path.join(self.DATA_DIR, f"cablemix120_report_FEM{mesh}_GJ{gj}.json")
        self.MODEL_STEM = _model_stem(mesh, gj, memlen, dataset)
        self.MODEL_TAG = seed_tag(seed)
        self.MODEL_NAME = f"{self.MODEL_STEM}_{self.MODEL_TAG}"
        # Default output folder of the teacher-forced evaluation of this data set
        # (tf_shipped/ for the shipped models, so the two never mix).
        self.TF_EVAL_DIR = os.path.join(
            self.EVAL_DIR, "tf_shipped" if self.SHIPPED_MODELS else "tf", f"{dataset}_nm{memlen}")

    def __repr__(self):
        return (f"Config(mesh={self.MESH_IDX}, gj={self.GJ_COUPLING!r}, "
                f"memlen={self.NUM_MEMORY}, dataset={self.DATASET!r}, seed={self.SEED}"
                + (", shipped_models=True)" if self.SHIPPED_MODELS else ")"))

    def model_name(self, seed=None):
        """Model name of `seed` (default: this config's seed) for the same data set."""
        if seed is None:
            return self.MODEL_NAME
        return f"{self.MODEL_STEM}_{seed_tag(seed)}"

    def checkpoint_path(self, kind, seed=None):
        """<MODEL_DIR>/<name>_<kind>.pth, kind best_val | best_train | epoch<N>."""
        return os.path.join(self.MODEL_DIR, f"{self.model_name(seed)}_{_check_kind(kind)}.pth")

    def best_train_sidecar_path(self, seed=None):
        """<MODEL_DIR>/<name>_best_train.json (the loss of the best_train file)."""
        return os.path.join(self.MODEL_DIR, f"{self.model_name(seed)}_best_train.json")

    def manifest_path(self, seed=None):
        """<MODEL_DIR>/<name>_complete.json (written once training has finished)."""
        return os.path.join(self.MODEL_DIR, f"{self.model_name(seed)}_complete.json")

    def lock_path(self, seed=None):
        """<MODEL_DIR>/<name>.lock (per-model flock of train.py).

        ValueError for the shipped models: the lock is the first write of
        training, the only writer of a model folder.
        """
        if self.SHIPPED_MODELS:
            raise ValueError("the shipped models are read-only")
        return os.path.join(self.MODEL_DIR, f"{self.model_name(seed)}.lock")

    def training_log_path(self, timestamp):
        """<LOG_DIR>/training_log_<dataset>_nm<nm>_nr5_dt0p02_<tag>_FNN_<timestamp>.txt.

        `timestamp` is datetime.now().strftime('%Y%m%d_%H%M%S') of the run.
        """
        return os.path.join(
            self.LOG_DIR,
            f"training_log_{self.DATASET}_nm{self.NUM_MEMORY}_nr{self.NUM_RECURRENT}_"
            f"dt{DT_TAG}_{self.MODEL_TAG}_{self.MODEL_TYPE}_{timestamp}.txt")
