# Numerical simulation

ORd11 cardiomyocytes coupled in closed loop by the trained flow maps of [`models/`](../models/README.md). Every
connection between two neighbouring cells is an intercalated-disc junction: its flow map predicts the junction's two
cleft currents from the currents the junction committed in its recent past and from the voltages (and, for the gating
maps, the Na⁺ availability `h*j`) of its two cells. One solver integrates a cable (1-D), a sheet (2-D) and a block
(3-D). The package `fml_tissue/` is written in JAX and runs in float64 on the CPU or on an NVIDIA GPU; the 3-D block
also runs on a CUDA engine (PyTorch with NVRTC kernels).

- [Setup](#setup)
- [Examples](#examples): [1-D cable](#1-d-cable), [2-D sheet](#2-d-sheet), [3-D block](#3-d-block)
- [Entry point](#entry-point)
- [Engines](#engines)
- [Coupling schemes](#coupling-schemes)
- [Model](#model)
- [Outputs](#outputs)

## Setup

```bash
python -m pip install -r Numerical_simulation/requirements.txt     # Python 3.11, JAX on the CPU
```

| Optional | Needed for | Install |
|---|---|---|
| JAX with CUDA (Linux or WSL2) | `run2d` and `run3d` on a GPU | `pip install "jax[cuda12]==0.10.2"` |
| PyTorch built for CUDA, an NVIDIA GPU | the GPU engine: `run3d_gpu`, the 2-D and the 3-D examples | `pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128` |
| PyVista | the 3-D renderings (`render3d`, the cut-aways of the 3-D example) | `pip install pyvista` |

The videos are written with the ffmpeg of imageio-ffmpeg (or an ffmpeg on the PATH). Nothing is installed as a
package: the scripts run from their place in the repository and read `FML/config.py` and `models/` next to this
folder.

## Examples

Each example is a bash script with a SETTINGS block at its top. Change a default there, or set it on the command line
(`N_CELLS=100 BCL=300 bash ...`). The scripts run from any folder (the commands below start at the repository root),
on Linux or under Git Bash on Windows. Every setting is checked before anything starts; an invalid value stops the
script with exit status 2, and a blank value counts as unset. A run writes into its example folder, or into
`OUT_DIR`; a folder that holds the outputs of an earlier run needs `OVERWRITE=1`.

### 1-D cable

`1D_example/run.sh` simulates one cable of `N_CELLS` ORd11 cells (100 µm each). Cell 0 is paced with `STIM_AMP`
µA/µF for `STIM_DURATION_MS` every `BCL` ms, `NBEATS` times. Every connection is a junction of one key (`MESH`,
`GJ`), whose current is the per-step mean of the maps of `SEEDS`, and terminal patches close both ends. The numerics
are those of `numsim.py run1d`: h = 0.005 ms, H = 0.02 ms, implicit tolerance 1e-3 mV, fixed orientation, the fast
JAX engine in float64 on one CPU core.

```bash
bash Numerical_simulation/1D_example/run.sh                                          # the defaults below
N_CELLS=100 BCL=300 NBEATS=8 OUT_DIR=/tmp/cable bash Numerical_simulation/1D_example/run.sh
MESH=31 GJ=strong SEEDS=1 CELLS="0 20 40" OUT_DIR=/tmp/cable31 bash Numerical_simulation/1D_example/run.sh
N_CELLS=10 NBEATS=1 OUT_DIR=/tmp/short bash Numerical_simulation/1D_example/run.sh       # a short test
```

| Setting | Default | Meaning |
|---|---|---|
| `N_CELLS` | `50` | cells in the cable, at least 2 |
| `BCL` | `400` | pacing cycle length, ms; at least 50, and `BCL` × `NBEATS` a whole number of ms |
| `NBEATS` | `5` | paced beats |
| `STIM_AMP` | `50` | stimulus at cell 0, µA/µF |
| `STIM_DURATION_MS` | `2` | stimulus duration, ms |
| `MESH` | `1` | mesh of the maps: `1 10 16 31 37 46` = dp/dip 10/10, 10/70, 30/30, 50/50, 70/10, 70/70 nm |
| `GJ` | `weak` | gap-junction coupling: `strong` (735 nS) or `weak` (73.5 nS, Reduced GJ) |
| `INPUTS` | `hj` | `hj`: V + `h*j` (gating maps); `nohj`: V only (mesh 1 only) |
| `MEMORY_MS` | `1` | memory of the maps: `1`, `0.5` or `0.24` ms (0.5 and 0.24: mesh 1 only) |
| `SEEDS` | `1 2 3 4 5` | maps per junction, whose per-step mean is committed; one seed = one map |
| `SCHEME` | `implicit` | coupling scheme: `implicit` or `explicit` |
| `CELLS` | 0, n/5, n/2, 4n/5 | trace cells (0-based, at most 12): plotted, and their currents recorded |
| `SAVE_EVERY_MS` | `0.02` | sampling of `cable1d.npz`, a multiple of 0.02 ms |
| `MODELS` | `shipped` | `shipped`: `models/`; `work`: `$FML_MODEL_DIR` (maps trained in stage 3) |
| `OUT_DIR` | `1D_example/` | output folder |
| `OVERWRITE` | `0` | `1`: replace the outputs of an earlier run in `OUT_DIR` |
| `PYTHON` | `python` | Python interpreter |

**Writes** (into `OUT_DIR`):

- `cable1d.npz`: `time_ms` and `voltage_mv` (every cell after every step, or every `SAVE_EVERY_MS`); for the trace
  cells (`trace_cells`) the ionic current of the lateral membrane `iion_ua`, its 15 components `currents_ua`
  (`current_names`), the cleft currents of the left and right disc (`cleft_left_ua`, `cleft_right_ua`), the current
  into a terminal patch (`patch_ua`) and the sum of the three (`cleft_total_ua`); the stimulus current `stim_ua`;
  activation times, CV and capture of every beat (`activation_ms`, `cv_cm_s`, `captured`, `cv_cells`); every setting,
  the maps with their SHA-256, the solver statistics and the run times. Currents are in µA, outward positive, as in
  C dV/dt = −(I_ion + I_cleft_total + I_stim).
- `voltage_traces.png`, `ionic_current_traces.png`, `cleft_current_traces.png`: one row per trace cell, the whole
  run and the upstroke of beat 1.

**Expected result:** all five beats conduct (capture pattern 11111) at about 18.5 cm/s, in about 3 min on one core
(2.2 min of simulation). The CV follows the rule of the MATLAB reference code: the activation of a cell is its first
upward crossing of 0 mV, linearly interpolated; the CV is taken between cells n/5 and 4n/5 (10 and 40 of 50); a beat
is captured when every cell between them reaches dV/dt ≥ 10 mV/ms and a peak above 0 mV.

### 2-D sheet

`2D_example/` holds the 2-D example of the manuscript (fig:tissue a–c, Supplementary Video 1) and its two controls,
one folder per tissue, each with its own `run.sh`:

| Folder | Tissue | Maps (outside / disk) | Expected rhythm |
|---|---|---|---|
| `Hetg_tissue/` | heterogeneous: wide clefts in the disk, reduced GJ | mesh 1 / mesh 31, weak GJ | CNCCCCCRCR: the disk conducts every second beat at 206 ms (beats 8 and 10 leave 916 and 1,382 of its 2,944 cells unexcited), the sheet around it every beat |
| `Homog_tissue/` | homogeneous: nominal clefts everywhere, reduced GJ | mesh 1 / mesh 1, weak GJ | CNCCCCCCCC: plane waves |
| `Hetg_tissue_StrongGJ/` | the wide-cleft disk with strong GJ | mesh 1 / mesh 31, strong GJ | CNCCCCCCCC: plane waves, the disk bulges the front slightly forward |

Beat classes (`beats.txt`): C every cell excited, N not initiated (beat 2 falls into the long first action
potential), R regional block (≥ 5 % of the region not excited, ≥ 99 % of the other cells excited), B other block;
lower case when cells are excited twice.

| Item | Value |
|---|---|
| Sheet | 100 × 100 cells (1 × 1 cm), 19,800 junctions; sealed edges (no terminal patches: no-flux) |
| Region | a disk of radius 30 cells at the centre (2,944 cells); a junction belongs to it when both of its cells do |
| Maps | `models/gating_mem1ms`, one map per region, seed `SEED` (1: the maps of the manuscript figures); mesh 1 = dp/dip 10/10 nm, mesh 31 = 50/50 nm (mesh 4 of the manuscript) |
| Coupling | through the networks only: each of the four connections of a cell carries half a disc, so both cleft currents of every junction enter the cell equations × 1/2 (`--gap-junction-share 0.5`), and no separate gap-junction current is added |
| Pacing | the left edge, 50 µA/µF for 2 ms; cycle lengths 250 ms × 4, 220 ms × 2, 206 ms × 4 (2,264 ms) |
| Numerics | the GPU engine (`run3d_gpu` with nz = 1), H = h = 0.02 ms; `SCHEME` explicit (one predictor-corrector pass per step, the manuscript) or implicit; `PRECISION` fp32 (the manuscript) |
| Probe cells | P1–P4 on row 50 at x = 13 (before the disk), 35 and 50 (inside it), 87 (behind it) |

```bash
bash Numerical_simulation/2D_example/Hetg_tissue/run.sh                                  # the manuscript settings
OVERWRITE=1 bash Numerical_simulation/2D_example/Homog_tissue/run.sh                     # replace earlier outputs
SCHEME=implicit OUT_DIR=/tmp/sheet bash Numerical_simulation/2D_example/Hetg_tissue/run.sh
SEED=3 PRECISION=fp64 OUT_DIR=/tmp/s3 bash Numerical_simulation/2D_example/Hetg_tissue/run.sh
bash Numerical_simulation/2D_example/compare.sh          # the three tissues side by side (after the three runs)
```

| Setting | Default | Meaning |
|---|---|---|
| `SCHEME` | `explicit` | coupling scheme: `explicit` (predictor-corrector) or `implicit` (macro-endpoint solve) |
| `IMPLICIT_SOLVER` | `picard` | fixed-point solver of the implicit scheme: `picard` or `anderson` |
| `PRECISION` | `fp32` | precision preset of the GPU engine: `fp32`, `mixed`, `mixed-fast` or `fp64` ([Engines](#engines)) |
| `SEED` | `1` | map seed of both regions, `1` … `5` |
| `VIDEO` | `true` | `false`: no `tissue2d.mp4` |
| `OUT_DIR` | the case folder | output folder |
| `OVERWRITE` | `0` | `1`: replace the outputs of an earlier run in `OUT_DIR` |
| `KEEP_FRAMES` | `0` | `1`: keep `frames_v.npy` (the same frames are in `tissue2d.npz`) |
| `PYTHON`, `PYTHON_POST` | `python` | Python of the simulation (PyTorch with CUDA) and of the figures and the video |
| `DEMO_MODELS` | `models/gating_mem1ms` | folder of the cablemix120_hj maps |

**Writes** (into the case folder, or `OUT_DIR`): `fig_sheet.pdf` / `.png` (the panels of the manuscript: voltage
maps 10–125 ms after the stimuli of beats 1 and 8, the probe traces P1–P4 with the stimuli marked by beat number
and cycle length), `tissue2d.mp4` (the voltage map with the probe cells and their traces under a moving time cursor,
1 ms per frame, 30 ms per second; in `Hetg_tissue/` this is Supplementary Video 1), `beats.txt` / `beats.json`,
`tissue2d.npz` (the run in the format of `run2d`: voltage frames every 1 ms in float16, activation times, probe
traces, every setting, the maps), `tissue3d.npz` (the archive of the GPU engine), `region_map.png`,
`activation_map.png`, `activation_map_last_beat.png`, `peak_map.png`, `probe_traces.png`, `snapshots.png` and
`run.log`. `compare.sh` writes `2D_example/comparison_three_tissues.mp4`.

Run time: about 5 min per tissue on an RTX 5080 (2.7 min of simulation, the rest the video).

### 3-D block

`3D_example/` holds the 3-D example of the manuscript (fig:tissue d–f, Supplementary Video 2) and its two controls
(Supplementary fig:controls3d), one folder per tissue, each with its own `run.sh`:

| Folder | Tissue | Maps (outside / ellipsoid) | Expected rhythm |
|---|---|---|---|
| `Hetg_tissue/` | heterogeneous: wide clefts in the ellipsoid, reduced GJ | mesh 1 / mesh 31, weak GJ | CCCCCCCCBC: the ellipsoid is entered later with every shorter cycle; at the third 205-ms beat (beat 9) the wave blocks at its centre (7,180 ellipsoid cells and 5,868 cells behind them not excited), runs round it and enters its distal half from behind; beat 10 conducts |
| `Homog_tissue/` | homogeneous: nominal clefts everywhere, reduced GJ | mesh 1 / mesh 1, weak GJ | CCCCCCCCCC: plane waves |
| `Hetg_tissue_StrongGJ/` | the wide-cleft ellipsoid with strong GJ | mesh 1 / mesh 31, strong GJ | CCCCCCCCCC: plane waves, the ellipsoid excited about 9 ms after every stimulus |

| Item | Value |
|---|---|
| Block | 100 × 100 × 40 cells (1 × 1 × 0.4 cm), 1,182,000 junctions; sealed faces (no terminal patches: no-flux) |
| Region | an ellipsoid with semi-axes 30, 30 and 17 cells at the centre (70,280 cells) |
| Maps | as in the 2-D example |
| Coupling | through the networks only, a share of a disc by direction (`--share-axes 0.5 0.25`): the two x junctions of a cell carry half a disc each, its four y and z junctions a quarter each (two discs per cell, the same per-junction shares at the faces); no separate gap-junction current |
| Pacing | the whole x = 0 face, 50 µA/µF for 2 ms; cycle lengths 350, 300, 270, 250, 230, 210 ms and 205 ms × 4 (10 stimuli, 2,430 ms) |
| Numerics | the GPU engine, H = h = 0.02 ms; `SCHEME` explicit (the manuscript) or implicit; `PRECISION` mixed (float32 networks, float64 cells; the manuscript) |
| Probe cells | P1–P4 of the panels on the axis (y 50, z 20) at x = 10, 22, 50, 90; the video's six probes: (10, 50, 20) before the region; (30, 50, 20), (50, 50, 20) and (70, 50, 20) in its proximal part, centre and distal part; (50, 10, 20) beside it; (50, 50, 38) above it |

The script runs: (0) a preflight, which stops with exit status 2 when no NVIDIA GPU with PyTorch for CUDA is usable;
(1) the simulation; (2) the beat table; (3) the cut-away renders and the panels of the manuscript; (4) the PyVista
stills (1710, 1915, 2120, 2170 and 2325 ms) and the video over beats 7–10 (1610–2430 ms); (5) `frames_v.npy` is
kept, so that `numsim.py render3d` can redo the stills and the video without re-running the simulation. A failed
rendering does not change the exit status.

```bash
bash Numerical_simulation/3D_example/Hetg_tissue/run.sh                                  # the manuscript settings
SCHEME=implicit OUT_DIR=/tmp/block bash Numerical_simulation/3D_example/Hetg_tissue/run.sh
RENDER=false OUT_DIR=/tmp/block bash Numerical_simulation/3D_example/Homog_tissue/run.sh # without PyVista
PYTHON_POST=/path/to/python bash Numerical_simulation/3D_example/Hetg_tissue/run.sh      # PyVista in another Python
bash Numerical_simulation/3D_example/compare.sh          # the three tissues side by side (after the three runs)
bash Numerical_simulation/paper_figures/make.sh          # fig:tissue, fig:controls3d, Supplementary Videos 1 and 2
```

| Setting | Default | Meaning |
|---|---|---|
| `SCHEME` | `explicit` | coupling scheme: `explicit` or `implicit` |
| `IMPLICIT_SOLVER` | `picard` | fixed-point solver of the implicit scheme: `picard` or `anderson` |
| `PRECISION` | `mixed` | precision preset of the GPU engine: `mixed`, `mixed-fast`, `fp32` or `fp64` |
| `SEED` | `1` | map seed of both regions, `1` … `5` |
| `RENDER` | `auto` | PyVista renderings: `auto` (when PyVista can render off-screen), `true` or `false` |
| `OUT_DIR` | the case folder | output folder |
| `OVERWRITE` | `0` | `1`: replace the outputs of an earlier run in `OUT_DIR` |
| `KEEP_FRAMES` | `1` | `1`: keep `frames_v.npy` (float16 voltages every 1 ms, 1.9 GB), so the stills and the video can be re-rendered; `0`: delete it after the renderings |
| `THREADS` | every core, not pinned | CPU cores of the run and the renderings (pinned) |
| `PYTHON`, `PYTHON_POST` | `python` | Python of the simulation (PyTorch with CUDA) and of the analysis and renderings |
| `DEMO_MODELS` | `models/gating_mem1ms` | folder of the cablemix120_hj maps |

**Writes** (into the case folder, or `OUT_DIR`): `fig_block.pdf` / `.png` (the panels of the manuscript: cut-aways,
front upper quarter removed, 10–125 ms after the stimulus of beat 1 and 10–200 ms after that of beat 9, the probe
traces P1–P4), `renders/` (the cut-aways and the scale bar of the panels), `tissue3d_3d_pyvista_probes.mp4` (cut-away,
the −40 mV surface and the six probe traces, 1 ms per frame, 50 ms per second; in `Hetg_tissue/` this is
Supplementary Video 2), `render3d_pyvista_stills.png`, `probe_traces_3d.png`, `beats.txt` / `beats.json`,
`tissue3d.npz` (activation times of every beat, probe traces, per-step voltage range and solver records, every
setting, the maps) and `run.log`. `compare.sh` writes `3D_example/comparison_three_tissues.mp4`;
`paper_figures/make.sh` writes `fig_tissue_2d3d.*`, `fig_controls3d.*` and `Supplementary_Video_1.mp4` /
`Supplementary_Video_2.mp4` into `paper_figures/`.

Run time: about 36 min per tissue on an RTX 5080 (35 min of simulation), renderings included; the simulation uses
about 3.4 GB of GPU memory.

## Entry point

Every simulation command runs through `numsim.py`:

```bash
python Numerical_simulation/numsim.py --list                       # the commands
python Numerical_simulation/numsim.py <command> --help             # the options of a command
python Numerical_simulation/numsim.py [--cpus LIST | --threads N] <command> [options]
```

`--cpus 0-15` (or `5`, `0,2,4-7`) pins the process to these cores, and `--threads N` to the first N cores it may
use, before JAX starts: on Linux through the affinity mask, from which XLA sizes its thread pool, on Windows through
the process affinity mask. The 2-D and 3-D scripts pass `--threads` when `THREADS` is set.

| Command | What it does |
|---|---|
| `cable1d` | one cable run of the 1-D example: `cable1d.npz` and three figures |
| `run1d` | one cable run with `summary.json` and `simulation.npz` |
| `sweep1d` | many cable runs in parallel, one core each, with a report at the end |
| `report1d` | tables and figures of a `sweep1d` run tree: CV-BCL, first block, voltage RMSE, traces |
| `paper1d` | the 1-D figures of the article: traces of the twelve keys, memory and inputs, voltage RMSE |
| `run2d` | a sheet with a circular region |
| `beats` | beat table of a 2-D run |
| `margin` | conduction margin of a 2-D run: local conduction delays of every beat |
| `render2d` | figures and video of a 2-D run |
| `reentry2d` | activation maps of the last paced wave and of a returning wave |
| `run3d` | a block with an ellipsoidal region on the JAX engine |
| `run3d_gpu` | a block on the GPU engine |
| `block3d` | beat, block and re-entry analysis of a 3-D run |
| `render3d` | PyVista renderings of a 3-D run |
| `compare3d` | comparison of 3-D runs |
| `paper_tissue` | the tissue figures and videos of the manuscript: sheet archive, beat table, cut-away renders, the panels of fig:tissue and fig:controls3d, side-by-side videos |
| `runrecord` | the run times and the protocol stored with a run |
| `models` | table of the trained maps with the SHA-256 check of every `best_val` checkpoint |

`sweep1d` also runs the 1-D studies of the article: `--study cv_bcl` (the CV-BCL curves of the twelve keys at 18
BCLs, 216 runs), `--study memory` (inputs and memory of the mesh-1 maps, 24 runs) and `--study paper` (both, 236
runs, about 30 core-hours). They compare with the reference CV table `reference/cv_bcl_reference.csv` and, for the
voltage traces and errors, with the FEM cable runs of Part 1 (`CABLE_ROOT`); without those runs these parts are
skipped.

Exit status of every command: 0 ok; 1 failed; 2 configuration error (printed as `ERROR: ...`); 3 manifest mismatch
(a map does not match its key or its training record); 4 stopped on divergence (the outputs up to that point are
kept).

## Engines

| Engine | Code | Schemes | Precision | Hardware | Used by |
|---|---|---|---|---|---|
| `FastTissueSolver` (default) | `solver_fast.py` | explicit; implicit: linearized, Picard (Anderson in `run3d`) | float64; float32 networks with `--net-precision mixed` | CPU, or NVIDIA GPU with a CUDA build of jaxlib | `cable1d`, `run1d`, `sweep1d`, `run2d`, `run3d` |
| `TissueSolver` (reference) | `solver.py` | explicit; implicit: linearized | float64 | as above | `--engine reference` of `run1d` and `run2d` |
| GPU engine | `engine_torch.py`, `engine_torch_implicit.py`, `ord11_cuda.py` | explicit; implicit: Picard, Anderson; h = H only | presets `fp64`, `mixed`, `mixed-fast`, `fp32` | NVIDIA GPU, PyTorch with CUDA | `run3d_gpu` |

- `FastTissueSolver` solves the equations of `TissueSolver`, restructured for XLA: the junction histories are
  circular buffers, the history part of the first network layer is computed once per step, and the first ORd11
  evaluation of a step is shared by all trials. The two engines agree to rounding.
- The GPU engine keeps every step on the GPU: fused CUDA kernels for ORd11, the voltage update, the network inputs
  and the commit, compiled at run time with NVRTC, and cuBLAS for the networks. It sums the junction currents of each
  cell in a fixed order, so its runs are deterministic. TF32 is off.

  | Preset | Networks | ORd11 rates and currents | States |
  |---|---|---|---|
  | `fp64` (agrees with the JAX engine to rounding) | float64 | float64 | float64 |
  | `mixed` (the 3-D example) | float32 | float64 | float64 |
  | `mixed-fast` (default of `run3d_gpu`) | float32 | float32 | float64 |
  | `fp32` | float32 | float32 | float32 |

- `run3d` integrates the block on the JAX engine in float64, which consumer GPUs compute at a small fraction of
  their float32 rate. For the implicit scheme on the full block, `--net-chunk`, `--donate-carry true` and
  `--net-precision mixed` reduce its memory.

## Coupling schemes

The networks are evaluated, and their output committed, on their trained clock: the macro step H = 0.02 ms. Within a
step the junction histories are frozen and the cells advance with the micro-step h = H / n: 0.005 ms in the 1-D
example, h = H in the 2-D and 3-D examples and on the GPU engine.

**explicit**: one predictor-corrector pass per macro step.

1. Predictor: integrate the step with the committed current held.
2. Evaluate the networks at the predicted state: the endpoint current.
3. Corrector: integrate the step again with the current ramped linearly from the committed current to the endpoint
   current.
4. Trust radius: if the corrector moves any cell voltage by more than `max_corrector_mv` (a solver parameter,
   5 mV) from the predictor, the predictor is kept and the step is reported.
5. Evaluate the networks at the accepted state and commit their output.

**implicit**: the macro-endpoint solve. The endpoint voltages v of a step satisfy R(v) = v − Ψ(q(v)) = 0, where q(v)
is the current the networks predict at v and Ψ integrates the step with the current ramped to q(v). Starting from
the held-current predictor, the solve runs until max |R| < 1e-3 mV, with one of three solvers:

- `linearized` (default of the JAX drivers): linearized steps with the networks' voltage Jacobian, solved by dense LU
  up to 100 cells and by GMRES above, with a backtracking line search and a relaxed fixed-point fallback;
- `picard`: the Jacobian-free fixed-point iteration (`SCHEME=implicit` in the 2-D and 3-D examples);
- `anderson`: Anderson acceleration of the Picard map (`run3d`, `run3d_gpu`).

A step that does not converge is counted and reported, and the run continues. The networks evaluated at the accepted
endpoint give the committed current.

| | explicit | implicit |
|---|---|---|
| Work per step | two integrations, two network evaluations | the predictor, one integration and one network evaluation per trial, and the commit |
| Default of | `run2d`, `run3d`, `run3d_gpu`; the 2-D and 3-D examples (as the manuscript) | `cable1d`, `run1d`, `sweep1d`; the 1-D example |

## Model

**Cells.** ORd11, the cell model of Part 1; each cell is 100 µm long with a radius of 11 µm. The share of each current
located at the intercalated disc comes from the MATLAB model (INa 0.7; IK1, ICaL and INaK 0.2; Ito, IKr and IKs by
membrane area); it is part of the cleft currents, and the lateral membrane carries the rest. Gates advance by
Rush-Larsen steps and the voltage by forward Euler with the micro-step h, from the rest state of `Initial_ORd11.m`.

**Junctions.** Each junction keeps the last M + 1 current pairs it committed and M + 2 samples of every input
channel: both voltages and, for the gating maps, `100 h*j` of both cells. Voltage-only maps get zero weights on the
`h*j` channels, so every map takes the same input. In a cable, cell k is always the network's left cell; in sheets
and blocks the cell that activates first takes the left slot, and a junction's history is swapped when its
orientation flips. A sheet or block has two regions with one map each; a junction uses the map of the inner region
when both of its cells lie in it.

**Ensembles.** In the 1-D runs a junction can be driven by several maps of its key (`SEEDS`). All members get the
same input, the shared history of committed currents and the current controls, and their mean is committed and
appended to the shared history (the ensemble rollout of Churchill et al., J. Comput. Phys. 474, 111842, 2023).
Members are taken in ascending seed order. The 2-D and 3-D runs use one map per region (`--seed`, default 1). Before
a run every map is checked against its training record `<model>_complete.json` (mesh, GJ coupling, inputs, memory,
SHA-256); a mismatch stops the run with exit status 3.

**Terminal patches.** Every outer face of the tissue is closed by an active terminal-disc patch. Its area is the
summed partition surface of the mesh (`Dataset_generation/data/meshes/FEMDATA_<m>.mat`):

| Mesh | 1 | 10 | 16 | 31 | 37 | 46 |
|---|---|---|---|---|---|---|
| Patch area (µm²) | 30.68 | 33.55 | 33.18 | 35.50 | 34.94 | 37.96 |

A cable uses the area of its maps' mesh, a sheet or block that of the outside maps' mesh unless
`--boundary-area-um2` sets it; the 2-D and 3-D examples set 33.18 µm².

**Ports and disc share.** The networks were trained on a junction of two cells whose discs face each other. A cable
cell has two such connections, a sheet cell four and a block cell six. Each connection carries the share s = 2 /
ports of a disc, so an interior cell owns the channels of two discs, as in a cable, and each terminal patch carries
the disc share of the channels divided by the number of ports.

| Tissue | Ports per cell | Disc share per connection | Gap junction per connection in the examples |
|---|---|---|---|
| cable | 2 | 1 | whole |
| sheet | 4 | 1/2 | 1/2 |
| block | 6 | 1/3 | 1/3 |

In the 2-D and 3-D examples the gap junction is scaled with the disc share, so the cells are coupled only through the
networks. Two options of the drivers add terms that the examples leave out: `--gap-junction-share 1` keeps the whole
gap junction of every connection and adds the missing share of its current to the scaled network output, and
`--dv-envelope-mv` sets a plateau envelope: where `100 h*j` is below 0.5 in both cells of a junction, the networks see
at most this voltage difference and the rest drives an ohmic gap-junction current. No driver uses either term by
default: without `--gap-junction-share` the gap junction gets the disc share, so every driver couples the cells
through the networks only.

## Outputs

- An example writes into its own folder unless `OUT_DIR` is set. A command started without an output folder writes
  to `$FML_SIM_DIR/<command>/<run name>`, with `FML_SIM_DIR` defaulting to `Numerical_simulation/runs/`.
- Results are NumPy archives (`.npz`, `.npy`), PNG figures and MP4 videos (H.264). The 2-D and 3-D commands write no
  text files: the progress, the beat tables and the analysis reports go to the console. `run1d` and `sweep1d` also
  write `summary.json` and a run log.
- Figures name the junction geometry and the GJ class (for example "dp/dip 10/10 nm, Reduced GJ"), not the mesh
  number.
- `numsim.py runrecord <run folder>` prints the run times stored with a run: compilation, simulation, time per macro
  step.
