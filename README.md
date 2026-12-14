# Flow-map learning surrogates of the cardiac intercalated-disc cleft

This repository connects a nanoscale model of the cardiac intercalated disc (ID) to tissue simulations. A
finite-element (FEM) model of the ID cleft between two ORd11 cardiomyocytes generates the training data. Small
feed-forward networks learn the flow map of the junction's two cleft currents: from a memory window of past currents
and of the two cells' membrane potentials and Na⁺ availability `h*j`, a map predicts both currents one 0.02-ms step
ahead. The learned maps couple ORd11 cells in closed loop into cables, sheets and blocks.

## Repository layout

```text
.
├── Dataset_generation/            Part 1 (MATLAB): FEM data of the ID junction
│   ├── run_dataset_generation.sh  stage 1
│   ├── data/meshes/               FEM meshes of the six ID geometries
│   └── data/templates/            archived action-potential templates
├── FML/                           Part 2 (Python): flow-map learning
│   ├── 01_data_generation/        stage 2: burst data sets
│   ├── 02_training/               stage 3: training
│   ├── 03_evaluation/             stage 4: teacher-forced evaluation
│   ├── config.py                  recipe, file names and folders
│   └── model.py                   the flow-map network
├── models/                        110 trained flow maps
├── Numerical_simulation/          Part 3 (Python, JAX): closed-loop tissue simulations
│   ├── numsim.py                  entry point of every simulation command
│   ├── fml_tissue/                cells, junctions, geometries, solvers, analysis, figures
│   ├── 1D_example/                cable
│   ├── 2D_example/                sheet: Homog_tissue, Hetg_tissue, Hetg_tissue_StrongGJ (manuscript fig:tissue a-c)
│   ├── 3D_example/                block: the same three tissues (fig:tissue d-f, Supplementary fig:controls3d)
│   ├── paper_figures/             the tissue figures and Supplementary Videos 1-2 of the manuscript, from the examples
│   └── reference/                 reference conduction velocities of the cable studies
└── docs/images/                   figures of this page
```

## Requirements

- **MATLAB** (R2024a) for Part 1.
- **Python 3.11** with the pinned packages of [`FML/requirements.txt`](FML/requirements.txt) (Part 2) and
  [`Numerical_simulation/requirements.txt`](Numerical_simulation/requirements.txt) (Part 3). Packages listed in both
  files have the same pins, so one environment serves both parts.
- **JAX** runs the simulations on the CPU, and with a CUDA build of jaxlib (Linux or WSL2) on an NVIDIA GPU.
- **PyTorch with CUDA and an NVIDIA GPU** for training (stage 3) and for the GPU engine of the 3-D block, which
  compiles its CUDA kernels at run time with NVRTC.
- **PyVista** (optional) for the 3-D renderings.
- **bash**: the scripts are written for Linux; the simulation scripts also run under Git Bash on Windows.

```bash
python -m pip install -r FML/requirements.txt -r Numerical_simulation/requirements.txt
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128   # PyTorch built for CUDA 12.8
python -m pip install "jax[cuda12]==0.10.2"                                             # optional: JAX on an NVIDIA GPU
python -m pip install pyvista                                                           # optional: 3-D renderings
```

Nothing is installed as a package: every script runs from its place in the repository.

## Quick start: the three examples

The examples need only `Numerical_simulation/`, `models/` and `FML/config.py`. Run them from the repository root;
each writes its data, its figures and (2-D, 3-D) a video into its own folder. The 2-D and 3-D examples are those of
the manuscript, with the same settings; each has three folders, one per tissue: `Hetg_tissue` (wide-cleft region,
reduced gap junctions: the example of the manuscript), `Homog_tissue` (no region) and `Hetg_tissue_StrongGJ` (the
same region with strong gap junctions), the two controls. `SCHEME`, `PRECISION` and `SEED` at the top of every
`run.sh` select the numerical method and the maps; the defaults are those of the manuscript (explicit scheme, seed 1).

```bash
bash Numerical_simulation/1D_example/run.sh                          # 1-D cable, CPU
bash Numerical_simulation/2D_example/Hetg_tissue/run.sh              # 2-D sheet, NVIDIA GPU with PyTorch
bash Numerical_simulation/3D_example/Hetg_tissue/run.sh              # 3-D block, NVIDIA GPU with PyTorch
bash Numerical_simulation/paper_figures/make.sh                      # the manuscript figures (after all six runs)
```

| Example | Simulates | Scheme | Hardware | Run time |
|---|---|---|---|---|
| [1-D cable](Numerical_simulation/README.md#1-d-cable) | 50 cells joined by the maps of mesh 1 (dp/dip 10/10 nm), Reduced GJ, each junction the per-step mean of seeds 1-5; BCL 400 ms × 5 | implicit | CPU, one core | about 3 min |
| [2-D sheet](Numerical_simulation/README.md#2-d-sheet) | 100 × 100 cells with sealed edges, a central disk (radius 30 cells) of mesh-31 maps (50/50 nm) in mesh-1 tissue, Reduced GJ, one map per region (seed 1); 10 stimuli, cycle length stepped down from 250 to 206 ms; plus the two controls | explicit, GPU engine, `fp32` | NVIDIA GPU with PyTorch | about 5 min per tissue |
| [3-D block](Numerical_simulation/README.md#3-d-block) | 100 × 100 × 40 cells with sealed faces, a central ellipsoid (semi-axes 30, 30, 17 cells) of mesh-31 maps in mesh-1 tissue, Reduced GJ, one map per region (seed 1); 10 stimuli, cycle length stepped down from 350 to 205 ms; plus the two controls | explicit, GPU engine, `mixed` | NVIDIA GPU with PyTorch, PyVista | about 36 min per tissue |

Run times measured on an AMD Ryzen 9 9950X with an NVIDIA GeForce RTX 5080. In the 2-D and 3-D examples the cells
are coupled only through the networks.

**1-D cable.** All five beats conduct, at about 18.5 cm/s. The figure is `voltage_traces.png`: four cells over the
whole run and during the upstroke of beat 1.

![Voltage traces of four cells of the 1-D cable](docs/images/example_1d_cable.png)

**2-D sheet** (`Hetg_tissue`, fig:tissue a-c of the manuscript). Rhythm CNCCCCCRCR (C: every cell excited; N: not
initiated, the stimulus falls into the long first action potential; R: regional block). The shorter cycles delay the
entry of the wave into the disk, and at 206 ms the disk conducts every second beat: beats 8 and 10 leave 916 and
1,382 of its 2,944 cells unexcited, while the surrounding tissue conducts every beat. Both controls (`Homog_tissue`,
`Hetg_tissue_StrongGJ`) conduct every beat. The figure is `fig_sheet.png`: the voltage after the stimuli of beats 1
and 8, and the probe traces.

![Voltage maps of the 2-D sheet](docs/images/example_2d_sheet.png)

**3-D block** (`Hetg_tissue`, fig:tissue d-f). Rhythm CCCCCCCCBC (B: some cells never excited). The wave enters the
ellipsoid later with every shorter cycle; at the third 205-ms beat (beat 9) it blocks at the centre of the ellipsoid,
runs round it and enters its distal half from behind, while the surrounding block conducts the beat as a plane wave;
beat 10 conducts again. Both controls conduct every beat as plane waves. The figure is `fig_block.png`: cut-away views
(front upper quarter removed) after the stimuli of beats 1 and 9, and the probe traces.

![Cut-away views of the 3-D block](docs/images/example_3d_block.png)

## Pipeline

Parts 1 and 2 generate the data and train the maps; Part 3 runs them. Every stage script skips finished work, so a
rerun resumes, and lists its settings in its header, with examples for local runs and for Slurm.

### Part 1: FEM data (MATLAB)

The study covers twelve keys: six ID meshes times two gap-junction (GJ) couplings, `strong` (735 nS) and `weak`
(73.5 nS, Reduced GJ). The meshes are labelled by dp/dip, the intermembrane distances of the plicate (dp) and
interplicate (dip) regions of the cleft:

| Mesh | 1 | 10 | 16 | 31 | 37 | 46 |
|---|---|---|---|---|---|---|
| dp/dip (nm) | 10/10 | 10/70 | 30/30 | 50/50 | 70/10 | 70/70 |

`Dataset_generation/run_dataset_generation.sh` runs the FEM model of the selected keys, one MATLAB process per key.
Per key it writes 62 cable runs of 50 and 10 cells (`STEP=cable`), the action-potential templates of the pair clamp
(`STEP=template`) and 300 pair-clamp voltage-clamp (VC) cases (`STEP=vc`). `STEP=cv_reference` adds the 18 paced
50-cell runs that give the reference conduction velocity (CV) of the CV-BCL curves. The six meshes are in
`Dataset_generation/data/meshes/`; the archived AP templates of FEM1 strong, FEM1 weak and FEM46 strong are in
`Dataset_generation/data/templates/`. The cable runs, templates and VC cases of one key take about 274 core-hours.

```bash
export FML_WORK_DIR=/path/to/work                                             # outside the repository
CHECK_ONLY=1 bash Dataset_generation/run_dataset_generation.sh                 # check the inputs, print the plan
MESHES=10 GJS=strong bash Dataset_generation/run_dataset_generation.sh         # cable runs, templates, VC cases
MESHES=10 GJS=strong STEP=cv_reference bash Dataset_generation/run_dataset_generation.sh
```

### Part 2: data sets, training and evaluation (Python)

| Stage | Script | What it does |
|---|---|---|
| 2 | `FML/01_data_generation/run_data_generation.sh` | burst data sets: 120,000 training bursts per key (100,000 from the cable runs, 20,000 from the VC cases); validation and test sets from held-out cable runs |
| 3 | `FML/02_training/run_training.sh` | one flow map per seed, all on one GPU; seeds 1-5 form the ensemble of a key |
| 4 | `FML/03_evaluation/run_evaluation.sh` | teacher-forced test of the ensemble and of every seed on the held-out runs |

Each map is a feed-forward network with four hidden layers of 80 ReLU units, in float64. The main maps have a memory
of 50 steps (1 ms): they read the last 51 current pairs and 52 samples of both potentials and of `100 h*j` of both
cells, and predict the next current pair. Training runs 60,000 epochs on 5-step rollouts and keeps the weights with
the lowest 15-step validation loss (`best_val`).

```bash
MESHES=10 GJS=strong bash FML/01_data_generation/run_data_generation.sh
MESHES=10 GJS=strong bash FML/02_training/run_training.sh                      # NVIDIA GPU, seeds 1-5
MESHES=10 GJS=strong bash FML/03_evaluation/run_evaluation.sh
MODELS=shipped MESHES=10 GJS=strong bash FML/03_evaluation/run_evaluation.sh   # the trained maps of models/
```

Parts 1 and 2 write below one work folder and refuse folders inside the repository. Every location can also be set
on its own:

| Variable | Default | Content |
|---|---|---|
| `FML_WORK_DIR` | required | base folder of everything Parts 1 and 2 write |
| `CABLE_ROOT` | `$FML_WORK_DIR/fem/cable_runs` | FEM cable runs (stage 1) |
| `VC_ROOT` | `$FML_WORK_DIR/fem/vc_cases` | VC cases and AP templates (stage 1) |
| `CV_ROOT` | `$FML_WORK_DIR/fem/cv_reference` | reference CV runs (stage 1) |
| `FML_DATA_DIR` | `$FML_WORK_DIR/data` | burst data sets and their QA reports (stage 2) |
| `FML_MODEL_DIR` | `$FML_WORK_DIR/model` | trained maps (stage 3) |
| `FML_LOG_DIR` | `$FML_WORK_DIR/logs` | training logs (stage 3) |
| `FML_EVAL_DIR` | `$FML_WORK_DIR/eval` | teacher-forced results (stage 4) |
| `FML_SIM_DIR` | `Numerical_simulation/runs` | simulation runs started without an output folder (Part 3) |

### Part 3: simulations (Python, JAX)

`Numerical_simulation/` couples ORd11 cells with the trained maps of `models/` and needs nothing from Parts 1 and 2.
With `MODELS=work`, the 1-D example runs maps trained in stage 3 (`$FML_MODEL_DIR`) instead.
[Numerical_simulation/README.md](Numerical_simulation/README.md) describes the examples and their settings, the
entry point `numsim.py`, the engines, the model and the outputs.

## Coupling schemes

The networks run on their trained clock, the macro step H = 0.02 ms. Within a macro step the cells advance with the
micro-step h = H / n: 0.005 ms in the 1-D example, h = H in the 2-D and 3-D examples.

- **explicit**: one predictor-corrector pass per macro step. The predictor integrates the step with the committed
  current held; the networks are evaluated at the predicted state; the corrector integrates the step again with the
  current ramped linearly to that endpoint current. If the corrector moves any voltage by more than 5 mV (solver
  parameter `max_corrector_mv`), the predictor is kept. The networks evaluated at the accepted state give the
  committed current. Two integrations and two network evaluations per step.
- **implicit**: the macro-endpoint solve of the coupled problem R(v) = v − Ψ(q(v)) = 0, where q(v) is the current the
  networks predict at the endpoint voltages v and Ψ integrates the step with it, to a tolerance of 1e-3 mV. It uses
  linearized steps with the networks' voltage Jacobian (dense LU up to 100 cells, GMRES above) with a line search
  and a relaxed fixed-point fallback, or the Jacobian-free Picard or Anderson iteration; the GPU engine uses Picard
  or Anderson.

The 1-D example uses the implicit scheme, the 2-D and 3-D examples the explicit scheme of the manuscript. `SCHEME`
in every example and `--scheme` in the simulation commands select the scheme.

## Trained models

[`models/`](models/README.md) holds 110 trained maps, five per key (seeds 1-5) in every folder:

| Folder | Inputs | Memory | Keys |
|---|---|---|---|
| `gating_mem1ms` | V + `h*j` | 1 ms | all 12 |
| `gating_mem0p5ms`, `gating_mem0p24ms` | V + `h*j` | 0.5 ms, 0.24 ms | mesh 1, strong and weak |
| `voltage_only_mem1ms`, `voltage_only_mem0p5ms`, `voltage_only_mem0p24ms` | V | 1 ms, 0.5 ms, 0.24 ms | mesh 1, strong and weak |

[models/README.md](models/README.md) describes the file names, the training records and how the simulations select
the maps.

## Citation

If you use this code, please cite the accompanying paper:

> Sui R, Liu X, Moise N, Xiu D, Weinberg SH. [A hybrid biophysical-neural network model links nanoscale cardiac junctions to tissue conduction](https://pmc.ncbi.nlm.nih.gov/articles/PMC13803349/). bioRxiv [Preprint]. 2026 Nov 17. doi: [10.64898/2026.11.16.766810](https://doi.org/10.64898/2026.11.16.766810).
