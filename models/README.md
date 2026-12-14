# Trained flow maps

The 110 trained flow maps of the study, five per key (seeds 1-5) in every folder: 440 files, 68 MB. The simulations
and the evaluation read them in place; training never writes into this folder.

## Groups

One folder per data set and memory length M, in steps of 0.02 ms:

| Folder | Data set | M | Inputs | Keys | Maps |
|---|---|---|---|---|---|
| `gating_mem1ms` | `cablemix120_hj` | 50 (1 ms) | V + `h*j` | all 12 | 60 |
| `gating_mem0p5ms` | `cablemix120_hj` | 25 (0.5 ms) | V + `h*j` | mesh 1, strong and weak | 10 |
| `gating_mem0p24ms` | `cablemix120_hj` | 12 (0.24 ms) | V + `h*j` | mesh 1, strong and weak | 10 |
| `voltage_only_mem1ms` | `cablemix120` | 50 (1 ms) | V | mesh 1, strong and weak | 10 |
| `voltage_only_mem0p5ms` | `cablemix120` | 25 (0.5 ms) | V | mesh 1, strong and weak | 10 |
| `voltage_only_mem0p24ms` | `cablemix120` | 12 (0.24 ms) | V | mesh 1, strong and weak | 10 |

- **Keys.** A key is one ID mesh (1, 10, 16, 31, 37 or 46) with one gap-junction coupling, `strong` (735 nS) or
  `weak` (73.5 nS, Reduced GJ).
- **Data sets.** `cablemix120_hj` holds 120,000 training bursts per key: 100,000 from the FEM cable runs and 20,000
  from the pair-clamp voltage-clamp cases. `cablemix120` holds the same bursts without the two `h*j` channels, and
  the sets with M = 25 and 12 hold the same bursts without the oldest history samples.
- **Inputs.** A map with memory M reads the last M + 1 pairs of cleft currents (µA) and M + 2 samples of each control
  channel, the last one at the target time: `phi_L`, `phi_R` (mV) and, for the gating maps, `100 h*j_L`,
  `100 h*j_R`. It predicts the next current pair. Its first layer takes 2(M + 1) + C(M + 2) values:

  | M | V + `h*j` (C = 4) | V only (C = 2) |
  |---|---|---|
  | 50 | 310 | 206 |
  | 25 | 160 | 106 |
  | 12 | 82 | 54 |

- **Network.** Four hidden layers of 80 ReLU units and a linear output layer (`FML/model.py`), trained in float64 for
  60,000 epochs.

## File names

```text
FEM<m>_GJ<gj>_VC_<dataset>_nm<M>_nr5_dt0p02_FNN_hid80-80-80-80_<tag>
```

| Part | Meaning |
|---|---|
| `FEM<m>` | ID mesh: 1, 10, 16, 31, 37 or 46 |
| `GJ<gj>` | gap-junction coupling: `strong` or `weak` |
| `<dataset>` | `cablemix120_hj` or `cablemix120` |
| `nm<M>` | memory length in steps of 0.02 ms: 50, 25 or 12 |
| `nr5` | 5 recurrent steps in the training loss |
| `dt0p02` | flow-map step of 0.02 ms |
| `FNN_hid80-80-80-80` | feed-forward network with four hidden layers of 80 units |
| `<tag>` | `scratch` for seed 1, `scratch_seed<k>` for seed k |

`VC` and the `scratch` prefix of the tag are fixed parts of every name. Seed 3 of mesh 16 with strong GJ in
`gating_mem1ms`, for example, is `FEM16_GJstrong_VC_cablemix120_hj_nm50_nr5_dt0p02_FNN_hid80-80-80-80_scratch_seed3`.
`FML/config.py` builds every name: `model_name(mesh, gj, M, dataset, seed)` gives the name of a map and
`shipped_model_dir(dataset, M)` its folder here. From the repository root:

```bash
python -B -c "import sys; sys.path.insert(0, 'FML'); import config; \
print(config.shipped_model_dir('cablemix120_hj', 50)); \
print(config.model_name(16, 'strong', 50, 'cablemix120_hj', 3))"
```

## Files of one map

| File | Content |
|---|---|
| `<model>_best_val.pth` | the weights of the epoch with the lowest validation loss; the evaluation and the simulations use this file |
| `<model>_best_train.pth` | the weights of the epoch with the lowest training loss |
| `<model>_best_train.json` | epoch and loss of `_best_train.pth` |
| `<model>_complete.json` | the training record: epochs completed, best losses, mesh, GJ coupling, memory, recurrent steps, flow-map step, and the file name and SHA-256 of both checkpoints |

The checkpoints are float64 PyTorch state dicts of the network in `FML/model.py`; the simulations read them without
PyTorch:

```python
import torch
state = torch.load("models/gating_mem1ms/<model>_best_val.pth", map_location="cpu", weights_only=True)
```

`log_file` in a record names the training log, which is not included; in the records of the FEM10, FEM16, FEM31 and
FEM37 maps of `gating_mem1ms` it carries `cablemix50_hj`, the data-set tag under which these maps were trained on the
same data. A checkpoint must keep its bytes: a re-saved file has another SHA-256, and the simulations refuse it.

## How the simulations select maps

| Run | Selection |
|---|---|
| 1-D example | `MESH` and `GJ` give the key, `INPUTS` (`hj`, `nohj`) and `MEMORY_MS` (1, 0.5, 0.24) the folder, `SEEDS` the maps; every junction commits the per-step mean of these maps |
| `run1d`, `sweep1d` | the same with `--mesh`, `--gj`, `--dataset`, `--memlen` and `--seeds` |
| 2-D and 3-D examples | the seed-1 `best_val` maps of mesh 1 (outside) and mesh 31 (inside), weak GJ, from `DEMO_MODELS` (default `models/gating_mem1ms`) |
| `run2d`, `run3d`, `run3d_gpu` | `--outside MESH GJ` and `--inside MESH GJ` give the keys, `--dataset` and `--memlen` the folder, `--seed K` the map of each region; `--outside-checkpoint` and `--inside-checkpoint` take files instead |

- `MODELS=work` (`--models work`) reads maps of the same names from `$FML_MODEL_DIR`, the maps trained in stage 3,
  instead of this folder; `--checkpoint-kind best_train` uses the other checkpoint.
- Before a run every checkpoint is checked against its `_complete.json`: mesh, GJ coupling, inputs, memory and
  SHA-256. A mismatch stops the run with exit status 3.
- The members of an ensemble are taken in ascending seed order.

## Evaluation with these maps

Stage 4 evaluates the maps of this folder with `MODELS=shipped`:

```bash
export FML_WORK_DIR=/path/to/work
# gating_mem1ms, all 12 keys
MODELS=shipped bash FML/03_evaluation/run_evaluation.sh
# gating_mem0p24ms
MODELS=shipped MESHES=1 MEMLEN=12 bash FML/03_evaluation/run_evaluation.sh
# voltage_only_mem0p5ms
MODELS=shipped MESHES=1 DATASET=cablemix120 MEMLEN=25 bash FML/03_evaluation/run_evaluation.sh
```

The test sets come from `$FML_DATA_DIR` (stage 2, with `VARIANTS=1` for the shorter memories and the voltage-only
sets), and the results go to `$FML_EVAL_DIR/tf_shipped/<dataset>_nm<M>/`. For FEM16 strong and FEM31 strong the
teacher-forced numbers of the article were computed with another set of five maps, so `MODELS=shipped` gives
different numbers for these two keys.

## Checking the files

`python Numerical_simulation/numsim.py models` lists every map with the SHA-256 check of its `best_val` checkpoint.
All 220 checkpoints against their records:

```bash
python -B - <<'EOF'
import hashlib, json, pathlib
checked = bad = 0
for record in sorted(pathlib.Path("models").glob("*/*_complete.json")):
    for ckpt in json.loads(record.read_text())["checkpoints"].values():
        data = (record.parent / ckpt["path"]).read_bytes()
        checked += 1
        bad += hashlib.sha256(data).hexdigest() != ckpt["sha256"]
print(f"{checked} checkpoints, {bad} with a different SHA-256")
EOF
```
