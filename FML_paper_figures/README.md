# Paper figures: data and plotting code

The figures of

> A hybrid biophysical-neural network model links nanoscale cardiac junctions to tissue conduction.

One folder per figure. Each folder holds the plotting script (`make_figure.py`) and **one data file** with only the
values that figure draws. The finished figures (`Figure<n>.png`, 600 dpi) are in this folder.

Not included: Supplementary Figures S4-S6 (restitution with scaled ionic currents) and S7 (20 x 20 sheet against
the FEM model).

| Figure | Folder | Data file | Content |
|---|---|---|---|
| 1 | `Figure1_schematic/` | (two source images) | From the intercalated disk to the FML surrogate (drawn by code) |
| 2 | `Figure2_network_configuration/` | `Figure2_data.csv` (32 RMSE values) | Memory and source of the network against the cable RMSE |
| 3 | `Figure3_cable_mesh1/` | `Figure3_data.npz` (26 MB) | Closed-loop 50-cell cable, mesh 1 |
| 4 | `Figure4_cv_restitution/` | `Figure4_data.csv` (BCL and CV) | CV restitution: A six junction geometries, B I_Na scaled to 40-160 % |
| 5 | `Figure5_heterogeneous_cable_cv/` | `Figure5_data.csv` (cell and local CV) | Local CV along the cable with heterogeneous ID geometry |
| 6 | `Figure6_tissue_2d3d/` | `Figure6_data.npz` (0.9 MB) | Conduction block in the 2D sheet and the 3D block |
| 7 | `Figure7_data_generation/` | `Figure7_data.npz` (1.2 MB) | Overview of the data generation |
| S1 | `FigureS1_memory/` | `FigureS1_data.npz` (11 MB) | Effect of the memory on the closed-loop cable |
| S2 | `FigureS2_source/` | `FigureS2_data.npz` (4.8 MB) | Effect of the source on the closed-loop cable |
| S3 | `FigureS3_heterogeneous_cable_traces/` | `FigureS3_data.npz` (4.4 MB) | Traces of the heterogeneous cable |
| S8 | `FigureS8_controls_3d/` | `FigureS8_data.npz` (1.1 MB) | Control simulations of the 3D block |

## Draw the figures

Python environment of the code package (`Numerical_simulation/requirements.txt`: numpy, scipy, h5py, matplotlib,
jax, pillow). The scripts use `Numerical_simulation/fml_tissue` of this package for the figure style and, for
Figures 6 and S8, for the drawing functions.

```bash
python Figure3_cable_mesh1/make_figure.py     # one figure -> Figure3.png in this folder
bash make_all_figures.sh                      # every figure that has a make_figure.py
```

`FML_FIGURE_OUT=<folder>` writes the figures elsewhere; `FML_PAPER=<code package>` is needed only when this folder is
used outside the package. Each figure takes a few seconds to about a minute.

Fonts: Figures 2-5 and S1-S3 use Nimbus Sans, and Figures 1, 6 and S8 use Liberation Sans, when matplotlib finds
them; otherwise DejaVu Sans or Arial is used, and the text of the figure is set in that font (the curves and numbers
are the same).

## Where the data files come from

Every data file is a cut of a full simulation output, made by the `extract_data.py` of its folder; that script lists
the arrays of the file and how each was computed. The full outputs are not part of the repository:

- Figures 2, 3, 5, S1-S3: the 10-beat runs of the 50-cell cable (FEM reference and FML surrogate; potential of all
  50 cells and cleft currents of all 49 junctions every 0.02 ms, 5 GB). `FML_FIGURE_SOURCE=<that folder> python
  <figure folder>/extract_data.py` rebuilds the data file. Potentials and currents are stored in single precision;
  the RMSE values and capture patterns in the files were computed from the full double-precision runs over all
  cells and junctions.
- Figure 4: the CV of the fifth beat (panel A) or last beat (panel B) of the CV-restitution runs.
- Figures 6 and S8: the examples `Numerical_simulation/2D_example` and `3D_example` (`run.sh` of each case
  recomputes them; `Numerical_simulation/paper_figures/make.sh` draws the same figures, with PDF / SVG / TIFF
  versions and the two Supplementary Videos, from the full outputs).
- Figure 7: panels a and d are read from `Dataset_generation/tasks/cable_runs.txt` and
  `FML/01_data_generation/cablemix120_plan.json`; panels b and c from the data file (`export_vc_examples.m` and
  one FEM cable run, see `extract_data.py`).

## Common setup of the cable figures

- 50-cell cable of ORd11 cells, cell length 100 µm, paced at cell 1; strong (735 nS) or reduced (73.5 nS, "weak" in
  the files) gap-junctional (GJ) coupling.
- FEM reference: the FEM intercalated-disk model (dt 0.002 ms, saved every 0.02 ms). FML surrogate: ORd11 cells
  joined by the flow maps, 5-seed per-step ensemble, implicit linearized solve (h 0.005 ms), saved every 0.02 ms.
- Meshes in the files (dp/dip in nm): 1 (10/10), 10 (10/70), 16 (30/30), 31 (50/50), 37 (70/10), 46 (70/70); in the
  paper, meshes 1-6 in this order.
- Units: time ms, potential mV, cleft current µA (side 0 pre-junctional, 1 post-junctional), CV cm/s.
