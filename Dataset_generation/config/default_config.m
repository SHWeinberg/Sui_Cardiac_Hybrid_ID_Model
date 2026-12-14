function cfg = default_config()
%DEFAULT_CONFIG Default topology, model, mesh and time parameters.
%   cfg = DEFAULT_CONFIG() returns the parameter structure of the graph
%   simulation.  The drivers (main_cablemix, run_s1s2_pair_dataset,
%   run_cv_restitution) start from it and set the topology, mesh, coupling,
%   stimulus and time-step fields of their runs.

config_folder = fileparts(mfilename("fullpath"));
project_folder = fileparts(config_folder);

%% Topology
cfg.adjacency_matrix = [ ...
    0, 1, 0; ...
    1, 0, 1; ...
    0, 1, 0];  % Symmetric cell-cell connectivity matrix (every driver sets its own).
cfg.cell_coordinates = [];  % Optional Ncell-by-1, 2, or 3 plotting coordinates.
cfg.cell_port_count = 2;  % Scalar/vector total ports; empty uses max(2, degree).
cfg.junction_mesh = 1;  % Scalar or one mesh index for each junction.

%% FEM mesh files
% The six meshes of the dataset ship in <Dataset_generation>/data/meshes; the
% drivers point cfg.mesh_folder elsewhere when a mesh folder is given.
cfg.mesh_folder = fullfile(project_folder, "data", "meshes");
cfg.mesh_files = "FEMDATA_1.mat";
cfg.scale_gj_loc = 1;  % Scalar or one GJ localization scale per junction.
cfg.scale_chan_loc = 1;  % Scalar or one channel scale per junction.

%% Ionic model and cell geometry
cfg.model = "ORd11";  % ORd11 is the only ionic model shipped with this package.
cfg.L = 100;  % Reference cell length, um.
cfg.r = 11;  % Reference cell radius, um.
cfg.Cm = 1e-8;  % Membrane capacitance density, uF/um^2.

%% Current localization
% Fraction of the total channel density localized to the ID membrane.
cfg.locINa = 0.7;
cfg.locIK1 = 0.2;
cfg.locICa = 0.2;
cfg.locINaK = 0.2;

%% Electrical properties
cfg.rho_myo = 1500;  % Myoplasmic resistivity, kOhm*um.
cfg.rho_ext = 1500;  % Extracellular resistivity, kOhm*um.
cfg.rho_ie = 1;  % Ratio of ID resistivity to cleft resistivity.
cfg.ggap = [];  % Total GJ conductance, mS; empty uses 7.35e-4*D.
cfg.D = 0.1;  % Effective diffusion coefficient, cm^2/s.
cfg.f_cleft = 1;  % Scale of the cleft-cleft conductances.
cfg.f_bulk = 1;  % Scale of the cleft-to-bulk conductances.
cfg.fVol = 1;  % Scale of the cleft volumes.

%% Bulk concentrations and physical constants
% Bulk concentrations in mM; A_b is the anion concentration that balances the cations.
cfg.Na_b = 140;
cfg.K_b = 5.4;
cfg.Ca_b = 1.8;
cfg.A_b = cfg.Na_b + cfg.K_b + 2 * cfg.Ca_b;
cfg.clamp_flag = true(4, 1);  % Na, K, Ca, anion; true holds the cleft concentration at bulk.
cfg.F = 96.5;  % C/mmol.
cfg.R = 8.314;  % J/(mol*K).
cfg.Temp = 310;  % K.

%% Time and stimulus
cfg.BCL = 1000;  % Basic cycle length, ms.
cfg.nbeats = 1;
cfg.T = [];  % Total time, ms; empty uses BCL*nbeats.

% Time stepping: the fixed step of the dataset (DT_FACTOR 5): dt = 0.002 ms,
% 5 explicit cleft sub-steps (dtS = 0.0004 ms) and outputs every 10 steps
% (0.02 ms).  The cable and pair-clamp drivers set these fields themselves
% (the cleft sub-step count from the mesh, see cleft_substep_count.m).
% The time loops also offer an adaptive dual step (adaptive_dt = true): the
% fine step dt within the first `twin` ms after each beat onset
% (mod(t, BCL) < twin) and the coarse step dt2 for the rest of each cycle.
% Only the FEM CV-BCL reference runs use it; twin, dt2 and dtS2 are read only then.
cfg.adaptive_dt = false;  % Fixed step dt everywhere.
cfg.twin = 50;  % Fine-step window after each beat onset, ms (adaptive_dt only).
cfg.dt_factor = 5;  % dt = 0.01/dt_factor.
cfg.dt = 0.01/ cfg.dt_factor;  % Voltage time step, ms (0.002).
cfg.dt2 = cfg.dt;  % Coarse voltage time step, ms (adaptive_dt only).
cfg.dtS = cfg.dt/5;  % Cleft concentration time step, ms (0.0004).
cfg.dtS2 = cfg.dt2/5;  % Coarse cleft concentration time step, ms (adaptive_dt only).
cfg.save_every = 10;  % Store outputs every save_every steps (0.02 ms).
cfg.stim_cell = 1;  % Cell receiving the stimulus.
cfg.stim_dur = [];  % Stimulus duration, ms; empty uses the model default (ORd11: 2 ms).
cfg.stim_amp = [];  % Stimulus amplitude, uA/uF; empty uses the model default (ORd11: 50).

%% Output
cfg.show_progress = false;
cfg.progress_interval = 500;
end
