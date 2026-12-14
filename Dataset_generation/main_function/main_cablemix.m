function final_path = main_cablemix(run)
%MAIN_CABLEMIX One free-running N-cell cable run of the cablemix dataset.
%
%   final_path = MAIN_CABLEMIX(run)
%
% A chain of n_cells cells joined by n_cells - 1 identical FEM junctions is
% stimulated on cell 1 (ORd11 defaults: amplitude 50 uA/uF for 2 ms).  Fixed
% voltage step dt = 0.01/dt_factor ms (0.002 ms), mesh-derived cleft
% sub-stepping (cleft_substep_count), outputs every dt_save_ms (0.02 ms).  Pacing:
%
%   * periodic pacing    bcl x nbeats (stim_times empty)
%   * explicit onsets    stim_times, e.g. [0 400 800 1050] ms for an S1-S2
%                        protocol; the stimulus fires at every listed onset
%                        for the model's stim_dur (fun_ORd11: p.stim_times).
%
% Fields of `run` (generate_cablemix_dataset.m fills them from
% tasks/cable_runs.txt):
%   mesh_idx     FEM mesh index (FEMDATA_<mesh_idx>.mat)            required
%   gj           'strong' (D = 1.0) | 'weak' (D = 0.1)              required
%   n_cells      cable length                                       required
%   run_name     output stem, e.g. BCL400_nb4 or S1S2_ci250         required
%   cable_root   output root                                        required
%   bcl          periodic pacing cycle length, ms                   default 400
%   nbeats       number of periodic beats                           default 1
%   stim_times   explicit onsets, ms (overrides bcl pacing)         default [] (periodic)
%   t_total      simulated time, ms                                 default bcl*nbeats,
%                                                                   or last onset + 400
%   dt_factor    dt = 0.01/dt_factor ms                             default 5 (0.002 ms)
%   dt_save_ms   save interval, ms                                  default 0.02 (= the FML dt)
%   mesh_dir     folder of FEMDATA_<mesh_idx>.mat                   default '' (default_config's
%                                                                   data/meshes folder)
%   tmp_dir      local scratch folder                               default '' (TMPDIR, else tempdir)
%
% Output: <cable_root>/N<n_cells>/FEM<mesh_idx>/<gj>/<run_name>.mat (-v7.3) with
%   t_save (Nt x 1), phi (Ncell x Nt), Icleft (Nt x 2 x Njunction),
%   Iion (Ncell x Nt, column 1 NaN), stim_times (1 x Nstim, ms; the periodic
%   onsets for periodic pacing), meta (struct).
% An existing output file is skipped.  The file is saved under a unique name
% (tempname) in the scratch folder, copied next to the target as
% <run_name>.mat.<token>.part and renamed (atomic on one file system), so
% concurrent runs never collide and a killed run leaves no truncated
% <run_name>.mat behind.
%
% See also GENERATE_CABLEMIX_DATASET, RUN_GRAPH_SIMULATION, CLEFT_SUBSTEP_COUNT.

script_folder  = fileparts(mfilename("fullpath"));
project_folder = fileparts(script_folder);
addpath(fullfile(project_folder, "main_function"));
addpath(fullfile(project_folder, "config"));
addpath(fullfile(project_folder, "topology"));
addpath(fullfile(project_folder, "models"));
addpath(fullfile(project_folder, "matrix"));
addpath(fullfile(project_folder, "simulation"));

%% Task settings
for name = ["mesh_idx", "gj", "n_cells", "run_name", "cable_root"]
    if ~isfield(run, name) || isempty(run.(name))
        error("main_cablemix: run.%s is required.", name);
    end
end
mesh_idx    = double(run.mesh_idx);
GJ_coupling = string(run.gj);
n_cells  = double(run.n_cells);
run_name = string(run.run_name);
if strlength(run_name) == 0
    error("RUN_NAME is required (output stem).");
end
BCL     = double(run_value(run, "bcl", 400));
nbeats  = double(run_value(run, "nbeats", 1));
stim_times = run_value(run, "stim_times", []);
if ~isempty(stim_times)
    stim_times = reshape(double(stim_times), 1, []);
    if any(isnan(stim_times)) || any(diff(stim_times) <= 0)
        error("STIM_TIMES=[%s] must be a strictly increasing numeric list.", strjoin(string(stim_times), ","));
    end
end
if isempty(stim_times)
    T_default = BCL * nbeats;
else
    T_default = stim_times(end) + 400;
end
T_total = double(run_value(run, "t_total", T_default));

fprintf("[%s] mesh=FEM%d GJ=%s Ncell=%d run=%s T=%g ms", ...
    ts(), mesh_idx, GJ_coupling, n_cells, run_name, T_total);
if isempty(stim_times)
    fprintf(" | periodic BCL=%g x %d\n", BCL, nbeats);
else
    fprintf(" | onsets = [%s] ms\n", strjoin(string(stim_times), " "));
end

%% Base config
cfg = default_config();
mesh_dir = string(run_value(run, "mesh_dir", ""));
if strlength(mesh_dir) > 0
    cfg.mesh_folder = mesh_dir;
end
cfg.mesh_files = sprintf("FEMDATA_%d.mat", mesh_idx);
cfg.adjacency_matrix = diag(ones(n_cells - 1, 1), 1) + diag(ones(n_cells - 1, 1), -1);
cfg.cell_coordinates  = (1:n_cells)';
cfg.cell_port_count   = 2;
cfg.junction_mesh     = 1;

cfg.model     = "ORd11";
cfg.stim_cell = 1;
cfg.stim_amp  = [];   % ORd11 default (50)
cfg.stim_dur  = [];   % ORd11 default (2 ms)
cfg.nbeats    = nbeats;
cfg.BCL       = BCL;
cfg.T         = T_total;
if ~isempty(stim_times)
    cfg.stim_times = stim_times;
end

cfg.clamp_flag     = false(4, 1);
cfg.record_gstate  = false;
cfg.record_S_cleft = false;

switch lower(char(GJ_coupling))
    case "strong", cfg.D = 1.0;
    case "weak",   cfg.D = 0.1;
    otherwise, error("GJ_COUPLING must be 'strong' or 'weak' (got '%s').", GJ_coupling);
end

%% Time stepping - fixed dt, mesh-derived cleft sub-stepping
cfg.adaptive_dt = false;
dt_factor = double(run_value(run, "dt_factor", 5));
cfg.dt  = 0.01 / dt_factor;
cfg.dt2 = cfg.dt;
[nsplit_cleft, cleft_stability] = cleft_substep_count(cfg, cfg.dt);
cfg.dtS  = cfg.dt / nsplit_cleft;
cfg.dtS2 = cfg.dtS;
fprintf("[%s] dt=%.4f ms (DT_FACTOR=%g) | cleft sub-stepping: dtS_max=%.5f ms, Nsplit=%d -> dtS=%.5f ms\n", ...
    ts(), cfg.dt, dt_factor, cleft_stability.dtS_max_ms, nsplit_cleft, cfg.dtS);

save_every_target_ms = double(run_value(run, "dt_save_ms", 0.02));
cfg.save_every = round(save_every_target_ms / cfg.dt);
if abs(cfg.save_every * cfg.dt - save_every_target_ms) > 1e-9
    error("dt=%.6g does not divide the save interval %.6g ms exactly.", cfg.dt, save_every_target_ms);
end
cfg.show_progress     = false;
cfg.progress_interval = 50;

%% Output path
cable_root = string(run.cable_root);
target_folder = fullfile(cable_root, sprintf("N%d", n_cells), sprintf("FEM%d", mesh_idx), lower(char(GJ_coupling)));
if ~exist(target_folder, "dir")
    [ok, msg] = mkdir(target_folder);
    if ~ok, error("Cannot create folder %s\n%s", target_folder, msg); end
end
file_name  = sprintf("%s.mat", run_name);
final_path = fullfile(target_folder, file_name);
if exist(final_path, "file")
    fprintf("[%s] SKIP %s | already exists\n", ts(), final_path);
    return;
end
local_dir = string(run_value(run, "tmp_dir", ""));
if strlength(local_dir) > 0
    if ~exist(local_dir, "dir")
        [ok, msg] = mkdir(local_dir);
        if ~ok, error("Cannot create the scratch folder %s\n%s", local_dir, msg); end
    end
else
    local_dir = string(getenv("TMPDIR"));
    if strlength(local_dir) == 0 || ~exist(local_dir, "dir"), local_dir = string(tempdir); end
end
% Unique local name: concurrent runs (the same RUN_NAME at another N_CELLS,
% mesh or GJ) may share the scratch folder.
local_path = string(tempname(char(local_dir))) + ".mat";
[~, token] = fileparts(local_path);
part_path  = final_path + "." + token + ".part";   % not *.mat: skipped by readers that glob *.mat

%% Run
try
    tic
    result = run_graph_simulation(cfg);
    elapsed = toc;
    fprintf("[%s] %s DONE in %.1f s | Nt=%d\n", ts(), run_name, elapsed, numel(result.time));

    t_save = result.time(:);                       % Nt-by-1
    phi    = result.phi_axial;                     % Ncell-by-Nt
    Icleft = permute(result.Icleft, [3, 1, 2]);     % Nt-by-2-by-Njunction
    Iion   = result.Iion_axial;                    % Ncell-by-Nt (column 1 NaN at t = 0)
    if isempty(stim_times)
        stim_times = (0:nbeats - 1) * BCL;
    end
    meta = struct("mesh_idx", mesh_idx, "gj_coupling", char(GJ_coupling), ...
        "n_cells", n_cells, "run_name", char(run_name), "BCL", BCL, "nbeats", nbeats, ...
        "T_total", T_total, "dt", cfg.dt, "dt_factor", dt_factor, "dtS", cfg.dtS, "dt_save", cfg.save_every * cfg.dt, ...
        "stim_amp", result.cfg.stim_amp, "stim_dur", result.cfg.stim_dur, ...
        "elapsed_s", elapsed, "phi_finite", all(isfinite(phi(:))));

    save(local_path, "t_save", "phi", "Icleft", "Iion", "stim_times", "meta", "-v7.3");
    [ok, msg] = copyfile(local_path, part_path, "f");
    if ~ok, error("Copy failed: %s -> %s\n%s", local_path, part_path, msg); end
    [ok, msg] = movefile(part_path, final_path, "f");   % rename on the same file system
    if ~ok, error("Rename failed: %s -> %s\n%s", part_path, final_path, msg); end
    if exist(local_path, "file"), delete(local_path); end
catch ME
    if exist(local_path, "file"), delete(local_path); end
    if exist(part_path, "file"), delete(part_path); end
    rethrow(ME);
end
fprintf("[%s] SAVED %s (phi finite: %d)\n", ts(), final_path, meta.phi_finite);
end

%% helpers
function value = run_value(run, name, default_val)
% run.(name) when present and not empty, else the default.
if isfield(run, name) && ~isempty(run.(name))
    value = run.(name);
else
    value = default_val;
end
end

function s = ts()
s = char(datetime("now", "Format", "HH:mm:ss"));
end
