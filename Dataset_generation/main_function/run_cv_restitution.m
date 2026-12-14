function final_path = run_cv_restitution(run)
%RUN_CV_RESTITUTION One BCL of a paced N-cell cable: the conduction velocity of every beat.
%
%   final_path = RUN_CV_RESTITUTION(run)
%
% Computes the CV reference of the CV-BCL (restitution) curves.  A chain of
% n_cells cells joined by n_cells - 1 identical FEM junctions is paced on cell 1
% (ORd11 defaults: amplitude 50 uA/uF for 2 ms) at bcl for nbeats beats.  The run
% keeps the conduction velocity of every beat, computed from activation times
% tracked at every accepted time step (not from saved samples), and the first
% and last saved phi samples as a stability check.
%
% Time stepping: the dual step of the time loop (adaptive_dt true)
%   dt  = 0.01/dt_factor ms  within the first twin = 50 ms after each beat onset
%   dt2 = 0.1/dt_factor ms   for the rest of each cycle
% i.e. 0.002 and 0.02 ms for dt_factor 5.  The cleft concentration sub-step
% count is derived separately for each of the two steps (cleft_substep_count),
% so the coarse step stays stable.  adaptive_dt false uses dt over the whole
% cycle, the fixed step of the cable runs of the dataset (main_cablemix).
%
% CV of beat b (cells c1 = cv_cells(1), c2 = cv_cells(2), 1-based):
%   captured(b)    every cell c1..c2 reaches dV/dt >= dvdt_min and a peak
%                  voltage above 0 mV during beat b
%   cv_thr_all(b)  dx / (t_c2 - t_c1), t = first upward crossing of 0 mV,
%                  linearly interpolated within the step; NaN unless captured(b)
%   cv_all(b)      the same with the time of the largest dV/dt
%   cv_thr, cv     the values of the last beat; conduction_failure = ~captured(end)
% dx = (c2 - c1) x the cell length (100 um), in cm; CV in cm/s.  The published
% CV-BCL curves use cv_thr (the beat-5 CV, 0 mV crossing).
%
% Fields of `run` (generate_cablemix_dataset.m, step cv_reference, fills them
% from tasks/cv_reference.txt):
%   mesh_idx     FEM mesh index (FEMDATA_<mesh_idx>.mat)                 required
%   gj           'strong' (D = 1.0) | 'weak' (D = 0.1)                   required
%   bcl          pacing cycle length, ms                                 required
%   cv_root      output root                                             required
%   n_cells      cable length                                            default 50
%   nbeats       number of beats (T = bcl x nbeats)                      default 5
%   dt_factor    dt = 0.01/dt_factor, dt2 = 0.1/dt_factor ms             default 5
%   adaptive_dt  true: dual step as above; false: dt everywhere          default true
%   cv_cells     [c1 c2], 1-based                                        default [] = [floor(n_cells/5) + 1,
%                                                                        floor(4*n_cells/5) + 1], i.e. 11 and 41
%                                                                        for 50 cells, 3 and 9 for 10 cells
%   dvdt_min     capture threshold, mV/ms                                default 10
%   save_every   store phi every N accepted steps                        default 1000000 (first and last
%                                                                        samples only)
%   save_traces  also save t_save and phi                                default false
%   mesh_dir     folder of FEMDATA_<mesh_idx>.mat                        default '' (default_config's
%                                                                        data/meshes folder)
%   tmp_dir      local scratch folder                                    default '' (TMPDIR, else tempdir)
% The defaults are the settings of the published CV references.
%
% Output: <cv_root>/<Strong|Weak>/FEM<mesh_idx>/cv_BCL<bcl>.mat (-v7.3) with
%   cv, cv_all, cv_thr, cv_thr_all (1 x nbeats), captured (1 x nbeats logical),
%   conduction_failure, thr_time, act_time, act_dvdt, act_vmax (n_cells x
%   nbeats; act_* = time, dV/dt and peak voltage of the largest dV/dt of each
%   beat), meta (struct: settings, wall_s, phi_finite, phi_range) and, with
%   save_traces, t_save (Nt x 1) and phi (n_cells x Nt).
% An existing output file is skipped.  The file is saved under a unique name
% (tempname) in the scratch folder, copied next to the target as
% cv_BCL<bcl>.mat.<token>.part and renamed (atomic on one file system), so
% concurrent runs never collide and a killed run leaves no truncated
% cv_BCL<bcl>.mat behind.
%
% Cost on one core (50 cells, 5 beats): 1.7 h (BCL 200) to 4.7 h (BCL 1000)
% per run.
%
% See also GENERATE_CABLEMIX_DATASET, MAIN_CABLEMIX, RUN_GRAPH_SIMULATION.

script_folder  = fileparts(mfilename("fullpath"));
project_folder = fileparts(script_folder);
addpath(fullfile(project_folder, "main_function"));
addpath(fullfile(project_folder, "config"));
addpath(fullfile(project_folder, "topology"));
addpath(fullfile(project_folder, "models"));
addpath(fullfile(project_folder, "matrix"));
addpath(fullfile(project_folder, "simulation"));

%% Task settings
for name = ["mesh_idx", "gj", "bcl", "cv_root"]
    if ~isfield(run, name) || isempty(run.(name))
        error("run_cv_restitution: run.%s is required.", name);
    end
end
mesh_idx    = double(run.mesh_idx);
GJ_coupling = string(run.gj);
BCL         = double(run.bcl);
n_cells     = double(run_value(run, "n_cells", 50));
nbeats      = double(run_value(run, "nbeats", 5));
dt_factor   = double(run_value(run, "dt_factor", 5));
adaptive_dt = double(run_value(run, "adaptive_dt", true)) ~= 0;
save_every  = double(run_value(run, "save_every", 1000000));
save_traces = double(run_value(run, "save_traces", false)) ~= 0;
dvdt_min    = double(run_value(run, "dvdt_min", 10));
cv_cells    = double(run_value(run, "cv_cells", []));
if isempty(cv_cells)
    cv_cells = [floor(n_cells / 5) + 1, floor(4 * n_cells / 5) + 1];
end
if ~isscalar(mesh_idx) || ~isscalar(BCL) || ~isscalar(n_cells) || ~isscalar(nbeats) || ~isscalar(dt_factor)
    error("run_cv_restitution: mesh_idx, bcl, n_cells, nbeats and dt_factor must be scalars.");
end
if ~(isfinite(BCL) && BCL > 0) || ~(isfinite(dt_factor) && dt_factor > 0)
    error("run_cv_restitution: bcl and dt_factor must be positive (got bcl=%g, dt_factor=%g).", BCL, dt_factor);
end
if ~(n_cells >= 2 && n_cells == round(n_cells)) || ~(nbeats >= 1 && nbeats == round(nbeats))
    error("run_cv_restitution: n_cells must be an integer >= 2 and nbeats an integer >= 1.");
end
if numel(cv_cells) ~= 2
    error("run_cv_restitution: cv_cells must be [first last] (got %d values).", numel(cv_cells));
end
cv_i1 = cv_cells(1);
cv_i2 = cv_cells(2);
if cv_i2 > n_cells || cv_i1 < 1 || cv_i1 >= cv_i2 || any(cv_cells ~= round(cv_cells))
    error("run_cv_restitution: need integer cv_cells with 1 <= cv_cells(1) < cv_cells(2) <= n_cells.");
end
switch lower(char(GJ_coupling))
    case "strong", D = 1.0; GJ_dir = "Strong";
    case "weak",   D = 0.1; GJ_dir = "Weak";
    otherwise, error("run_cv_restitution: run.gj must be 'strong' or 'weak' (got '%s').", GJ_coupling);
end

%% Output path: an existing file is skipped
cv_root = string(run.cv_root);
out_dir = fullfile(cv_root, GJ_dir, sprintf("FEM%d", mesh_idx));
final_path = fullfile(out_dir, sprintf("cv_BCL%g.mat", BCL));
if exist(final_path, "file")
    fprintf("[%s] SKIP %s | already exists\n", ts(), final_path);
    return;
end

fprintf("[%s] mesh=FEM%d  GJ=%s  Ncell=%d  BCL=%g  nbeats=%d  dt_factor=%g\n", ...
    ts(), mesh_idx, GJ_coupling, n_cells, BCL, nbeats, dt_factor);

%% Config - same cable as main_cablemix, dual time stepping, activation tracking on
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
cfg.stim_amp  = [];   % ORd11 default (50 uA/uF)
cfg.stim_dur  = [];   % ORd11 default (2 ms)
cfg.nbeats    = nbeats;
cfg.BCL       = BCL;
cfg.T         = BCL * nbeats;
cfg.clamp_flag = false(4, 1);
cfg.record_gstate  = false;
cfg.record_S_cleft = false;
cfg.track_activation = true;
cfg.show_progress  = false;
cfg.D = D;

% adaptive_dt false: fixed step over the whole cycle, the time stepping of main_cablemix.m
cfg.adaptive_dt = adaptive_dt;
cfg.dt_factor = dt_factor;
cfg.dt  = 0.01 / dt_factor;
if cfg.adaptive_dt
    cfg.dt2 = 0.1 / dt_factor;
else
    cfg.dt2 = cfg.dt;
end
[nsplit_fine,   info_fine]   = cleft_substep_count(cfg, cfg.dt);
[nsplit_coarse, info_coarse] = cleft_substep_count(cfg, cfg.dt2); %#ok<ASGLU>
cfg.dtS  = cfg.dt  / nsplit_fine;
cfg.dtS2 = cfg.dt2 / nsplit_coarse;
cfg.save_every = save_every;
fprintf("[%s] dt=%.5f/%.5f ms (twin=%g ms), dtS=%.6f/%.6f ms (Nsplit %d/%d, dtS_max %.5f), save_every=%d\n", ...
    ts(), cfg.dt, cfg.dt2, cfg.twin, cfg.dtS, cfg.dtS2, nsplit_fine, nsplit_coarse, ...
    info_fine.dtS_max_ms, save_every);

%% Local scratch file of the save-then-rename
if ~exist(out_dir, "dir")
    [ok, msg] = mkdir(out_dir);
    if ~ok, error("Cannot create folder %s\n%s", out_dir, msg); end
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
% Unique local name: concurrent runs (another BCL, mesh or GJ) may share the scratch folder.
local_path = string(tempname(char(local_dir))) + ".mat";
[~, token] = fileparts(local_path);
part_path  = final_path + "." + token + ".part";   % not *.mat: skipped by readers that glob *.mat

try
    %% Run
    tic; result = run_graph_simulation(cfg); elapsed = toc;

    %% Conduction velocity per beat from the full-resolution activation times
    act_time = result.act_time;   % Ncell-by-nbeats
    act_dvdt = result.act_dvdt;
    act_vmax = result.act_vmax;
    dx_cm = (cv_i2 - cv_i1) * cfg.L * 1e-4;           % cell pitch cfg.L is in um
    cv_all = nan(1, nbeats);
    captured = false(1, nbeats);
    for b = 1:nbeats
        ok_span = all(act_dvdt(cv_i1:cv_i2, b) >= dvdt_min) && all(act_vmax(cv_i1:cv_i2, b) > 0);
        captured(b) = ok_span;
        dt_prop = act_time(cv_i2, b) - act_time(cv_i1, b);
        if ok_span && isfinite(dt_prop) && dt_prop > 0
            cv_all(b) = dx_cm / (dt_prop * 1e-3);      % cm/s
        end
    end
    cv = cv_all(end);
    % threshold-crossing CV (0 mV upward crossing, linear interpolation), same span and capture rule
    thr_time = result.thr_time;
    cv_thr_all = nan(1, nbeats);
    for b = 1:nbeats
        dtt = thr_time(cv_i2, b) - thr_time(cv_i1, b);
        if captured(b) && all(isfinite(thr_time(cv_i1:cv_i2, b))) && dtt > 0
            cv_thr_all(b) = dx_cm / (dtt * 1e-3);
        end
    end
    cv_thr = cv_thr_all(end);
    conduction_failure = ~captured(end);
    if conduction_failure
        failure_tag = " (CONDUCTION FAILURE on the last beat)";
    else
        failure_tag = "";
    end
    fprintf("[%s] BCL=%g: CV per beat = [%s] cm/s | captured = [%s] | last-beat CV = %.2f%s\n", ...
        ts(), BCL, strjoin(compose("%.2f", cv_all), " "), strjoin(string(double(captured)), ""), ...
        cv, failure_tag);
    fprintf("[%s] BCL=%g: 0 mV crossing CV per beat = [%s] cm/s | last-beat CV = %.4f\n", ...
        ts(), BCL, strjoin(compose("%.4f", cv_thr_all), " "), cv_thr);

    %% Save - CV, activation times and the stability check (phi/t only with save_traces)
    t_save   = result.time(:);          % already only every save_every steps
    phi      = result.phi_axial;        % Ncell-by-Nt
    meta = struct("BCL", BCL, "nbeats", nbeats, "n_cells", n_cells, "mesh_idx", mesh_idx, ...
                  "GJ", char(GJ_coupling), "D", cfg.D, "dt_factor", dt_factor, ...
                  "dt", cfg.dt, "dt2", cfg.dt2, "dtS", cfg.dtS, "dtS2", cfg.dtS2, ...
                  "adaptive_dt", double(cfg.adaptive_dt), ...
                  "twin", cfg.twin, "save_every", save_every, "cv_cells", [cv_i1 cv_i2], ...
                  "dx_cm", dx_cm, "dvdt_min", dvdt_min, "wall_s", elapsed);
    meta.phi_finite = all(isfinite(phi(:)));
    meta.phi_range  = [min(phi(:)) max(phi(:))];
    if save_traces
        save(local_path, "cv", "cv_all", "cv_thr", "cv_thr_all", "thr_time", "captured", "conduction_failure", ...
             "act_time", "act_dvdt", "act_vmax", "t_save", "phi", "meta", "-v7.3");
    else
        save(local_path, "cv", "cv_all", "cv_thr", "cv_thr_all", "thr_time", "captured", "conduction_failure", ...
             "act_time", "act_dvdt", "act_vmax", "meta", "-v7.3");
    end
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
fprintf("[%s] SAVED %s  (%.1f s, traces=%d, phi finite=%d)\n", ts(), final_path, elapsed, save_traces, meta.phi_finite);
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
