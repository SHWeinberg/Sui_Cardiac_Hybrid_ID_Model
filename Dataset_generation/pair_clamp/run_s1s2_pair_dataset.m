function s = run_s1s2_pair_dataset(opts)
%RUN_S1S2_PAIR_DATASET Pair-clamp VC cases of one key (mesh, GJ).
%
%   s = RUN_S1S2_PAIR_DATASET(opts)
%
% AP-shaped S1 / premature-S2 voltage clamp on both cells of a two-cell
% junction ("pair clamp").  Cell 1 follows build_s1s2_protocol; cell 2 is,
% with probability 0.7, the same protocol shifted by delta ~ U(-20, 20) ms
% relative to cell 1 (the later cell is delayed, so both commands start at
% rest) with a smooth plateau offset U(-8, 8) mV and a +-10 % APD/peak
% stretch, otherwise an independent protocol (seed + 1e6); see
% build_s1s2_pair_commands.m.  The cases cover both signs of V_L - V_R in
% every phase, in particular the late plateau (h*j ~ 0, |phi| <= 12 mV) where
% long cables have V_L < V_R by several mV.
%
% Fields of opts (generate_cablemix_dataset.m fills them):
%   mesh_idx      FEM mesh index                                     required
%   gj            'strong' (D = 1.0) | 'weak' (D = 0.1)              required
%   base_seed     protocol seed base; case k uses seed base_seed + k required
%                 (tasks/vc_keys.txt)
%   template_mat  AP template recording (FEMDATA_<m>mat_<G>GJ_BCL_400.mat,
%                 400 ms; load_ap_templates)                         required
%   vc_root       output root                                        required
%   case_ids      case ids                                           default 1:300
%   mesh_dir      folder of FEMDATA_<mesh_idx>.mat                   default '' (default_config's
%                                                                    data/meshes folder)
%   tmp_dir       local scratch folder                               default '' (TMPDIR, else tempdir)
%   dt_fem        solver step, ms                                    default 0.002 (DT_FACTOR 5)
%   dt_save       output step, ms                                    default 0.02 (the flow-map dt)
%   t_traj        trajectory length, ms                              default 400
%
% Saved per case (-v7), <vc_root>/FEM<m>/<gj>/FEM<m>_s1s2_pair_case_<id:06d>.mat:
%   t (1 x Nt, dt_save grid), phi_axial (2 x Nt), Icleft (2 x 1 x Nt)   <- read by generate_vc_data.py
%   event_times (union of both cells' events, ms)                        <- event-weighted bursts
%   event_times_1/2, event_types_1/2, event_phases_1/2, hj_at_events_1/2, hj_at_cross_1/2,
%   (per-cell event fields share one [0, T] mask; h*j from ord11_hj of the applied command)
%   rest_offset_1/2, rest_level (1 x 2, mV), pair_lag_ms (1 x 2, delay applied to each cell's
%   protocol), pair_mode, pair_independent, pair_delta_ms, pair_offset_mv,
%   pair_apd_stretch, pair_peak_stretch, protocol_seed, protocol_seed2, clamped_cells,
%   clamp_err (1 x 2, mV), command_max_step (1 x 2, mV per solver step), dt_fem_used, dtS, elapsed_s
%
% Each case is saved under a unique name (tempname) in the scratch folder,
% copied next to the target as <name>.mat.<token>.part and renamed (atomic on
% one file system), so concurrent tasks never collide.  An existing case file
% is skipped only if it loads with the expected shapes, otherwise it is redone.
% A case that fails (e.g. validate_result rejects a command steeper than
% 5000 mV/ms; deterministic for a given seed) is logged and listed in
% s.rejected; the other cases continue.
%
% s: struct with the case ids that were written, skipped and rejected.

for name = ["mesh_idx", "gj", "base_seed", "template_mat", "vc_root"]
    if ~isfield(opts, name) || isempty(opts.(name))
        error("run_s1s2_pair_dataset: opts.%s is required.", name);
    end
end
GJ_coupling = lower(strtrim(char(opts.gj)));
fem_num   = double(opts.mesh_idx);
base_seed = double(opts.base_seed);
if isfield(opts, "case_ids")                % an empty list selects no case
    case_ids = reshape(double(opts.case_ids), 1, []);
else
    case_ids = 1:300;
end
dt_fem    = double(opt_value(opts, "dt_fem", 0.002));
dt_save   = double(opt_value(opts, "dt_save", 0.02));
T         = double(opt_value(opts, "t_traj", 400));
if any(case_ids < 1 | case_ids ~= round(case_ids))
    error("case_ids must be positive integers.");
end
if ~(dt_fem > 0 && dt_save > 0 && T > 0)
    error("dt_fem, dt_save and t_traj must be positive.");
end

s = struct("written", zeros(1, 0), "skipped", zeros(1, 0), "rejected", zeros(1, 0));
if isempty(case_ids)
    fprintf("[%s] No cases selected - exiting.\n", ts()); return;
end
fprintf("[%s] MATLAB started. cases=%d-%d (%d) mesh=FEM%d GJ=%s dt=%g save=%g T=%g\n", ...
    ts(), case_ids(1), case_ids(end), numel(case_ids), fem_num, GJ_coupling, dt_fem, dt_save, T);

%% Paths (protocol builder, template loader and ord11_hj live next to this file)
script_folder  = fileparts(mfilename("fullpath"));
project_folder = fileparts(script_folder);
addpath(script_folder);
for sub = ["main_function", "config", "topology", "models", "matrix", "simulation"]
    addpath(fullfile(project_folder, sub));
end

%% FEM configuration (two cells, one junction, ORd11, both cells clamped)
base_cfg = default_config();
mesh_dir = string(opt_value(opts, "mesh_dir", ""));
if strlength(mesh_dir) > 0
    base_cfg.mesh_folder = mesh_dir;
end
base_cfg.mesh_files       = sprintf("FEMDATA_%d.mat", fem_num);
base_cfg.adjacency_matrix = [0, 1; 1, 0];
base_cfg.cell_coordinates = (1:2)';
base_cfg.cell_port_count  = 2;
base_cfg.junction_mesh    = 1;
base_cfg.model            = "ORd11";
base_cfg.stim_cell = 1; base_cfg.stim_amp = 0; base_cfg.stim_dur = 0; base_cfg.nbeats = 1;
base_cfg.clamp_flag    = false(4, 1);
base_cfg.show_progress = false;
base_cfg.adaptive_dt   = false;
base_cfg.dt  = dt_fem;  base_cfg.dt2 = dt_fem;
save_every = round(dt_save / dt_fem);
if abs(save_every * dt_fem - dt_save) > 1e-12
    error("DT_SAVE=%g must be an integer multiple of DT_FEM=%g", dt_save, dt_fem);
end
base_cfg.save_every = save_every;
switch GJ_coupling
    case "strong", base_cfg.D = 1.0;
    case "weak",   base_cfg.D = 0.1;
    otherwise, error("GJ_COUPLING must be strong or weak.");
end
[nsplit_cleft, ~] = cleft_substep_count(base_cfg, base_cfg.dt);
base_cfg.dtS  = base_cfg.dt / nsplit_cleft;
base_cfg.dtS2 = base_cfg.dt2 / nsplit_cleft;
base_cfg.T = T;
fprintf("[%s] D=%.2f  dt=%.4f ms  dtS=%.5f ms (cleft substeps %d)  save every %d steps\n", ...
    ts(), base_cfg.D, base_cfg.dt, base_cfg.dtS, nsplit_cleft, save_every);

%% Output folder
save_folder_root = string(opts.vc_root);

%% Protocol ingredients
Vrest = -0.879989146999539e2;
t_cmd = (0 : round(T / dt_fem)) * dt_fem;
if abs(t_cmd(end) - T) > 1e-9, error("T_TRAJ=%g is not a multiple of DT_FEM=%g", T, dt_fem); end
template_mat = string(opts.template_mat);
if ~exist(template_mat, "file"), error("Template recording not found: %s", template_mat); end
tpl = load_ap_templates(template_mat);
fprintf("[%s] templates from %s: normal peak %.1f mV APD90 %.1f ms | stim peak %.1f mV\n", ...
    ts(), template_mat, tpl.normal.Vpeak, tpl.normal.tt_rep90, tpl.stim.Vpeak);

mesh_name     = sprintf("FEM%d", fem_num);
target_folder = fullfile(save_folder_root, mesh_name, GJ_coupling);
ensure_folder(target_folder);
local_dir = string(opt_value(opts, "tmp_dir", ""));
if strlength(local_dir) > 0
    ensure_folder(local_dir);
else
    local_dir = string(getenv("TMPDIR"));
    if strlength(local_dir) == 0 || ~exist(local_dir, "dir"), local_dir = string(tempdir); end
end
fprintf("[%s] Target folder: %s\n", ts(), target_folder);

%% Main case loop
n_fail = 0;
for local_idx = 1 : numel(case_ids)
    case_id = case_ids(local_idx);
    protocol_seed = base_seed + case_id;
    file_name  = sprintf("%s_s1s2_pair_case_%06d.mat", mesh_name, case_id);
    % Unique local and .part names: concurrent tasks (the same case id of the
    % other GJ, say) may share the scratch folder.
    local_path = string(tempname(char(local_dir))) + ".mat";
    [~, token] = fileparts(local_path);
    final_path = fullfile(target_folder, file_name);
    part_path  = final_path + "." + token + ".part";   % not *.mat: skipped by the case glob of generate_vc_data.py
    if exist(final_path, "file")
        if case_file_ok(final_path, round(T / dt_save) + 1)
            fprintf("[%s] SKIP case=%d | already exists\n", ts(), case_id);
            s.skipped(end + 1) = case_id; continue;
        end
        fprintf("[%s] REDO case=%d | existing file unreadable or malformed: %s\n", ts(), case_id, final_path);
        delete(final_path);
    end
    try
        [command, meta] = build_s1s2_pair_commands(t_cmd, protocol_seed, Vrest, tpl);
        fprintf("[%s] START case=%d seed=%d mode=%s delta=%+.2f ms offset=%+.2f mV apd x%.3f peak x%.3f | " + ...
            "cell1 [%s] cell2 [%s] | max step %.2f/%.2f mV\n", ts(), case_id, protocol_seed, meta.pair_mode, ...
            meta.delta_ms, meta.offset_mv, meta.apd_stretch, meta.peak_stretch, ...
            strjoin(cellstr(meta.event_types_1), ","), strjoin(cellstr(meta.event_types_2), ","), meta.max_step);
        cfg = base_cfg;
        cfg.vclamp = struct("mode", "waveform", "cells", [1; 2], "command_time", t_cmd, ...
                            "command_voltage", command, "interpolation", "linear");
        case_tic = tic;
        result  = run_graph_voltage_clamp_dynamic_simulation(cfg);
        elapsed = toc(case_tic);
        t         = result.time;         % 1 x Nt (dt_save grid)
        phi_axial = result.phi_axial;    % 2 x Nt
        Icleft    = result.Icleft;       % 2 x 1 x Nt
        clamp_err = validate_result(t, phi_axial, Icleft, t_cmd, command, dt_save, T, meta.max_step, dt_fem, meta.rest_level);
        event_times       = meta.event_times;
        event_times_1     = meta.event_times_1;      event_times_2     = meta.event_times_2;
        event_types_1     = cellstr(meta.event_types_1);  event_types_2  = cellstr(meta.event_types_2);
        event_phases_1    = cellstr(meta.event_phases_1); event_phases_2 = cellstr(meta.event_phases_2);
        hj_at_events_1    = meta.hj_at_events_1;     hj_at_events_2    = meta.hj_at_events_2;
        hj_at_cross_1     = meta.hj_at_cross_1;      hj_at_cross_2     = meta.hj_at_cross_2;
        rest_offset_1     = meta.rest_offset_1;      rest_offset_2     = meta.rest_offset_2;
        rest_level        = meta.rest_level;         pair_lag_ms       = meta.lag_ms;
        pair_mode         = char(meta.pair_mode);
        pair_independent  = logical(meta.independent);
        pair_delta_ms     = meta.delta_ms;
        pair_offset_mv    = meta.offset_mv;
        pair_apd_stretch  = meta.apd_stretch;
        pair_peak_stretch = meta.peak_stretch;
        protocol_seed2    = meta.seed2;
        clamped_cells     = [1, 2];
        command_max_step  = meta.max_step;
        dt_fem_used = dt_fem; dtS = cfg.dtS; elapsed_s = elapsed;
        save(local_path, "t", "phi_axial", "Icleft", "event_times", "event_times_1", "event_times_2", ...
             "event_types_1", "event_types_2", "event_phases_1", "event_phases_2", ...
             "hj_at_events_1", "hj_at_events_2", "hj_at_cross_1", "hj_at_cross_2", ...
             "rest_offset_1", "rest_offset_2", "rest_level", "pair_lag_ms", "pair_mode", "pair_independent", "pair_delta_ms", ...
             "pair_offset_mv", "pair_apd_stretch", "pair_peak_stretch", "protocol_seed", "protocol_seed2", ...
             "clamped_cells", "clamp_err", "command_max_step", "dt_fem_used", "dtS", "elapsed_s", "-v7");
        [ok, msg] = copyfile(local_path, part_path, "f");
        if ~ok, error("Copy failed: %s -> %s\n%s", local_path, part_path, msg); end
        [ok, msg] = movefile(part_path, final_path, "f"); % rename on the same filesystem
        if ~ok, error("Rename failed: %s -> %s\n%s", part_path, final_path, msg); end
        s.written(end + 1) = case_id;
        if exist(local_path, "file"), delete(local_path); end
        d = phi_axial(1, :) - phi_axial(2, :);
        fprintf("[%s] DONE case=%d | %.1f s (%.2f s/ms) | Nt=%d | phi [%.1f, %.1f] | d=phiL-phiR [%.1f, %.1f] | " + ...
            "clamp err %.1e/%.1e mV | %s\n", ts(), case_id, elapsed, elapsed / T, numel(t), ...
            min(phi_axial(:)), max(phi_axial(:)), min(d), max(d), clamp_err, final_path);
        clear result t phi_axial Icleft command meta
    catch ME
        n_fail = n_fail + 1;
        s.rejected(end + 1) = case_id;
        fprintf("[%s] FAIL case=%d\n%s\n", ts(), case_id, getReport(ME, "extended", "hyperlinks", "off"));
        if exist(local_path, "file"), delete(local_path); end
        if exist(part_path, "file"), delete(part_path); end
    end
end
fprintf("[%s] MATLAB finished. cases=%d written=%d skipped=%d failures=%d\n", ...
    ts(), numel(case_ids), numel(s.written), numel(s.skipped), n_fail);
end

%% helpers
function clamp_err = validate_result(t, phi_axial, Icleft, t_cmd, command, dt, T, max_step, dt_fem, rest_level)
%VALIDATE_RESULT Check shapes, time grid, clamp accuracy and command smoothness; return the clamp error per cell (mV).
if any(~isfinite(t), "all") || any(~isfinite(phi_axial), "all") || any(~isfinite(Icleft), "all")
    error("FEM result contains NaN or Inf.");
end
if size(phi_axial, 1) ~= 2 || size(Icleft, 1) ~= 2 || size(Icleft, 2) ~= 1, error("Unexpected channel count."); end
if size(phi_axial, 2) ~= numel(t) || size(Icleft, 3) ~= numel(t), error("Time length mismatch."); end
if abs(t(1)) > 1e-12 || abs(t(end) - T) > 1e-6, error("Time range [%g, %g], expected [0, %g].", t(1), t(end), T); end
if max(abs(diff(t) - dt)) > 1e-8, error("Saved time grid is not uniformly %g ms.", dt); end
clamp_err = zeros(1, 2);
for k = 1:2
    clamp_err(k) = max(abs(phi_axial(k, :) - interp1(t_cmd, command(k, :), t)));
end
if any(clamp_err > 1e-6), error("Clamped voltage deviates from the command by %.3e / %.3e mV.", clamp_err); end
% Both cells must start at their resting level (FEM gates start at rest; a
% command that starts mid-AP is a jump the slope check below cannot see).
start_dev = abs(phi_axial(:, 1).' - rest_level);
if any(start_dev > 1), error("Command starts %.3g / %.3g mV away from rest.", start_dev); end
% Smoothness: a command steeper than 5000 mV/ms (10 mV per 0.002 ms step) is
% rejected as discontinuous.
if any(max_step / dt_fem > 5000)
    error("Command slope %.0f / %.0f mV/ms: discontinuous command.", max_step / dt_fem);
end
end
function ok = case_file_ok(path, nt)
%CASE_FILE_OK True if an existing case file loads with the expected shapes and finite values.
ok = false;
try
    m = load(path, "t", "phi_axial", "Icleft");
    ok = numel(m.t) == nt && isequal(size(m.phi_axial), [2, nt]) && numel(m.Icleft) == 2 * nt ...
        && all(isfinite(m.phi_axial), "all") && all(isfinite(m.Icleft), "all");
catch
end
end
function value = opt_value(opts, name, default_val)
% opts.(name) when present and not empty, else the default.
if isfield(opts, name) && ~isempty(opts.(name)), value = opts.(name); else, value = default_val; end
end
function ensure_folder(folder)
if ~exist(folder, "dir"), [ok, msg, id] = mkdir(folder); if ~ok, error(id, "Cannot create folder: %s\n%s", folder, msg); end, end
end
function str = ts(), str = string(datetime("now", "Format", "yyyy-MM-dd HH:mm:ss")); end
