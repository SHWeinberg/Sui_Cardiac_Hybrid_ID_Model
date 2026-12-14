% export_vc_examples.m - VC clamp commands for panel b of Figure 2 (data generation).
%
% Rebuilds the pair-clamp commands of the production VC cases of one key with the
% production code (Dataset_generation/pair_clamp: load_ap_templates,
% build_s1s2_pair_commands) and the production seeds (tasks/vc_keys.txt:
% case k uses protocol seed BASE_SEED + k).  No FEM run is needed: the commands are
% the inputs of the clamp, not its output.  Key: mesh 1 (FEM1), strong coupling,
% archived template data/templates/FEMDATA_1mat_StrongGJ_BCL_400.mat.
%
% Writes vc_examples.mat (-v7, readable by scipy) next to this script:
%   t_ms (1 x Nt, 0.02 ms grid), cmd (n_cases x 2 x Nt, mV), case_id, seed,
%   pair_mode, delta_ms, and per cell the event times / types / phases.
%
%   matlab -batch "run('export_vc_examples.m')"
here = fileparts(mfilename('fullpath'));
root = 'D:\FML_code_demo\Dataset_generation';
addpath(fullfile(root, 'pair_clamp'));

base_seed = 210000000;                          % FEM1 strong, tasks/vc_keys.txt
template = fullfile(root, 'data', 'templates', 'FEMDATA_1mat_StrongGJ_BCL_400.mat');
case_ids = 1:30;
T = 400; dt_fem = 0.002; dt_save = 0.02;        % as run_s1s2_pair_dataset
Vrest = -0.879989146999539e2;
t_cmd = (0 : round(T / dt_fem)) * dt_fem;
keep = 1 : round(dt_save / dt_fem) : numel(t_cmd);
tpl = load_ap_templates(template);

n = numel(case_ids);
cmd = zeros(n, 2, numel(keep));
seed = zeros(1, n); delta_ms = zeros(1, n);
pair_mode = strings(1, n);
ev_t1 = cell(1, n); ev_t2 = cell(1, n);
ev_ty1 = cell(1, n); ev_ty2 = cell(1, n);
ev_ph1 = cell(1, n); ev_ph2 = cell(1, n);
for k = 1:n
    seed(k) = base_seed + case_ids(k);
    [c, m] = build_s1s2_pair_commands(t_cmd, seed(k), Vrest, tpl);
    cmd(k, :, :) = reshape(c(:, keep), [1, 2, numel(keep)]);
    pair_mode(k) = m.pair_mode; delta_ms(k) = m.delta_ms;
    ev_t1{k} = m.event_times_1; ev_t2{k} = m.event_times_2;
    ev_ty1{k} = string(m.event_types_1); ev_ty2{k} = string(m.event_types_2);
    ev_ph1{k} = string(m.event_phases_1); ev_ph2{k} = string(m.event_phases_2);
end
t_ms = t_cmd(keep);
pair_mode = cellstr(pair_mode);
ev_ty1 = cellfun(@cellstr, ev_ty1, 'UniformOutput', false);
ev_ty2 = cellfun(@cellstr, ev_ty2, 'UniformOutput', false);
ev_ph1 = cellfun(@cellstr, ev_ph1, 'UniformOutput', false);
ev_ph2 = cellfun(@cellstr, ev_ph2, 'UniformOutput', false);
save(fullfile(here, 'vc_examples.mat'), 't_ms', 'cmd', 'case_ids', 'seed', 'pair_mode', ...
     'delta_ms', 'ev_t1', 'ev_t2', 'ev_ty1', 'ev_ty2', 'ev_ph1', 'ev_ph2', '-v7');
fprintf('wrote %d cases to %s\n', n, fullfile(here, 'vc_examples.mat'));
for k = 1:n
    fprintf('case %2d  %-11s delta %+6.2f ms  cell1: %s\n', case_ids(k), pair_mode{k}, delta_ms(k), ...
        strjoin(strcat(ev_ph1{k}, ':', ev_ty1{k}, '@', string(round(ev_t1{k}))), ', '));
end
