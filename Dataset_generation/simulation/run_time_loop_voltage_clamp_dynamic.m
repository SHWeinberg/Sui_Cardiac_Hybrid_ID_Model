function result = run_time_loop_voltage_clamp_dynamic(cfg, topology, model, network)
%RUN_TIME_LOOP_VOLTAGE_CLAMP_DYNAMIC Advance the network with a sampled clamp waveform.
%   result = RUN_TIME_LOOP_VOLTAGE_CLAMP_DYNAMIC(cfg, topology, model, network)
%
% The step of RUN_TIME_LOOP, with the axial nodes of the clamped cells
% (cfg.vclamp.cells) as Dirichlet nodes set to the command interpolated at
% t + dt; the free nodes are solved with the clamped values moved to the
% right-hand side.  The clamped cells start at the command value at t = 0.  The
% stimulus is used only when cfg.stim_amp ~= 0 and cfg.stim_dur > 0.  Before
% the loop, every cleft sub-step dt/Nsplit is checked against the forward-Euler
% limit of the mesh (network.cleft_dtS_max).
%
% Time step: fixed cfg.dt, or with cfg.adaptive_dt the fine step cfg.dt within
% the first cfg.twin ms after each beat onset and the coarse step cfg.dt2 for
% the rest of the cycle; the last step ends exactly at cfg.T.  Outputs are
% stored every cfg.save_every accepted steps, plus the initial state and the
% final step.
%
% Saved time histories:
%   time        1-by-Nt sample times, ms.
%   phi_axial   Ncell-by-Nt axial (intracellular) node potential, mV.
%   Gstate      Nstate-by-Ncell-by-Nt ionic state of the axial patches; the
%               intracellular concentrations are part of this state.
%   Icleft      2-by-Njunction-by-Nt cleft (axial-to-ID) current per side.
%   S_cleft     4-by-M-by-Njunction-by-Nt cleft (extracellular) concentration.
%   vclamp      .protocol (validated cfg.vclamp) and .command (Ncell-by-Nt
%               applied command, mV; NaN for free cells).

Ncell = topology.Ncell;
Njunction = topology.Njunction;
M = network.M;
Nnodes = network.Nnodes;
Npatches = network.Npatches;
layout = network.layout;
patch = network.patch;
mesh = network.mesh;
protocol = normalize_dynamic_vclamp_protocol(cfg.vclamp, Ncell, cfg.T);
all_nodes = (1:Nnodes)';

p = model.p;
p.BCL = cfg.BCL;
p.Npatches = Npatches;
p.f_I = network.f_I;
p.indstim = zeros(Npatches, 1);
if cfg.stim_amp ~= 0 && cfg.stim_dur > 0
    p.indstim(patch.axial(cfg.stim_cell)) = 1;
end
if lower(cfg.model) == "ord11"
    p.celltype = zeros(Npatches, 1);
end

%% Initial state tensors
phi = model.x0(1) * ones(Nnodes, 1);
phi(layout.cleft(:)) = 0;
[active_cells0, command0] = voltage_clamp_command(0, protocol);
phi(layout.cell(active_cells0)) = command0;

bulk = [cfg.Na_b; cfg.K_b; cfg.Ca_b; cfg.A_b];
S_cleft = repmat(reshape(bulk, 4, 1, 1), 1, M, Njunction);
z = [1; 1; 2; -1];

Gstate = zeros(model.Nstate * Npatches, 1);
for state_number = 1:model.Nstate
    rows = (state_number - 1) * Npatches + (1:Npatches);
    Gstate(rows) = model.x0(state_number + 1);
end

RTF = cfg.R * cfg.Temp / cfg.F;

% Time-step setup: fine step cfg.dt within the first cfg.twin ms after each
% beat onset, coarse step cfg.dt2 for the rest of the cycle (adaptive_dt only).
% The factorization for each (dt, clamped nodes) pair is built on first use
% and cached (get_vclamp_solver).
use_adaptive = isfield(cfg, "adaptive_dt") && cfg.adaptive_dt;
dt_fine = cfg.dt;
Nsplit_fine = max(1, round(cfg.dt / cfg.dtS));
if use_adaptive
    dt_coarse = cfg.dt2;
    Nsplit_coarse = max(1, round(cfg.dt2 / cfg.dtS2));
else
    dt_coarse = dt_fine;
    Nsplit_coarse = Nsplit_fine;
end

% The cleft concentration update below is explicit forward Euler at dt/Nsplit;
% above its stability limit the cleft solve diverges and the whole trajectory
% is wrong, so an unstable sub-step is an error.
assert_cleft_substep_stable(cfg, network, dt_fine, Nsplit_fine, "dt/dtS");
if use_adaptive
    assert_cleft_substep_stable( ...
        cfg, network, dt_coarse, Nsplit_coarse, "dt2/dtS2");
end

solver_cache = struct("key", {}, "solver", {});

%% Axial-to-ID coupling used for the cleft current Icleft
% Each junction has two disc faces (pre- and post-junctional), each carrying
% its own axial coupling current into the ID patches of the connected cell:
%   Icleft(side, junction) = (gmyo/M) * sum_{j=1..M} (phi_cell - phi_ID_{j,side})
% Columns of icleft_cell / icleft_ID_idx run junction-major, side-minor so
% that reshape(.,2,Njunction) maps row = side, column = junction.
gmyo = network.gmyo;
cell_index = layout.cell(:);            % Ncell-by-1 axial node indices.
side_count = 2 * Njunction;
icleft_cell = zeros(1, side_count);     % Owner cell of each junction side.
icleft_ID_idx = zeros(M, max(side_count, 1));  % ID node indices per side.
col = 0;
for j = 1:Njunction
    for side = 1:2
        col = col + 1;
        icleft_cell(col) = topology.junction_cells(side, j);
        icleft_ID_idx(:, col) = layout.ID(:, side, j);
    end
end

%% Sampled output buffers (preallocated, grown on demand)
% Step-based saving: store every cfg.save_every accepted steps. With a fixed
% step there are about ceil(T/dt) steps; allocate from that and grow the
% buffers if an adaptive step ever produces more samples than expected.
save_every = max(1, round(cfg.save_every));
if use_adaptive
    % Fine steps within twin plus coarse steps for the rest of each cycle.
    per_beat = cfg.twin / dt_fine + max(cfg.BCL - cfg.twin, 0) / dt_coarse;
    nsteps_guess = max(1, ceil(per_beat * (cfg.T / cfg.BCL)));
else
    nsteps_guess = max(1, ceil(cfg.T / max(dt_fine, eps)));
end
max_samples = ceil(nsteps_guess / save_every) + 2;

Nstate = model.Nstate;
axial_patches = patch.axial(:);
time = nan(1, max_samples);
phi_axial = nan(Ncell, max_samples);
Gstate_hist = nan(Nstate, Ncell, max_samples);
Icleft = nan(2, Njunction, max_samples);          % Row 1 = pre-side, row 2 = post-side.
S_cleft_hist = nan(4, M, Njunction, max_samples);
vclamp_command = nan(Ncell, max_samples);

%% Initial sample (count = 1, t = 0)
count = 1;
time(count) = 0;
phi_axial(:, count) = phi(cell_index);
Gstate_hist(:, :, count) = extract_axial_Gstate( ...
    Gstate, Npatches, Nstate, axial_patches);
vclamp_command(active_cells0, count) = command0;
Icleft(:, :, count) = compute_icleft(phi, ...
    icleft_cell, icleft_ID_idx, gmyo, M, Njunction);
if Njunction > 0
    S_cleft_hist(:, :, :, count) = S_cleft;
end

ti = 0;
step = 0;

%% Main simulation loop
while ti < cfg.T
    % Adaptive step selection: fine step inside the post-beat window
    % (mod(t, BCL) < twin), coarse step otherwise.
    if use_adaptive && mod(ti, cfg.BCL) >= cfg.twin
        dt = dt_coarse;
        Nsplit = Nsplit_coarse;
    else
        dt = dt_fine;
        Nsplit = Nsplit_fine;
    end
    % Clip the step to land exactly on the next protocol event (cfg.T).
    next_event = next_voltage_clamp_event(ti, protocol, cfg.T);
    if dt > next_event - ti
        dt = next_event - ti;
    end
    p.dt = dt;

    Vm = network.Am * phi;
    Sp = repmat(bulk(1:3)', Npatches, 1);
    ID_patches = patch.ID(:);
    cleft_index = patch.cleft_linear(ID_patches);
    for ion = 1:3
        values = reshape(S_cleft(ion, :, :), M * Njunction, 1);
        Sp(ID_patches, ion) = values(cleft_index);
    end

    [Gnew, Iion, Ivec, ~, ~] = ...
        model.ionic_fun(ti, [Vm; Gstate], p, Sp(:));
    Ivec = reshape(Ivec, Npatches, 3);

    Esource = zeros(M, Njunction);
    if ~all(cfg.clamp_flag)
        Idisc = zeros(4, M, Njunction);
        for j = 1:Njunction
            for side = 1:2
                ID_patches = patch.ID(:, side, j);
                for ion = 1:3
                    Idisc(ion, :, j) = Idisc(ion, :, j) + ...
                        reshape(Ivec(ID_patches, ion), 1, M);
                end
            end
        end

        dtS = dt / Nsplit;
        for split_step = 1:Nsplit
            Esource(:) = 0;
            for j = 1:Njunction
                phi_cleft = phi(layout.cleft(:, j));
                voltage_difference = phi_cleft - phi_cleft';
                Gc_species = mesh.Gc(:, :, j) / 4;
                Gb_species = mesh.Gb(:, j) / 4;

                for ion = 1:4
                    concentration = reshape(S_cleft(ion, :, j), M, 1);
                    Erev = RTF / z(ion) * ...
                        log(concentration' ./ concentration);
                    Ebulk = RTF / z(ion) * ...
                        log(bulk(ion) ./ concentration);

                    Iout = sum(Gc_species .* ...
                        (voltage_difference - Erev), 2) + ...
                        Gb_species .* (phi_cleft - Ebulk);
                    Esource(:, j) = Esource(:, j) + ...
                        sum(Gc_species .* Erev, 2) + ...
                        Gb_species .* Ebulk;

                    if ~cfg.clamp_flag(ion)
                        dS = dtS * ...
                            (reshape(Idisc(ion, :, j), M, 1) - Iout) * ...
                            1e6 ./ (z(ion) * cfg.F * mesh.volume(:, j));
                        S_cleft(ion, :, j) = ...
                            reshape(max(concentration + dS, 1e-9), 1, M);
                    end
                end
            end
        end
    end

    source = zeros(Nnodes, 1);
    source(layout.cleft(:)) = -Esource(:);
    rhs = network.Cm / dt * phi - network.Am' * Iion + source;
    [active_cells, command] = voltage_clamp_command(ti + dt, protocol);
    active_nodes = layout.cell(active_cells);
    [solver, solver_cache] = get_vclamp_solver( ...
        solver_cache, network, dt, all_nodes, active_nodes);
    phi_new = solve_vclamp_step(solver, rhs, command);

    if any(~isfinite(phi_new)) || any(~isfinite(Gnew))
        error("Non-finite state at t = %.6f ms.", ti);
    end

    phi = phi_new;
    Gstate = Gnew;
    ti = round(ti + dt, 5);
    step = step + 1;

    % Store every save_every accepted steps and at the final step.
    if mod(step, save_every) == 0 || ti >= cfg.T
        count = count + 1;
        if count > size(time, 2)
            % Grow buffers (robust to adaptive-step runs with extra samples).
            new_size = 2 * size(time, 2);
            time(1, new_size) = nan;
            phi_axial(Ncell, new_size) = nan;
            Gstate_hist(Nstate, Ncell, new_size) = nan;
            Icleft(2, max(Njunction, 1), new_size) = nan;
            S_cleft_hist(4, M, max(Njunction, 1), new_size) = nan;
            vclamp_command(Ncell, new_size) = nan;
        end
        time(count) = ti;
        phi_axial(:, count) = phi(cell_index);
        Gstate_hist(:, :, count) = extract_axial_Gstate( ...
            Gstate, Npatches, Nstate, axial_patches);
        vclamp_command(active_cells, count) = command;
        Icleft(:, :, count) = compute_icleft(phi, ...
            icleft_cell, icleft_ID_idx, gmyo, M, Njunction);
        if Njunction > 0
            S_cleft_hist(:, :, :, count) = S_cleft;
        end
    end

    if cfg.show_progress && ...
            abs(ti / cfg.progress_interval - ...
            round(ti / cfg.progress_interval)) < 1e-8
        fprintf("t = %.3f / %.3f ms\n", ti, cfg.T);
    end
end

%% Retained time histories
result.time = time(1:count);
result.phi_axial = phi_axial(:, 1:count);          % Axial node potential, Ncell-by-Nt.
result.Gstate = Gstate_hist(:, :, 1:count);       % Axial ionic states, Nstate-by-Ncell-by-Nt.
result.Icleft = Icleft(:, :, 1:count);             % Cleft current per junction side.
result.S_cleft = S_cleft_hist(:, :, :, 1:count);   % Cleft concentration, 4-by-M-by-Njunction-by-Nt.
result.vclamp = struct();
result.vclamp.protocol = protocol;
result.vclamp.command = vclamp_command(:, 1:count);
end

function assert_cleft_substep_stable(cfg, network, dt, nsplit, label)
%ASSERT_CLEFT_SUBSTEP_STABLE Refuse an unstable explicit cleft sub-step.
% cfg.allow_unstable_cleft_substep = true turns the error into a warning.
if ~isfield(network, "cleft_dtS_max") || isempty(network.cleft_dtS_max) ...
        || ~isfinite(network.cleft_dtS_max)
    return;
end

dtS = dt / nsplit;
if dtS < network.cleft_dtS_max
    return;
end

needed = ceil(dt / (network.cleft_dtS_max / 4));
message = sprintf( ...
    ['Cleft concentration sub-step is unstable (%s): dtS = %.6g ms but ' ...
     'the explicit-Euler limit for this mesh is %.6g ms ' ...
     '(a_max = %.4g 1/ms). Use Nsplit >= %d, i.e. cfg.dtS = %.6g ms. ' ...
     'cleft_substep_count(cfg, dt) computes this from the mesh.'], ...
    label, dtS, network.cleft_dtS_max, network.cleft_a_max, ...
    needed, dt / needed);

if isfield(cfg, "allow_unstable_cleft_substep") && ...
        cfg.allow_unstable_cleft_substep
    warning("run_time_loop_voltage_clamp_dynamic:cleftSubstep", "%s", message);
else
    error("run_time_loop_voltage_clamp_dynamic:cleftSubstep", "%s", message);
end
end


function protocol = normalize_dynamic_vclamp_protocol(vclamp, Ncell, T)
%NORMALIZE_DYNAMIC_VCLAMP_PROTOCOL Validate a sampled voltage waveform.
% Required: vclamp.command_time (strictly increasing, covering [0, T], ms) and
% vclamp.command_voltage (numel(cells) x numel(command_time), mV).  Optional:
% vclamp.cells (default all cells), vclamp.interpolation (default "linear").
required = ["command_time", "command_voltage"];
for name = required
    if ~isfield(vclamp, name)
        error("cfg.vclamp.%s is required for dynamic clamp.", name);
    end
end

if isfield(vclamp, "cells") && ~isempty(vclamp.cells)
    cells = vclamp.cells(:);
else
    cells = (1:Ncell).';
end
if any(cells < 1) || any(cells > Ncell) || any(cells ~= round(cells))
    error("cfg.vclamp.cells must contain valid cell indices.");
end
if numel(unique(cells)) ~= numel(cells)
    error("cfg.vclamp.cells must not contain duplicate cells.");
end

command_time = double(vclamp.command_time(:).');
command_voltage = double(vclamp.command_voltage);
if size(command_voltage, 1) ~= numel(cells) || ...
        size(command_voltage, 2) ~= numel(command_time)
    error("command_voltage must have shape [numel(cells), numel(command_time)].");
end
if numel(command_time) < 2 || any(diff(command_time) <= 0)
    error("command_time must be a strictly increasing vector.");
end
if command_time(1) > 0 || command_time(end) < T
    error("command_time must cover the full simulation interval [0,T].");
end
if any(~isfinite(command_voltage), "all")
    error("command_voltage contains NaN or Inf.");
end

protocol = struct();
protocol.mode = "waveform";
protocol.cells = cells;
protocol.command_time = command_time;
protocol.command_voltage = command_voltage;
protocol.interpolation = "linear";
if isfield(vclamp, "interpolation")
    protocol.interpolation = string(vclamp.interpolation);
end
protocol.events = T;
end

function [active_cells, command] = voltage_clamp_command(t, protocol)
%VOLTAGE_CLAMP_COMMAND Command of every clamped cell at time t (t limited to the waveform range).
active_cells = protocol.cells;
t_query = min(max(t, protocol.command_time(1)), protocol.command_time(end));
command = interp1( ...
    protocol.command_time, protocol.command_voltage.', t_query, ...
    protocol.interpolation).';
end

function next_event = next_voltage_clamp_event(t, protocol, T)
%NEXT_VOLTAGE_CLAMP_EVENT First protocol event after t (T when none is left).
tol = 1e-10;
events = protocol.events(protocol.events > t + tol);
if isempty(events)
    next_event = T;
else
    next_event = min(events);
end
if next_event <= t + tol
    next_event = T;
end
end

function [solver, solver_cache] = get_vclamp_solver( ...
    solver_cache, network, dt, all_nodes, active_nodes)
%GET_VCLAMP_SOLVER Solver for (dt, clamped nodes), built on first use and cached.
key = solver_cache_key(dt, active_nodes);
if isempty(solver_cache)
    cache_index = [];
else
    cache_index = find(strcmp({solver_cache.key}, key), 1);
end

if isempty(cache_index)
    solver = make_vclamp_solver(network, dt, all_nodes, active_nodes);
    solver_cache(end + 1).key = key;
    solver_cache(end).solver = solver;
else
    solver = solver_cache(cache_index).solver;
end
end

function key = solver_cache_key(dt, active_nodes)
node_text = strjoin(string(active_nodes(:).'), ",");
key = char("dt=" + string(sprintf("%.12g", dt)) + ";nodes=" + node_text);
end

function solver = make_vclamp_solver(network, dt, all_nodes, active_nodes)
%MAKE_VCLAMP_SOLVER LU of the free-free block of A = G + Cm/dt, and the free-clamped block of A.
A = network.G + network.Cm / dt;
solver.A = A;
solver.clamped_nodes = active_nodes(:);
solver.free_nodes = setdiff(all_nodes(:), solver.clamped_nodes);
solver.Afc = A(solver.free_nodes, solver.clamped_nodes);
solver.free_solver = decomposition(A(solver.free_nodes, solver.free_nodes), "lu");
end

function phi_new = solve_vclamp_step(solver, rhs, command)
%SOLVE_VCLAMP_STEP Solve one step with the clamped axial nodes set to the command.
phi_new = zeros(size(rhs));
if isempty(solver.clamped_nodes)
    phi_new(solver.free_nodes) = solver.free_solver \ rhs(solver.free_nodes);
else
    phi_new(solver.clamped_nodes) = command(:);
    phi_new(solver.free_nodes) = solver.free_solver \ ...
        (rhs(solver.free_nodes) - solver.Afc * command(:));
end
end

function Ic = compute_icleft(phi, icleft_cell, icleft_ID_idx, gmyo, M, Njunction)
%COMPUTE_ICLEFT Axial-to-ID (cleft) current for each junction side.
% Every junction has two disc faces, so two currents:
%   Ic(1, junction) = (gmyo/M) * sum_{j=1..M} (phi_preCell  - phi_ID_pre,j )
%   Ic(2, junction) = (gmyo/M) * sum_{j=1..M} (phi_postCell - phi_ID_post,j)
% Row 1 is the pre-junctional side (first cell of the edge), row 2 the
% post-junctional side (second cell). icleft_cell / icleft_ID_idx columns
% are ordered (junction-major, side-minor) to match reshape(.,2,Njunction).
Ic = zeros(2, Njunction);
if Njunction == 0
    return;
end
pc = phi(icleft_cell(:)).';                      % 1-by-side_count axial potential of each side.
sum_phi_ID = sum(phi(icleft_ID_idx), 1);         % 1-by-side_count sum of ID potentials.
contrib = (gmyo / M) * (M * pc - sum_phi_ID);    % 1-by-side_count.
Ic = reshape(contrib, 2, Njunction);             % Row = side, column = junction.
end

function axial_Gstate = extract_axial_Gstate(Gstate, Npatches, Nstate, axial_patches)
%EXTRACT_AXIAL_GSTATE Return axial ionic states as Nstate-by-Ncell.
Gstate_by_patch = reshape(Gstate, Npatches, Nstate);
axial_Gstate = Gstate_by_patch(axial_patches, :).';
end
