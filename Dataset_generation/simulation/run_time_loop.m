function result = run_time_loop(cfg, topology, model, network)
%RUN_TIME_LOOP Advance ionic states, cleft concentrations and potentials.
%   result = RUN_TIME_LOOP(cfg, topology, model, network)
%
% Each step evaluates the ionic model at (V_n, G_n), advances the cleft
% concentrations in Nsplit = dt/dtS forward-Euler sub-steps with phi frozen,
% and solves (G + Cm/dt) phi_{n+1} = (Cm/dt) phi_n - Am' Iion + source, where
% source holds the Nernst terms of the cleft nodes.  The stimulus is applied to
% the axial patch of cfg.stim_cell, periodically at cfg.BCL or at the onsets
% cfg.stim_times.
%
% Time step: fixed cfg.dt, or with cfg.adaptive_dt the fine step cfg.dt within
% the first cfg.twin ms after each beat onset and the coarse step cfg.dt2 for
% the rest of the cycle.  Outputs are stored every cfg.save_every accepted
% steps, plus the initial state and the final step.
%
% Saved time histories:
%   time        1-by-Nt sample times, ms.
%   phi_axial   Ncell-by-Nt axial (intracellular) node potential, mV.
%   Gstate      (Nstate*Npatches)-by-Nt ionic state vector; the intracellular
%               concentrations are part of this state.
%   Icleft      2-by-Njunction-by-Nt cleft (axial-to-ID) current per side.
%   Iion_axial  Ncell-by-Nt total ionic current of each axial patch, uA.  The
%               sample at t = 0 is NaN; every later column is Iion(V_n, G_n),
%               the current that produced the phi_axial of the same column.
%   S_cleft     4-by-M-by-Njunction-by-Nt cleft (extracellular) concentration.
% With cfg.track_activation, result also holds act_dvdt, act_time, act_vmax and
% thr_time (Ncell-by-nbeats); otherwise these fields are empty.
%
% cfg.record_gstate / cfg.record_S_cleft (default true): false skips the
% Gstate / S_cleft histories (Gstate grows as Nstate*Npatches-by-Nt and
% dominates memory for long runs); the fields are then returned empty.

Ncell = topology.Ncell;
Njunction = topology.Njunction;
M = network.M;
Nnodes = network.Nnodes;
Npatches = network.Npatches;
layout = network.layout;
patch = network.patch;
mesh = network.mesh;

p = model.p;
p.BCL = cfg.BCL;
if isfield(cfg, "stim_times") && ~isempty(cfg.stim_times)
    p.stim_times = cfg.stim_times(:).';   % explicit onset list, ms (S1-S2 protocols)
end
p.Npatches = Npatches;
p.f_I = network.f_I;
p.indstim = zeros(Npatches, 1);
p.indstim(patch.axial(cfg.stim_cell)) = 1;
if lower(cfg.model) == "ord11"
    p.celltype = zeros(Npatches, 1);
end

%% Initial state tensors
phi = model.x0(1) * ones(Nnodes, 1);
phi(layout.cleft(:)) = 0;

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
% The LU factorization of G + Cm/dt is computed once for each step size.
use_adaptive = isfield(cfg, "adaptive_dt") && cfg.adaptive_dt;
dt_fine = cfg.dt;
Nsplit_fine = max(1, round(cfg.dt / cfg.dtS));
solver_fine = decomposition(network.G + network.Cm / dt_fine, "lu");
if use_adaptive
    dt_coarse = cfg.dt2;
    Nsplit_coarse = max(1, round(cfg.dt2 / cfg.dtS2));
    solver_coarse = decomposition(network.G + network.Cm / dt_coarse, "lu");
else
    dt_coarse = dt_fine;
    Nsplit_coarse = Nsplit_fine;
    solver_coarse = solver_fine;
end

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

%% Precomputed sparse cleft operators (used by the concentration split loop)
% mesh.Gc couples each patch to a few neighbours, so it is stored as a sparse
% matrix per junction with its row sums.  With log(c_k/c_i) = log(c_k) - log(c_i)
% each split step needs one M-vector of logs and one sparse mat-vec per ion.
Gc_sparse = cell(Njunction, 1);
Gc_rowsum = cell(Njunction, 1);
Gb_scaled = cell(Njunction, 1);
for j = 1:Njunction
    Gc_sparse{j} = sparse(mesh.Gc(:, :, j) / 4);
    Gc_rowsum{j} = full(sum(Gc_sparse{j}, 2));
    Gb_scaled{j} = mesh.Gb(:, j) / 4;
end
log_bulk = log(bulk);
phi_cleft_all = cell(Njunction, 1);   % Cleft potentials, frozen within one outer step.
Iphi_cleft = cell(Njunction, 1);      % Resistive part of Iout, reused by every split step.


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

record_gstate  = ~isfield(cfg, "record_gstate")  || cfg.record_gstate;
record_S_cleft = ~isfield(cfg, "record_S_cleft") || cfg.record_S_cleft;

% Optional activation tracking (cfg.track_activation, default false): for every
% cell and beat the largest dphi/dt, its time and the peak voltage, taken at
% every accepted step, so the conduction velocity does not depend on save_every.
track_activation = isfield(cfg, "track_activation") && cfg.track_activation;
nbeats_track = max(1, ceil(cfg.T / cfg.BCL));
act_dvdt = zeros(Ncell, nbeats_track);
act_time = nan(Ncell, nbeats_track);
act_vmax = -inf(Ncell, nbeats_track);
% First upward crossing of cfg.cv_thr_mv per cell and beat, linearly interpolated inside the
% step (threshold-crossing activation time, robust to dphi/dt double peaks).
cv_thr_mv = 0;
if isfield(cfg, "cv_thr_mv") && ~isempty(cfg.cv_thr_mv), cv_thr_mv = cfg.cv_thr_mv; end
thr_time = nan(Ncell, nbeats_track);

NG = model.Nstate * Npatches;
time = nan(1, max_samples);
phi_axial = nan(Ncell, max_samples);
if record_gstate
    Gstate_hist = nan(NG, max_samples);
end
Icleft = nan(2, Njunction, max_samples);          % Row 1 = pre-side, row 2 = post-side.
Iion_axial = nan(Ncell, max_samples);             % Axial-patch total ionic current, uA.
if record_S_cleft
    S_cleft_hist = nan(4, M, Njunction, max_samples);
end

%% Initial sample (count = 1, t = 0)
count = 1;
time(count) = 0;
phi_axial(:, count) = phi(cell_index);
% Iion_axial(:, 1) stays NaN: no ionic current has been evaluated yet at t = 0.
% Every later sample holds Iion(V_n, G_n), the current that produced the
% phi_axial stored alongside it.
if record_gstate
    Gstate_hist(:, count) = Gstate;
end
Icleft(:, :, count) = compute_icleft(phi, ...
    icleft_cell, icleft_ID_idx, gmyo, M, Njunction);
if Njunction > 0 && record_S_cleft
    S_cleft_hist(:, :, :, count) = S_cleft;
end

ti = 0;
step = 0;
Iall = [];

%% Main simulation loop
while ti < cfg.T
    % Adaptive step selection: fine step inside the post-beat window
    % (mod(t, BCL) < twin), coarse step otherwise.
    if use_adaptive && mod(ti, cfg.BCL) >= cfg.twin
        dt = dt_coarse;
        solver = solver_coarse;
        Nsplit = Nsplit_coarse;
    else
        dt = dt_fine;
        solver = solver_fine;
        Nsplit = Nsplit_fine;
    end
    % Clip the final step to land exactly on T (refactor once for this step).
    if dt > cfg.T - ti
        dt = cfg.T - ti;
        solver = decomposition(network.G + network.Cm / dt, "lu");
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

        % phi is frozen inside the split loop, so the purely resistive part of
        % Iout, sum_k Gc(i,k) * (phi_i - phi_k), is assembled once per outer step.
        for j = 1:Njunction
            phi_cleft_all{j} = phi(layout.cleft(:, j));
            Iphi_cleft{j} = Gc_rowsum{j} .* phi_cleft_all{j} - ...
                Gc_sparse{j} * phi_cleft_all{j};
        end

        for split_step = 1:Nsplit
            Esource(:) = 0;
            for j = 1:Njunction
                phi_cleft = phi_cleft_all{j};
                Gb_species = Gb_scaled{j};

                for ion = 1:4
                    concentration = reshape(S_cleft(ion, :, j), M, 1);
                    log_c = log(concentration);
                    alpha = RTF / z(ion);

                    % sum_k Gc(i,k) * Erev(i,k) with
                    % Erev(i,k) = alpha * (log_c(k) - log_c(i)).
                    diff_log = alpha * (Gc_sparse{j} * log_c - ...
                        Gc_rowsum{j} .* log_c);
                    Ebulk = alpha * (log_bulk(ion) - log_c);

                    Iout = Iphi_cleft{j} - diff_log + ...
                        Gb_species .* (phi_cleft - Ebulk);
                    Esource(:, j) = Esource(:, j) + diff_log + ...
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
    phi_new = solver \ rhs;

    if any(~isfinite(phi_new)) || any(~isfinite(Gnew))
        error("Non-finite state at t = %.6f ms.", ti);
    end

    if track_activation
        v_now = phi(cell_index);
        v_next = phi_new(cell_index);
        beat_idx = min(nbeats_track, max(1, floor(ti / cfg.BCL) + 1));
        dvdt = (v_next - v_now) / dt;
        faster = dvdt > act_dvdt(:, beat_idx);
        act_dvdt(faster, beat_idx) = dvdt(faster);
        act_time(faster, beat_idx) = ti + dt;
        act_vmax(:, beat_idx) = max(act_vmax(:, beat_idx), v_next);
        crossed = (v_now < cv_thr_mv) & (v_next >= cv_thr_mv) & isnan(thr_time(:, beat_idx));
        if any(crossed)
            frac = (cv_thr_mv - v_now(crossed)) ./ (v_next(crossed) - v_now(crossed));
            tmp = thr_time(:, beat_idx);
            tmp(crossed) = ti + frac * dt;
            thr_time(:, beat_idx) = tmp;
        end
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
            if record_gstate
                Gstate_hist(NG, new_size) = nan;
            end
            Icleft(2, max(Njunction, 1), new_size) = nan;
            Iion_axial(Ncell, new_size) = nan;
            if record_S_cleft
                S_cleft_hist(4, M, max(Njunction, 1), new_size) = nan;
            end
        end
        time(count) = ti;
        phi_axial(:, count) = phi(cell_index);
        if record_gstate
            Gstate_hist(:, count) = Gstate;
        end
        Icleft(:, :, count) = compute_icleft(phi, ...
            icleft_cell, icleft_ID_idx, gmyo, M, Njunction);
        Iion_axial(:, count) = Iion(patch.axial(:));
        if Njunction > 0 && record_S_cleft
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
if record_gstate
    result.Gstate = Gstate_hist(:, 1:count);       % Ionic states (incl. intracellular conc.).
else
    result.Gstate = [];
end
result.Icleft = Icleft(:, :, 1:count);             % Cleft current per junction side.
result.Iion_axial = Iion_axial(:, 1:count);        % Axial-patch ionic current, Ncell-by-Nt, uA.
if track_activation
    result.act_dvdt = act_dvdt;   % Ncell-by-nbeats peak dphi/dt, mV/ms.
    result.act_time = act_time;   % Ncell-by-nbeats time of that peak, ms.
    result.act_vmax = act_vmax;   % Ncell-by-nbeats peak axial voltage, mV.
    result.thr_time = thr_time;   % Ncell-by-nbeats first upward crossing of cfg.cv_thr_mv, ms.
else
    result.act_dvdt = [];
    result.act_time = [];
    result.act_vmax = [];
    result.thr_time = [];
end
if record_S_cleft
    result.S_cleft = S_cleft_hist(:, :, :, 1:count);   % Cleft concentration, 4-by-M-by-Njunction-by-Nt.
else
    result.S_cleft = [];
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