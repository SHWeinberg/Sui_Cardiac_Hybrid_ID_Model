function [cmd, meta] = build_s1s2_pair_commands(t, seed, Vrest, tpl, opts)
%BUILD_S1S2_PAIR_COMMANDS  Two AP-shaped clamp commands for a clamped cell pair.
%
%   [cmd, meta] = build_s1s2_pair_commands(t, seed, Vrest, tpl, opts)
%   t     1 x Nt command grid, ms (uniform, starts at 0; the solver step)
%   seed, Vrest, tpl   protocol seed, resting voltage (mV), AP templates (load_ap_templates)
%   cmd   2 x Nt  [cell 1; cell 2], mV
%   opts  p_shift (0.7), delta_max (20 ms), offset_max (8 mV), stretch (0.10),
%         w_half (-50 mV), w_slope (4 mV)
%
% Cell 1: build_s1s2_protocol with `seed`.
% Cell 2, with probability p_shift, a perturbed copy of cell 1:
%   * the same protocol rebuilt with every random draw forced to cell 1's
%     values, except that the APD factors of the AP and slow events and the
%     bump decay times are scaled by apd_stretch, and the peak factors and the
%     bump amplitudes by peak_stretch, both U(1 - stretch, 1 + stretch).
%     Premature events keep their phase (phase_u) relative to the stretched
%     previous AP, so a late-repolarisation S2 stays in the block band;
%   * shifted by delta ~ U(-delta_max, delta_max) relative to cell 1.  Neither
%     command is advanced (that would start it mid-AP while the FEM gates start
%     at rest): the later cell is delayed, cmd_k(t) = protocol_k(t - lag_k) with
%     lag1 = max(0, -delta), lag2 = max(0, delta), padded with its own resting
%     level for t < lag_k.  Both commands therefore start at rest (checked:
%     |cmd(:,1) - rest level| <= 1 mV).  The protocols are built on
%     [0, T + delta_max] so the delayed command never runs off the end;
%   * a plateau-level offset U(-offset_max, offset_max) weighted by the sigmoid
%     w(V) = 1/(1 + exp(-(V - w_half)/w_slope)) of the command itself, ~0 at
%     rest and ~1 on the plateau.  |offset| * max w' <= offset_max/(4 w_slope)
%     = 0.5 < 1, so the warped command is monotone wherever the unwarped one is.
% Otherwise cell 2 is an independent protocol (seed + 1e6).
%
% delta > 0 = cell 2 later, i.e. the downstream cell of a cable whose left
% (lower-index, earlier) cell is cell 1: V_L - V_R < 0 in late repolarisation.
%
% meta: event_times (union of both cells' events in [0, T]), per-cell event
% lists (times, types, phases, h*j at onset and at the -40 mV crossing, all
% filtered with the same [0, T] mask; h*j from ord11_hj of the applied
% commands), rest_level (1 x 2, mV, command value at t = 0), pair_mode
% ("shift" | "independent"), delta_ms, offset_mv, apd_stretch, peak_stretch,
% seeds, lag_ms (delay of each command) and max_step (mV per solver step).
if nargin < 5, opts = struct(); end
p_shift   = getopt(opts, "p_shift", 0.7);
delta_max = getopt(opts, "delta_max", 20);
off_max   = getopt(opts, "offset_max", 8);
stretch   = getopt(opts, "stretch", 0.10);
w_half    = getopt(opts, "w_half", -50);
w_slope   = getopt(opts, "w_slope", 4);

dt = t(2) - t(1); T = t(end); Nt = numel(t);
n_ext = round(delta_max / dt);
t_ext = (0 : (Nt - 1 + n_ext)) * dt;           % [0, T + delta_max] on the same grid

% ---- pair parameters from their own stream (independent of the protocols)
ps = RandStream("twister", "Seed", mod(seed + 2e6, 2^32));
independent  = rand(ps) >= p_shift;
delta_ms     = (2 * rand(ps) - 1) * delta_max;
offset_mv    = (2 * rand(ps) - 1) * off_max;
apd_stretch  = 1 + (2 * rand(ps) - 1) * stretch;
peak_stretch = 1 + (2 * rand(ps) - 1) * stretch;

% ---- cell 1
[V1e, m1] = build_s1s2_protocol(t_ext, seed, Vrest, tpl);
lag1 = 0;

% ---- cell 2
if independent
    seed2 = seed + 1e6;
    [V2e, m2] = build_s1s2_protocol(t_ext, seed2, Vrest, tpl);
    cmd1 = V1e(1:Nt);
    cmd2 = V2e(1:Nt);
    lag2 = 0;
    delta_ms = 0; offset_mv = 0; apd_stretch = 1; peak_stretch = 1;
    mode = "independent";
else
    seed2 = seed;
    forced = replay_forced(m1, seed, apd_stretch, peak_stretch);
    [V2e, m2] = build_s1s2_protocol(t_ext, seed, Vrest, tpl, forced);
    lag1 = max(0, -delta_ms);                    % delay the later cell, never advance
    lag2 = max(0,  delta_ms);
    cmd1 = delayed(t, t_ext, V1e, lag1);
    cmd2 = delayed(t, t_ext, V2e, lag2);
    w = 1 ./ (1 + exp(-(cmd2 - w_half) / w_slope));
    cmd2 = cmd2 + offset_mv * w;
    cmd2 = min(max(cmd2, -100), 120);
    mode = "shift";
end
cmd = [cmd1; cmd2];
rest_level = [V1e(1), V2e(1)];                   % = Vrest + rest_offset_k
start_dev = abs(cmd(:, 1).' - rest_level);
if any(start_dev > 1)
    error("build_s1s2_pair_commands: command does not start at rest (|cmd(0) - rest| = %.3g / %.3g mV).", start_dev);
end
hj = ord11_hj(cmd, dt);                          % availability of the applied commands
[ev1, k1] = shifted_events(m1, lag1, T);
[ev2, k2] = shifted_events(m2, lag2, T);
[hj_on_1, hj_cross_1] = hj_at(cmd1, hj(1, :), ev1, dt);
[hj_on_2, hj_cross_2] = hj_at(cmd2, hj(2, :), ev2, dt);
meta = struct();
meta.pair_mode = mode;
meta.independent = independent;
meta.delta_ms = delta_ms;
meta.offset_mv = offset_mv;
meta.apd_stretch = apd_stretch;
meta.peak_stretch = peak_stretch;
meta.seed1 = seed; meta.seed2 = seed2;
meta.lag_ms = [lag1, lag2];                      % delay applied to each protocol
meta.rest_level = rest_level;
meta.event_times = unique([ev1, ev2]);
meta.event_times_1 = ev1;  meta.event_times_2 = ev2;
meta.event_types_1 = sel(m1, "event_types", k1);   meta.event_types_2 = sel(m2, "event_types", k2);
meta.event_phases_1 = sel(m1, "event_phases", k1); meta.event_phases_2 = sel(m2, "event_phases", k2);
meta.hj_at_events_1 = hj_on_1;    meta.hj_at_events_2 = hj_on_2;
meta.hj_at_cross_1 = hj_cross_1;  meta.hj_at_cross_2 = hj_cross_2;
meta.rest_offset_1 = m1.rest_offset;   meta.rest_offset_2 = m2.rest_offset;
meta.max_step = max(abs(diff(cmd, 1, 2)), [], 2).';   % mV per solver step
end

% ============================================================================
function c = delayed(t, t_ext, Ve, lag)
%DELAYED  c(t) = Ve(t - lag) on grid t, padded with Ve(1) (the resting level) for t < lag.
s = t - lag;
c = interp1(t_ext, Ve, max(s, 0), "linear");
c(s < 0) = Ve(1);
end

function [ev, keep] = shifted_events(m, lag, T)
%SHIFTED_EVENTS  Event onsets of protocol meta m delayed by lag, kept in [0, T].
ev = reshape(m.event_times, 1, []) + lag;
keep = ev >= 0 & ev <= T;
ev = ev(keep);
end

function x = sel(m, name, keep)
%SEL  Field `name` of protocol meta m as a row, filtered by keep.
x = m.(name);
if isempty(x), x = strings(1, 0); return; end
x = reshape(x, 1, []); x = x(keep);
end

function [hj_on, hj_cross] = hj_at(V, hj, ev, dt)
%HJ_AT  h*j at each onset and at the next -40 mV up-crossing (same rule as build_s1s2_protocol).
hj_on = zeros(1, numel(ev)); hj_cross = NaN(1, numel(ev));
for k = 1:numel(ev)
    i = max(1, round(ev(k) / dt) + 1);
    hj_on(k) = hj(i);
    ic = i - 1 + find(V(i:end-1) < -40 & V(i+1:end) >= -40, 1);
    if ~isempty(ic), hj_cross(k) = hj(ic); end
end
end

function forced = replay_forced(m, seed, apd_stretch, peak_stretch)
%REPLAY_FORCED  `forced` struct that makes build_s1s2_protocol rebuild the
% protocol described by meta m (seed `seed`), with stretched APD/peak.
% The first three draws of build_s1s2_protocol are rest_offset, t_cursor and
% has_s1; they are reproduced here from the same twister seed.
rs = RandStream("twister", "Seed", seed);
rand(rs);                                     % rest_offset draw
t_cursor = 3 + 5 * rand(rs);                  % unif(3, 8)
has_s1   = rand(rs) < 0.8;
ev = m.events;
forced = struct("rest_offset", m.rest_offset, "has_s1", has_s1, "fast_probe", false);
k0 = 1; last = [];
if has_s1
    e = ev{1};
    forced.s1_template = e.template;
    forced.s1_rise = e.rise_factor;
    forced.s1_apd  = e.apd_factor * apd_stretch;
    forced.s1_peak = e.peak_factor * peak_stretch;
    last = e; k0 = 2;
end
specs = {};
for k = k0:numel(ev)
    e = ev{k};
    sp = struct("phase", e.phase, "type", e.type, "template", e.template);
    switch e.phase
        case 'rest',      u = (e.t_on - t_cursor) / 20;
        case 'plateau',   u = ((e.t_on - last.t_on) / last.apd90 - 0.30) / 0.50;
        case 'late_rep',  u = (e.t_on - last.t_on - last.apd90 + 5) / 17;
        case 'early_dia', u = (e.t_on - last.t_on - last.apd90 - 15) / 65;
        case 'recovered', u = (e.t_on - last.t_on - last.apd90 - 80) / 220;
    end
    sp.phase_u = u;
    switch e.type
        case {'ap', 'slow'}
            sp.rise_factor = e.rise_factor;
            sp.apd_factor  = e.apd_factor * apd_stretch;
            sp.peak_factor = e.peak_factor * peak_stretch;
            last = e;
        case 'bump'
            sp.tau_r = e.tau_r; sp.tau_f = e.tau_f * apd_stretch;
            sp.peak_abs = e.peak_abs; sp.amp = e.amp * peak_stretch;
        case 'artifact'
            sp.tau_r = e.tau_r; sp.tau_f = e.tau_f;
            sp.peak_abs = e.peak_abs; sp.amp = e.amp;
    end
    specs{end + 1} = sp; %#ok<AGROW>
end
forced.events = specs;
end

function v = getopt(s, name, default)
if isfield(s, name), v = s.(name); else, v = default; end
end
