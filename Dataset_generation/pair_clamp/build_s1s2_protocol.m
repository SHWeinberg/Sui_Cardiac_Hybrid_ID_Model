function [V, meta] = build_s1s2_protocol(t, seed, Vrest, tpl, forced)
%BUILD_S1S2_PROTOCOL  AP-shaped S1 / premature S2 (/S3) voltage-clamp command.
%
%   [V, meta] = build_s1s2_protocol(t, seed, Vrest, tpl, forced)
%   t       1 x Nt uniform time grid starting at 0, ms
%   seed    seed of the global twister stream (rng)
%   Vrest   resting voltage, mV (shifted by a random rest_offset in [-4, 4] mV)
%   tpl     AP templates (load_ap_templates)
%   forced  optional struct of fixed draws (replay_forced in build_s1s2_pair_commands)
%   V       1 x Nt command, mV, limited to [-100, 120]
%
%  Segments (all drawn at random unless `forced` fixes them):
%    rest  -> [S1 AP] -> event 2 at a chosen phase of the previous AP -> [event 3]
%  Event types: 'ap' (template AP, upstroke stretch 1-3x), 'slow' (upstroke
%  stretch 5-40x, lower peak: slow-response AP), 'bump' (sub-threshold hump),
%  'artifact' (1 ms stimulus spike to +60..+115 mV).
%  Phase classes for the onset of event k relative to the previous AP:
%    plateau   : 0.30-0.80 of its APD90            (h*j ~ 0)
%    late_rep  : APD90 -5 .. +12 ms                (h*j 0.003-0.2, the block band)
%    early_dia : APD90 +15 .. +80 ms               (h*j 0.2-0.45)
%    recovered : APD90 +80 .. +300 ms              (h*j > 0.45)
%    rest      : no previous AP, from diastole     (h*j 0.47)
%  meta: seed, rest_offset, events (one struct per event; hj_on and hj_cross
%  are h*j at the onset and at the next -40 mV up-crossing) and the per-event
%  rows event_times, event_types, event_phases, hj_at_events, hj_at_cross.
if nargin < 5, forced = struct(); end
rng(seed, 'twister');
dt = t(2) - t(1); Nt = numel(t); T = t(end);
base = Vrest + pick(forced, 'rest_offset', unif(-4, 4));
V = base * ones(1, Nt);
ev = {};
last = [];                          % last AP-type event (for phase timing)
t_cursor = unif(3, 8);              % initial rest before anything happens

% ---- S1 -----------------------------------------------------------------
if pick(forced, 'has_s1', rand() < 0.8)
    e = struct('phase', 'rest', 'type', 'ap', 't_on', t_cursor, ...
        'template', pick(forced, 's1_template', choose({'normal','stim'}, [0.7 0.3])), ...
        'rise_factor', pick(forced, 's1_rise', unif(1, 2)), ...
        'apd_factor',  pick(forced, 's1_apd',  unif(0.7, 1.3)), ...
        'peak_factor', pick(forced, 's1_peak', unif(0.9, 1.1)));
    [V, e] = add_ap(V, t, e, tpl, base);
    ev{end+1} = e; last = e;
end

% ---- premature events ----------------------------------------------------
if isfield(forced, 'events')
    specs = forced.events; n_more = numel(specs);
else
    specs = {}; n_more = 1 + (rand() < 0.35);
end
for k = 1:n_more
    if k <= numel(specs), sp = specs{k}; else, sp = struct(); end
    if isempty(last)
        phase = 'rest';
    else
        phase = pick(sp, 'phase', choose({'plateau','late_rep','early_dia','recovered'}, [0.20 0.50 0.20 0.10]));
    end
    u = pick(sp, 'phase_u', rand());
    switch phase
        case 'rest',      t_on = t_cursor + 20 * u;
        case 'plateau',   t_on = last.t_on + (0.30 + 0.50 * u) * last.apd90;
        case 'late_rep',  t_on = last.t_on + last.apd90 + (-5 + 17 * u);
        case 'early_dia', t_on = last.t_on + last.apd90 + (15 + 65 * u);
        case 'recovered', t_on = last.t_on + last.apd90 + (80 + 220 * u);
    end
    if t_on > T - 30, break; end
    switch phase
        case 'plateau',  type = pick(sp, 'type', choose({'bump','artifact','slow'}, [0.5 0.35 0.15]));
        case 'late_rep', type = pick(sp, 'type', choose({'ap','slow','bump','artifact'}, [0.25 0.40 0.25 0.10]));
        otherwise,       type = pick(sp, 'type', choose({'ap','slow','bump'}, [0.45 0.35 0.20]));
    end
    e = struct('phase', phase, 'type', type, 't_on', t_on, 'template', pick(sp, 'template', choose({'normal','stim'}, [0.75 0.25])));
    switch type
        case 'ap'
            e.rise_factor = pick(sp, 'rise_factor', unif(1, 3));
            e.apd_factor  = pick(sp, 'apd_factor',  unif(0.6, 1.3));
            e.peak_factor = pick(sp, 'peak_factor', unif(0.8, 1.15));
            [V, e] = add_ap(V, t, e, tpl, base); last = e;
        case 'slow'
            e.rise_factor = pick(sp, 'rise_factor', logunif(5, 40));
            e.apd_factor  = pick(sp, 'apd_factor',  unif(0.5, 1.2));
            e.peak_factor = pick(sp, 'peak_factor', unif(0.45, 1.05));
            [V, e] = add_ap(V, t, e, tpl, base); last = e;
        case 'bump'
            e.tau_r = pick(sp, 'tau_r', logunif(0.3, 10)); e.tau_f = pick(sp, 'tau_f', logunif(2, 40));
            e.peak_abs = pick(sp, 'peak_abs', NaN);      % NaN -> relative amplitude drawn below
            e.amp = pick(sp, 'amp', unif(5, 60));
            [V, e] = add_bump(V, t, e);
        case 'artifact'
            e.tau_r = pick(sp, 'tau_r', unif(0.2, 0.5)); e.tau_f = pick(sp, 'tau_f', unif(1.5, 6));
            e.peak_abs = pick(sp, 'peak_abs', unif(60, 115)); e.amp = NaN;
            [V, e] = add_bump(V, t, e);
    end
    ev{end+1} = e;
end

% ---- optional small fast probe (keeps sub-ms cleft dynamics identifiable) --
if pick(forced, 'fast_probe', rand() < 0.1)
    n_modes = 3; per = logunif(0.5, 5, n_modes); ph = 2*pi*rand(1, n_modes); a = unif(0.2, 0.5) / n_modes;
    gate = 0.5 * (1 - cos(pi * min(t / 2, 1)));
    for m = 1:n_modes, V = V + gate .* a .* sin(2*pi*t/per(m) + ph(m)); end
end
V = min(max(V, -100), 120);

% ---- metadata: availability of the clamped cell at every onset ------------
hj = ord11_hj(V, dt);
meta = struct('seed', seed, 'rest_offset', base - Vrest, 'events', {ev});
for k = 1:numel(ev)
    i = max(1, round(ev{k}.t_on / dt) + 1);
    meta.events{k}.hj_on = hj(i);
    ic = i - 1 + find(V(i:end-1) < -40 & V(i+1:end) >= -40, 1);
    if isempty(ic), meta.events{k}.hj_cross = NaN; else, meta.events{k}.hj_cross = hj(ic); end
end
meta.hj_at_cross = cellfun(@(e) e.hj_cross, meta.events);
meta.event_times = cellfun(@(e) e.t_on, meta.events);
meta.hj_at_events = cellfun(@(e) e.hj_on, meta.events);
meta.event_types = cellfun(@(e) string(e.type), meta.events);
meta.event_phases = cellfun(@(e) string(e.phase), meta.events);
end

% ============================================================================
function [V, e] = add_ap(V, t, e, tpl, base)
tp = tpl.(e.template);
e.V_on = V(max(1, round(e.t_on / (t(2)-t(1))) + 1));
tw = tp.tt;
tw(1:tp.ipk) = tp.tt(1:tp.ipk) * e.rise_factor;
tw(tp.ipk+1:end) = tp.tt(tp.ipk) * e.rise_factor + (tp.tt(tp.ipk+1:end) - tp.tt(tp.ipk)) * e.apd_factor;
tw = tw - tw(1);                                                 % addition starts at t_on
add = interp1(tw, tp.V - tp.Vend, t - e.t_on, 'linear', 0);
add(t < e.t_on) = 0;
target_peak = base + e.peak_factor * (tp.Vpeak - tp.Vend);       % absolute peak wanted
[amax, ipk] = max(add);
s = (target_peak - V(ipk)) / amax;                               % scale so the sum peaks at target
s = max(s, 0.05);
V = V + s * add;
e.scale = s; e.t_peak = t(ipk);
e.apd90 = (tp.tt_peak - tp.tt(1)) * e.rise_factor + (tp.tt_rep90 - tp.tt_peak) * e.apd_factor;
end

function [V, e] = add_bump(V, t, e)
e.V_on = V(max(1, round(e.t_on / (t(2)-t(1))) + 1));
tau = t - e.t_on; g = zeros(size(t)); m = tau >= 0;
g(m) = (1 - exp(-tau(m) / e.tau_r)) .* exp(-tau(m) / e.tau_f);
[gmax, ipk] = max(g); g = g / gmax;
if isnan(e.peak_abs), A = e.amp; else, A = e.peak_abs - V(ipk); end
A = max(A, 2);
V = V + A * g;
e.scale = A; e.t_peak = t(ipk); e.apd90 = 0;
end

function v = pick(s, name, default)
if isfield(s, name), v = s.(name); else, v = default; end
end
function x = unif(a, b, n), if nargin < 3, n = 1; end, x = a + (b - a) * rand(1, n); end
function x = logunif(a, b, n), if nargin < 3, n = 1; end, x = exp(log(a) + (log(b) - log(a)) * rand(1, n)); end
function c = choose(opts, w), c = opts{find(rand() * sum(w) <= cumsum(w), 1)}; end
