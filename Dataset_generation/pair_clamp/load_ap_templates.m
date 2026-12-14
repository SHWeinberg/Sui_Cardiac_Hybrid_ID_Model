function tpl = load_ap_templates(mat_path)
%LOAD_AP_TEMPLATES Two AP shapes from a FEM cable recording (v7.3 mat with phi and t_save).
%  tpl.normal = mid-cable cell 5, tpl.stim = stimulated cell 1 (with overshoot).
%  Each template holds tt (ms, 0 at the first -40 mV up-crossing, starting 3 ms
%  before it), V (mV), ipk, Vpeak, tt_peak, Vend (last value) and tt_rep90
%  (time of 90 % repolarisation from Vpeak towards Vend).
S = load(mat_path, 'phi', 't_save');
phi = S.phi; if size(phi,1) > size(phi,2), phi = phi.'; end   % Ncell x Nt
t = double(S.t_save(:)).';
tpl.normal = make_template(t, phi(5,:));
tpl.stim   = make_template(t, phi(1,:));
end

function tp = make_template(t, v)
%MAKE_TEMPLATE AP shape of trace v from 3 ms before its first upstroke to the end.
iu = find(v(1:end-1) < -40 & v(2:end) >= -40, 1);        % first upstroke
i0 = find(t >= t(iu) - 3, 1);                              % keep a 3 ms foot
tt = t(i0:end) - t(iu); V = v(i0:end);
[~, ipk] = max(V);
Vend = V(end);
i90 = ipk - 1 + find(V(ipk:end) <= Vend + 0.1*(V(ipk) - Vend), 1);
tp = struct('tt', tt, 'V', V, 'ipk', ipk, 'Vend', Vend, 'Vpeak', V(ipk), ...
            'tt_peak', tt(ipk), 'tt_rep90', tt(i90));
end
