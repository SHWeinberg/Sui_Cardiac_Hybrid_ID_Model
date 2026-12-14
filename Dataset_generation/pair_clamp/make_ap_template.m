function out_path = make_ap_template(src_mat, out_path)
%MAKE_AP_TEMPLATE  Single-beat BCL400 AP template for the pair clamp.
%
%   out_path = MAKE_AP_TEMPLATE(src_mat, out_path)
%
% The template is cut from the first beat (t = 0..400 ms, stimulus at 0, next
% one at 400) of the 10-cell BCL400_nb4 cable run of the same key, computed at
% DT_FACTOR 5 (src_mat = <cable_root>/N10/FEM<m>/<gj>/BCL400_nb4.mat).  The
% source must have stimuli at 0 and 400 ms and a save grid that hits 400 ms.
% The output has the variables of the archived recordings
% FEMDATA_<m>mat_<G>GJ_BCL_400.mat (-v7.3): phi, t_save (1 x Nt, 0.02 ms grid,
% 0..400 ms), Icleft and Iion in the orientation of the source (MATLAB order:
% phi Ncell x Nt, Icleft Nt x 2 x Ncell-1), plus source_mat.
% load_ap_templates reads phi and t_save only (cell 5 = normal, cell 1 = stim).
%
% The 400-ms cut matters: load_ap_templates takes the peak, the end value and
% the 90 % repolarisation crossing over the whole recording, so a longer
% recording gives different templates and therefore different clamp commands.
%
% Both arguments are required.  An existing out_path is never overwritten.  The
% file is saved under a unique temporary name in the output folder and then
% renamed, so a killed run leaves no truncated template behind.
if nargin < 2 || isempty(src_mat) || isempty(out_path)
    error("make_ap_template:args", "make_ap_template(src_mat, out_path): both arguments are required.");
end
if exist(out_path, "file"), error("Template exists, refusing to overwrite: %s", out_path); end
S = load(src_mat, "phi", "t_save", "Icleft", "Iion", "stim_times");
t = double(S.t_save(:)).';
keep = t <= 400 + 1e-9;
if abs(t(find(keep, 1, "last")) - 400) > 1e-9, error("Source grid does not hit t = 400 ms."); end
if numel(S.stim_times) < 2 || abs(S.stim_times(2) - 400) > 1e-9 || abs(S.stim_times(1)) > 1e-9
    error("Expected stimuli at 0 and 400 ms.");
end
% Orientation as loaded from the source (time is the long dimension).
phi = cut_time(S.phi, keep); Iion = cut_time(S.Iion, keep); Icleft = cut_time(S.Icleft, keep);
t_save = t(keep);
if any(~isfinite(phi), "all"), error("Non-finite phi in the template beat."); end
folder = fileparts(out_path);
if ~exist(folder, "dir"), mkdir(folder); end
source_mat = string(src_mat);
tmp_path = string(tempname(char(folder))) + ".mat";   % same folder: the rename is atomic
try
    save(tmp_path, "phi", "t_save", "Icleft", "Iion", "source_mat", "-v7.3");
    [ok, msg] = movefile(tmp_path, out_path);
    if ~ok, error("Rename failed: %s -> %s\n%s", tmp_path, out_path, msg); end
catch ME
    if exist(tmp_path, "file"), delete(tmp_path); end
    rethrow(ME);
end
fprintf("Wrote %s  (phi %s, t %g..%g, %d samples)\n", out_path, mat2str(size(phi)), t_save(1), t_save(end), numel(t_save));
end

function x = cut_time(x, keep)
% Slice x along its (unique) dimension of length numel(keep), any orientation.
dim = find(size(x) == numel(keep), 1);
if isempty(dim), error("No time dimension of length %d in an array of size %s.", numel(keep), mat2str(size(x))); end
idx = repmat({':'}, 1, ndims(x)); idx{dim} = keep;
x = x(idx{:});
end
