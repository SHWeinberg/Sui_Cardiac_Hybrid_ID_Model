function [nsplit, info] = cleft_substep_count(cfg, dt, safety, nsplit_floor)
%CLEFT_SUBSTEP_COUNT Sub-steps needed to keep the cleft update stable.
%
%   [nsplit, info] = CLEFT_SUBSTEP_COUNT(cfg, dt) returns how many
%   sub-steps the cleft concentration update needs at voltage step dt for
%   the meshes named by cfg.mesh_files (read from cfg.mesh_folder, default
%   <Dataset_generation>/data/meshes), so that cfg.dtS = dt/nsplit stays
%   inside the explicit-Euler stability region of the stiffest mesh.
%
%   The time loops advance the cleft concentrations with forward Euler:
%
%       dS_i/dt = (Idisc_i - Iout_i) * 1e6 / (z F Vol_i)
%       Iout_i  = sum_j Gc_ij (dphi_ij - Erev_ij) + Gb_i (phi_i - Ebulk_i)
%       Erev_ij = (RTF/z) ln(c_j/c_i),  Ebulk_i = (RTF/z) ln(c_b/c_i)
%
%   so the diagonal of the concentration Jacobian is
%
%       a_i = (RTF * 1e6) / (z^2 F c_i Vol_i) * (sum_j Gc_ij + Gb_i) / 4
%
%   and forward Euler requires dtS * max_i a_i < 2.
%
%   The estimate uses the bulk concentrations; cleft Ca2+ depletion during
%   activity tightens the true limit, so SAFETY defaults to 4.  NSPLIT_FLOOR
%   defaults to 5, the cfg.dtS = cfg.dt/5 of default_config.m.
%
%   INFO fields: a_max_per_ms (max_i a_i, 1/ms), dtS_max_ms (2/a_max),
%   dtS_ms (dt/nsplit), safety, nsplit_floor and unstable_at_dtS_equal_dt
%   (dt >= dtS_max: nsplit = 1, i.e. dtS = dt, would be unstable).
%
%   See also DEFAULT_CONFIG, ASSEMBLE_GRAPH_NETWORK.

if nargin < 3 || isempty(safety),       safety = 4.0; end
if nargin < 4 || isempty(nsplit_floor), nsplit_floor = 5; end
if dt <= 0
    error("cleft_substep_count:dt", "dt must be positive.");
end

mesh_files = string(cfg.mesh_files);
data_folder = cleft_mesh_folder(cfg);

a_max = 0;
for k = 1:numel(mesh_files)
    path = fullfile(data_folder, char(mesh_files(k)));
    if ~exist(path, "file")
        error("cleft_substep_count:mesh", "Mesh file not found: %s", path);
    end
    loaded = load(path, "FEM_data");
    a_max = max(a_max, mesh_stiffness(loaded.FEM_data, cfg));
end

dtS_max = 2 / a_max;
nsplit = max(nsplit_floor, ceil(dt / (dtS_max / safety)));

info = struct( ...
    "a_max_per_ms", a_max, ...
    "dtS_max_ms", dtS_max, ...
    "dtS_ms", dt / nsplit, ...
    "safety", safety, ...
    "nsplit_floor", nsplit_floor, ...
    "unstable_at_dtS_equal_dt", dt >= dtS_max);
end


function a_max = mesh_stiffness(FEM, cfg)
Gc = cfg.f_cleft * FEM.cleft_adjacency_matrix / cfg.rho_ext;
Gb = cfg.f_bulk * FEM.bulk_adjacency_matrix(:) / cfg.rho_ext;
vol = cfg.fVol * FEM.partition_volume(:);
if any(vol <= 0)
    error("cleft_substep_count:volume", ...
          "partition_volume must be strictly positive.");
end

RTF = cfg.R * cfg.Temp / cfg.F;
bulk = [cfg.Na_b; cfg.K_b; cfg.Ca_b; cfg.A_b];
z = [1; 1; 2; -1];

% Gc_species = mesh.Gc/4 and Gb_species = mesh.Gb/4 in the time loop.
gsum = (sum(Gc, 2) + Gb) / 4;
geom = (RTF * 1e6) * gsum ./ (cfg.F * vol);

a_max = 0;
for ion = 1:4
    if cfg.clamp_flag(ion)
        continue;   % A clamped species is not integrated at all.
    end
    a_max = max(a_max, max(geom / (z(ion)^2 * bulk(ion))));
end
end


function folder = cleft_mesh_folder(cfg)
if isfield(cfg, "mesh_folder") && strlength(string(cfg.mesh_folder)) > 0
    folder = char(cfg.mesh_folder);
    return;
end
config_folder = fileparts(mfilename("fullpath"));
folder = fullfile(fileparts(config_folder), "data", "meshes");
end
