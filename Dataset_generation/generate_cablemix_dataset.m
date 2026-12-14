function generate_cablemix_dataset(mesh_idx, gj, step, opts)
%GENERATE_CABLEMIX_DATASET  FEM inputs of the cablemix dataset and CV references for one key (mesh, GJ).
%
%   generate_cablemix_dataset(mesh_idx, gj, step)
%   generate_cablemix_dataset(mesh_idx, gj, step, Name=Value, ...)
%
% Runs, with MATLAB only, every FEM simulation the FML part of the package
% reads for one key (mesh_idx in 1, 10, 16, 31, 37, 46; gj "strong" or "weak"):
%
%   step "cable"     the 62 free-running cable runs of tasks/cable_runs.txt
%                    (16 at 50 cells, 46 at 10 cells; main_cablemix)
%                    -> <cable_root>/N<N_CELLS>/FEM<m>/<gj>/<RUN_NAME>.mat
%   step "template"  the AP template of the pair clamp, for the keys marked n10
%                    in tasks/vc_keys.txt: the first 400 ms of the 10-cell
%                    BCL400_nb4 run (make_ap_template)
%                    -> <vc_root>/templates/FEMDATA_<m>mat_<G>GJ_BCL_400.mat
%                    Keys marked archived use a shipped recording instead
%                    (data/templates/, sha256 checked); nothing to do for them.
%   step "vc"        the 300 pair-clamp voltage-clamp cases (run_s1s2_pair_dataset)
%                    -> <vc_root>/FEM<m>/<gj>/FEM<m>_s1s2_pair_case_<id:06d>.mat
%   step "all"       cable, template and vc in this order, in one session
%
% and, as a separate step that "all" does not include, the CV reference of
% the CV-BCL curves of Numerical_simulation/:
%
%   step "cv_reference"  the 18 paced 50-cell runs of tasks/cv_reference.txt
%                    (BCL 1000 ... 200 ms, 5 beats each; run_cv_restitution)
%                    -> <cv_root>/<Strong|Weak>/FEM<m>/cv_BCL<BCL>.mat
%
% Every step skips outputs that already exist, so a rerun resumes.  All runs
% of the dataset use dt = 0.002 ms (DT_FACTOR 5), the mesh-derived cleft
% sub-step count and a 0.02 ms save grid.  Cost on one core: ~274 core-hours
% per key (50-cell runs ~139, 10-cell runs ~64, VC cases ~71); the longest run,
% the 50-cell BCL1000_nb3, takes ~19 h.  The cv_reference runs use the dual
% step of the time loop (0.002 ms in the first 50 ms after each beat onset,
% 0.02 ms for the rest of each cycle), CV cells 11 -> 41, the 0 mV crossing
% and dV/dt >= 10 mV/ms as capture rule, and save no traces (the settings of
% the published references, listed in tasks/cv_reference.txt).  Cost: 1.7 h
% (BCL 200) to 4.7 h (BCL 1000) per run, about 41-57 core-hours per key.
%
% Name=Value options
%   cable_root             root of the cable runs.  Default: env CABLE_ROOT,
%                          else $FML_WORK_DIR/fem/cable_runs.
%   vc_root                root of the VC cases and the generated templates.
%                          Default: env VC_ROOT, else $FML_WORK_DIR/fem/vc_cases.
%   cv_root                root of the CV references (step cv_reference).
%                          Default: env CV_ROOT, else $FML_WORK_DIR/fem/cv_reference.
%   mesh_dir               folder of FEMDATA_<m>.mat.  Default: env FEM_MESH_DIR,
%                          else <Dataset_generation>/data/meshes (shipped).
%   archived_template_dir  folder of the archived templates.  Default: env
%                          ARCHIVED_TEMPLATE_DIR, else <Dataset_generation>/data/templates
%                          (shipped).
%   template_mat           explicit template recording for the vc step; it
%                          bypasses the rule of tasks/vc_keys.txt and the sha256
%                          check (a warning says so).  Default: none.
%   runs                   data rows of the cable table to run.  Default: all 62.
%   cases                  VC case ids.  Default: 1:300.
%   cv_runs                data rows of tasks/cv_reference.txt to run (step
%                          cv_reference only).  Default: all 18.
%   slurm_array            true: run one slice selected by SLURM_ARRAY_TASK_ID = i.
%                          cable: row runs(i); vc: cases (i-1)*cases_per_task+1 ..
%                          i*cases_per_task (30 tasks cover the 300 cases);
%                          cv_reference: row cv_runs(i).  Only for the cable, vc
%                          and cv_reference steps.  Default: false.
%   cases_per_task         VC cases per array task.  Default: 10.
%   task_file              cable table.  Default: <Dataset_generation>/tasks/cable_runs.txt.
%   tmp_dir                local scratch for save-then-rename.  Default: env TMPDIR,
%                          else tempdir.  File names are unique per call.
%   check_only             true: validate the roots, the mesh, the task rows and
%                          the template (incl. sha256), print the plan, and stop;
%                          nothing is simulated or written.  Default: false.
%
% Paths: every root is made absolute against pwd at call time; the working
% directory is not changed.  cable_root, vc_root, cv_root and tmp_dir are
% refused (before any work) when they lie inside the code package, which holds
% code and the nine shipped inputs only.
%
% Errors: every selected cable run (cv_reference run) is attempted; failures
% are collected and raised together at the end (so matlab -batch exits
% non-zero).  A failing step stops "all" before the next step.  VC cases that
% validate_result rejects (commands steeper than 5000 mV/ms; deterministic,
% e.g. FEM16 weak case 82) are reported but do not fail the step.
%
% Examples (MATLAB)
%   addpath("<package>/Dataset_generation")
%   generate_cablemix_dataset(10, "strong", "all", ...
%       cable_root="/path/to/work/fem/cable_runs", vc_root="/path/to/work/fem/vc_cases")
%   generate_cablemix_dataset(1, "strong", "all", check_only=true)  % FML_WORK_DIR set
%   generate_cablemix_dataset(10, "strong", "vc", cases=1:15)
%   generate_cablemix_dataset(10, "strong", "cv_reference", cv_root="/path/to/work/fem/cv_reference", cv_runs=[7 18])
%
% Examples (shell; one key, everything, then a check of another key)
%   FML_WORK_DIR=/path/to/work matlab -nodisplay -nosplash -singleCompThread -batch \
%       "addpath('<package>/Dataset_generation'); generate_cablemix_dataset(10, 'strong', 'all')"
%   FML_WORK_DIR=/path/to/work matlab -nodisplay -nosplash -batch \
%       "addpath('<package>/Dataset_generation'); generate_cablemix_dataset(1, 'weak', 'all', 'check_only', true)"
%
% Slurm: Dataset_generation/run_dataset_generation.sh wraps this function (key
% selection, roots from FML_WORK_DIR, a private scratch and preferences folder
% per process, array passthrough).  One key as three dependent array jobs:
%   S=<package>/Dataset_generation/run_dataset_generation.sh
%   jc=$(sbatch --parsable --export=ALL,MESHES=10,GJS=strong,STEP=cable --array=1-62 \
%          -c 1 --mem=8G -t 36:00:00 -o "$FML_WORK_DIR/logs/fem_cable_%A_%a.out" --wrap "bash $S")
%   jt=$(sbatch --parsable --export=ALL,MESHES=10,GJS=strong,STEP=template \
%          --dependency=afterok:${jc}_18 -c 1 --mem=4G -t 00:10:00 \
%          -o "$FML_WORK_DIR/logs/fem_template_%j.out" --wrap "bash $S")
%   sbatch --export=ALL,MESHES=10,GJS=strong,STEP=vc --dependency=afterok:$jt --array=1-30 \
%          -c 1 --mem=4G -t 04:00:00 -o "$FML_WORK_DIR/logs/fem_vc_%A_%a.out" --wrap "bash $S"
% (cable row 18 is the 10-cell BCL400_nb4 run, the template source; the keys
% FEM1 strong, FEM1 weak and FEM46 strong need no template job).  The CV
% references of one key, one BCL per array element:
%   sbatch --export=ALL,MESHES=10,GJS=strong,STEP=cv_reference --array=1-18 -c 1 --mem=8G \
%          -t 06:00:00 -o "$FML_WORK_DIR/logs/fem_cv_%A_%a.out" --wrap "bash $S"
%
% See also MAIN_CABLEMIX, MAKE_AP_TEMPLATE, RUN_S1S2_PAIR_DATASET, RUN_CV_RESTITUTION.
arguments
    mesh_idx (1,1) double {mustBeMember(mesh_idx, [1, 10, 16, 31, 37, 46])}
    gj (1,1) string {mustBeMember(gj, ["strong", "weak"])}
    step (1,1) string {mustBeMember(step, ["cable", "template", "vc", "all", "cv_reference"])}
    opts.cable_root (1,1) string = ""
    opts.vc_root (1,1) string = ""
    opts.cv_root (1,1) string = ""
    opts.mesh_dir (1,1) string = ""
    opts.archived_template_dir (1,1) string = ""
    opts.template_mat (1,1) string = ""
    opts.runs double {mustBeInteger, mustBePositive}
    opts.cases double {mustBeInteger, mustBePositive} = 1:300
    opts.cv_runs double {mustBeInteger, mustBePositive}
    opts.slurm_array (1,1) logical = false
    opts.cases_per_task (1,1) double {mustBeInteger, mustBePositive} = 10
    opts.task_file (1,1) string = ""
    opts.tmp_dir (1,1) string = ""
    opts.check_only (1,1) logical = false
end

%% Package folders and MATLAB path
dg_root  = fileparts(mfilename("fullpath"));        % <package>/Dataset_generation
pkg_root = fileparts(dg_root);                      % <package>
for sub = ["main_function", "config", "topology", "models", "matrix", "simulation", "pair_clamp"]
    addpath(fullfile(dg_root, sub));
end
cwd = pwd;

gj = char(gj);
if step == "all"
    steps = ["cable", "template", "vc"];
else
    steps = step;
end
if opts.slurm_array && ~ismember(step, ["cable", "vc", "cv_reference"])
    error("generate_cablemix_dataset:slurm", ...
        "slurm_array applies to the cable, vc and cv_reference steps only (step '%s').", step);
end
need_cv = any(steps == "cv_reference");
if need_cv && isfield(opts, "runs")
    error("generate_cablemix_dataset:runs", ...
        "runs selects rows of the cable table; the cv_reference step takes cv_runs (rows of tasks/cv_reference.txt).");
end
if ~need_cv && isfield(opts, "cv_runs")
    error("generate_cablemix_dataset:runs", ...
        "cv_runs applies to the cv_reference step only (step '%s'; ""all"" does not include cv_reference).", step);
end

%% Roots: absolute, outside the package
pkg_canonical = canonical_path(pkg_root);
need_cable = any(ismember(steps, ["cable", "template"]));
need_vc    = any(ismember(steps, ["template", "vc"]));
cable_root = resolve_root(opts.cable_root, "cable_root", "CABLE_ROOT", ["fem", "cable_runs"], need_cable, cwd);
vc_root    = resolve_root(opts.vc_root, "vc_root", "VC_ROOT", ["fem", "vc_cases"], need_vc, cwd);
cv_root    = resolve_root(opts.cv_root, "cv_root", "CV_ROOT", ["fem", "cv_reference"], need_cv, cwd);
mesh_dir   = resolve_input(opts.mesh_dir, "FEM_MESH_DIR", fullfile(dg_root, "data", "meshes"), cwd);
archived_dir = resolve_input(opts.archived_template_dir, "ARCHIVED_TEMPLATE_DIR", ...
    fullfile(dg_root, "data", "templates"), cwd);
task_file  = resolve_input(opts.task_file, "", fullfile(dg_root, "tasks", "cable_runs.txt"), cwd);
if strlength(opts.tmp_dir) > 0
    tmp_dir = absolute_path(opts.tmp_dir, cwd);
else
    tmp_dir = getenv("TMPDIR");
    if isempty(tmp_dir) || ~isfolder(tmp_dir), tmp_dir = tempdir; end
    tmp_dir = absolute_path(tmp_dir, cwd);
end
if need_cable, check_outside_package(cable_root, "cable_root", pkg_canonical); end
if need_vc,    check_outside_package(vc_root, "vc_root", pkg_canonical); end
if need_cv,    check_outside_package(cv_root, "cv_root", pkg_canonical); end
check_outside_package(tmp_dir, "tmp_dir", pkg_canonical);

%% Inputs
mesh_file = fullfile(mesh_dir, sprintf("FEMDATA_%d.mat", mesh_idx));
if ~isfile(mesh_file)
    error("generate_cablemix_dataset:mesh", "Mesh file not found: %s (mesh_dir / FEM_MESH_DIR).", mesh_file);
end
if ~isfile(task_file)
    error("generate_cablemix_dataset:tasks", "Cable task table not found: %s", task_file);
end
rows = read_cable_table(task_file);
key  = read_vc_key(fullfile(dg_root, "tasks", "vc_keys.txt"), mesh_idx, gj);
if isfield(opts, "runs")
    runs = reshape(opts.runs, 1, []);
    if any(runs > numel(rows))
        error("generate_cablemix_dataset:runs", "runs must lie in 1..%d (the data rows of %s).", numel(rows), task_file);
    end
else
    runs = 1:numel(rows);
end
cv_task_file = fullfile(dg_root, "tasks", "cv_reference.txt");
cv_bcls = zeros(1, 0);
cv_runs = zeros(1, 0);
if need_cv
    if ~isfile(cv_task_file)
        error("generate_cablemix_dataset:tasks", "CV reference task table not found: %s", cv_task_file);
    end
    cv_bcls = read_cv_table(cv_task_file);
    if isfield(opts, "cv_runs")
        cv_runs = reshape(opts.cv_runs, 1, []);
        if any(cv_runs > numel(cv_bcls))
            error("generate_cablemix_dataset:cv_runs", "cv_runs must lie in 1..%d (the data rows of %s).", ...
                numel(cv_bcls), cv_task_file);
        end
    else
        cv_runs = 1:numel(cv_bcls);
    end
end
task_id = [];
if opts.slurm_array
    task_id = slurm_task_id();
end

%% Banner
ctx = struct();
ctx.mesh_idx = mesh_idx;   ctx.gj = gj;             ctx.steps = steps;
ctx.cable_root = cable_root; ctx.vc_root = vc_root;  ctx.mesh_dir = mesh_dir;
ctx.archived_dir = archived_dir; ctx.task_file = task_file; ctx.tmp_dir = tmp_dir;
ctx.rows = rows;           ctx.runs = runs;         ctx.cases = reshape(opts.cases, 1, []);
ctx.key = key;             ctx.template_mat = opts.template_mat;
ctx.slurm_array = opts.slurm_array; ctx.task_id = task_id; ctx.cases_per_task = opts.cases_per_task;
ctx.check_only = opts.check_only; ctx.cwd = cwd;
ctx.cv_root = cv_root;     ctx.cv_bcls = cv_bcls;   ctx.cv_runs = cv_runs;

fprintf("[%s] generate_cablemix_dataset FEM%d %s | step %s%s\n", ts(), mesh_idx, gj, step, ...
    tern(opts.check_only, " | CHECK ONLY: nothing is simulated or written", ""));
fprintf("  MATLAB          %s\n", version);
fprintf("  package         %s\n", pkg_root);
if need_cv
    cvs = cv_reference_settings();
    fprintf("  cv_root         %s\n", cv_root);
    fprintf("  mesh            %s\n", mesh_file);
    fprintf("  cv table        %s (%d BCLs, %d selected)\n", cv_task_file, numel(cv_bcls), numel(cv_runs));
    fprintf("  cv settings     %d cells, %d beats, DT_FACTOR %g (dual step), CV cells %d -> %d, " + ...
        "0 mV crossing, capture dV/dt >= %g mV/ms, no traces\n", cvs.n_cells, cvs.nbeats, cvs.dt_factor, ...
        cvs.cv_cells(1), cvs.cv_cells(2), cvs.dvdt_min);
else
    fprintf("  cable_root      %s\n", show_root(cable_root, need_cable));
    fprintf("  vc_root         %s\n", show_root(vc_root, need_vc));
    fprintf("  mesh            %s\n", mesh_file);
    fprintf("  task table      %s (%d runs, %d selected)\n", task_file, numel(rows), numel(runs));
    fprintf("  vc key          BASE_SEED %d, template %s\n", key.base_seed, key.template);
    fprintf("  archived tpl    %s\n", archived_dir);
end
fprintf("  tmp_dir         %s\n", tmp_dir);
if opts.slurm_array
    fprintf("  slurm array     task %d\n", task_id);
end

%% Steps
for st = steps
    switch st
        case "cable",    run_cable_step(ctx);
        case "template", run_template_step(ctx);
        case "vc",       run_vc_step(ctx);
        case "cv_reference", run_cv_reference_step(ctx);
    end
end
fprintf("[%s] generate_cablemix_dataset FEM%d %s | step %s finished%s\n", ts(), mesh_idx, gj, step, ...
    tern(opts.check_only, " (check only)", ""));
end


%% ------------------------------------------------------------------ steps
function run_cable_step(ctx)
sel = ctx.runs;
if ctx.slurm_array
    if ctx.task_id > numel(sel)
        error("generate_cablemix_dataset:slurm", ...
            "SLURM_ARRAY_TASK_ID=%d exceeds the %d selected cable runs.", ctx.task_id, numel(sel));
    end
    sel = sel(ctx.task_id);
end
fprintf("[%s] step cable: %d run(s)\n", ts(), numel(sel));
failures = strings(0, 1);
for r = sel
    row = ctx.rows(r);
    target = fullfile(ctx.cable_root, sprintf("N%d", row.n_cells), sprintf("FEM%d", ctx.mesh_idx), ...
        ctx.gj, row.run_name + ".mat");
    if ctx.check_only
        fprintf("  row %2d  %-40s -> %s [%s]\n", r, row.text, target, tern(isfile(target), "exists", "to run"));
        continue;
    end
    fprintf("[%s] cable row %d: %s\n", ts(), r, row.text);
    run = struct("mesh_idx", ctx.mesh_idx, "gj", ctx.gj, "n_cells", row.n_cells, ...
        "run_name", row.run_name, "bcl", row.bcl, "nbeats", row.nbeats, ...
        "stim_times", row.stim_times, "t_total", row.t_total, ...
        "dt_factor", 5, "dt_save_ms", 0.02, ...
        "cable_root", ctx.cable_root, "mesh_dir", ctx.mesh_dir, "tmp_dir", ctx.tmp_dir);
    try
        main_cablemix(run);
    catch ME
        failures(end + 1, 1) = sprintf("row %d (%s): %s", r, row.text, ME.message); %#ok<AGROW>
        fprintf("[%s] FAIL cable row %d\n%s\n", ts(), r, getReport(ME, "extended", "hyperlinks", "off"));
    end
end
if ~isempty(failures)
    error("generate_cablemix_dataset:cable", "%d of %d cable run(s) failed:\n%s", ...
        numel(failures), numel(sel), strjoin(failures.', newline));
end
end


function run_template_step(ctx)
name = template_name(ctx.mesh_idx, ctx.gj);
if ctx.key.template == "archived"
    fprintf("[%s] step template: FEM%d %s uses the archived template %s; nothing to do.\n", ...
        ts(), ctx.mesh_idx, ctx.gj, name);
    return;
end
src = fullfile(ctx.cable_root, "N10", sprintf("FEM%d", ctx.mesh_idx), ctx.gj, "BCL400_nb4.mat");
out = fullfile(ctx.vc_root, "templates", name);
row_no = find([ctx.rows.n_cells] == 10 & [ctx.rows.run_name] == "BCL400_nb4", 1);
if isempty(row_no)
    src_row = "the 10-cell BCL400_nb4 run";
else
    src_row = sprintf("cable row %d (%s)", row_no, ctx.rows(row_no).text);
end
if isfile(out)
    fprintf("[%s] step template: %s exists, skipped.\n", ts(), out);
    return;
end
if ~isfile(src)
    if ctx.check_only && ismember("cable", ctx.steps)
        fprintf("  template: %s <- first 400 ms of %s, made by %s in this call\n", out, src, src_row);
        return;
    end
    error("generate_cablemix_dataset:template", ...
        "Template source not found: %s.  It is %s: run the cable step first.", src, src_row);
end
if ctx.check_only
    fprintf("  template: %s <- first 400 ms of %s\n", out, src);
    return;
end
fprintf("[%s] step template: %s <- first 400 ms of %s\n", ts(), out, src);
make_ap_template(src, out);
end


function run_vc_step(ctx)
cases = ctx.cases;
if ctx.slurm_array
    i = ctx.task_id;  per = ctx.cases_per_task;
    cases = cases(((i - 1) * per + 1) : min(i * per, numel(cases)));
    if isempty(cases)
        fprintf("[%s] step vc: no case for SLURM_ARRAY_TASK_ID=%d (%d cases, %d per task) - nothing to do.\n", ...
            ts(), i, numel(ctx.cases), per);
        return;
    end
end
template_mat = resolve_template(ctx);
if ctx.check_only
    case_dir = fullfile(ctx.vc_root, sprintf("FEM%d", ctx.mesh_idx), ctx.gj);
    n_have = 0;
    for c = cases
        n_have = n_have + isfile(fullfile(case_dir, sprintf("FEM%d_s1s2_pair_case_%06d.mat", ctx.mesh_idx, c)));
    end
    fprintf("  vc: %d case(s) %s, %d already present in %s\n", numel(cases), format_ids(cases), n_have, case_dir);
    fprintf("      protocol seeds %d + id, template %s\n", ctx.key.base_seed, template_mat);
    return;
end
fprintf("[%s] step vc: %d case(s) %s\n", ts(), numel(cases), format_ids(cases));
s = run_s1s2_pair_dataset(struct("mesh_idx", ctx.mesh_idx, "gj", ctx.gj, ...
    "base_seed", ctx.key.base_seed, "template_mat", template_mat, "vc_root", ctx.vc_root, ...
    "case_ids", cases, "mesh_dir", ctx.mesh_dir, "tmp_dir", ctx.tmp_dir));
fprintf("[%s] step vc: written %s | skipped %s | rejected %s\n", ts(), ...
    format_ids(s.written), format_ids(s.skipped), format_ids(s.rejected));
if ~isempty(s.rejected)
    fprintf("  Rejected cases are logged above (FAIL); the slope-check rejections are deterministic.\n");
end
end


function run_cv_reference_step(ctx)
% The CV references: one run_cv_restitution run per selected row of tasks/cv_reference.txt.
sel = ctx.cv_runs;
if ctx.slurm_array
    if ctx.task_id > numel(sel)
        error("generate_cablemix_dataset:slurm", ...
            "SLURM_ARRAY_TASK_ID=%d exceeds the %d selected cv_reference runs.", ctx.task_id, numel(sel));
    end
    sel = sel(ctx.task_id);
end
fprintf("[%s] step cv_reference: %d run(s)\n", ts(), numel(sel));
failures = strings(0, 1);
for r = sel
    bcl = ctx.cv_bcls(r);
    target = fullfile(ctx.cv_root, gj_folder(ctx.gj), sprintf("FEM%d", ctx.mesh_idx), sprintf("cv_BCL%g.mat", bcl));
    if ctx.check_only
        fprintf("  row %2d  BCL %4g -> %s [%s]\n", r, bcl, target, tern(isfile(target), "exists", "to run"));
        continue;
    end
    fprintf("[%s] cv_reference row %d: BCL %g ms\n", ts(), r, bcl);
    run = cv_reference_settings();
    run.mesh_idx = ctx.mesh_idx;
    run.gj       = ctx.gj;
    run.bcl      = bcl;
    run.cv_root  = ctx.cv_root;
    run.mesh_dir = ctx.mesh_dir;
    run.tmp_dir  = ctx.tmp_dir;
    try
        run_cv_restitution(run);
    catch ME
        failures(end + 1, 1) = sprintf("row %d (BCL %g): %s", r, bcl, ME.message); %#ok<AGROW>
        fprintf("[%s] FAIL cv_reference row %d\n%s\n", ts(), r, getReport(ME, "extended", "hyperlinks", "off"));
    end
end
if ~isempty(failures)
    error("generate_cablemix_dataset:cv_reference", "%d of %d cv_reference run(s) failed:\n%s", ...
        numel(failures), numel(sel), strjoin(failures.', newline));
end
end


function s = cv_reference_settings()
% Fixed run_cv_restitution fields of every cv_reference run: the settings of the
% published references (tasks/cv_reference.txt).
s = struct("n_cells", 50, "nbeats", 5, "dt_factor", 5, "adaptive_dt", true, ...
    "cv_cells", [11 41], "dvdt_min", 10, "save_every", 1000000, "save_traces", false);
end


function template_mat = resolve_template(ctx)
% The AP template of the vc step: override, archived (sha256 checked) or n10.
name = template_name(ctx.mesh_idx, ctx.gj);
if strlength(ctx.template_mat) > 0
    template_mat = absolute_path(ctx.template_mat, ctx.cwd);
    warning("generate_cablemix_dataset:templateOverride", ...
        "template_mat=%s bypasses the template rule of tasks/vc_keys.txt and its sha256 check.", template_mat);
    if ~isfile(template_mat)
        error("generate_cablemix_dataset:template", "Template recording not found: %s", template_mat);
    end
elseif ctx.key.template == "archived"
    template_mat = fullfile(ctx.archived_dir, name);
    if ~isfile(template_mat)
        error("generate_cablemix_dataset:template", ...
            "Archived template not found: %s (archived_template_dir / ARCHIVED_TEMPLATE_DIR).", template_mat);
    end
    digest = file_sha256(template_mat);
    if ~strcmp(digest, ctx.key.sha256)
        error("generate_cablemix_dataset:sha256", ...
            "sha256 mismatch for the archived template %s: %s, expected %s (tasks/vc_keys.txt).", ...
            template_mat, digest, ctx.key.sha256);
    end
    fprintf("[%s] archived template %s: sha256 ok\n", ts(), template_mat);
else
    template_mat = fullfile(ctx.vc_root, "templates", name);
    if ~isfile(template_mat)
        if ctx.check_only && ismember("template", ctx.steps)
            return;                     % made by the template step of this call
        end
        error("generate_cablemix_dataset:template", ...
            "AP template not found: %s.  Run the template step first (it cuts the first 400 ms of " + ...
            "<cable_root>/N10/FEM%d/%s/BCL400_nb4.mat).", template_mat, ctx.mesh_idx, ctx.gj);
    end
end
end


%% ---------------------------------------------------------------- tables
function rows = read_cable_table(task_file)
% Data rows of the cable table: N_CELLS|RUN_NAME|BCL|NBEATS|STIM_TIMES|T_TOTAL.
% '#' lines and blank lines are skipped; STIM_TIMES is parsed with
% str2double(split(text, ",")).'
lines = splitlines(string(fileread(task_file)));
rows = struct("n_cells", {}, "run_name", {}, "bcl", {}, "nbeats", {}, ...
    "stim_times", {}, "t_total", {}, "text", {});
for k = 1:numel(lines)
    line = strtrim(lines(k));
    if strlength(line) == 0 || startsWith(line, "#"), continue; end
    f = strtrim(split(line, "|"));
    if numel(f) ~= 6
        error("generate_cablemix_dataset:tasks", "%s:%d: expected 6 fields " + ...
            "N_CELLS|RUN_NAME|BCL|NBEATS|STIM_TIMES|T_TOTAL, got '%s'.", task_file, k, line);
    end
    row.n_cells  = str2double(f(1));
    row.run_name = f(2);
    row.bcl      = number_or_empty(f(3));
    row.nbeats   = number_or_empty(f(4));
    row.stim_times = [];
    if strlength(f(5)) > 0
        row.stim_times = str2double(split(f(5), ",")).';
    end
    row.t_total = number_or_empty(f(6));
    row.text = line;
    bad = ~(isfinite(row.n_cells) && row.n_cells >= 2 && row.n_cells == round(row.n_cells)) ...
        || isempty(regexp(row.run_name, "^[-A-Za-z0-9_.]+$", "once")) ...
        || ~all(isfinite(row.bcl) & row.bcl > 0) ...
        || ~all(isfinite(row.nbeats) & row.nbeats >= 0 & row.nbeats == round(row.nbeats)) ...
        || ~all(isfinite(row.t_total) & row.t_total > 0) ...
        || any(~isfinite(row.stim_times)) || any(diff(row.stim_times) <= 0);
    if bad
        error("generate_cablemix_dataset:tasks", "%s:%d: malformed row '%s'.", task_file, k, line);
    end
    rows(end + 1) = row; %#ok<AGROW>
end
if isempty(rows)
    error("generate_cablemix_dataset:tasks", "%s has no data rows.", task_file);
end
end


function bcls = read_cv_table(task_file)
% Data rows of tasks/cv_reference.txt: one BCL in ms per row ('#' lines and
% blank lines are skipped); positive, distinct.
lines = splitlines(string(fileread(task_file)));
bcls = zeros(1, 0);
for k = 1:numel(lines)
    line = strtrim(lines(k));
    if strlength(line) == 0 || startsWith(line, "#"), continue; end
    b = str2double(line);
    if isempty(regexp(line, "^[0-9]+(\.[0-9]+)?$", "once")) || ~(isfinite(b) && b > 0)
        error("generate_cablemix_dataset:tasks", "%s:%d: expected one BCL in ms per row, got '%s'.", ...
            task_file, k, line);
    end
    bcls(end + 1) = b; %#ok<AGROW>
end
if isempty(bcls)
    error("generate_cablemix_dataset:tasks", "%s has no data rows.", task_file);
end
if numel(unique(bcls)) ~= numel(bcls)
    error("generate_cablemix_dataset:tasks", "%s lists a BCL twice.", task_file);
end
end


function x = number_or_empty(txt)
% [] for an empty field (the driver's default applies), else str2double.
if strlength(txt) == 0
    x = [];
else
    x = str2double(txt);
end
end


function key = read_vc_key(key_file, mesh_idx, gj)
% The row MESH|GJ|BASE_SEED|TEMPLATE|SHA256 of one key in tasks/vc_keys.txt.
lines = splitlines(string(fileread(key_file)));
key = [];
for k = 1:numel(lines)
    line = strtrim(lines(k));
    if strlength(line) == 0 || startsWith(line, "#"), continue; end
    f = strtrim(split(line, "|"));
    if numel(f) ~= 5
        error("generate_cablemix_dataset:keys", "%s:%d: expected MESH|GJ|BASE_SEED|TEMPLATE|SHA256, got '%s'.", ...
            key_file, k, line);
    end
    if str2double(f(1)) ~= mesh_idx || f(2) ~= string(gj), continue; end
    if ~isempty(key)
        error("generate_cablemix_dataset:keys", "%s lists FEM%d %s twice.", key_file, mesh_idx, gj);
    end
    key = struct("base_seed", str2double(f(3)), "template", f(4), "sha256", lower(f(5)));
    if ~(isfinite(key.base_seed) && key.base_seed == round(key.base_seed) && key.base_seed >= 0) ...
            || ~ismember(key.template, ["archived", "n10"]) ...
            || (key.template == "archived" && isempty(regexp(key.sha256, "^[0-9a-f]{64}$", "once")))
        error("generate_cablemix_dataset:keys", "%s:%d: malformed row '%s'.", key_file, k, line);
    end
end
if isempty(key)
    error("generate_cablemix_dataset:keys", "%s has no row for FEM%d %s.", key_file, mesh_idx, gj);
end
end


function name = template_name(mesh_idx, gj)
% FEMDATA_<m>mat_<G>GJ_BCL_400.mat, G = Strong | Weak (the name of every template).
name = sprintf("FEMDATA_%dmat_%sGJ_BCL_400.mat", mesh_idx, gj_folder(gj));
end


function G = gj_folder(gj)
% Strong | Weak: the GJ spelling of the template names and of the CV reference folders.
G = char(gj);
G(1) = upper(G(1));
end


%% ----------------------------------------------------------------- paths
function root = resolve_root(value, what, env_name, sub, needed, cwd)
% Output root: the argument, else $<env_name>, else $FML_WORK_DIR/<sub>.
% Blank counts as unset.  "" when it is not needed and nothing is set.
root = "";
if strlength(strtrim(value)) > 0
    root = absolute_path(value, cwd);
elseif strlength(strtrim(string(getenv(env_name)))) > 0
    root = absolute_path(getenv(env_name), cwd);
elseif strlength(strtrim(string(getenv("FML_WORK_DIR")))) > 0
    root = absolute_path(fullfile(getenv("FML_WORK_DIR"), sub{:}), cwd);
elseif needed
    error("generate_cablemix_dataset:root", ...
        "%s is not set: pass %s=..., or set %s, or set FML_WORK_DIR (then %s = $FML_WORK_DIR/%s).", ...
        what, what, env_name, env_name, strjoin(sub, "/"));
end
end


function p = resolve_input(value, env_name, default_path, cwd)
% Input path: the argument, else $<env_name> (when env_name is given), else the default.
if strlength(strtrim(value)) > 0
    p = absolute_path(value, cwd);
elseif strlength(env_name) > 0 && strlength(strtrim(string(getenv(env_name)))) > 0
    p = absolute_path(getenv(env_name), cwd);
else
    p = absolute_path(default_path, cwd);
end
end


function p = absolute_path(p, cwd)
% Absolute, lexically normalised spelling of p (symlinks kept, like
% realpath -m -s and os.path.abspath).  Relative paths are taken against cwd.
p = char(p);
home = getenv("HOME");
if ~isempty(home) && (strcmp(p, "~") || startsWith(p, "~/"))
    p = [home, p(2:end)];
end
if ispc
    if isempty(regexp(p, "^([A-Za-z]:[\\/]|[\\/]{2})", "once"))
        p = fullfile(cwd, p);
    end
    return;
end
if ~startsWith(p, "/")
    p = [char(cwd), '/', p];
end
parts = strsplit(p, "/");
kept = {};
for k = 1:numel(parts)
    s = parts{k};
    if isempty(s) || strcmp(s, ".")
        continue;
    elseif strcmp(s, "..")
        if ~isempty(kept), kept(end) = []; end
    else
        kept{end + 1} = s; %#ok<AGROW>
    end
end
p = ['/', strjoin(kept, '/')];
end


function c = canonical_path(p)
% Canonical path (symlinks resolved, also below a not-yet-existing tail) via
% java.io.File.getCanonicalPath; without a JVM, the plain absolute path.
c = char(p);
if usejava("jvm")
    c = char(java.io.File(c).getCanonicalPath());
end
end


function check_outside_package(p, what, pkg_canonical)
% Refuse an output folder whose canonical path is the package or lies in it.
c = canonical_path(p);
if strcmp(c, pkg_canonical) || startsWith(c, [pkg_canonical, filesep])
    error("generate_cablemix_dataset:insidePackage", ...
        "%s = %s resolves to %s, inside the code package %s.  Choose a folder outside the package: " + ...
        "it holds code and the shipped inputs only, never generated data.", what, p, c, pkg_canonical);
end
end


function txt = show_root(root, needed)
if strlength(root) == 0
    txt = "(not needed by this step)";
elseif needed
    txt = root;
else
    txt = root + "  (not needed by this step)";
end
end


%% ----------------------------------------------------------------- misc
function hex = file_sha256(path)
% sha256 of a file (java.security.MessageDigest, streamed in 8 MiB blocks).
if ~usejava("jvm")
    error("generate_cablemix_dataset:jvm", ...
        "The sha256 check of the archived templates needs MATLAB's Java (do not start MATLAB with -nojvm).");
end
md = java.security.MessageDigest.getInstance("SHA-256");
fid = fopen(path, "r");
if fid < 0, error("generate_cablemix_dataset:sha256", "Cannot open %s", path); end
closer = onCleanup(@() fclose(fid));
while true
    block = fread(fid, 8 * 2^20, "*uint8");
    if isempty(block), break; end
    md.update(typecast(block, "int8"));
end
digest = typecast(int8(md.digest()), "uint8");
hex = lower(reshape(dec2hex(digest, 2).', 1, []));
end


function i = slurm_task_id()
txt = strtrim(getenv("SLURM_ARRAY_TASK_ID"));
i = str2double(txt);
if isempty(txt) || ~isfinite(i) || i < 1 || i ~= round(i)
    error("generate_cablemix_dataset:slurm", ...
        "slurm_array=true needs SLURM_ARRAY_TASK_ID = a positive integer (got '%s').", txt);
end
end


function txt = format_ids(ids)
% Compact id list: "1-10, 15, 17-20"; "none" when empty.
if isempty(ids), txt = "none"; return; end
ids = sort(ids(:)).';
parts = strings(0, 1);
first = ids(1); last = ids(1);
for v = [ids(2:end), NaN]
    if v == last + 1
        last = v;
        continue;
    end
    if first == last
        parts(end + 1, 1) = sprintf("%d", first); %#ok<AGROW>
    else
        parts(end + 1, 1) = sprintf("%d-%d", first, last); %#ok<AGROW>
    end
    first = v; last = v;
end
txt = strjoin(parts.', ", ");
end


function out = tern(cond, a, b)
if cond, out = a; else, out = b; end
end


function s = ts()
s = char(datetime("now", "Format", "yyyy-MM-dd HH:mm:ss"));
end
