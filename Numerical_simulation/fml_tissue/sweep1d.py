"""1-D studies: many cable runs in parallel, one pinned core per run, resumable; the report at the end.

    python Numerical_simulation/numsim.py sweep1d --out-dir DIR                         # the example study
    python Numerical_simulation/numsim.py sweep1d --nbeats 1 --n-cells 10 --out-dir DIR # a short example
    python Numerical_simulation/numsim.py sweep1d --mesh 1 31 --gj strong weak --bcl 400 200 --scheme explicit \\
        --out-dir DIR
    python Numerical_simulation/numsim.py sweep1d --study paper --out-dir DIR           # everything of the paper

Studies (the run settings are those of run1d: implicit scheme, h 0.005 ms, H 0.02 ms, tolerance 1e-3 mV, ...):

    example  (default) the key --mesh (1) x --gj (weak) at --bcl (400) ms, 5 beats, 50 cells, the maps --dataset
             cablemix120_hj --memlen 50 --seeds "1 2 3 4 5", --scheme implicit; every run also writes traces.png.  The
             protocol options (--mesh --gj --dataset --memlen --seeds --bcl --nbeats --n-cells --save-every-ms
             --scheme) change the example only; several meshes, classes or BCLs run every combination.  The
             example has no reference: no run is compared with the reference cable runs or the reference CV
             (--cable-root and --cv-reference are refused, exit status 2).
    cv_bcl   the CV-BCL curves of the paper: 12 keys (meshes 1 10 16 31 37 46 x strong / weak) x 18 BCLs (1000,
             900, ..., 300, 290, ..., 200 ms), 5 beats, 50 cells, cablemix120_hj with 1 ms memory (M = 50), seeds
             1-5: 216 runs, about 27 core-hours.
    memory   the memory study of the FEM1 maps: strong / weak x V + h*j (cablemix120_hj) and V only (cablemix120)
             x memory 0.24, 0.5, 1 ms (M = 12, 25, 50) x BCL 400 and 200 ms, seeds 1-5: 24 runs (4 of them are
             cv_bcl runs).
    paper    cv_bcl and memory together: 236 runs, about 30 core-hours.
The fixed studies refuse the protocol options (exit status 2).

Layout: <out-dir>/<dataset>_nm<M>/<ensemble stem>/N<n>/BCL<b>_nb<k>/ (summary.json, simulation.npz, run.log
[, traces.png]) with the log of the run next to it (BCL<b>_nb<k>.log); the ensemble stem is ens_FEM<m>_<gj> for
seeds 1-5, else ens_FEM<m>_<gj>_seeds<k1>-<k2>-... (FML/config.py ensemble_stem).  The report goes to
<out-dir>/report/ (numsim.py report1d).

Parallel runs: every run is a child process ``numsim.py --cpus <core> run1d ...`` pinned to its own core of this
process's CPU set (one XLA thread pool per core; OMP_NUM_THREADS=1 and single-threaded XLA flags), longest runs
first.  --jobs (default: the cores of the CPU set under Slurm, else at most 8) is also capped by the task limit of
the process's cgroup (pids.max), as each run starts about 13 threads (on Linux).  The CPU set comes from
numsim.allowed_cores (os.sched_getaffinity on Linux, the process affinity mask on Windows).

Resume: a run is skipped when its summary.json says ok or diverged, its settings, members and member SHA-256 equal
the plan and its run.log (example runs: also traces.png) exists; a run that lacks one of these files, a failed run
and a run with an unreadable summary.json are started again; a finished run with other settings is refused before
anything starts (exit status 2) unless --overwrite.

Exit status: 0 every run finished (ok or diverged), 1 a run failed, 2 configuration error, 3 manifest mismatch.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

from fml_tissue import paths, run1d
from fml_tissue.paths import ConfigError

NS_ROOT = paths.NUMSIM_ROOT
STUDIES = ("example", "cv_bcl", "memory", "paper")
CV_BCL_BCLS = (1000, 900, 800, 700, 600, 500, 400, 300, 290, 280, 270, 260, 250, 240, 230, 220, 210, 200)
MESHES = (1, 10, 16, 31, 37, 46)
GJS = ("strong", "weak")
MEMORY_LENGTHS = (12, 25, 50)
MEMORY_DATASETS = ("cablemix120_hj", "cablemix120")
EXAMPLE = dict(mesh=(1,), gj=("weak",), dataset="cablemix120_hj", memlen=50, seeds="1 2 3 4 5", bcl=(400.0,),
               nbeats=5, n_cells=50, save_every_ms="auto", scheme="implicit")
PROTOCOL_OPTIONS = ("mesh", "gj", "dataset", "memlen", "seeds", "bcl", "nbeats", "n_cells", "save_every_ms", "scheme")
CHILD_ENV = {"OMP_NUM_THREADS": "1", "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
             "JAX_PLATFORMS": "cpu", "PYTHONDONTWRITEBYTECODE": "1"}
THREADS_PER_RUN = 16          # a pinned run starts about 13 threads


@dataclass(frozen=True)
class RunSpec:
    """One planned cable run (the options sweep1d passes to run1d)."""
    mesh: int
    gj: str
    dataset: str
    memlen: int
    seeds: tuple
    n_cells: int
    bcl: float
    nbeats: int
    save_every_ms: float
    scheme: str
    figures: bool = False

    def folder(self, root) -> Path:
        return (Path(root) / paths.run_group(self.dataset, self.memlen) / paths.stem(self.mesh, self.gj, self.seeds)
                / f"N{self.n_cells}" / f"BCL{self.bcl:g}_nb{self.nbeats}")

    def args(self, models: str) -> list[str]:
        """The run1d options of this run (everything that selects maps or changes the result is given)."""
        return ["--mesh", str(self.mesh), "--gj", self.gj, "--dataset", self.dataset, "--memlen", str(self.memlen),
                "--seeds", ",".join(map(str, self.seeds)), "--models", models, "--n-cells", str(self.n_cells),
                "--bcl", f"{self.bcl:g}", "--nbeats", str(self.nbeats), "--save-every-ms", f"{self.save_every_ms:g}",
                "--scheme", self.scheme]

    @property
    def cost(self) -> float:
        return self.n_cells * self.bcl * self.nbeats


def _six_digits(value: float, option: str) -> float:
    """``value`` unchanged; ConfigError when its 6-digit spelling (%g: the run folder BCL<b> and the run1d option)
    is another number, so that a run never uses another value than the one given."""
    if math.isfinite(value) and float(f"{value:g}") != value:
        raise ConfigError(f"{option} takes at most 6 significant digits, got {run1d.num_text(value)} (the run "
                          f"would use {value:g})")
    return value


def _spec(mesh, gj, dataset, memlen, seeds, n_cells, bcl, nbeats, save_every, scheme, figures=False) -> RunSpec:
    seeds = tuple(paths.resolve_seeds(seeds))
    bcl = _six_digits(float(bcl), "--bcl")
    if str(save_every).strip().lower() == "auto":
        save = run1d.save_every_auto(bcl)
    else:
        try:
            save = float(save_every)
        except ValueError:
            raise ConfigError(f"--save-every-ms must be auto or a number of ms, got {save_every!r}") from None
        _six_digits(save, "--save-every-ms")
    return RunSpec(int(mesh), gj, dataset, int(memlen), seeds, int(n_cells), bcl, int(nbeats), save, scheme, figures)


def plan_study(study: str, protocol: dict | None = None) -> list[RunSpec]:
    """The runs of a study, longest first, each folder once.  ``protocol``: the example's options (None = the
    defaults); the fixed studies take none."""
    cfg = paths.fml_config
    if study not in STUDIES:
        raise ConfigError(f"study must be one of {', '.join(STUDIES)}, got {study!r}")
    given = {k: v for k, v in (protocol or {}).items() if v is not None}
    if study != "example" and given:
        raise ConfigError(f"the {study} study has fixed settings; the options "
                          f"{', '.join('--' + k.replace('_', '-') for k in given)} change the example only")
    specs = []
    if study == "example":
        p = dict(EXAMPLE, **given)
        if p["dataset"] not in cfg.TRAIN_DATASETS:
            raise ConfigError(f"--dataset must be one of {cfg.TRAIN_DATASETS}, got {p['dataset']!r}")
        if p["scheme"] not in run1d.SCHEMES:
            raise ConfigError(f"--scheme must be one of {run1d.SCHEMES}, got {p['scheme']!r}")
        for m in p["mesh"]:
            for g in p["gj"]:
                for b in p["bcl"]:
                    specs.append(_spec(m, g, p["dataset"], p["memlen"], p["seeds"], p["n_cells"], b, p["nbeats"],
                                       p["save_every_ms"], p["scheme"], figures=True))
    if study in ("cv_bcl", "paper"):
        for m in MESHES:
            for g in GJS:
                for b in CV_BCL_BCLS:
                    specs.append(_spec(m, g, "cablemix120_hj", 50, "1 2 3 4 5", 50, b, 5, "auto", "implicit"))
    if study in ("memory", "paper"):
        for g in GJS:
            for ds in MEMORY_DATASETS:
                for nm in MEMORY_LENGTHS:
                    for b in (400, 200):
                        specs.append(_spec(1, g, ds, nm, "1 2 3 4 5", 50, b, 5, 0.02, "implicit"))
    unique = {}
    for s in specs:                                         # cv_bcl and memory share the FEM1 1 ms runs
        key = s.folder(".")
        if key in unique and replace(unique[key], figures=False) != replace(s, figures=False):
            raise ConfigError(f"two runs of the {study} study want {key} with different settings")
        unique[key] = s if key not in unique else replace(s, figures=unique[key].figures or s.figures)
    return sorted(unique.values(), key=lambda s: -s.cost)                 # stable: longest first


def check_reference_options(study: str, cable_root=None, cv_reference=None) -> None:
    """ConfigError when a reference is given to the example study (``study`` example compares nothing)."""
    given = [opt for opt, value in (("--cable-root", cable_root), ("--cv-reference", cv_reference))
             if value is not None]
    if study == "example" and given:
        raise ConfigError(f"{' and '.join(given)}: the example study (--study example) has no reference comparison; "
                          "the reference cable runs and the reference CV belong to the studies cv_bcl, memory and "
                          "paper")


# --------------------------------------------------------------------------- CPU set, task limit
def pids_headroom() -> int | None:
    """Smallest pids.max - pids.current over this process's cgroup and its parents (None when not readable)."""
    try:
        rel = [ln.split(":", 2)[2] for ln in Path("/proc/self/cgroup").read_text().splitlines()
               if ln.startswith("0::")][0].strip()
    except (OSError, IndexError):
        return None
    root = Path("/sys/fs/cgroup")
    cur = root / rel.lstrip("/")
    best = None
    while True:
        try:
            mx = (cur / "pids.max").read_text().strip()
            if mx != "max":
                room = int(mx) - int((cur / "pids.current").read_text().strip())
                best = room if best is None else min(best, room)
        except (OSError, ValueError):
            pass
        if cur == root or cur.parent == cur:
            break
        cur = cur.parent
    return best


def choose_jobs(requested: int | None, n_runs: int, cores: list[int], log=print) -> int:
    """Runs in parallel: --jobs, else all cores of the CPU set under Slurm or at most 8 elsewhere; never more than
    the cores (each run owns one) and the cgroup's task headroom allows."""
    if n_runs == 0:
        return 0
    if requested is not None:
        if requested < 1:
            raise ConfigError(f"--jobs must be at least 1, got {requested}")
        jobs = requested
        if jobs > len(cores):
            log(f"WARNING: --jobs {jobs} > {len(cores)} cores available to this process; using {len(cores)} "
                "(every run owns one core)")
            jobs = len(cores)
    else:
        jobs = len(cores) if os.environ.get("SLURM_JOB_ID") else min(8, len(cores))
    jobs = min(jobs, n_runs)
    room = pids_headroom()
    if room is not None:
        cap = max(1, (room - 50) // THREADS_PER_RUN)
        if jobs > cap:
            log(f"WARNING: the task limit of this process's cgroup leaves room for {room} more tasks; each run "
                f"starts about 13 threads, so at most {cap} runs in parallel (asked for {jobs})")
            jobs = cap
    return jobs


# --------------------------------------------------------------------------- plan and resume
def plan_runs(specs: list[RunSpec], out_root: Path, models: str, overwrite: bool):
    """(todo [(spec, folder, child args, reason)], done [(spec, folder)], stale [(folder, differences)]).

    The runs with figures (the example's) draw traces.png without a reference (run1d --no-reference)."""
    from fml_tissue import networks

    parser = run1d.build_parser()
    sha_cache = {}
    todo, done, stale = [], [], []
    for spec in specs:
        folder = spec.folder(out_root)
        args = spec.args(models) + (["--figures", "--no-reference"] if spec.figures else [])
        plan = run1d.resolve(parser.parse_args(args))
        for f in plan["files"]:                         # every member against its training manifest, before any run
            if f not in sha_cache:
                rec = networks.checkpoint_manifest(f, plan["mesh"], plan["gj"], plan["inputs"])
                sha_cache[f] = run1d.sha256_of(f)
                if rec["manifest_sha256"] is not None and rec["manifest_sha256"] != sha_cache[f]:
                    raise networks.ManifestMismatch(f"checkpoint {f}: SHA-256 {sha_cache[f]} differs from "
                                                    f"{rec['manifest_sha256']} recorded in {rec['manifest']}")
        expected = run1d.expected_settings(plan, [sha_cache[f] for f in plan["files"]])
        summary_path = folder / "summary.json"
        if not summary_path.exists():
            todo.append((spec, folder, args, "new"))
            continue
        try:
            summary = json.loads(summary_path.read_text())
        except (OSError, ValueError):
            todo.append((spec, folder, args + ["--overwrite"], "unreadable summary"))
            continue
        if summary.get("status") not in ("ok", "diverged"):
            todo.append((spec, folder, args + ["--overwrite"], f"status {summary.get('status')}"))
            continue
        diff = run1d.settings_differences(summary, expected)
        if not diff:
            wanted = ("run.log", "traces.png") if spec.figures else ("run.log",)
            missing = [name for name in wanted if not (folder / name).is_file()]
            if missing:
                todo.append((spec, folder, args + ["--overwrite"], "missing " + ", ".join(missing)))
            else:
                done.append((spec, folder))
        elif overwrite:
            todo.append((spec, folder, args + ["--overwrite"], "other settings, --overwrite"))
        else:
            stale.append((folder, diff))
    return todo, done, stale


def run_children(todo, cores: list[int], log=print) -> dict:
    """Start the runs, one per core of ``cores``; returns {folder: exit status}."""
    env = dict(os.environ, **CHILD_ENV)
    running, free, results = {}, list(cores), {}
    queue = list(todo)
    numsim = str(NS_ROOT / "numsim.py")
    t0 = time.perf_counter()
    try:
        while queue or running:
            while queue and free:
                core = free.pop(0)
                spec, folder, args, reason = queue.pop(0)
                folder.parent.mkdir(parents=True, exist_ok=True)
                cmd = [sys.executable, numsim, "--cpus", str(core), "run1d"] + args + ["--out", str(folder)]
                logf = open(str(folder) + ".log", "w")
                job = f" job {os.environ['SLURM_JOB_ID']}" if os.environ.get("SLURM_JOB_ID") else ""
                logf.write(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} host {socket.gethostname()}{job} "
                           f"core {core} ({reason})\n{' '.join(cmd)}\n")
                logf.flush()
                p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
                running[p] = (core, folder, logf, time.perf_counter())
                log(f"[start] {folder} on core {core} (pid {p.pid}, {reason})")
            time.sleep(0.5)
            for p in list(running):
                rc = p.poll()
                if rc is None:
                    continue
                core, folder, logf, ts = running.pop(p)
                logf.close()
                free.append(core)
                results[folder] = rc
                state = {0: "ok", 4: "diverged"}.get(rc, f"FAILED (exit {rc})")
                log(f"[done ] {folder}: {state} after {time.perf_counter() - ts:.0f} s "
                    f"({len(results)}/{len(todo)}, {time.perf_counter() - t0:.0f} s)")
                if rc not in (0, 4):
                    tail = Path(str(folder) + ".log").read_text(errors="replace").splitlines()[-12:]
                    log("\n".join("    " + t for t in tail))
    except BaseException:
        for p in running:
            p.terminate()
        for p in running:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
        raise
    return results


# --------------------------------------------------------------------------- command line
def add_protocol_args(ap) -> None:
    cfg = paths.fml_config
    g = ap.add_argument_group("example protocol (--study example only; defaults: the example study)")
    g.add_argument("--mesh", type=int, nargs="+", choices=cfg.MESHES, default=None, help="meshes (default 1)")
    g.add_argument("--gj", nargs="+", choices=cfg.GJS, default=None,
                   help="gap-junction classes (default weak = Reduced GJ)")
    g.add_argument("--dataset", choices=cfg.TRAIN_DATASETS, default=None, help="maps' data set (cablemix120_hj)")
    g.add_argument("--memlen", type=int, default=None, help="memory length M (default 50)")
    g.add_argument("--seeds", default=None, help="members: seeds, e.g. '1 2 3' or 1 (default 1 2 3 4 5)")
    g.add_argument("--bcl", type=float, nargs="+", default=None,
                   help="BCLs in ms (default 400; at least 50, at most 6 significant digits, BCL x beats a whole "
                        "number of ms)")
    g.add_argument("--nbeats", type=int, default=None, help="beats (default 5)")
    g.add_argument("--n-cells", type=int, default=None, help="cells (default 50)")
    g.add_argument("--save-every-ms", default=None, help="auto (default) or a positive multiple of 0.02 ms")
    g.add_argument("--scheme", choices=run1d.SCHEMES, default=None,
                   help="implicit (default; macro-endpoint solve) or explicit (one predictor-corrector pass per "
                        "macro step)")


def protocol_of(a) -> dict:
    return {k: getattr(a, k, None) for k in PROTOCOL_OPTIONS}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="numsim.py sweep1d", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", choices=STUDIES, default="example",
                    help="example (default; no reference), cv_bcl, memory, paper")
    add_protocol_args(ap)
    ap.add_argument("--models", choices=("shipped", "work"), default="shipped",
                    help="shipped = <package>/models (default, read only); work = FML_MODEL_DIR")
    ap.add_argument("--jobs", type=int, default=None,
                    help="runs in parallel, one core each (default: all cores of the CPU set under Slurm, else at "
                         "most 8)")
    ap.add_argument("--out-dir", required=True, help="output folder of the study")
    ap.add_argument("--overwrite", action="store_true", help="rerun finished runs whose settings differ")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    ap.add_argument("--no-report", action="store_true", help="skip the report at the end")
    ap.add_argument("--cable-root", default=None,
                    help="cv_bcl, memory, paper: reference cable runs for the figures and the RMSE table (default "
                         "CABLE_ROOT, $FML_WORK_DIR/fem/cable_runs; a missing folder only drops those parts); "
                         "refused with --study example")
    ap.add_argument("--cv-reference", default=None,
                    help="cv_bcl, memory, paper: CV reference, the shipped "
                         "Numerical_simulation/reference/cv_bcl_reference.csv (default) or a CV_ROOT folder of the "
                         "MATLAB step cv_reference; refused with --study example")
    return ap


def main(argv=None) -> int:
    from fml_tissue import networks

    a = build_parser().parse_args(argv)
    try:
        out_root = Path(paths.guard_out(a.out_dir, "--out-dir"))
        check_reference_options(a.study, a.cable_root, a.cv_reference)
        if a.study == "example":                    # no reference: CABLE_ROOT is not looked up
            cable_root = None
        else:
            cable_root = (os.path.abspath(os.path.expanduser(a.cable_root)) if a.cable_root
                          else paths.cable_root_or_none())
        specs = plan_study(a.study, protocol_of(a))
        todo, done, stale = plan_runs(specs, out_root, a.models, a.overwrite)
        if stale:
            lines = [f"  {folder}: {', '.join(diff)} differ" for folder, diff in stale]
            raise ConfigError(f"{len(stale)} finished run(s) in {out_root} were made with other settings:\n"
                              + "\n".join(lines) + "\ngive --overwrite to run them again, or another --out-dir")
        from numsim import allowed_cores        # the CPU set of this process (Linux and Windows)
        cores = allowed_cores()
        jobs = choose_jobs(a.jobs, len(todo), cores)
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    except networks.ManifestMismatch as exc:
        print(f"MANIFEST MISMATCH: {exc}", file=sys.stderr, flush=True)
        return 3
    reference = ("no reference (the example study)" if a.study == "example"
                 else f"reference cable runs: {cable_root or 'none'}")
    print(f"1-D study {a.study}: {len(specs)} runs in {out_root} ({len(done)} done, {len(todo)} to run); "
          f"{jobs} in parallel on cores {cores[:jobs] if jobs <= 16 else str(cores[:16])[:-1] + ', ...]'}; "
          f"maps: {a.models}; {reference}", flush=True)
    if a.dry_run:
        for spec, folder, _, reason in todo:
            print(f"  to run  {folder}  ({reason}; members {','.join(map(str, spec.seeds))})")
        for _, folder in done:
            print(f"  done    {folder}")
        return 0
    results = run_children(todo, cores[:jobs]) if todo else {}
    states = {}
    for spec in specs:
        s_path = spec.folder(out_root) / "summary.json"
        try:
            states[spec] = json.loads(s_path.read_text()).get("status") if s_path.exists() else "missing"
        except (OSError, ValueError):
            states[spec] = "unreadable"
    count = {k: sum(1 for v in states.values() if v == k) for k in sorted(set(states.values()))}
    print(f"runs: {len(specs)} planned, {len(results)} started now; status " + ", ".join(f"{k} {v}" for k, v in
                                                                                         count.items()), flush=True)
    rc = 0 if all(v in ("ok", "diverged") for v in states.values()) else 1
    if not a.no_report:
        from fml_tissue import report1d
        try:
            report1d.make_report(out_root, a.study, protocol=protocol_of(a), cable_root=cable_root,
                                 cv_reference=a.cv_reference)
        except ConfigError as exc:
            print(f"ERROR: report: {exc}", file=sys.stderr, flush=True)
            return 2
    return rc


if __name__ == "__main__":
    sys.exit(main())
