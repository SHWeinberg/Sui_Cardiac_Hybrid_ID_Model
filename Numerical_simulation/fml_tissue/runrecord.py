"""Run time and protocol stored with the data (inside the result archive of a run; no separate files).

    numsim.py runrecord <run folder> [<run folder> ...]     # print the stored record

Keys written by the 2-D and 3-D drivers into their result archives (tissue2d.npz, tissue3d.npz):

    run_wall_s              wall time of the simulation loop (compiled frames), seconds
    compile_wall_s          XLA compilation (includes the first frame), seconds
    ms_per_macro_step       run_wall_s / macro_steps, milliseconds
    macro_steps             number of 0.02 ms macro steps
    simulated_ms            simulated time, ms
    wall_s_per_simulated_s  run_wall_s per second of simulated time
    completed_ms, diverged_at_ms, on_divergence     simulated time that was saved; time of the divergence (nan = none)
    engine, stim_amp_ua_per_uf, stim_duration_ms, run_started
    stim_block              tissue2d.npz only
    figures_video_wall_s    time spent on figures and video after the run, seconds (added after rendering;
                            tissue2d.npz only, run3d renders nothing)
    total_program_wall_s    from the start of main() to the end of rendering, seconds (added after rendering;
                            tissue2d.npz only)
    s_per_simulated_ms      tissue3d.npz only (run3d and run3d_gpu): run_wall_s per simulated ms.  In run3d the
                            timed loop leaves out frame 0 (it runs inside the compilation), so ms_per_macro_step
                            and wall_s_per_simulated_s are per timed step
    precision, device       tissue3d.npz only: the precision option of the driver and the compute device

A 1-D run folder (run1d) keeps its record in summary.json instead; for such a folder the timing keys
compile_wall_s, run_wall_s, wall_s_per_simulated_s and simulated_ms are printed from there.

An ``.npz`` file is a zip archive of ``.npy`` members, so keys are added without recomputing anything: the
archive is copied, the new members are appended to the copy, and the copy replaces the original in one step, so
an interrupted write cannot damage the data.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

TIMING_KEYS = ("run_wall_s", "compile_wall_s", "ms_per_macro_step", "macro_steps", "simulated_ms",
               "wall_s_per_simulated_s", "s_per_simulated_ms", "figures_video_wall_s", "total_program_wall_s", "engine",
               "stim_amp_ua_per_uf", "stim_duration_ms", "stim_block", "run_started", "precision", "device")
RESULT_FILES = ("tissue2d.npz", "tissue3d.npz")
SUMMARY_FILE = "summary.json"                          # the record of a 1-D run (run1d)
SUMMARY_TIMING_KEYS = ("compile_wall_s", "run_wall_s", "wall_s_per_simulated_s", "simulated_ms")


def append_npz(path: Path, **arrays) -> list[str]:
    """Add the given keys to an existing ``.npz``; keys that are already there are left alone."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist")
    if not zipfile.is_zipfile(path):
        raise zipfile.BadZipFile(f"{path} is not a readable npz archive")
    with zipfile.ZipFile(path, "r") as archive:
        present = set(archive.namelist())
    new = {k: v for k, v in arrays.items() if v is not None and k + ".npy" not in present}
    if not new:
        return []
    tmp = path.with_name(path.name + ".tmp")
    shutil.copyfile(path, tmp)
    try:
        with zipfile.ZipFile(tmp, "a", compression=zipfile.ZIP_DEFLATED) as archive:
            for key, value in new.items():
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, np.asanyarray(value), allow_pickle=False)
                archive.writestr(key + ".npy", buffer.getvalue())
        os.replace(tmp, path)                     # atomic: the original is valid until this moment
    finally:
        if tmp.exists():
            tmp.unlink()
    return list(new)


def timing_record(run_wall_s: float, compile_wall_s: float, macro_steps: int, dt_fml_ms: float) -> dict:
    """The timing keys of a run from its loop and compile wall times and its number of macro steps of dt_fml_ms."""
    simulated_ms = float(macro_steps) * float(dt_fml_ms)
    return {
        "run_wall_s": float(run_wall_s), "compile_wall_s": float(compile_wall_s),
        "ms_per_macro_step": 1.0e3 * float(run_wall_s) / max(int(macro_steps), 1), "macro_steps": int(macro_steps),
        "simulated_ms": simulated_ms,
        "wall_s_per_simulated_s": float(run_wall_s) / max(simulated_ms / 1.0e3, 1e-12),
    }


def show(run_dir: Path) -> dict:
    """The stored record of a run folder: the TIMING_KEYS of its result archive, else the SUMMARY_TIMING_KEYS of its
    summary.json (1-D run)."""
    run_dir = Path(run_dir)
    files = [run_dir / f for f in RESULT_FILES if (run_dir / f).is_file()]
    if not files:
        summary = run_dir / SUMMARY_FILE
        if summary.is_file():
            record = json.loads(summary.read_text(encoding="utf-8"))
            return {key: record[key] for key in SUMMARY_TIMING_KEYS if key in record}
        raise FileNotFoundError(f"no {' / '.join(RESULT_FILES + (SUMMARY_FILE,))} in {run_dir}")
    data = np.load(files[0], allow_pickle=False)
    out = {}
    for key in TIMING_KEYS:
        if key in data.files:
            value = data[key]
            out[key] = value.item() if value.ndim == 0 else value.tolist()
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="numsim.py runrecord", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path,
                    help="run folder(s) holding tissue2d.npz / tissue3d.npz (or the summary.json of a 1-D run)")
    status = 0
    for run in ap.parse_args(argv).runs:
        print(run.name)
        try:
            record = show(run)
        except (FileNotFoundError, zipfile.BadZipFile, ValueError, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            status = 2
            continue
        for key, value in record.items():
            print(f"    {key:24s} {value:.6g}" if isinstance(value, float) else f"    {key:24s} {value}")
    return status


if __name__ == "__main__":
    sys.exit(main())
