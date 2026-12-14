#!/usr/bin/env python3
"""numsim.py: the single entry point of the numerical simulations (cables, sheets, blocks; FML junction maps).

    python Numerical_simulation/numsim.py [--cpus LIST | --threads N] <command> [command options]
    python Numerical_simulation/numsim.py --list                  # the commands
    python Numerical_simulation/numsim.py <command> --help

--cpus LIST   pin this process (and every thread JAX/XLA starts) to these CPU cores, e.g. 5, 0-15 or 0,2,4-7;
              they must be cores this process may use (its CPU set: os.sched_getaffinity on Linux, the process
              affinity mask on Windows).
--threads N   pin to the first N of the cores this process may use.
The pinning is applied before anything imports JAX.  On Linux XLA sizes its thread pool from the affinity mask.  On
Windows the process affinity mask is set (SetProcessAffinityMask): it limits where the threads run, but XLA still
starts a pool for every logical processor; the cores are logical processors, listed one per physical core first
(Windows numbers the two hardware threads of a core 2k and 2k + 1), so --threads N takes N physical cores while N
is at most their number.  The 1-D sweep pins each of its runs to its own core; the 2-D and 3-D example scripts
pass --threads to the simulation only when THREADS is set (by default their runs use every core, not pinned).

Exit status (all commands): 0 ok, 1 failed, 2 configuration error, 3 manifest mismatch (a checkpoint does not
match its key or its training manifest), 4 stopped on divergence (outputs kept).

No bytecode is written into the package (sys.dont_write_bytecode).  Outputs go to the folder given on the command
line (the example scripts: their own folder), else to $FML_SIM_DIR, else to Numerical_simulation/runs/.
"""
import os
import runpy
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:                     # python -I / -P leave the script's folder off sys.path
    sys.path.insert(0, str(HERE))

def _kernel32():
    import ctypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.GetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                                                ctypes.POINTER(ctypes.c_size_t))
    kernel32.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    return ctypes, kernel32


def allowed_cores() -> list[int]:
    """The CPU cores this process may use (its CPU set).

    Linux: os.sched_getaffinity, ascending.  Windows: the process affinity mask (at most 64 logical processors,
    one processor group), the even-numbered logical processors first, then the odd ones, so that the first N
    cores are N different physical cores (Windows numbers the two hardware threads of a core 2k and 2k + 1).
    Elsewhere: every logical processor.
    """
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    if sys.platform == "win32":
        ctypes, kernel32 = _kernel32()
        proc, system = ctypes.c_size_t(), ctypes.c_size_t()
        if kernel32.GetProcessAffinityMask(kernel32.GetCurrentProcess(), ctypes.byref(proc), ctypes.byref(system)):
            cores = [i for i in range(proc.value.bit_length()) if proc.value >> i & 1]
            if cores:
                return [c for c in cores if c % 2 == 0] + [c for c in cores if c % 2 == 1]
    return list(range(os.cpu_count() or 1))


def pin_cores(cores) -> None:
    """Restrict this process (and the threads and child processes it starts later) to ``cores``; OSError when the
    operating system refuses or cannot pin."""
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cores)
    elif sys.platform == "win32":
        ctypes, kernel32 = _kernel32()
        if not kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), sum(1 << int(c) for c in cores)):
            raise OSError(ctypes.get_last_error(), "SetProcessAffinityMask failed")
    else:
        raise OSError("CPU pinning is not supported on this platform")


# command -> (module, one line)
COMMANDS = {
    "cable1d": ("fml_tissue.cable1d", "1-D example: one cable run, cable1d.npz + voltage, ionic and cleft current plots"),
    "run1d": ("fml_tissue.run1d", "1-D cable: one run (the production 1-D driver; summary.json + simulation.npz)"),
    "sweep1d": ("fml_tissue.sweep1d", "1-D study: many runs in parallel (example | cv_bcl | memory | paper)"),
    "report1d": ("fml_tissue.report1d", "1-D tables and figures (CV-BCL, first block, voltage RMSE, traces)"),
    "paper1d": ("fml_tissue.viz.paper1d", "1-D paper figures: traces of the 12 maps, memory/gating traces, RMSE bars"),
    "run2d": ("fml_tissue.run2d", "2-D sheet with a circular second region (explicit or implicit)"),
    "beats": ("fml_tissue.analysis.beats", "beat table of a 2-D run"),
    "margin": ("fml_tissue.analysis.margin", "conduction margin of a 2-D run"),
    "render2d": ("fml_tissue.viz.render2d", "figures and video of a 2-D run"),
    "reentry2d": ("fml_tissue.viz.reentry2d", "re-entry figure of a 2-D run"),
    "run3d": ("fml_tissue.run3d", "3-D block with an ellipsoidal second region (JAX engine, explicit or implicit)"),
    "run3d_gpu": ("fml_tissue.run3d_gpu", "3-D block on the GPU engine (torch + NVRTC kernels, explicit or implicit)"),
    "block3d": ("fml_tissue.analysis.block3d", "activation analysis of a 3-D run"),
    "render3d": ("fml_tissue.viz.render3d", "3-D renderings (PyVista, optional)"),
    "compare3d": ("fml_tissue.viz.compare3d", "compare two 3-D runs"),
    "paper_tissue": ("fml_tissue.viz.paper_tissue", "tissue figures and videos of the manuscript (2-D / 3-D examples)"),
    "runrecord": ("fml_tissue.runrecord", "the run time and protocol stored with a run"),
    "models": ("fml_tissue.networks", "table of the flow maps (shipped models/ or FML_MODEL_DIR)"),
}


def usage() -> str:
    width = max(len(c) for c in COMMANDS)
    lines = [__doc__.strip(), "", "commands:"]
    lines += [f"  {name:{width}s}  {text}" for name, (_, text) in COMMANDS.items()]
    return "\n".join(lines)


def parse_cpus(text: str) -> list[int]:
    """'5', '0-15', '0,2,4-7' -> sorted distinct core numbers (ValueError when malformed)."""
    cores = set()
    for part in text.replace(" ", "").split(","):
        if not part:
            raise ValueError(f"empty item in {text!r}")
        if "-" in part:
            lo, hi = part.split("-", 1)
            lo, hi = int(lo), int(hi)
            if lo > hi:
                raise ValueError(f"range {part!r} runs backwards")
            cores.update(range(lo, hi + 1))
        else:
            cores.add(int(part))
    if not cores or min(cores) < 0:
        raise ValueError(f"no valid core in {text!r}")
    return sorted(cores)


def error(message: str, status: int = 2) -> int:
    print(f"ERROR: {message}", file=sys.stderr, flush=True)
    return status


def main(argv: list[str]) -> int:
    cpus = threads = None
    args = list(argv)
    while args and args[0].startswith("-"):
        opt = args.pop(0)
        if opt in ("-h", "--help"):
            print(usage())
            return 0
        if opt == "--list":
            for name, (module, text) in COMMANDS.items():
                print(f"{name:20s} {module:32s} {text}")
            return 0
        name, sep, value = opt.partition("=")
        if name in ("--cpus", "--threads"):
            if not sep:
                if not args:
                    return error(f"{name} needs a value")
                value = args.pop(0)
            if name == "--cpus":
                cpus = value
            else:
                threads = value
            continue
        return error(f"unknown option {opt!r} before the command (see numsim.py --help)")
    if not args:
        print(usage(), file=sys.stderr)
        return 2
    command, rest = args[0], args[1:]
    if command not in COMMANDS:
        return error(f"unknown command {command!r}; the commands are: {', '.join(COMMANDS)}")
    if cpus is not None and threads is not None:
        return error("give --cpus or --threads, not both")
    if cpus is not None or threads is not None:
        allowed = allowed_cores()
        if cpus is not None:
            try:
                cores = parse_cpus(cpus)
            except ValueError as exc:
                return error(f"--cpus {cpus!r}: {exc}")
            outside = [c for c in cores if c not in allowed]
            if outside:
                return error(f"--cpus {cpus!r}: core(s) {outside} are not available to this process "
                             f"(allowed: {len(allowed)} cores, {allowed[0]}-{allowed[-1]})")
        else:
            try:
                n = int(threads)
            except ValueError:
                return error(f"--threads must be a positive integer, got {threads!r}")
            if not 1 <= n <= len(allowed):
                return error(f"--threads {n}: this process may use {len(allowed)} cores")
            cores = allowed[:n]
        try:
            pin_cores(cores)
        except OSError as exc:
            return error(f"cannot pin this process to cores {cores}: {exc}")
    module = COMMANDS[command][0]
    import importlib.util
    try:
        spec = importlib.util.find_spec(module)
    except ModuleNotFoundError as exc:
        if not exc.name or not module.startswith(exc.name):       # a dependency, not the package itself
            return error(f"command {command!r} needs the Python package {exc.name!r}: "
                         "pip install -r Numerical_simulation/requirements.txt")
        spec = None
    if spec is None:
        return error(f"command {command!r}: module {module} is not part of this package")
    sys.argv = [f"numsim.py {command}"] + rest
    try:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        print(code, file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        paths = sys.modules.get("fml_tissue.paths")
        networks = sys.modules.get("fml_tissue.networks")
        if paths is not None and isinstance(exc, paths.ConfigError):
            return error(str(exc))
        if networks is not None and isinstance(exc, networks.ManifestMismatch):
            print(f"MANIFEST MISMATCH: {exc}", file=sys.stderr, flush=True)
            return 3
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
