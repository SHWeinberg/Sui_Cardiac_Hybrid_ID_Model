"""Rebuild the figures and the MP4 of a saved 2-D run from its ``tissue2d.npz``.

    numsim.py render2d <run folder> [--no-video] [--no-figures] [--fps 30] [--every-ms 1]

The video advances by the same simulated time in every frame (``--every-ms``; default: the value stored with the
run, else 1 ms, i.e. 30 ms of activity per second of video at 30 fps).  A two-rate video (every stored frame for a
window after each stimulus, sparser frames elsewhere) is made on request, e.g. with
``--dense-window-ms 30 --sparse-every-ms 4``, or when the run was started with ``--video-dense-window-ms``.

The sheet is rebuilt from the geometry stored with the run: the keys ``nx``, ``ny`` and ``geom_*``
(``geometry_record`` writes them, ``geometry_from_archive`` reads them back), or a ``geometry_json`` string with
the same arguments.  The figures (PNG) and the video (MP4) are written into the run folder.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from fml_tissue import paths
from fml_tissue.geometry2d import build_lattice


def geometry_record(geometry: dict) -> dict:
    """The arguments of ``build_lattice`` as archive keys, one key each; an unset centre or band is a NaN pair.

    ``nx`` and ``ny`` are archive keys of their own (written by the driver), so they are not repeated here.
    """
    none_pair = np.full(2, np.nan)
    return {
        "geom_radius": float(geometry["radius"]),
        "geom_center": none_pair if geometry["center"] is None else np.asarray(geometry["center"], dtype=np.float64),
        "geom_junction_rule": str(geometry["junction_rule"]),
        "geom_stimulus": str(geometry["stimulus"]),
        "geom_stimulus_block": int(geometry["stimulus_block"]),
        "geom_boundary_faces": str(geometry["boundary_faces"]),
        "geom_lateral": str(geometry["lateral"]),
        "geom_band": none_pair if geometry["band"] is None else np.asarray(geometry["band"], dtype=np.float64),
    }


def geometry_from_archive(data) -> dict:
    """The arguments of ``build_lattice`` stored with a run (``geom_*`` keys, else a ``geometry_json`` string)."""
    if "geom_radius" in data.files:
        def pair(key):
            value = np.asarray(data[key], dtype=np.float64)
            return None if np.all(np.isnan(value)) else [float(x) for x in value]

        return {"nx": int(data["nx"]), "ny": int(data["ny"]), "radius": float(data["geom_radius"]),
                "center": pair("geom_center"), "junction_rule": str(data["geom_junction_rule"]),
                "stimulus": str(data["geom_stimulus"]), "stimulus_block": int(data["geom_stimulus_block"]),
                "boundary_faces": str(data["geom_boundary_faces"]), "lateral": str(data["geom_lateral"]),
                "band": pair("geom_band")}
    if "geometry_json" in data.files:                       # the same arguments as one JSON string
        import json

        return json.loads(str(data["geometry_json"]))
    raise KeyError("the archive stores no geometry (neither geom_* keys nor geometry_json)")


def load_run(run_dir: Path):
    data = np.load(Path(run_dir) / "tissue2d.npz", allow_pickle=False)
    graph = build_lattice(**geometry_from_archive(data))
    if graph.n_cells != data["frame_voltage_mv"].shape[1]:
        raise RuntimeError("geometry in the npz does not match its voltage frames")
    if "region_labels" in data.files:
        from fml_tissue.viz import video2d
        video2d.set_region_labels(*[str(x) for x in data["region_labels"]])
    return data, graph


def render_all(run_dir: Path, figures: bool = True, video: bool = True, log=print, fps: int | None = None,
               every_ms: float | None = None, dense_window_ms: float | None = None,
               sparse_every_ms: float | None = None, until_ms: float | None = None,
               minimal_text: bool = True) -> list[Path]:
    """Write the figures and the video of the run in ``run_dir`` into that folder; returns the paths written.

    Video settings left at None come from the archive (see the module docstring).  ``until_ms``: the video stops at
    this simulated time (the figures always use the whole run).  ``minimal_text``: the video carries only the
    clock, the region labels, the probe cells and the axis labels, in large type (False: also the title, the
    descriptive subtitle and the pacing footer, in the smaller older type)."""
    from fml_tissue.viz import video2d

    run_dir = Path(run_dir)
    data, graph = load_run(run_dir)
    frame_t, frame_v = data["frame_time_ms"], data["frame_voltage_mv"]
    step_t, probe_v, probe_cells = data["step_time_ms"], data["probe_voltage_mv"], data["probe_cells"]
    bcl, nbeats = float(data["bcl_ms"]), int(data["nbeats"])
    onsets = (np.asarray(data["stim_onsets_ms"], dtype=np.float64) if "stim_onsets_ms" in data.files
              else np.arange(nbeats) * bcl)                          # stimulus onsets of the protocol
    uniform = "pacing_stages" not in data.files or np.asarray(data["pacing_stages"]).reshape(-1, 2).shape[0] == 1
    cycle_text = (f"cycle length {bcl:g} ms" if uniform else
                  "cycle length " + ", ".join(f"{b:g} ms x {int(n)}" for b, n in
                                             np.asarray(data["pacing_stages"], dtype=np.float64).reshape(-1, 2)))
    paths: list[Path] = []
    if figures:
        log("figures ...")
        paths.append(video2d.plot_region_map(graph, run_dir / "region_map.png"))
        paths.append(video2d.plot_activation_map(graph, data["activation_ms"], 0, float(onsets[0]),
                                                 run_dir / "activation_map.png"))
        if nbeats > 1:
            paths.append(video2d.plot_activation_map(graph, data["activation_ms"], nbeats - 1, float(onsets[-1]),
                                                     run_dir / "activation_map_last_beat.png"))
        paths.append(video2d.plot_peak_map(graph, frame_v, run_dir / "peak_map.png"))
        zoom = min(40.0, float(frame_t[-1]))
        paths.append(video2d.plot_probe_traces(graph, step_t, probe_v, probe_cells, run_dir / "probe_traces.png",
                                               zoom_ms=zoom))
        total = float(frame_t[-1])
        # five frames across the first beat's activation (wavefront), three across the rest of the run;
        # candidates are snapped to the stored frame grid and de-duplicated on the frame index
        act = data["activation_ms"][0]
        t_act = float(act[act >= 0].max()) if (act >= 0).any() else min(20.0, total)
        wanted = list(np.linspace(t_act / 5.0, t_act, 5)) + [0.25 * total, 0.5 * total, 0.9 * total]
        idx = []
        for t in wanted:
            i = int(np.argmin(np.abs(frame_t - t)))
            if i > 0 and i not in idx:
                idx.append(i)
        extra = [i for i in np.linspace(1, frame_t.size - 1, 9).astype(int) if i not in idx]
        while len(idx) < min(8, frame_t.size - 1) and extra:
            idx.append(extra.pop(0))
        snap_times = [float(frame_t[i]) for i in sorted(idx)]
        paths.append(video2d.plot_snapshots(graph, frame_t, frame_v, snap_times, run_dir / "snapshots.png"))
        for p in paths:
            log(f"   {p}")
    if video:
        fps = int(fps or data["video_fps"])
        # uniform unless the two-rate video is asked for, by an argument of this call or by the run's stored
        # video settings (used only when the archive stores video_every_ms)
        current = "video_every_ms" in data.files
        if dense_window_ms is not None:
            dense = float(dense_window_ms)
        else:
            dense = float(data["video_dense_window_ms"]) if current else 0.0
        dt = float(np.median(np.diff(frame_t)))
        if every_ms is None:
            every_ms = float(data["video_every_ms"]) if current else 1.0
        if dense > 0.0:
            sparse = float(sparse_every_ms if sparse_every_ms is not None else data["video_sparse_every_ms"])
            idx = video2d.select_video_frames(frame_t, bcl, dense, dt, sparse, stim_onsets_ms=onsets)
            pace = f"{dt:g} ms/frame for {dense:g} ms after each stimulus, then {sparse:g} ms/frame"
        else:
            idx = video2d.uniform_video_frames(frame_t, every_ms)
            step = float(frame_t[idx[1]] - frame_t[idx[0]]) if idx.size > 1 else dt
            pace = (f"uniform, {step:g} ms per frame = {step * fps:g} ms of activity per second of video, "
                    f"{idx.size / fps:.1f} s long")
        subtitle = (f"{graph.nx} x {graph.ny} cells, {video2d.region_phrase('narrow')} junctions inside the disk "
                    f"(radius {graph.circle_radius:g} cells), {video2d.region_phrase('wide')} junctions elsewhere; "
                    f"stimulus: {graph.stimulus}; {cycle_text}")
        video_t, video_v = step_t, probe_v
        if until_ms is not None:
            idx = idx[frame_t[idx] <= until_ms + 1e-9]
            keep = step_t <= until_ms + 1e-9
            video_t, video_v = step_t[keep], probe_v[keep]
            subtitle += f"; shown up to {float(frame_t[idx[-1]]):g} ms"
            pace = f"{pace}; cut at {float(frame_t[idx[-1]]):g} ms, {idx.size / fps:.1f} s long"
        t0 = time.perf_counter()
        log(f"video ({idx.size} frames at {fps} fps; {pace}) ...")
        path = video2d.render_video(graph, frame_t, frame_v, video_t, video_v, probe_cells, run_dir / "tissue2d.mp4",
                                    fps=fps, frame_indices=idx, subtitle=subtitle, minimal=minimal_text)
        log(f"   {path}  ({time.perf_counter() - t0:.1f} s)")
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="numsim.py render2d", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--fps", type=int, default=None)
    p.add_argument("--every-ms", type=float, default=None,
                   help="simulated time per video frame (default: the value stored with the run, else 1 ms)")
    p.add_argument("--dense-window-ms", type=float, default=None,
                   help="> 0: two-rate video, every frame for this long after each stimulus")
    p.add_argument("--sparse-every-ms", type=float, default=None, help="two-rate video: frame spacing elsewhere")
    p.add_argument("--until-ms", type=float, default=None, help="stop the video at this simulated time")
    p.add_argument("--full-text", action="store_true",
                   help="write the title, the descriptive subtitle and the pacing footer into the video frames, "
                        "in the smaller older type (default: the clock, the region labels, the probe cells and "
                        "the axis labels only, in large type)")
    p.add_argument("--before-divergence", action="store_true",
                   help="stop the video at the last frame before a divergence: walking back from the last "
                        "stored frame, the last frame in which no unstimulated cell exceeds 45 mV")
    a = p.parse_args(argv)
    for name in ("fps", "every_ms", "sparse_every_ms"):
        value = getattr(a, name)
        if value is not None and not (value > 0 and np.isfinite(value)):
            p.error("--" + name.replace("_", "-") + " must be positive and finite")
    if a.dense_window_ms is not None and not (a.dense_window_ms >= 0 and np.isfinite(a.dense_window_ms)):
        p.error("--dense-window-ms must be finite and not negative")
    if not (a.run_dir / "tissue2d.npz").is_file():
        p.error(f"{a.run_dir} holds no tissue2d.npz (a run folder of numsim.py run2d)")
    try:                                         # the figures go into the run folder
        paths.guard_out(a.run_dir, "run folder")
    except paths.ConfigError as exc:
        p.error(str(exc))
    until = a.until_ms
    if a.before_divergence:
        until = last_frame_before_divergence(a.run_dir)
        print(f"video cut at {until} ms (last frame before the divergence)" if until is not None
              else "the run did not diverge: whole run shown")
    render_all(a.run_dir, figures=not a.no_figures, video=not a.no_video, fps=a.fps, every_ms=a.every_ms,
               dense_window_ms=a.dense_window_ms, sparse_every_ms=a.sparse_every_ms, until_ms=until,
               minimal_text=not a.full_text)
    return 0


def last_frame_before_divergence(run_dir: Path, limit_mv: float = 45.0) -> float | None:
    """Time of the last stored frame before a divergence, or None if the run did not diverge.

    Starts at the last frame and walks back while some unstimulated cell is above ``limit_mv`` or not finite."""
    data = np.load(Path(run_dir) / "tissue2d.npz", allow_pickle=False)
    if not np.isfinite(float(data["diverged_at_ms"])):
        return None
    t, v = data["frame_time_ms"], data["frame_voltage_mv"]
    free = ~data["stim_mask"].astype(bool)
    k = t.size - 1
    while k > 0:
        frame = v[k, free].astype(np.float64)
        if np.all(np.isfinite(frame)) and frame.max() <= limit_mv:
            break
        k -= 1
    return float(t[k])


if __name__ == "__main__":
    sys.exit(main())
