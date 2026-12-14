"""3-D video and stills of a run of ``numsim.py run3d`` / ``run3d_gpu`` with PyVista/VTK (off-screen, optional).

    numsim.py render3d <run folder> [--from-ms 0] [--to-ms 1350] [--still auto | T ...] [--out-dir DIR]
    numsim.py render3d <run folder> --probes X Y Z [X Y Z ...] [--probe-names NAME ...]
    numsim.py render3d --probe-offscreen          # exit 0 when PyVista can render off-screen here, else 1

Two linked views, oblique camera from the front-left, above the block:
  left   cut-away: the block with its front-top quarter (y < ny/2, z > nz/2) removed; V on the outer faces and on
         the two mid-planes inside; the outline of the slow region as black lines on every visible face;
  right  the excited tissue (V > -40 mV) as a smooth closed isosurface, the slow region as a translucent shell,
         the block as an outline.  In a blocked beat the excitation wraps round an empty region.
Writes ``tissue3d_3d_pyvista.mp4`` (1 ms of simulation per frame) and, with --still, ``render3d_pyvista_stills.png``
into ``--out-dir`` (default: the run folder).  The video frames carry the clock, the colour bar, the probe cells
and the axis labels of the trace panel, in large type; ``--full-text`` restores the older frame, which also named
what the two views show, the two regions and the pacing of the beat, in smaller type.  ``--still auto`` = the onset of the last
paced beat + 10, 25, 40, 60 and 85 ms (BCL 225 ms x 6 beats: 1135 1150 1165 1185 1210 ms).

With ``--probes x y z [x y z ...]`` (cell indices) the probe cells are drawn as coloured, numbered spheres in both
views and a panel with their voltage traces and a moving time cursor is added under the two views, as in the 2-D
videos; the video is then ``tissue3d_3d_pyvista_probes.mp4`` and the traces are also saved as
``probe_traces_3d.png``.  ``--probe-names`` gives each probe a short description for the legend.
Cell values are placed on the cell centres (a grid of points at i + 0.5).

Needs PyVista (``pip install pyvista``) and an off-screen OpenGL context; the run settings are read as in
``numsim.py block3d``.  ``--soft-fail``: a failure (no PyVista, no OpenGL context, a rendering error) is reported
as a warning and the exit status is 0 (3D_example/<case>/run.sh uses it: the renderings are optional).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from fml_tissue import paths
from fml_tissue.analysis.block3d import region_names, run_settings
from fml_tissue.paths import ConfigError

V_COLORS = ["#1d3557", "#457b9d", "#a8dadc", "#f1faee", "#f4a261", "#e76f51", "#9b2226"]
V_LO, V_HI = -90.0, 40.0
EXCITED_MV = -40.0
SURFACE = "#fcfcfb"
# probe identities: the order of the 2-D videos (viz/video2d.py), FML orange first, no Reference blue
CATEGORICAL = ["#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948", "#52514e"]
AUTO_STILLS_MS = (10.0, 25.0, 40.0, 60.0, 85.0)          # after the onset of the last paced beat

# Text of the video (``--full-text`` restores the older, smaller and wordier frame).  A video carries only what
# cannot be read off the picture: the clock, the colour bar, the probe cells and the axis labels of the trace
# panel.  What the two views show, which region is which and how the run was paced belongs in the caption of the
# video, not burnt into all 821 frames.  The sizes are for the 1808 px wide frame.
VIDEO_FONT = {"clock": 16, "bar_title": 18, "bar_label": 15, "probe": 18,
              "axis": 12, "tick": 10, "legend": 11, "beat": 10}
# The clock sits in the strip between the bottom of the block and the bottom of the render (about 30 px of the
# 768 px window), so it is placed by pixel rather than with "lower_left": that keeps a left margin, which a
# large font loses, and keeps the text clear of the block above it.  Raise --window height before VIDEO_FONT
# ["clock"], or the clock starts to overlap the render.
CLOCK_POSITION = (20, 5)
STILL_FONT = {"axis": 9, "tick": 8, "legend": 9, "beat": 8}


def probe_offscreen() -> tuple[bool, str]:
    """Can PyVista render off-screen here?  One plotter, one screenshot in memory (nothing is written)."""
    try:
        import pyvista as pv
    except Exception as exc:                              # not installed, or a broken VTK
        return False, f"PyVista is not available ({type(exc).__name__}: {exc})"
    try:
        pl = pv.Plotter(off_screen=True, window_size=(64, 64))
        pl.add_mesh(pv.Sphere())
        img = pl.screenshot(return_img=True)
        pl.close()
        ok = img is not None and np.asarray(img).size > 0
    except Exception as exc:
        return False, f"PyVista cannot render off-screen ({type(exc).__name__}: {exc})"
    return ok, "PyVista renders off-screen" if ok else "the off-screen screenshot was empty"


def still_times(spec: list[str], settings: dict, t: np.ndarray) -> list[float]:
    """``--still`` values: 'auto' = the last paced onset + AUTO_STILLS_MS, else the times given (ms)."""
    if len(spec) == 1 and spec[0].strip().lower() == "auto":
        bcl = float(settings["bcl"])
        stop = int(settings.get("stop_pacing_after_beat") or 0)
        n_stim = stop if stop else int(settings["nbeats"])
        t_last = (n_stim - 1) * bcl
        times = [t_last + d for d in AUTO_STILLS_MS if t_last + d <= float(t[-1]) + 1e-9]
        return times or [float(t[-1])]
    try:
        return [float(x) for x in spec]
    except ValueError:
        raise ConfigError(f"--still takes 'auto' or times in ms, got {spec}") from None


def render(args) -> int:
    """Write the stills, the probe-trace figure and the video that ``args`` asks for; returns 0."""
    try:
        import pyvista as pv
    except ImportError as exc:
        raise ConfigError(f"render3d needs PyVista (and VTK): pip install pyvista  ({exc})") from None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    from fml_tissue.viz.style import FONT_BODY, save_png

    plt.rcParams["font.family"] = [FONT_BODY]
    pv.OFF_SCREEN = True
    run = args.run
    if not (run / "tissue3d.npz").is_file() or not (run / "frames_v.npy").is_file():
        raise ConfigError(f"{run} holds no tissue3d.npz and frames_v.npy (a run folder of numsim.py run3d)")
    out_dir = Path(paths.guard_out(run if args.out_dir is None else args.out_dir,
                                   "--out-dir" if args.out_dir is not None else "run folder"))
    out_dir.mkdir(parents=True, exist_ok=True)
    z = np.load(run / "tissue3d.npz", allow_pickle=False)
    settings = run_settings(z)
    frames = np.load(run / "frames_v.npy", mmap_mode="r")
    t = np.asarray(z["frame_time_ms"])
    frames = frames[: t.size]
    region = np.asarray(z["in_region"], dtype=bool)
    nz, ny, nx = region.shape
    out_name, in_name = region_names(z)
    bcl = float(settings["bcl"])
    stop = int(settings.get("stop_pacing_after_beat") or 0)
    # the stimulus onsets of the run (a --bcl-schedule run stores them) for the beat captions and markers
    onsets = (np.asarray(z["stim_onsets_ms"], dtype=float) if "stim_onsets_ms" in z.files
              else np.arange(int(settings["nbeats"])) * bcl)
    if stop:
        onsets = onsets[:stop]
    cmap = LinearSegmentedColormap.from_list("v", V_COLORS)
    stills = None if args.still is None else still_times(args.still, settings, t)
    minimal = not getattr(args, "full_text", False)           # the video's text: see VIDEO_FONT

    # ------------------------------------------------------------------ static geometry
    grid = pv.ImageData(dimensions=(nx, ny, nz), spacing=(1, 1, 1), origin=(0.5, 0.5, 0.5))
    cy, cz = ny // 2 + 0.5, nz // 2 + 0.5                       # cut through a plane of cell centres
    clipped = grid.clip_box((-1.0, nx + 1.0, -1.0, cy, cz, nz + 1.0), invert=True)
    surf = clipped.extract_surface(algorithm=None).triangulate()
    pts = np.asarray(surf.points)
    ijk = np.rint(pts - 0.5).astype(np.int64)
    ijk[:, 0] = ijk[:, 0].clip(0, nx - 1)
    ijk[:, 1] = ijk[:, 1].clip(0, ny - 1)
    ijk[:, 2] = ijk[:, 2].clip(0, nz - 1)
    sidx = (ijk[:, 2] * ny + ijk[:, 1]) * nx + ijk[:, 0]
    surf["region"] = region.reshape(-1)[sidx].astype(np.float32)
    outline_lines = surf.contour([0.5], scalars="region")
    surf["V"] = np.zeros(surf.n_points, dtype=np.float32)

    pad = 1
    pgrid = pv.ImageData(dimensions=(nx + 2 * pad, ny + 2 * pad, nz + 2 * pad), spacing=(1, 1, 1),
                         origin=(0.5 - pad, 0.5 - pad, 0.5 - pad))
    reg_pad = np.pad(region.astype(np.float32), pad, constant_values=0.0)
    pgrid["region"] = reg_pad.reshape(-1)
    shell = pgrid.contour([0.5], scalars="region").smooth(n_iter=30)
    box_outline = pv.Box(bounds=(0, nx, 0, ny, 0, nz)).outline() if hasattr(pv.Box(), "outline") else \
        pv.Box(bounds=(0, nx, 0, ny, 0, nz)).extract_feature_edges()

    touches = bool(region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any()
                   or region[:, :, 0].any() or region[:, :, -1].any())
    mode = args.shape if args.shape != "auto" else ("closed" if touches else "open")

    def excited_surface(V):
        """The EXCITED_MV isosurface of V; closed at the block faces (padding at -100 mV) unless mode is open."""
        if mode == "open":
            grid["V"] = V.reshape(-1)
            return grid.contour([EXCITED_MV], scalars="V")
        Vp = np.pad(V, pad, constant_values=-100.0)
        pgrid["V"] = Vp.reshape(-1)
        return pgrid.contour([EXCITED_MV], scalars="V")

    # ------------------------------------------------------------------ plotter
    pl = pv.Plotter(shape=(1, 2), off_screen=True, window_size=tuple(args.window), border=False)
    pl.set_background(SURFACE)
    center = np.array([nx / 2, ny / 2, nz / 2])
    d = np.asarray(args.view, dtype=float)
    d = d / np.linalg.norm(d)
    dist = 2.4 * np.linalg.norm([nx, ny, nz])
    cam = [tuple(center + dist * d), tuple(center), (0.0, 0.0, 1.0)]

    pl.subplot(0, 0)
    pl.add_mesh(surf, scalars="V", cmap=cmap, clim=(V_LO, V_HI), smooth_shading=False, show_scalar_bar=True,
                scalar_bar_args=dict(title="V (mV)\n", vertical=True, position_x=0.94, position_y=0.3, width=0.045,
                                     height=0.5, color="#1f1f1f",
                                     title_font_size=VIDEO_FONT["bar_title"] if minimal else 14,
                                     label_font_size=VIDEO_FONT["bar_label"] if minimal else 12,
                                     fmt="%.0f", n_labels=6),
                name="cut", lighting=True, ambient=0.25, diffuse=0.75, specular=0.0)
    if outline_lines.n_points:
        pl.add_mesh(outline_lines, color="black", line_width=3.5, render_lines_as_tubes=True, name="outline")
    if not minimal:
        pl.add_text(f"cut-away: V on the faces and the mid-planes z = {nz // 2}, y = {ny // 2}\n"
                    f"black line = edge of the {in_name} region", position="upper_left", font_size=9,
                    color="#1f1f1f", name="t0")
    pl.camera_position = cam
    pl.camera.zoom(args.zoom)

    pl.subplot(0, 1)
    pl.add_mesh(shell, color="#5b6066", opacity=0.28, smooth_shading=True, name="shell", specular=0.2)
    pl.add_mesh(box_outline, color="#9aa0a6", line_width=1.5, name="box")
    if not minimal:
        right_label = (f"orange = excited tissue (V > -40 mV); gray = {in_name} region" if mode == "closed" else
                       "orange = the -40 mV surface: wavefronts, wavebacks and the edge of tissue that stays at "
                       f"rest\ngray = {in_name} region (enclosed)")
        pl.add_text(right_label, position="upper_left", font_size=9, color="#1f1f1f", name="t1")
    pl.camera_position = cam
    pl.camera.zoom(args.zoom)
    pl.link_views()
    pl.enable_depth_peeling(number_of_peels=8)

    probes = [] if not args.probes else [tuple(args.probes[i:i + 3]) for i in range(0, len(args.probes), 3)]
    for i, (px, py, pz) in enumerate(probes):
        if not (0 <= px < nx and 0 <= py < ny and 0 <= pz < nz):
            raise ConfigError(f"probe {(px, py, pz)} outside the {nx} x {ny} x {nz} block")
        centre = (px + 0.5, py + 0.5, pz + 0.5)
        sphere = pv.Sphere(radius=1.8, center=centre, theta_resolution=24, phi_resolution=24)
        color = CATEGORICAL[i % len(CATEGORICAL)]
        for sub in ((0, 0), (0, 1)):
            pl.subplot(*sub)
            pl.add_mesh(sphere, color=color, smooth_shading=True, name=f"probe{i}_{sub[1]}", specular=0.3)
            pl.add_point_labels([np.add(centre, (0.0, 0.0, 3.2))], [str(i + 1)],
                                font_size=VIDEO_FONT["probe"] if minimal else 16, text_color=color,
                                shape=None, show_points=False, always_visible=True, bold=True,
                                name=f"plabel{i}_{sub[1]}")
    traces = None
    names = []
    if probes:
        names = args.probe_names if args.probe_names else [
            "slow region" if region[pz, py, px] else "outside" for px, py, pz in probes]
        if len(names) != len(probes):
            raise ConfigError("--probe-names needs one name per probe")
        traces = np.stack([np.asarray(frames[:, pz, py, px], dtype=np.float32) for px, py, pz in probes], axis=1)

    def update(k):
        """Show stored frame ``k`` in both views."""
        V = np.asarray(frames[k], dtype=np.float32)
        Vf = V.reshape(-1)
        surf["V"] = Vf[sidx]
        pl.subplot(0, 1)
        exc = excited_surface(V)
        if exc.n_points:
            pl.add_mesh(exc, color="#e8703f", smooth_shading=True, name="excited", specular=0.25, ambient=0.15)
        else:
            pl.remove_actor("excited")
        tt = float(t[k])
        beat = max(1, int(np.searchsorted(onsets, tt + 1e-9, side="right")))
        t_stim = float(onsets[beat - 1])
        cyc = float(onsets[beat] - onsets[beat - 1]) if beat < len(onsets) else bcl
        paced = stop == 0 or beat <= stop
        pl.subplot(0, 0)
        if minimal:                               # the clock only, large; the rest is in the caption
            pl.add_text(f"t = {tt:.0f} ms", position=CLOCK_POSITION, font_size=VIDEO_FONT["clock"],
                        color="#1f1f1f", name="time")
        else:
            pl.add_text(f"t = {tt:5.0f} ms    beat {beat} (stimulus at {t_stim:g} ms, cycle length {cyc:g} ms"
                        f"{'' if paced else ', not paced'})    {nx} x {ny} x {nz} cells, {out_name} outside, "
                        f"{in_name} region", position="lower_left", font_size=10, color="#1f1f1f",
                        name="time")

    if stills:
        imgs = []
        for tt in stills:
            k = int(np.argmin(np.abs(t - tt)))
            update(k)
            pl.render()
            imgs.append((t[k], pl.screenshot(return_img=True)))
        W = imgs[0][1].shape[1] // 2
        fig, axes = plt.subplots(2, len(imgs), figsize=(3.4 * len(imgs), 5.2), dpi=150)
        fig.patch.set_facecolor(SURFACE)
        axes = np.atleast_2d(axes).reshape(2, len(imgs))
        for c, (tt, img) in enumerate(imgs):
            crop = slice(int(0.06 * img.shape[0]), int(0.97 * img.shape[0]))
            for r, part in enumerate((img[crop, :W], img[crop, W:])):
                axes[r, c].imshow(part)
                axes[r, c].set_xticks([])
                axes[r, c].set_yticks([])
                for s in axes[r, c].spines.values():
                    s.set_visible(False)
            axes[0, c].set_title(f"{tt:g} ms", loc="left", fontsize=10)
        fig.suptitle("3-D view: cut-away voltage (top); bottom: " + ("excited tissue" if mode == "closed" else
                     "the -40 mV surface (wavefronts and the edge of unexcited tissue)") + f", {in_name} region gray",
                     x=0.01, ha="left", fontsize=11)
        try:
            save_png(fig, out_dir / "render3d_pyvista_stills.png", dpi=150, bbox_inches="tight", facecolor=SURFACE)
        finally:
            plt.close(fig)
        print(out_dir / "render3d_pyvista_stills.png", flush=True)

    def trace_figure(width_px, height_px, short: bool = False):
        """Probe traces with the stimulus times; returns (figure, time cursor, one marker per probe).

        ``short`` (the panel under the video): the probe cells without their descriptions, in the larger type of
        ``VIDEO_FONT``; otherwise the full labels of the still figure."""
        font = VIDEO_FONT if short else STILL_FONT
        dpi = 100
        fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
        fig.patch.set_facecolor(SURFACE)
        ax = fig.add_axes([0.05, 0.19, 0.69, 0.72] if short else [0.045, 0.17, 0.70, 0.74])
        for i, (px, py, pz) in enumerate(probes):
            label = f"{i + 1}  ({px}, {py}, {pz})" + ("" if short else f"  {names[i]}")
            ax.plot(t, traces[:, i], lw=1.6 if short else 1.4, color=CATEGORICAL[i % len(CATEGORICAL)], label=label)
        for b, tb in enumerate(onsets):
            ax.axvline(tb, color="#c3c2b7", lw=0.8, ls=":", zorder=0)
            if b < 10 or b % 2 == 0:          # every second label once the beats get dense
                ax.text(tb + 3, 47, f"beat {b + 1}", fontsize=font["beat"], color="#898781", va="bottom")
        ax.set_xlim(float(t[0]), float(t[-1]))
        ax.set_ylim(-95, 60)
        ax.set_xlabel("time (ms)" if short else "time (ms); dotted = stimuli", fontsize=font["axis"],
                      color="#52514e")
        ax.set_ylabel("membrane voltage (mV)", fontsize=font["axis"], color="#52514e")
        ax.tick_params(labelsize=font["tick"], colors="#52514e", length=0)
        ax.grid(True, axis="y", color="#e1e0d9", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(title="probe cell (x, y, z)", fontsize=font["legend"], title_fontsize=font["legend"],
                  loc="upper left", bbox_to_anchor=(1.01, 1.02), frameon=False, handlelength=1.8)
        cursor = ax.axvline(float(t[0]), color="#0b0b0b", lw=1.0, alpha=0.8, zorder=6)
        dots = [ax.plot([], [], "o", ms=5, color=CATEGORICAL[i % len(CATEGORICAL)], zorder=7)[0]
                for i in range(len(probes))]
        return fig, cursor, dots

    if traces is not None:
        fig_s, _, _ = trace_figure(1400, 380)
        try:
            save_png(fig_s, out_dir / "probe_traces_3d.png", dpi=130, facecolor=SURFACE)
        finally:
            plt.close(fig_s)
        print(out_dir / "probe_traces_3d.png", flush=True)

    if not args.no_video:
        import time as _time
        # frames in [--from-ms, --to-ms], clamped to the stored frames (a stopped run ends early)
        k0 = int(np.searchsorted(t, args.from_ms))
        k1 = (t.size - 1 if args.to_ms is None
              else min(t.size - 1, int(np.searchsorted(t, args.to_ms, side="right")) - 1))
        if k0 > k1:
            pl.close()
            end = float(t[-1]) if args.to_ms is None else args.to_ms
            raise ConfigError(f"no frames in [{args.from_ms:g}, {end:g}] ms: the run has frames from "
                              f"{float(t[0]):g} to {float(t[-1]):g} ms")
        t_start = _time.perf_counter()
        if traces is None:
            pl.open_movie(str(out_dir / "tissue3d_3d_pyvista.mp4"), framerate=args.fps, quality=8)
            for n, k in enumerate(range(k0, k1 + 1, args.every_ms)):
                update(k)
                pl.write_frame()
                if n % 100 == 0:
                    print(f"  frame {n} (t = {t[k]:g} ms), {(_time.perf_counter() - t_start):.0f} s", flush=True)
            print(out_dir / "tissue3d_3d_pyvista.mp4", flush=True)
        else:
            import imageio.v2 as imageio
            W3, H3 = args.window
            fig_t, cursor, dots = trace_figure(W3, args.trace_height, short=minimal)
            out = out_dir / "tissue3d_3d_pyvista_probes.mp4"
            writer = imageio.get_writer(out, fps=args.fps, codec="libx264", quality=8, macro_block_size=16)
            for n, k in enumerate(range(k0, k1 + 1, args.every_ms)):
                update(k)
                pl.render()
                top = pl.screenshot(return_img=True)[..., :3]
                cursor.set_xdata([t[k], t[k]])
                for i, dd in enumerate(dots):
                    dd.set_data([t[k]], [traces[k, i]])
                fig_t.canvas.draw()
                bottom = np.asarray(fig_t.canvas.buffer_rgba())[..., :3]
                if bottom.shape[1] != top.shape[1]:
                    if bottom.shape[1] > top.shape[1]:
                        bottom = bottom[:, : top.shape[1]]
                    else:
                        bottom = np.pad(bottom, ((0, 0), (0, top.shape[1] - bottom.shape[1]), (0, 0)),
                                        constant_values=252)
                writer.append_data(np.ascontiguousarray(np.concatenate((top, bottom), axis=0)))
                if n % 100 == 0:
                    print(f"  frame {n} (t = {t[k]:g} ms), {(_time.perf_counter() - t_start):.0f} s", flush=True)
            writer.close()
            plt.close(fig_t)
            print(out, flush=True)
    pl.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="numsim.py render3d", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, nargs="?", default=None, help="run folder (tissue3d.npz + frames_v.npy)")
    ap.add_argument("--probe-offscreen", action="store_true",
                    help="only test whether PyVista can render off-screen here (exit 0 = yes, 1 = no)")
    ap.add_argument("--soft-fail", action="store_true",
                    help="a rendering failure is a warning and the exit status stays 0")
    ap.add_argument("--from-ms", type=float, default=0.0)
    ap.add_argument("--to-ms", type=float, default=None, help="end of the video (default, and at most: the last stored "
                    "frame; a run that stopped early ends before the protocol does)")
    ap.add_argument("--every-ms", type=int, default=1)
    ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--window", type=int, nargs=2, default=(1808, 768))
    ap.add_argument("--view", type=float, nargs=3, default=(-0.62, -1.25, 1.05), help="direction to the camera")
    ap.add_argument("--zoom", type=float, default=1.35)
    ap.add_argument("--still", nargs="*", default=None, metavar="T",
                    help="still pictures at these times (ms), or 'auto' = the last paced onset + 10 25 40 60 85 ms")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--shape", choices=("auto", "closed", "open"), default="auto",
                    help="right view: closed = the excited tissue as a solid (regions that reach the outer faces); "
                         "open = the V = -40 mV surface only (wavefronts, wavebacks and the edge of tissue that stays "
                         "at rest), which shows a block inside a region enclosed in the block; auto = open when the "
                         "region does not touch any outer face")
    ap.add_argument("--probes", type=int, nargs="*", default=None, help="probe cells as x y z triples (cell indices)")
    ap.add_argument("--probe-names", nargs="*", default=None, help="one short description per probe")
    ap.add_argument("--trace-height", type=int, default=352, help="height of the trace panel in pixels")
    ap.add_argument("--full-text", action="store_true",
                    help="write what the two views show, the region names and the pacing of the beat into every "
                         "video frame, in the smaller older type (default: the clock, the colour bar, the probe "
                         "cells and the axis labels only, in large type)")
    ap.add_argument("--out-dir", type=Path, default=None, help="where the video and pictures go (default: the run "
                    "folder)")
    args = ap.parse_args(argv)
    if args.probe_offscreen:
        ok, why = probe_offscreen()
        print(why, flush=True)
        return 0 if ok else 1
    if args.run is None:
        ap.error("give a run folder (or --probe-offscreen)")
    if args.probes is not None and len(args.probes) % 3:
        ap.error("--probes needs x y z triples")
    if args.still is not None and not args.still:
        ap.error("--still needs 'auto' or at least one time in ms")
    if args.every_ms < 1 or args.fps < 1:
        ap.error("--every-ms and --fps must be at least 1")
    try:
        return render(args)
    except ConfigError as exc:
        if args.soft_fail:
            print(f"WARNING: no 3-D renderings: {exc}", flush=True)
            return 0
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    except Exception as exc:                         # VTK / OpenGL / ffmpeg errors
        if args.soft_fail:
            print(f"WARNING: the 3-D rendering failed ({type(exc).__name__}: {exc}); the other outputs are complete",
                  flush=True)
            return 0
        raise


if __name__ == "__main__":
    sys.exit(main())
