"""Figures and the MP4 animation of a 2-D tissue run.

Colour roles: membrane voltage and activation time are magnitudes on one-hue sequential ramps (blue, light -> dark,
for the voltage maps; orange for the activation times); the probe traces are identities in the fixed categorical
order, which starts with the FML orange and leaves out the Reference blue (``viz/style.py``: that blue marks
Reference curves only); the region map is neutral / teal; the region outline and all text use neutral ink.  The two
regions are named by the labels of the run (``region_labels``: junction geometry and gap-junction class), never by
a mesh.  Every figure is written by ``style.save_png``.
"""
from __future__ import annotations

import shutil
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from fml_tissue.geometry2d import TissueGraph, region_outline_segments  # noqa: E402
from fml_tissue.viz.style import FONT_BODY, save_png  # noqa: E402

# ---------------------------------------------------------------- palette
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
# identities (probe cells): the FML orange first; the Reference blue (#2a78d6) is not part of this order
CATEGORICAL = ["#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948", "#52514e"]
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
             "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
ORANGE_RAMP = ["#fde3d6", "#f9c3a9", "#f4a27c", "#ef8256", "#eb6834", "#d95926", "#b8461c",
               "#953613", "#6f280d"]
REGION_RAMP = ["#f0efec", "#9fd3c7"]          # outside (neutral) -> disc (teal)
VOLTAGE_CMAP = LinearSegmentedColormap.from_list("voltage_blue", BLUE_RAMP)
ACTIVATION_CMAP = LinearSegmentedColormap.from_list("activation_orange", ORANGE_RAMP)
V_MIN = -90.0

plt.rcParams.update({
    "font.family": [FONT_BODY],
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.titlecolor": INK, "text.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "grid.color": GRID, "grid.linewidth": 0.6, "axes.grid": False,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def voltage_range(frame_v: np.ndarray, floor: float = 40.0, cap: float = 200.0) -> tuple[float, float]:
    """Colour range (-90 mV, hi) of the voltage maps: hi = the 99.9th percentile of the data rounded up to 10 mV,
    within [floor, cap]."""
    if frame_v.dtype == np.float16:
        # numpy computes the percentile index in the dtype of the data: beyond 65504 values a float16 index
        # overflows to NaN, so half-precision frames go via float32
        frame_v = frame_v.astype(np.float32)
    hi = float(np.percentile(frame_v, 99.9)) if frame_v.size else floor
    hi = min(cap, max(floor, 10.0 * np.ceil(hi / 10.0)))
    return V_MIN, hi


# Text written into the two regions.  The keys are the solver's names of the two junction classes
# ("wide" = outside the disc, "narrow" = inside the disc; names only, not cleft widths); the text is
# "outside" / "disc" unless a run gives its labels (run2d: the junction geometry and gap-junction class).
REGION_LABELS = {"wide": "outside", "narrow": "disc"}


def set_region_labels(outside: str, disc: str) -> None:
    """Set the texts of the two regions; a label that names a mesh is refused (ValueError)."""
    for text in (outside, disc):
        if "fem" in text.lower():
            raise ValueError("region labels must not name a mesh")
    REGION_LABELS["wide"], REGION_LABELS["narrow"] = str(outside), str(disc)


def region_phrase(key: str) -> str:
    """The label of a region as a phrase: a leading "wide"/"narrow" becomes "wide-cleft"/"narrow-cleft"."""
    text = REGION_LABELS[key]
    head, sep, rest = text.partition(",")
    if head.strip() in ("wide", "narrow"):
        return head.strip() + "-cleft" + (sep + rest if sep else "")
    return text


def region_short(key: str) -> str:
    """The shortest label that still tells the two regions apart: the part before the first comma of the run's
    label, i.e. the junction geometry ("dp/dip 50/50 nm") without the gap-junction class, which both regions of
    a run share."""
    return region_phrase(key).partition(",")[0].strip()


# Text of the videos.  A video carries only what cannot be read off the picture: the clock, which region is
# which, which cell each probe trace belongs to, and the axis and colour-bar labels.  Everything descriptive
# (the geometry of the run, the pacing protocol, how much simulated time one second of video covers) belongs in
# the caption of the video, not burnt into its frames, where it is read once and then crowds every frame.  The
# sizes below are for the 12.8 x 7.2 in frame.  They are about 1.3-1.5x the sizes of the still figures: readable
# when the video is played in a small window, without crowding the panels.  Keep them in step with VIDEO_FONT in
# viz/render3d.py, so that the two supplementary videos carry text of the same weight.
VIDEO_FONT = {"clock": 18, "axis": 14, "tick": 12, "legend": 13, "cbar": 14, "region": 14}


def region_label_positions(graph: TissueGraph) -> dict:
    """Where to write the "narrow" and "wide" labels: each inside its own region and inside the axes, for any disc
    radius and centre."""
    out = {}
    cx, cy = graph.circle_center
    x = graph.cell_ix + 0.5
    y = graph.cell_iy + 0.5
    inside = graph.in_circle

    def clamp(px, py):
        # keep the whole label box inside the axes even in small snapshot panels
        return (min(max(px, 0.1 * graph.nx), 0.9 * graph.nx), min(max(py, 0.08 * graph.ny), 0.92 * graph.ny))

    def cell_at(px, py):
        ix, iy = int(np.floor(px)), int(np.floor(py))
        if 0 <= ix < graph.nx and 0 <= iy < graph.ny:
            return graph.cell_index(ix, iy)
        return None

    if inside.any():
        gx, gy = float(x[inside].mean()), float(y[inside].mean())       # centroid (convex region -> inside)
        cand = [(gx, gy + 0.45 * graph.circle_radius), (gx, gy - 0.45 * graph.circle_radius), (gx, gy)]
        for px, py in cand:                                              # avoid a probe marker at the centre
            px, py = clamp(px, py)
            c = cell_at(px, py)
            if c is not None and inside[c]:
                out["narrow"] = (px, py)
                break
        else:
            out["narrow"] = clamp(gx, gy)
    if (~inside).any():
        # the wide cell farthest from the disc centre, preferring the top-left corner region
        d = np.hypot(x - cx, y - cy) + 0.25 * (y / graph.ny) - 0.25 * (x / graph.nx)
        d[inside] = -np.inf
        c = int(np.argmax(d))
        px, py = clamp(float(x[c]), float(y[c]))
        cc = cell_at(px, py)
        if cc is None or inside[cc]:
            px, py = float(x[c]), float(y[c])
        out["wide"] = (px, py)
    return out


def _region_overlay(ax, graph: TissueGraph, label_regions: bool = True, lw: float = 1.6,
                    short: bool = False, fontsize: float | None = None) -> None:
    """Outline of the narrow region (stair-step cell boundary) and the nominal disc (dashed); with
    ``label_regions`` also the region labels.

    ``short``: label each region with ``region_short`` (the junction geometry only, on one line);
    ``fontsize``: one size for both labels (default: 12, or 9 for a label longer than 8 characters)."""
    segs = region_outline_segments(graph.as_grid(graph.in_circle))
    if segs:
        ax.add_collection(LineCollection(segs, colors=INK, linewidths=lw, zorder=4))
    cx, cy = graph.circle_center
    if graph.circle_radius > 0:
        ax.add_patch(Circle((cx, cy), graph.circle_radius, fill=False, ec=INK, lw=0.8, ls=(0, (3, 3)), zorder=4))
    if label_regions:
        box = dict(boxstyle="round,pad=0.25", fc=SURFACE, ec="none", alpha=0.85)
        for name, (px, py) in region_label_positions(graph).items():
            text = region_short(name) if short else REGION_LABELS[name]
            if not short and len(text) > 16:       # "dp/dip 10/10 nm, Reduced GJ": geometry and coupling on two lines
                text = text.replace(", ", "\n")
            # a long label of the outer region starts at the left edge, so it is never cut by the axes
            outer_long = name == "wide" and len(text) > 8
            ax.text(0.03 * graph.nx if outer_long else px, py, text, ha="left" if outer_long else "center",
                    va="center", fontsize=fontsize if fontsize else (12 if len(text) <= 8 else 9),
                    color=INK, zorder=5, bbox=box, clip_on=True)


def _probe_labels(graph: TissueGraph, probe_cells, short: bool = False) -> list[str]:
    """Legend label of every probe: its cell and the region it sits in; ``short``: the cell only (the colour of
    the marker on the map already says which region)."""
    labels = []
    for c in probe_cells:
        cell = f"({graph.cell_ix[c]}, {graph.cell_iy[c]})"
        if short:
            labels.append(cell)
        else:
            labels.append(f"{cell} {REGION_LABELS['narrow' if graph.in_circle[c] else 'wide']}")
    return labels


def _legend_below(ax, ncol: int, title: str = "probe cell (column, row)", fontsize: float = 9,
                  pad: float = -0.16) -> None:
    ax.legend(title=title, fontsize=fontsize, title_fontsize=fontsize, loc="upper center",
              bbox_to_anchor=(0.5, pad), ncol=ncol, handlelength=1.8, columnspacing=1.4)


def plot_region_map(graph: TissueGraph, path: Path) -> Path:
    """Map of the two regions and the stimulated cells."""
    fig, ax = plt.subplots(figsize=(6.4, 6.0), constrained_layout=True)
    grid = graph.as_grid(graph.in_circle).astype(float)
    ax.imshow(grid, origin="lower", extent=(0, graph.nx, 0, graph.ny),
              cmap=LinearSegmentedColormap.from_list("region", REGION_RAMP), vmin=0, vmax=1,
              interpolation="nearest")
    stim = graph.as_grid(graph.stim_mask)
    ys, xs = np.nonzero(stim)
    if xs.size:
        ax.scatter(xs + 0.5, ys + 0.5, s=9, color=CATEGORICAL[0], label="stimulated cells", zorder=3)
        ax.legend(loc="lower right", fontsize=9)
    _region_overlay(ax, graph)
    ax.set(xlabel="cell column", ylabel="cell row", xlim=(0, graph.nx), ylim=(0, graph.ny), aspect="equal",
           title=f"disc: {region_phrase('narrow')}\n{int(graph.in_circle.sum())} cells; "
                 f"{graph.n_narrow} disc / {graph.n_wide} outside junctions")
    save_png(fig, path, dpi=160)
    plt.close(fig)
    return path


def plot_activation_map(graph: TissueGraph, activation_ms: np.ndarray, beat: int, stimulus_ms: float,
                        path: Path) -> Path:
    """Activation times of ``beat`` relative to its stimulus at ``stimulus_ms``."""
    act = activation_ms[beat].copy()
    act[act < 0] = np.nan
    rel = act - stimulus_ms
    grid = graph.as_grid(rel)
    fig, ax = plt.subplots(figsize=(6.8, 6.0), constrained_layout=True)
    finite = np.isfinite(grid)
    step = 1.0
    if finite.any():
        vmax = float(np.nanmax(grid))
        step = max(1.0, float(np.round(vmax / 12.0)))
        im = ax.imshow(grid, origin="lower", extent=(0, graph.nx, 0, graph.ny), cmap=ACTIVATION_CMAP,
                       vmin=0.0, vmax=max(vmax, 1e-6), interpolation="nearest")
        levels = np.arange(0.0, vmax + 1e-9, step)
        if levels.size > 1 and finite.sum() > 4:
            xc = np.arange(graph.nx) + 0.5
            yc = np.arange(graph.ny) + 0.5
            ax.contour(xc, yc, np.where(finite, grid, np.nan), levels=levels, colors=INK, linewidths=0.6, alpha=0.7)
        cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        cb.set_label("activation time after the stimulus (ms)", color=INK_2)
        cb.outline.set_edgecolor(AXIS)
    _region_overlay(ax, graph)
    ax.set(xlabel="cell column", ylabel="cell row", xlim=(0, graph.nx), ylim=(0, graph.ny), aspect="equal",
           title=f"first crossing of 0 mV, beat {beat + 1} (isochrones every {step:g} ms)")
    save_png(fig, path, dpi=160)
    plt.close(fig)
    return path


def plot_peak_map(graph: TissueGraph, frame_v: np.ndarray, path: Path) -> Path:
    """Peak voltage of every cell over the stored frames."""
    peak = graph.as_grid(frame_v.max(axis=0))
    fig, ax = plt.subplots(figsize=(6.8, 6.0), constrained_layout=True)
    lo, hi = voltage_range(peak, floor=40.0)
    im = ax.imshow(peak, origin="lower", extent=(0, graph.nx, 0, graph.ny), cmap=VOLTAGE_CMAP,
                   vmin=float(np.floor(peak.min() / 10.0) * 10.0), vmax=hi, interpolation="nearest")
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("peak membrane voltage (mV)", color=INK_2)
    cb.outline.set_edgecolor(AXIS)
    _region_overlay(ax, graph)
    ax.set(xlabel="cell column", ylabel="cell row", xlim=(0, graph.nx), ylim=(0, graph.ny), aspect="equal",
           title="peak voltage of every cell over the run")
    save_png(fig, path, dpi=160)
    plt.close(fig)
    return path


def plot_probe_traces(graph: TissueGraph, t_ms: np.ndarray, v: np.ndarray, probe_cells, path: Path,
                      zoom_ms: float | None = None) -> Path:
    """Voltage traces of the probe cells: the whole run and, with ``zoom_ms``, its first ``zoom_ms`` ms."""
    labels = _probe_labels(graph, probe_cells)
    panels = 2 if zoom_ms else 1
    fig, axes = plt.subplots(1, panels, figsize=(5.0 * panels + 4.0, 4.6), constrained_layout=True, squeeze=False)
    for p, ax in enumerate(axes[0]):
        for k, lab in enumerate(labels):
            ax.plot(t_ms, v[:, k], lw=1.4, color=CATEGORICAL[k % len(CATEGORICAL)], label=lab)
        ax.set(xlabel="time (ms)", ylabel="membrane voltage (mV)")
        ax.grid(True, axis="y")
        if p == 0:
            ax.set_xlim(float(t_ms[0]), float(t_ms[-1]))
            ax.set_title("whole run", loc="left", fontsize=11)
        else:
            ax.set_xlim(0.0, float(zoom_ms))
            ax.set_title(f"first {zoom_ms:g} ms", loc="left", fontsize=11)
    _legend_below(axes[0][0], ncol=min(4 if max(len(x) for x in labels) <= 20 else 2, len(labels)))
    save_png(fig, path, dpi=160)
    plt.close(fig)
    return path


def plot_snapshots(graph: TissueGraph, frame_t: np.ndarray, frame_v: np.ndarray, times_ms, path: Path) -> Path:
    """Voltage maps at the stored frames nearest to ``times_ms`` (at most 4 per row), one shared colour bar."""
    times_ms = [t for t in times_ms if t <= frame_t[-1] + 1e-9]
    n = max(1, len(times_ms))
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    lo, hi = voltage_range(frame_v)
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols + 1.0, 3.5 * rows), constrained_layout=True, squeeze=False)
    im = None
    for k, t in enumerate(times_ms):
        ax = axes[k // cols][k % cols]
        i = int(np.argmin(np.abs(frame_t - t)))
        im = ax.imshow(graph.as_grid(frame_v[i]), origin="lower", extent=(0, graph.nx, 0, graph.ny),
                       cmap=VOLTAGE_CMAP, vmin=lo, vmax=hi, interpolation="nearest")
        _region_overlay(ax, graph, label_regions=(k == 0), lw=1.0)
        ax.set(title=f"t = {frame_t[i]:g} ms", xticks=[], yticks=[], aspect="equal")
    for k in range(len(times_ms), rows * cols):
        axes[k // cols][k % cols].axis("off")
    if im is not None:
        cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, pad=0.02)
        cb.set_label("membrane voltage (mV)", color=INK_2)
        cb.outline.set_edgecolor(AXIS)
    save_png(fig, path, dpi=150)
    plt.close(fig)
    return path


def ffmpeg_exe() -> str:
    """The ffmpeg that writes the MP4 videos: the one shipped with imageio-ffmpeg, else an ffmpeg on the PATH."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
        if exe is None:
            raise RuntimeError("no ffmpeg for the video: pip install imageio-ffmpeg, or put ffmpeg on the PATH")
        return exe


def uniform_video_frames(frame_t: np.ndarray, every_ms: float) -> np.ndarray:
    """Frame indices with one constant time step: every ``every_ms`` from the first frame on.

    ``every_ms`` is rounded to a whole number of stored frames (at least one), so every
    video frame advances the simulated time by exactly the same amount.
    """
    dt = float(np.median(np.diff(frame_t))) if frame_t.size > 1 else 1.0
    stride = max(1, int(np.floor(float(every_ms) / dt + 0.5)))
    return np.arange(0, frame_t.size, stride)


def select_video_frames(frame_t: np.ndarray, bcl_ms: float, dense_window_ms: float, dense_every_ms: float,
                        sparse_every_ms: float, stim_onsets_ms: np.ndarray | None = None) -> np.ndarray:
    """Two-rate selection (optional, not the default): every ``dense_every_ms`` inside
    ``dense_window_ms`` after each stimulus, every ``sparse_every_ms`` elsewhere (always
    includes first and last).  The default video uses ``uniform_video_frames``.  ``stim_onsets_ms``: the
    stimulus onsets of a protocol with changing cycle length (None: every ``bcl_ms``)."""
    dt = float(np.median(np.diff(frame_t))) if frame_t.size > 1 else 1.0
    if stim_onsets_ms is not None:
        onsets = np.asarray(stim_onsets_ms, dtype=np.float64)
        phase = frame_t - onsets[np.clip(np.searchsorted(onsets, frame_t + 1e-9, side="right") - 1, 0, onsets.size - 1)]
    else:
        phase = frame_t - np.floor((frame_t + 1e-9) / bcl_ms) * bcl_ms
    dense = phase < dense_window_ms - 1e-9
    stride_dense = max(1, int(round(dense_every_ms / dt)))
    stride_sparse = max(1, int(round(sparse_every_ms / dt)))
    idx = np.arange(frame_t.size)
    keep = np.where(dense, idx % stride_dense == 0, idx % stride_sparse == 0)
    keep[0] = True
    keep[-1] = True
    return idx[keep]


def render_video(
    graph: TissueGraph,
    frame_t: np.ndarray,
    frame_v: np.ndarray,
    probe_t: np.ndarray,
    probe_v: np.ndarray,
    probe_cells,
    path: Path,
    fps: int = 30,
    frame_indices: np.ndarray | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    dpi: int = 110,
    bitrate_kbps: int = 4000,
    minimal: bool = True,
) -> Path:
    """Write an MP4 (H.264, ffmpeg from ``ffmpeg_exe``) of the voltage frames ``frame_indices`` (default: all).

    Left the voltage map with the region outline and the probe cells, right the probe traces with a time cursor.

    ``minimal`` (the default): the frames carry only the clock, the two region labels, the probe cells and the
    axis labels, in the larger sizes of ``VIDEO_FONT``; ``title`` and ``subtitle`` are then not drawn, because
    what they say belongs in the caption of the video.  ``minimal=False`` restores the older frame, with the
    title, the wrapped subtitle, the pacing footer and the small text."""
    if title is None:
        title = f"2-D tissue: disk ({region_phrase('narrow')}) in the outside tissue ({region_phrase('wide')})"
    from matplotlib.animation import FFMpegWriter

    matplotlib.rcParams["animation.ffmpeg_path"] = ffmpeg_exe()
    if frame_indices is None:
        frame_indices = np.arange(frame_t.size)
    labels = _probe_labels(graph, probe_cells, short=minimal)
    font = VIDEO_FONT if minimal else {"clock": 12, "axis": 10, "tick": 10, "legend": 9, "cbar": 10, "region": 0}
    lo, hi = voltage_range(frame_v)
    fig = plt.figure(figsize=(12.8, 7.2))
    gs = fig.add_gridspec(1, 2, width_ratios=(1.0, 1.05), left=0.06, right=0.98,
                          top=0.90 if minimal else 0.8, bottom=0.20 if minimal else 0.25, wspace=0.28)
    ax_map = fig.add_subplot(gs[0, 0])
    ax_tr = fig.add_subplot(gs[0, 1])
    if not minimal:
        fig.suptitle(title, fontsize=13, color=INK, x=0.05, ha="left", y=0.975)
        if subtitle:                              # wrapped, so that it stays inside the frame
            fig.text(0.05, 0.925, textwrap.fill(subtitle, 150), fontsize=9.5, color=INK_2, ha="left", va="top")

    im = ax_map.imshow(graph.as_grid(frame_v[frame_indices[0]]), origin="lower", extent=(0, graph.nx, 0, graph.ny),
                       cmap=VOLTAGE_CMAP, vmin=lo, vmax=hi, interpolation="nearest", animated=True)
    _region_overlay(ax_map, graph, short=minimal, fontsize=font["region"] or None)
    for k, c in enumerate(probe_cells):
        ax_map.plot(graph.cell_ix[c] + 0.5, graph.cell_iy[c] + 0.5, marker="o", ms=9 if minimal else 7, mec=SURFACE,
                    mew=1.2, mfc=CATEGORICAL[k % len(CATEGORICAL)], zorder=6)
    ax_map.set(xlabel="cell column", ylabel="cell row", xlim=(0, graph.nx), ylim=(0, graph.ny), aspect="equal")
    ax_map.xaxis.label.set_size(font["axis"])
    ax_map.yaxis.label.set_size(font["axis"])
    ax_map.tick_params(labelsize=font["tick"])
    time_text = ax_map.set_title("t = 0.0 ms", loc="left", color=INK, fontsize=font["clock"])
    speed_text = fig.text(0.05, 0.03, "", color=MUTED, fontsize=9, ha="left")
    cb = fig.colorbar(im, ax=ax_map, shrink=0.85, pad=0.03)
    cb.set_label("membrane voltage (mV)", color=INK_2, fontsize=font["cbar"])
    cb.ax.tick_params(labelsize=font["tick"])
    cb.outline.set_edgecolor(AXIS)

    for k, lab in enumerate(labels):
        ax_tr.plot(probe_t, probe_v[:, k], lw=1.6 if minimal else 1.4, color=CATEGORICAL[k % len(CATEGORICAL)],
                   label=lab)
    ymin = min(V_MIN, float(probe_v.min()) - 5.0)
    ymax = max(hi, float(probe_v.max()) + 5.0)
    # the axis starts at the first video frame (t = 0), and the cursor is drawn above the axis line,
    # so it is visible from the first frame on
    t_first = min(float(frame_t[0]), float(probe_t[0]))
    ax_tr.set(xlabel="time (ms)", ylabel="membrane voltage (mV)", xlim=(t_first, float(probe_t[-1])),
              ylim=(ymin, ymax))
    ax_tr.xaxis.label.set_size(font["axis"])
    ax_tr.yaxis.label.set_size(font["axis"])
    ax_tr.tick_params(labelsize=font["tick"])
    ax_tr.grid(True, axis="y")
    if minimal:
        # at this size the legend is wider than the trace axes, so it is centred on the frame, not on the axes
        handles, texts = ax_tr.get_legend_handles_labels()
        fig.legend(handles, texts, title="probe cell (column, row)", fontsize=font["legend"],
                   title_fontsize=font["legend"], loc="lower center", bbox_to_anchor=(0.5, 0.005),
                   ncol=len(labels), handlelength=1.8, columnspacing=1.8, frameon=False)
    else:
        _legend_below(ax_tr, ncol=min(4 if max(len(x) for x in labels) <= 20 else 2, len(labels)),
                      fontsize=font["legend"])
    cursor = ax_tr.axvline(t_first, color=INK, lw=1.4 if minimal else 1.0, alpha=0.8, zorder=6, clip_on=False)

    writer = FFMpegWriter(fps=fps, codec="libx264", bitrate=bitrate_kbps,
                          extra_args=["-pix_fmt", "yuv420p", "-preset", "medium"])
    path = Path(path)
    steps = np.diff(frame_t[np.asarray(frame_indices)])
    uniform = steps.size > 0 and bool(np.allclose(steps, steps[0], rtol=0.0, atol=1e-9))
    if uniform and not minimal:                   # one constant speed: stated once, for the whole video
        speed_text.set_text(f"{steps[0]:g} ms per video frame, {steps[0] * fps:g} ms per second of video")
    with writer.saving(fig, str(path), dpi=dpi):
        prev_t = None
        for i in frame_indices:
            im.set_data(graph.as_grid(frame_v[i]))
            time_text.set_text(f"t = {frame_t[i]:.1f} ms")
            if prev_t is not None and not uniform and not minimal:
                speed_text.set_text(f"{frame_t[i] - prev_t:g} ms per video frame")
            prev_t = frame_t[i]
            cursor.set_xdata([frame_t[i], frame_t[i]])
            writer.grab_frame()
    plt.close(fig)
    return path
