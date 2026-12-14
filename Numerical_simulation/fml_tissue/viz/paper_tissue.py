"""The tissue figures and videos of the manuscript (2-D sheet and 3-D block examples, ``2D_example/``, ``3D_example/``).

    numsim.py paper_tissue sheet-archive RUN OUT          GPU-engine sheet run -> OUT/tissue2d.npz (render2d format)
    numsim.py paper_tissue beats RUN                      beat table of a GPU-engine run -> RUN/beats.txt, beats.json
    numsim.py paper_tissue renders RUN OUT                3-D cut-away renders (PyVista) of beat 1 and of beat 9
    numsim.py paper_tissue sheet-figure NPZ STEM          2-D panels (maps of beats 1 and 8, probe traces)
    numsim.py paper_tissue block-figure NPZ RENDERS STEM  3-D panels (cut-aways of beats 1 and 9, probe traces)
    numsim.py paper_tissue tissue-figure SHEET_NPZ BLOCK_NPZ RENDERS STEM
                                                          manuscript fig:tissue (2-D a-c, 3-D d-f)
    numsim.py paper_tissue controls-figure HOM_NPZ HOM_RENDERS STRONG_NPZ STRONG_RENDERS STEM
                                                          Supplementary fig:controls3d (two control blocks)
    numsim.py paper_tissue compare-sheets OUT.mp4 DIR DIR DIR --labels A B C
                                                          side-by-side video of three sheets (tissue2d.npz)
    numsim.py paper_tissue compare-videos OUT.mp4 V.mp4 V.mp4 V.mp4 --labels A B C
                                                          side-by-side video of three render3d probe videos

Figures: membrane voltage maps of the sheet at +10, +25, +40, +65 and +125 ms after the stimuli of beats 1 and 8, and
PyVista cut-aways of the block (front upper quarter removed, region outline white with black dashes) at the same
times after beat 1 and +10, +60, +110, +160 and +200 ms after beat 9, with the probe traces below (P1-P4 on the
row / axis through the region centre), stimuli marked with the beat number and the cycle length.  The sheet maps and
traces come from the 1-ms float16 voltage frames.  Every figure is written as PDF and SVG (vector, unsmoothed maps)
and as PNG and TIFF at 600 dpi.  Fonts: Liberation Sans, else Arial.  The 3-D renders need PyVista.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

# drawing: colours and probe colours of the 3-D renders, limits of the colour scale
V_LO, V_HI = -90.0, 50.0
V_COLORS_3D = ["#1d3557", "#457b9d", "#a8dadc", "#f1faee", "#f4a261", "#e76f51", "#9b2226"]
PROBE_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#e377c2"]
SHADE = "#e4e9f0"
TIMES_1 = [10, 25, 40, 65, 125]               # beat 1 (sheet and block), ms after the stimulus
TIMES_SHEET_B = [10, 25, 40, 65, 125]         # sheet, beat 8
TIMES_BLOCK_B = [10, 60, 110, 160, 200]       # block, beat 9 (the next stimulus is at +205)
BEAT_SHEET_B, BEAT_BLOCK_B = 8, 9
# scale bars: 50 cells of 100 um (the cell length) = 5 mm
CELL_UM = 100.0
SCALE_CELLS = 50
SCALE_LABEL = f"{SCALE_CELLS * CELL_UM / 1000:g} mm"
# the sheet archive: probes P1-P4 on row 50 (before, proximal, centre, behind the disk), the video settings
SHEET_PROBE_X = (13, 35, 50, 87)
SHEET_PROBE_ROW = 50
VIDEO_FPS, VIDEO_EVERY_MS, VIDEO_SPARSE_EVERY_MS = 30, 1.0, 4.0

# page layout (mm): figure width, map column, vertical bands
FS, FS_S, FS_T, FS_L = 6.3, 5.6, 7.0, 8.0
MM = 1 / 25.4
W = 180.0
TOP, SEC_T, TT = 0.8, 4.4, 2.8           # top margin, section-title band, time-title band
GAP_ROWS, GAP_TR, H_TR, XL = 1.2, 7.0, 16.0, 5.6   # between map rows, above the traces, trace height, x-label band
GAP_SEP = 2.2                            # above and below a separating line
CW = 26.5                                # width of a map column
X0, GAP, CBW = 16.0, 1.2, 2.6            # left edge of the maps, gap between columns, colour-bar width
XS = [X0 + k * (CW + GAP) for k in range(5)]
X_CB = X0 + 5 * CW + 4 * GAP + 2.1

# the 3-D renders: line widths (px of the 900 x 720 window), outline smoothing and dash pattern (cells)
WHITE_PX, BLACK_PX = 7.0, 3.6
SMOOTH = 9
DASH_ON, DASH_OFF = 4.0, 2.7

SECTION_TITLES = {
    "sheet": "2D simulation",
    "block": "3D simulation",
    "block_hom": "Homogeneous block: mesh 1 at every junction, reduced coupling",
    "block_strong": "Strong coupling: same ellipsoid of mesh 4, mesh 1 elsewhere",
    "sheet_hom": "Homogeneous sheet: mesh 1 at every junction, reduced coupling",
    "sheet_strong": "Strong coupling: same disk of mesh 4, mesh 1 elsewhere",
}


# ====================================================================================================== archives
def sheet_archive(run: Path, out: Path) -> Path:
    """A GPU-engine run of the sheet (run3d_gpu, nz 1) as ``out/tissue2d.npz`` in the format of run2d, so that
    ``numsim.py render2d`` draws its figures and video: voltage frames (float16), the probe traces P1-P4 taken from
    the frames, per-frame voltage range, activations, onsets, the circle and the pacing stages."""
    run, out = Path(run), Path(out)
    g = np.load(run / "tissue3d.npz")
    fr = np.load(run / "frames_v.npy", mmap_mode="r")
    nf, nz, ny, nx = fr.shape
    if nz != 1:
        raise SystemExit(f"{run}: not a sheet (nz = {nz})")
    nf = int(np.asarray(g["frame_time_ms"]).size)         # frames written (all of them unless the run stopped)
    n = nx * ny
    v = np.asarray(fr[:nf], dtype=np.float16).reshape(nf, n)
    t = np.asarray(g["frame_time_ms"], dtype=np.float64)
    probes = np.asarray([SHEET_PROBE_ROW * nx + x for x in SHEET_PROBE_X], dtype=np.int64)
    sr = np.asarray(g["step_vrange_mv"], dtype=np.float64)                    # (steps, 2): min, max per step
    per = sr.shape[0] // (nf - 1)
    if per * (nf - 1) != sr.shape[0] or not np.isclose(per * float(g["dt_fml_ms"]), t[1] - t[0]):
        raise SystemExit(f"{run}: the step records do not fit the frames")
    vmin = np.concatenate([[float(v[0].min())], sr[:, 0].reshape(nf - 1, per).min(1)])
    vmax = np.concatenate([[float(v[0].max())], sr[:, 1].reshape(nf - 1, per).max(1)])
    act = np.asarray(g["activation_ms"], dtype=np.float64).reshape(g["activation_ms"].shape[0], n)
    onsets = np.asarray(g["stim_onsets_ms"], dtype=np.float64)
    cycles = np.diff(np.append(onsets, float(g["protocol_total_ms"])))
    stages = []                                                               # (cycle length, stimuli)
    for c in cycles:
        if stages and stages[-1][0] == c:
            stages[-1][1] += 1
        else:
            stages.append([float(c), 1])
    center = np.asarray(g["center"], dtype=np.float64)[:2]
    radius = float(np.asarray(g["semi_axes"], dtype=np.float64)[0])
    in_region = np.asarray(g["in_region"], dtype=bool).reshape(-1)
    stim_mask = np.asarray(g["stim_mask"], dtype=bool).reshape(-1)
    record = {k: g[k] for k in ("scheme", "precision", "device", "engine", "s_per_simulated_ms", "completed_ms",
                                "protocol_total_ms", "outside_checkpoints", "inside_checkpoints", "outside_seeds",
                                "inside_seeds", "outside_ensemble_size", "inside_ensemble_size", "disc_fraction",
                                "gap_junction_share", "boundary_area_um2", "dt_fml_ms") if k in g.files}
    out.mkdir(parents=True, exist_ok=True)
    path = out / "tissue2d.npz"
    np.savez(path, nx=np.int64(nx), ny=np.int64(ny), geom_radius=radius, geom_center=center,
             geom_junction_rule="both", geom_stimulus="left-edge", geom_stimulus_block=np.int64(3),
             geom_boundary_faces=str(g["boundary_faces"]), geom_lateral="fml", geom_band=np.array([np.nan, np.nan]),
             cell_ix=np.arange(n) % nx, cell_iy=np.arange(n) // nx, in_circle=in_region, circle_center=center,
             circle_radius=radius, stim_mask=stim_mask, pacing_stages=np.asarray(stages, dtype=np.float64),
             bcl_ms=float(g["bcl"]), nbeats=np.int64(onsets.size), video_fps=np.int64(VIDEO_FPS),
             video_every_ms=VIDEO_EVERY_MS, video_dense_window_ms=0.0, video_sparse_every_ms=VIDEO_SPARSE_EVERY_MS,
             frame_every_ms=float(g["frame_every_ms"]), activation_threshold_mv=0.0, **record,
             region_labels=g["region_labels"], frame_time_ms=t, frame_voltage_mv=v, step_time_ms=t,
             step_vmin_mv=vmin, step_vmax_mv=vmax, probe_cells=probes,
             probe_voltage_mv=np.asarray(v[:, probes], dtype=np.float64), activation_ms=act,
             stim_onsets_ms=onsets, source_run=str(run.resolve()))
    print(f"{path}: {nf} frames, {n} cells, labels {list(g['region_labels'])}")
    return path


def beat_table(run: Path) -> dict:
    """Beat table of a GPU-engine run (tissue3d.npz + frames_v.npy) -> ``run/beats.json``, ``run/beats.txt``.

    Activation: an upstroke through 0 mV after the cell was below -40 mV, on the saved frames.  For every stimulus
    window [onset_b, onset_b+1): the cells not excited inside the region and outside it, the cells excited twice,
    the region's first activation (ms after the stimulus), the fraction of the region's proximal face entered from
    behind and the farthest column excited; class C every cell excited, N the wave never left the paced face
    (no cell at x >= 10 excited), R regional block (>= 5 % of the region not excited, >= 99 % outside excited), B
    other block; lower case when >= 0.5 % of the cells fire twice."""
    run = Path(run)
    z = np.load(run / "tissue3d.npz", allow_pickle=True)
    fr = np.load(run / "frames_v.npy", mmap_mode="r")
    _, nz, ny, nx = fr.shape
    nf = int(np.asarray(z["frame_time_ms"]).size)
    dt = float(z["frame_every_ms"])
    inr = np.asarray(z["in_region"]).astype(bool).reshape(-1)
    N = inr.size
    onsets = np.asarray(z["stim_onsets_ms"], dtype=float)
    total = float(z["protocol_total_ms"])
    done = float(z["completed_ms"])
    nb = onsets.size
    edges = np.append(onsets, total)
    maxa = 4
    act = np.full((nb, maxa, N), np.nan, dtype=np.float32)
    cnt = np.zeros((nb, N), dtype=np.int16)
    armed = np.asarray(fr[0], dtype=np.float32).reshape(-1) < -40.0
    prev = np.asarray(fr[0], dtype=np.float32).reshape(-1)
    for f in range(1, nf):
        v = np.asarray(fr[f], dtype=np.float32).reshape(-1)
        t = f * dt
        up = armed & (v >= 0.0) & (prev < 0.0)
        if up.any():
            b = min(max(int(np.searchsorted(onsets, t - 1e-9, side="right")) - 1, 0), nb - 1)
            idx = np.nonzero(up)[0]
            k = cnt[b, idx]
            ok = k < maxa
            act[b, k[ok], idx[ok]] = t - onsets[b]
            cnt[b, idx] += 1
            armed[idx] = False
        armed |= v < -40.0
        prev = v
    ix = np.arange(N) % nx
    grid = inr.reshape(nz, ny, nx)
    face, deep = [], []                       # first region cell on each (y, z) line and the cell 3 deeper
    for zz in range(nz):
        for y in range(ny):
            line = grid[zz, y]
            if line.any():
                x0 = int(np.argmax(line))
                if x0 + 3 < nx and line[x0 + 3]:
                    face.append(zz * nx * ny + y * nx + x0)
                    deep.append(zz * nx * ny + y * nx + x0 + 3)
    face, deep = np.asarray(face, dtype=np.int64), np.asarray(deep, dtype=np.int64)
    rows = []
    for b in range(nb):
        if edges[b] >= done - 1e-9:
            break
        first = act[b, 0]
        exc = cnt[b] > 0
        twice = int((cnt[b] >= 2).sum())
        not_in = int((~exc & inr).sum())
        not_out = int((~exc & ~inr).sum())
        maxx = int(ix[exc].max()) if exc.any() else -1
        reg_first = float(np.nanmin(first[inr])) if inr.any() and np.isfinite(first[inr]).any() else None
        ff, fd = first[face], first[deep]
        okf = np.isfinite(ff) & np.isfinite(fd)
        backward = float(np.mean(ff[okf] > fd[okf])) if okf.any() else None
        if maxx < 10:
            cls = "N"
        elif not_in == 0 and not_out == 0:
            cls = "C"
        elif not_in >= 0.05 * inr.sum() and not_out <= 0.01 * (~inr).sum():
            cls = "R"
        else:
            cls = "B"
        if twice >= 0.005 * N:
            cls += "x"
        rows.append(dict(beat=b + 1, onset_ms=float(onsets[b]), cycle_ms=float(edges[b + 1] - edges[b]), cls=cls,
                         not_excited_inside=not_in, not_excited_outside=not_out, region_cells=int(inr.sum()),
                         excited_twice=twice, region_first_ms=reg_first, face_entered_backward=backward,
                         max_x_excited=maxx))
    rhythm = "".join(r["cls"][0] if len(r["cls"]) == 1 else r["cls"][0].lower() for r in rows)
    res = dict(run=str(run), rhythm=rhythm, completed_ms=done, total_ms=total, nbeats=nb, rows=rows,
               s_per_simulated_ms=float(z["s_per_simulated_ms"]))
    (run / "beats.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    nan = float("nan")
    lines = [f"rhythm {rhythm} (C every cell excited, N not initiated, R regional block, B block; lower case = "
             f"cells excited twice), {done:.0f}/{total:.0f} ms, {res['s_per_simulated_ms']:.3f} s per simulated ms",
             " beat  onset  cycle cls  notexc_in  notexc_out  twice  reg_first  backward  maxx"]
    for r in rows:
        lines.append(f" {r['beat']:4d} {r['onset_ms']:6.0f} {r['cycle_ms']:6.0f} {r['cls']:>3s} "
                     f"{r['not_excited_inside']:9d} {r['not_excited_outside']:10d} {r['excited_twice']:6d} "
                     f"{(r['region_first_ms'] if r['region_first_ms'] is not None else nan):9.1f} "
                     f"{(r['face_entered_backward'] if r['face_entered_backward'] is not None else nan):8.2f} "
                     f"{r['max_x_excited']:5d}")
    (run / "beats.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return res


# ======================================================================================================= renders
def _autocrop(img: np.ndarray, margin: int = 6) -> np.ndarray:
    mask = np.any(img < 250, axis=2)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return img
    y0, y1 = max(0, ys.min() - margin), min(img.shape[0], ys.max() + margin + 1)
    x0, x1 = max(0, xs.min() - margin), min(img.shape[1], xs.max() + margin + 1)
    return img[y0:y1, x0:x1]


def _smooth(lines, window):
    """Polylines smoothed by a moving average of ``window`` points (closed loops wrap around), so that the voxel
    staircase of the contour becomes a curve, as the circle of the 2-D maps."""
    import pyvista as pv
    cells, p = lines.lines, lines.points
    pts, out, i = [], [], 0
    while i < cells.size:
        n = int(cells[i]); ids = cells[i + 1:i + 1 + n]; i += 1 + n
        q = p[ids]
        closed = ids[0] == ids[-1]
        if closed:
            q = q[:-1]
        h = window // 2
        if closed:
            ext = np.concatenate([q[-h:], q, q[:h]])
        else:
            ext = np.concatenate([np.repeat(q[:1], h, 0), q, np.repeat(q[-1:], h, 0)])
        k = np.ones(window) / window
        sm = np.stack([np.convolve(ext[:, a], k, mode="valid") for a in range(3)], axis=1)
        base = len(pts)
        pts += list(sm)
        idx = list(range(base, base + len(sm))) + ([base] if closed else [])
        out += [len(idx)] + idx
    return pv.PolyData(np.asarray(pts), lines=np.asarray(out))


def _dashes(lines, on, off):
    """The dashed part of polylines: line segments whose arc-length midpoint lies in an 'on' interval."""
    import pyvista as pv
    pts, segs = [], []
    period = on + off
    cells = lines.lines
    p = lines.points
    i = 0
    while i < cells.size:
        n = int(cells[i]); ids = cells[i + 1:i + 1 + n]; i += 1 + n
        q = p[ids]
        seg = np.linalg.norm(np.diff(q, axis=0), axis=1)
        mid = np.concatenate([[0.0], np.cumsum(seg)[:-1]]) + seg / 2
        for k in np.nonzero(np.mod(mid, period) < on)[0]:
            base = len(pts)
            pts += [q[k], q[k + 1]]
            segs += [2, base, base + 1]
    if not segs:
        return None
    return pv.PolyData(np.asarray(pts), lines=np.asarray(segs))


def _cutaway_renderer(region, window=(900, 720), view=(-0.62, -1.25, 1.05), zoom=1.35):
    """Off-screen PyVista cut-away of the block (front upper quarter removed) with the region outline drawn white
    with black dashes on the visible faces; returns render(V, probes) -> (image, scale-bar ends in px) and close."""
    import pyvista as pv
    from matplotlib.colors import LinearSegmentedColormap
    pv.OFF_SCREEN = True
    nz, ny, nx = region.shape
    grid = pv.ImageData(dimensions=(nx, ny, nz), spacing=(1, 1, 1), origin=(0.5, 0.5, 0.5))
    cy, cz = ny // 2 + 0.5, nz // 2 + 0.5
    clipped = grid.clip_box((-1.0, nx + 1.0, -1.0, cy, cz, nz + 1.0), invert=True)
    surf = clipped.extract_surface(algorithm=None).triangulate()
    pts = np.asarray(surf.points)
    ijk = np.rint(pts - 0.5).astype(np.int64)
    ijk[:, 0] = ijk[:, 0].clip(0, nx - 1)
    ijk[:, 1] = ijk[:, 1].clip(0, ny - 1)
    ijk[:, 2] = ijk[:, 2].clip(0, nz - 1)
    sidx = (ijk[:, 2] * ny + ijk[:, 1]) * nx + ijk[:, 0]
    surf["region"] = region.reshape(-1)[sidx].astype(np.float32)
    outline = _smooth(surf.contour([0.5], scalars="region").strip(), SMOOTH)
    surf["V"] = np.zeros(surf.n_points, dtype=np.float32)
    # scale bar: SCALE_CELLS cells along x, just in front of the bottom front edge (y = 0.5, z = 0.5) at the right
    x1 = nx - 0.5 - 4.0
    scale_bar_world = [(x1 - SCALE_CELLS, -2.0, 0.5), (x1, -2.0, 0.5)]
    cmap = LinearSegmentedColormap.from_list("v3d", V_COLORS_3D)
    pl = pv.Plotter(off_screen=True, window_size=tuple(window), border=False)
    pl.set_background("white")
    pl.add_mesh(surf, scalars="V", cmap=cmap, clim=(V_LO, V_HI), smooth_shading=False, show_scalar_bar=False,
                name="cut", lighting=True, ambient=0.25, diffuse=0.75, specular=0.0)
    centre = np.array([nx / 2, ny / 2, nz / 2])
    d = np.asarray(view, dtype=float)
    d = d / np.linalg.norm(d)
    dist = 2.4 * np.linalg.norm([nx, ny, nz])
    if outline.n_points:
        # lifted towards the camera (white 0.5, black 0.8 cells) so that the lines lie on top of the faces
        white = outline.copy(); white.points = white.points + 0.5 * d
        pl.add_mesh(white, color="white", line_width=WHITE_PX, render_lines_as_tubes=False, lighting=False,
                    name="outline_white")
        dash = _dashes(outline, DASH_ON, DASH_OFF)
        if dash is not None:
            dash.points = dash.points + 0.8 * d
            pl.add_mesh(dash, color="black", line_width=BLACK_PX, render_lines_as_tubes=False, lighting=False,
                        name="outline_dash")
    pl.camera_position = [tuple(centre + dist * d), tuple(centre), (0.0, 0.0, 1.0)]
    pl.camera.zoom(zoom)
    probe_actors: list[str] = []

    def render(V, probes=None):
        surf["V"] = V.reshape(-1)[sidx]
        for name in list(probe_actors):
            pl.remove_actor(name)
        probe_actors.clear()
        for i, (x, y, zc) in enumerate(probes or []):
            c = (x + 0.5, y + 0.5, zc + 0.5)
            sph = pv.Sphere(radius=2.2, center=c, theta_resolution=20, phi_resolution=20)
            pl.add_mesh(sph, color=PROBE_COLORS[i % 4], smooth_shading=True, name=f"probe{i}")
            pl.add_point_labels([np.add(c, (0.0, 0.0, 3.0))], [f"P{i + 1}"], font_size=24, text_color="white",
                                shape=None, show_points=False, always_visible=True, bold=True, name=f"plabel{i}")
            probe_actors.extend([f"probe{i}", f"plabel{i}"])
        pl.render()
        img = np.asarray(pl.screenshot(return_img=True))[..., :3]
        bar = []                                    # image position of the scale-bar ends (px, row from the top)
        for p in scale_bar_world:
            pl.renderer.SetWorldPoint(*p, 1.0)
            pl.renderer.WorldToDisplay()
            dx, dy, _ = pl.renderer.GetDisplayPoint()
            bar.append((dx, img.shape[0] - 1 - dy))
        mask = np.any(img < 250, axis=2)            # the crop of _autocrop (margin 6)
        ys, xs = np.nonzero(mask)
        cy0, cx0 = max(0, ys.min() - 6), max(0, xs.min() - 6)
        return _autocrop(img), [(x - cx0, y - cy0) for x, y in bar]

    return render, pl.close


def render_cutaways(run: Path, out: Path, beat_b: int = BEAT_BLOCK_B, times_b=TIMES_BLOCK_B) -> None:
    """``out/render_b1_<k>.png`` and ``out/render_b<beat_b>_<k>.png`` (cut-aways at TIMES_1 after beat 1 and at
    ``times_b`` after beat ``beat_b``, snapped to the 1-ms frames, probes P1-P4 in the first one; padded white to one
    common size) and ``out/scalebar.json`` (the projected ends of the 50-cell scale bar)."""
    from PIL import Image
    run, out = Path(run), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(run / "tissue3d.npz")
    frames = np.load(run / "frames_v.npy", mmap_mode="r")
    tf = np.asarray(z["frame_time_ms"], float)
    region = np.asarray(z["in_region"], bool)
    onsets = np.asarray(z["stim_onsets_ms"], float)
    probes = list(zip(np.asarray(z["probe_ix"]).tolist(), np.asarray(z["probe_iy"]).tolist(),
                      np.asarray(z["probe_iz"]).tolist()))
    print(f"run {run}: scheme {z['scheme']}, precision {z['precision']}, onsets {onsets.tolist()}")
    render, close = _cutaway_renderer(region)
    imgs, bars = {}, {}
    try:
        for beat, times in ((1, TIMES_1), (beat_b, list(times_b))):
            t0 = float(onsets[beat - 1])
            for k, dt in enumerate(times):
                f = int(np.argmin(np.abs(tf - (t0 + dt))))
                img, bar = render(np.asarray(frames[f], np.float32), probes if (beat == 1 and k == 0) else None)
                imgs[beat, k] = img
                bars[beat, k] = bar
                print(f"  beat {beat} +{tf[f] - t0:g} ms: {img.shape[1]} x {img.shape[0]} px", flush=True)
    finally:
        close()
    h = max(im.shape[0] for im in imgs.values())
    w = max(im.shape[1] for im in imgs.values())
    for (beat, k), im in imgs.items():
        canvas = np.full((h, w, 3), 255, np.uint8)
        y0, x0 = (h - im.shape[0]) // 2, (w - im.shape[1]) // 2
        canvas[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
        Image.fromarray(canvas).save(out / f"render_b{beat}_{k}.png")
        bars[beat, k] = [(x + x0, y + y0) for x, y in bars[beat, k]]
    with open(out / "scalebar.json", "w") as fh:
        json.dump({"cells": SCALE_CELLS, "size_px": [w, h], "beat_b": beat_b, "times_b": list(times_b),
                   "ends_px": {f"b{b}_{k}": v for (b, k), v in bars.items()}}, fh, indent=1)
    print(f"wrote {len(imgs)} renders of {w} x {h} px and scalebar.json to {out}")


# ======================================================================================================= figures
def _style():
    import matplotlib as mpl
    mpl.use("Agg")
    mpl.rcdefaults()
    mpl.rcParams.update({
        "font.family": ["Liberation Sans", "Arial"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "mathtext.cal": "Liberation Sans:italic",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.0, "ytick.major.size": 2.0,
        "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    })
    import logging
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # Liberation Sans absent: Arial


def _cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("v3d", V_COLORS_3D)


def _render_height(renders) -> float:
    from PIL import Image
    img_w, img_h = Image.open(Path(renders) / "render_b1_0.png").size
    return CW * img_h / img_w


def _sheet_height() -> float:
    return SEC_T + 2 * (TT + CW) + GAP_ROWS + GAP_TR + H_TR + XL


def _block_height(rh3: float, grouped: bool = True) -> float:
    # the two sums of the manuscript scripts (the same height up to round-off; kept so that the pages are identical)
    if grouped:
        return SEC_T + 2 * (TT + rh3) + GAP_ROWS + 1 * (GAP_TR + H_TR + XL)
    return SEC_T + 2 * (TT + rh3) + GAP_ROWS + GAP_TR + H_TR + XL


class _Page:
    """A figure of width W mm and height H mm with the helpers of the manuscript layout (positions in mm from the
    bottom left)."""

    def __init__(self, height_mm: float):
        import matplotlib.pyplot as plt
        self.plt = plt
        self.H = height_mm
        self.fig = plt.figure(figsize=(W * MM, height_mm * MM))

    def axes(self, x, y, w, h):
        return self.fig.add_axes([x / W, y / self.H, w / W, h / self.H])

    def titles(self, y_top, times_shown):
        for k, t in enumerate(times_shown):
            self.fig.text((XS[k] + CW / 2) / W, (y_top + 0.9) / self.H, f"+{t:g} ms", fontsize=FS, ha="center",
                          va="bottom")

    def letter(self, s, y_top):
        self.fig.text(0.6 / W, (y_top - 0.2) / self.H, s, fontsize=FS_L, fontweight="bold", ha="left", va="top")

    def row_label(self, y, h, beat):
        self.fig.text((X0 - 2.0) / W, (y + h / 2) / self.H, beat, fontsize=FS, ha="right", va="center")

    def section_title(self, y_top, text):
        self.fig.text((X0 + 166.5) / 2 / W, (y_top - 0.4) / self.H, text, fontsize=FS_L + 0.5, fontweight="bold",
                      ha="center", va="top")

    def separator(self, y):
        from matplotlib.lines import Line2D
        self.fig.add_artist(Line2D([2.0 / W, (W - 2.0) / W], [y / self.H, y / self.H], color="#444444", lw=0.6))

    def colorbar(self, y0, y1):
        from matplotlib.colors import Normalize
        cax = self.axes(X_CB, y0, CBW, y1 - y0)
        cb = self.fig.colorbar(self.plt.cm.ScalarMappable(norm=Normalize(V_LO, V_HI), cmap=_cmap()), cax=cax)
        cb.set_ticks([-80, -40, 0, 40])
        cb.ax.tick_params(labelsize=FS_S, length=2, width=0.5, pad=1.5)
        cb.outline.set_linewidth(0.4)
        cb.set_label("Membrane voltage / mV", fontsize=FS, labelpad=2)

    def trace_panel(self, y, t, v, onsets, cycle, shade, t_end, s, label):
        ax = self.axes(X0 - 3.0, y, 166.5 - (X0 - 3.0), H_TR)
        for s0, s1 in shade:
            ax.axvspan(s0, s1, color=SHADE, lw=0, zorder=0)
        for b, (on, cyc) in enumerate(zip(onsets, cycle)):
            ax.axvline(on, color="#9a9a9a", lw=0.45, ls=(0, (2, 2)), zorder=0.5)
            ax.text(on + 0.004 * t_end, 63, f"{b + 1}\n{cyc:.0f}", fontsize=FS_S - 0.6, color="#7a7a7a", va="top",
                    ha="left", linespacing=0.95)
        for i in range(v.shape[1]):
            ax.plot(t, v[:, i], lw=0.6, color=PROBE_COLORS[i], label=f"P{i + 1}", zorder=2)
        ax.set_xlim(0, t_end)
        ax.set_ylim(-95, 65)
        ax.set_yticks([-90, -50, 0, 50])
        ax.set_xticks([0, 500, 1000, 1500, 2000])
        ax.tick_params(labelsize=FS_S)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_xlabel("Time / ms", fontsize=FS, labelpad=1)
        ax.set_ylabel("Membrane voltage / mV", fontsize=FS, labelpad=1)
        top = y + H_TR + GAP_TR - 1.6
        self.letter(s, top + 0.2)
        self.fig.text((X0 - 2.0) / W, (top - 0.1) / self.H, label, fontsize=FS_T, ha="left", va="top")
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=4, frameon=False, fontsize=FS_S,
                  handlelength=1.5, columnspacing=1.0, borderaxespad=0.0)
        return ax

    def save(self, stem, exts):
        for ext in exts:
            kw = {"dpi": 600} if ext in ("png", "tiff") else {}
            if ext == "tiff":
                kw["pil_kwargs"] = {"compression": "tiff_lzw"}
            self.fig.savefig(f"{stem}.{ext}", **kw)
        self.plt.close(self.fig)


def _draw_sheet(page: _Page, y_top: float, z2, title: str, letters: str, interp_map: str) -> float:
    """The sheet section (maps of beats 1 and 8, probe traces) below ``y_top``; returns the bottom of its traces."""
    import matplotlib.patheffects as pe
    from matplotlib.patches import Circle
    cmap = _cmap()
    nx, ny = int(z2["nx"]), int(z2["ny"])
    tf2 = np.asarray(z2["frame_time_ms"], float)
    vf2 = z2["frame_voltage_mv"]
    on2 = np.asarray(z2["stim_onsets_ms"], float)
    cyc2 = np.diff(np.append(on2, float(z2["protocol_total_ms"])))
    cx, cy = (float(c) for c in z2["circle_center"])
    r2 = float(z2["circle_radius"])
    probes = np.asarray(z2["probe_cells"]).reshape(-1)
    px, py = probes % nx, probes // nx

    def frame2d(beat, dt):
        t0 = on2[beat - 1]
        k = int(np.argmin(np.abs(tf2 - (t0 + dt))))
        return tf2[k] - t0, np.asarray(vf2[k], np.float32).reshape(ny, nx)

    def map_panel(ax, V):
        ax.imshow(V, origin="lower", extent=(0, nx, 0, ny), cmap=cmap, vmin=V_LO, vmax=V_HI,
                  interpolation=interp_map, resample=False)
        # region outline: black dashed on a white halo (black line, as on the 3-D faces)
        ax.add_patch(Circle((cx, cy), r2, fill=False, lw=1.3, color="white", alpha=0.85))
        ax.add_patch(Circle((cx, cy), r2, fill=False, lw=0.7, color="black", ls=(0, (3.0, 2.0))))
        ax.set_xlim(0, nx); ax.set_ylim(0, ny)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.4); s.set_color("#444444")

    page.section_title(y_top, title)
    y_a = y_top - SEC_T - TT - CW
    y_b = y_a - GAP_ROWS - TT - CW
    y_c = y_b - GAP_TR - H_TR
    shown = []
    for k, dt in enumerate(TIMES_1):                                  # beat 1
        tshow, V = frame2d(1, dt); shown.append(tshow)
        ax = page.axes(XS[k], y_a, CW, CW)
        map_panel(ax, V)
        ax.plot([1.6], [8.0], marker=">", ms=3.2, color="white", mec="white", clip_on=False)
        if k == 0:
            for i in range(len(probes)):
                ax.plot(px[i] + 0.5, py[i] + 0.5, "o", ms=3.0, color=PROBE_COLORS[i], mec="white", mew=0.45,
                        zorder=5)
                ax.text(px[i] + 0.5, py[i] + 5.0, f"P{i + 1}", color="white", fontsize=FS_S - 0.4,
                        ha="center", va="bottom", zorder=5, fontweight="bold")
    page.titles(y_a + CW, shown)
    shown = []
    for k, dt in enumerate(TIMES_SHEET_B):                            # beat 8
        tshow, V = frame2d(BEAT_SHEET_B, dt); shown.append(tshow)
        ax = page.axes(XS[k], y_b, CW, CW)
        map_panel(ax, V)
        ax.plot([1.6], [8.0], marker=">", ms=3.2, color="white", mec="white", clip_on=False)
        if k == len(TIMES_SHEET_B) - 1:                               # scale bar, bottom right
            halo = [pe.Stroke(linewidth=2.4, foreground="#222222"), pe.Normal()]
            ax.plot([95 - SCALE_CELLS, 95], [6, 6], color="white", lw=1.2, solid_capstyle="butt",
                    path_effects=halo, zorder=6)
            ax.text(95 - SCALE_CELLS / 2, 8.5, SCALE_LABEL, color="white", fontsize=FS_S, ha="center",
                    va="bottom", zorder=6, path_effects=[pe.withStroke(linewidth=1.2, foreground="#222222")])
    page.titles(y_b + CW, shown)
    page.letter(letters[0], y_a + CW + TT); page.row_label(y_a, CW, "beat 1")
    page.letter(letters[1], y_b + CW + TT); page.row_label(y_b, CW, f"beat {BEAT_SHEET_B}")
    page.colorbar(y_b + 2.0, y_a + CW)
    t2 = np.asarray(z2["step_time_ms"], float)
    v2 = np.asarray(z2["probe_voltage_mv"], np.float32)
    page.trace_panel(y_c, t2, v2, on2, cyc2,
                     [(on2[0], on2[0] + max(TIMES_1)),
                      (on2[BEAT_SHEET_B - 1], on2[BEAT_SHEET_B - 1] + max(TIMES_SHEET_B))],
                     float(z2["protocol_total_ms"]), letters[2], "2D probes")
    return y_c


def _draw_block(page: _Page, y_top: float, z3, renders, title: str, letters: str, interp_img: str,
                img_size=None) -> float:
    """The block section (cut-aways of beats 1 and 9, probe traces) below ``y_top``; returns the bottom of its
    traces.  ``img_size``: (width, height) of the renders in px (default: those of ``renders``)."""
    from PIL import Image
    renders = Path(renders)
    with open(renders / "scalebar.json") as fh:
        scalebar = json.load(fh)
    if scalebar["cells"] != SCALE_CELLS:
        raise SystemExit(f"{renders}/scalebar.json: a scale bar of {scalebar['cells']} cells, expected {SCALE_CELLS}")
    beat_b = int(scalebar.get("beat_b", BEAT_BLOCK_B))
    times_b = [int(v) for v in scalebar.get("times_b", TIMES_BLOCK_B)]
    img_w, img_h = Image.open(renders / "render_b1_0.png").size if img_size is None else img_size
    rh3 = CW * img_h / img_w
    on3 = np.asarray(z3["stim_onsets_ms"], float)
    cyc3 = np.diff(np.append(on3, float(z3["protocol_total_ms"])))
    page.section_title(y_top, title)
    y_d = y_top - SEC_T - TT - rh3
    y_e = y_d - GAP_ROWS - TT - rh3
    y_f = y_e - GAP_TR - H_TR
    for y, beat, times in ((y_d, 1, TIMES_1), (y_e, beat_b, times_b)):
        for k in range(5):
            img = np.asarray(Image.open(renders / f"render_b{beat}_{k}.png").convert("RGB"))
            ax = page.axes(XS[k], y, CW, rh3)
            ax.imshow(img, interpolation=interp_img, extent=(0, img_w, 0, img_h))
            ax.set_axis_off()
            if beat == beat_b and k == 4:          # scale bar along x, parallel to the bottom front edge
                (xa, ya), (xb, yb) = [(px_, img_h - py_) for px_, py_ in scalebar["ends_px"][f"b{beat}_{k}"]]
                ang = np.degrees(np.arctan2(yb - ya, xb - xa))
                nrm = np.array([np.sin(np.radians(ang)), -np.cos(np.radians(ang))])   # away from the tissue
                off = 10.0                                                            # px below the edge
                ax.plot([xa + off * nrm[0], xb + off * nrm[0]], [ya + off * nrm[1], yb + off * nrm[1]],
                        color="black", lw=1.2, solid_capstyle="butt", clip_on=False, zorder=6)
                xm, ym = (xa + xb) / 2 + (off + 9) * nrm[0], (ya + yb) / 2 + (off + 9) * nrm[1]
                ax.text(xm, ym, SCALE_LABEL, fontsize=FS_S, ha="center", va="top", rotation=ang,
                        rotation_mode="anchor", clip_on=False, zorder=6)
        page.titles(y + rh3, times)
    page.letter(letters[0], y_d + rh3 + TT); page.row_label(y_d, rh3, "beat 1")
    page.letter(letters[1], y_e + rh3 + TT); page.row_label(y_e, rh3, f"beat {beat_b}")
    page.colorbar(y_e + 2.0, y_d + rh3)
    t3 = np.asarray(z3["frame_time_ms"], float)
    v3 = np.asarray(z3["probe_voltage_mv"], np.float32)
    page.trace_panel(y_f, t3, v3, on3, cyc3,
                     [(on3[0], on3[0] + max(TIMES_1)), (on3[beat_b - 1], on3[beat_b - 1] + max(times_b))],
                     float(t3[-1]), letters[2], "3D probes")
    return y_f


FORMATS = ("pdf", "svg", "png", "tiff")


def _write(build, stem: Path, formats=FORMATS) -> None:
    """Vector formats with unsmoothed maps, then the 600-dpi bitmaps (maps nearest, renders lanczos)."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    bad = [f for f in formats if f not in FORMATS]
    if bad:
        raise SystemExit(f"unknown figure format(s) {bad}; choose from {FORMATS}")
    _style()
    vector = tuple(f for f in ("pdf", "svg") if f in formats)
    bitmap = tuple(f for f in ("png", "tiff") if f in formats)
    if vector:
        build(vector, "none", "none")
    if bitmap:
        build(bitmap, "nearest", "lanczos")
    print(f"wrote {stem}." + " / .".join(vector + bitmap))


def sheet_figure(npz: Path, stem: Path, title: str = SECTION_TITLES["sheet"], letters: str = "abc",
                 formats=FORMATS) -> None:
    """The sheet panels of fig:tissue (a-c) for one sheet run."""
    def build(exts, interp_map, _interp_img):
        z2 = np.load(npz)
        page = _Page(TOP + _sheet_height())
        _draw_sheet(page, page.H - TOP, z2, title, letters, interp_map)
        page.save(stem, exts)
    _write(build, stem, formats)


def block_figure(npz: Path, renders: Path, stem: Path, title: str = SECTION_TITLES["block"],
                 letters: str = "def", formats=FORMATS) -> None:
    """The block panels of fig:tissue (d-f) for one block run (renders from ``render_cutaways``)."""
    def build(exts, _interp_map, interp_img):
        z3 = np.load(npz)
        page = _Page(TOP + _block_height(_render_height(renders)))
        _draw_block(page, page.H - TOP, z3, renders, title, letters, interp_img)
        page.save(stem, exts)
    _write(build, stem, formats)


def tissue_figure(sheet_npz: Path, block_npz: Path, renders: Path, stem: Path, formats=FORMATS) -> None:
    """Manuscript fig:tissue: the sheet (a-c) above the block (d-f), separated by a line."""
    def build(exts, interp_map, interp_img):
        z2, z3 = np.load(sheet_npz), np.load(block_npz)
        page = _Page(TOP + _sheet_height() + 2 * GAP_SEP + _block_height(_render_height(renders)))
        y_c = _draw_sheet(page, page.H - TOP, z2, SECTION_TITLES["sheet"], "abc", interp_map)
        y_sep = y_c - XL - GAP_SEP
        page.separator(y_sep)
        _draw_block(page, y_sep - GAP_SEP, z3, renders, SECTION_TITLES["block"], "def", interp_img)
        page.save(stem, exts)
    _write(build, stem, formats)


def controls_figure(hom_npz: Path, hom_renders: Path, strong_npz: Path, strong_renders: Path, stem: Path,
                    formats=FORMATS) -> None:
    """Supplementary fig:controls3d: the homogeneous block (a-c) above the strong-coupling block (d-f)."""
    def build(exts, _interp_map, interp_img):
        from PIL import Image
        size = Image.open(Path(hom_renders) / "render_b1_0.png").size     # both sections drawn at this size
        rh3 = _render_height(hom_renders)
        page = _Page(TOP + 2 * _block_height(rh3, grouped=False) + 2 * GAP_SEP)
        y_f = _draw_block(page, page.H - TOP, np.load(hom_npz), hom_renders, SECTION_TITLES["block_hom"], "abc",
                          interp_img, size)
        y_sep = y_f - XL - GAP_SEP
        page.separator(y_sep)
        _draw_block(page, y_sep - GAP_SEP, np.load(strong_npz), strong_renders, SECTION_TITLES["block_strong"],
                    "def", interp_img, size)
        page.save(stem, exts)
    _write(build, stem, formats)


# ======================================================================================================== videos
def compare_sheets(out: Path, dirs, labels, title: str | None = None) -> None:
    """Side-by-side video of sheet runs (tissue2d.npz): the voltage maps next to each other with the probe cells,
    the probe traces of every run below (one line style per run), 1 ms per frame, 30 frames per second."""
    import textwrap
    from fml_tissue.viz import video2d as V          # the colours, fonts and ffmpeg of the package's 2-D videos
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.patches import Circle
    zs = [np.load(Path(d) / "tissue2d.npz") for d in dirs]
    t = np.asarray(zs[0]["frame_time_ms"])
    for z in zs[1:]:
        if not (np.allclose(t, z["frame_time_ms"]) and np.array_equal(zs[0]["probe_cells"], z["probe_cells"])):
            raise SystemExit("the runs differ in their frames or probe cells")
    nx, ny = int(zs[0]["nx"]), int(zs[0]["ny"])
    vs = [np.asarray(z["frame_voltage_mv"], dtype=np.float32) for z in zs]
    lo = float(np.floor(min(v.min() for v in vs) / 10.0) * 10.0)
    hi = float(np.ceil(max(np.percentile(v, 99.9) for v in vs) / 10.0) * 10.0)
    cx, cy = (float(c) for c in zs[0]["circle_center"])
    rad = float(zs[0]["circle_radius"])
    probes = np.asarray(zs[0]["probe_cells"])
    stages = np.asarray(zs[0]["pacing_stages"]).reshape(-1, 2)
    pacing = ", ".join(f"{int(n)} x {b:g} ms" for b, n in stages)
    n = len(zs)
    dpi = 100
    width_px = 2 * int(round((4.6 * n + 0.6) * dpi / 2))          # even frame sizes for H.264 (yuv420p)
    fig = plt.figure(figsize=(width_px / dpi, 760 / dpi))
    gs = fig.add_gridspec(2, n + 1, width_ratios=(1.0,) * n + (0.05,), height_ratios=(1.0, 0.62), left=0.05,
                          right=0.95, top=0.84, bottom=0.15, wspace=0.12, hspace=0.38)
    axes = [fig.add_subplot(gs[0, k]) for k in range(n)]
    cax = fig.add_subplot(gs[0, n])
    ax_tr = fig.add_subplot(gs[1, :n])
    fig.suptitle(title or "2-D sheet: the three tissues under the same pacing", fontsize=13, color=V.INK, x=0.05,
                 ha="left", y=0.975)
    fig.text(0.05, 0.93, textwrap.fill(f"{nx} x {ny} cells, disk radius {rad:g} (dashed), left-edge stimulus; "
                                       f"cycle lengths {pacing}; {str(zs[0]['scheme'])} scheme; 1 ms per frame, "
                                       "30 ms per second", 200), fontsize=9.5, color=V.INK_2, ha="left", va="top")
    ims = []
    for ax, v, lab in zip(axes, vs, labels):
        im = ax.imshow(v[0].reshape(ny, nx), origin="lower", extent=(0, nx, 0, ny), cmap=V.VOLTAGE_CMAP, vmin=lo,
                       vmax=hi, interpolation="nearest", animated=True)
        ax.add_patch(Circle((cx, cy), rad, fill=False, ec=V.INK, lw=0.9, ls=(0, (3, 3)), zorder=4))
        for k, c in enumerate(probes):
            ax.plot(int(c) % nx + 0.5, int(c) // nx + 0.5, marker="o", ms=6, mec="white", mew=1.0,
                    mfc=V.CATEGORICAL[k % len(V.CATEGORICAL)], zorder=6)
        ax.set(xlim=(0, nx), ylim=(0, ny), aspect="equal", xlabel="cell column")
        ax.set_title(lab, loc="left", fontsize=10.5, color=V.INK)
        ims.append(im)
    axes[0].set_ylabel("cell row")
    cb = fig.colorbar(ims[0], cax=cax)
    cb.set_label("membrane voltage (mV)", color=V.INK_2)
    time_text = fig.text(0.95, 0.975, "t = 0 ms", fontsize=13, color=V.INK, ha="right", va="top")
    styles = ["-", (0, (4, 3)), (0, (1, 1.5))]
    for j, (z, lab) in enumerate(zip(zs, labels)):
        p = np.asarray(z["probe_voltage_mv"])
        tt = np.asarray(z["step_time_ms"]) if p.shape[0] != t.size else t
        for k in range(len(probes)):
            ax_tr.plot(tt, p[:, k], lw=1.3 if j == 0 else 1.1, color=V.CATEGORICAL[k % len(V.CATEGORICAL)],
                       ls=styles[j % len(styles)], label=f"P{k + 1}" if j == 0 else None)
        ax_tr.plot([], [], color=V.INK_2, lw=1.2, ls=styles[j % len(styles)], label=lab.replace("\n", " "))
    ax_tr.set(xlabel="time (ms)", ylabel="membrane voltage (mV)", xlim=(t[0], t[-1]))
    ax_tr.grid(True, axis="y")
    ax_tr.legend(loc="upper left", bbox_to_anchor=(0.0, -0.22), ncol=len(probes) + n, fontsize=8.5, frameon=False)
    cursor = ax_tr.axvline(t[0], color=V.INK, lw=1.0, alpha=0.8, zorder=6, clip_on=False)
    matplotlib.rcParams["animation.ffmpeg_path"] = V.ffmpeg_exe()
    writer = FFMpegWriter(fps=30, codec="libx264", bitrate=5000,
                          extra_args=["-pix_fmt", "yuv420p", "-preset", "medium"])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(out), dpi=dpi):
        for i in range(t.size):
            for im, v in zip(ims, vs):
                im.set_data(v[i].reshape(ny, nx))
            time_text.set_text(f"t = {t[i]:.0f} ms")
            cursor.set_xdata([t[i], t[i]])
            writer.grab_frame()
    plt.close(fig)
    print(f"{out}: {t.size} frames")


def compare_videos(out: Path, videos, labels, scale: float = 0.55, bar: int = 40) -> None:
    """Side-by-side video of render3d probe videos of the same window: each frame scaled by ``scale``, a title
    bar with one label per video above them."""
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont
    readers = [imageio.get_reader(str(v)) for v in videos]
    fps = float(readers[0].get_meta_data().get("fps", 25))
    font = None
    for name in ("arial.ttf", "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            font = ImageFont.truetype(name, 24)
            break
        except OSError:
            continue
    font = font or ImageFont.load_default()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(str(out), fps=fps, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=1)
    n = 0
    try:
        for frames in zip(*readers):
            ims = [Image.fromarray(f) for f in frames]
            ims = [im.resize((int(round(im.width * scale)) // 2 * 2, int(round(im.height * scale)) // 2 * 2),
                             Image.LANCZOS) for im in ims]
            h = max(im.height for im in ims)
            wid = sum(im.width for im in ims)
            canvas = Image.new("RGB", (wid, h + bar), (255, 255, 255))
            d = ImageDraw.Draw(canvas)
            x = 0
            for im, lab in zip(ims, labels):
                canvas.paste(im, (x, bar))
                tw = d.textlength(lab, font=font)
                d.text((x + (im.width - tw) / 2, 7), lab, fill=(0, 0, 0), font=font)
                if x:
                    d.line([(x, 0), (x, h + bar)], fill=(0, 0, 0), width=2)
                x += im.width
            w.append_data(np.asarray(canvas))
            n += 1
    finally:
        w.close()
        for r in readers:
            r.close()
    print(f"{out}: {n} frames at {fps:g} fps")


# ========================================================================================================== main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="numsim.py paper_tissue", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sheet-archive"); p.add_argument("run", type=Path); p.add_argument("out", type=Path)
    p = sub.add_parser("beats"); p.add_argument("run", type=Path)
    p = sub.add_parser("renders"); p.add_argument("run", type=Path); p.add_argument("out", type=Path)
    p.add_argument("--beat", type=int, default=BEAT_BLOCK_B)
    p.add_argument("--times", type=int, nargs=5, default=TIMES_BLOCK_B)
    p = sub.add_parser("sheet-figure"); p.add_argument("npz", type=Path); p.add_argument("stem", type=Path)
    p.add_argument("--title", default=SECTION_TITLES["sheet"]); p.add_argument("--letters", default="abc")
    p = sub.add_parser("block-figure"); p.add_argument("npz", type=Path); p.add_argument("renders", type=Path)
    p.add_argument("stem", type=Path)
    p.add_argument("--title", default=SECTION_TITLES["block"]); p.add_argument("--letters", default="def")
    p = sub.add_parser("tissue-figure")
    for k in ("sheet_npz", "block_npz", "renders", "stem"):
        p.add_argument(k, type=Path)
    p = sub.add_parser("controls-figure")
    for k in ("hom_npz", "hom_renders", "strong_npz", "strong_renders", "stem"):
        p.add_argument(k, type=Path)
    p = sub.add_parser("compare-sheets"); p.add_argument("out", type=Path); p.add_argument("dirs", type=Path, nargs="+")
    p.add_argument("--labels", nargs="+", required=True); p.add_argument("--title", default=None)
    p = sub.add_parser("compare-videos"); p.add_argument("out", type=Path)
    p.add_argument("videos", type=Path, nargs="+"); p.add_argument("--labels", nargs="+", required=True)
    for name in ("sheet-figure", "block-figure", "tissue-figure", "controls-figure"):
        sub.choices[name].add_argument("--formats", nargs="+", default=list(FORMATS), choices=FORMATS)
    a = ap.parse_args(argv)
    if a.cmd == "sheet-archive":
        sheet_archive(a.run, a.out)
    elif a.cmd == "beats":
        beat_table(a.run)
    elif a.cmd == "renders":
        render_cutaways(a.run, a.out, a.beat, a.times)
    elif a.cmd == "sheet-figure":
        sheet_figure(a.npz, a.stem, a.title, a.letters, a.formats)
    elif a.cmd == "block-figure":
        block_figure(a.npz, a.renders, a.stem, a.title, a.letters, a.formats)
    elif a.cmd == "tissue-figure":
        tissue_figure(a.sheet_npz, a.block_npz, a.renders, a.stem, a.formats)
    elif a.cmd == "controls-figure":
        controls_figure(a.hom_npz, a.hom_renders, a.strong_npz, a.strong_renders, a.stem, a.formats)
    elif a.cmd == "compare-sheets":
        if len(a.labels) != len(a.dirs):
            ap.error("one label per run folder")
        compare_sheets(a.out, a.dirs, [s.replace("\\n", "\n") for s in a.labels], a.title)
    elif a.cmd == "compare-videos":
        if len(a.labels) != len(a.videos):
            ap.error("one label per video")
        compare_videos(a.out, a.videos, a.labels)
    return 0


if __name__ == "__main__":
    sys.exit(main())
