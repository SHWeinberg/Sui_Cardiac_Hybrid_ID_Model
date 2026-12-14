"""Small vector library for drawing circuit schematics in mm coordinates (matplotlib)."""
import numpy as np
from matplotlib.patches import Circle, Rectangle, Polygon, FancyBboxPatch, Arc, PathPatch
from matplotlib.path import Path

# ---------------------------------------------------------------- style
LW = 0.75          # wire width (pt)
LW_PLATE = 1.25    # capacitor plates (pt)
BLACK = "#1a1a1a"
BLUE = "#1f5fa8"   # ID membrane / ID quantities
RED = "#c4262e"    # cleft quantities
PURPLE = "#6a3d9a" # port currents I_cleft (QoI)
GREY = "#a6a6a6"   # lateral membrane outline
GREY_D = "#6b6b6b"
TEAL = "#1b8a7a"   # Na channel availability (hj)
CELLFILL = "#f4f4f2"
BLUE_L = "#8fb0d9"  # ID membrane outline (light)


def _a(p):
    return np.asarray(p, dtype=float)


def _uv(p0, p1):
    d = _a(p1) - _a(p0)
    L = np.hypot(*d)
    u = d / L
    n = np.array([-u[1], u[0]])
    return u, n, L


def wire(ax, pts, color=BLACK, lw=LW, ls="-", z=2, **kw):
    pts = np.asarray(pts, float)
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, ls=ls, zorder=z,
            solid_capstyle="round", solid_joinstyle="round",
            dash_capstyle="round", **kw)


def zigzag_points(p0, p1, L=3.4, A=0.55, n=6, center=None):
    """Polyline p0 -> zigzag (length L, amplitude A, n half-periods) -> p1."""
    u, nv, Ltot = _uv(p0, p1)
    p0, p1 = _a(p0), _a(p1)
    c = (p0 + p1) / 2 if center is None else _a(center)
    s = c - u * L / 2
    e = c + u * L / 2
    pts = [p0, s]
    for k in range(n):
        t = (k + 0.5) / n
        sign = 1 if k % 2 == 0 else -1
        pts.append(s + u * L * t + nv * A * sign)
    pts += [e, p1]
    return np.array(pts)


def resistor(ax, p0, p1, L=3.4, A=0.55, n=6, color=BLACK, lw=LW, center=None, z=2):
    wire(ax, zigzag_points(p0, p1, L, A, n, center), color=color, lw=lw, z=z)


def capacitor(ax, p0, p1, gap=0.75, plate=2.6, color=BLACK, lw=LW, plate_color=None, center=None, z=3):
    u, nv, L = _uv(p0, p1)
    p0, p1 = _a(p0), _a(p1)
    c = (p0 + p1) / 2 if center is None else _a(center)
    a = c - u * gap / 2
    b = c + u * gap / 2
    wire(ax, [p0, a], color=color, lw=lw, z=z)
    wire(ax, [b, p1], color=color, lw=lw, z=z)
    pc = plate_color or color
    for q in (a, b):
        wire(ax, [q - nv * plate / 2, q + nv * plate / 2], color=pc, lw=LW_PLATE, z=z)


def ionbox(ax, p0, p1, L=3.0, W=1.15, color=BLACK, lw=LW, center=None, fc="white", z=3):
    """Nonlinear (ionic) membrane current: IEC-style box."""
    u, nv, Ltot = _uv(p0, p1)
    p0, p1 = _a(p0), _a(p1)
    c = (p0 + p1) / 2 if center is None else _a(center)
    a = c - u * L / 2
    b = c + u * L / 2
    wire(ax, [p0, a], color=color, lw=lw, z=z)
    wire(ax, [b, p1], color=color, lw=lw, z=z)
    corners = [a + nv * W / 2, b + nv * W / 2, b - nv * W / 2, a - nv * W / 2]
    ax.add_patch(Polygon(corners, closed=True, fc=fc, ec=color, lw=lw, zorder=z + 0.1, joinstyle="miter"))


def ground(ax, p, up=False, color=BLACK, lw=LW, lead=0.7, z=2):
    p = _a(p)
    s = 1.0 if up else -1.0
    q = p + np.array([0, s * lead])
    wire(ax, [p, q], color=color, lw=lw, z=z)
    for k, hw in enumerate((1.25, 0.8, 0.35)):
        y = q[1] + s * 0.45 * k
        wire(ax, [(q[0] - hw, y), (q[0] + hw, y)], color=color, lw=lw, z=z)


def node(ax, p, r=0.42, color=BLACK, z=6):
    ax.add_patch(Circle(_a(p), r, fc=color, ec="none", zorder=z))


def hline_with_hop(ax, x0, x1, y, hops, r=0.65, color=BLACK, lw=LW, zig=None, z=2):
    """Horizontal wire x0->x1 at height y with semicircular hops (centres in `hops`).
    zig = (xc, L, A, n): optional resistor zigzag on the same wire."""
    pts = [(x0, y)]
    events = []
    for xc in hops:
        events.append(("hop", xc))
    if zig is not None:
        events.append(("zig", zig[0]))
    events.sort(key=lambda e: e[1])
    for kind, xc in events:
        if kind == "hop":
            pts.append((xc - r, y))
            th = np.linspace(np.pi, 0, 25)
            pts += list(zip(xc + r * np.cos(th), y + r * np.sin(th)))
            pts.append((xc + r, y))
        else:
            _, L, A, n = zig
            zz = zigzag_points((xc - L / 2, y), (xc + L / 2, y), L, A, n)
            pts += [tuple(p) for p in zz]
    pts.append((x1, y))
    wire(ax, pts, color=color, lw=lw, z=z)


def current_arrow(ax, p0, p1, color=PURPLE, lw=0.9, head=1.1, z=7):
    """Short filled arrowhead drawn on a wire from p0 toward p1 (arrow centred between)."""
    u, nv, L = _uv(p0, p1)
    c = (_a(p0) + _a(p1)) / 2
    tip = c + u * head * 0.55
    base = c - u * head * 0.45
    tri = [tip, base + nv * head * 0.42, base - nv * head * 0.42]
    ax.add_patch(Polygon(tri, closed=True, fc=color, ec=color, lw=0.3, zorder=z))


def arrowhead(ax, tip, direction, size=1.0, color=BLACK, z=7):
    d = _a(direction) / np.hypot(*direction)
    nv = np.array([-d[1], d[0]])
    tip = _a(tip)
    base = tip - d * size
    tri = [tip, base + nv * size * 0.40, base - nv * size * 0.40]
    ax.add_patch(Polygon(tri, closed=True, fc=color, ec=color, lw=0.3, zorder=z))


def diamond_source(ax, c, a=2.4, b=1.8, color=BLACK, lw=LW, arrow_color=None, fc="white", z=4):
    """Dependent (controlled) current source, arrow pointing down (-y)."""
    c = _a(c)
    pts = [c + (0, a), c + (b, 0), c - (0, a), c - (b, 0)]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=color, lw=lw, zorder=z, joinstyle="miter"))
    ac = arrow_color or color
    wire(ax, [c + (0, a * 0.55), c - (0, a * 0.25)], color=ac, lw=lw, z=z + 0.2)
    arrowhead(ax, c - (0, a * 0.58), (0, -1), size=a * 0.38, color=ac, z=z + 0.3)


def cell_outline(ax, x_open, x_edge, y0, y1, r=2.2, side="right", edge_color=GREY,
                 id_color=None, lw=1.1, fill=CELLFILL, z=0.5):
    """Open-ended rounded cell outline. side='right': cell extends left from x_edge (open at x_open)."""
    s = 1 if side == "right" else -1
    # straight edges
    xe = x_edge
    th = np.linspace(0, np.pi / 2, 20)
    # corner arcs
    top = [(x_open, y1), (xe - s * r, y1)]
    arc_tr = [(xe - s * r + s * r * np.sin(t), y1 - r + r * np.cos(t)) for t in th]
    side_pts = [(xe, y1 - r), (xe, y0 + r)]
    arc_br = [(xe - s * r + s * r * np.cos(t), y0 + r - r * np.sin(t)) for t in th]
    bot = [(xe - s * r, y0), (x_open, y0)]
    outline = top + arc_tr + side_pts + arc_br + bot
    xs = [p[0] for p in outline]
    ys = [p[1] for p in outline]
    if fill:
        ax.fill(xs, ys, color=fill, zorder=z - 0.2, lw=0)
    ax.plot(xs, ys, color=edge_color, lw=lw, zorder=z, solid_capstyle="butt")
    if id_color:
        ax.plot([xe, xe], [y0 + r, y1 - r], color=id_color, lw=lw * 1.15, zorder=z + 0.05,
                solid_capstyle="butt")
