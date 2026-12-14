"""Figure 1: from the intercalated disk to the FML surrogate.

    python make_figure.py          ->  ../Figure1.png   (600 dpi)

Drawn by code (matplotlib) from the two images of this folder; no simulation data.

a  SEM of a ventricular intercalated disk (Zhang et al. 1996, Fig. 6)
b  FEM ID mesh partitioned into M_disk compartments (Sui et al.)
c  Electrical network of the FEM ID model for junction i+1/2 (vector redraw)
d  Same cells, junction replaced by the learned flow map N_theta
"""
import os
import sys
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Polygon
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from circuit_lib import *  # noqa

OUT = os.environ.get("FML_FIGURE_OUT") or os.path.dirname(HERE)       # FML_paper_figures/
SRC_SEM = os.path.join(HERE, "sem_Zhang1996_fig6_crop.png")
SRC_MESH = os.path.join(HERE, "mesh_panelA_clean.png")

mpl.rcParams.update({
    "font.family": ["Liberation Sans", "Arial"],   # Arial on Windows (same metrics)
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "mathtext.sf": "Liberation Sans",
    "mathtext.cal": "Liberation Sans:italic",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.linewidth": 0.5,
})

TS = 1.15     # text scale (2026-10-28: all text 15 % larger; the figure is printed at 165/180 of its size)
FS = 6.3 * TS     # standard label size (pt)
FS_S = 5.6 * TS   # small labels
FS_T = 7.0 * TS   # panel titles
FS_L = 8.0 * TS   # panel letters
MM = 1 / 25.4

W, H = 180.0, 156.0


def mm_axes(fig, x, y, w, h, frame=False):
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    if not frame:
        ax.axis("off")
    return ax


def T(ax, x, y, s, size=FS, color=BLACK, ha="center", va="center", **kw):
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, **kw)


def NTHETA(ax, x, y, size=8.0, color=BLACK, ha="center", va="center", sub=True):
    """Calligraphic N_theta (STIX for the calligraphic letter)."""
    s = r"$\mathcal{N}_{\theta}$" if sub else r"$\mathcal{N}$"
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, math_fontfamily="stix")


# =====================================================================
#  panel c: FEM ID circuit
# =====================================================================
def draw_fem_circuit(ax, show_box=True):
    AxL, AxR = np.array([9.0, 42.0]), np.array([77.0, 42.0])
    rows = [62.0, 42.0, 22.0]
    xP, xQ, xc = 27.0, 59.0, 43.0
    xa, xm, xb = 29.6, 33.6, 37.6          # pre-side block: outer bus, membrane, inner bus
    xb2, xm2, xa2 = 48.4, 52.4, 56.4       # post-side block
    dGJ, dION = 3.9, -2.9
    cy0, cy1 = 12.0, 70.0                  # cell outline y-range

    # --- cells (lateral membrane grey, ID membrane blue)
    cell_outline(ax, -3, xm, cy0, cy1, side="right", id_color=BLUE_L)
    cell_outline(ax, 89, xm2, cy0, cy1, side="left", id_color=BLUE_L)
    T(ax, 1.5, 67.6, r"Cell $i$", size=FS_T - 0.5, ha="left", va="top")
    T(ax, 84.5, 67.6, r"Cell $i{+}1$", size=FS_T - 0.5, ha="right", va="top")

    # --- axial nodes, membranes, links to the neighbouring junctions
    for Ax, sgn in ((AxL, -1), (AxR, 1)):
        x = Ax[0]
        wire(ax, [Ax, (x, 16)])
        wire(ax, [(x - 3.4, 16), (x + 3.4, 16)])
        wire(ax, [(x - 3.4, 8), (x + 3.4, 8)])
        capacitor(ax, (x - 3.4, 16), (x - 3.4, 8), center=(x - 3.4, cy0), plate=2.5)
        ionbox(ax, (x + 3.4, 16), (x + 3.4, 8), center=(x + 3.4, cy0), L=3.0, W=1.15)
        ground(ax, (x, 8))
        node(ax, Ax, r=0.62)
        for dy in (8.0, 0.0, -8.0):
            wire(ax, [Ax, Ax + np.array([sgn * 8.0, dy])], color=GREY_D, lw=0.8, ls=(0, (0.6, 1.6)))
    for x0, lab in ((AxL[0], r"$I_m^{\,i}$"), (AxR[0], r"$I_m^{\,i+1}$")):
        T(ax, x0 - 3.4 - 1.1, cy0 + 2.2, r"$C_m$", ha="right")
        T(ax, x0 + 3.4 + 1.0, cy0 + 2.2, lab, ha="left")
    T(ax, AxL[0] - 0.6, AxL[1] + 3.6, r"$\phi_m^{\,i}$", ha="right", size=FS + 0.5)
    T(ax, AxR[0] + 0.6, AxR[1] + 3.6, r"$\phi_m^{\,i+1}$", ha="left", size=FS + 0.5)

    # --- g_myo / M_disk links (axial node -> each ID compartment)
    for y in rows:
        resistor(ax, AxL, (xP, y), L=3.4)
        resistor(ax, AxR, (xQ, y), L=3.4)
    T(ax, (AxL[0] + xP) / 2, 43.6, r"$g_{\rm myo}/M_{\rm disk}$", size=FS_S, va="bottom")
    T(ax, (AxR[0] + xQ) / 2, 43.6, r"$g_{\rm myo}/M_{\rm disk}$", size=FS_S, va="bottom")

    # --- intracellular ID conductances between compartments
    for x in (xP, xQ):
        resistor(ax, (x, rows[0]), (x, rows[1]), L=3.4, color=BLUE)
        resistor(ax, (x, rows[1]), (x, rows[2]), L=3.4, color=BLUE)
    T(ax, xP + 2.7, 52.0, r"$g_{\rm ID}^{\,i+\frac{1}{2},j_1,j_2}$", size=FS_S, color=BLUE, rotation=90)
    T(ax, xQ - 2.7, 52.0, r"$g_{\rm ID}^{\,i+\frac{1}{2},j_1,j_2}$", size=FS_S, color=BLUE, rotation=90)

    # --- compartments
    for k, y in enumerate(rows):
        # buses
        wire(ax, [(xP, y), (xa, y)], color=BLUE)
        wire(ax, [(xa, y + dION), (xa, y + dGJ)], color=BLUE)
        wire(ax, [(xb, y + dION), (xb, y)])
        wire(ax, [(xa2, y + dION), (xa2, y + dGJ)], color=BLUE)
        wire(ax, [(xb2, y + dION), (xb2, y)])
        wire(ax, [(xa2, y), (xQ, y)], color=BLUE)
        # membrane patch = C || I_ion (the ID membrane line passes through the plates)
        capacitor(ax, (xa, y), (xb, y), center=(xm, y), plate=2.5, plate_color=BLUE)
        ionbox(ax, (xa, y + dION), (xb, y + dION), center=(xm, y + dION))
        capacitor(ax, (xb2, y), (xa2, y), center=(xm2, y), plate=2.5, plate_color=BLUE)
        ionbox(ax, (xb2, y + dION), (xa2, y + dION), center=(xm2, y + dION))
        # to the cleft node
        wire(ax, [(xb, y), (xc, y)])
        wire(ax, [(xc, y), (xb2, y)])
        # gap junction: pre bus -> post bus, hopping over the cleft column
        hline_with_hop(ax, xa, xa2, y + dGJ, hops=[xc], zig=(40.2, 3.0, 0.5, 6), color=BLACK)
        node(ax, (xP, y), color=BLUE)
        node(ax, (xQ, y), color=BLUE)
        node(ax, (xc, y), color=RED)
    T(ax, xc - 0.95, rows[1] + dGJ + 0.85, r"$g_{\rm gap}^{\,i+\frac{1}{2},j_2}$", size=FS_S, ha="right", va="bottom")

    # --- cleft column: bulk - g_b - c1 - g_c - c2 - g_c - c3 - g_b - bulk
    resistor(ax, (xc, rows[0]), (xc, 78.0), L=3.4, center=(xc, 73.6), color=RED)
    ground(ax, (xc, 78.0), up=True)
    resistor(ax, (xc, rows[0]), (xc, rows[1]), L=3.4, center=(xc, 52.0), color=RED)
    resistor(ax, (xc, rows[1]), (xc, rows[2]), L=3.4, center=(xc, 32.0), color=RED)
    resistor(ax, (xc, rows[2]), (xc, 7.6), L=3.4, center=(xc, 12.6), color=RED)
    ground(ax, (xc, 7.6))
    T(ax, xc - 1.0, 73.6, r"$g_b^{\,i+\frac{1}{2},j_1}$", size=FS_S, color=RED, ha="right")
    T(ax, xc - 1.0, 12.9, r"$g_b^{\,i+\frac{1}{2},j_3}$", size=FS_S, color=RED, ha="right")
    T(ax, xc - 1.0, 52.9, r"$g_c^{\,i+\frac{1}{2},j_1,j_2}$", size=FS_S, color=RED, ha="right")

    # --- node labels (rows = compartments j1, j2, j3; labels on row j1)
    T(ax, 23.9, rows[0] + 2.3, r"$\phi_{\rm pre}^{\,i,j_1}$", color=BLUE, ha="right")
    T(ax, 62.1, rows[0] + 2.3, r"$\phi_{\rm post}^{\,i+1,j_1}$", color=BLUE, ha="left")
    T(ax, 44.4, 56.2, r"$\phi_c^{\,i+\frac{1}{2},j_1}$", color=RED, ha="left", va="center")
    wire(ax, [(44.6, 57.6), (43.55, rows[0] - 0.75)], color=RED, lw=0.45)

    # --- membrane element labels (bottom row) with leaders
    yb = rows[2]
    T(ax, 21.0, 6.6, r"$C_{\rm pre}^{\,i,j_3}$", color=BLUE, ha="center")
    wire(ax, [(22.9, 7.9), (xm - 0.45, yb - 1.1)], color=BLUE, lw=0.45)
    T(ax, 30.6, 3.0, r"$I_{\rm pre}^{\,i,j_3}$", color=BLUE, ha="center")
    wire(ax, [(31.4, 4.3), (xm - 0.2, yb + dION - 0.65)], color=BLUE, lw=0.45)
    T(ax, 65.4, 6.6, r"$C_{\rm post}^{\,i+1,j_3}$", color=BLUE, ha="center")
    wire(ax, [(63.3, 7.9), (xm2 + 0.45, yb - 1.1)], color=BLUE, lw=0.45)
    T(ax, 55.4, 3.0, r"$I_{\rm post}^{\,i+1,j_3}$", color=BLUE, ha="center")
    wire(ax, [(54.6, 4.3), (xm2 + 0.2, yb + dION - 0.65)], color=BLUE, lw=0.45)

    # --- junction boundary and port currents
    bx0, bx1, by0, by1 = 24.3, 61.7, 1.2, 85.6
    if show_box:
        ax.add_patch(FancyBboxPatch((bx0, by0), bx1 - bx0, by1 - by0,
                                    boxstyle="round,pad=0,rounding_size=2.0",
                                    fc="none", ec=GREY_D, lw=0.7, ls=(0, (2.2, 1.6)), zorder=1))
        T(ax, bx0 + 1.4, by1 - 1.6, r"Junction $i{+}\frac{1}{2}$", size=FS_S + 0.3, color=GREY_D,
          ha="left", va="center")
        T(ax, bx1 - 1.4, by1 - 1.6, r"state $\mathbf{x}^{i+\frac{1}{2}}$", size=FS_S + 0.3, color=GREY_D,
          ha="right", va="center")
    for y in rows:
        for A, X, xb_ in ((AxL, xP, bx0), (AxR, xQ, bx1)):
            u = (np.array([X, y]) - A)
            u = u / np.hypot(*u)
            t = (xb_ - A[0]) / u[0]
            p = A + u * t
            current_arrow(ax, p - u * 1.0, p + u * 0.4, head=1.25)
    T(ax, 15.2, 59.0, r"$I_{\rm cleft,pre}^{\,i+\frac{1}{2}}$", color=PURPLE, ha="center", size=FS + 0.2)
    T(ax, 70.8, 59.0, r"$I_{\rm cleft,post}^{\,i+\frac{1}{2}}$", color=PURPLE, ha="center", size=FS + 0.2)


# =====================================================================
#  panel d: FML surrogate circuit
# =====================================================================
def draw_fml_circuit(ax):
    AxL, AxR = np.array([9.0, 26.0]), np.array([77.0, 26.0])
    cy0, cy1 = 9.0, 41.0
    xe_l, xe_r = 22.5, 63.5
    bx0, bx1, by0, by1 = 24.3, 61.7, 17.5, 85.6

    cell_outline(ax, -3, xe_l, cy0, cy1, side="right", id_color=BLUE_L)
    cell_outline(ax, 89, xe_r, cy0, cy1, side="left", id_color=BLUE_L)
    T(ax, xe_l - 1.6, 38.6, r"Cell $i$", size=FS_T - 0.5, ha="right", va="top")
    T(ax, xe_r + 1.6, 38.6, r"Cell $i{+}1$", size=FS_T - 0.5, ha="left", va="top")

    for Ax, sgn in ((AxL, -1), (AxR, 1)):
        x = Ax[0]
        wire(ax, [Ax, (x, 13)])
        wire(ax, [(x - 3.4, 13), (x + 3.4, 13)])
        wire(ax, [(x - 3.4, 5), (x + 3.4, 5)])
        capacitor(ax, (x - 3.4, 13), (x - 3.4, 5), center=(x - 3.4, cy0), plate=2.5)
        ionbox(ax, (x + 3.4, 13), (x + 3.4, 5), center=(x + 3.4, cy0), L=3.0, W=1.15)
        ground(ax, (x, 5))
        node(ax, Ax, r=0.62)
        # one port to the neighbouring junction (surrogate: a single connection per side)
        wire(ax, [Ax, Ax + np.array([sgn * 8.0, 0.0])], color=GREY_D, lw=0.8, ls=(0, (0.6, 1.6)))
    for x0, lab in ((AxL[0], r"$I_m^{\,i}$"), (AxR[0], r"$I_m^{\,i+1}$")):
        T(ax, x0 - 3.4 - 1.1, cy0 + 2.2, r"$C_m$", ha="right")
        T(ax, x0 + 3.4 + 1.0, cy0 + 2.2, lab, ha="left")
    T(ax, AxL[0] + 0.9, AxL[1] - 2.5, r"$\phi_m^{\,i}$", ha="left", size=FS + 0.5)
    T(ax, AxR[0] - 0.9, AxR[1] - 2.5, r"$\phi_m^{\,i+1}$", ha="right", size=FS + 0.5)

    # --- junction box (same footprint as in c)
    ax.add_patch(FancyBboxPatch((bx0, by0), bx1 - bx0, by1 - by0,
                                boxstyle="round,pad=0,rounding_size=2.0",
                                fc="#f6f2fa", ec=PURPLE, lw=0.8, ls=(0, (2.2, 1.6)), zorder=0.2))
    T(ax, bx0 + 1.4, by0 + 1.9, r"Junction $i{+}\frac{1}{2}$", size=FS_S + 0.3, color=PURPLE,
      ha="left", va="center")
    T(ax, bx1 - 1.4, by0 + 1.9, r"flow map", size=FS_S + 0.3, color=PURPLE, ha="right", va="center")

    # --- ports: two-port junction, no connection to the bulk
    yP = AxL[1]
    xo_l, xo_r = 38.0, 48.0            # output nodes of N_theta (pre, post)
    r_t = 0.55                         # port terminal radius
    wire(ax, [AxL, (bx0 - r_t, yP)])
    wire(ax, [AxR, (bx1 + r_t, yP)])
    for xt in (bx0, bx1):
        ax.add_patch(Circle((xt, yP), r_t, fc="white", ec=BLACK, lw=0.7, zorder=6))
    current_arrow(ax, (14.0, yP), (16.5, yP), head=1.25)
    current_arrow(ax, (72.0, yP), (69.5, yP), head=1.25)
    T(ax, 15.6, yP + 1.4, r"$I_{\rm cleft,pre}^{\,i+\frac{1}{2}}$", color=PURPLE, va="bottom", size=FS + 0.2)
    T(ax, 70.6, yP + 1.4, r"$I_{\rm cleft,post}^{\,i+\frac{1}{2}}$", color=PURPLE, va="bottom", size=FS + 0.2)

    # --- history strips (memory window): phi_m, gamma(hj) and I_cleft
    sx0, sx1 = 27.6, 58.4
    nS = 14
    xk = np.linspace(sx0 + 1.2, sx1 - 1.2, nS)       # t_{n-nM}, ..., t_n, t_{n+1}
    p_y0, p_y1 = 78.0, 82.0      # phi_m
    h_y0, h_y1 = 70.4, 74.4      # gamma (hj)
    i_y0, i_y1 = 61.0, 66.4      # I_cleft
    # target column t_{n+1}
    ax.add_patch(Rectangle((xk[-1] - 1.0, i_y0 - 0.2), 2.0, p_y1 - i_y0 + 0.4, fc="#e6dcf0", ec="none", zorder=0.6))
    for y0_, y1_ in ((p_y0, p_y1), (h_y0, h_y1), (i_y0, i_y1)):
        ax.add_patch(Rectangle((sx0, y0_), sx1 - sx0, y1_ - y0_, fc="white", ec=GREY_D, lw=0.5, zorder=0.5))
        for x in xk:
            wire(ax, [(x, y0_), (x, y1_)], color="#d9d9d9", lw=0.3, z=0.7)

    tt = np.linspace(0, 1, 300)
    tk = (xk - xk[0]) / (xk[-1] - xk[0])
    X = lambda t: xk[0] + t * (xk[-1] - xk[0])
    sig = lambda t, c, w: 1 / (1 + np.exp(-(t - c) / w))
    # source channels (schematic upstroke of cell i, then cell i+1)
    py = lambda f: p_y0 + 0.6 + f * (p_y1 - p_y0 - 1.2)
    hy = lambda f: h_y0 + 0.6 + f * (h_y1 - h_y0 - 1.2)
    phi_i = lambda t: 0.04 + 0.92 * sig(t, 0.30, 0.035)
    phi_j = lambda t: 0.04 + 0.92 * sig(t, 0.62, 0.035)
    hj_i = lambda t: 0.04 + 0.92 * (1 - sig(t, 0.40, 0.05))
    hj_j = lambda t: 0.04 + 0.92 * (1 - sig(t, 0.72, 0.05))
    for f, Y, col, ls in ((phi_i, py, BLACK, "-"), (phi_j, py, BLACK, (0, (2.2, 1.2))),
                          (hj_i, hy, TEAL, "-"), (hj_j, hy, TEAL, (0, (2.2, 1.2)))):
        ax.plot(X(tt), Y(f(tt)), color=col, lw=0.7, ls=ls, zorder=2, dash_capstyle="butt")
        ax.plot(xk, Y(f(tk)), "o", ms=1.5, mfc=col, mec="none", zorder=3)
    # cleft currents (schematic)
    iy = lambda f: (i_y0 + i_y1) / 2 + f * (i_y1 - i_y0 - 1.4) / 2
    I_pre = lambda t: -0.95 * np.exp(-((t - 0.33) / 0.05) ** 2) + 0.45 * np.exp(-((t - 0.45) / 0.07) ** 2)
    I_post = lambda t: 0.85 * np.exp(-((t - 0.36) / 0.06) ** 2) - 0.9 * np.exp(-((t - 0.65) / 0.05) ** 2)
    mask = tt <= tk[-2] + 1e-9
    for f, ls in ((I_pre, "-"), (I_post, (0, (2.2, 1.2)))):
        ax.plot(X(tt[mask]), iy(f(tt[mask])), color=PURPLE, lw=0.7, ls=ls, zorder=2, dash_capstyle="butt")
        ax.plot(xk[:-1], iy(f(tk[:-1])), "o", ms=1.5, mfc=PURPLE, mec="none", zorder=3)
        ax.plot([xk[-1]], [iy(f(tk[-1]))], "o", ms=2.3, mfc="white", mec=PURPLE, mew=0.6, zorder=3)
    # strip labels (as in eq:source / eq:fml_source)
    T(ax, sx0 + 0.1, p_y1 + 0.45, r"$\phi_m^{\,i},\ \phi_m^{\,i+1}$", size=FS_S + 0.2, ha="left", va="bottom")
    T(ax, sx0 + 0.1, h_y1 + 0.45, r"$\gamma(hj)^{i},\ \gamma(hj)^{i+1}$", size=FS_S + 0.2, ha="left",
      va="bottom", color=TEAL)
    T(ax, sx0 + 0.1, i_y1 + 0.45, r"$\mathbf{I}_{n-n_M:n}$", size=FS_S + 0.2, ha="left", va="bottom",
      color=PURPLE)
    # time labels
    T(ax, xk[0], i_y0 - 0.5, r"$t_{n-n_M}$", size=FS_S, va="top")
    T(ax, xk[-2] - 0.4, i_y0 - 0.5, r"$t_n$", size=FS_S, va="top", ha="right")
    T(ax, xk[-1] + 0.35, i_y0 - 0.5, r"$t_{n+1}$", size=FS_S, va="top", ha="center")

    # --- sense lines: each cell -> its phi_m and gamma(hj) channels (fork into both strips)
    yp, yh = (p_y0 + p_y1) / 2, (h_y0 + h_y1) / 2
    ysense = (yp + yh) / 2
    for Ax, xedge, lab in ((AxL, sx0, r"$\phi_m^{\,i},\ \gamma(hj)^{i}$"),
                           (AxR, sx1, r"$\phi_m^{\,i+1},\ \gamma(hj)^{i+1}$")):
        x = Ax[0]
        sg = np.sign(xedge - x)              # +1: line runs to the right
        xfork = xedge - sg * 1.75
        wire(ax, [(x, Ax[1] + 0.8), (x, ysense), (xfork, ysense)], color=GREY_D, lw=0.6, ls=(0, (2.0, 1.2)))
        wire(ax, [(xfork, yh), (xfork, yp)], color=GREY_D, lw=0.6)
        for y in (yp, yh):
            wire(ax, [(xfork, y), (xedge - sg * 1.0, y)], color=GREY_D, lw=0.6)
            arrowhead(ax, (xedge, y), (sg, 0), size=1.0, color=GREY_D)
        T(ax, (24.3 - 0.8) if sg > 0 else (61.7 + 0.8), ysense + 1.0, lab, size=FS_S + 0.2,
          ha="right" if sg > 0 else "left", va="bottom", color=GREY_D)   # outside the junction box

    # --- network (vertical FNN)
    layers_y = [52.9, 50.0, 47.1, 44.2, 41.3, 37.7]
    widths = [8, 6, 6, 6, 6, 2]
    xs_layer = []
    for n_, y in zip(widths, layers_y):
        if n_ == 2:
            xs_layer.append(np.array([38.0, 48.0]))
        else:
            xs_layer.append(np.linspace(43 - (n_ - 1) * 1.9 / 2 * (1.0 if n_ == 8 else 1.25),
                                        43 + (n_ - 1) * 1.9 / 2 * (1.0 if n_ == 8 else 1.25), n_))
    for k in range(len(layers_y) - 1):
        for xa_ in xs_layer[k]:
            for xb_ in xs_layer[k + 1]:
                wire(ax, [(xa_, layers_y[k]), (xb_, layers_y[k + 1])], color="#c8c8c8", lw=0.25, z=1)
    for k, (xsl, y) in enumerate(zip(xs_layer, layers_y)):
        last = k == len(layers_y) - 1
        for x in xsl:
            ax.add_patch(Circle((x, y), 0.62 if not last else 0.85,
                                fc=(PURPLE if last else ("white" if k == 0 else "#7d7d7d")),
                                ec=(PURPLE if last else GREY_D), lw=0.45, zorder=3))
    # strip -> input layer
    wire(ax, [(43, i_y0 - 0.2), (43, layers_y[0] + 1.6)], color=GREY_D, lw=0.6)
    arrowhead(ax, (43, layers_y[0] + 0.85), (0, -1), size=1.1, color=GREY_D)
    NTHETA(ax, 30.0, 46.5, size=9.0 * TS)

    # --- outputs drive the two ports directly
    for xo, xt in ((xo_l, bx0), (xo_r, bx1)):
        sgn = 1 if xt < xo else -1
        wire(ax, [(xt + sgn * r_t, yP), (xo, yP), (xo, layers_y[-1] - 0.85)], color=PURPLE, lw=0.8)
    T(ax, 43.0, layers_y[-1], r"$\mathbf{I}_{n+1}$", size=FS, color=PURPLE)

    # --- feedback: I_{n+1} appended to the history, window shifted n -> n+1
    xf = 60.3
    wire(ax, [(48.85, layers_y[-1]), (xf, layers_y[-1]), (xf, (i_y0 + i_y1) / 2), (sx1 + 1.3, (i_y0 + i_y1) / 2)],
         color=PURPLE, lw=0.6)
    arrowhead(ax, (sx1, (i_y0 + i_y1) / 2), (-1, 0), size=1.15, color=PURPLE)
    T(ax, xf - 0.9, 48.5, r"$n\rightarrow n{+}1$", size=FS_S - 0.3, color=PURPLE, rotation=90, ha="center")


# =====================================================================
#  assemble
# =====================================================================
def heading(fig, x, y, letter, title):
    fig.text(x / W, y / H, letter, fontsize=FS_L, fontweight="bold", ha="left", va="baseline")
    fig.text((x + 4.0) / W, y / H, title, fontsize=FS_T, ha="left", va="baseline")


def flow_arrow(fig, x0, y0, x1, y1, color="#8c8c8c"):
    ax = fig.add_axes([0, 0, 1, 1], facecolor="none")
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color=color, lw=1.3,
                                shrinkA=0, shrinkB=0))
    return ax


def build(path_stem, exts=("pdf", "svg"), interp="none"):
    """interp='none' embeds the raster panels unresampled in vector output."""
    fig = plt.figure(figsize=(W * MM, H * MM))

    # ---------------- row 1
    r1_y, r1_h = 98.0, 50.0
    top = r1_y + r1_h
    sem = Image.open(SRC_SEM)
    ah = 46.5
    aw = ah * sem.width / sem.height
    axa = mm_axes(fig, 0.0, top - ah, aw, ah)
    axa.imshow(np.asarray(sem), cmap="gray", vmin=0, vmax=255, extent=(0, aw, 0, ah), interpolation=interp)
    # scale bar (5 um, from the original x2,800 magnification at 300 dpi)
    px_per_um = SEM_PX_PER_UM
    bar = 5.0 * px_per_um * aw / sem.width
    axa.add_patch(Rectangle((aw - 3.0 - bar, 2.6), bar, 0.9, fc="white", ec="none", zorder=5))
    T(axa, aw - 3.0 - bar / 2, 4.2, "5 µm", size=FS, color="white", va="bottom")
    heading(fig, 0.0, top + 3.0, "a", "ID (SEM)")

    # (b) example FEM ID mesh with its legend underneath
    mesh = Image.open(SRC_MESH)
    bx = aw + 8.5
    bh = 40.5
    bw = bh * mesh.width / mesh.height
    axb = mm_axes(fig, bx, top - bh, bw, bh)
    axb.imshow(np.asarray(mesh), extent=(0, bw, 0, bh), interpolation=interp)
    heading(fig, bx, top + 3.0, "b", "FEM ID mesh")
    flow_arrow(fig, aw + 1.4, top - ah / 2, bx - 1.0, top - ah / 2)

    lh = r1_h - bh - 0.6
    axl = mm_axes(fig, bx, r1_y, bw, lh)

    def inline(ax, x, y, parts, size=FS_S):
        """Draw text parts [(string, colour), ...] one after another on a line."""
        r = fig.canvas.get_renderer()
        for txt, col in parts:
            t = ax.text(x, y, txt, fontsize=size, color=col, ha="left", va="center")
            bb = t.get_window_extent(renderer=r).transformed(ax.transData.inverted())
            x = bb.x1
        return x

    y1, y2 = lh - 2.4, lh - 6.6
    for k, c in enumerate(["#7a5a8c", "#5d8a6a", "#a35c5c", "#5f7fa6"]):
        axl.add_patch(Rectangle((0.2 + k * 1.35, y1 - 1.1), 1.2, 2.2, fc=c, ec="none", alpha=0.75))
    inline(axl, 6.0, y1, [(r"compartment $j$", BLACK)])
    axl.add_patch(Circle((27.6, y1), 0.6, fc=BLACK, ec="none"))
    inline(axl, 29.0, y1, [("cleft node ", BLACK), (r"$\phi_c^{\,i+\frac{1}{2},j}$", RED)])
    wire(axl, [(0.2, y2), (5.4, y2)], color="#5aa6d6", lw=1.6)
    xe = inline(axl, 6.0, y2, [("cleft coupling ", BLACK), (r"$g_c^{\,i+\frac{1}{2},j_1,j_2}$", RED)])
    inline(axl, max(xe + 2.5, 35.0), y2, [(r"$M_{\rm disk}=100$", BLACK)])

    # (c) the six ID geometries used for training, as a table (replaces the former Table 1)
    cx0 = bx + bw + 4.5
    heading(fig, cx0, top + 3.0, "c", "Training ID geometries")
    MESH_COLORS = ["#7b2cbf", "#00a676", "#b15928", "#e7298a", "#4d4d4d", "#17becf"]   # as in the 1-D figures
    MESHES = [(10, 10), (70, 10), (30, 30), (50, 50), (10, 70), (70, 70)]               # (d_ip, d_p) in nm
    tw = W - cx0 - 1.0
    axt = mm_axes(fig, cx0, r1_y, tw, r1_h)
    col_x = [0.20 * tw, 0.58 * tw, 0.88 * tw]            # column centres: mesh, d_ip, d_p
    y_head = r1_h - 5.0
    row_h = 5.0
    lw_rule = 0.6
    x0r, x1r = 0.5, tw - 0.5
    wire(axt, [(x0r, y_head + 2.6), (x1r, y_head + 2.6)], color=BLACK, lw=lw_rule * 1.4)     # top rule
    T(axt, col_x[0], y_head, "Mesh", size=FS, ha="center")
    T(axt, col_x[1], y_head, r"$d_{ip}$ (nm)", size=FS, ha="center")
    T(axt, col_x[2], y_head, r"$d_p$ (nm)", size=FS, ha="center")
    wire(axt, [(x0r, y_head - 2.6), (x1r, y_head - 2.6)], color=BLACK, lw=lw_rule)           # mid rule
    for k, ((dip, dp), col) in enumerate(zip(MESHES, MESH_COLORS)):
        y = y_head - 2.6 - row_h * (k + 0.5) - 0.3
        axt.plot([col_x[0]], [y], "o", ms=8.0, mfc=col, mec="none", zorder=3)
        T(axt, col_x[0], y - 0.15, f"{k + 1}", size=FS_S, color="white", fontweight="bold", zorder=4)
        T(axt, col_x[1], y, f"{dip}", size=FS)
        T(axt, col_x[2], y, f"{dp}", size=FS)
    y_bot = y_head - 2.6 - row_h * len(MESHES) - 0.6
    wire(axt, [(x0r, y_bot), (x1r, y_bot)], color=BLACK, lw=lw_rule * 1.4)                   # bottom rule
    T(axt, x0r, y_bot - 2.6, "All meshes: $d=5$ µm,", size=FS_S, color=GREY_D, ha="left")
    T(axt, x0r, y_bot - 6.0, "$h_{ip}=3.2$ µm, $A_f=0$ nm", size=FS_S, color=GREY_D, ha="left")

    # ---------------- row 2
    r2_h = 89.0
    pw = 86.0
    axc = mm_axes(fig, 0.0, 0.0, pw, r2_h)
    draw_fem_circuit(axc)
    heading(fig, 0.0, r2_h + 2.8, "d", "FEM ID circuit")

    dx = W - pw - 1.6                    # room for the larger I_m^{i+1} label at the right edge
    axd = mm_axes(fig, dx, 0.0, pw, r2_h)
    draw_fml_circuit(axd)
    heading(fig, dx, r2_h + 2.8, "e", "FML surrogate")
    fa = flow_arrow(fig, pw + 0.8, 50.0, dx - 0.8, 50.0)

    for ext in exts:
        kw = dict(dpi=600) if ext in ("png", "tiff") else {}
        if ext == "tiff":
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(f"{path_stem}.{ext}", **kw)
    plt.close(fig)


if __name__ == "__main__":
    import os
    os.makedirs(OUT, exist_ok=True)
    # 300-dpi scan; printed magnification x2,800 -> 2.8 mm per um -> 33.07 px per um
    SEM_PX_PER_UM = 2.8 / 25.4 * 300
    build(f"{OUT}/Figure1", exts=("png",), interp="lanczos")       # add "tiff", or ("pdf", "svg") with interp="none"
    print("done")
