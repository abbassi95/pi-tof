"""Figure 1: the plate, the transducers and the damage positions, from above and in an oblique view."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .. import data
from .. import plotting as pl
from ..colors import PUBLICATION as C
from ..geometry import PLATE, TRANSDUCERS, Camera
from ..style import MM, new_figure

PLY_COLOURS = {0: "#1F2937", 45: "#64748B", 90: "#CBD5E1", -45: "#94A3B8"}
EXAMPLE_PATH = (4, 8)  # drawn in the figure, any path would do


def _dimension(ax, p, q, text, offset, rotation=0):
    """Dimension line in plate coordinates (cm)."""
    ax.annotate("", p, q, arrowprops={"arrowstyle": "<|-|>", "lw": 0.5, "color": C.muted, "mutation_scale": 4.5,
                                     "shrinkA": 0, "shrinkB": 0, "fc": C.muted}, annotation_clip=False)
    m = (np.array(p) + q) / 2 + offset
    ax.text(*m, text, ha="center", va="center", rotation=rotation, fontsize=7, color=C.muted)


def setup():
    from laminate import LAYUP, THICKNESS

    fig = new_figure(180 * MM, 92 * MM)
    ax = pl.axes_mm(fig, 13, 12, 72, 72)
    pl.plate_axes(ax)
    for p in range(36):
        pl.draw_path(ax, p, lw=0.35, color="#CBD5E1")
    a, s = (TRANSDUCERS[n - 1] for n in EXAMPLE_PATH)
    d = data.truth()[data.EXAMPLE]
    ax.plot(*np.c_[a, s], color=C.ink, lw=1.0, ls=(0, (4, 2)), zorder=5)
    ax.plot(*np.c_[a, d, s], color=C.scatter, lw=1.3, zorder=5)
    pl.draw_network(ax, size=4.6, labels=True)
    T = data.truth()
    ax.plot(*T.T, "x", ms=2.6, mew=0.8, color=C.truth, zorder=9)
    # the 28 positions form seven groups of four
    for g, (dx, dy, ha) in zip(range(7), ((3.0, 0, "left"), (3.0, 0, "left"), (-3.0, 0, "right"), (3.0, 0, "left"),
                                         (-3.0, 0, "right"), (-3.2, 0, "right"), (3.0, 0, "left"))):
        c = T[4 * g:4 * g + 4].mean(0)
        ax.text(c[0] + dx, c[1] + dy, f"D{4 * g + 1}-D{4 * g + 4}", fontsize=6.6, color=C.truth, ha=ha, va="center",
                zorder=10, path_effects=pl.halo(width=2))
    _dimension(ax, (5, 50.9), (13, 50.9), "80 mm", (0, 1.4))
    _dimension(ax, (50.9, 47), (50.9, 50), "30 mm", (1.5, 0), 90)
    pl.panel_label(ax, "a", "", dx=-18, dy=6)

    x0 = 101
    ax = pl.axes_mm(fig, x0, 64, 74, 20)
    t = np.linspace(0, 125, 1500)
    b = np.sin(2 * np.pi * 0.04 * t) * np.sin(np.pi * t / 125) ** 2
    ax.plot(t, b, color=C.wave, lw=1.2)
    ax.plot(t, np.sin(np.pi * t / 125) ** 2, color=C.rule, lw=0.7, ls=(0, (3, 2)))
    ax.set(xlim=(0, 125), ylim=(-1.05, 1.05), xticks=[0, 62.5, 125], yticks=[-1, 0, 1], xlabel="Time (µs)",
           ylabel="Amplitude")
    ax.set_xticklabels(["0", "62.5", "125"])
    ax.yaxis.set_label_coords(-0.085, 0.5)
    pl.panel_label(ax, "b", "Excitation, 40 kHz, 5 cycles, Hann window", dx=-14, dy=4)

    ax = pl.axes_mm(fig, x0, 34, 34, 17)
    plies = list(LAYUP) + list(LAYUP)[::-1]
    h = THICKNESS * 1e3 / len(plies)
    for i, th in enumerate(plies):
        ax.barh(i * h + h / 2, 1, height=h, color=PLY_COLOURS[int(th)], ec="white", lw=0.4)
    ax.set(xlim=(0, 1), ylim=(0, THICKNESS * 1e3), xticks=[], yticks=[0, 1, 2], ylabel="$z$ (mm)")
    ax.spines["bottom"].set_visible(False)
    for i, th in enumerate((0, 45, -45, 90)):
        y = 0.86 - 0.24 * i
        ax.add_patch(Rectangle((1.08, y - 0.07), 0.09, 0.14, transform=ax.transAxes, clip_on=False,
                               color=PLY_COLOURS[th]))
        ax.text(1.21, y, f"{th}°", transform=ax.transAxes, va="center", fontsize=7)
    pl.panel_label(ax, "c", "16 plies of carbon fibre", dx=-14, dy=4)

    lines = (("Plate", "500 x 500 x 2 mm"), ("Transducers", "6 actuators, 6 sensors, 36 paths"),
             ("Damage", "added mass at 28 positions, one at a time"), ("Baselines", "60 measurements without damage"))
    for i, (k, v) in enumerate(lines):
        pl.text_mm(fig, x0, 22.5 - 4.6 * i, k, color=C.muted, fontsize=7.2)
        pl.text_mm(fig, x0 + 18, 22.5 - 4.6 * i, v, fontsize=7.2)
    k = pl.handles("actuator", "sensor")
    k += [Line2D([], [], color=C.ink, lw=1.0, ls=(0, (4, 2)), label="Direct wave"),
          Line2D([], [], color=C.scatter, lw=1.3, label="Scattered wave"),
          Line2D([], [], ls="", marker="x", ms=3.4, mew=0.9, color=C.truth, label="Damage position")]
    fig.legend(handles=k, loc="upper left", bbox_to_anchor=(145.5 / 180, 53.5 / 92), handlelength=1.8)
    return fig


def oblique():
    """Oblique view with a calculated wave field; the heights are exaggerated."""
    from ..surface import surface_image
    from ..waves import WaveField

    fig = new_figure(180 * MM, 88 * MM)
    cam = Camera(tilt=38, turn=-24)
    ax = pl.axes_mm(fig, 2, 1, 128, 86)
    ax.set_axis_off()
    d, act = data.truth()[data.EXAMPLE], EXAMPLE_PATH[0]
    w = WaveField(TRANSDUCERS[act - 1], d, n=400)
    t = 262e-6
    gain = 3.0
    view = (-39.5, 33.5, -24.5, 24.5)
    img = surface_image(cam, w.incident(t), gain * w.scattered(t), C, view, 1900, height=0.8, plate="#F1F5F9")
    th = 0.9  # drawn thickness, cm; the real plate is 0.2 cm thick
    for side, shade in ((np.array([[0, 0], [PLATE, 0]]), "#A3AFBF"), (np.array([[0, 0], [0, PLATE]]), "#C6CEDA")):
        p, q = cam.project(side[:, 0], side[:, 1]), cam.project(side[::-1, 0], side[::-1, 1], -th / np.cos(np.radians(38)))
        ax.fill(np.r_[p[0], q[0]], np.r_[p[1], q[1]], color=shade, lw=0, zorder=0)
    ax.imshow(img, origin="lower", extent=view, zorder=1, interpolation="antialiased")

    def at(p):
        return np.array(cam.project(p[0], p[1]))

    for i, p in enumerate(TRANSDUCERS, 1):
        q = at(p)
        ax.plot(*q, "o" if i <= 6 else "s", ms=6 if i == act else 4.6, zorder=6, mec=C.ink, mew=0.9,
                color=C.wave if i == act else (C.ink if i <= 6 else "white"))
        ax.annotate(f"T{i}", q, xytext=(0, 5 if i <= 6 else -5), textcoords="offset points", ha="center",
                    va="bottom" if i <= 6 else "top", fontsize=7, path_effects=pl.halo())
    s = TRANSDUCERS[EXAMPLE_PATH[1] - 1]
    ax.plot(*np.c_[at(TRANSDUCERS[act - 1]), at(s)], color=C.ink, lw=0.9, ls=(0, (4, 2)), zorder=5)
    ax.plot(*np.c_[at(TRANSDUCERS[act - 1]), at(d), at(s)], color=C.scatter, lw=1.3, zorder=5)
    pl.mark_truth(ax, at(d), size=7)
    for vec, name in (((9, 0), "$x$, 0°"), ((0, 9), "$y$, 90°")):
        o = np.array([-5.0, -5.0])
        ax.annotate("", at(o + vec), at(o), arrowprops={"arrowstyle": "-|>", "lw": 0.8, "color": C.ink, "shrinkA": 0,
                                                       "shrinkB": 0, "mutation_scale": 7})
        ax.text(*at(o + np.array(vec) * 1.28), name, ha="center", va="center", fontsize=7.5)
    ax.set_aspect("equal")
    ax.set(xlim=view[:2], ylim=view[2:])

    x, y = 130, 74
    notes = ((C.wave, "Incident A0 wave", "5-cycle burst at 40 kHz sent by T4.\nThe front is not a circle: the wave is\nfaster along 0° than along 90°."),
             (C.scatter, "Scattered wave", "The damage sends a wave in all directions.\nIts strength is chosen for the drawing."),
             (C.ink, "Travel time", "Actuator to damage to sensor, measured\nfrom the start of the excitation."))
    for colour, head, body in notes:
        pl.text_mm(fig, x, y, head, fontsize=8.2, fontweight="bold", color=colour, va="top")
        pl.text_mm(fig, x, y - 4.4, body, fontsize=7.4, va="top", linespacing=1.3)
        y -= 21
    pl.text_mm(fig, x, 4, f"Calculated field at {t * 1e6:.0f} µs, not a measurement.\nHeights and plate thickness are exaggerated,\nedge reflections are included.",
               fontsize=6.8, color=C.muted, va="bottom", linespacing=1.3)
    return fig
