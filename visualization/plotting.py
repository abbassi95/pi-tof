"""Plate, maps, markers, colour bars and labels used by figures and animations.

``size`` arguments scale with the text size, so the same functions serve print and video.
"""

from __future__ import annotations

import math

import matplotlib as mpl
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke

from .colors import PUBLICATION, Theme, colormap
from .geometry import ACTUATORS, PLATE, SENSORS, TRANSDUCERS, path_ends


def halo(theme: Theme = PUBLICATION, width: float = 1.8):
    return [withStroke(linewidth=width, foreground=theme.outline)]


def axes_mm(fig, x, y, w, h, **kw):
    """Axes at a position in mm from the lower left corner of the figure."""
    fw, fh = fig.get_size_inches() * 25.4
    return fig.add_axes((x / fw, y / fh, w / fw, h / fh), **kw)


def text_mm(fig, x, y, s, **kw):
    fw, fh = fig.get_size_inches() * 25.4
    return fig.text(x / fw, y / fh, s, **kw)


def panel_label(ax, letter: str, title: str = "", dx: float = 0.0, dy: float = 4.0, right: str = "",
                right_colour: str | None = None):
    """Bold letter and a short title above the upper left corner, and a note on the right; dx, dy in points."""
    size = mpl.rcParams["font.size"]
    kw = {"xycoords": "axes fraction", "textcoords": "offset points", "va": "baseline", "ha": "left"}
    ax.annotate(letter, (0, 1), xytext=(dx, dy), fontsize=size * 1.15, fontweight="bold", **kw)
    if title:
        ax.annotate(title, (0, 1), xytext=(dx + size * 1.15, dy), fontsize=size, **kw)
    if right:
        ax.annotate(right, (1, 1), xytext=(0, dy), fontsize=size * 0.94, color=right_colour or PUBLICATION.muted,
                    **{**kw, "ha": "right"})


def plate_axes(ax, theme: Theme = PUBLICATION, ticks: str = "xy"):
    """Square axes that show exactly the plate; ``ticks`` contains x and y where labels are wanted."""
    ax.set(xlim=(0, PLATE), ylim=(0, PLATE), aspect="equal")
    ax.set_xticks([0, 25, 50] if "x" in ticks else [])
    ax.set_yticks([0, 25, 50] if "y" in ticks else [])
    if "x" in ticks:
        ax.set_xlabel("$x$ (cm)")
    if "y" in ticks:
        ax.set_ylabel("$y$ (cm)")
    for s in ax.spines.values():
        s.set_visible(True)


def draw_map(ax, m, quantity="tof", theme: Theme = PUBLICATION, vmin=None, vmax=None, zorder=1, **kw):
    """Map with cell centres spread evenly over the plate, first index x."""
    return ax.imshow(np.asarray(m).T, origin="lower", extent=(0, PLATE, 0, PLATE), cmap=colormap(quantity, theme.name),
                     vmin=vmin, vmax=vmax, interpolation="bilinear", interpolation_stage="data", zorder=zorder, **kw)


def draw_cells(ax, m, quantity="probability", theme: Theme = PUBLICATION, **kw):
    """Map on the 1 cm grid of the experiments (points at 0, 1, ... 49 cm), one square per cell."""
    return ax.imshow(np.asarray(m).T, origin="lower", extent=(-0.5, 49.5, -0.5, 49.5),
                     cmap=colormap(quantity, theme.name), interpolation="nearest", zorder=1, **kw)


def draw_network(ax, theme: Theme = PUBLICATION, size: float = 3.4, labels: bool = False, active=(), dim=False):
    """Actuators as filled circles, sensors as open squares; ``active`` transducers (1-based) are highlighted."""
    fill = theme.ink if theme.name == "publication" else theme.sensor
    kw = {"ls": "", "mew": size * 0.2, "zorder": 6, "clip_on": False, "alpha": 0.45 if dim else 1}
    ax.plot(*TRANSDUCERS[ACTUATORS].T, "o", ms=size, color=fill, mec=theme.outline, **kw)
    ax.plot(*TRANSDUCERS[SENSORS].T, "s", ms=size * 0.86, mfc=theme.panel, mec=fill, **kw)
    for n in active:
        ax.plot(*TRANSDUCERS[n - 1], "o" if n <= 6 else "s", ms=size * 1.5, mfc=theme.wave, mec=theme.ink,
                mew=size * 0.2, zorder=7, clip_on=False)
    if labels:
        fs = mpl.rcParams["font.size"] * 0.9
        for n, (x, y) in enumerate(TRANSDUCERS, 1):
            up = y > PLATE / 2
            ax.annotate(f"T{n}", (x, y), xytext=(0, -size * 1.1 if up else size * 1.1), textcoords="offset points",
                        ha="center", va="top" if up else "bottom", fontsize=fs, zorder=8, path_effects=halo(theme))


def draw_path(ax, p: int, theme: Theme = PUBLICATION, **kw):
    a, s = path_ends(p)
    return ax.plot([a[0], s[0]], [a[1], s[1]], **{"color": theme.rule, "lw": 0.5, "zorder": 3, **kw})[0]


def mark_truth(ax, xy, theme: Theme = PUBLICATION, size: float = 6.5, **kw):
    """True damage position: red diagonal cross with an outline."""
    xy = np.atleast_2d(xy).T
    kw = {"ls": "", "marker": "x", "clip_on": False, "zorder": 11, **kw}
    back = ax.plot(*xy, ms=size * 1.12, mew=size * 0.47, color=theme.outline, **kw)[0]
    front = ax.plot(*xy, ms=size, mew=size * 0.25, color=theme.truth, **kw)[0]
    return back, front


def mark_estimate(ax, xy, theme: Theme = PUBLICATION, size: float = 7.5, **kw):
    """Estimated position: green ring with an outline."""
    xy = np.atleast_2d(xy).T
    kw = {"ls": "", "marker": "o", "mfc": "none", "clip_on": False, "zorder": 10, **kw}
    back = ax.plot(*xy, ms=size, mew=size * 0.42, mec=theme.outline, **kw)[0]
    front = ax.plot(*xy, ms=size, mew=size * 0.22, mec=theme.estimate, **kw)[0]
    return back, front


def handles(*names, theme: Theme = PUBLICATION, size: float = 5.0) -> list[Line2D]:
    """Legend entries: actuator, sensor, truth, estimate, particles."""
    fill = theme.ink if theme.name == "publication" else theme.sensor
    spec = {
        "actuator": {"marker": "o", "color": fill, "ms": size * 0.8, "label": "Actuator"},
        "sensor": {"marker": "s", "mfc": theme.panel, "mec": fill, "ms": size * 0.72, "label": "Sensor"},
        "truth": {"marker": "x", "color": theme.truth, "ms": size, "mew": size * 0.25, "label": "True position"},
        "estimate": {"marker": "o", "mfc": "none", "mec": theme.estimate, "ms": size * 1.1, "mew": size * 0.22,
                     "label": "Estimate"},
        "particles": {"marker": "o", "color": theme.fusion, "ms": size * 0.5, "mew": 0, "label": "Particles"},
    }
    return [Line2D([], [], ls="", **spec[n]) for n in names]


def colorbar(fig, image, ax, label: str, ticks=None, ticklabels=None, width=0.035, pad=0.03, theme: Theme = PUBLICATION):
    """Thin colour bar to the right of the axes, with the same height."""
    box = ax.get_position()
    cax = fig.add_axes((box.x1 + pad * box.width, box.y0, width * box.width, box.height))
    cb = fig.colorbar(image, cax=cax, ticks=ticks)
    if ticklabels is not None:
        cb.ax.set_yticklabels(ticklabels)
    cb.outline.set(linewidth=0.4, edgecolor=theme.rule)
    cb.ax.tick_params(length=1.5, width=0.4, pad=1.5)
    cb.set_label(label)
    return cb


def scale_ends(ax, image, low: str, high: str, theme: Theme = PUBLICATION, width=0.42, y=-0.085, fig=None):
    """Horizontal colour key with words instead of numbers, for scores without a unit."""
    cax = ax.inset_axes((0.5 - width / 2, y, width, 0.026))
    cb = ax.figure.colorbar(image, cax=cax, orientation="horizontal", ticks=[])
    cb.outline.set(linewidth=0.4, edgecolor=theme.rule)
    fs = mpl.rcParams["font.size"] * 0.9
    cax.annotate(low, (0, 0.5), xytext=(-3, 0), xycoords="axes fraction", textcoords="offset points", ha="right",
                 va="center", fontsize=fs, color=theme.muted)
    cax.annotate(high, (1, 0.5), xytext=(3, 0), xycoords="axes fraction", textcoords="offset points", ha="left",
                 va="center", fontsize=fs, color=theme.muted)
    return cb


def region_contours(ax, p, levels=(0.5, 0.9), theme: Theme = PUBLICATION, lw=1.0):
    """Outlines of the highest-density regions of a probability map on the 1 cm grid."""
    from .data import region_threshold

    # filled boundary cells outside the plate close the outlines at the edges
    q = np.pad(p, 1)
    c = np.arange(-1, 51)
    for lv, ls in zip(levels, ("-", (0, (3, 1.6)))):
        ax.contour(c, c, q.T, levels=[region_threshold(p, lv)], colors=[theme.ink], linewidths=lw,
                   linestyles=[ls], zorder=4)


def binomial_band(n: int, p: float, low=0.05, high=0.95) -> tuple[float, float]:
    """Range of hits / n that a calibrated region of probability p gives in 90 % of repetitions."""
    pmf = np.array([math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(n + 1)])
    c = np.cumsum(pmf)
    return np.searchsorted(c, low) / n, np.searchsorted(c, high) / n


def beeswarm(values, width=0.36, step=0.55, scale=1.0) -> np.ndarray:
    """Sideways offsets that keep dots of neighbouring values apart. Deterministic."""
    v = np.asarray(values, float)
    off = np.zeros(len(v))
    placed: list[int] = []
    for i in np.argsort(v):
        near = [j for j in placed if abs(v[j] - v[i]) < step * scale]
        for c in sorted(np.linspace(-width, width, 13), key=abs):
            if all(((v[j] - v[i]) / (step * scale)) ** 2 + ((off[j] - c) / (width / 3)) ** 2 >= 1 for j in near):
                off[i] = c
                break
        placed.append(i)
    return off


def plate_outline(ax, theme: Theme = PUBLICATION, **kw):
    return ax.add_patch(Rectangle((0, 0), PLATE, PLATE, fill=False, **{"ec": theme.rule, "lw": 0.6, "zorder": 5, **kw}))
