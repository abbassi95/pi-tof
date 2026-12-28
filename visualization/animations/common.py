"""Parts that several films use: headings, filter states over time, crossfaded maps."""

from __future__ import annotations

import numpy as np

from .. import data
from .. import plotting as pl
from ..animation_utils import Film, ramp_up, window

STATES = [(0, "before")] + [(s, m) for s in range(5) for m in range(5)]


def heading(film: Film, x, y, title: str, sub: str = "", size: float = 27, sub_size: float = 16.5):
    """Title of a film with one line below it."""
    a = film.text(x, y, title, fontsize=size, fontweight="bold", va="top")
    b = film.text(x, y + size * 2.25, sub, fontsize=sub_size, color=film.theme.muted, va="top", linespacing=1.35)
    return a, b


class Steps:
    """Heading and text that change with the parts of a film."""

    def __init__(self, film: Film, x, y, parts, gap: float = 52, size: float = 21, body: float = 16.5):
        c = film.theme
        self.items = [(start, end, film.text(x, y, title, fontsize=size, fontweight="bold", color=colour or c.ink, va="top", alpha=0),
                       film.text(x, y + gap, text, fontsize=body, va="top", linespacing=1.4, color=c.ink, alpha=0))
                      for start, end, title, colour, text in parts]

    def draw(self, t: float):
        for start, end, *texts in self.items:
            a = window(t, start, end, 0.3)
            for q in texts:
                q.set(alpha=a, visible=a > 0)


def small_axes(film: Film, x, y, w, h, title: str = "", **kw):
    """Chart without top and right spines, title above the left end."""
    ax = film.axes(x, y, w, h, **kw)
    ax.patch.set_alpha(0)
    if title:
        ax.set_title(title, loc="left", fontsize=film.font_size * 0.94, color=film.theme.muted)
    return ax


def dots(ax, theme, size=2.6, **kw):
    """Empty artist for a particle cloud."""
    return ax.plot([], [], ".", **{"ms": size, "mew": 0, "color": theme.ink, "zorder": 8, **kw})[0]


def filter_track(k: int) -> dict:
    """States of the filter in order: the first draw, then after each resampling and each of the four moves."""
    s = data.filter_states(k)
    X = np.concatenate([s["before"][:1], s["steps"].reshape(-1, *s["steps"].shape[2:])])
    return {"X": X, "spread": np.array([data.spread(q) for q in X]),
            "median": np.array([np.median(q, 0) for q in X]),
            "error": np.array([np.linalg.norm(np.median(q, 0) - data.truth()[k]) for q in X]), **s}


def crossfade(artists, frames, u: float):
    """Show state u of ``frames``; between two whole numbers the two states are mixed, nothing is moved."""
    u = min(max(u, 0.0), len(frames) - 1.0)
    i = int(u)
    w = ramp_up(u - i, 0.55, 0.45)
    for art, j, a in ((artists[0], i, 1 - w), (artists[1], min(i + 1, len(frames) - 1), w)):
        art.set_data(*frames[j].T)
        art.set_alpha(a)
        art.set_visible(a > 0)


def set_alpha(artists, a: float):
    for q in artists:
        q.set(alpha=a, visible=a > 0.003)


def plate_map(film: Film, x, y, size, title: str = "", network: float = 7, colour=None):
    """Square axes with the plate from above."""
    ax = film.axes(x, y, size, size)
    pl.plate_axes(ax, film.theme, ticks="")
    if network:
        pl.draw_network(ax, film.theme, size=network)
    if title:
        ax.set_title(title, loc="left", fontsize=film.font_size, color=colour or film.theme.ink)
    return ax
