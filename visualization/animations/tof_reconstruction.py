"""Animation 3: how the echoes of 36 paths add up to the time-of-flight map, damage D15."""

from __future__ import annotations

import numpy as np

from .. import data
from .. import plotting as pl
from ..animation_utils import Film, ramp_up, window
from ..colors import colormap
from ..geometry import PAIRS, PLATE, path_ends, path_index
from .common import Steps, heading, plate_map, set_alpha, small_axes

K = data.EXAMPLE
FIRST = path_index(4, 8)
N = 160
SWEEP = (0.9, 5.4)
ADD = (6.4, 14.2)


class TofReconstruction(Film):
    name = "tof_reconstruction"
    duration = 18.0
    poster = 10.5
    checks = (0.3, 2.2, 3.4, 5.8, 7.0, 8.8, 11.0, 14.0, 16.5)

    def build(self):
        c = self.theme
        self.order = [FIRST] + [p for p in range(36) if p != FIRST]
        maps = data.path_maps(K, 25.0, N)[self.order]
        self.tau = np.moveaxis(data._arrivals(N), 1, 0).reshape(36, N, N) * 1e6
        self.single = maps
        total = np.cumsum(maps, 0)
        lo, hi = np.quantile(total, 0.45, axis=(1, 2)), total.max((1, 2))
        self.total = np.clip((total - lo[:, None, None]) / (hi - lo)[:, None, None], 0, 1)
        self.trace = data.trace(K, 25.0)
        self.t = data.context()["t"] * 1e6
        self.t_min = data.context()["t_min"] * 1e6

        heading(self, 50, 26, "Time-of-flight map", "Measured echoes of damage D15, 36 paths, constant velocity 1166 m/s", sub_size=16)
        self.ax = plate_map(self, 50, 142, 900, network=10)
        cm = colormap("tof", c.name)
        kw = {"origin": "lower", "extent": (0, PLATE, 0, PLATE), "interpolation": "bilinear", "vmin": 0, "vmax": 1}
        self.image = self.ax.imshow(np.zeros((N, N)), cmap=cm, zorder=1, **kw)
        self.rays = [self.ax.plot(*np.c_[path_ends(p)], color=c.tof, lw=1, zorder=3)[0] for p in self.order]
        self.ray = self.ax.plot([], [], color=c.wave, lw=3.4, zorder=5)[0]
        self.curve = self.ax.plot([], [], color=c.ink, lw=2.4, zorder=6)[0]

        X = 1040
        self.steps = Steps(self, X, 40, (
            (0.0, ADD[0] - 0.4, "One path, one travel time, one curve", c.wave, "An echo that arrives at a given time can come from any\n"
             "point on an ellipse around actuator and sensor. The\nheight of the echo signal colours that ellipse."),
            (ADD[0] - 0.4, ADD[1] + 0.3, "Add all 36 paths", c.tof, "Every path gives another band. Positions supported by\nmany paths stay bright."),
            (ADD[1] + 0.3, 18.0, "The sum is sharp in x and vague in y", c.tof, "All paths run from top to bottom, so the bands cross at\nsmall angles. "
             "The highest point is 10.4 cm from the\ndamage. The map alone is not enough here."),
        ))
        est, d = data.grid_peak(K, 0.0), data.truth()[K]
        if round(float(np.linalg.norm(est - d)), 1) != 10.4:
            raise ValueError("the text gives 10.4 cm for the map")
        self.final = [*pl.mark_truth(self.ax, d, c, size=20), *pl.mark_estimate(self.ax, est, c, size=26)]
        self.names = [self.ax.annotate(s, p, xytext=(24, 0), textcoords="offset points", va="center", fontsize=17, zorder=12,
                                       path_effects=pl.halo(c, 4)) for s, p in (("true position", d), ("maximum", est))]
        ax = self.eax = small_axes(self, X, 350, 810, 250)
        self.path_name = self.text(X, 322, "", fontsize=17, fontweight="bold", color=c.wave)
        ax.set(xlim=(0, 1290), ylim=(self.trace.min() - 0.1, self.trace.max() * 1.03), yticks=[], xlabel="Travel time of the echo (µs)", xticks=np.arange(0, 1201, 200))
        ax.spines["left"].set_visible(False)
        self.echo = ax.plot([], [], color=c.tof, lw=2.6)[0]
        self.grey = ax.axvspan(0, 1, color=c.grid, lw=0, zorder=0)
        self.cursor = ax.axvline(0, color=c.ink, lw=2)
        self.dot = ax.plot([], [], "o", ms=10, color=c.ink)[0]
        self.note = self.text(X + 810, 322, "grey: before the direct wave, not used", fontsize=14.5, color=c.muted, ha="right")

        self.sax = plate_map(self, X, 735, 305, network=5)
        self.sax.set_title("Band of this path", loc="left", fontsize=16, color=c.muted)
        self.band = self.sax.imshow(np.zeros((N, N)), cmap=cm, zorder=1, **kw)
        self.sray = self.sax.plot([], [], color=c.wave, lw=2, zorder=5)[0]
        self.count = self.text(X + 370, 830, "", fontsize=40, fontweight="bold")
        self.count_text = self.text(X + 370, 878, "paths added", fontsize=17, color=c.muted)

    def draw(self, t):
        from contourpy import contour_generator

        self.steps.draw(t)
        sweeping = t < ADD[0]
        if sweeping:
            j, step = 0, 0
        else:
            step = min(int((t - ADD[0]) / (ADD[1] - ADD[0]) * 35) + 1, 35) if t < ADD[1] else 35
            j = step
        p = self.order[j]
        a, s = PAIRS[p]
        self.path_name.set_text(f"Echo signal of path T{a}-T{s}")
        self.echo.set_data(self.t, self.trace[:, p])
        self.grey.set_width(self.t_min[p])
        for q in (self.ray, self.sray):
            q.set_data(*np.c_[path_ends(p)])
        m = self.single[j]
        m = np.clip((m - 0.0) / max(m.max(), 1e-6), 0, 1)
        if sweeping:
            tau = self.t_min[p] + (1250 - self.t_min[p]) * np.clip((t - SWEEP[0]) / (SWEEP[1] - SWEEP[0]), 0, 1)
            shown = np.where(self.tau[p] <= tau, m, 0)
            self.image.set_data(shown.T)
            self.band.set_data(shown.T)
        else:
            tau = self.t[np.argmax(np.where(self.t >= self.t_min[p], self.trace[:, p], -1))]
            w = ramp_up(t, ADD[0] - 0.05, 0.3) if step <= 1 else 1.0
            self.image.set_data(((1 - w) * np.clip(self.single[0] / self.single[0].max(), 0, 1) + w * self.total[step]).T)
            self.band.set_data(m.T)
        c = (np.arange(N) + 0.5) * PLATE / N
        lines = contour_generator(c, c, self.tau[p].T).lines(float(tau))
        self.curve.set_data(*(np.concatenate([np.r_[q, [[np.nan, np.nan]]] for q in lines]).T if lines else ([], [])))
        self.cursor.set_xdata([tau] * 2)
        self.dot.set_data([tau], [np.interp(tau, self.t, self.trace[:, p])])
        done = ramp_up(t, ADD[1], 0.5)
        set_alpha([self.curve], window(t, SWEEP[0] - 0.2, 5.9, 0.3) if sweeping else 0.8 * (1 - done))
        set_alpha([self.ray], 1 - done)
        for i, r in enumerate(self.rays):
            set_alpha([r], 0.4 * (i <= step) * (1 - 0.6 * done))
        set_alpha([*self.final, *self.names], ramp_up(t, ADD[1] + 0.4, 0.5))
        self.count.set_text(f"{step + 1} of 36")
