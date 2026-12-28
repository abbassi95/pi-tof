"""Animation 4: the particle filter on the fused score, damage D15. All positions are those of the filter."""

from __future__ import annotations

import numpy as np

from .. import data
from .. import plotting as pl
from ..animation_utils import Film, ramp_up
from ..colors import colormap
from ..geometry import PLATE
from .common import Steps, dots, filter_track, heading, plate_map, set_alpha, small_axes

K = data.EXAMPLE
START = 1.2
STAGE = 3.2  # seconds: weights 1.0, resampling 0.6, four moves of 0.4 each
END = START + 5 * STAGE


class ParticleFilter(Film):
    name = "particle_filter"
    duration = 20.5
    poster = 8.5
    checks = (0.4, 2.1, 2.9, 4.2, 5.4, 8.5, 11.7, 14.9, 19.0)

    def build(self):
        c = self.theme
        self.track = s = filter_track(K)
        self.different = [len(np.unique(q[0], axis=0)) for q in s["steps"]]
        self.d = data.truth()[K]
        maps = [data.fused_map(K, data.fold_share(K), float(q), 140) for q in s["sigma_us"]]
        self.maps = [np.clip((m - np.quantile(m, 0.4)) / (m.max() - np.quantile(m, 0.4)), 0, 1) for m in maps]

        heading(self, 50, 26, "Particle filter", "4000 candidate positions on the fused score, damage D15", sub_size=16)
        self.ax = plate_map(self, 50, 142, 900, network=10)
        self.image = self.ax.imshow(self.maps[0].T, origin="lower", extent=(0, PLATE, 0, PLATE), cmap=colormap("fusion", c.name),
                                    vmin=0, vmax=2.3, interpolation="bilinear", zorder=1)
        self.cloud = [dots(self.ax, c, size=4.6, color="#F4F0FF") for _ in range(2)]
        self.heavy = self.ax.scatter(*s["before"][0].T, s=1, color="#F4F0FF", lw=0, zorder=8)
        self.truth = pl.mark_truth(self.ax, self.d, c, size=20)
        self.ring = pl.mark_estimate(self.ax, data.estimates()[K], c, size=26)

        X = 1040
        self.steps = Steps(self, X, 40, (
            (0.0, START, "Start", c.fusion, "The particles are spread evenly over the plate.\nEach one is a possible damage position."),
            (START, END, "Weigh, resample, move", c.fusion, "Large dots fit the data better. They are copied, poor\n"
             "ones are dropped, then all copies try small random moves.\nThe time tolerance shrinks from stage to stage."),
            (END, self.duration, "Estimate: median of the particles", c.estimate, f"{data.errors()[K]:.1f} cm from the true position. The cloud became nine times\n"
             "smaller, but the error fell only in the first stage.\nA small cloud does not prove an accurate estimate."),
        ))
        if round(s["spread"][0] / s["spread"][-1]) != 9:
            raise ValueError("the text gives a factor of nine")
        # tolerance and action
        self.cells = []
        for i, q in enumerate(s["sigma_us"]):
            self.cells.append((self.text(X + i * 162, 330, f"{q:.0f} µs", fontsize=23, fontweight="bold"),))
        self.text(X, 286, "Time tolerance", fontsize=16, color=c.muted)
        self.action = self.text(X, 392, "", fontsize=18, color=c.ink)

        ax = self.cax = small_axes(self, X + 62, 470, 740, 230)
        self.text(X, 446, "Size of the cloud (cm)", fontsize=16, fontweight="bold", color=c.fusion)
        ax2 = self.dax = small_axes(self, X + 62, 790, 740, 200)
        self.text(X, 766, "Distance of the median from the true position (cm)", fontsize=16, fontweight="bold", color=c.estimate)
        for a, top, ticks in ((ax, 21, (0, 10, 20)), (ax2, 8, (0, 4, 8))):
            a.set(xlim=(-0.3, 25.3), ylim=(0, top), yticks=ticks, xticks=2.5 + 5 * np.arange(5))
            a.tick_params(axis="x", length=0)
            for q in range(1, 5):
                a.axvline(5 * q, color=c.grid, lw=1)
        ax.set_xticklabels([])
        ax2.set_xticklabels([f"{q:.0f} µs" for q in s["sigma_us"]])
        self.line = [(a.plot([], [], color=q, lw=3)[0], a.plot([], [], "o", ms=9, color=c.ink)[0]) for a, q in ((ax, c.fusion), (ax2, c.estimate))]

    def draw(self, t):
        c, s = self.theme, self.track
        self.steps.draw(t)
        u = np.clip((t - START) / STAGE, 0, 4.9999)
        i, v = int(u), (u - int(u)) * STAGE
        if t >= END:
            i, v = 4, STAGE
        started = t >= START
        # map of the stage, mixed with the one before
        w = ramp_up(v, 0, 0.4) if started else 1.0
        self.image.set_data(((1 - w) * self.maps[max(i - 1, 0)] + w * self.maps[i]).T)
        # clouds
        before, after = s["before"][i], s["steps"][i]
        weigh, resample = 1.0, 0.6
        for q in (*self.cloud, self.heavy):
            q.set_visible(False)
        if not started:
            self._cloud(0, before, 1.0)
            state, text = 0, ""
        elif v < weigh + resample:
            grow = ramp_up(v, 0.1, 0.5)
            base = 4.6**2 * 0.25  # area of the round marker of the other states
            size = (1 - grow) * base + grow * np.clip(s["weights"][i] * len(before), 0, 6) * base * 2.2
            x = ramp_up(v, weigh, resample)
            self.heavy.set_offsets(before)
            self.heavy.set_sizes(size)
            self.heavy.set_alpha(1 - x)
            self.heavy.set_visible(x < 1)
            self._cloud(1, after[0], x)
            state = i * 5 + (x > 0.5)
            text = "Weights: size of a dot = weight" if v < weigh else f"Resampling: {self.different[i]} different positions remain, drawn 4000 times"
        else:
            m = min((v - weigh - resample) / 0.4, 3.9999)
            j, x = int(m), ramp_up(m - int(m), 0.2, 0.6)
            self._cloud(0, after[j], 1 - x)
            self._cloud(1, after[j + 1], x)
            state = i * 5 + 1 + j + (x > 0.5)
            text = f"Random move {j + 1} of 4" if t < END else ""
        self.action.set_text(text)
        for q, (cell,) in enumerate(self.cells):
            cell.set_color(c.ink if q == i and started else c.rule)
        state = int(state)
        for (line, dot), y in zip(self.line, (s["spread"], s["error"])):
            line.set_data(np.arange(state + 1), y[: state + 1])
            dot.set_data([state], [y[state]])
        a = ramp_up(t, END, 0.5)
        set_alpha(self.ring, a)
        set_alpha(self.truth, 0.95)

    def _cloud(self, n, X, a):
        q = self.cloud[n]
        q.set_data(*X.T)
        q.set_alpha(a)
        q.set_visible(a > 0)
