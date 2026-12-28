"""Animation 6: from the fused score to a calibrated probability map and its regions, damage D15."""

from __future__ import annotations

import numpy as np

from .. import data
from .. import plotting as pl
from ..animation_utils import Film, ramp_up
from ..colors import colormap
from ..geometry import PLATE
from .common import Steps, heading, plate_map, set_alpha

K = data.EXAMPLE
SCAN = (1.0, 5.6)
BACK = (5.6, 7.0)
GROW = (8.0, 13.6)


class Uncertainty(Film):
    name = "uncertainty"
    duration = 17.5
    poster = 15.0
    checks = (0.4, 2.5, 4.2, 5.6, 7.4, 9.5, 11.5, 13.6, 16.0)

    def build(self):
        c = self.theme
        self.cal = data.calibration(K)
        self.p = data.posterior(K)
        self.level = np.array([data.truth_level(k) for k in range(28)])
        heading(self, 50, 26, "From a score to a probability", "Damage D15. Everything is chosen with the other 27 damages.", sub_size=16)
        self.ax = plate_map(self, 50, 142, 900, network=10)
        cm = colormap("probability", c.name)
        self.image = self.ax.imshow(self._fill(self.p), origin="lower", extent=(-0.5, 50.5, -0.5, 50.5), cmap=cm, interpolation="bilinear", vmin=0, zorder=1)
        self.ax.set(xlim=(0, PLATE), ylim=(0, PLATE))
        cx = (np.arange(-1, 51)).astype(float)
        self.cx = cx
        self.edge = self.ax.plot([], [], color=c.ink, lw=3, zorder=6)[0]
        self.half = self.ax.plot([], [], color=c.ink, lw=2, ls=(0, (4, 2)), zorder=6)[0]
        self.truth = pl.mark_truth(self.ax, data.truth()[K], c, size=20)

        inside, within = int((self.level <= 0.9).sum()), int((self.level <= 0.5).sum())
        r = data.evaluation()["posterior_nested"]["equiv_radius_90_cm"]
        X = 1040
        self.steps = Steps(self, X, 40, (
            (0.0, SCAN[1] - 0.2, "Try a temperature T", c.probability, "p = exp(F / T) / sum over all cells, F = fused score.\nA high T spreads the probability, a low T puts it all on\n"
             "the highest cell."),
            (SCAN[1] - 0.2, GROW[0] - 0.3, "Take the T that fits best", c.probability, "The true cells of the other 27 damages are most likely\nwith this value. D15 is not used here."),
            (GROW[0] - 0.3, GROW[1] + 0.3, "Draw a region for a level", c.ink, "The region holds the most likely cells until their sum\nreaches the level. The chart counts how many of the 28\n"
             "true positions lie inside regions made this way."),
            (GROW[1] + 0.3, self.duration, "50 % and 90 % regions", c.probability, f"The 90 % regions contain {inside} of 28 true positions, the\n"
             f"50 % regions {within}. A circle as large as the 90 % region\nhas a radius of {r:.1f} cm on average."),
        ))
        ax = self.tax = self.axes(X + 70, 330, 730, 250)
        ax.patch.set_alpha(0)
        ax.semilogx(self.cal["T"], self.cal["nll"], color=c.probability, lw=3)
        ax.set(xlim=(0.03, 3), ylim=(4, 9), yticks=[4, 6, 8], xlabel="Temperature T", ylabel="Mean -log p, 27 others")
        ax.set_xticks([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "3"])
        ax.minorticks_off()
        self.t_dot = ax.plot([], [], "o", ms=13, color=c.ink, zorder=5)[0]
        self.t_text = self.text(X + 800, 316, "", fontsize=20, fontweight="bold", ha="right")

        ax = self.lax = self.axes(X + 70, 716, 730, 270)
        ax.patch.set_alpha(0)
        lv = np.linspace(0, 1, 201)
        band = np.array([pl.binomial_band(28, q) for q in lv]) * 100
        ax.fill_between(lv * 100, *band.T, color=c.grid, lw=0)
        ax.plot([0, 100], [0, 100], color=c.rule, lw=1.6)
        ax.set(xlim=(0, 100), ylim=(0, 102), xlabel="Level of the region (%)", ylabel="True positions inside (%)", xticks=[0, 50, 90], yticks=[0, 50, 100])
        self.curve = ax.plot([], [], color=c.probability, lw=3)[0]
        self.l_dot = ax.plot([], [], "o", ms=13, color=c.ink, zorder=5)[0]
        self.l_text = self.text(X + 800, 700, "", fontsize=20, fontweight="bold", ha="right")
        self.band_note = self.text(X + 70, 700, "shaded: 90 % range for exact levels, n = 28", fontsize=14.5, color=c.muted)

    @staticmethod
    def _fill(p):
        """The map for display; the last row and column are repeated to fill the plate up to 50 cm."""
        return np.pad(p, (0, 1), mode="edge").T

    def _outline(self, level):
        from contourpy import contour_generator

        q = np.pad(self.p, 1)
        lines = contour_generator(self.cx, self.cx, q.T).lines(data.region_threshold(self.p, level))
        return np.concatenate([np.r_[s, [[np.nan, np.nan]]] for s in lines]).T

    def draw(self, t):
        self.steps.draw(t)
        lo, hi, best = np.log(self.cal["T"][0]), np.log(self.cal["T"][-1]), np.log(self.cal["chosen"])
        if t < BACK[0]:
            x = hi + (lo - hi) * ramp_up(t, SCAN[0], SCAN[1] - SCAN[0])
        else:
            x = lo + (best - lo) * ramp_up(t, BACK[0], BACK[1] - BACK[0])
        T = float(np.exp(x))
        p = self.p if t >= BACK[1] else data.tempered(K, T)
        self.image.set_data(self._fill(p))
        self.image.set_clim(0, p.max())
        self.t_dot.set_data([T], [np.interp(x, np.log(self.cal["T"]), self.cal["nll"])])
        self.t_text.set_text(f"T = {T:.2f}, highest cell {p.max() * 100:.1f} %")
        on = ramp_up(t, GROW[0] - 0.3, 0.4)
        level = 0.05 + 0.90 * float(np.clip((t - GROW[0]) / (GROW[1] - GROW[0]), 0, 1))
        final = t > GROW[1] + 0.3
        if final:
            level = 0.9
        self.edge.set_data(*self._outline(level))
        set_alpha([self.edge], on)
        self.half.set_data(*self._outline(0.5))
        set_alpha([self.half], ramp_up(t, GROW[1] + 0.3, 0.4))
        lv = np.linspace(0, 0.95 if final else level, 200)
        self.curve.set_data(lv * 100, [100 * np.mean(self.level <= q) for q in lv])
        inside = int((self.level <= level).sum())
        self.l_dot.set_data([level * 100], [100 * inside / 28])
        self.l_text.set_text(f"{level * 100:.0f} %: {inside} of 28")
        for q in (self.curve, self.l_dot, self.l_text):
            q.set_alpha(on)
