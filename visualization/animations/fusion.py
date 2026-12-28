"""Animation 5: the share of RAPID-W in the fused score, two damages that want different shares."""

from __future__ import annotations

import numpy as np

from .. import data
from .. import plotting as pl
from ..animation_utils import Film, ramp_up
from ..colors import colormap
from ..geometry import PLATE
from .common import Steps, heading, plate_map, set_alpha

PAIR = (14, 17)  # D15 gains from RAPID-W, D18 loses
CHOSEN = 0.2


class Fusion(Film):
    name = "fusion"
    duration = 16.0
    poster = 14.0
    checks = (0.5, 2.6, 4.5, 6.5, 8.5, 9.8, 11.0, 14.0)

    def build(self):
        import uncertainty as unc

        c = self.theme
        z = data.load_npz("phase6/results/fusion_maps.npz")
        S, R = unc.standardise(z["S_s25_w0.0"]), unc.standardise(z["R_obs"])
        self.shares = np.round(np.linspace(0, 1, 101), 2)
        self.at = np.array([[unc.argmax_cm((1 - a) * S[k] + a * R[k]) for k in range(28)] for a in self.shares])
        self.e = np.linalg.norm(self.at - data.truth()[None], axis=-1)
        grid, mean, median = data.alpha_curve()
        if not np.allclose(self.e[::10].mean(1), mean, atol=1e-6):
            raise ValueError("the errors differ from fusion_summary.json")
        self.S = {k: data.tof_map(k, n=120) for k in PAIR}
        self.R = {k: data.rapidw_map(k, n=120) for k in PAIR}

        heading(self, 50, 26, "Fusion of the two scores", "Maximum of the map as the estimate, time tolerance 25 µs", sub_size=16)
        size, X0 = 312, 50
        self.images, self.rings, self.values = {}, {}, {}
        for row, k in enumerate(PAIR):
            y = 196 + row * 440
            for col, (name, colour, q, m) in enumerate((("Time of flight", c.tof, "tof", self.S[k]), ("Fused", c.fusion, "fusion", self.S[k]),
                                                        ("RAPID-W", c.rapidw, "rapidw", self.R[k]))):
                ax = plate_map(self, X0 + col * (size + 24), y, size, network=5)
                if row == 0:
                    ax.set_title(name, loc="left", fontsize=18, color=colour, fontweight="bold")
                im = ax.imshow(self._norm(m).T, origin="lower", extent=(0, PLATE, 0, PLATE), cmap=colormap(q, c.name), vmin=0, vmax=1.05,
                               interpolation="bilinear", zorder=1)
                pl.mark_truth(ax, data.truth()[k], c, size=14)
                i = {0: 0, 1: 0, 2: 100}[col]
                ring = pl.mark_estimate(ax, self.at[i, k], c, size=18)
                val = ax.set_xlabel(f"D{k + 1}: {self.e[i, k]:.1f} cm", fontsize=18, labelpad=8, color=c.ink)
                if col == 1:
                    self.images[k], self.rings[k], self.values[k] = im, ring, val

        X = 1130
        self.steps = Steps(self, X, 40, (
            (0.0, 9.4, "Change the share of RAPID-W", c.fusion, "D15 needs some of it, D18 gets worse with it.\nNo single share is the best for every damage."),
            (9.4, 16.0, "Share used: 0.2", c.fusion, "Chosen with 27 damages for the remaining one, from\n11 shares. The result was 0.2 in 27 of 28 cases\n(0.4 for D20)."),
        ))
        if [data.fold_share(k) for k in range(28)].count(0.2) != 27:
            raise ValueError("the text gives 27 of 28")
        self.share = self.text(X, 330, "", fontsize=27, fontweight="bold")
        ax = self.cax = self.axes(X + 62, 400, 660, 300)
        ax.patch.set_alpha(0)
        ax.plot(self.shares, self.e.mean(1), color=c.rule, lw=2)
        ax.plot(self.shares, np.median(self.e, 1), color=c.rule, lw=2, ls=(0, (4, 2)))
        ax.plot(grid, mean, "o", ms=7, color=c.ink, zorder=5)
        ax.text(1.0, mean[-1] + 0.6, "mean", ha="right", fontsize=16)
        ax.text(0.5, 1.5, "median", ha="center", fontsize=16)
        ax.set(xlim=(-0.01, 1.01), ylim=(0, 11), yticks=[0, 5, 10], xticks=np.arange(0, 1.01, 0.2), xlabel="RAPID-W share", ylabel="Error, 28 damages (cm)")
        self.cursor = ax.axvline(0, color=c.fusion, lw=2.4, zorder=3)
        self.dot = ax.plot([], [], "o", ms=13, color=c.fusion, mec=c.outline, mew=2, zorder=6)[0]

        ax = self.sax = self.axes(X + 62, 846, 660, 130)
        ax.patch.set_alpha(0)
        ax.set(xlim=(-0.6, 36), ylim=(-0.5, 0.5), yticks=[], xlabel="Error of each damage (cm)", xticks=[0, 10, 20, 30])
        ax.spines["left"].set_visible(False)
        self.swarm = ax.plot([], [], "o", ms=8, color=c.muted, mew=0, alpha=0.8)[0]
        self.pair = [ax.plot([], [], "o", ms=12, color=c.fusion, mec=c.ink, mew=1.6, zorder=4)[0] for _ in PAIR]
        self.pair_names = [ax.text(0, 0, f"D{k + 1}", ha="left", va="center", fontsize=15) for k in PAIR]
        rng = np.random.default_rng(0)
        self.height = rng.permutation(np.linspace(-0.3, 0.3, 28))

    @staticmethod
    def _norm(m):
        lo = np.quantile(m, 0.4)
        return np.clip((m - lo) / (m.max() - lo), 0, 1)

    def draw(self, t):
        self.steps.draw(t)
        a = ramp_up(t, 0.9, 7.2)
        if t > 8.7:
            a = 1 - (1 - CHOSEN) * ramp_up(t, 8.7, 1.8)
        i = int(round(a * 100))
        a = self.shares[i]
        self.share.set_text(f"{a:.2f} RAPID-W, {1 - a:.2f} time of flight")
        for k in PAIR:
            self.images[k].set_data(self._norm((1 - a) * self.S[k] + a * self.R[k]).T)
            for q in self.rings[k]:
                q.set_data(*self.at[i, k][:, None])
            self.values[k].set_text(f"D{k + 1}: {self.e[i, k]:.1f} cm")
        self.cursor.set_xdata([a, a])
        self.dot.set_data([a], [self.e[i].mean()])
        self.swarm.set_data(self.e[i], self.height)
        for q, name, k, y in zip(self.pair, self.pair_names, PAIR, (0.12, -0.2)):
            q.set_data([self.e[i, k]], [y])
            name.set_position((self.e[i, k] + 0.7, y))
        set_alpha([self.dot], 1.0)
