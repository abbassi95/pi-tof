"""Animation 7: the fused particle filter on all 28 damages, one experiment after the other."""

from __future__ import annotations

import numpy as np

from .. import data
from .. import plotting as pl
from ..animation_utils import Film, ramp_up
from ..colors import colormap
from ..geometry import PLATE
from .common import heading, plate_map, set_alpha

START, EACH = 0.6, 0.5
END = START + 28 * EACH


class AllDamages(Film):
    name = "all_damages"
    duration = 19.0
    poster = 17.0
    checks = (0.2, 0.9, 2.4, 5.0, 9.0, 10.4, 13.0, 15.2, 17.5)

    def build(self):
        c = self.theme
        self.d, self.est, self.e = data.truth(), data.estimates(), data.errors()
        r = data.evaluation()["methods"][data.FINAL]
        self.maps = []
        for k in range(28):
            m = data.fused_map(k, data.fold_share(k), 25.0 if k != data.D20 else 10.0, 90)
            lo = np.quantile(m, 0.4)
            self.maps.append(np.clip((m - lo) / (m.max() - lo), 0, 1))
        self.X = [data.filter_states(k)["steps"][-1, -1] for k in range(28)]
        heading(self, 50, 26, "All 28 damage positions", "28 separate measurements with one damage each, in the order D1 to D28", sub_size=16)
        self.ax = plate_map(self, 50, 142, 900, network=10)
        self.image = self.ax.imshow(self.maps[0].T, origin="lower", extent=(0, PLATE, 0, PLATE), cmap=colormap("fusion", c.name), vmin=0, vmax=2.3,
                                    interpolation="bilinear", zorder=1)
        self.cloud = self.ax.plot([], [], ".", ms=4.6, mew=0, color="#F4F0FF", zorder=6)[0]
        self.links = [self.ax.plot(*np.c_[self.d[k], self.est[k]], color=c.ink, lw=1.8, zorder=7)[0] for k in range(28)]
        self.small = [(*pl.mark_estimate(self.ax, self.est[k], c, size=13, zorder=8), *pl.mark_truth(self.ax, self.d[k], c, size=10, zorder=9))
                      for k in range(28)]
        self.big = [*pl.mark_truth(self.ax, self.d[0], c, size=20), *pl.mark_estimate(self.ax, self.est[0], c, size=26)]

        X = 1040
        self.name_text = self.text(X, 40, "", fontsize=40, fontweight="bold", va="top")
        self.value = self.text(X + 800, 40, "", fontsize=40, fontweight="bold", va="top", ha="right")
        self.note = self.text(X, 128, "Particle filter on the fused score. The fusion setting was chosen\nwithout the damage that is shown.", fontsize=16.5,
                              color=c.muted, va="top", linespacing=1.35)
        ax = self.bar = self.axes(X + 66, 262, 736, 440)
        ax.patch.set_alpha(0)
        ax.axhspan(0, 3, color=c.grid, lw=0, zorder=0)
        ax.set(xlim=(0.2, 28.8), ylim=(0, 14), xticks=[1, 5, 10, 15, 20, 25, 28], yticks=[0, 3, 5, 10], ylabel="Error (cm)", xlabel="Damage")
        self.sticks = [ax.plot([k + 1] * 2, [0, self.e[k]], color=c.fusion, lw=5, solid_capstyle="butt", zorder=3)[0] for k in range(28)]
        self.tips = [ax.plot([k + 1], [self.e[k]], "o", ms=11, color=c.fusion, mec=c.outline, mew=1.5, zorder=4)[0] for k in range(28)]
        self.mean = [ax.axhline(r["mean_cm"], color=c.ink, lw=2, zorder=5), ax.axhspan(*r["mean_ci90"], color=c.ink, alpha=0.14, lw=0, zorder=2),
                     ax.text(8.0, 12.9, "line: mean with 90 % interval", fontsize=15.5)]
        worst = int(np.argmax(r["errors_cm"]))
        margin = min(*self.d[worst], *(PLATE - self.d[worst]))
        self.count = self.text(X, 826, "", fontsize=20)
        self.summary = [
            self.text(X, 878, f"Mean {r['mean_cm']:.1f} cm (90 % interval {r['mean_ci90'][0]:.1f} to {r['mean_ci90'][1]:.1f}), median {r['median_cm']:.1f} cm", fontsize=20),
            self.text(X, 924, f"Largest error {max(r['errors_cm']):.1f} cm (D{worst + 1}), {margin:.0f} cm from the edge of the plate", fontsize=20)]
        h = pl.handles("truth", "estimate", "particles", theme=c, size=17)
        h[2].set(color="#F4F0FF")
        self.fig.legend(handles=h, loc="upper left", bbox_to_anchor=((X - 12) / 1920, 1 - 985 / 1080), ncol=3, columnspacing=2.0, handletextpad=0.4, fontsize=17)

    def draw(self, t):
        c = self.theme
        u = np.clip((t - START) / EACH, -1, 28)
        k = int(np.clip(np.floor(u), 0, 27))
        v = (u - k) * EACH if t < END else EACH
        running, done = START <= t < END, ramp_up(t, END, 0.5)
        on = float(running) * ramp_up(v, 0, 0.08) if running else 0.0
        self.image.set_data(self.maps[k].T)
        set_alpha([self.image], max(on, 0.0) if running else (1 - done) * (t >= END))
        self.cloud.set_data(*self.X[k].T)
        set_alpha([self.cloud], on if running else (1 - done) * (t >= END))
        for q, xy in zip(self.big, (self.d[k], self.d[k], self.est[k], self.est[k])):
            q.set_data(*xy[:, None])
        shown = ramp_up(v, 0.12, 0.1) if running else 0.0
        set_alpha(self.big[:2], on)
        set_alpha(self.big[2:], shown)
        n = 0
        for j in range(28):
            past = t >= END or (running and j < k)
            now = running and j == k and v > 0.15
            n += past or now
            a = (0.35 + 0.65 * done) if past else float(now)
            set_alpha([self.links[j]], a)
            set_alpha(self.small[j], a if past else 0.0)
            colour = c.truth if self.e[j] > 5 else c.fusion
            for q in (self.sticks[j], self.tips[j]):
                q.set_color(colour)
                q.set_visible(bool(past or now))
            self.tips[j].set_markeredgecolor(c.outline)
        self.name_text.set_text(f"D{k + 1}" if running else ("28 damages" if t >= END else ""))
        self.value.set_text(f"{self.e[k]:.1f} cm" if running and v > 0.15 else "")
        self.value.set_color(c.truth if self.e[k] > 5 else c.ink)
        close = int((self.e[:n] <= 3).sum())
        self.count.set_text(f"{close} of {n} within 3 cm, {int((self.e[:n] > 5).sum())} above 5 cm (red)" if n else "")
        set_alpha([self.mean[0], self.mean[2], *self.summary], done)
        self.mean[1].set(alpha=0.14 * done, visible=done > 0)
