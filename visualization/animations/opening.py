"""Animation 1: the whole method in 18 seconds, damage D15."""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Polygon

from .. import data
from .. import plotting as pl
from ..animation_utils import Film, mix, ramp_up, window
from ..geometry import PAIRS, PLATE, TRANSDUCERS, Camera, path_ends, path_index
from ..surface import surface_image
from ..waves import WaveField
from .common import Steps, crossfade, dots, filter_track, set_alpha

K = data.EXAMPLE
ACTUATOR = 4
T_WAVE = (0.7, 5.7)  # film time of the wave part
T_MAX = 700e-6  # physical time at its end
SCATTER = 1.3  # strength of the drawn scattered wave, several times the measured one
T_BANDS = (6.9, 9.9)
T_FUSE = (10.0, 11.5)
T_FILTER = (11.5, 14.7)
T_RESULT = (14.7, 17.3)


class Opening(Film):
    name = "pi_tof_hero"
    duration = 18.0
    poster = 16.2
    loop = 0.0  # draw() leads back to the first picture
    checks = (0.0, 2.6, 3.9, 5.2, 6.5, 8.0, 9.8, 10.9, 11.7, 13.0, 14.5, 16.2)

    def build(self):
        c = self.theme
        self.d = data.truth()[K]
        self.est = data.estimates()[K]
        self.ax = self.axes(30, 60, 1010, 990)
        self.ax.set_axis_off()
        self.wave = WaveField(TRANSDUCERS[ACTUATOR - 1], self.d, n=300)
        self.surface = self.ax.imshow(np.zeros((2, 2, 4)), origin="lower", zorder=1, interpolation="bilinear")
        self.sides = [self.ax.add_patch(Polygon(np.zeros((4, 2)), color=q, lw=0, zorder=0)) for q in ("#1B2A42", "#26384F")]
        self.last_camera = None
        self.nodes = [self.ax.plot([], [], "o" if i < 6 else "s", ms=11, mew=2, zorder=7,
                                   color=c.sensor if i < 6 else c.background, mec=c.outline if i < 6 else c.sensor)[0] for i in range(12)]
        self.active = self.ax.plot([], [], "o", ms=17, mfc="none", mec=c.wave, mew=2.6, zorder=8)[0]

        n = 160
        S = data.path_maps(K, 25.0, n)
        self.steps_tof = np.cumsum(S, 0)
        lo, hi = np.quantile(self.steps_tof, 0.45, axis=(1, 2)), self.steps_tof.max((1, 2))
        # every partial sum uses the same part of the colour range
        self.steps_tof = np.clip((self.steps_tof - lo[:, None, None]) / (hi - lo)[:, None, None], 0, 1)
        ext = (-PLATE / 2, PLATE / 2, -PLATE / 2, PLATE / 2)
        kw = {"origin": "lower", "extent": ext, "interpolation": "bilinear"}
        from ..colors import colormap

        self.tof = self.ax.imshow(self.steps_tof[-1].T, cmap=colormap("tof", c.name), vmin=0, vmax=1, zorder=2, **kw)
        F = data.fused_map(K, n=n)
        self.fused = self.ax.imshow(F.T, cmap=colormap("fusion", c.name), vmin=np.quantile(F, 0.45), vmax=F.max(), zorder=3, **kw)
        self.back = self.ax.imshow(np.zeros((2, 2)), cmap=colormap("neutral", c.name), vmin=0, vmax=1, zorder=3.5, **kw)
        self.rays = [self.ax.plot(*(np.c_[path_ends(p)] - PLATE / 2), color=c.tof, lw=0.8, zorder=4)[0] for p in range(36)]
        self.ray = self.ax.plot([], [], color=c.wave, lw=3, zorder=5)[0]
        self.cloud = [dots(self.ax, c, size=4.2, color="#F4F0FF") for _ in range(2)]
        self.track = filter_track(K)
        self.states = self.track["X"] - PLATE / 2
        self.truth = pl.mark_truth(self.ax, (0, 0), c, size=20)
        self.ring = pl.mark_estimate(self.ax, self.est - PLATE / 2, c, size=26)

        X = 1100
        self.text(X, 62, "PI-TOF", fontsize=33, fontweight="bold", va="top")
        self.text(X, 128, "Damage localisation with guided waves\nin a carbon fibre plate", fontsize=17, color=c.muted, va="top", linespacing=1.35)
        self.steps = Steps(self, X, 240, (
            (0.25, T_WAVE[1] + 0.2, "1  Send a wave", c.wave, "One transducer sends a short burst. Six sensors\nrecord it. Damage scatters a small part."),
            (T_WAVE[1] + 0.2, T_FUSE[0], "2  Use the travel times", c.tof, "Each of the 36 paths supports the positions\nwhose travel time fits its echo."),
            (T_FUSE[0], T_FUSE[1], "3  Add the amplitude map", c.rapidw, "RAPID-W compares amplitudes with the\nundamaged plate."),
            (T_FILTER[0], T_FILTER[1], "4  Search with particles", c.fusion, "4000 candidate positions. The time tolerance\nshrinks from 60 to 10 µs."),
            (T_RESULT[0], self.duration - 0.45, "5  Estimate", c.estimate, "Damage D15, a case with an error close\nto the median of all 28."),
        ))
        self._build_traces(X)
        self._build_echo(X)
        self._build_sum(X)
        self._build_filter(X)
        self._build_result(X)

    def _build_traces(self, X):
        c = self.theme
        s = data.signals(K)
        self.t_us = s["t"] * 1e6
        self.tax = self.axes(X + 62, 450, 690, 480)
        self.tax.patch.set_alpha(0)
        self.tax.set(xlim=(0, 700), ylim=(-6.6, 0.75), yticks=-np.arange(6), xlabel="Time (µs)", xticks=[0, 200, 400, 600])
        self.tax.set_yticklabels([f"T{q}" for q in range(7, 13)], color=c.ink)
        self.tax.tick_params(axis="y", length=0)
        self.tax.spines["left"].set_visible(False)
        P = [path_index(ACTUATOR, q) for q in range(7, 13)]
        self.sig = s["damaged"][:, P] / np.abs(s["damaged"][:, P]).max() * 0.55
        self.res = s["residual"][:, P] / np.abs(s["damaged"][:, P]).max() * 0.55 * 8
        self.l_sig = [self.tax.plot([], [], color=c.wave, lw=1.5)[0] for _ in P]
        self.l_res = [self.tax.plot([], [], color=c.scatter, lw=1.5)[0] for _ in P]
        self.cursor = self.tax.axvline(0, color=c.muted, lw=1)
        self.trace_notes = [
            self.text(X, 432, "Measured signals", fontsize=16, color=c.wave, fontweight="bold"),
            self.text(X + 262, 432, "Change caused by the damage, x 8", fontsize=16, color=c.scatter, fontweight="bold"),
            self.text(X, 1040, "Wave on the plate: calculated, scattering exaggerated.", fontsize=14.5, color=c.muted)]

    def _build_echo(self, X):
        c = self.theme
        ax = self.eax = self.axes(X + 10, 500, 740, 300)
        ax.patch.set_alpha(0)
        self.lz = data.trace(K, 25.0)
        ax.set(xlim=(0, 1290), ylim=(self.lz.min() - 0.1, self.lz.max() * 1.05), yticks=[], xlabel="Travel time of the echo (µs)",
               xticks=[0, 400, 800, 1200])
        ax.spines["left"].set_visible(False)
        self.l_echo = ax.plot([], [], color=c.tof, lw=2.2)[0]
        self.echo_label = self.text(X, 462, "", fontsize=16, color=c.muted)

    def _build_sum(self, X):
        c = self.theme
        self.thumbs = []
        for i, (m, q, name) in enumerate(((data.tof_map(K, n=100), "tof", "Travel time"), (data.rapidw_map(K, n=100), "rapidw", "RAPID-W"))):
            ax = self.axes(X + 10 + i * 400, 470, 330, 330)
            pl.plate_axes(ax, c, ticks="")
            pl.draw_map(ax, m, q, c)
            pl.draw_network(ax, c, size=6)
            ax.set_xlabel(f"{name}, {'80' if i == 0 else '20'} %", fontsize=17, labelpad=10)
            self.thumbs.append(ax)
        self.plus = self.text(X + 375, 635, "+", fontsize=34, ha="center", va="center")

    def _build_filter(self, X):
        c = self.theme
        ax = self.fax = self.axes(X + 70, 470, 670, 380)
        ax.patch.set_alpha(0)
        ax.set(xlim=(-0.3, 25.5), ylim=(0, 21), xticks=2.5 + 5 * np.arange(5), yticks=[0, 5, 10, 15, 20], ylabel="Size of the cloud (cm)",
               xlabel="Time tolerance (µs)")
        ax.set_xticklabels([f"{q:.0f}" for q in self.track["sigma_us"]])
        ax.tick_params(axis="x", length=0)
        for q in range(1, 5):
            ax.axvline(5 * q, color=c.grid, lw=1)
        self.l_size = ax.plot([], [], color=c.fusion, lw=3)[0]
        self.p_size = ax.plot([], [], "o", color=c.ink, ms=9)[0]

    def _build_result(self, X):
        c = self.theme
        r = data.evaluation()["methods"][data.FINAL]
        err = data.errors()[K]
        self.result = [
            self.text(X, 520, f"{err:.1f} cm", fontsize=46, fontweight="bold", color=c.estimate),
            self.text(X + 258, 520, "from the true position", fontsize=17),
            self.text(X, 640, "All 28 damages, one at a time", fontsize=17, fontweight="bold"),
            self.text(X, 668, f"mean error {r['mean_cm']:.1f} cm, median {r['median_cm']:.1f} cm\n"
                      f"{r['within_3cm']} of 28 within 3 cm, largest {max(r['errors_cm']):.1f} cm", fontsize=17, linespacing=1.5, va="top"),
            self.text(X, 800, "Fusion setting chosen without the tested damage.", fontsize=15, color=c.muted),
            *self.ax.plot(*(np.c_[self.est, self.d] - PLATE / 2), color=c.ink, lw=2, zorder=9)]
        h = pl.handles("truth", "estimate", theme=c, size=17)
        self.legend = self.fig.legend(handles=h, loc="upper left", bbox_to_anchor=((X - 12) / 1920, 1 - 905 / 1080), ncol=2, columnspacing=2.2,
                                      handletextpad=0.5, fontsize=17)
        self.result.append(self.legend)

    @staticmethod
    def _show(ax, a: float):
        ax.set_visible(a > 0.003)
        if a <= 0.003:
            return
        for q in ax.findobj(lambda o: hasattr(o, "set_alpha") and o is not ax.patch):
            q.set_alpha(a)

    def draw(self, t):
        c = self.theme
        # camera: oblique, from above, and back for the loop
        w = ramp_up(t, T_WAVE[1] - 0.1, 1.2) * (1 - ramp_up(t, self.duration - 0.35, 0.35))
        closing = ramp_up(t, self.duration - 0.8, 0.4)
        if closing >= 1:
            w = 0.0
        cam = Camera(mix(40, 90, w), mix(-24, 0, w))
        width = mix(69.5, 56.5, w)
        h = width * 990 / 1010
        view = (-width / 2, width / 2, -h / 2, h / 2)
        self.ax.set(xlim=view[:2], ylim=view[2:])
        tp = np.clip((t - T_WAVE[0]) / (T_WAVE[1] - T_WAVE[0]), 0, 1) * T_MAX
        fade = window(t, T_WAVE[0] - 0.05, T_WAVE[1] + 0.2, 0.5) if T_WAVE[0] - 0.05 < t < T_WAVE[1] + 0.2 else 0.0
        inc, sca = (self.wave.incident(tp), SCATTER * self.wave.scattered(tp)) if fade else (None, None)
        # the plate without a wave only changes with the camera
        if fade or self.last_camera != cam:
            self.surface.set_data(surface_image(cam, inc, sca, c, view, 1010, height=1.0 * np.cos(np.radians(cam.tilt)) + 0.05, fade=fade,
                                                over=1, plate="#14243B"))
            self.last_camera = None if fade else cam
        self.surface.set_extent(view)
        depth = -1.1 / max(np.cos(np.radians(cam.tilt)), 1e-3) if w < 0.98 else 0
        for patch, side in zip(self.sides, (np.array([[0, 0], [PLATE, 0]]), np.array([[0, 0], [0, PLATE]]))):
            p, q = np.array(cam.project(*side.T)), np.array(cam.project(*side[::-1].T, depth))
            patch.set_xy(np.c_[p, q].T)
            patch.set_alpha(1 - ramp_up(w, 0.5, 0.45))
        for node, p in zip(self.nodes, TRANSDUCERS):
            node.set_data(*[[q] for q in cam.project(*p)])
        self.active.set_data(*[[q] for q in cam.project(*TRANSDUCERS[ACTUATOR - 1])])
        set_alpha([self.active], window(t, 0.2, T_WAVE[1], 0.4))

        self.steps.draw(t)
        # step 1
        a = window(t, 0.25, T_WAVE[1] + 0.2, 0.35)
        self._show(self.tax, a)
        set_alpha(self.trace_notes, a)
        if a > 0:
            n = int(np.searchsorted(self.t_us, tp * 1e6))
            for i, (p, q) in enumerate(zip(self.l_sig, self.l_res)):
                p.set_data(self.t_us[:n], self.sig[:n, i] - i)
                q.set_data(self.t_us[:n], np.clip(self.res[:n, i], -0.5, 0.5) - i)
            self.cursor.set_xdata([tp * 1e6] * 2)
        # step 2
        u = np.clip((t - T_BANDS[0]) / (T_BANDS[1] - T_BANDS[0]), 0, 1) * 36
        a = window(t, T_BANDS[0] - 0.35, T_FUSE[0] + 0.1, 0.3)
        self._show(self.eax, a)
        set_alpha([self.echo_label], a)
        p = min(int(u), 35)
        self.l_echo.set_data(self.t_us, self.lz[:, p])
        self.echo_label.set_text(f"Echo signal of path T{PAIRS[p][0]}-T{PAIRS[p][1]}, {p + 1} of 36")
        self.tof.set_data(self.steps_tof[p].T)
        ending = 1 - ramp_up(t, self.duration - 0.8, 0.4)
        set_alpha([self.tof], ramp_up(t, T_BANDS[0], 0.15) * (1 - ramp_up(t, T_FUSE[0] + 1.3, 0.1)))
        for i, r in enumerate(self.rays):
            set_alpha([r], 0.35 * (i <= p) * window(t, T_BANDS[0], T_FUSE[0] + 0.5, 0.05 if t < T_FUSE[0] else 0.5))
        self.ray.set_data(*(np.c_[path_ends(p)] - PLATE / 2))
        set_alpha([self.ray], float(T_BANDS[0] <= t < T_BANDS[1]))
        # step 3
        a = window(t, T_FUSE[0] + 0.05, T_FUSE[1] + 0.05, 0.3)
        for ax in self.thumbs:
            self._show(ax, a)
        set_alpha([self.plus], a)
        set_alpha([self.fused], ramp_up(t, T_FUSE[0] + 0.4, 0.8) * ending)
        set_alpha([self.back], 0.62 * ramp_up(t, T_FILTER[0] - 0.1, 0.5) * ending)  # darkens the map behind the particles
        # step 4
        u = np.clip((t - T_FILTER[0] - 0.2) / (T_FILTER[1] - T_FILTER[0] - 0.4), 0, 1) * 25
        crossfade(self.cloud, self.states, u)
        a = ramp_up(t, T_FILTER[0], 0.3) * ending * mix(1, 0.75, ramp_up(t, T_RESULT[0], 0.5))
        for q in self.cloud:
            set_alpha([q], a * (q.get_alpha() or 0))
        a = window(t, T_FILTER[0], T_FILTER[1], 0.3)
        self._show(self.fax, a)
        i = int(u)
        self.l_size.set_data(np.arange(i + 1), self.track["spread"][: i + 1])
        self.p_size.set_data([i], [self.track["spread"][i]])
        # step 5; the true position is also shown while the wave passes it
        a5 = ramp_up(t, T_RESULT[0], 0.4) * ending
        set_alpha(self.ring, a5)
        set_alpha(self.result, a5)
        self.result[-1].set_visible(a5 > 0.003)
        for q in (*self.legend.get_texts(), *self.legend.legend_handles):
            q.set_alpha(a5)
        for m in self.truth:
            m.set_data(*[[q] for q in cam.project(*self.d)])
        set_alpha(self.truth, max(window(t, T_WAVE[0] + 0.5, T_WAVE[1] + 0.2, 0.4), ramp_up(t, T_RESULT[0] + 0.3, 0.4) * ending))
