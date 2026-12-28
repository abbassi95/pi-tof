"""Animation 2: calculated wave field in the plate with one damage, and what six sensors receive."""

from __future__ import annotations

import numpy as np

from .. import data
from .. import plotting as pl
from ..animation_utils import Film, ramp_up
from ..geometry import PLATE, TRANSDUCERS, Camera
from ..surface import surface_image
from ..waves import CYCLES, F0, WaveField, images, ray_speed, spectrum, transfer
from .common import Steps, heading, set_alpha

ACTUATOR = 4
SCATTER = 1.3  # strength of the drawn scattered wave
T_MAX = 700e-6
MOVE = (0.5, 11.0)


class WavePropagation(Film):
    name = "wave_propagation"
    duration = 12.5
    poster = 4.9
    gif_width, gif_fps, gif_colours = 800, 10, 96  # the whole plate changes in every frame
    checks = (0.0, 1.9, 3.3, 4.9, 6.5, 8.0, 9.5, 11.5, 12.3)

    def build(self):
        c = self.theme
        self.d = data.truth()[data.EXAMPLE]
        src = TRANSDUCERS[ACTUATOR - 1]
        self.wave = WaveField(src, self.d, n=320)
        self.ax = self.axes(50, 142, 900, 900)
        self.ax.set_axis_off()
        self.ax.set(xlim=(0, PLATE), ylim=(0, PLATE))
        self.surface = self.ax.imshow(np.zeros((2, 2, 4)), origin="lower", extent=(0, PLATE, 0, PLATE), zorder=1, interpolation="bilinear")
        pl.draw_network(self.ax, c, size=10)
        self.ax.plot(*src, "o", ms=17, mfc="none", mec=c.wave, mew=2.6, zorder=8)
        self.ax.plot(*self.d, "x", ms=17, mew=4.4, color=c.truth, zorder=9)
        self.v0, self.v90 = (float(ray_speed(np.radians(q))) for q in (0, 90))
        self.circle = self.ax.plot([], [], color=c.ink, lw=2, ls=(0, (5, 4)), zorder=5)[0]
        self.src = src
        heading(self, 50, 26, "Guided wave in the plate", "Calculated A0 wave at 40 kHz, damage D15, actuator T4. Not a measurement.", sub_size=16)

        X = 1040
        self.clock = self.text(X, 34, "", fontsize=27, fontweight="bold", va="top")
        self.steps = Steps(self, X, 116, (
            (0.0, 4.3, "The front is not a circle", c.wave, f"The group velocity is {self.v0:.0f} m/s along 0° and {self.v90:.0f} m/s\n"
             "along 90°. Dashed: circle with the value for 90°."),
            (4.3, 7.6, "The damage sends a second wave", c.scatter, "It reaches a sensor later than the direct wave. The\ndelay depends on the position of the damage."),
            (7.6, 12.5, "The edges reflect", None, "Later parts of a signal contain reflections of both\nwaves. They limit the time range that can be used."),
        ))
        # calculated response at the six sensors
        w, S = spectrum()
        self.t = np.linspace(0, T_MAX, 1800)
        P = TRANSDUCERS[6:]
        ph = np.exp(1j * np.outer(self.t, w))
        inc = np.real(ph @ (S[:, None] * sum(transfer(q, *P.T) for q in images(src))))
        at = sum(transfer(q, *self.d) for q in images(src))
        sca = SCATTER * np.real(ph @ (S[:, None] * at[:, None] * sum(transfer(q, *P.T) for q in images(self.d))))
        k = 0.46 / np.abs(inc).max()
        ax = self.rax = self.axes(X + 58, 366, 770, 565)
        ax.patch.set_alpha(0)
        ax.set(xlim=(0, T_MAX * 1e6), ylim=(-5.75, 0.6), yticks=-np.arange(6), xlabel="Time after the start of the burst (µs)", xticks=np.arange(0, 701, 100))
        ax.set_yticklabels([f"T{q}" for q in range(7, 13)], color=c.ink)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        self.inc, self.sca = inc * k + 0.0, sca * k
        self.lines = [(ax.plot([], [], color=c.wave, lw=1.6)[0], ax.plot([], [], color=c.scatter, lw=1.6)[0]) for _ in range(6)]
        self.cursor = ax.axvline(0, color=c.muted, lw=1)
        self.text(X, 338, "Direct wave and its reflections", fontsize=16, color=c.wave, fontweight="bold")
        self.text(X + 370, 338, "Scattered wave", fontsize=16, color=c.scatter, fontweight="bold")
        self.text(X, 1040, "The scattered wave is drawn several times stronger than the measured one.", fontsize=14.5, color=c.muted)

    def draw(self, t):
        tp = float(np.clip((t - MOVE[0]) / (MOVE[1] - MOVE[0]), 0, 1)) * T_MAX
        img = surface_image(Camera(), self.wave.incident(tp), SCATTER * self.wave.scattered(tp), self.theme,
                            (-PLATE / 2, PLATE / 2, -PLATE / 2, PLATE / 2), 900, height=1.0, fade=ramp_up(tp, 0, 20e-6), over=1, plate="#14243B")
        self.surface.set_data(img)
        r = self.v90 * (tp - 0.5 * CYCLES / F0) * 100
        phi = np.linspace(0, 2 * np.pi, 361)
        x, y = self.src[0] + max(r, 0) * np.cos(phi), self.src[1] + max(r, 0) * np.sin(phi)
        x[(x < 0) | (x > PLATE) | (y < 0) | (y > PLATE)] = np.nan
        self.circle.set_data(x, y)
        set_alpha([self.circle], 0.9 * ramp_up(r, 4, 4) * (1 - ramp_up(t, 4.6, 0.6)))
        self.clock.set_text(f"{tp * 1e6:.0f} µs")
        self.steps.draw(t)
        n = int(np.searchsorted(self.t, tp))
        for i, (p, q) in enumerate(self.lines):
            p.set_data(self.t[:n] * 1e6, self.inc[:n, i] - i)
            q.set_data(self.t[:n] * 1e6, self.sca[:n, i] - i)
        self.cursor.set_xdata([tp * 1e6] * 2)
