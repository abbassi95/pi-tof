"""Illustrative A0 wave field in the plate. It is a calculation, not a measurement.

The field is a sum over frequencies of cylindrical waves from the actuator. The wavenumber comes from the
Mindlin plate model of Phase 2 with the bending stiffness fitted to the direct waves (refit B1), so the
fronts are direction dependent and dispersive. The damage is a point scatterer that radiates equally in all
directions. Reflections at the four edges come from one image source per edge with reflection coefficient 1.
Not modelled: the S0 mode, damping, the size of the transducers, the directivity of the scatterer, its
true strength, and second reflections.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from .data import load_json
from .geometry import PLATE

F0 = 40e3
CYCLES = 5
R_MIN = 0.6  # cm, limits the amplitude next to a source


@cache
def _model():
    import velocity_models as vm

    x = load_json("phase3/results/summary_refit.json")["B1"]["M2_params"]
    params = {"a_D": np.exp(x["log_aD"]), "r11": np.exp(x["log_r11"]), "r66": np.exp(x["log_r66"]), "b16": x["b16"]}
    return vm, vm.directional_stiffness(vm.PSI, *vm.scaled_stiffness(params))


@cache
def spectrum(n: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """Angular frequencies and complex weights of the 5-cycle Hann burst that starts at t = 0."""
    f = np.linspace(18e3, 62e3, n)
    t = np.linspace(0, CYCLES / F0, 2001)
    s = np.sin(2 * np.pi * F0 * t) * np.sin(np.pi * t * F0 / CYCLES) ** 2
    w = 2 * np.pi * f
    S = np.exp(-1j * np.outer(w, t)) @ s * (t[1] - t[0]) * 2 * (f[1] - f[0])
    return w, S


@cache
def _ray_wavenumber(n_dir: int = 361) -> np.ndarray:
    """Phase per metre along rays: max over front directions psi of k(psi) cos(phi - psi). (n_w, n_dir)."""
    vm, (D, S) = _model()
    phi = np.linspace(0, np.pi, n_dir)
    psi = np.r_[vm.PSI, vm.PSI + np.pi]
    c = np.cos(phi[:, None] - psi[None])
    out = []
    for w in spectrum()[0]:
        k = vm.mindlin_k(w, D, S)
        out.append((np.r_[k, k][None] * c).max(1))
    return np.array(out)


def ray_speed(phi) -> np.ndarray:
    """Group speed (m/s) at 40 kHz in ray direction phi (rad), from the same wavenumbers as the field."""
    w = spectrum()[0]
    K = _ray_wavenumber()
    grid = np.linspace(0, np.pi, K.shape[1])
    v = np.array([1 / np.polyval(np.polyder(np.polyfit((w - w.mean()) / w.std(), K[:, i], 3)),
                                 (2 * np.pi * F0 - w.mean()) / w.std()) * w.std() for i in range(K.shape[1])])
    return np.interp(np.mod(phi, np.pi), grid, v)


def transfer(source, X, Y) -> np.ndarray:
    """Complex transfer from a source (cm) to points (cm) for every frequency: (n_w, ...)."""
    dx, dy = np.asarray(X) - source[0], np.asarray(Y) - source[1]
    r = np.hypot(dx, dy)
    K = _ray_wavenumber()
    q = np.mod(np.arctan2(dy, dx), np.pi) / np.pi * (K.shape[1] - 1)
    i = np.minimum(q.astype(int), K.shape[1] - 2)
    f = q - i
    k = (1 - f) * K[:, i] + f * K[:, i + 1]
    return (np.exp(-1j * k * r / 100) / np.sqrt(np.maximum(r, R_MIN))).astype(np.complex64)


def images(source, edges: bool = True) -> list[np.ndarray]:
    x, y = source
    out = [np.array([x, y], float)]
    if edges:
        out += [np.array(q, float) for q in ((-x, y), (2 * PLATE - x, y), (x, -y), (x, 2 * PLATE - y))]
    return out


class WaveField:
    """Incident and scattered field of one actuator on an n x n display grid."""

    def __init__(self, actuator, damage=None, n: int = 320, edges: bool = True):
        c = (np.arange(n) + 0.5) / n * PLATE
        X, Y = np.meshgrid(c, c, indexing="ij")
        w, S = spectrum()
        self.n, self.w = n, w
        S = S[:, None, None].astype(np.complex64)
        self._inc = S * sum(transfer(q, X, Y) for q in images(actuator, edges))
        self._sca = None
        if damage is not None:
            at = sum(transfer(q, *np.array(damage, float)) for q in images(actuator, edges))
            self._sca = S * at[:, None, None] * sum(transfer(q, X, Y) for q in images(damage, edges))
        self._inc = self._inc.reshape(len(w), -1)
        if self._sca is not None:
            self._sca = self._sca.reshape(len(w), -1)

    def _at(self, C, t):
        ph = np.exp(1j * self.w * t).astype(np.complex64)
        return (ph @ C).reshape(self.n, self.n)

    def incident(self, t: float) -> np.ndarray:
        """Complex field at time t (s) after the start of the excitation: displacement in the real part,
        envelope in the magnitude. The amplitude at 1 cm from the source is about 1."""
        return self._at(self._inc, t)

    def scattered(self, t: float) -> np.ndarray:
        return self._at(self._sca, t)
