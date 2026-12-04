"""A0 group velocity of the OGW laminate as a function of the ray direction (Mindlin plate theory).

Each propagation direction psi of the wave front is treated as a Mindlin plate with the bending
stiffness D(psi) and the transverse shear stiffness S(psi) of the laminate in that direction. This
neglects the coupling between directions, which is small for a nearly balanced layup. The energy of the
wave travels in a direction that differs from psi by the skew angle

    phi - psi = -atan(d ln k / d psi),

and with the group speed |v_g| = v_r sqrt(1 + (d ln k / d psi)^2), where v_r = d omega / d k at fixed psi.
A ray from transducer A to transducer S travels in the energy direction phi of the segment AS.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase1"))
from laminate import LAYUP, THICKNESS, abd  # noqa: E402

RHO = 1550.0  # kg/m^3, nominal density of the CFRP plate
KAPPA2 = np.pi ** 2 / 12  # Mindlin shear correction factor
G13, G23 = 4.2e9, 3.0e9  # transverse shear moduli of the ply (c55, c44 in thesis Table 5.1), Pa
PSI = np.linspace(0.0, np.pi, 721)[:-1]  # wave-front directions, rad


def shear_stiffness(layup=LAYUP, h=THICKNESS) -> np.ndarray:
    """Transverse shear stiffness matrix [[A44, A45], [A45, A55]] of the laminate (N/m)."""
    plies = list(layup) + list(layup)[::-1]
    t = h / len(plies)
    A = np.zeros((2, 2))
    for th in plies:
        c, s = np.cos(np.radians(th)), np.sin(np.radians(th))
        q44 = G23 * c ** 2 + G13 * s ** 2
        q55 = G23 * s ** 2 + G13 * c ** 2
        q45 = (G13 - G23) * c * s
        A += np.array([[q44, q45], [q45, q55]]) * t
    return A


def directional_stiffness(psi, D, As):
    """D(psi) (N m) and S(psi) = kappa^2 * shear stiffness in direction psi (N/m)."""
    c, s = np.cos(psi), np.sin(psi)
    Dp = (D[0, 0] * c ** 4 + 2 * (D[0, 1] + 2 * D[2, 2]) * c ** 2 * s ** 2 + D[1, 1] * s ** 4
          + 4 * D[0, 2] * c ** 3 * s + 4 * D[1, 2] * c * s ** 3)
    # shear in the x-z plane is A55, in the y-z plane A44
    Sp = KAPPA2 * (As[1, 1] * c ** 2 + As[0, 0] * s ** 2 + 2 * As[0, 1] * c * s)
    return Dp, Sp


def mindlin_k(omega, Dp, Sp, rho=RHO, h=THICKNESS):
    """Wavenumber of the flexural (A0) branch of the Mindlin plate."""
    I_ = h ** 3 / 12
    a = Dp * Sp
    b = -(Dp * rho * h + Sp * rho * I_) * omega ** 2
    c = -(Sp - rho * I_ * omega ** 2) * rho * h * omega ** 2
    k2 = (-b + np.sqrt(b ** 2 - 4 * a * c)) / (2 * a)
    return np.sqrt(k2)


def scaled_stiffness(params: dict):
    """Laminate stiffness with the scale factors used in M2.

    a_D scales all D_ij, r11 scales D11, r66 scales D12 + 2 D66 (applied to D66), b16 scales D16 and D26
    (b16 = -1 mirrors the +-45 deg directions), a_S scales the shear stiffness.
    """
    D = abd()[1].copy()
    As = shear_stiffness()
    D = D * params.get("a_D", 1.0)
    D[0, 0] *= params.get("r11", 1.0)
    D[2, 2] = ((D[0, 1] + 2 * D[2, 2]) * params.get("r66", 1.0) - D[0, 1]) / 2
    D[0, 2] *= params.get("b16", 1.0)
    D[1, 2] *= params.get("b16", 1.0)
    D[2, 0], D[2, 1] = D[0, 2], D[1, 2]
    return D, As * params.get("a_S", 1.0)


def ray_group_speed(phi_ray, f0, params: dict | None = None, delta=None, rho=RHO):
    """Group speed (m/s) along the ray directions phi_ray (rad).

    delta: optional relative correction of the wavenumber k(psi) on the PSI grid (used by the PINN),
    k -> k (1 + delta(psi)).
    Returns (speed at phi_ray, dict with the curves on the PSI grid).
    """
    params = params or {}
    D, As = scaled_stiffness(params)
    w = 2 * np.pi * f0
    Dp, Sp = directional_stiffness(PSI, D, As)
    k = mindlin_k(w, Dp, Sp, rho)
    dw = 1e-4 * w
    vr = 2 * dw / (mindlin_k(w + dw, Dp, Sp, rho) - mindlin_k(w - dw, Dp, Sp, rho))
    if delta is not None:
        k = k * (1 + delta)
        vr = vr / (1 + delta)
    lnk = np.log(k)
    n = len(PSI)
    dpsi = PSI[1] - PSI[0]
    dlnk = (np.roll(lnk, -1) - np.roll(lnk, 1)) / (2 * dpsi)  # periodic with period pi
    skew = -np.arctan(dlnk)
    phi = PSI + skew
    vg = vr * np.sqrt(1 + dlnk ** 2)
    # interpolate vg as a function of phi (periodic in pi); phi is monotonic for moderate anisotropy
    order = np.argsort(phi)
    ph, vgs = phi[order], vg[order]
    ph = np.r_[ph - np.pi, ph, ph + np.pi]
    vgs = np.r_[vgs, vgs, vgs]
    speed = np.interp(np.mod(phi_ray, np.pi), ph, vgs)
    curves = {"psi": PSI, "phi": phi, "k": k, "v_phase": w / k, "v_group": vg, "skew_deg": np.degrees(skew),
              "monotonic": bool(np.all(np.diff(phi) > 0)), "n": n}
    return speed, curves
