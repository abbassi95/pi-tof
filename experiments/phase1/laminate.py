"""Bending stiffness of the OGW laminate from the ply data (thesis Table 5.1) and the A0 velocity ratio."""

from __future__ import annotations

import numpy as np

# 3D stiffness of the unidirectional ply, GPa (Hexply M21/34%/UD134/T700/300, thesis Table 5.1)
C11, C12, C13, C22, C23, C33, C66 = 130.0, 6.1, 6.1, 11.2, 5.2, 11.2, 4.2
LAYUP = [45, 0, -45, 90, -45, 0, 45, 90]  # outer to mid-plane, symmetric
THICKNESS = 2e-3  # m


def reduced_stiffness() -> tuple[float, float, float, float]:
    """Plane-stress stiffness Q11, Q22, Q12, Q66 of the ply (GPa)."""
    return C11 - C13 ** 2 / C33, C22 - C23 ** 2 / C33, C12 - C13 * C23 / C33, C66


def qbar(theta_deg: float) -> np.ndarray:
    q11, q22, q12, q66 = reduced_stiffness()
    c, s = np.cos(np.radians(theta_deg)), np.sin(np.radians(theta_deg))
    Q = np.zeros((3, 3))
    Q[0, 0] = q11 * c ** 4 + 2 * (q12 + 2 * q66) * s ** 2 * c ** 2 + q22 * s ** 4
    Q[1, 1] = q11 * s ** 4 + 2 * (q12 + 2 * q66) * s ** 2 * c ** 2 + q22 * c ** 4
    Q[0, 1] = (q11 + q22 - 4 * q66) * s ** 2 * c ** 2 + q12 * (s ** 4 + c ** 4)
    Q[2, 2] = (q11 + q22 - 2 * q12 - 2 * q66) * s ** 2 * c ** 2 + q66 * (s ** 4 + c ** 4)
    Q[0, 2] = (q11 - q12 - 2 * q66) * s * c ** 3 + (q12 - q22 + 2 * q66) * s ** 3 * c
    Q[1, 2] = (q11 - q12 - 2 * q66) * s ** 3 * c + (q12 - q22 + 2 * q66) * s * c ** 3
    return Q + np.triu(Q, 1).T


def abd(layup=LAYUP, h=THICKNESS):
    """In-plane stiffness A (N/m) and bending stiffness D (N m) of the symmetric laminate."""
    plies = list(layup) + list(layup)[::-1]
    z = -h / 2 + h / len(plies) * np.arange(len(plies) + 1)
    A = sum(qbar(t) * 1e9 * (z[k + 1] - z[k]) for k, t in enumerate(plies))
    D = sum(qbar(t) * 1e9 * (z[k + 1] ** 3 - z[k] ** 3) / 3 for k, t in enumerate(plies))
    return A, D


def bending_stiffness(theta_deg, D=None):
    """Bending stiffness in direction theta (measured from the 0 deg fibre direction = plate x axis)."""
    if D is None:
        D = abd()[1]
    c, s = np.cos(np.radians(theta_deg)), np.sin(np.radians(theta_deg))
    return (D[0, 0] * c ** 4 + 2 * (D[0, 1] + 2 * D[2, 2]) * c ** 2 * s ** 2 + D[1, 1] * s ** 4
            + 4 * D[0, 2] * c ** 3 * s + 4 * D[1, 2] * c * s ** 3)


def a0_velocity_ratio(theta_deg, D=None):
    """A0 velocity relative to 90 deg in thin-plate theory: (D(theta) / D(90))^(1/4).

    Thin-plate theory overestimates the absolute A0 velocity, and it neglects the difference between
    the direction of the wave front and of the energy flow; only the shape over angle is used here.
    """
    return (bending_stiffness(theta_deg, D) / bending_stiffness(90.0, D)) ** 0.25
