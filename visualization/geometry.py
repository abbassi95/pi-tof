"""Plate geometry in cm and the projection used for the oblique views."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rapidw.geometry import OGW_PAIRS, OGW_TRANSDUCERS

PLATE = 50.0  # edge length, cm
THICKNESS_MM = 2.0
TRANSDUCERS = np.array(OGW_TRANSDUCERS, float)
PAIRS = OGW_PAIRS
ACTUATORS = np.arange(6)
SENSORS = np.arange(6, 12)


def path_ends(p: int) -> tuple[np.ndarray, np.ndarray]:
    a, s = PAIRS[p]
    return TRANSDUCERS[a - 1], TRANSDUCERS[s - 1]


def path_index(actuator: int, sensor: int) -> int:
    return PAIRS.index((actuator, sensor))


@dataclass(frozen=True)
class Camera:
    """Orthographic view of the plate. tilt 90 is the view from above, turn rotates about the normal (deg)."""

    tilt: float = 90.0
    turn: float = 0.0

    def project(self, x, y, z=0.0):
        """Screen coordinates (cm) relative to the plate centre."""
        c, s = np.cos(np.radians(self.turn)), np.sin(np.radians(self.turn))
        u, v = np.asarray(x) - PLATE / 2, np.asarray(y) - PLATE / 2
        t = np.radians(self.tilt)
        return c * u - s * v, (s * u + c * v) * np.sin(t) + np.asarray(z) * np.cos(t)
