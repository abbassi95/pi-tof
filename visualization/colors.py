"""Colours by meaning, for the light (publication) and the dark theme, and the colour maps.

A colour always stands for the same thing: blue for time of flight, amber for RAPID-W, violet for their
fusion, red for the true damage position and green for an estimate. Red and green are hard to separate for
some readers, so the two positions also differ in shape (cross and ring).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
from matplotlib.colors import ListedColormap, to_rgb


@dataclass(frozen=True)
class Theme:
    name: str
    background: str
    panel: str
    ink: str
    muted: str
    rule: str
    grid: str
    wave: str
    scatter: str
    tof: str
    rapidw: str
    fusion: str
    probability: str
    truth: str
    estimate: str
    sensor: str
    outline: str


PUBLICATION = Theme(
    name="publication", background="#FFFFFF", panel="#FFFFFF", ink="#111827", muted="#475569", rule="#94A3B8",
    grid="#E5E9F0", wave="#0891B2", scatter="#D97706", tof="#2563EB", rapidw="#D97706", fusion="#7C3AED",
    probability="#0F766E", truth="#DC2626", estimate="#0E9F6E", sensor="#475569", outline="#FFFFFF")
DARK = Theme(
    name="dark", background="#08111F", panel="#0D1A2D", ink="#E8EEF7", muted="#93A4BC", rule="#3A4C66",
    grid="#18273D", wave="#22D3EE", scatter="#FBBF24", tof="#5B93FF", rapidw="#F59E0B", fusion="#A78BFA",
    probability="#2DD4BF", truth="#F87171", estimate="#34D399", sensor="#A9B7CA", outline="#08111F")

# Light to dark on white; the dark theme runs from the plate colour to a light tint of the same hue.
_LIGHT = {
    "tof": ("#F8FAFF", "#C7DAFE", "#86AEFB", "#3F78EE", "#1D4FC4", "#142F78"),
    "rapidw": ("#FFFCF5", "#FBE3B5", "#F3BC62", "#D98A1B", "#A35A09", "#5E3208"),
    "fusion": ("#FCFAFF", "#E0D5FD", "#BBA1F8", "#8F62EE", "#6430C4", "#371A75"),
    "probability": ("#F7FCFB", "#C2E7E1", "#79C6BC", "#2F9A90", "#12695F", "#0A3B38"),
    "neutral": ("#FFFFFF", "#E8ECF1", "#CBD3DE", "#A3AFBF", "#77859A", "#4B586C"),
}
_DARK = {
    "tof": ("#0D1A2D", "#14305F", "#1F4FA8", "#3B7BEF", "#86B2FF", "#E3EDFF"),
    "rapidw": ("#0D1A2D", "#3B2A18", "#7A4A0C", "#C27A0A", "#F7B53C", "#FFEFCB"),
    "fusion": ("#0D1A2D", "#2B2358", "#51389F", "#8560E6", "#B9A1FB", "#F0EAFF"),
    "probability": ("#0D1A2D", "#103B44", "#13685F", "#1E9E8E", "#5FD9C7", "#DDFBF5"),
    "neutral": ("#0D1A2D", "#1A2A41", "#2C3F5A", "#465C7A", "#6E859F", "#A9B9CC"),
}


def _to_oklab(rgb):
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]])
    m2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]])
    return np.cbrt(lin @ m1.T) @ m2.T


def _from_oklab(lab):
    m2i = np.array([[1.0, 0.3963377774, 0.2158037573], [1.0, -0.1055613458, -0.0638541728],
                    [1.0, -0.0894841775, -1.2914855480]])
    m1i = np.array([[4.0767416621, -3.3077115913, 0.2309699292], [-1.2684380046, 2.6097574011, -0.3413193965],
                    [-0.0041960863, -0.7034186147, 1.7076147010]])
    lin = np.clip((lab @ m2i.T) ** 3 @ m1i.T, 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def ramp(anchors, n=256):
    """Colours through the anchors whose OKLab lightness changes linearly, so equal steps look equal."""
    lab = _to_oklab(np.array([to_rgb(a) for a in anchors]))
    light = np.linspace(lab[0, 0], lab[-1, 0], n)
    o = np.argsort(lab[:, 0])
    a, b = (np.interp(light, lab[o, 0], lab[o, i]) for i in (1, 2))
    return np.clip(_from_oklab(np.stack([light, a, b], 1)), 0, 1)


@cache
def colormap(quantity: str, theme: str = "publication") -> ListedColormap:
    """Sequential map of "tof", "rapidw", "fusion", "probability" or "neutral"."""
    return ListedColormap(ramp((_DARK if theme == "dark" else _LIGHT)[quantity]), f"pitof_{quantity}_{theme}")


@cache
def signed_colormap(theme: str = "publication") -> ListedColormap:
    """Diverging map for signed wave fields; zero is the colour of the plate."""
    if theme == "dark":
        low, high = ("#C4B5FD", "#7C6BE8", "#0D1A2D"), ("#0D1A2D", "#0FA3BF", "#CFF8FF")
    else:
        low, high = ("#5B21B6", "#B9A4EE", "#FAFBFC"), ("#FAFBFC", "#7CCBDD", "#0B6E8A")
    return ListedColormap(np.r_[ramp(low, 128), ramp(high, 128)], f"pitof_signed_{theme}")
