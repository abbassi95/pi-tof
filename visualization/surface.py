"""Shaded relief image of the plate with a wave field, for any tilt of the camera."""

from __future__ import annotations

import numpy as np
from matplotlib.colors import to_rgb
from PIL import Image

from .colors import Theme
from .geometry import PLATE, Camera


def _resize(a, m):
    return np.asarray(Image.fromarray(np.asarray(a, np.float32)).resize((m, m), Image.Resampling.BICUBIC))


def surface_image(cam: Camera, incident, scattered, theme: Theme, view, width: int, height: float = 1.2,
                  limit: float = 0.3, fade: float = 1.0, over: int = 2, plate: str | None = None) -> np.ndarray:
    """RGBA image of the plate surface for the screen window ``view`` = (x0, x1, y0, y1) in cm.

    ``incident`` and ``scattered`` are complex fields (real part = displacement, magnitude = envelope) or
    None. The displacement is limited to +-``limit`` and drawn with ``height`` cm per limit. The two waves
    are coloured by the envelope that dominates. ``fade`` scales colour and height together.
    """
    x0, x1, y0, y1 = view
    W = width * over
    H = int(round(width * (y1 - y0) / (x1 - x0))) * over
    m = int(1.5 * PLATE * W / (x1 - x0))  # samples per side, dense enough to leave no holes
    base = np.array(to_rgb(plate or theme.panel), np.float32)
    zero = np.zeros((2, 2), complex)
    a, b = (zero if f is None else f for f in (incident, scattered))
    u, v = _resize(a.real, m), _resize(b.real, m)
    ea, eb = _resize(np.abs(a), m), _resize(np.abs(b), m)
    z = np.clip((u + v) / limit, -1.15, 1.15) * fade
    share = np.clip(1.6 * eb**2 / (ea**2 + eb**2 + 1e-4) - 0.3, 0, 1)[..., None]
    dark = theme.name == "dark"
    hue = (1 - share) * np.array(to_rgb(theme.wave), np.float32) + share * np.array(to_rgb(theme.scatter), np.float32)
    strength = np.where(z > 0, np.abs(z) ** 0.9, (0.30 if dark else 0.16) * np.abs(z))[..., None].clip(0, 1) * 0.92
    rgb = base * (1 - strength) + hue * strength
    # light from the far left; the slope is taken over one displayed centimetre
    slope = (np.gradient(z, axis=0) - np.gradient(z, axis=1)) * m / PLATE * 0.16 * height
    if dark:
        rgb = rgb * (1 + 0.35 * np.clip(slope, -1, 1))[..., None] + 0.10 * np.clip(slope, 0, 1)[..., None]
    else:
        rgb = rgb * (1 - 0.22 * np.clip(-slope, 0, 1))[..., None]
    c = (np.arange(m) + 0.5) / m * PLATE
    X, Y = np.meshgrid(c, c, indexing="ij")
    sx, sy = cam.project(X, Y, z * height)
    i = ((sx - x0) / (x1 - x0) * W).astype(int)
    j = ((sy - y0) / (y1 - y0) * H).astype(int)
    # far parts first; the last write to a pixel stays
    x_first = np.sin(np.radians(cam.turn)) <= 0
    i, j, rgb = (q[:: 1 if x_first else -1, ::-1] for q in (i, j, rgb))
    ok = (i >= 0) & (i < W) & (j >= 0) & (j < H)
    out = np.zeros((H, W, 4), np.float32)
    out[j[ok], i[ok], :3] = rgb[ok].clip(0, 1)
    out[j[ok], i[ok], 3] = 1
    out[..., :3] *= out[..., 3:]
    out = out.reshape(H // over, over, W // over, over, 4).mean((1, 3))
    out[..., :3] /= np.maximum(out[..., 3:], 1e-6)
    return out
