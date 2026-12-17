"""Shared pieces for Phase 5: echo candidates per path and the consistency of echo times with one point."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "phase3"))
sys.path.insert(0, str(HERE.parent / "phase4"))
import phase3_echo as p3  # noqa: E402
import phase4_tof_map as p4  # noqa: E402, F401  (used by the Phase 5 scripts)
from rapidw.geometry import OGW_DAMAGES  # noqa: E402

P3RES = HERE.parent / "phase3" / "results"
K_CAND = 3  # candidate echo times kept per path
Z_MIN = 2.0  # a candidate must stand at least this far above the healthy 95th percentile


def load_z():
    zf = np.load(P3RES / "echo_snr_obs.npz")
    return zf["z"].astype(float), zf["t"], zf["t_min"]


def candidates(z, t, t_min, k=K_CAND, z_min=Z_MIN):
    """Times (s) and SNR of the k strongest local maxima of z after the direct wave starts.

    Returns times (28, 36, k) and weights (28, 36, k); missing candidates have weight 0 and time nan.
    """
    nd, _, npth = z.shape
    T = np.full((nd, npth, k), np.nan)
    W = np.zeros((nd, npth, k))
    for d in range(nd):
        for p in range(npth):
            zz = z[d, :, p]
            loc = np.where((zz[1:-1] > zz[:-2]) & (zz[1:-1] >= zz[2:]) & (zz[1:-1] >= z_min))[0] + 1
            loc = loc[t[loc] >= t_min[p]]
            if len(loc) == 0:
                continue
            loc = loc[np.argsort(-zz[loc])][:k]
            # parabolic refinement of the peak time
            a, b, c = zz[loc - 1], zz[loc], zz[np.minimum(loc + 1, len(zz) - 1)]
            den = a - 2 * b + c
            off = np.where(np.abs(den) > 1e-12, 0.5 * (a - c) / den, 0.0)
            T[d, p, :len(loc)] = t[loc] + off / p3.FS
            W[d, p, :len(loc)] = np.log(zz[loc])
    return T, W


def consistency(tau, T, W, sigma):
    """Score of a point: sum over paths of the best weighted Gaussian match of a candidate to tau.

    tau (..., 36) predicted echo times; T, W (36, k) candidates of one damage; sigma (s).
    A path whose candidates all miss tau contributes about 0, so wrong peaks cost little.
    """
    d = T - tau[..., None]
    g = W * np.exp(-0.5 * (np.nan_to_num(d, nan=1e3) / sigma) ** 2)
    return g.max(axis=-1).sum(axis=-1)


def grid_localise(T, W, grid, model, sigma, n=100):
    """Maximum of the consistency score on an n x n grid (cm)."""
    x = (np.arange(n) + 0.5) / n * 0.5
    X, Y = np.meshgrid(x, x, indexing="ij")
    pts = np.stack([X, Y], axis=-1)
    tau = p3.echo_times(pts, grid, model)  # (n, n, 36)
    S = consistency(tau, T, W, sigma)
    i, j = np.unravel_index(np.argmax(S), S.shape)
    return pts[i, j] * 100, S


def true_cm():
    return OGW_DAMAGES.astype(float)
