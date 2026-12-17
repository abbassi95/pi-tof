"""Separate echo bumps per path and a score that only rewards hitting a bump.

A bump is a local maximum of the echo SNR z(t). Its weight is its prominence: how far it rises above
the higher of the two valleys next to it. A flank of a large bump has no prominence, so a predicted
time that lands on the slope after the direct-wave leftover earns little. The bump that belongs to the
direct-wave leftover (the first bump within DIRECT_US of the direct arrival) can be kept, weakened or
removed.

Score of a hypothesis on one path: for each predicted arrival (direct scatter and 8 edge reflections)
the best Gaussian match to one of the bumps, times the bump weight. Paths are summed. A path that has
no bump near any prediction adds 0, the same as a path where the signal is flat, so the score does not
change when predictions move into or out of the time window.
"""

from __future__ import annotations

import numpy as np

FS = 500e3
F0 = 40e3
DIRECT_US = 40.0


def prominence(y, loc):
    """Prominence of the local maxima loc of the 1-D signal y."""
    out = np.empty(len(loc))
    for i, p in enumerate(loc):
        h = y[p]
        left = p
        while left > 0 and y[left - 1] <= h:
            left -= 1
        right = p
        while right < len(y) - 1 and y[right + 1] <= h:
            right += 1
        # valleys: minimum between the peak and the nearest higher sample on each side
        lmin = y[left:p + 1].min()
        rmin = y[p:right + 1].min()
        out[i] = h - max(lmin, rmin)
    return out


def find_bumps(z, t, t_min, min_prom=1.0, kmax=12, direct="keep", direct_factor=0.3):
    """Bumps of z (n, 36) after t_min (36,). Returns times T (36, kmax) in s (nan if missing),
    weights W (36, kmax) and a flag D (36, kmax) for the direct-wave bump."""
    n, npth = z.shape
    T = np.full((npth, kmax), np.nan)
    W = np.zeros((npth, kmax))
    D = np.zeros((npth, kmax), bool)
    t_dir = t_min + 2.5 / F0
    for p in range(npth):
        y = z[:, p]
        loc = np.where((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]))[0] + 1
        loc = loc[t[loc] >= t_min[p]]
        if len(loc) == 0:
            continue
        pr = prominence(y, loc)
        keep = pr >= min_prom
        loc, pr = loc[keep], pr[keep]
        if len(loc) == 0:
            continue
        a, b, c = y[loc - 1], y[loc], y[np.minimum(loc + 1, n - 1)]
        den = a - 2 * b + c
        off = np.where(np.abs(den) > 1e-12, 0.5 * (a - c) / den, 0.0)
        tb = t[loc] + off / FS
        w = np.log1p(pr)
        isdir = np.zeros(len(tb), bool)
        near = np.where(np.abs(tb - t_dir[p]) <= DIRECT_US * 1e-6)[0]
        if len(near):
            isdir[near[0]] = True
        if direct == "drop":
            tb, w, isdir = tb[~isdir], w[~isdir], isdir[~isdir]
        elif direct == "weaken":
            w = np.where(isdir, w * direct_factor, w)
        order = np.argsort(-w)[:kmax]
        m = len(order)
        T[p, :m], W[p, :m], D[p, :m] = tb[order], w[order], isdir[order]
    return T, W, D


def bump_score(tau, T, W, sigma, hw):
    """tau (N, 36, H) predicted times; T, W (36, K); hw (H,) weights of the arrival types. Returns (N,)."""
    d = T[None, :, None, :] - tau[..., None]  # (N, 36, H, K)
    g = W[None, :, None, :] * np.exp(-0.5 * (np.nan_to_num(d, nan=1.0) / sigma) ** 2)
    return np.sum(g.max(axis=-1) * hw, axis=(1, 2))
