"""Particle filter for one damage: position and velocity curve are found together.

Each particle is a hypothesis: a damage position (x, y) and a velocity curve
    v(phi) = v0 exp(c0) (1 + c1 cos 2phi + c2 sin 2phi + c3 cos 4phi + c4 sin 4phi),
drawn from a prior band around the isotropic B1 fit (the velocity spectrum). For every particle the
arrival times of the scattered wave are predicted for all 36 paths, for the direct scattered path and
for the 8 paths with one reflection at a plate edge (image sources). The score of a particle is
    S = sum_p [ log(1 + z~_p(tau_p,direct)) + w_edge sum_h log(1 + z~_p(tau_p,h)) ],
where z~ is the echo SNR smoothed with a Gaussian of width sigma_t. The filter starts with a wide
sigma_t (wide bands, like the Phase 4 map) and makes it narrower in each stage (thin lines).
Between the stages the particles are reweighted (tempering with an adaptive step so that half of the
particles keep a useful weight), resampled and moved by a few Metropolis steps.
"""

from __future__ import annotations

import numpy as np

from rapidw.geometry import OGW_PAIRS, OGW_TRANSDUCERS

FS = 500e3
T_OFF = (10 * 20 + 9.5) / 10e6
PLATE = 0.5  # m
A_TR = np.array([OGW_TRANSDUCERS[i - 1] for i, _ in OGW_PAIRS]) / 100.0
S_TR = np.array([OGW_TRANSDUCERS[j - 1] for _, j in OGW_PAIRS]) / 100.0
EDGES = ("x0", "x50", "y0", "y50")
PRIOR_SD = np.array([0.04, 0.03, 0.03, 0.02, 0.02])  # log scale and harmonic coefficients of v(phi)
SIGMAS_US = (60.0, 40.0, 25.0, 15.0, 10.0)  # annealing of the time tolerance


def mirror(P, e):
    P = P.copy()
    if e == "x0":
        P[..., 0] = -P[..., 0]
    elif e == "x50":
        P[..., 0] = 2 * PLATE - P[..., 0]
    elif e == "y0":
        P[..., 1] = -P[..., 1]
    else:
        P[..., 1] = 2 * PLATE - P[..., 1]
    return P


def velocity(phi, theta, v0):
    """v(phi) for particles: phi (N, ...), theta (N, 5)."""
    th = theta.reshape(theta.shape[:1] + (1,) * (phi.ndim - 1) + (5,))
    return v0 * np.exp(th[..., 0]) * (1 + th[..., 1] * np.cos(2 * phi) + th[..., 2] * np.sin(2 * phi)
                                      + th[..., 3] * np.cos(4 * phi) + th[..., 4] * np.sin(4 * phi))


def leg(P, Q, theta, v0):
    dv = Q - P
    return np.linalg.norm(dv, axis=-1) / velocity(np.arctan2(dv[..., 1], dv[..., 0]), theta, v0)


def arrival_times(X, theta, t0, v0):
    """Predicted times (N, 36, 9): direct scatter, then (edge, reflected leg) for the 4 edges x 2 legs."""
    P = X[:, None, :]  # (N, 1, 2)
    a, s = A_TR[None], S_TR[None]
    out = [leg(a, P, theta, v0) + leg(P, s, theta, v0)]
    for e in EDGES:
        out.append(leg(a, P, theta, v0) + leg(P, mirror(s, e), theta, v0))  # reflection on the way to S
        out.append(leg(mirror(a, e), P, theta, v0) + leg(P, s, theta, v0))  # reflection on the way to D
    return t0 + np.stack(out, axis=-1)


def smooth_traces(z, sigma_us):
    """log(1 + z) smoothed in time with a Gaussian (sigma in us); z (..., n, 36)."""
    s = sigma_us * 1e-6 * FS
    half = int(np.ceil(4 * s))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / s) ** 2)
    k /= k.sum()
    n = z.shape[-2]
    pad = np.pad(z, [(0, 0)] * (z.ndim - 2) + [(half, half), (0, 0)], mode="edge")
    zz = sum(w * pad[..., i:i + n, :] for i, w in enumerate(k))
    return np.log1p(zz)


def stage_trace(z, sigma_us, zh=None, ref="none"):
    """Trace used in the score: log(1 + z~), minus the healthy mean ("mean") or as a healthy z-score
    ("zscore"). zh (60, n, 36) are the healthy z traces."""
    lz = smooth_traces(z, sigma_us)
    if ref == "none":
        return lz
    key = (id(zh), sigma_us)
    if key not in _REF_CACHE:
        lh = smooth_traces(zh, sigma_us)
        _REF_CACHE[key] = (lh.mean(axis=0), np.maximum(lh.std(axis=0), 1e-3))
    mu, sd = _REF_CACHE[key]
    return (lz - mu) / sd if ref == "zscore" else lz - mu


_REF_CACHE: dict = {}


def score(X, theta, lz, t_min, t0, v0, w_edge):
    tau = arrival_times(X, theta, t0, v0)  # (N, 36, 9)
    n = lz.shape[0]
    f = np.clip((tau - T_OFF) * FS, 0, n - 1.001)
    i = np.floor(f).astype(int)
    w = f - i
    p = np.arange(36)[None, :, None]
    val = (1 - w) * lz[i, p] + w * lz[i + 1, p]
    val = val * (tau >= t_min[None, :, None])
    hw = np.r_[1.0, np.full(8, w_edge)]
    return np.sum(val * hw, axis=(1, 2))


def log_prior(X, theta):
    inside = np.all((X > 0.01) & (X < PLATE - 0.01), axis=1)
    return np.where(inside, -0.5 * np.sum((theta / PRIOR_SD) ** 2, axis=1), -np.inf)


def ess(logw):
    w = np.exp(logw - logw.max())
    w /= w.sum()
    return 1.0 / np.sum(w ** 2)


def run(z, t_min, t0, v0, w_edge=0.25, n=4000, n_moves=4, seed=0, fix_velocity=False, trace=None,
        zh=None, ref="none", scorer=None, on_step=None):
    """Annealed particle filter for one damage. Returns dict with particles, weights and estimates.

    on_step(stage, sigma_us, X) is called after each resampling and each move (for animations)."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.01, PLATE - 0.01, (n, 2))
    theta = np.zeros((n, 5)) if fix_velocity else rng.normal(0, PRIOR_SD, (n, 5))
    beta = 0.0
    hist = []
    for sig in SIGMAS_US:
        if scorer is None:
            lz = stage_trace(z, sig, zh, ref)

            def f(X_, th_):
                return score(X_, th_, lz, t_min, t0, v0, w_edge)
        else:
            def f(X_, th_):
                return scorer(X_, th_, sig)
        sc = f(X, theta)
        # tempering: raise beta until the effective sample size drops to half
        lo, hi = 0.0, 50.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if ess(mid * (sc - sc.max())) > n / 2:
                lo = mid
            else:
                hi = mid
        beta = max(beta, lo)
        logw = beta * sc
        w = np.exp(logw - logw.max())
        w /= w.sum()
        idx = rng.choice(n, n, p=w)
        X, theta, sc = X[idx], theta[idx], sc[idx]
        if on_step is not None:
            on_step(len(hist), sig, X.copy())
        # Metropolis moves at the current tolerance and temperature
        step_x = max(0.003, 0.5 * np.std(X, axis=0).mean())
        step_t = 0.5 * PRIOR_SD
        acc = 0
        for _ in range(n_moves):
            Xn = X + rng.normal(0, step_x, X.shape)
            tn = theta if fix_velocity else theta + rng.normal(0, step_t, theta.shape)
            scn = f(Xn, tn)
            la = beta * (scn - sc) + log_prior(Xn, tn) - log_prior(X, theta)
            ok = np.log(rng.uniform(size=n)) < la
            X[ok], theta[ok], sc[ok] = Xn[ok], tn[ok], scn[ok]
            acc += ok.mean()
            if on_step is not None:
                on_step(len(hist), sig, X.copy())
        hist.append({"sigma_us": sig, "beta": float(beta), "acceptance": float(acc / n_moves),
                     "spread_cm": float(np.sqrt(np.trace(np.cov(X.T))) * 100)})
        if trace is not None:
            trace.append(X.copy())
    best = int(np.argmax(sc))
    est = np.median(X, axis=0)
    return {"X": X, "theta": theta, "score": sc, "map_cm": X[best] * 100, "median_cm": est * 100,
            "spread_cm": float(np.sqrt(np.trace(np.cov(X.T))) * 100), "history": hist}
