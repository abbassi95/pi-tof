"""Phase 2: velocity models M0-M3 for the A0 arrival times at 40 kHz (OGW 1, healthy data only).

M0  isotropic: t = t0 + d / v
M1  Mindlin laminate theory from the ply data, nothing fitted except t0 (both +-45 deg orientations)
M2  M1 with fitted stiffness factors (a_D, r11, r66, b16), Bayesian: physics prior on the factors,
    likelihood = inlier Gaussian + uniform outlier component (pairs where edge reflections
    overlap the direct wave),
    Laplace approximation of the posterior
M3  PINN: a small network gives a relative correction delta(psi) of the wavenumber k(psi); the loss is
    the same data term + lambda * mean residual of the Mindlin dispersion equation at 180
    collocation directions (including the directions no pair covers). lambda -> infinity gives M2.

Evaluation: 11-fold cross-validation over pairs, leave-one-transducer-out, and a direction hold-out
(train on 0 deg and 70-110 deg, test on the diagonals). Arrival times: Phase 1 peak estimate, median
over the 60 baselines.

Usage:
    python experiments/phase2/phase2_velocity.py
"""

from __future__ import annotations

import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np

from rapidw.geometry import OGW_TRANSDUCERS
from velocity_models import THICKNESS, RHO, directional_stiffness, mindlin_k, ray_group_speed, scaled_stiffness

HERE = Path(__file__).parent
PHASE1 = HERE.parent / "phase1" / "results" / "arrival_times.npz"
F0 = 40e3
OUT_RANGE = 400.0  # us, width of the uniform outlier component
Z95 = 1.645  # 90 % interval of the inlier Gaussian
PAIRS = list(combinations(range(1, 13), 2))
LAM_NAMES = ["log_aD", "log_r11", "log_r66", "b16"]
PRIOR_SD = np.array([0.3, 0.3, 0.3, 1.5])  # physics prior around the laminate values (b16 around 0)

# ---------------------------------------------------------------------------------------------
# data


def load_data():
    z = np.load(PHASE1)
    fi = list(z["frequencies"]).index(40)
    t = np.median(z["peak"][fi], axis=1)
    tr = OGW_TRANSDUCERS / 100
    a = np.array([tr[i - 1] for i, _ in PAIRS])
    s = np.array([tr[j - 1] for _, j in PAIRS])
    d = np.linalg.norm(s - a, axis=1)
    phi = np.mod(np.arctan2(s[:, 1] - a[:, 1], s[:, 0] - a[:, 0]), np.pi)
    return t, d, phi


# ---------------------------------------------------------------------------------------------
# likelihood and a small optimiser (numpy only)


def mixture_nll(res, log_sigma, logit_eps):
    """Inlier Gaussian (sigma) + uniform outlier component on [-OUT_RANGE/2, OUT_RANGE/2] us, share eps.

    About 10-30 % of the pairs are shifted by 60-135 us because the edge reflection overlaps the
    direct wave (Phase 1); the uniform component absorbs them.
    """
    s = np.exp(log_sigma)
    eps = 1 / (1 + np.exp(-logit_eps))
    g = np.exp(-0.5 * (res / s) ** 2) / (np.sqrt(2 * np.pi) * s)
    return -np.sum(np.log((1 - eps) * g + eps / OUT_RANGE), axis=-1)


def inlier_prob(res, log_sigma, logit_eps):
    s = np.exp(log_sigma)
    eps = 1 / (1 + np.exp(-logit_eps))
    g = (1 - eps) * np.exp(-0.5 * (res / s) ** 2) / (np.sqrt(2 * np.pi) * s)
    return g / (g + eps / OUT_RANGE)


def num_grad(f, x, h=1e-5):
    g = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x)
        e[i] = h * max(1.0, abs(x[i]))
        g[i] = (f(x + e) - f(x - e)) / (2 * e[i])
    return g


def num_hess(f, x, h=1e-4):
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        e = np.zeros(n)
        e[i] = h * max(1.0, abs(x[i]))
        H[i] = (num_grad(f, x + e) - num_grad(f, x - e)) / (2 * e[i])
    return 0.5 * (H + H.T)


def bfgs(f, x0, n_iter=300, tol=1e-9):
    x = np.array(x0, float)
    fx, g = f(x), num_grad(f, x)
    B = np.eye(len(x)) / max(1.0, np.linalg.norm(g))
    for _ in range(n_iter):
        p = -B @ g
        p_norm = np.max(np.abs(p))
        if p_norm > 0.5:  # limit the trial step in parameter space
            p = p * 0.5 / p_norm
        step = 1.0
        while True:
            xn = x + step * p
            try:
                fn = f(xn)
            except (OverflowError, ValueError, FloatingPointError):
                fn = np.inf
            if (np.isfinite(fn) and fn <= fx + 1e-4 * step * g @ p) or step < 1e-10:
                break
            step *= 0.5
        if not np.isfinite(fn):
            break
        gn = num_grad(f, xn)
        s_, y = xn - x, gn - g
        if abs(fx - fn) < tol * (1 + abs(fx)):
            x, fx, g = xn, fn, gn
            break
        if s_ @ y > 1e-12:
            rho = 1 / (s_ @ y)
            I_ = np.eye(len(x))
            B = (I_ - rho * np.outer(s_, y)) @ B @ (I_ - rho * np.outer(y, s_)) + rho * np.outer(s_, s_)
        x, fx, g = xn, fn, gn
    return x, fx


# ---------------------------------------------------------------------------------------------
# models; each returns predict(params, d, phi) and a negative log posterior


def lam_params(x):
    return {"a_D": math.exp(x[0]), "r11": math.exp(x[1]), "r66": math.exp(x[2]), "b16": x[3]}


class M0:
    name = "M0 isotropic"

    def init(self, t, d, phi):
        A = np.c_[np.ones(len(d)), d]
        c, *_ = np.linalg.lstsq(A, t, rcond=None)
        return np.array([c[0] * 1e6, math.log(1 / c[1]), math.log(5.0), -1.5])  # t0, log v, log sigma, logit eps

    def predict(self, x, d, phi):
        return x[0] * 1e-6 + d / np.exp(x[1])

    def nlp(self, x, t, d, phi):
        return mixture_nll((t - self.predict(x, d, phi)) * 1e6, x[2], x[3])


class M1:
    def __init__(self, b16):
        self.b16 = b16
        self.name = f"M1 Mindlin theory (b16={b16:+.0f})"

    def init(self, t, d, phi):
        v, _ = ray_group_speed(phi, F0, {"b16": self.b16})
        return np.array([np.median(t - d / v) * 1e6, math.log(5.0), -1.5])

    def predict(self, x, d, phi):
        v, _ = ray_group_speed(phi, F0, {"b16": self.b16})
        return x[0] * 1e-6 + d / v

    def nlp(self, x, t, d, phi):
        return mixture_nll((t - self.predict(x, d, phi)) * 1e6, x[1], x[2])


class M2:
    name = "M2 Mindlin, fitted stiffness (Bayesian)"

    def init(self, t, d, phi, b16=-1.0):
        x = np.array([0.0, 0.0, 0.0, b16, 0.0, math.log(5.0), -1.5])
        v, _ = ray_group_speed(phi, F0, lam_params(x))
        x[4] = np.median(t - d / v) * 1e6
        return x

    def predict(self, x, d, phi):
        v, _ = ray_group_speed(phi, F0, lam_params(x))
        return x[4] * 1e-6 + d / v

    def nlp(self, x, t, d, phi):
        prior = 0.5 * np.sum((x[:4] / PRIOR_SD) ** 2)
        return mixture_nll((t - self.predict(x, d, phi)) * 1e6, x[5], x[6]) + prior


# ---------------------------------------------------------------------------------------------
# M3: physics-informed network for delta(psi)

N_COL = 180
PSI_COL = np.linspace(0, np.pi, N_COL, endpoint=False)


def features(psi):
    return np.stack([f(2 * n * psi) for n in (1, 2, 3) for f in (np.cos, np.sin)], axis=-1)  # (n, 6)


FEAT = features(PSI_COL)
H = 8
N_NN = 6 * H + H + H + 1


def nn_delta(w):
    return nn_delta_batch(w[None])[0]


def nn_delta_batch(W):
    """Relative correction of k on the collocation grid for a batch of weight vectors (B, N_NN)."""
    W1 = W[:, :6 * H].reshape(-1, 6, H)
    b1 = W[:, 6 * H:7 * H]
    W2 = W[:, 7 * H:8 * H]
    b2 = W[:, 8 * H]
    hdn = np.tanh(np.einsum("nf,bfh->bnh", FEAT, W1) + b1[:, None, :])
    return 0.15 * np.tanh(np.einsum("bnh,bh->bn", hdn, W2) + b2[:, None])  # bounded relative correction


def group_speed_from_delta(phi_ray, k_m, vr_m, delta):
    """Ray group speed for wavenumber k = k_m (1 + delta) on the collocation grid (batch over rows)."""
    delta = np.atleast_2d(delta)
    k = k_m[None] * (1 + delta)
    vr = vr_m[None] / (1 + delta)
    lnk = np.log(k)
    dpsi = PSI_COL[1] - PSI_COL[0]
    dlnk = (np.roll(lnk, -1, axis=1) - np.roll(lnk, 1, axis=1)) / (2 * dpsi)
    phi = PSI_COL[None] + -np.arctan(dlnk)
    vg = vr * np.sqrt(1 + dlnk ** 2)
    out = np.empty((delta.shape[0], len(phi_ray)))
    q = np.mod(phi_ray, np.pi)
    for b in range(delta.shape[0]):
        o = np.argsort(phi[b])
        ph = np.r_[phi[b, o] - np.pi, phi[b, o], phi[b, o] + np.pi]
        out[b] = np.interp(q, ph, np.r_[vg[b, o], vg[b, o], vg[b, o]])
    return out


def mindlin_grid(x_lam):
    D, As = scaled_stiffness(lam_params(x_lam))
    w = 2 * np.pi * F0
    Dp, Sp = directional_stiffness(PSI_COL, D, As)
    k = mindlin_k(w, Dp, Sp)
    dw = 1e-4 * w
    vr = 2 * dw / (mindlin_k(w + dw, Dp, Sp) - mindlin_k(w - dw, Dp, Sp))
    return k, vr, Dp, Sp


def dispersion_residual(k, k_m, Dp, Sp):
    """Mindlin dispersion function at k, normalised by D S k_m^4 (zero on the Mindlin branch)."""
    w = 2 * np.pi * F0
    I_ = THICKNESS ** 3 / 12
    F = (Dp * Sp * k ** 4 - (Dp * RHO * THICKNESS + Sp * RHO * I_) * w ** 2 * k ** 2
         - (Sp - RHO * I_ * w ** 2) * RHO * THICKNESS * w ** 2)
    return F / (Dp * Sp * k_m ** 4)


class M3:
    def __init__(self, lam):
        self.lam = lam
        self.name = f"M3 PINN (lambda={lam:g})"

    def split(self, x):
        return x[:4], x[4], x[5:7], x[7:]  # laminate factors, t0 (us), (log sigma, logit eps), weights

    def predict(self, x, d, phi):
        xl, t0, _, w = self.split(x)
        k_m, vr_m, _, _ = mindlin_grid(xl)
        v = group_speed_from_delta(phi, k_m, vr_m, nn_delta(w))[0]
        return t0 * 1e-6 + d / v

    def loss_terms(self, x, t, d, phi):
        xl, t0, ls, w = self.split(x)
        k_m, vr_m, Dp, Sp = mindlin_grid(xl)
        delta = nn_delta(w)
        v = group_speed_from_delta(phi, k_m, vr_m, delta)[0]
        data = mixture_nll((t - t0 * 1e-6 - d / v) * 1e6, ls[0], ls[1])
        phys = np.mean(dispersion_residual(k_m * (1 + delta), k_m, Dp, Sp) ** 2)
        prior = 0.5 * np.sum((xl / PRIOR_SD) ** 2) + 1e-3 * np.sum(w ** 2)
        return data, phys, prior

    def nlp(self, x, t, d, phi):
        data, phys, prior = self.loss_terms(x, t, d, phi)
        return data + self.lam * len(t) * phys + prior

    def grad(self, x, t, d, phi, h=1e-4):
        """Finite-difference gradient; the network part is evaluated as one batch of perturbations."""
        f = lambda z: self.nlp(z, t, d, phi)  # noqa: E731
        g = np.zeros_like(x)
        for i in range(7):  # laminate factors, t0, log sigma, logit eps
            e = np.zeros_like(x)
            e[i] = h * max(1.0, abs(x[i]))
            g[i] = (f(x + e) - f(x - e)) / (2 * e[i])
        xl, t0, ls, w = self.split(x)
        k_m, vr_m, Dp, Sp = mindlin_grid(xl)
        E = np.eye(N_NN) * h
        Wb = np.r_[w[None] + E, w[None] - E]  # (2 N_NN, N_NN)
        delta = nn_delta_batch(Wb)
        v = group_speed_from_delta(phi, k_m, vr_m, delta)
        data = mixture_nll((t[None] - t0 * 1e-6 - d[None] / v) * 1e6, ls[0], ls[1])
        phys = np.mean(dispersion_residual(k_m[None] * (1 + delta), k_m[None], Dp[None], Sp[None]) ** 2, axis=1)
        tot = data + self.lam * len(t) * phys + 1e-3 * np.sum(Wb ** 2, axis=1)
        g[7:] = (tot[:N_NN] - tot[N_NN:]) / (2 * h)
        return g

    def fit(self, t, d, phi, x_m2, n_iter=1500, lr=0.01, seed=0):
        """Adam, warm start at the M2 solution with a small random network (delta close to 0)."""
        rng = np.random.default_rng(seed)
        x = np.r_[x_m2[:7], 0.1 * rng.standard_normal(N_NN)]
        m = np.zeros_like(x)
        v = np.zeros_like(x)
        best = (self.nlp(x, t, d, phi), x.copy())
        for it in range(1, n_iter + 1):
            g = self.grad(x, t, d, phi)
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g ** 2
            x = x - lr * (m / (1 - 0.9 ** it)) / (np.sqrt(v / (1 - 0.999 ** it)) + 1e-8)
            if it % 25 == 0:
                fx = self.nlp(x, t, d, phi)
                if fx < best[0]:
                    best = (fx, x.copy())
        return best[1]


# ---------------------------------------------------------------------------------------------
# fitting and evaluation


def fit_model(model, t, d, phi, x_m2=None):
    if isinstance(model, M3):
        return model.fit(t, d, phi, x_m2)
    f = lambda z: model.nlp(z, t, d, phi)  # noqa: E731
    if isinstance(model, M2):
        best = None
        for b in (-1.0, 1.0):  # start from both orientations, keep the better
            x, fx = bfgs(f, model.init(t, d, phi, b16=b))
            if best is None or fx < best[1]:
                best = (x, fx)
        return best[0]
    x, _ = bfgs(f, model.init(t, d, phi))
    return x


def splits(d, phi):
    n = len(d)
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    out = {"pairs_11fold": [np.sort(perm[k::11]) for k in range(11)]}
    out["leave_one_transducer_out"] = [np.array([k for k, (i, j) in enumerate(PAIRS) if tr in (i, j)])
                                       for tr in range(1, 13)]
    deg = np.degrees(phi)
    diag = np.where(((deg > 40) & (deg < 66)) | ((deg > 114) & (deg < 140)))[0]
    out["direction_holdout"] = [diag]
    return out


def sigma_index(model):
    return {M0: 2, M1: 1, M2: 5, M3: 5}[type(model)]


def evaluate(models, t, d, phi):
    res = {}
    for split_name, folds in splits(d, phi).items():
        res[split_name] = {}
        for model in models:
            r = np.full(len(t), np.nan)
            cover = np.full(len(t), np.nan)
            for test in folds:
                train = np.setdiff1d(np.arange(len(t)), test)
                x_m2 = fit_model(M2(), t[train], d[train], phi[train]) if isinstance(model, M3) else None
                x = fit_model(model, t[train], d[train], phi[train], x_m2)
                pred = model.predict(x, d[test], phi[test])
                rr = (t[test] - pred) * 1e6
                if split_name == "leave_one_transducer_out":  # each pair is held out twice; keep the first
                    keep = np.isnan(r[test])
                    r[test[keep]] = rr[keep]
                    cover[test[keep]] = np.abs(rr[keep]) <= Z95 * math.exp(x[sigma_index(model)])
                else:
                    r[test] = rr
                    cover[test] = np.abs(rr) <= Z95 * math.exp(x[sigma_index(model)])
            m = ~np.isnan(r)
            res[split_name][model.name] = {
                "median_abs_us": float(np.median(np.abs(r[m]))),
                "p80_abs_us": float(np.percentile(np.abs(r[m]), 80)),
                "share_within_5us": float(np.mean(np.abs(r[m]) < 5)),
                "coverage_90pct_interval": float(np.mean(cover[m])),
                "residuals_us": np.round(r, 2).tolist(),
            }
            print(f"  {split_name:26s} {model.name:44s} median|res| {res[split_name][model.name]['median_abs_us']:6.2f} us"
                  f"  p80 {res[split_name][model.name]['p80_abs_us']:6.2f}  <5us {res[split_name][model.name]['share_within_5us']:.2f}"
                  f"  cov90 {res[split_name][model.name]['coverage_90pct_interval']:.2f}", flush=True)
    return res


def paired_bootstrap(r_a, r_b, n=4000, seed=0):
    """CI of the difference of median absolute residuals (a - b), resampling pairs."""
    rng = np.random.default_rng(seed)
    a, b = np.abs(np.asarray(r_a, float)), np.abs(np.asarray(r_b, float))
    m = ~(np.isnan(a) | np.isnan(b))  # direction hold-out: only the held-out pairs
    a, b = a[m], b[m]
    idx = rng.integers(0, len(a), (n, len(a)))
    diff = np.median(a[idx], axis=1) - np.median(b[idx], axis=1)
    return [float(np.percentile(diff, 5)), float(np.percentile(diff, 95))]


def main():
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    t, d, phi = load_data()
    summary = {"frequency_khz": 40, "n_pairs": len(t)}

    # full-data fits
    full = {}
    for model in (M0(), M1(+1.0), M1(-1.0), M2()):
        x = fit_model(model, t, d, phi)
        full[model.name] = x
    x_m2 = full["M2 Mindlin, fitted stiffness (Bayesian)"]
    Hm = num_hess(lambda z: M2().nlp(z, t, d, phi), x_m2)
    cov = np.linalg.inv(Hm)
    sd = np.sqrt(np.diag(cov))
    summary["M2_map"] = {n: float(v) for n, v in zip(LAM_NAMES + ["t0_us", "log_sigma_us", "logit_eps"], x_m2)}
    summary["M2_posterior_sd"] = {n: float(v) for n, v in zip(LAM_NAMES + ["t0_us", "log_sigma_us", "logit_eps"], sd)}
    print("M2 MAP:", summary["M2_map"], "\n   sd:", summary["M2_posterior_sd"])

    # posterior of v(phi) from the Laplace approximation
    rng = np.random.default_rng(1)
    samples = rng.multivariate_normal(x_m2, cov, 400)
    phi_grid = np.radians(np.arange(0, 180, 1.0))
    vs = np.array([ray_group_speed(phi_grid, F0, lam_params(s))[0] for s in samples])
    v_map, curves = ray_group_speed(phi_grid, F0, lam_params(x_m2))
    summary["M2_velocity"] = {"phi_deg": np.degrees(phi_grid).tolist(), "v_map": v_map.round(1).tolist(),
                              "v_p05": np.percentile(vs, 5, axis=0).round(1).tolist(),
                              "v_p95": np.percentile(vs, 95, axis=0).round(1).tolist(),
                              "max_skew_deg": float(np.abs(curves["skew_deg"]).max())}
    for name in ("M0 isotropic", "M1 Mindlin theory (b16=+1)", "M1 Mindlin theory (b16=-1)"):
        x = full[name]
        summary[name] = {"params": x.tolist()}
    v_m1, _ = ray_group_speed(phi_grid, F0, {"b16": -1.0})
    summary["M1_velocity_b16_minus1"] = v_m1.round(1).tolist()
    summary["M0_v"] = float(math.exp(full["M0 isotropic"][1]))

    # choose lambda of the PINN by the 11-fold pair cross-validation, then evaluate it
    print("selecting lambda for M3 ...", flush=True)
    folds = splits(d, phi)["pairs_11fold"]
    lam_scores = {}
    for lam in (0.1, 1.0, 10.0, 100.0):
        r = np.full(len(t), np.nan)
        for test in folds:
            train = np.setdiff1d(np.arange(len(t)), test)
            xm2 = fit_model(M2(), t[train], d[train], phi[train])
            xm3 = M3(lam).fit(t[train], d[train], phi[train], xm2, n_iter=600)
            r[test] = (t[test] - M3(lam).predict(xm3, d[test], phi[test])) * 1e6
        lam_scores[lam] = float(np.median(np.abs(r)))
        print(f"  lambda {lam:g}: CV median|res| {lam_scores[lam]:.2f} us", flush=True)
    lam_best = min(lam_scores, key=lam_scores.get)
    summary["M3_lambda_cv"] = {str(k): v for k, v in lam_scores.items()}
    summary["M3_lambda"] = lam_best

    models = [M0(), M1(+1.0), M1(-1.0), M2(), M3(lam_best)]
    print("cross-validation ...", flush=True)
    ev = evaluate(models, t, d, phi)
    summary["cv"] = ev
    names = [m.name for m in models]
    summary["bootstrap_diff_vs_M2"] = {
        s: {n: paired_bootstrap(ev[s][n]["residuals_us"], ev[s][names[3]]["residuals_us"]) for n in names if n != names[3]}
        for s in ev}

    # full-data PINN fit for the figure
    x_m3 = M3(lam_best).fit(t, d, phi, x_m2)
    k_m, vr_m, _, _ = mindlin_grid(x_m3[:4])
    delta = nn_delta(x_m3[7:])
    summary["M3_full"] = {"delta_max_abs": float(np.abs(delta).max()),
                          "v": group_speed_from_delta(phi_grid, k_m, vr_m, delta)[0].round(1).tolist(),
                          "delta_psi_deg": np.degrees(PSI_COL).tolist(), "delta": delta.round(4).tolist()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    np.savez(out / "m2_posterior_samples.npz", samples=samples, phi_deg=np.degrees(phi_grid), v_samples=vs)
    print("done")


if __name__ == "__main__":
    main()
