"""Refit of the velocity models with the long diagonal pairs kept as data (Phase 3, option B).

Phase 2 used a likelihood with a uniform outlier component, which treated the late long diagonals as
outliers. Here the likelihood is a plain Gaussian. Pairs are removed only by a rule that uses no damage
labels: where the peak and the onset estimate of Phase 1 disagree by more than 3 MAD-based standard
deviations (relative to a straight line in distance), the peak estimate has locked onto another packet.

B1: the pairs that pass this check (54 of 66).
B2: all 66 pairs; for the flagged pairs the arrival time is the onset estimate plus the fitted
    peak - onset line at that distance.

Then M0, M2 and M3 are fitted, cross-validated on the direct waves as in Phase 2, and tested on the
echoes as in phase3_echo.py.

Usage:
    python experiments/phase3/velocity_refit.py [--no-cv]   (after phase3_echo.py)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import phase3_echo as p3
from phase3_echo import p2
from rapidw.geometry import OGW_DAMAGES

HERE = Path(__file__).parent


def gaussian_nll(res, log_sigma, logit_eps):
    """Plain Gaussian; logit_eps is ignored (kept so that the parameter vectors of Phase 2 still fit)."""
    s = np.exp(log_sigma)
    return np.sum(0.5 * (res / s) ** 2 + np.log(s), axis=-1)


p2.mixture_nll = gaussian_nll  # all Phase 2 models look the function up at call time


def consistency_flags():
    """Pairs where peak and onset disagree. Returns (t_peak, t_onset, flag, line coefficients, sigma)."""
    z = np.load(p2.PHASE1)
    fi = list(z["frequencies"]).index(40)
    t, d, _ = p2.load_data()
    on = np.median(z["onset"][fi], axis=1)
    g = (t - on) * 1e6
    A = np.c_[np.ones(len(t)), d * 100]
    w = np.ones(len(t))
    for _ in range(20):
        c = np.linalg.lstsq(A * w[:, None], g * w, rcond=None)[0]
        r = g - A @ c
        s = 1.4826 * np.median(np.abs(r))
        w = (np.abs(r) < 3 * s).astype(float)
    return t, on, np.abs(r) > 3 * s, c, s


def datasets():
    t, on, flag, c, s = consistency_flags()
    _, d, phi = p2.load_data()
    keep = ~flag
    t_b2 = np.where(flag, on + (c[0] + c[1] * d * 100) * 1e-6, t)
    info = {"line_us": [float(c[0]), float(c[1])], "sigma_us": float(s),
            "flagged": [list(p2.PAIRS[k]) for k in np.where(flag)[0]]}
    return {"B1": (t[keep], d[keep], phi[keep], np.where(keep)[0]), "B2": (t_b2, d, phi, np.arange(len(t)))}, info


def fit_all(t, d, phi):
    x0 = p2.fit_model(p2.M0(), t, d, phi)
    x2 = p2.fit_model(p2.M2(), t, d, phi)
    m3 = p2.M3(10.0)
    x3 = m3.fit(t, d, phi, x2)
    grid = np.radians(np.arange(0, 180, 0.5))
    xl, t0, _, w = m3.split(x3)
    k_m, vr_m, _, _ = p2.mindlin_grid(xl)
    models = {"M0": (x0[0] * 1e-6, np.full(len(grid), math.exp(x0[1]))),
              "M2": (x2[4] * 1e-6, p2.ray_group_speed(grid, p2.F0, p2.lam_params(x2))[0]),
              "M3": (t0 * 1e-6, p2.group_speed_from_delta(grid, k_m, vr_m, p2.nn_delta(w))[0])}
    sig = {"M0": math.exp(x0[2]), "M2": math.exp(x2[5]), "M3": math.exp(x3[5])}
    return grid, models, {"M2": x2, "M3": x3}, sig


def cv_direct(t, d, phi, idx):
    """11-fold over pairs and leave one transducer out, median |held-out residual| (us)."""
    n = len(t)
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    splits = {"pairs_11fold": [np.sort(perm[k::11]) for k in range(11)],
              "leave_one_transducer_out": [np.array([i for i, k in enumerate(idx) if tr in p2.PAIRS[k]])
                                           for tr in range(1, 13)]}
    out = {}
    for name, folds in splits.items():
        out[name] = {}
        for mname in ("M0", "M2", "M3"):
            r = np.full(n, np.nan)
            for test in folds:
                if len(test) == 0:
                    continue
                train = np.setdiff1d(np.arange(n), test)
                if mname == "M0":
                    m, x = p2.M0(), p2.fit_model(p2.M0(), t[train], d[train], phi[train])
                else:
                    x2 = p2.fit_model(p2.M2(), t[train], d[train], phi[train])
                    m, x = (p2.M2(), x2) if mname == "M2" else (p2.M3(10.0), p2.M3(10.0).fit(t[train], d[train], phi[train], x2))
                rr = (t[test] - m.predict(x, d[test], phi[test])) * 1e6
                fill = np.isnan(r[test])
                r[test[fill]] = rr[fill]
            out[name][mname] = {"median_abs_us": float(np.nanmedian(np.abs(r))), "residuals_us": np.round(r, 2).tolist()}
            print(f"    {name:26s} {mname}: {out[name][mname]['median_abs_us']:.2f} us", flush=True)
    return out


def echo_check(z, t_min, grid, models):
    true_m = OGW_DAMAGES / 100.0
    a, s_ = p3.path_points()
    D = true_m[:, None, :]
    excess = (np.linalg.norm(D - a[None], axis=-1) + np.linalg.norm(D - s_[None], axis=-1)
              - np.linalg.norm(a - s_, axis=1)[None]) * 100
    out = {}
    for name, model in models.items():
        te = p3.echo_times(true_m, grid, model)
        off = p3.nearest_peak_offset(z, te, t_min)
        pred = p3.localisation_scan(z, grid, model, t_min)
        err = np.linalg.norm(pred - OGW_DAMAGES, axis=1)
        far = excess >= 10
        out[name] = {"offset_far_median_us": float(np.nanmedian(off[far])),
                     "share_far_within_20us": float(np.mean(np.abs(np.nan_to_num(off[far], nan=1e9)) <= 20)),
                     "mean_log_z": float(np.mean(np.log(p3.z_at(z, te)))),
                     "das_mean_cm": float(err.mean()), "das_median_cm": float(np.median(err)),
                     "das_per_damage_cm": err.round(2).tolist()}
        print(f"    echoes {name}: far offset {out[name]['offset_far_median_us']:+.1f} us, "
              f"<20us {out[name]['share_far_within_20us']:.2f}, DAS {err.mean():.2f} cm (median {np.median(err):.2f})",
              flush=True)
    for name in ("M2", "M3"):
        diff = np.array(out[name]["das_per_damage_cm"]) - np.array(out["M0"]["das_per_damage_cm"])
        out[f"das_diff_{name}_minus_M0_ci90"] = p3.bootstrap_mean_ci(diff)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cv", action="store_true")
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    zf = np.load(out / "echo_snr_obs.npz")
    z, t_min = zf["z"].astype(float), zf["t_min"]
    sets, info = datasets()
    summary = {"consistency_check": info}
    print("flagged pairs:", info["flagged"], flush=True)
    curves = {}
    for name, (t, d, phi, idx) in sets.items():
        print(f"{name}: {len(t)} pairs", flush=True)
        grid, models, xs, sig = fit_all(t, d, phi)
        res = {"n_pairs": len(t), "sigma_us": sig, "t0_us": {m: v[0] * 1e6 for m, v in models.items()},
               "M2_params": dict(zip(p2.LAM_NAMES + ["t0_us", "log_sigma_us"], xs["M2"][:6].tolist())),
               "v_at_deg": {m: {str(a): float(p3.speed(grid, v[1], np.radians(a))) for a in (0, 30, 50, 90, 130, 150)}
                            for m, v in models.items()}}
        print("  sigma (us):", {k: round(v, 2) for k, v in sig.items()}, flush=True)
        print("  v at 0/30/50/90/130/150 deg:", {m: [round(x) for x in r.values()] for m, r in res["v_at_deg"].items()},
              flush=True)
        res["echoes"] = echo_check(z, t_min, grid, models)
        if not args.no_cv:
            res["cv"] = cv_direct(t, d, phi, idx)
        summary[name] = res
        curves.update({f"{name}_v_{m}": v[1] for m, v in models.items()})
        curves.update({f"{name}_t0_{m}": v[0] for m, v in models.items()})
        curves["grid"] = grid
    np.savez(out / "velocity_models_refit.npz", **curves)
    (out / "summary_refit.json").write_text(json.dumps(summary, indent=1))
    print("done")


if __name__ == "__main__":
    main()
