"""Phases 3 to 6 at one excitation frequency, with every setting frozen at its 40 kHz value.

What is refitted at each frequency (same procedure as at 40 kHz, no damage labels):
  - the isotropic velocity M0 and t0, from the direct-wave peak times of Phase 1 at that frequency,
    with the pairs removed by the peak/onset consistency rule of the Phase 3 refit (B1);
  - the matched filter, which uses a 5-cycle Hann burst at that frequency;
  - the noise floor and the healthy reference, from the 60 baselines at that frequency.
What is kept from 40 kHz: OBS baseline rule, TOF time width 25 us, edge weight 0, fusion share a = 0.2,
the particle filter settings.

Usage:
    python experiments/frequencies/run_frequency.py --freq 60 [--no-pf]
With --velocity-40 the 40 kHz velocity is kept. Writes results/freq_<f>.json or freq_<f>_v40.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
for sub in ("phase3", "phase5", "phase6"):
    sys.path.insert(0, str(HERE.parent / sub))
import fusion as fu  # noqa: E402
import particle_filter as pf  # noqa: E402
import pf_fusion as pff  # noqa: E402
import velocity_refit as vr  # noqa: E402,F401  (switches the Phase 2 fit to the plain Gaussian likelihood)
from common import p3, p4, true_cm  # noqa: E402
from phase3_echo import p2  # noqa: E402
from rapidw.data import load_ogw, resolve_data_dir  # noqa: E402
from rapidw.geometry import Grid  # noqa: E402

RES = HERE / "results"
SIGMA_US, W_EDGE, ALPHA = 25.0, 0.0, 0.2
ALPHAS = tuple(np.round(np.linspace(0, 1, 11), 2))


def m0_fit(fk):
    """Isotropic velocity from the Phase 1 peak times at fk kHz, B1 pair selection. Returns dict."""
    z = np.load(p2.PHASE1)
    fi = list(z["frequencies"]).index(fk)
    t = np.median(z["peak"][fi], axis=1)
    on = np.median(z["onset"][fi], axis=1)
    _, d, phi = p2.load_data()  # geometry only
    g = (t - on) * 1e6
    A = np.c_[np.ones(len(t)), d * 100]
    w = np.ones(len(t))
    for _ in range(20):
        c = np.linalg.lstsq(A * w[:, None], g * w, rcond=None)[0]
        r = g - A @ c
        s = 1.4826 * np.median(np.abs(r))
        w = (np.abs(r) < 3 * s).astype(float)
    keep = np.abs(r) <= 3 * s
    x0 = p2.fit_model(p2.M0(), t[keep], d[keep], phi[keep])
    res = (t[keep] - p2.M0().predict(x0, d[keep], phi[keep])) * 1e6
    return {"t0_s": float(x0[0] * 1e-6), "v0": float(np.exp(x0[1])), "sigma_us": float(np.exp(x0[2])),
            "n_pairs": int(keep.sum()), "median_abs_residual_us": float(np.median(np.abs(res)))}


def echo_features(data, fk, vel):
    """Echo SNR z (28, n, 36), healthy z (60, n, 36), t_min (36,) and the RAPID-W OBS maps."""
    base = p3.excitation
    p3.excitation = lambda f0=fk * 1e3, fs=p3.FS: base(f0, fs)
    try:
        env_d, env_h, _, _ = p3.residual_envs(data, "obs")
    finally:
        p3.excitation = base
    z, _ = p3.snr(env_d, env_h)
    zh = p4.healthy_z_loo(env_h)
    grid = np.radians(np.arange(0, 180, 0.5))
    model = (vel["t0_s"], np.full(len(grid), vel["v0"]))
    t_min = p3.direct_times(grid, model) - 2.5 / (fk * 1e3)
    return z, zh, t_min, grid, model


def echo_auc(z, t_min, grid, model):
    """Share of (damage, path) pairs where z at the true echo time beats z at a random later time."""
    tt = p3.times(z.shape[1])
    te = p3.echo_times(true_cm() / 100.0, grid, model)
    rng = np.random.default_rng(0)
    t_rand = t_min[None, :] + rng.uniform(0, 1, (200, 28, 36)) * (tt[-1] - 120e-6 - t_min[None, :])
    z_rand = np.stack([p3.z_at(z, tr) for tr in t_rand])
    return float(np.mean(p3.z_at(z, te)[None] > z_rand))


def tof_maps(z, zh, t_min, vel, grid):
    x, y = grid.mesh()
    P = np.clip(np.stack([x.ravel(), y.ravel()], 1) / 100.0, 0.005, 0.495)
    th = np.zeros((len(P), 5))
    out = np.zeros((28, 50, 50))
    for k in range(28):
        lz = pf.stage_trace(z[k], SIGMA_US, zh, "mean")
        out[k] = pf.score(P, th, lz, t_min, vel["t0_s"], vel["v0"], W_EDGE).reshape(50, 50)
    return out


def summary(e):
    return {"mean_cm": float(e.mean()), "median_cm": float(np.median(e)), "within_3cm": int((e <= 3).sum()),
            "errors_cm": e.round(2).tolist()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", type=int, required=True)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--no-pf", action="store_true")
    ap.add_argument("--velocity-40", action="store_true",
                    help="use the 40 kHz M0 fit (v0 and t0) instead of the refit at this frequency")
    args = ap.parse_args(argv)
    RES.mkdir(exist_ok=True)
    fk = args.freq
    truth = true_cm()
    grid = Grid()
    out = {"frequency_khz": fk, "frozen": {"sigma_us": SIGMA_US, "w_edge": W_EDGE, "a": ALPHA, "baseline": "obs"}}

    vel = m0_fit(40 if args.velocity_40 else fk)
    out["velocity"] = vel
    out["velocity_source_khz"] = 40 if args.velocity_40 else fk
    print(f"{fk} kHz: v0 {vel['v0']:.1f} m/s, t0 {vel['t0_s'] * 1e6:.2f} us, {vel['n_pairs']} pairs, "
          f"median |res| {vel['median_abs_residual_us']:.1f} us", flush=True)

    data = load_ogw(fk, resolve_data_dir(args.data_dir))
    z, zh, t_min, vgrid, model = echo_features(data, fk, vel)
    out["echo_auc"] = echo_auc(z, t_min, vgrid, model)
    print(f"  echo AUC (true echo time vs random time) {out['echo_auc']:.3f}", flush=True)

    def err(maps):
        return np.linalg.norm(fu.argmax_cm(maps, grid) - truth, axis=1)

    R = fu.rapidw_maps(data, "obs")
    S = tof_maps(z, zh, t_min, vel, grid)
    Rn, Sn = fu.standardise(R), fu.standardise(S)
    out["rapidw_obs"] = summary(err(R))
    out["tof_only"] = summary(err(S))
    out["fusion_grid"] = summary(err((1 - ALPHA) * Sn + ALPHA * Rn))
    out["alpha_curve_mean_cm"] = {str(a): float(err((1 - a) * Sn + a * Rn).mean()) for a in ALPHAS}
    for name in ("rapidw_obs", "tof_only", "fusion_grid"):
        r = out[name]
        print(f"  {name:12s} mean {r['mean_cm']:5.2f} median {r['median_cm']:5.2f} within 3 cm {r['within_3cm']:2d}",
              flush=True)
    print("  mean error by a:", {a: round(v, 2) for a, v in out["alpha_curve_mean_cm"].items()}, flush=True)

    if not args.no_pf:
        g = np.arange(50) / 100.0
        GX, GY = np.meshgrid(g, g, indexing="ij")
        ctx = {"z": z, "t_min": t_min, "zh": zh, "t0": vel["t0_s"], "v0": vel["v0"], "R": R,
               "G": np.clip(np.stack([GX.ravel(), GY.ravel()], 1), 0.005, 0.495)}
        e, s = [], []
        for k in range(28):
            tic = time.time()
            r = pf.run(z[k], t_min, vel["t0_s"], vel["v0"], seed=k, fix_velocity=True,
                       scorer=pff.fused_scorer(ctx, k, ALPHA, W_EDGE))
            e.append(float(np.linalg.norm(r["median_cm"] - truth[k])))
            s.append(r["spread_cm"])
            print(f"  D{k + 1:2d} PF err {e[-1]:5.2f} spread {s[-1]:4.1f} ({time.time() - tic:.0f} s)", flush=True)
        e, s = np.array(e), np.array(s)
        out["pf_fusion"] = summary(e) | {"spread_cm": np.round(s, 2).tolist(),
                                         "corr_spread_error": float(np.corrcoef(s, e)[0, 1])}
        print(f"  PF fusion mean {e.mean():.2f} median {np.median(e):.2f} within 3 cm {(e <= 3).sum()}", flush=True)

    name = f"freq_{fk}_v40.json" if args.velocity_40 else f"freq_{fk}.json"
    (RES / name).write_text(json.dumps(out, indent=1))
    print("saved", RES / name)


if __name__ == "__main__":
    main()
