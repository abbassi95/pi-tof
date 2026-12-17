"""Phase 8: variants of the fused particle filter of Phase 6, for the ablation table.

Each run changes one thing against the Phase 6 filter (a = 0.2, RAPID-W with OBS baseline, healthy
mean reference, M0 velocity, 4000 particles, time widths 60 to 10 us in five stages, seed = damage):
  --a 0 / 1          no RAPID-W / RAPID-W only
  --rapidw fixed     RAPID-W with the fixed baseline
  --ref none         echo score without the healthy reference
  --velocity M2/M3   direction-dependent velocity of the Phase 3 refit (Bayesian Mindlin / PINN),
                     with the harmonics of the filter fitted to the curve
  --n, --stages      fewer particles or stages
  --seed-offset      another random seed
Usage:
    python experiments/phase8/ablations.py --tag no_rapidw --a 0
Writes results/abl_<tag>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "phase5"))
sys.path.insert(0, str(HERE.parent / "phase6"))
import particle_filter as pf  # noqa: E402
import pf_fusion as pff  # noqa: E402
from common import load_z, p4, true_cm  # noqa: E402

RES = HERE / "results"


def theta_for_curve(grid, v):
    """Mean speed and filter harmonics (theta, 5) that reproduce the curve v(phi) on grid (0 to pi)."""
    vm = float(np.mean(v))
    B = np.c_[np.cos(2 * grid), np.sin(2 * grid), np.cos(4 * grid), np.sin(4 * grid)]
    c = np.linalg.lstsq(B, v / vm - 1, rcond=None)[0]
    fit = vm * (1 + B @ c)
    return vm, np.r_[0.0, c], float(np.max(np.abs(fit - v)))


def context(args):
    z, _, t_min = load_z()
    zh = np.load(HERE.parent / "phase5" / "results" / "healthy_z_obs.npz")["zh"].astype(float)
    grid, models, _, _ = p4.load_models()
    t0, v = models[args.velocity]
    v0, theta, fit_err = theta_for_curve(grid, v)
    g = np.arange(50) / 100.0
    GX, GY = np.meshgrid(g, g, indexing="ij")
    R = np.load(HERE.parent / "phase6" / "results" / "fusion_maps.npz")[f"R_{args.rapidw}"]
    return {"z": z, "t_min": t_min, "zh": zh, "t0": t0, "v0": v0, "theta": theta, "curve_fit_err": fit_err,
            "R": R, "G": np.clip(np.stack([GX.ravel(), GY.ravel()], 1), 0.005, 0.495)}


def scorer_for(ctx, k, a, ref, w_edge=0.0):
    z, t_min, zh, t0, v0, G = ctx["z"], ctx["t_min"], ctx["zh"], ctx["t0"], ctx["v0"], ctx["G"]
    th_c = ctx["theta"]
    R = ctx["R"][k]
    Rn = (R - R.mean()) / R.std()
    stats = {}

    def scorer(X, _th, sig):
        if a >= 1.0:
            return pff.bilinear(Rn, X)
        lz = pf.stage_trace(z[k], sig, zh, ref)
        if sig not in stats:
            sg = pf.score(G, np.broadcast_to(th_c, (len(G), 5)), lz, t_min, t0, v0, w_edge)
            stats[sig] = (sg.mean(), sg.std())
        mu, sd = stats[sig]
        S = (pf.score(X, np.broadcast_to(th_c, (len(X), 5)), lz, t_min, t0, v0, w_edge) - mu) / sd
        return (1 - a) * S + a * pff.bilinear(Rn, X)

    return scorer


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--a", type=float, default=0.2)
    ap.add_argument("--rapidw", choices=("obs", "fixed"), default="obs")
    ap.add_argument("--ref", choices=("mean", "none"), default="mean")
    ap.add_argument("--velocity", choices=("M0", "M2", "M3"), default="M0")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--stages", default="60,40,25,15,10")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--damages", default=None, help="comma-separated damage indices (0-based)")
    args = ap.parse_args(argv)
    RES.mkdir(exist_ok=True)
    pf.SIGMAS_US = tuple(float(s) for s in args.stages.split(","))
    ctx = context(args)
    truth = true_cm()
    ks = range(28) if args.damages is None else [int(k) for k in args.damages.split(",")]
    print(f"{args.tag}: v0 {ctx['v0']:.1f} m/s, curve fit error {ctx['curve_fit_err']:.1f} m/s", flush=True)
    rows = []
    for k in ks:
        tic = time.time()
        r = pf.run(ctx["z"][k], ctx["t_min"], ctx["t0"], ctx["v0"], n=args.n, seed=k + 1000 * args.seed_offset,
                   fix_velocity=True, scorer=scorer_for(ctx, k, args.a, args.ref))
        e = float(np.linalg.norm(r["median_cm"] - truth[k]))
        rows.append({"damage": k, "err_cm": e, "est_cm": r["median_cm"].tolist(), "spread_cm": r["spread_cm"]})
        print(f"  D{k + 1:2d} err {e:5.2f} ({time.time() - tic:.0f} s)", flush=True)
    e = np.array([r["err_cm"] for r in rows])
    out = {"tag": args.tag, "args": vars(args), "curve_fit_err_m_s": ctx["curve_fit_err"], "mean_cm": float(e.mean()),
           "median_cm": float(np.median(e)), "within_3cm": int((e <= 3).sum()), "rows": rows}
    (RES / f"abl_{args.tag}.json").write_text(json.dumps(out, indent=1))
    print(f"{args.tag}: mean {e.mean():.2f} median {np.median(e):.2f} within 3 cm {(e <= 3).sum()}", flush=True)


if __name__ == "__main__":
    main()
