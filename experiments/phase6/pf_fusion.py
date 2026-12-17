"""Particle filter with the fused score F = (1 - a) S + a R for all 28 damages.

S is the Phase 5 time-of-flight score at the stage's time width, R the RAPID-W map (OBS baseline),
both standardised with their mean and SD over the 1 cm grid of the same damage. R is read at the
particle positions by bilinear interpolation. a, the edge weight and the RAPID-W baseline are the
settings chosen by leave-one-damage-out in fusion.py (the same in 27 of 28 folds).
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
import particle_filter as pf  # noqa: E402
from common import load_z, p4, true_cm  # noqa: E402

RES = HERE / "results"


def bilinear(M, P):
    """M (50, 50) on the 1 cm grid starting at 0; P (N, 2) in m."""
    f = np.clip(P * 100.0, 0, 48.999)
    i, j = np.floor(f).astype(int).T
    u, v = (f - np.floor(f)).T
    return (M[i, j] * (1 - u) * (1 - v) + M[i + 1, j] * u * (1 - v) + M[i, j + 1] * (1 - u) * v
            + M[i + 1, j + 1] * u * v)


def context():
    """Data shared by all damages: echo SNR, healthy reference, M0 model, RAPID-W maps and the grid."""
    z, _, t_min = load_z()
    zh = np.load(HERE.parent / "phase5" / "results" / "healthy_z_obs.npz")["zh"].astype(float)
    _, models, _, _ = p4.load_models()
    t0, v = models["M0"]
    g = np.arange(50) / 100.0
    GX, GY = np.meshgrid(g, g, indexing="ij")
    G = np.clip(np.stack([GX.ravel(), GY.ravel()], 1), 0.005, 0.495)
    return {"z": z, "t_min": t_min, "zh": zh, "t0": t0, "v0": float(np.mean(v)),
            "R": np.load(RES / "fusion_maps.npz")["R_obs"], "G": G}


def fused_scorer(ctx, k, a=0.2, w_edge=0.0):
    """Score function scorer(X, theta, sigma_us) of the fused map for damage k."""
    z, t_min, zh, t0, v0, G = ctx["z"], ctx["t_min"], ctx["zh"], ctx["t0"], ctx["v0"], ctx["G"]
    R = ctx["R"][k]
    Rn = (R - R.mean()) / R.std()
    stats = {}

    def scorer(X, th, sig):
        lz = pf.stage_trace(z[k], sig, zh, "mean")
        if sig not in stats:
            sg = pf.score(G, np.zeros((len(G), 5)), lz, t_min, t0, v0, w_edge)
            stats[sig] = (sg.mean(), sg.std())
        mu, sd = stats[sig]
        S = (pf.score(X, th, lz, t_min, t0, v0, w_edge) - mu) / sd
        return (1 - a) * S + a * bilinear(Rn, X)

    return scorer


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=float, default=0.2)
    ap.add_argument("--w-edge", type=float, default=0.0)
    ap.add_argument("--free-velocity", action="store_true")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args(argv)
    ctx = context()
    truth = true_cm()
    rows, keep = [], {}
    for k in range(28):
        tic = time.time()
        scorer = fused_scorer(ctx, k, args.a, args.w_edge)
        r = pf.run(ctx["z"][k], ctx["t_min"], ctx["t0"], ctx["v0"], seed=k,
                   fix_velocity=not args.free_velocity, scorer=scorer)
        e = float(np.linalg.norm(r["median_cm"] - truth[k]))
        rows.append({"damage": k, "err_cm": e, "est_cm": r["median_cm"].tolist(), "spread_cm": r["spread_cm"],
                     "scale": float(np.exp(np.median(r["theta"][:, 0])))})
        keep[f"D{k + 1}"] = r["X"][::4].astype(np.float32)
        print(f"D{k + 1:2d} err {e:5.2f} spread {r['spread_cm']:4.1f} ({time.time() - tic:.0f} s)", flush=True)
    e = np.array([r["err_cm"] for r in rows])
    s = np.array([r["spread_cm"] for r in rows])
    summ = {"a": args.a, "w_edge": args.w_edge, "free_velocity": args.free_velocity, "mean_cm": float(e.mean()),
            "median_cm": float(np.median(e)), "within_3cm": int((e <= 3).sum()),
            "corr_spread_error": float(np.corrcoef(s, e)[0, 1]), "rows": rows}
    print({k: v for k, v in summ.items() if k != "rows"})
    tag = args.tag or f"pf_fusion_a{args.a}_{'free' if args.free_velocity else 'fixed'}"
    (RES / f"{tag}.json").write_text(json.dumps(summ, indent=1))
    np.savez_compressed(RES / f"{tag}_particles.npz", **keep)


if __name__ == "__main__":
    main()
