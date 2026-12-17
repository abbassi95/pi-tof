"""Run the particle filter on all 28 damages for one setting and write the errors to results/."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

import bumps as bm
import particle_filter as pf
from common import HERE, load_z, p4, true_cm


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="none", choices=("none", "mean", "zscore"))
    ap.add_argument("--w-edge", type=float, default=0.25)
    ap.add_argument("--free-velocity", action="store_true")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--damages", default="all")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--bumps", default=None, choices=(None, "keep", "weaken", "drop"),
                    help="use the bump score; value = handling of the direct-wave bump")
    ap.add_argument("--min-prom", type=float, default=1.0)
    args = ap.parse_args(argv)
    z, tt, t_min = load_z()
    zh = np.load(HERE / "results" / "healthy_z_obs.npz")["zh"].astype(float) if args.ref != "none" else None
    _, models, _, _ = p4.load_models()
    t0, v = models["M0"]
    v0 = float(np.mean(v))
    ks = range(28) if args.damages == "all" else [int(k) for k in args.damages.split(",")]
    truth = true_cm()
    rows = []
    for k in ks:
        t = time.time()
        scorer = None
        if args.bumps:
            T, W, _ = bm.find_bumps(z[k], tt, t_min, min_prom=args.min_prom, direct=args.bumps)
            hw = np.r_[1.0, np.full(8, args.w_edge)]

            def scorer(X, th, sig, T=T, W=W, hw=hw):
                return bm.bump_score(pf.arrival_times(X, th, t0, v0), T, W, sig * 1e-6, hw)
        r = pf.run(z[k], t_min, t0, v0, w_edge=args.w_edge, n=args.n, seed=k,
                   fix_velocity=not args.free_velocity, zh=zh, ref=args.ref, scorer=scorer)
        e_med = float(np.linalg.norm(r["median_cm"] - truth[k]))
        e_map = float(np.linalg.norm(r["map_cm"] - truth[k]))
        th = np.median(r["theta"], axis=0)
        rows.append({"damage": k, "err_median_est": e_med, "err_map": e_map, "spread_cm": r["spread_cm"],
                     "scale": float(np.exp(th[0])), "theta": th.round(4).tolist(),
                     "beta_last": r["history"][-1]["beta"]})
        print(f"D{k + 1:2d} err {e_med:5.2f} map {e_map:5.2f} spread {r['spread_cm']:4.1f} "
              f"scale {np.exp(th[0]):.3f} beta {r['history'][-1]['beta']:.2f} ({time.time() - t:.0f} s)",
              flush=True)
    e = np.array([r["err_median_est"] for r in rows])
    s = np.array([r["spread_cm"] for r in rows])
    summ = {"ref": args.ref, "bumps": args.bumps, "min_prom": args.min_prom, "w_edge": args.w_edge, "free_velocity": args.free_velocity,
            "mean_cm": float(e.mean()), "median_cm": float(np.median(e)), "within_3cm": int((e <= 3).sum()),
            "map_mean_cm": float(np.mean([r["err_map"] for r in rows])),
            "corr_spread_error": float(np.corrcoef(s, e)[0, 1]) if len(e) > 2 else None, "rows": rows}
    print({k: v for k, v in summ.items() if k != "rows"})
    base = f"bumps_{args.bumps}" if args.bumps else args.ref
    tag = args.tag or f"pf_{base}_w{args.w_edge}_{'free' if args.free_velocity else 'fixed'}"
    (HERE / "results" / f"{tag}.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
