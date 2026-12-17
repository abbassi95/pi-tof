"""Phase 5 diagnosis: what limits the localisation, the velocity or the choice of the echo peaks?

The damage positions are used here only to build the oracle cases (a) best velocity for each damage and
(b) the correct peak for each path. They show how much each lever could gain at most.

Usage:
    python experiments/phase5/diagnosis.py
"""

from __future__ import annotations

import json

import numpy as np

import common as c

SIGMA = 15e-6  # s, tolerance of the consistency score
SCALES = np.round(np.arange(0.88, 1.121, 0.02), 2)


def main():
    z, t, t_min = c.load_z()
    T, W = c.candidates(z, t, t_min)
    grid, models, _, _ = c.p4.load_models()
    true = c.true_cm()
    out = {"n_candidates_mean": float((W > 0).sum(-1).mean()), "share_paths_without_candidate": float(((W > 0).sum(-1) == 0).mean())}
    res = {}
    for m, (t0, v) in models.items():
        te_true = c.p3.echo_times(true / 100, grid, (t0, v))  # (28, 36)
        # share of paths where one candidate is within 20 us of the true echo time
        dmin = np.nanmin(np.abs(T - te_true[..., None]), axis=-1)
        hit = np.nan_to_num(dmin, nan=1) < 20e-6
        # (0) plain: all candidates, model velocity
        e0 = np.array([np.linalg.norm(c.grid_localise(T[k], W[k], grid, (t0, v), SIGMA)[0] - true[k]) for k in range(28)])
        # (a) oracle velocity: best scale per damage (chosen with the label)
        ea, sbest = [], []
        for k in range(28):
            errs = [np.linalg.norm(c.grid_localise(T[k], W[k], grid, (t0, v * s), SIGMA)[0] - true[k]) for s in SCALES]
            ea.append(min(errs))
            sbest.append(float(SCALES[int(np.argmin(errs))]))
        ea = np.array(ea)
        # (b) oracle peaks: per path only the candidate closest to the true echo time, if within 30 us
        j = np.nanargmin(np.nan_to_num(np.abs(T - te_true[..., None]), nan=1), axis=-1)
        Tb = np.take_along_axis(T, j[..., None], -1)
        Wb = np.take_along_axis(W, j[..., None], -1) * (np.abs(Tb - te_true[..., None]) < 30e-6)
        eb = np.array([np.linalg.norm(c.grid_localise(Tb[k], Wb[k], grid, (t0, v), SIGMA)[0] - true[k]) for k in range(28)])
        # (c) both
        ec = []
        for k in range(28):
            ec.append(min(np.linalg.norm(c.grid_localise(Tb[k], Wb[k], grid, (t0, v * s), SIGMA)[0] - true[k]) for s in SCALES))
        ec = np.array(ec)
        res[m] = {"share_paths_with_candidate_within_20us": float(hit.mean()),
                  "plain": e0.tolist(), "oracle_velocity": ea.tolist(), "oracle_velocity_scale": sbest,
                  "oracle_peaks": eb.tolist(), "oracle_both": ec.tolist()}
        print(f"{m}: candidate within 20 us on {hit.mean():.2f} of the paths | mean (median) error: "
              f"plain {e0.mean():.2f} ({np.median(e0):.2f}) | best velocity {ea.mean():.2f} ({np.median(ea):.2f}) | "
              f"correct peaks {eb.mean():.2f} ({np.median(eb):.2f}) | both {ec.mean():.2f} ({np.median(ec):.2f}) cm",
              flush=True)
    out["models"] = res
    (c.HERE / "results").mkdir(exist_ok=True)
    (c.HERE / "results" / "diagnosis.json").write_text(json.dumps(out, indent=1))
    print("candidates per path", out["n_candidates_mean"], "paths without candidate", out["share_paths_without_candidate"])


if __name__ == "__main__":
    main()
