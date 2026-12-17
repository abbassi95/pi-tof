"""Phase 7: uncertainty of the fused localisation (Phase 6) and its calibration on the 28 damages.

Two kinds of uncertainty are compared.

1. An error radius around the particle filter estimate, r = q * u, where u is a measure computed without
   labels and q is calibrated by leaving one damage out (jackknife conformal: q is the
   ceil(0.9 (n + 1))-th smallest ratio err / u of the other 27 damages). Measures u:
     constant     u = 1 (the same radius for every damage),
     spread       size of the final particle cloud,
     disagreement distance between the TOF map maximum and the RAPID-W map maximum,
     pf_vs_grid   distance between the filter estimate and the maximum of the fused map,
     peak_width   radius of the area where the fused map is within 1 SD of its maximum.
2. A posterior over the plate, p(x) proportional to exp(F(x) / T), with F the fused map of Phase 6 and
   the temperature T chosen by leaving one damage out (maximum likelihood of the true positions of
   the other 27). Its highest-density regions give credible regions at any level.

Usage:
    python experiments/phase7/uncertainty.py      (after Phase 6)
Writes results/uncertainty_summary.json and results/posterior_maps.npz.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from rapidw.geometry import OGW_DAMAGES

HERE = Path(__file__).parent
P6 = HERE.parent / "phase6" / "results"
RES = HERE / "results"
A = 0.2
LEVELS = np.round(np.arange(0.1, 0.96, 0.05), 2)
TEMPS = np.geomspace(0.03, 3.0, 80)
G = np.arange(50.0)  # cm, cell positions of the 1 cm grid
GX, GY = np.meshgrid(G, G, indexing="ij")


def standardise(m):
    f = m.reshape(m.shape[0], -1)
    return ((f - f.mean(1, keepdims=True)) / f.std(1, keepdims=True)).reshape(m.shape)


def argmax_cm(m):
    i, j = np.unravel_index(np.argmax(m), m.shape)
    return np.array([G[i], G[j]])


def load():
    maps = np.load(P6 / "fusion_maps.npz")
    R, S = standardise(maps["R_obs"]), standardise(maps["S_s25_w0.0"])
    F = (1 - A) * S + A * R
    pf = json.loads((P6 / "pf_fusion_a0.2_fixed.json").read_text())["rows"]
    parts = np.load(P6 / "pf_fusion_a0.2_fixed_particles.npz")
    est = np.array([r["est_cm"] for r in pf])
    return {"R": R, "S": S, "F": F, "est": est, "spread": np.array([r["spread_cm"] for r in pf]),
            "particles": [parts[f"D{k + 1}"] * 100.0 for k in range(28)]}


def measures(d):
    u = {"constant": np.ones(28), "spread": d["spread"]}
    u["disagreement"] = np.array([np.linalg.norm(argmax_cm(d["S"][k]) - argmax_cm(d["R"][k])) for k in range(28)])
    u["pf_vs_grid"] = np.array([np.linalg.norm(argmax_cm(d["F"][k]) - d["est"][k]) for k in range(28)])
    u["peak_width"] = np.array([math.sqrt(np.sum(f >= f.max() - 1.0) / math.pi) for f in d["F"]])
    # a distance of 0 would give a zero radius; 1 cm is the grid spacing
    return {k: np.maximum(v, 1.0) for k, v in u.items()}


def conformal_radius(err, u, level):
    """Leave-one-out radius r_k = q_k u_k. Returns radii (28,)."""
    n = len(err)
    r = np.zeros(n)
    for k in range(n):
        ratio = np.sort(np.delete(err / u, k))
        idx = min(math.ceil(level * n) - 1, n - 2)  # ceil(level (n_train + 1)) - 1 with n_train = n - 1
        r[k] = ratio[idx] * u[k]
    return r


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def log_post(F, T):
    lp = F / T
    lp = lp - lp.max()
    return lp - math.log(np.exp(lp).sum())


def true_cell(k):
    t = np.clip(np.rint(OGW_DAMAGES[k]).astype(int), 0, 49)
    return t[0], t[1]


def posterior_level(lp, cell):
    """Smallest credible level whose highest-density region contains the cell."""
    p = np.exp(lp)
    return float(p[p >= p[cell]].sum())


def hpd_area(lp, level):
    p = np.sort(np.exp(lp).ravel())[::-1]
    return int(np.searchsorted(np.cumsum(p), level) + 1)


def main():
    RES.mkdir(exist_ok=True)
    d = load()
    truth = OGW_DAMAGES.astype(float)
    err = np.linalg.norm(d["est"] - truth, axis=1)
    out = {"n": 28, "point_estimate_mean_error_cm": float(err.mean()), "radius": {}, "posterior": {}}

    # 1. error radius around the filter estimate
    u = measures(d)
    print(f"filter estimate: mean error {err.mean():.2f} cm")
    for name, uu in u.items():
        cov = {}
        for lv in LEVELS:
            r = conformal_radius(err, uu, lv)
            cov[str(lv)] = float(np.mean(err <= r))
        r90 = conformal_radius(err, uu, 0.9)
        r50 = conformal_radius(err, uu, 0.5)
        row = {"spearman_with_error": spearman(uu, err) if name != "constant" else None,
               "coverage_90": float(np.mean(err <= r90)), "mean_radius_90_cm": float(r90.mean()),
               "median_radius_90_cm": float(np.median(r90)), "coverage_50": float(np.mean(err <= r50)),
               "mean_radius_50_cm": float(r50.mean()), "coverage_by_level": cov,
               "u": uu.round(3).tolist(), "radius_90_cm": r90.round(2).tolist()}
        out["radius"][name] = row
        sp = "" if row["spearman_with_error"] is None else f"rank corr {row['spearman_with_error']:+.2f}  "
        print(f"  {name:12s} {sp}90 %: covered {np.sum(err <= r90):2d}/28, mean radius {r90.mean():5.2f} cm | "
              f"50 %: covered {np.sum(err <= r50):2d}/28, mean radius {r50.mean():5.2f} cm", flush=True)

    # raw particle cloud: level at which the truth enters the cloud around its median
    lv_cloud = np.array([np.mean(np.linalg.norm(P - np.median(P, 0), axis=1) <= e)
                         for P, e in zip(d["particles"], err)])
    out["particle_cloud"] = {"truth_level": lv_cloud.round(3).tolist(),
                             "coverage_by_level": {str(lv): float(np.mean(lv_cloud <= lv)) for lv in LEVELS}}
    print(f"  raw particle cloud: 90 % region covers {np.sum(lv_cloud <= 0.9)}/28")

    # 2. tempered posterior of the fused map
    cells = [true_cell(k) for k in range(28)]
    nll = np.array([[-log_post(d["F"][k], T)[cells[k]] for k in range(28)] for T in TEMPS])  # (nT, 28)
    lp_all, levels, area90, area50, t_k = [], [], [], [], []
    for k in range(28):
        T = TEMPS[np.argmin(np.delete(nll, k, axis=1).sum(1))]
        lp = log_post(d["F"][k], T)
        lp_all.append(lp)
        t_k.append(float(T))
        levels.append(posterior_level(lp, cells[k]))
        area90.append(hpd_area(lp, 0.9))
        area50.append(hpd_area(lp, 0.5))
    levels, area90, area50 = np.array(levels), np.array(area90), np.array(area50)
    T_all = float(TEMPS[np.argmin(nll.sum(1))])
    post_mean = np.array([[np.sum(np.exp(lp) * GX), np.sum(np.exp(lp) * GY)] for lp in lp_all])
    e_pm = np.linalg.norm(post_mean - truth, axis=1)
    out["posterior"] = {
        "temperature_all": T_all, "temperature_loo": t_k, "truth_level": levels.round(3).tolist(),
        "coverage_by_level": {str(lv): float(np.mean(levels <= lv)) for lv in LEVELS},
        "coverage_90": float(np.mean(levels <= 0.9)), "coverage_50": float(np.mean(levels <= 0.5)),
        "area_90_cm2": area90.tolist(), "area_50_cm2": area50.tolist(),
        "equiv_radius_90_cm_mean": float(np.mean(np.sqrt(area90 / math.pi))),
        "equiv_radius_50_cm_mean": float(np.mean(np.sqrt(area50 / math.pi))),
        "posterior_mean_error_cm": e_pm.round(2).tolist(), "posterior_mean_error_mean_cm": float(e_pm.mean()),
        "nll_by_temperature": {"T": TEMPS.round(4).tolist(), "mean_nll": nll.mean(1).round(4).tolist()}}
    print(f"posterior: T (all 28) {T_all:.3f}, LOO T {min(t_k):.3f}-{max(t_k):.3f}; 90 % region covers "
          f"{np.sum(levels <= 0.9)}/28 (equivalent radius {np.mean(np.sqrt(area90 / math.pi)):.2f} cm), "
          f"50 % covers {np.sum(levels <= 0.5)}/28 ({np.mean(np.sqrt(area50 / math.pi)):.2f} cm); "
          f"posterior mean error {e_pm.mean():.2f} cm", flush=True)
    (RES / "uncertainty_summary.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(RES / "posterior_maps.npz", log_post=np.array(lp_all), F=d["F"])


if __name__ == "__main__":
    main()
