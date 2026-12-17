"""Phase 8: comparison table of all methods, ablations of the fused filter, seed spread, and the
fully held-out version of the Phase 6 and 7 results.

Held out: in Phase 6 the fusion setting chosen without the test damage was a = 0.2 (time width 25 us)
in 27 of 28 folds; for D20 it was a = 0.4 (10 us). Here D20 is rerun with its own setting
(ablations.py --tag nested_d20), and the Phase 7 posterior of D20 uses the map of that setting with a
temperature fitted on the other 27 damages.

Paired comparisons: mean difference with a 90 % bootstrap interval, damages better / worse by more than
0.5 cm, and a two-sided sign-flip permutation test on the mean difference.

Usage:
    python experiments/phase8/evaluate.py      (after ablations.py)
Writes results/evaluation.json and results/tables.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "phase7"))
import uncertainty as unc  # noqa: E402
from rapidw.geometry import OGW_DAMAGES  # noqa: E402

RES = HERE / "results"
P4, P5, P6 = (HERE.parent / p / "results" for p in ("phase4", "phase5", "phase6"))
TRUTH = OGW_DAMAGES.astype(float)
D20 = 19


def load_json(p):
    return json.loads(Path(p).read_text())


def abl(tag):
    return np.array([r["err_cm"] for r in load_json(RES / f"abl_{tag}.json")["rows"]])


def boot_ci(x, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 5)), float(np.percentile(m, 95))]


def perm_p(d, n=100000, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.choice([-1.0, 1.0], (n, len(d)))
    return float((np.sum(np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12) + 1) / (n + 1))


def describe(e):
    return {"mean_cm": float(e.mean()), "median_cm": float(np.median(e)), "within_3cm": int((e <= 3).sum()),
            "max_cm": float(e.max()), "mean_ci90": boot_ci(e), "errors_cm": e.round(2).tolist()}


def paired(e, ref):
    d = e - ref
    return {"mean_diff_cm": float(d.mean()), "diff_ci90": boot_ci(d), "better": int((d < -0.5).sum()),
            "worse": int((d > 0.5).sum()), "p_perm": perm_p(d)}


def argmax_err(maps):
    return np.array([np.linalg.norm(unc.argmax_cm(m) - t) for m, t in zip(maps, TRUTH)])


def nested_posterior():
    """Phase 7 posterior with the fold-specific fusion setting. Returns truth levels and 90 % areas."""
    maps = np.load(P6 / "fusion_maps.npz")
    R = unc.standardise(maps["R_obs"])
    F = {0.2: 0.8 * unc.standardise(maps["S_s25_w0.0"]) + 0.2 * R,
         0.4: 0.6 * unc.standardise(maps["S_s10_w0.0"]) + 0.4 * R}
    cells = [unc.true_cell(k) for k in range(28)]
    levels, area90 = [], []
    for k in range(28):
        Fk = F[0.4 if k == D20 else 0.2]
        others = [j for j in range(28) if j != k]
        nll = [sum(-unc.log_post(Fk[j], T)[cells[j]] for j in others) for T in unc.TEMPS]
        lp = unc.log_post(Fk[k], unc.TEMPS[int(np.argmin(nll))])
        levels.append(unc.posterior_level(lp, cells[k]))
        area90.append(unc.hpd_area(lp, 0.9))
    lv, a = np.array(levels), np.array(area90)
    return {"coverage_90": int((lv <= 0.9).sum()), "coverage_50": int((lv <= 0.5).sum()),
            "equiv_radius_90_cm": float(np.mean(np.sqrt(a / np.pi))), "truth_level": lv.round(3).tolist()}


def fmt_row(name, s, p=None):
    ci = s["mean_ci90"]
    row = f"| {name} | {s['mean_cm']:.2f} ({ci[0]:.1f} to {ci[1]:.1f}) | {s['median_cm']:.2f} | {s['within_3cm']} |"
    if p is None:
        return row + " | | |"
    dci = p["diff_ci90"]
    return row + f" {p['mean_diff_cm']:+.2f} ({dci[0]:+.1f} to {dci[1]:+.1f}) | {p['better']} / {p['worse']} | {p['p_perm']:.3f} |"


def main():
    maps = np.load(P6 / "fusion_maps.npz")
    p4 = load_json(P4 / "summary.json")
    full = abl("full")
    nested = full.copy()
    nested[D20] = abl("nested_d20")[0]

    methods = {
        "RAPID-W, fixed baseline": argmax_err(maps["R_fixed"]),
        "RAPID-W, closest baseline (OBS)": argmax_err(maps["R_obs"]),
        "TOF method of the thesis, corrected time base": np.array(p4["thesis_corrected"]["per_damage_cm"]),
        "TOF map, Phase 4 (settings chosen per fold)": np.array(p4["loo_selected"]["per_damage_cm"]),
        "Particle filter, TOF score, Phase 5": np.array([r["err_median_est"] for r in
                                                         load_json(P5 / "pf_mean_w0.25_fixed.json")["rows"]]),
        "Fused map, Phase 6 (setting chosen per fold)": np.array(
            load_json(P6 / "fusion_summary.json")["loo"]["Fusion, weighted sum"]["loo_errors_cm"]),
        "Fused particle filter, Phase 6 (a = 0.2)": full,
        "Fused particle filter, setting chosen per fold": nested,
    }
    out = {"methods": {}, "ablations": {}, "seeds": {}}
    ref = nested
    lines = ["Methods, 28 damages, error in cm. Difference: method minus the fused filter with the setting chosen "
             "per fold (negative = method better). Better / worse: damages differing by more than 0.5 cm.", "",
             "| Method | Mean (90 % CI) | Median | Within 3 cm | Difference (90 % CI) | Better / worse | p |",
             "|---|---|---|---|---|---|---|"]
    for name, e in methods.items():
        s = describe(e)
        p = None if e is ref else paired(e, ref)
        out["methods"][name] = s | ({"vs_final": p} if p else {})
        lines.append(fmt_row(name, s, p))

    abls = {"Phase 6 filter (a = 0.2)": "full", "No RAPID-W (a = 0)": "no_rapidw", "RAPID-W only (a = 1)": "rapidw_only",
            "RAPID-W with fixed baseline": "rapidw_fixed", "No healthy reference in the echo score": "no_ref",
            "Velocity M2 (Bayesian Mindlin)": "vel_M2", "Velocity M3 (PINN)": "vel_M3",
            "1000 particles instead of 4000": "n1000", "3 stages instead of 5 (60, 25, 10 us)": "stages3"}
    lines += ["", "Ablations of the fused particle filter. Difference: variant minus the Phase 6 filter.", "",
              "| Variant | Mean (90 % CI) | Median | Within 3 cm | Difference (90 % CI) | Better / worse | p |",
              "|---|---|---|---|---|---|---|"]
    for name, tag in abls.items():
        e = abl(tag)
        s = describe(e)
        p = None if tag == "full" else paired(e, full)
        out["ablations"][name] = s | ({"vs_full": p} if p else {})
        lines.append(fmt_row(name, s, p))

    seeds = np.stack([full, abl("seed1"), abl("seed2")])
    out["seeds"] = {"mean_cm": seeds.mean(1).round(3).tolist(), "median_cm": np.median(seeds, 1).round(3).tolist(),
                    "within_3cm": (seeds <= 3).sum(1).tolist(),
                    "per_damage_sd_cm_mean": float(seeds.std(0).mean()),
                    "per_damage_sd_cm_max": float(seeds.std(0).max())}
    lines += ["", f"Seeds 0, 1, 2 of the Phase 6 filter: mean {', '.join(f'{m:.2f}' for m in seeds.mean(1))} cm, "
              f"median {', '.join(f'{m:.2f}' for m in np.median(seeds, 1))} cm; standard deviation per damage "
              f"{seeds.std(0).mean():.2f} cm on average, at most {seeds.std(0).max():.2f} cm."]

    post = nested_posterior()
    out["posterior_nested"] = post
    lines += ["", f"Phase 7 posterior with the setting chosen per fold: 90 % region contains {post['coverage_90']} of 28, "
              f"50 % region {post['coverage_50']} of 28; mean equivalent radius of the 90 % region "
              f"{post['equiv_radius_90_cm']:.2f} cm."]
    (RES / "evaluation.json").write_text(json.dumps(out, indent=1))
    (RES / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
