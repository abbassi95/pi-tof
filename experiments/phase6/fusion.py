"""Phase 6: fusion of the RAPID-W map with the time-of-flight score.

Both methods give a score for every point of a 1 cm grid:
  R(x): RAPID-W map (Pearson SDC, beta = 1.009, c = 1, as in the RAPID-W package),
  S(x): time-of-flight score of Phase 5 (energy of the echo signal above the healthy mean at the predicted
        arrival times, direct scatter plus edge reflections), the score the particle filter uses.
Each map is standardised per damage (mean 0, SD 1 over the plate) and combined as
  F = (1 - a) S + a R.
Variants:
  sum:     F as above, a from 0 (TOF only) to 1 (RAPID-W only);
  xy:      x from RAPID-W and y from TOF (the split suggested at the start of the project), or the reverse.
The settings (TOF time width, edge weight, a) are chosen by leaving one damage out: for each damage the
setting with the lowest mean error on the other 27 is applied to it. Results go to results/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "phase5"))
import particle_filter as pf  # noqa: E402
from common import load_z, p3, p4, true_cm  # noqa: E402
from rapidw.core import DEFAULT_BETA, elliptical_distributions, rapid_w  # noqa: E402
from rapidw.data import load_ogw, resolve_data_dir  # noqa: E402
from rapidw.geometry import Grid  # noqa: E402
from rapidw.sdc import pearson_sdc  # noqa: E402

RES = HERE / "results"
SIGMAS_US = (10.0, 25.0)
W_EDGES = (0.0, 0.25, 0.5)
ALPHAS = tuple(np.round(np.linspace(0, 1, 11), 2))


def standardise(m):
    m = m.reshape(m.shape[0], -1)
    return ((m - m.mean(1, keepdims=True)) / m.std(1, keepdims=True)).reshape(m.shape[0], 50, 50)


def argmax_cm(maps, grid):
    flat = maps.reshape(maps.shape[0], -1).argmax(1)
    i, j = np.unravel_index(flat, (50, 50))
    return np.stack([grid.x_coords[i], grid.y_coords[j]], 1)


def rapidw_maps(data, rule):
    dist = elliptical_distributions(beta=DEFAULT_BETA)
    if rule == "fixed":
        sdc = pearson_sdc(data.healthy[0], data.damaged)
    else:
        bd = [p3.choose_baseline(data.damaged[k], data.healthy, "obs") for k in range(28)]
        sdc = np.stack([pearson_sdc(data.healthy[b], data.damaged[k]) for k, b in enumerate(bd)])
    return rapid_w(sdc, dist)


def tof_maps(grid, sigma_us, w_edge):
    z, _, t_min = load_z()
    zh = np.load(HERE.parent / "phase5" / "results" / "healthy_z_obs.npz")["zh"].astype(float)
    _, models, _, _ = p4.load_models()
    t0, v = models["M0"]
    x, y = grid.mesh()
    P = np.clip(np.stack([x.ravel(), y.ravel()], 1) / 100.0, 0.005, 0.495)
    th = np.zeros((len(P), 5))
    out = np.zeros((28, 50, 50))
    for k in range(28):
        lz = pf.stage_trace(z[k], sigma_us, zh, "mean")
        out[k] = pf.score(P, th, lz, t_min, t0, float(np.mean(v)), w_edge).reshape(50, 50)
    return out


def loo(err_table):
    """err_table (n_settings, 28). For each damage, the setting best on the other 27. Returns errors, picks."""
    picks, errs = [], []
    for k in range(err_table.shape[1]):
        other = np.delete(err_table, k, axis=1).mean(1)
        s = int(np.argmin(other))
        picks.append(s)
        errs.append(err_table[s, k])
    return np.array(errs), picks


def boot_diff(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = (a[idx] - b[idx]).mean(1)
    return [float(np.percentile(d, 5)), float(np.percentile(d, 95))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args(argv)
    RES.mkdir(exist_ok=True)
    grid = Grid()
    truth = true_cm()
    data = load_ogw(40, resolve_data_dir(args.data_dir))

    def err(maps):
        return np.linalg.norm(argmax_cm(maps, grid) - truth, axis=1)

    R = {rule: rapidw_maps(data, rule) for rule in ("fixed", "obs")}
    summary = {"rapidw": {rule: {"mean_cm": float(err(m).mean()), "median_cm": float(np.median(err(m)))}
                          for rule, m in R.items()}}
    print("RAPID-W alone:", summary["rapidw"], flush=True)
    S = {(s, w): tof_maps(grid, s, w) for s in SIGMAS_US for w in W_EDGES}

    settings, table = [], []
    for rule, Rm in R.items():
        Rn = standardise(Rm)
        for (s, w), Sm in S.items():
            Sn = standardise(Sm)
            for a in ALPHAS:
                settings.append({"variant": "sum", "rapidw_baseline": rule, "sigma_us": s, "w_edge": w, "a": a})
                table.append(err((1 - a) * Sn + a * Rn))
            px_r, px_s = argmax_cm(Rm, grid), argmax_cm(Sm, grid)
            for name, pred in (("x RAPID-W, y TOF", np.c_[px_r[:, 0], px_s[:, 1]]),
                               ("x TOF, y RAPID-W", np.c_[px_s[:, 0], px_r[:, 1]])):
                settings.append({"variant": name, "rapidw_baseline": rule, "sigma_us": s, "w_edge": w})
                table.append(np.linalg.norm(pred - truth, axis=1))
    table = np.array(table)

    def block(mask_fn):
        idx = [i for i, st in enumerate(settings) if mask_fn(st)]
        e, picks = loo(table[idx])
        return e, [settings[idx[p]] for p in picks]

    rows = {}
    for name, fn in (
        ("TOF only (a = 0)", lambda st: st["variant"] == "sum" and st["a"] == 0 and st["rapidw_baseline"] == "fixed"),
        ("RAPID-W only (a = 1)", lambda st: st["variant"] == "sum" and st["a"] == 1),
        ("Fusion, weighted sum", lambda st: st["variant"] == "sum"),
        ("x RAPID-W, y TOF", lambda st: st["variant"] == "x RAPID-W, y TOF"),
        ("x TOF, y RAPID-W", lambda st: st["variant"] == "x TOF, y RAPID-W"),
    ):
        e, picks = block(fn)
        rows[name] = {"loo_errors_cm": e.round(2).tolist(), "mean_cm": float(e.mean()),
                      "median_cm": float(np.median(e)), "within_3cm": int((e <= 3).sum()), "picks": picks}
        print(f"{name:24s} LOO mean {e.mean():5.2f} median {np.median(e):5.2f} within 3 cm {(e <= 3).sum():2d}",
              flush=True)
    base = np.array(rows["TOF only (a = 0)"]["loo_errors_cm"])
    for name in rows:
        rows[name]["diff_vs_tof_ci90"] = boot_diff(np.array(rows[name]["loo_errors_cm"]), base)
    summary["loo"] = rows
    # mean error of every weighted-sum setting, for the figure (no selection)
    summary["alpha_curves"] = [
        {"rapidw_baseline": st["rapidw_baseline"], "sigma_us": st["sigma_us"], "w_edge": st["w_edge"], "a": st["a"],
         "mean_cm": float(table[i].mean()), "median_cm": float(np.median(table[i]))}
        for i, st in enumerate(settings) if st["variant"] == "sum"]
    (RES / "fusion_summary.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(RES / "fusion_maps.npz", R_fixed=R["fixed"], R_obs=R["obs"],
                        **{f"S_s{int(s)}_w{w}": m for (s, w), m in S.items()})


if __name__ == "__main__":
    main()
