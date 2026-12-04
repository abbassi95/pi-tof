"""Phase 4: probabilistic TOF maps from the echo SNR z(t) of Phase 3 (A0, 40 kHz).

For every grid point x and path p the expected echo time tau_p(x) = t0 + |A x| / v(phi_Ax) + |x S| / v(phi_xS)
comes from a velocity model (B1 refit of Phase 3: M0, M2, and M3 smoothed). The map is

    S(x) = sum_p  log(1 + z~_p(tau_p(x))),

where z~ is z(t) smoothed with a Gaussian of width sigma_t, the residual SD of the velocity model on
the direct waves, so that the timing uncertainty of each model enters the map. The null-normalised map
is T(x) = (S(x) - mean_0(x)) / sd_0(x), where mean_0 and sd_0 come from the same map computed on the
60 healthy baselines (each one tested against the others). The position estimate is the maximum.

References computed on the same data: the thesis method (single TOF pick per path, binary ellipse band
of 2 cm, constant v) with the corrected time base, and the plain delay-and-sum of Phase 3 (no kernel,
no normalisation).

Usage:
    python experiments/phase4/phase4_tof_map.py --data-dir D:/path/to/arrays
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from rapidw.data import load_ogw, resolve_data_dir
from rapidw.geometry import OGW_DAMAGES

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "phase3"))
import phase3_echo as p3  # noqa: E402

P3RES = HERE.parent / "phase3" / "results"
N_HARM = 4  # Fourier harmonics (cos/sin 2 n phi) kept when smoothing v(phi)
GRID_N = 50  # 1 cm cells on the 50 x 50 cm plate
SCORES = {"log1p": np.log1p, "z": lambda z: z, "relu": lambda z: np.maximum(z - 1, 0),
          "relu2": lambda z: np.maximum(z - 1, 0) ** 2}
NORMS = ("none", "mean", "zscore")
MAIN = ("kernel", "log1p", "mean")  # map passed to Phase 5 (see PHASE4.md for how it was chosen)


def smooth_curve(grid, v, n_harm=N_HARM):
    F = np.column_stack([np.ones_like(grid)] + [f(2 * n * grid) for n in range(1, n_harm + 1) for f in (np.cos, np.sin)])
    return F @ np.linalg.lstsq(F, v, rcond=None)[0]


def load_models():
    z = np.load(P3RES / "velocity_models_refit.npz")
    s = json.loads((P3RES / "summary_refit.json").read_text())["B1"]
    grid = z["grid"]
    models, sig = {}, {}
    for m in ("M0", "M2", "M3"):
        v = z[f"B1_v_{m}"]
        if m == "M3":
            v = smooth_curve(grid, v)
        models[m] = (float(z[f"B1_t0_{m}"]), v)
        sig[m] = s["sigma_us"][m] * 1e-6
    return grid, models, sig, z


def direct_wave_check(grid, models):
    """Median |residual| (us) of the B1 direct-wave arrival times for each model (in-sample)."""
    import velocity_refit as vr  # noqa: E402

    sets, _ = vr.datasets()
    t, d, phi, _ = sets["B1"]
    out = {}
    for m, (t0, v) in models.items():
        pred = t0 + d / p3.speed(grid, v, phi)
        out[m] = float(np.median(np.abs(t - pred)) * 1e6)
    return out


def smooth_time(z, sigma_t):
    """Gaussian smoothing of z along time (axis -2), sigma in seconds."""
    s = sigma_t * p3.FS
    half = int(np.ceil(4 * s))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / s) ** 2)
    k /= k.sum()
    n = z.shape[-2]
    pad = np.pad(z, [(0, 0)] * (z.ndim - 2) + [(half, half), (0, 0)], mode="edge")
    out = np.zeros_like(z)
    for i, w in enumerate(k):
        out += w * pad[..., i:i + n, :]
    return out


def score_maps(lz, te, valid):
    """S(x) for a stack of log(1 + z) traces lz (B, n, 36); te (G, G, 36) expected times."""
    n = lz.shape[1]
    f = np.clip((te - p3.T_OFF) * p3.FS, 0, n - 1.001)
    i = np.floor(f).astype(int)
    w = f - i
    p = np.arange(36)
    out = np.zeros((lz.shape[0],) + te.shape[:2])
    for b in range(lz.shape[0]):
        val = (1 - w) * lz[b][i, p] + w * lz[b][i + 1, p]
        out[b] = np.sum(val * valid, axis=-1)
    return out


def argmax_cm(S, pts):
    ix, iy = np.unravel_index(np.argmax(S), S.shape)
    return pts[ix, iy] * 100


def healthy_z_loo(env_h):
    """z of each healthy baseline with the noise floor from the other 59 (leave one out)."""
    nb = env_h.shape[0]
    zh = np.zeros_like(env_h)
    for b in range(nb):
        noise = np.percentile(np.delete(env_h, b, axis=0), 95, axis=0)
        zh[b] = env_h[b] / np.maximum(noise, 0.05 * noise.max(axis=0, keepdims=True))
    return zh


def thesis_reference(data, bd, v=1220.57, psi_cm=2.0):
    """Thesis TOF method with the corrected time base, on the OBS residuals. Returns (28, 2) cm."""
    sys.path.insert(0, str(HERE.parent / "phase0"))
    import phase0_diagnosis as p0  # noqa: E402

    pred = np.zeros((28, 2))
    for k in range(28):
        res = data.damaged[k] - data.healthy[bd[k]]
        tof = p0.thesis_tof(res, 40e3, "physical")
        pred[k] = p0.localize_centroid(p0.tof_map(tof, v, psi_cm))
    return pred


def bootstrap_ci(x, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(axis=1)
    return [float(np.percentile(m, 5)), float(np.percentile(m, 95))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = load_ogw(40, resolve_data_dir(args.data_dir))
    grid, models, sig, raw = load_models()
    summary = {"sigma_t_us": {m: s * 1e6 for m, s in sig.items()},
               "M3_smoothing_change_m_s": {"max": float(np.abs(models["M3"][1] - raw["B1_v_M3"]).max()),
                                           "rms": float(np.sqrt(np.mean((models["M3"][1] - raw["B1_v_M3"]) ** 2)))}}
    print("smoothing of M3:", summary["M3_smoothing_change_m_s"], flush=True)
    summary["direct_wave_median_abs_us"] = direct_wave_check(grid, models)
    print("direct waves, median |res| (us):", summary["direct_wave_median_abs_us"], flush=True)

    env_d, env_h, bd, _ = p3.residual_envs(data, "obs")
    noise = np.percentile(env_h, 95, axis=0)
    zd = env_d / np.maximum(noise, 0.05 * noise.max(axis=0, keepdims=True))[None]
    zh = healthy_z_loo(env_h)
    zf = np.load(P3RES / "echo_snr_obs.npz")
    t_min = zf["t_min"]
    assert np.allclose(zd, zf["z"], atol=1e-3 * zd.max()), "z differs from Phase 3"

    pts = p3.grid_points(GRID_N)
    true = OGW_DAMAGES
    thesis = thesis_reference(data, bd)
    e_thesis = np.linalg.norm(thesis - true, axis=1)
    summary["thesis_corrected"] = {"mean_cm": float(e_thesis.mean()), "median_cm": float(np.median(e_thesis)),
                                   "per_damage_cm": e_thesis.round(2).tolist(), "pred_cm": thesis.tolist()}
    print(f"thesis method, corrected time base: mean {e_thesis.mean():.2f} cm, median {np.median(e_thesis):.2f}",
          flush=True)

    # all variants: velocity model x time kernel x score function x normalisation
    errs, preds, maps, null = {}, {}, {}, {}
    for m, model in models.items():
        te = p3.echo_times(pts, grid, model)
        valid = te >= t_min[None, None, :]
        for ker in (False, True):
            a = smooth_time(zd, sig[m]) if ker else zd
            b = smooth_time(zh, sig[m]) if ker else zh
            for gname, g in SCORES.items():
                Sd = score_maps(g(a), te, valid)
                Sh = score_maps(g(b), te, valid)
                mu, sd = Sh.mean(axis=0), Sh.std(axis=0)
                for norm in NORMS:
                    S = Sd if norm == "none" else (Sd - mu if norm == "mean" else (Sd - mu) / sd)
                    key = (m, "kernel" if ker else "no kernel", gname, norm)
                    preds[key] = np.array([argmax_cm(x, pts) for x in S])
                    errs[key] = np.linalg.norm(preds[key] - true, axis=1)
                    if key == (m,) + MAIN:
                        maps[m] = S.astype(np.float32)
                        Th = Sh - mu
                        null[m] = {"healthy_max_p95": float(np.percentile(Th.max(axis=(1, 2)), 95)),
                                   "damaged_max_min": float(S.max(axis=(1, 2)).min()),
                                   "damaged_max_median": float(np.median(S.max(axis=(1, 2)))),
                                   "share_damaged_above_healthy_p95": float(np.mean(
                                       S.max(axis=(1, 2)) > np.percentile(Th.max(axis=(1, 2)), 95)))}
            print(f"{m} {'kernel' if ker else 'no kernel'}: " + " | ".join(
                f"{gname}/{norm} {errs[(m, 'kernel' if ker else 'no kernel', gname, norm)].mean():.2f}"
                for gname in SCORES for norm in NORMS), flush=True)
    keys = list(errs)
    E = np.array([errs[k] for k in keys])  # (variants, 28)
    summary["variants"] = [{"model": k[0], "kernel": k[1], "score": k[2], "norm": k[3],
                            "mean_cm": float(errs[k].mean()), "median_cm": float(np.median(errs[k]))} for k in keys]
    # choice of the variant by leave one damage out: pick the best variant on 27 damages, test on the 28th
    loo = np.zeros(28)
    chosen = []
    for k in range(28):
        others = np.delete(np.arange(28), k)
        j = int(np.argmin(E[:, others].mean(axis=1)))
        chosen.append(" / ".join(keys[j]))
        loo[k] = E[j, k]
    summary["loo_selected"] = {"mean_cm": float(loo.mean()), "median_cm": float(np.median(loo)),
                               "per_damage_cm": loo.round(2).tolist(), "chosen": chosen,
                               "diff_vs_thesis_ci90": bootstrap_ci(loo - e_thesis)}
    print(f"variant chosen by leave one damage out: mean {loo.mean():.2f} cm, median {np.median(loo):.2f}; "
          f"most often {max(set(chosen), key=chosen.count)}", flush=True)
    summary["main"] = {}
    for m in models:
        e = errs[(m,) + MAIN]
        pr = preds[(m,) + MAIN]
        summary["main"][m] = {"mean_cm": float(e.mean()), "median_cm": float(np.median(e)),
                              "mean_dx_cm": float(np.abs(pr[:, 0] - true[:, 0]).mean()),
                              "mean_dy_cm": float(np.abs(pr[:, 1] - true[:, 1]).mean()),
                              "per_damage_cm": e.round(2).tolist(), "pred_cm": pr.round(2).tolist(),
                              "diff_vs_thesis_ci90": bootstrap_ci(e - e_thesis),
                              "diff_vs_plain_das_ci90": bootstrap_ci(e - errs[(m, "no kernel", "log1p", "none")]),
                              "null": null[m]}
        if m != "M0":
            summary["main"][m]["diff_vs_M0_ci90"] = bootstrap_ci(e - errs[("M0",) + MAIN])
        print(f"main map {m}: mean {e.mean():.2f} cm (dx {summary['main'][m]['mean_dx_cm']:.2f}, "
              f"dy {summary['main'][m]['mean_dy_cm']:.2f}), vs thesis {summary['main'][m]['diff_vs_thesis_ci90']}, "
              f"null {null[m]}", flush=True)

    np.savez_compressed(out / "tof_maps.npz", grid_cm=pts * 100, **{f"T_{m}": v for m, v in maps.items()},
                        baselines=np.array(bd))
    np.savez(out / "velocity_models_phase4.npz", grid=grid, **{f"v_{m}": v[1] for m, v in models.items()},
             **{f"t0_{m}": v[0] for m, v in models.items()}, **{f"sigma_{m}": s for m, s in sig.items()})
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("done")


if __name__ == "__main__":
    main()
