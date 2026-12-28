"""Everything the figures show: stored results, measured signals, score maps and filter states.

Nothing here changes a result. The maps are evaluated with the functions of the experiments, only on a
finer grid for display, and the states of the particle filter come from the filter itself (same seed).
"""

from __future__ import annotations

import json
import sys
from functools import cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
CACHE = Path(__file__).parent / ".cache"
for _p in ("phase1", "phase2", "phase3", "phase4", "phase5", "phase6", "phase7"):
    if str(EXP / _p) not in sys.path:
        sys.path.append(str(EXP / _p))

FINAL = "Fused particle filter, setting chosen per fold"  # key in evaluation.json
FIXED = "Fused particle filter, Phase 6 (a = 0.2)"
N_DAMAGES = 28
D20 = 19  # the one damage whose held-out setting differs from the others
EXAMPLE = 14  # D15: its error is close to the median and it lies away from the plate edges
WORST = 3  # D4, the largest error


class MissingResults(FileNotFoundError):
    """A result file or measurement array that is not in the repository is needed."""


def load_json(relative: str) -> dict:
    return json.loads((EXP / relative).read_text(encoding="utf-8"))


def load_npz(relative: str):
    path = EXP / relative
    if not path.is_file():
        raise MissingResults(f"{path} is missing. It is written by the experiments, see docs/reproducibility.md.")
    return np.load(path)


@cache
def evaluation() -> dict:
    return load_json("phase8/results/evaluation.json")


def errors(method: str = FINAL) -> np.ndarray:
    return np.array(evaluation()["methods"][method]["errors_cm"])


@cache
def truth() -> np.ndarray:
    from rapidw.geometry import OGW_DAMAGES

    return OGW_DAMAGES.astype(float)


@cache
def estimates() -> np.ndarray:
    """Held-out estimates of the fused filter (28, 2) in cm: a = 0.2, and a = 0.4 for D20."""
    est = np.array([r["est_cm"] for r in load_json("phase8/results/abl_full.json")["rows"]])
    est[D20] = load_json("phase8/results/abl_nested_d20.json")["rows"][0]["est_cm"]
    return est


def fold_share(k: int) -> float:
    """RAPID-W share chosen without damage k."""
    return float(load_json("phase6/results/fusion_summary.json")["loo"]["Fusion, weighted sum"]["picks"][k]["a"])


@cache
def alpha_curve() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Share, mean and median error of the fused map for the selected time width, edge weight and baseline."""
    c = [r for r in load_json("phase6/results/fusion_summary.json")["alpha_curves"]
         if r["rapidw_baseline"] == "obs" and r["sigma_us"] == 25 and r["w_edge"] == 0]
    return tuple(np.array([r[key] for r in c]) for key in ("a", "mean_cm", "median_cm"))


@cache
def context() -> dict:
    load_npz("phase5/results/healthy_z_obs.npz")
    load_npz("phase6/results/fusion_maps.npz")
    import pf_fusion
    from common import load_z

    ctx = pf_fusion.context()
    ctx["t"] = load_z()[1]
    return ctx


def display_points(n: int) -> np.ndarray:
    """Cell centres of an n x n grid over the plate, (n * n, 2) in m."""
    c = (np.arange(n) + 0.5) / n * 0.5
    X, Y = np.meshgrid(c, c, indexing="ij")
    return np.stack([X.ravel(), Y.ravel()], 1)


@cache
def _arrivals(n: int) -> np.ndarray:
    import particle_filter as pf

    ctx = context()
    P = display_points(n)
    return pf.arrival_times(P, np.zeros((len(P), 5)), ctx["t0"], ctx["v0"])[..., 0]


def trace(k: int, sigma_us: float) -> np.ndarray:
    """Echo signal log(1 + z) above the healthy mean, smoothed with sigma: (636, 36)."""
    import particle_filter as pf

    ctx = context()
    return pf.stage_trace(ctx["z"][k], sigma_us, ctx["zh"], "mean")


def path_maps(k: int, sigma_us: float = 25.0, n: int = 100) -> np.ndarray:
    """Contribution of every path to the TOF score: (36, n, n)."""
    import particle_filter as pf

    tau, lz = _arrivals(n), trace(k, sigma_us)
    f = np.clip((tau - pf.T_OFF) * pf.FS, 0, lz.shape[0] - 1.001)
    i = np.floor(f).astype(int)
    w, p = f - i, np.arange(36)[None]
    val = ((1 - w) * lz[i, p] + w * lz[i + 1, p]) * (tau >= context()["t_min"][None])
    return val.T.reshape(36, n, n)


def echo_time(xy_cm, path: int | None = None) -> np.ndarray:
    """Predicted arrival time (s) of the wave scattered at a point, for all paths or one."""
    import particle_filter as pf

    ctx = context()
    tau = pf.arrival_times(np.atleast_2d(xy_cm) / 100, np.zeros((1, 5)), ctx["t0"], ctx["v0"])[0, :, 0]
    return tau if path is None else tau[path]


def _standard(k: int, sigma_us: float) -> tuple[float, float]:
    """Mean and SD of the TOF score on the 1 cm grid used for standardisation in Phase 6."""
    import particle_filter as pf

    ctx = context()
    s = pf.score(ctx["G"], np.zeros((len(ctx["G"]), 5)), trace(k, sigma_us), ctx["t_min"], ctx["t0"], ctx["v0"], 0.0)
    return float(s.mean()), float(s.std())


def tof_map(k: int, sigma_us: float = 25.0, n: int = 100) -> np.ndarray:
    """Standardised TOF score S."""
    mu, sd = _standard(k, sigma_us)
    return (path_maps(k, sigma_us, n).sum(0) - mu) / sd


def rapidw_map(k: int, n: int = 100) -> np.ndarray:
    """Standardised RAPID-W score R (closest healthy baseline), bilinear between the 1 cm grid points."""
    import pf_fusion

    R = context()["R"][k]
    return pf_fusion.bilinear((R - R.mean()) / R.std(), display_points(n)).reshape(n, n)


def fused_map(k: int, a: float = 0.2, sigma_us: float = 25.0, n: int = 100) -> np.ndarray:
    return (1 - a) * tof_map(k, sigma_us, n) + a * rapidw_map(k, n)


def peak(m: np.ndarray) -> np.ndarray:
    """Position (cm) of the maximum of a display map."""
    i, j = np.unravel_index(np.argmax(m), m.shape)
    return (np.array([i, j]) + 0.5) * 50 / m.shape[0]


def grid_peak(k: int, a: float = 0.2, sigma: int = 25) -> np.ndarray:
    """Maximum on the 1 cm grid of the experiments (cm), the estimate of the fused map in Phase 6."""
    import uncertainty as unc

    z = load_npz("phase6/results/fusion_maps.npz")
    F = (1 - a) * unc.standardise(z[f"S_s{sigma}_w0.0"][k:k + 1]) + a * unc.standardise(z["R_obs"][k:k + 1])
    return unc.argmax_cm(F[0])


@cache
def filter_states(k: int, a: float | None = None) -> dict:
    """States of the fused particle filter for damage k (positions in cm).

    ``before`` (5, n, 2) and ``weights`` (5, n): particles and normalised weights of each stage before
    resampling. ``steps`` (5, 5, n, 2): the particles after resampling and after each of the four moves.
    The weights are recomputed from the score and the inverse temperature that the filter reports.
    """
    import particle_filter as pf
    import pf_fusion

    a = fold_share(k) if a is None else a
    file = CACHE / f"filter_D{k + 1}_a{a:g}.npz"
    if file.is_file():
        with np.load(file) as z:
            return {key: z[key] for key in z.files}
    ctx = context()
    scorer = pf_fusion.fused_scorer(ctx, k, a=a)
    steps: list = [[] for _ in pf.SIGMAS_US]
    r = pf.run(ctx["z"][k], ctx["t_min"], ctx["t0"], ctx["v0"], seed=k, fix_velocity=True, scorer=scorer,
               on_step=lambda st, sig, X: steps[st].append(X))
    n = len(r["X"])
    # first draw of the generator inside the filter
    start = np.random.default_rng(k).uniform(0.01, pf.PLATE - 0.01, (n, 2))
    before = [start] + [s[-1] for s in steps[:-1]]
    weights = []
    for X, sig, h in zip(before, pf.SIGMAS_US, r["history"]):
        s = scorer(X, np.zeros((n, 5)), sig)
        w = np.exp(h["beta"] * (s - s.max()))
        weights.append(w / w.sum())
    out = {"before": np.array(before) * 100, "weights": np.array(weights), "steps": np.array(steps) * 100,
           "sigma_us": np.array(pf.SIGMAS_US), "beta": np.array([h["beta"] for h in r["history"]]),
           "estimate": r["median_cm"], "share": np.array(a)}
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(file, **{key: v.astype(np.float32) if v.ndim > 1 else v for key, v in out.items()})
    return out


def spread(X: np.ndarray) -> float:
    """Size of a cloud (cm): square root of the trace of its covariance, as in Phase 5."""
    return float(np.sqrt(np.trace(np.cov(X.T))))


@cache
def signals(k: int) -> dict:
    """Measured signals of damage k at 40 kHz and the steps of the echo processing, each (636, 36)."""
    import phase3_echo as p3
    from rapidw.data import load_ogw, resolve_data_dir

    try:
        data = load_ogw(40, resolve_data_dir(None))
    except FileNotFoundError as exc:
        raise MissingResults(str(exc)) from exc
    z = load_npz("phase3/results/echo_snr_obs.npz")
    b = int(z["baselines"][k])
    residual = data.damaged[k] - data.healthy[b]
    return {"t": z["t"], "healthy": data.healthy[b], "damaged": data.damaged[k], "residual": residual,
            "envelope": p3.matched_env(residual), "noise": z["noise"], "z": z["z"][k], "t_min": z["t_min"],
            "baseline": b}


@cache
def calibration(k: int) -> dict:
    """Fused maps with the setting of fold k and the temperature chosen on the other 27 damages.

    ``F`` (28, 50, 50), the candidate temperatures ``T``, the mean negative log likelihood ``nll`` of the
    true cells of the other damages, and the ``chosen`` temperature with the lowest value.
    """
    import uncertainty as unc

    z = load_npz("phase6/results/fusion_maps.npz")
    a = fold_share(k)
    sigma = 25 if a == 0.2 else 10
    F = (1 - a) * unc.standardise(z[f"S_s{sigma}_w0.0"]) + a * unc.standardise(z["R_obs"])
    cells = [unc.true_cell(j) for j in range(N_DAMAGES)]
    others = [j for j in range(N_DAMAGES) if j != k]
    nll = np.array([sum(-unc.log_post(F[j], T)[cells[j]] for j in others) for T in unc.TEMPS]) / len(others)
    return {"F": F, "T": np.array(unc.TEMPS), "nll": nll, "chosen": float(unc.TEMPS[int(np.argmin(nll))])}


def tempered(k: int, T: float) -> np.ndarray:
    """Probability per 1 cm cell, proportional to exp(F / T): (50, 50)."""
    import uncertainty as unc

    return np.exp(unc.log_post(calibration(k)["F"][k], T))


@cache
def posterior(k: int) -> np.ndarray:
    """Calibrated probability per 1 cm cell with the fusion setting and temperature of fold k: (50, 50)."""
    return tempered(k, calibration(k)["chosen"])


def region_threshold(p: np.ndarray, level: float) -> float:
    """Smallest cell probability inside the highest-density region of the given level."""
    s = np.sort(p.ravel())[::-1]
    return float(s[np.searchsorted(np.cumsum(s), level)])


def truth_level(k: int) -> float:
    """Smallest credible level whose region contains the true cell."""
    return float(evaluation()["posterior_nested"]["truth_level"][k])
