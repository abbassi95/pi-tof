"""Figure of Phase 7: results/phase7_uncertainty.png (after uncertainty.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from rapidw.geometry import OGW_DAMAGES, OGW_TRANSDUCERS  # noqa: E402

HERE = Path(__file__).parent
RES = HERE / "results"
P6 = HERE.parent / "phase6" / "results"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2})
EXAMPLES = (9, 0, 3)  # D10 (median error), D1, D4 (largest error)


def binom_band(n, p, lo=0.05, hi=0.95):
    k = np.arange(n + 1)
    pmf = np.array([math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in k])
    c = np.cumsum(pmf)
    return k[np.searchsorted(c, lo)] / n, k[np.searchsorted(c, hi)] / n


def hpd_threshold(p, level):
    s = np.sort(p.ravel())[::-1]
    return s[np.searchsorted(np.cumsum(s), level)]


def main():
    s = json.loads((RES / "uncertainty_summary.json").read_text())
    lp = np.load(RES / "posterior_maps.npz")["log_post"]
    rows = json.loads((P6 / "pf_fusion_a0.2_fixed.json").read_text())["rows"]
    est = np.array([r["est_cm"] for r in rows])
    truth = OGW_DAMAGES.astype(float)
    err = np.linalg.norm(est - truth, axis=1)

    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.42, wspace=0.28)

    # a: reliability
    ax = fig.add_subplot(gs[0, 0])
    lv = np.array([float(k) for k in s["posterior"]["coverage_by_level"]])
    band = np.array([binom_band(28, p) for p in lv])
    ax.fill_between(lv, band[:, 0], band[:, 1], color=GRID, lw=0, label="Range expected by chance (n = 28)")
    ax.plot([0, 1], [0, 1], color=INK2, lw=1)
    for name, cov, c, m in (("Tempered posterior of the fused map", s["posterior"]["coverage_by_level"], BLUE, "o"),
                            ("Raw particle cloud", s["particle_cloud"]["coverage_by_level"], ORANGE, "s"),
                            ("Same radius for every damage", s["radius"]["constant"]["coverage_by_level"], AQUA,
                             "^")):
        ax.plot(lv, list(cov.values()), "-", color=c, lw=2, marker=m, ms=5, mec="white", mew=1, label=name)
    ax.set_xlim(0.05, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Stated probability of the region")
    ax.set_ylabel("Share of damages inside the region")
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set_title("a  Calibration (leave one damage out)", loc="left", fontsize=10, color=INK)

    # b: size of the 90 % region against the error
    ax = fig.add_subplot(gs[0, 1])
    a90 = np.array(s["posterior"]["area_90_cm2"])
    r_eq = np.sqrt(a90 / math.pi)
    inside = np.array(s["posterior"]["truth_level"]) <= 0.9
    ax.scatter(r_eq[inside], err[inside], s=36, color=BLUE, edgecolor="white", lw=1, label="Damage inside 90 % region")
    ax.scatter(r_eq[~inside], err[~inside], s=40, color=ORANGE, marker="D", edgecolor="white", lw=1,
               label="Damage outside")
    for k in np.where(~inside)[0]:
        ax.annotate(f"D{k + 1}", (r_eq[k], err[k]), xytext=(5, 2), textcoords="offset points", fontsize=8,
                    color=INK)
    ax.set_xlabel("Size of the 90 % region, as radius of a circle of equal area (cm)")
    ax.set_ylabel("Error of the filter estimate (cm)")
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 14.5)
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right", bbox_to_anchor=(1.0, 0.70))
    ax.set_title("b  Region size does not rank the errors", loc="left", fontsize=10, color=INK)

    # c: region sizes
    ax = fig.add_subplot(gs[0, 2])
    names = ["Same radius\nfor every damage", "Raw particle\ncloud", "Tempered\nposterior"]
    cloud_cov = s["particle_cloud"]["coverage_by_level"]["0.9"]
    sizes = [s["radius"]["constant"]["mean_radius_90_cm"], None, s["posterior"]["equiv_radius_90_cm_mean"]]
    parts = np.load(P6 / "pf_fusion_a0.2_fixed_particles.npz")
    sizes[1] = float(np.mean([np.quantile(np.linalg.norm(parts[f"D{k + 1}"] * 100 - np.median(parts[f"D{k + 1}"] * 100, 0),
                                                          axis=1), 0.9) for k in range(28)]))
    covs = [s["radius"]["constant"]["coverage_90"], cloud_cov, s["posterior"]["coverage_90"]]
    ax.bar(names, sizes, color=[AQUA, ORANGE, BLUE], width=0.55)
    for i, (v, c) in enumerate(zip(sizes, covs)):
        ax.text(i, v + 0.25, f"{v:.1f} cm\n{round(c * 28)} of 28 inside", ha="center", va="bottom", fontsize=8,
                color=INK)
    ax.set_ylim(0, 14)
    ax.set_ylabel("Mean radius of the 90 % region (cm)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("c  Size and coverage of the 90 % regions", loc="left", fontsize=10, color=INK)

    # d-f: example posteriors
    tr = np.array(OGW_TRANSDUCERS, float)
    for i, k in enumerate(EXAMPLES):
        ax = fig.add_subplot(gs[1, i])
        p = np.exp(lp[k])
        ax.imshow(p.T, origin="lower", extent=(-0.5, 49.5, -0.5, 49.5), cmap=SEQ, interpolation="nearest")
        ax.contour(np.arange(50), np.arange(50), p.T, levels=[hpd_threshold(p, 0.9)], colors=[INK], linewidths=1.2)
        ax.contour(np.arange(50), np.arange(50), p.T, levels=[hpd_threshold(p, 0.5)], colors=[INK],
                   linewidths=1.0, linestyles="--")
        ax.scatter(tr[:, 0], tr[:, 1], s=22, color=INK2, marker="s")
        ax.scatter(*truth[k], s=90, facecolor="none", edgecolor=ORANGE, lw=2.2, label="True position", zorder=5)
        ax.scatter(*est[k], s=60, marker="x", color=INK, lw=2, label="Filter estimate", zorder=6)
        ax.set_xlim(-1, 51)
        ax.set_ylim(-1, 51)
        ax.set_aspect("equal")
        ax.set_xlabel("x (cm)")
        ax.set_ylabel("y (cm)")
        lvk = s["posterior"]["truth_level"][k]
        ax.set_title(f"{'def'[i]}  D{k + 1}: error {err[k]:.1f} cm, truth at level {lvk:.2f}", loc="left",
                     fontsize=10, color=INK)
        if i == 0:
            ax.plot([], [], color=INK, lw=1.2, label="90 % region")
            ax.plot([], [], color=INK, lw=1.0, ls="--", label="50 % region")
            ax.legend(frameon=True, framealpha=0.9, fontsize=7.5, loc="upper right")

    fig.suptitle("Phase 7: uncertainty of the fused localisation at 40 kHz, 28 damages", fontsize=12, color=INK,
                 x=0.01, ha="left", y=0.99)
    fig.savefig(RES / "phase7_uncertainty.png", dpi=200, bbox_inches="tight")
    print("saved", RES / "phase7_uncertainty.png")


if __name__ == "__main__":
    main()
