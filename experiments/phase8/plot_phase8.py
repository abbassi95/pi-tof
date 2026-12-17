"""Figure of Phase 8: results/phase8_evaluation.png (after evaluate.py)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES = Path(__file__).parent / "results"
BLUE, ORANGE, AQUA, VIOLET, YELLOW = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
FINAL = "Fused particle filter, setting chosen per fold"
SHORT = {
    "RAPID-W, fixed baseline": "RAPID-W, fixed baseline",
    "RAPID-W, closest baseline (OBS)": "RAPID-W, OBS baseline",
    "TOF method of the thesis, corrected time base": "TOF method of the thesis",
    "TOF map, Phase 4 (settings chosen per fold)": "TOF map (Phase 4)",
    "Particle filter, TOF score, Phase 5": "Particle filter, TOF only (Phase 5)",
    "Fused map, Phase 6 (setting chosen per fold)": "Fused map (Phase 6)",
    "Fused particle filter, Phase 6 (a = 0.2)": "Fused particle filter, a = 0.2",
    FINAL: "Fused particle filter, held out",
}


def forest(ax, names, means, cis, colors, xlabel, ref=None):
    y = np.arange(len(names))[::-1]
    for yi, m, ci, c in zip(y, means, cis, colors):
        ax.plot(ci, [yi, yi], color=c, lw=2.5, solid_capstyle="round")
        ax.plot(m, yi, "o", color=c, ms=7, mec="white", mew=1.5)
        ax.text(ci[1] + 0.25, yi, f"{m:.2f}", va="center", fontsize=8, color=INK)
    if ref is not None:
        ax.axvline(ref, color=INK2, lw=1, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.tick_params(axis="y", length=0)


def main():
    ev = json.loads((RES / "evaluation.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9], "wspace": 0.8})

    m = ev["methods"]
    names = list(m)
    cols = [BLUE if n == FINAL else (VIOLET if "Fused" in n else INK2) for n in names]
    forest(axes[0], [SHORT[n] for n in names], [m[n]["mean_cm"] for n in names], [m[n]["mean_ci90"] for n in names],
           cols, "Mean localisation error, 28 damages (cm), 90 % bootstrap interval")
    axes[0].set_xlim(0, 16)
    axes[0].set_title("a  All methods", loc="left", fontsize=10, color=INK)

    a = ev["ablations"]
    names = [n for n in a if "vs_full" in a[n]]
    d = [a[n]["vs_full"]["mean_diff_cm"] for n in names]
    ci = [a[n]["vs_full"]["diff_ci90"] for n in names]
    cols = [ORANGE if c[0] > 0 else (AQUA if c[1] < 0 else INK2) for c in ci]
    forest(axes[1], names, d, ci, cols, "Change of the mean error against the Phase 6 filter (cm)", ref=0)
    axes[1].set_title("b  Ablations (one change at a time)", loc="left", fontsize=10, color=INK)
    lo = min(c[0] for c in ci)
    axes[1].set_xlim(min(-1.5, lo - 0.5), max(c[1] for c in ci) + 2.0)

    ax = axes[2]
    show = (("RAPID-W, closest baseline (OBS)", ORANGE, "-"), ("TOF method of the thesis, corrected time base", INK2, "-"),
            ("Particle filter, TOF score, Phase 5", VIOLET, "-"), (FINAL, BLUE, "-"))
    for n, c, ls in show:
        e = np.sort(m[n]["errors_cm"])
        ax.step(np.r_[0, e], np.arange(len(e) + 1), where="post", color=c, lw=2, ls=ls, label=SHORT[n])
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 28.5)
    ax.set_xlabel("Error (cm)")
    ax.set_ylabel("Damages with an error up to this value")
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, -0.13))
    ax.set_title("c  Cumulative errors", loc="left", fontsize=10, color=INK)

    fig.suptitle("Phase 8: evaluation on the 28 damages of OGW dataset 1, 40 kHz", fontsize=12, color=INK, x=0.01,
                 ha="left")
    fig.savefig(RES / "phase8_evaluation.png", dpi=200, bbox_inches="tight")
    print("saved", RES / "phase8_evaluation.png")


if __name__ == "__main__":
    main()
