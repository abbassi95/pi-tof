"""Figures for Phase 6: RAPID-W, time of flight and their fusion."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "phase5"))
import plot_phase5 as p5plot  # noqa: E402
from common import true_cm  # noqa: E402

RES = HERE / "results"
BLUE, ORANGE, AQUA, INK, INK2, GRID = p5plot.BLUE, p5plot.ORANGE, p5plot.AQUA, p5plot.INK, p5plot.INK2, p5plot.GRID
YELLOW = p5plot.YELLOW


def std(m):
    return (m - m.mean()) / m.std()


def fig_maps(ks=(9, 3)):
    mz = np.load(RES / "fusion_maps.npz")
    parts = np.load(RES / "pf_fusion_a0.2_fixed_particles.npz")
    truth = true_cm()
    fig, axs = plt.subplots(len(ks), 4, figsize=(11, 2.9 * len(ks) + 0.6))
    for row, k in enumerate(ks):
        R, S = std(mz["R_obs"][k]), std(mz["S_s25_w0.0"][k])
        F = 0.8 * S + 0.2 * R
        for col, (name, M) in enumerate((("RAPID-W: which paths changed", R),
                                         ("Time of flight: when the change arrives", S),
                                         ("Fusion: 0.8 x timing + 0.2 x RAPID-W", F))):
            ax = axs[row, col]
            ax.imshow(M.T, origin="lower", extent=(-0.5, 49.5, -0.5, 49.5), cmap="Blues")
            p5plot.plate(ax)
            i, j = np.unravel_index(np.argmax(M), M.shape)
            ax.plot(i, j, "x", ms=9, mew=2, color=INK)
            ax.plot(*truth[k], "+", ms=12, mew=2.2, color=ORANGE)
            err = np.hypot(i - truth[k][0], j - truth[k][1])
            ax.set_title(f"{name}\nerror {err:.1f} cm" if row == 0 else f"error {err:.1f} cm", fontsize=9, color=INK)
        ax = axs[row, 3]
        p5plot.plate(ax)
        X = parts[f"D{k + 1}"] * 100
        ax.plot(X[:, 0], X[:, 1], ".", ms=1.5, color=BLUE, alpha=0.3)
        est = np.median(X, 0)
        ax.plot(*est, "x", ms=9, mew=2, color=INK)
        ax.plot(*truth[k], "+", ms=12, mew=2.2, color=ORANGE)
        err = np.linalg.norm(est - truth[k])
        ax.set_title(("Particle filter on the fusion\n" if row == 0 else "") + f"error {err:.1f} cm",
                     fontsize=9, color=INK)
        axs[row, 0].set_ylabel(f"D{k + 1}\ny (cm)")
    fig.suptitle("Dark = high score. Orange + true damage, black x estimate", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(RES / "phase6_fusion_maps.png", dpi=160)
    plt.close(fig)


def fig_results():
    s4 = json.loads((HERE.parent / "phase4" / "results" / "summary.json").read_text())
    fs = json.loads((RES / "fusion_summary.json").read_text())
    p5 = json.loads((HERE.parent / "phase5" / "results" / "pf_mean_w0.25_fixed.json").read_text())
    pf6 = json.loads((RES / "pf_fusion_a0.2_fixed.json").read_text())
    rw = np.array(fs["loo"]["RAPID-W only (a = 1)"]["loo_errors_cm"])
    methods = [("RAPID-W (closest healthy baseline)", rw),
               ("Thesis TOF method", np.array(s4["thesis_corrected"]["per_damage_cm"])),
               ("Particle filter, timing only (Phase 5)", np.array([r["err_median_est"] for r in p5["rows"]])),
               ("Particle filter, fusion", np.array([r["err_cm"] for r in pf6["rows"]]))]
    fig = plt.figure(figsize=(12, 4.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.55)
    ax = fig.add_subplot(gs[0, 0])
    cols = (INK2, YELLOW, AQUA, BLUE)
    for i, ((name, e), c) in enumerate(zip(methods, cols)):
        y = np.full(len(e), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(e))
        ax.plot(np.minimum(e, 30), y, "o", ms=5, color=c, mec="white", mew=0.6)
        ax.plot([e.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=2)
        ax.plot([np.median(e)] * 2, [i - 0.3, i + 0.3], color=INK, lw=1, ls="--")
        ax.text(30.5, i, f"mean {e.mean():.1f}\nmedian {np.median(e):.1f}\n{(e <= 3).sum()}/28 within 3 cm",
                va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([m[0] for m in methods], fontsize=8.5)
    ax.set_xlim(0, 30)
    ax.set_xlabel("localisation error (cm), values above 30 shown at 30")
    ax.set_title("Error per damage (solid line mean, dashed line median)", fontsize=9.5, color=INK)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax = fig.add_subplot(gs[0, 1])
    curve = [c for c in fs["alpha_curves"] if c["rapidw_baseline"] == "obs" and c["sigma_us"] == 25
             and c["w_edge"] == 0.0]
    a = [c["a"] for c in curve]
    ax.plot(a, [c["mean_cm"] for c in curve], "o-", color=BLUE, lw=2, ms=5, label="mean")
    ax.plot(a, [c["median_cm"] for c in curve], "o--", color=ORANGE, lw=2, ms=5, label="median")
    ax.axvline(0.2, color=INK2, lw=0.8, ls=":")
    ax.text(0.22, ax.get_ylim()[1] * 0.95, "chosen by leaving\none damage out", fontsize=8, color=INK2, va="top")
    ax.set_xlabel("share of RAPID-W (0 = timing only, 1 = RAPID-W only)")
    ax.set_ylabel("error (cm)")
    ax.set_title("Grid map error against the RAPID-W share\n(no edge reflections, 25 us time width)", fontsize=9.5, color=INK)
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.19, right=0.98, top=0.87, bottom=0.13)
    fig.savefig(RES / "phase6_results.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    fig_maps()
    fig_results()
