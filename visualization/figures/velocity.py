"""Figure 4: velocity of the A0 wave against direction, and what each model is worth."""

from __future__ import annotations

import numpy as np

from .. import data
from .. import plotting as pl
from ..colors import PUBLICATION as C
from ..style import MM, new_figure

MODELS = {  # colour, line style, marker
    "M0": ("#475569", (0, (1, 1.2)), "o"), "M1": ("#94A3B8", (0, (4, 2)), "v"),
    "M2": ("#0891B2", "-", "s"), "M3": ("#BE185D", "-", "D")}
NAMES = {"M0": "M0, constant", "M1": "M1, ply data", "M2": "M2, Bayesian fit", "M3": "M3, PINN"}
CV = {"M0": "M0 isotropic", "M1": "M1 Mindlin theory (b16=-1)", "M2": "M2 Mindlin, fitted stiffness (Bayesian)",
      "M3": "M3 PINN (lambda=10)"}


def velocity():
    from phase2_velocity import load_data

    s2, s3 = data.load_json("phase2/results/summary.json"), data.load_json("phase3/results/summary_refit.json")
    re = data.load_npz("phase3/results/velocity_models_refit.npz")
    t, d, phi = load_data()
    fig = new_figure(180 * MM, 112 * MM)

    ax = fig.add_axes((8 / 180, 39 / 112, 60 / 180, 60 / 112), projection="polar")
    mv = s2["M2_velocity"]
    g = np.radians(mv["phi_deg"])

    def both(a):  # the velocity is the same in opposite directions
        a = np.asarray(a)
        return np.r_[a, a, a[:1]]

    ang = np.r_[g, g + np.pi, g[:1] + 2 * np.pi]
    curves = {"M0": np.full(len(g), s2["M0_v"]), "M1": s2["M1_velocity_b16_minus1"], "M2": mv["v_map"], "M3": s2["M3_full"]["v"]}
    ax.fill_between(ang, both(mv["v_p05"]), both(mv["v_p95"]), color=MODELS["M2"][0], alpha=0.22, lw=0)
    v_app = d / (t - s2["M2_map"]["t0_us"] * 1e-6)
    shown = v_app > 900
    for off in (0, np.pi):
        ax.plot(phi[shown] + off, v_app[shown], "o", ms=2.2, color=C.ink, mew=0, alpha=0.8, zorder=5)
    for m, v in curves.items():
        ax.plot(ang, both(v), color=MODELS[m][0], ls=MODELS[m][1], lw=1.2)
    ax.set(ylim=(800, 1450), yticks=[1000, 1200, 1400])
    ax.set_yticklabels(["1000", "1200", "1400"], fontsize=6.4)
    ax.set_rlabel_position(112)
    ax.set_xticks(np.radians(np.arange(0, 360, 45)))
    ax.set_xticklabels([f"{a}°" for a in range(0, 360, 45)])
    ax.tick_params(pad=-1)
    ax.spines["polar"].set(color=C.rule, linewidth=0.5)
    pl.text_mm(fig, 4, 106.5, "a", fontsize=8.6, fontweight="bold")
    pl.text_mm(fig, 7.2, 106.5, "Group velocity (m/s), fitted to 66 pairs")
    pl.text_mm(fig, 4, 35, f"Dots: measured pairs with the M2 offset, radius from\n800 m/s; {int((~shown).sum())} pairs below 900 m/s are not shown.\n"
               "Shaded band: 90 % interval of M2.", fontsize=6.7, color=C.muted, va="top", linespacing=1.25)

    ax = pl.axes_mm(fig, 86, 62, 90, 40)
    grid = np.degrees(re["grid"])
    flagged = [tuple(q) for q in s3["consistency_check"]["flagged"]]
    from phase2_velocity import PAIRS

    flag = np.array([tuple(q) in flagged for q in PAIRS])
    for lo, hi in ((0, 47), (133, 180)):
        ax.axvspan(lo, hi, color="#F1F5F9", lw=0)
    va = d / (t - float(re["B1_t0_M2"]))
    ax.plot(np.degrees(phi)[~flag], va[~flag], "o", ms=2.8, color=C.ink, mew=0, label="Pairs used")
    ax.plot(np.degrees(phi)[flag], va[flag], "o", ms=3.0, mfc="none", mec=C.rule, mew=0.8, label="Pairs removed")
    used = data.load_npz("phase4/results/velocity_models_phase4.npz")  # M3 without its small steps
    for m in ("M0", "M2", "M3"):
        ax.plot(grid, used[f"v_{m}"], color=MODELS[m][0], ls=MODELS[m][1], lw=1.4)
    ax.set(xlim=(0, 180), ylim=(900, 1450), xticks=range(0, 181, 45), xlabel="Direction of the ray (deg)", ylabel="Velocity (m/s)")
    for x in (23, 157):
        ax.text(x, 915, "no pairs", ha="center", fontsize=6.8, color=C.muted)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.985), ncol=2, borderaxespad=0, handletextpad=0.1, columnspacing=1.0)
    ax.text(178, float(re["B1_v_M0"][0]) - 14, f"M0 = {float(re['B1_v_M0'][0]):.0f} m/s, used in the final method",
            fontsize=6.8, ha="right", va="top", color=MODELS["M0"][0], path_effects=pl.halo())
    pl.panel_label(ax, "b", f"Refit used for the echoes, {s3['B1']['n_pairs']} pairs")

    splits = (("pairs_11fold", "11 folds\nover pairs"), ("leave_one_transducer_out", "one transducer\nleft out"),
              ("direction_holdout", "diagonals\nleft out"))
    ax = pl.axes_mm(fig, 86, 12, 40, 33)
    for i, m in enumerate(MODELS):
        y = [s2["cv"][k][CV[m]]["median_abs_us"] for k, _ in splits]
        ax.plot(np.arange(3) + (i - 1.5) * 0.15, y, MODELS[m][2], color=MODELS[m][0], ms=4.6, mec="white", mew=0.5)
    ax.set(xlim=(-0.5, 2.5), ylim=(0, 35), xticks=range(3), ylabel="Median error of held-out\narrival times (µs)")
    ax.set_xticklabels([n for _, n in splits], fontsize=6.5)
    ax.grid(axis="y")
    pl.panel_label(ax, "c", "Held-out arrival times")

    ax = pl.axes_mm(fig, 142, 12, 34, 33)
    abl = data.evaluation()["ablations"]
    for i, (m, key) in enumerate((("M0", "Phase 6 filter (a = 0.2)"), ("M2", "Velocity M2 (Bayesian Mindlin)"),
                                  ("M3", "Velocity M3 (PINN)"))):
        r = abl[key]
        e = np.array(r["errors_cm"])
        ax.plot(i + pl.beeswarm(e, 0.26, 0.7), e, "o", ms=2.2, color=MODELS[m][0], mew=0, alpha=0.45)
        ax.plot([i, i], r["mean_ci90"], color=C.ink, lw=1.1, zorder=5)
        ax.plot(i, r["mean_cm"], MODELS[m][2], ms=5, color=MODELS[m][0], mec=C.ink, mew=0.7, zorder=6)
        ax.text(i, 1.02, f"{r['mean_cm']:.1f}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
    ax.set(xlim=(-0.5, 2.5), ylim=(0, None), xticks=range(3), ylabel="Localisation error (cm)")
    ax.set_xticklabels(["M0", "M2", "M3"])
    ax.grid(axis="y")
    pl.panel_label(ax, "d", "Fused filter, mean (cm)", dy=12)
    from matplotlib.lines import Line2D

    h = [Line2D([], [], color=MODELS[m][0], ls=MODELS[m][1], marker=MODELS[m][2], ms=4, mec="white", mew=0.4, lw=1.3, label=NAMES[m])
         for m in MODELS]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(3 / 180, 2 / 112), ncol=1, handlelength=2.6, borderaxespad=0)
    return fig
