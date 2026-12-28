"""Figures 7 to 12: fusion, comparison of the methods, all damages, uncertainty, ablations, frequency."""

from __future__ import annotations

import math

import numpy as np
from matplotlib.lines import Line2D

from .. import data
from .. import plotting as pl
from ..colors import PUBLICATION as C
from ..style import MM, new_figure

K = data.EXAMPLE

# key in evaluation.json, label, colour, filled marker, how the settings were chosen
METHODS = (
    ("RAPID-W, fixed baseline", "RAPID-W, fixed baseline", C.rapidw, False, "published settings"),
    ("RAPID-W, closest baseline (OBS)", "RAPID-W, closest baseline", C.rapidw, True, "published settings"),
    ("TOF method of the thesis, corrected time base", "TOF, thesis method", C.tof, False, "thesis settings"),
    ("TOF map, Phase 4 (settings chosen per fold)", "TOF score map", C.tof, True, "leave one damage out"),
    ("Particle filter, TOF score, Phase 5", "Particle filter, TOF", C.tof, True, "edge weight chosen on all 28"),
    ("Fused map, Phase 6 (setting chosen per fold)", "Fused map", C.fusion, False, "leave one damage out"),
    (data.FINAL, "Particle filter, fused", C.fusion, True, "leave one damage out"),
    (data.FIXED, "Same, weight fixed at 0.2", C.rule, True, "same weight for all 28"),
)


def grid_errors() -> tuple[np.ndarray, np.ndarray]:
    """Share a and error of the fused map for every damage, (11,) and (11, 28), 25 us, no edge reflections."""
    import uncertainty as unc

    z = data.load_npz("phase6/results/fusion_maps.npz")
    S, R = unc.standardise(z["S_s25_w0.0"]), unc.standardise(z["R_obs"])
    shares = np.round(np.linspace(0, 1, 11), 2)
    e = np.array([[np.linalg.norm(unc.argmax_cm((1 - a) * S[k] + a * R[k]) - data.truth()[k]) for k in range(28)]
                  for a in shares])
    if not np.allclose(e.mean(1), data.alpha_curve()[1], atol=1e-6):
        raise ValueError("the recomputed errors differ from fusion_summary.json")
    return shares, e


def fusion():
    a, e = grid_errors()
    fig = new_figure(180 * MM, 112 * MM)
    s = 38
    d = data.truth()[K]
    for i, (share, name, q, colour) in enumerate(((0.0, "TOF score $S$", "tof", C.tof), (0.2, "Fused score", "fusion", C.fusion),
                                                 (1.0, "RAPID-W score $R$", "rapidw", C.rapidw))):
        ax = pl.axes_mm(fig, 11 + i * (s + 7), 64, s, s)
        pl.plate_axes(ax, ticks="y" if i == 0 else "")
        pl.draw_map(ax, data.fused_map(K, a=share, n=200), q)
        pl.draw_network(ax, size=3)
        pl.mark_truth(ax, d)
        est = data.grid_peak(K, share)
        pl.mark_estimate(ax, est)
        pl.panel_label(ax, "abc"[i], name, right=f"{np.linalg.norm(est - d):.1f} cm")
    pl.text_mm(fig, 146, 99, "$F = (1 - a)\\,S + a\\,R$", fontsize=9)
    pl.text_mm(fig, 146, 94, f"$a = 0.2$ in panel b\n\nDamage D{K + 1}.\nEach score has mean 0\nand SD 1 over the plate.",
               fontsize=7, va="top", linespacing=1.35, color=C.muted)
    fig.legend(handles=pl.handles("actuator", "sensor", "truth", "estimate"), loc="upper left", bbox_to_anchor=(144.5 / 180, 75 / 112),
               handletextpad=0.2, borderaxespad=0)

    ax = pl.axes_mm(fig, 13, 12, 64, 38)
    ax.plot(a, e, color=C.rule, lw=0.5, alpha=0.55)
    ax.plot(a, e.mean(1), color=C.fusion, lw=1.8, marker="o", ms=4, mec="white", mew=0.5)
    ax.plot(a, np.median(e, 1), color=C.ink, lw=1.4, ls=(0, (4, 1.6)), marker="s", ms=3.4, mec="white", mew=0.5)
    ax.axvline(0.2, color=C.fusion, lw=0.8, ls=(0, (1, 1.5)), zorder=0)
    ax.set(xlim=(0, 1), ylim=(0, 15), xlabel="RAPID-W share $a$", ylabel="Error of the fused map (cm)", xticks=np.arange(0, 1.01, 0.2))
    ax.annotate("mean", (0.8, e.mean(1)[8]), xytext=(-3, 6), textcoords="offset points", ha="right", color=C.fusion,
                path_effects=pl.halo())
    ax.annotate("median", (0.6, np.median(e, 1)[6]), xytext=(2, -10), textcoords="offset points", path_effects=pl.halo())
    n_out = int((e.max(0) > 15).sum())
    pl.panel_label(ax, "d", "Error against the share, 28 damages", right=f"{n_out} go above 15 cm")

    # shares whose error is within 1 cm of the best share of the same damage
    ax = pl.axes_mm(fig, 90, 12, 45, 38)
    good = (e <= e.min(0) + 1.0)
    order = np.lexsort((np.arange(28), -good[2].astype(int), good.argmax(0)))
    for j, k in enumerate(order):
        x = a[good[:, k]]
        ax.plot(x, np.full(len(x), j), "s", ms=2.7, mew=0, color=C.fusion if good[2, k] else C.rule)
    ax.axvline(0.2, color=C.fusion, lw=0.8, ls=(0, (1, 1.5)), zorder=0)
    ax.set(xlim=(-0.05, 1.05), ylim=(-1, 28), xlabel="RAPID-W share $a$", yticks=[], ylabel="Damages, sorted", xticks=np.arange(0, 1.01, 0.2))
    pl.panel_label(ax, "e", "Shares within 1 cm of the best")

    picks = [data.fold_share(k) for k in range(28)]
    pl.text_mm(fig, 142, 48, "Choice of the share", fontweight="bold")
    pl.text_mm(fig, 142, 44.5, f"Leave one damage out:\na = 0.2 in {picks.count(0.2)} folds,\na = 0.4 in {picks.count(0.4)} fold (D20).\n\n"
               f"No single share suits every\ndamage: a = 0.2 is within 1 cm\nof the best one for {int(good[2].sum())} of 28.", fontsize=7, va="top",
               linespacing=1.35, color=C.muted)
    return fig


def benchmark():
    ev = data.evaluation()["methods"]
    n = len(METHODS)
    fig = new_figure(180 * MM, 122 * MM)
    ax = pl.axes_mm(fig, 38, 50, 72, 64)
    ys = np.arange(n)[::-1].astype(float)
    ys[-1] -= 0.35
    ax.axvspan(0, 3, color="#F1F5F9", lw=0)
    for (key, label, colour, full, _), y in zip(METHODS, ys):
        r = ev[key]
        e = np.array(r["errors_cm"])
        off = pl.beeswarm(e, 0.27, 0.55)
        ax.plot(e, y + off, "o", ms=2.7, color=colour, mfc=colour if full else "white", mec=colour, mew=0.6, alpha=0.75, zorder=3)
        ax.plot(r["mean_ci90"], [y - 0.40] * 2, color=C.ink, lw=1.2, zorder=5)
        ax.plot(r["mean_cm"], y - 0.40, "D", ms=3.6, color=C.ink, mec="white", mew=0.4, zorder=6)
        ax.plot([r["median_cm"]] * 2, [y - 0.3, y + 0.3], color=C.ink, lw=1.0, zorder=5)
    ax.set(xlim=(0, 36), ylim=(ys[-1] - 0.7, n - 0.4), xlabel="Localisation error (cm)", yticks=ys)
    ax.set_yticklabels([m[1] for m in METHODS], color=C.ink)
    ax.get_yticklabels()[-2].set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    pl.panel_label(ax, "a", "28 damages, 40 kHz", dx=0)
    cols = ((116, "Mean (90 % interval)"), (138, "Median"), (149, "≤ 3 cm"), (158, "p"))
    for x, h in cols:
        pl.text_mm(fig, x, 115.5, h, fontsize=6.9, color=C.muted)
    pl.text_mm(fig, 116, 118.5, "Error (cm)", fontsize=6.9, color=C.muted)
    y0, y1 = ax.get_ylim()
    for (key, _, _, _, protocol), y in zip(METHODS, ys):
        r = ev[key]
        yy = 50 + 64 * (y - y0) / (y1 - y0)
        w = "bold" if key == data.FINAL else "normal"
        lo, hi = r["mean_ci90"]
        pl.text_mm(fig, 116, yy, f"{r['mean_cm']:.1f} ({lo:.1f} to {hi:.1f})", va="center", fontweight=w, fontsize=7.2)
        pl.text_mm(fig, 138, yy, f"{r['median_cm']:.1f}", va="center", fontweight=w, fontsize=7.2)
        pl.text_mm(fig, 149, yy, f"{r['within_3cm']}", va="center", fontweight=w, fontsize=7.2)
        p = r.get("vs_final", {}).get("p_perm")
        pl.text_mm(fig, 158, yy, "reference" if p is None else f"{p:.3f}" if p < 0.1 else f"{p:.2f}", va="center", fontsize=7.2)
        pl.text_mm(fig, 116, yy - 3.1, protocol, va="center", fontsize=6.3, color=C.muted)

    ax = pl.axes_mm(fig, 13, 11, 74, 27)
    step = (np.arange(28) + 1) / 28
    for i, ls in ((1, "-"), (2, (0, (4, 1.6))), (4, "-"), (5, (0, (1, 1.2))), (6, "-")):
        key, label, colour, _, _ = METHODS[i]
        e = np.sort(ev[key]["errors_cm"])
        ax.step(np.r_[0, e, 40], np.r_[0, step, 1], where="post", color=colour, ls=ls, lw=1.9 if i == 6 else 1.1, label=label)
    ax.axvline(3, color=C.rule, lw=0.6, ls=(0, (1, 1.5)))
    ax.set(xlim=(0, 20), ylim=(0, 1.02), yticks=[0, 0.5, 1], xlabel="Localisation error (cm)", ylabel="Share of damages")
    ax.legend(loc="lower right", fontsize=6.6, borderaxespad=0, labelspacing=0.25)
    pl.panel_label(ax, "b", "Share of damages below a given error")

    ax = pl.axes_mm(fig, 101, 11, 76, 27)
    ref = np.array(ev[data.FINAL]["errors_cm"])
    o = np.argsort(-ref)
    base = np.array(ev[METHODS[1][0]]["errors_cm"])
    x = np.arange(28)
    ax.vlines(x, np.minimum(ref, base)[o], np.maximum(ref, base)[o], color=C.grid, lw=1.6)
    ax.plot(x, base[o], "o", ms=3.2, mfc="white", mec=C.rapidw, mew=0.8, label="RAPID-W, closest baseline")
    ax.plot(x, ref[o], "o", ms=3.4, color=C.fusion, mew=0, label="Particle filter, fused")
    ax.set(xlim=(-0.8, 27.8), ylim=(0, 36), xticks=x, ylabel="Error (cm)")
    ax.set_xticklabels([f"D{k + 1}" for k in o], rotation=90, fontsize=5.8)
    ax.legend(loc="lower right", bbox_to_anchor=(1.01, 1.0), ncol=2, fontsize=6.6, borderaxespad=0.1, columnspacing=0.8, handletextpad=0.1)
    pl.panel_label(ax, "c", "Paired")
    fig.legend(handles=[Line2D([], [], color=C.ink, marker="D", ms=3.6, mec="white", mew=0.4, lw=1.2, label="mean, 90 % interval"),
                        Line2D([], [], ls="", marker="|", ms=7, mew=1.0, color=C.ink, label="median")],
               loc="upper right", bbox_to_anchor=(110 / 180, 119 / 122), ncol=2, borderaxespad=0, fontsize=6.8, handletextpad=0.4,
               columnspacing=1.0)
    return fig


def gallery():
    e = data.errors()
    fig = new_figure(180 * MM, 121 * MM)
    s = 23.4
    for k in range(28):
        i, j = k % 7, k // 7
        ax = pl.axes_mm(fig, 3 + i * (s + 1.7), 93 - j * (s + 4.6), s, s)
        pl.plate_axes(ax, ticks="")
        im = pl.draw_map(ax, data.fused_map(k, a=data.fold_share(k), sigma_us=25.0 if k != data.D20 else 10.0, n=100), "neutral",
                         vmin=-2.5, vmax=4.5)
        X = data.filter_states(k)["steps"][-1, -1]
        ax.plot(*X[::2].T, ".", ms=0.9, mew=0, color=C.fusion, alpha=0.6, zorder=5, rasterized=True)
        pl.draw_network(ax, size=1.8)
        pl.mark_truth(ax, data.truth()[k], size=4.2)
        pl.mark_estimate(ax, data.estimates()[k], size=4.8)
        pl.panel_label(ax, f"D{k + 1}", right=f"{e[k]:.1f} cm", right_colour=C.truth if e[k] > 5 else C.ink, dy=2.5)
    fig.legend(handles=pl.handles("truth", "estimate", "particles"), loc="lower left", bbox_to_anchor=(2 / 180, 0.8 / 121), ncol=3,
               borderaxespad=0.1, handletextpad=0.2, columnspacing=1.4)
    cax = pl.axes_mm(fig, 80, 2.8, 20, 1.3)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-2, 0, 2, 4])
    cb.outline.set(linewidth=0.4, edgecolor=C.rule)
    cb.ax.tick_params(length=1, width=0.4, pad=1, labelsize=5.8)
    pl.text_mm(fig, 78.5, 3.4, "fused score (SD)", ha="right", va="center", fontsize=6.8)
    pl.text_mm(fig, 177, 3.4, f"Red: error above 5 cm ({int((e > 5).sum())} of 28). Setting chosen without the shown damage.",
               ha="right", va="center", fontsize=6.6, color=C.muted)
    return fig


def uncertainty():
    s = data.load_json("phase7/results/uncertainty_summary.json")
    nested = np.array(data.evaluation()["posterior_nested"]["truth_level"])
    fig = new_figure(180 * MM, 114 * MM)
    cases = (20, K, data.WORST)  # D21: small error but outside the region
    side = 42
    for i, k in enumerate(cases):
        ax = pl.axes_mm(fig, 11 + i * (side + 7), 64, side, side)
        pl.plate_axes(ax, ticks="xy" if i == 0 else "x")
        p = data.posterior(k)
        im = pl.draw_cells(ax, p * 100, "probability", vmin=0, vmax=2.5)
        pl.region_contours(ax, p, lw=0.9)
        pl.draw_network(ax, size=3)
        pl.mark_truth(ax, data.truth()[k])
        pl.mark_estimate(ax, data.estimates()[k])
        ax.set(xlim=(0, 50), ylim=(0, 50))
        pl.panel_label(ax, "abc"[i], f"D{k + 1}, error {data.errors()[k]:.1f} cm",
                       right="inside 90 %" if nested[k] <= 0.9 else "outside 90 %", right_colour=C.ink if nested[k] <= 0.9 else C.truth)
    peak = max(data.posterior(k).max() for k in cases) * 100
    pl.colorbar(fig, im, ax, "Probability per cm² (%)", ticks=[0, 1, 2]).ax.set_title(
        f"up to {peak:.1f}" if peak > 2.5 else "", fontsize=6, pad=2, color=C.muted)
    fig.legend(handles=[*pl.handles("truth", "estimate"), Line2D([], [], color=C.ink, lw=0.9, label="50 % region"),
                        Line2D([], [], color=C.ink, lw=0.9, ls=(0, (3, 1.6)), label="90 % region")], loc="lower left",
               bbox_to_anchor=(11 / 180, 109 / 114), ncol=4, borderaxespad=0.1, handletextpad=0.4, columnspacing=1.6)

    lv = np.array([float(q) for q in s["posterior"]["coverage_by_level"]])
    ax = pl.axes_mm(fig, 13, 11, 46, 40)
    band = np.array([pl.binomial_band(28, q) for q in lv])
    ax.fill_between(lv, *band.T, color="#E9EEF5", lw=0, step=None)
    ax.plot([0, 1], [0, 1], color=C.rule, lw=0.7)
    curves = (("probability map", [np.mean(nested <= q) for q in lv], C.probability, "o", "-"),
              ("particle cloud", list(s["particle_cloud"]["coverage_by_level"].values()), C.fusion, "s", "-"),
              ("one radius for all", list(s["radius"]["constant"]["coverage_by_level"].values()), C.muted, "^", (0, (3, 1.6))))
    for name, y, colour, m, ls in curves:
        ax.plot(lv, y, color=colour, ls=ls, lw=1.2, marker=m, ms=3, mec="white", mew=0.4, label=name)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Stated probability of the region", ylabel="Share of damages inside",
           xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
    ax.legend(loc="upper left", fontsize=6.6, borderaxespad=0.1, labelspacing=0.25)
    pl.panel_label(ax, "d", "Reliability, leave one damage out")

    ax = pl.axes_mm(fig, 74, 11, 42, 40)
    lvl = nested
    r90 = np.array([math.sqrt((data.posterior(k) >= data.region_threshold(data.posterior(k), 0.9)).sum() / math.pi) for k in range(28)])
    if abs(r90.mean() - data.evaluation()["posterior_nested"]["equiv_radius_90_cm"]) > 0.02:
        raise ValueError("the region sizes differ from evaluation.json")
    e = data.errors()
    ax.plot(r90[lvl <= 0.9], e[lvl <= 0.9], "o", ms=3.6, color=C.probability, mec="white", mew=0.4, label="true position inside")
    ax.plot(r90[lvl > 0.9], e[lvl > 0.9], "D", ms=3.8, color=C.truth, mec="white", mew=0.4, label="outside")
    for k in np.where(lvl > 0.9)[0]:
        ax.annotate(f"D{k + 1}", (r90[k], e[k]), xytext=(4, 2 if k == 22 else -2 if k == 20 else 0), textcoords="offset points", va="center", fontsize=6.6)
    ax.set(xlim=(0, None), ylim=(0, 17.5), xlabel="Radius of a circle as large as\nthe 90 % region (cm)", ylabel="Error of the filter (cm)")
    ax.xaxis.labelpad = 1
    ax.legend(loc="upper left", fontsize=6.6, borderaxespad=0.1, labelspacing=0.25, handletextpad=0.1)
    pl.panel_label(ax, "e", "Size does not rank the errors")

    ax = pl.axes_mm(fig, 140, 11, 36, 40)
    parts = [data.filter_states(k)["steps"][-1, -1] for k in range(28)]
    cloud = float(np.mean([np.quantile(np.linalg.norm(X - np.median(X, 0), axis=1), 0.9) for X in parts]))
    rows = (("Probability\nmap", r90.mean(), int((lvl <= 0.9).sum()), C.probability),
            ("Particle\ncloud", cloud, round(28 * s["particle_cloud"]["coverage_by_level"]["0.9"]), C.fusion),
            ("One radius\nfor all", s["radius"]["constant"]["mean_radius_90_cm"], round(28 * s["radius"]["constant"]["coverage_90"]), C.rule))
    for i, (name, v, c, colour) in enumerate(rows):
        ax.barh(-i, v, height=0.46, color=colour)
        ax.text(v + 0.25, -i, f"{v:.1f} cm\n{c} of 28", va="center", fontsize=6.8, linespacing=1.1)
    ax.set(xlim=(0, 14), ylim=(-2.5, 0.5), yticks=[0, -1, -2], xlabel="Mean radius (cm)", xticks=[0, 5, 10])
    ax.set_yticklabels([r[0] for r in rows], color=C.ink)
    ax.tick_params(axis="y", length=0)
    pl.panel_label(ax, "f", "90 % regions", dx=-34)
    return fig


ABLATIONS = (
    ("No RAPID-W (a = 0)", "No RAPID-W", "Fusion"), ("RAPID-W only (a = 1)", "RAPID-W only", "Fusion"),
    ("RAPID-W with fixed baseline", "Fixed RAPID-W baseline", "Input"),
    ("No healthy reference in the echo score", "No healthy reference", "Input"),
    ("Velocity M2 (Bayesian Mindlin)", "Velocity M2, Bayesian", "Velocity"), ("Velocity M3 (PINN)", "Velocity M3, PINN", "Velocity"),
    ("3 stages instead of 5 (60, 25, 10 us)", "3 stages instead of 5", "Filter"),
    ("1000 particles instead of 4000", "1000 particles", "Filter"),
)


def ablation():
    ab, ev = data.evaluation()["ablations"], data.evaluation()
    full = np.array(ab["Phase 6 filter (a = 0.2)"]["errors_cm"])
    fig = new_figure(180 * MM, 96 * MM)
    ax = pl.axes_mm(fig, 38, 14, 84, 70)
    ax.axvline(0, color=C.ink, lw=0.8)
    lim = 12
    for i, (key, label, group) in enumerate(ABLATIONS):
        y, r = -i, ab[key]
        diff = np.array(r["errors_cm"]) - full
        inside = np.abs(diff) <= lim
        colour = {"Fusion": C.fusion, "Input": C.muted, "Velocity": "#0891B2", "Filter": C.probability}[group]
        ax.plot(diff[inside], y + 0.14 + 0.6 * pl.beeswarm(diff, 0.3, 0.4)[inside], "o", ms=2.3, color=colour, mew=0, alpha=0.5)
        if (~inside).any():
            ax.text(lim, y + 0.14, f"+{int((~inside).sum())}", ha="right", va="center", fontsize=6.6, color=colour, fontweight="bold",
                    path_effects=pl.halo())
        v = r["vs_full"]
        ax.plot(v["diff_ci90"], [y - 0.3] * 2, color=C.ink, lw=1.3, zorder=5)
        ax.plot(v["mean_diff_cm"], y - 0.3, "D", ms=4, color=C.ink, mec="white", mew=0.5, zorder=6)
        yy = 14 + 70 * (y + 7.7) / 8.3
        p = v["p_perm"]
        d = v["mean_diff_cm"]
        for x, txt in ((126, f"{r['mean_cm']:.1f}"), (137, f"{d:+.1f}"), (149, f"{v['better']} / {v['worse']}"),
                       (165, f"{p:.3f}" if p < 0.1 else f"{p:.2f}")):
            pl.text_mm(fig, x, yy, txt, va="center", fontsize=7.2)
    for x, h in ((126, "Mean\n(cm)"), (137, "Change\n(cm)"), (149, "Better /\nworse"), (165, "p")):
        pl.text_mm(fig, x, 86, h, fontsize=6.8, color=C.muted, va="bottom", linespacing=1.1)
    ax.set(xlim=(-lim, lim), ylim=(-7.7, 0.6), yticks=-np.arange(8), xlabel="Error of the variant minus error of the full filter (cm)")
    ax.set_yticklabels([a[1] for a in ABLATIONS], color=C.ink)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    pl.text_mm(fig, 38, 91, f"One change at a time against the fused filter with a = 0.2 (mean {full.mean():.1f} cm)")
    pl.text_mm(fig, 38, 87, "Dots: 28 damages. Diamond: mean with 90 % bootstrap interval. Positive: worse.", fontsize=6.8, color=C.muted)
    sd = ev["seeds"]
    pl.text_mm(fig, 38, 2.2, f"Three random seeds: means {min(sd['mean_cm']):.2f} to {max(sd['mean_cm']):.2f} cm. Better and worse: by more than 0.5 cm. "
               "p: sign-flip test, not corrected for eight comparisons.", fontsize=6.8, color=C.muted)
    return fig


def frequency():
    F = np.array([40, 60, 80, 100, 120])
    own = {f: data.load_json(f"frequencies/results/freq_{f}.json") for f in F}
    kept = {f: own[f] if f == 40 else data.load_json(f"frequencies/results/freq_{f}_v40.json") for f in F}
    scan = {f: data.load_json(f"frequencies/results/vscan_{f}.json") for f in F}
    best = {f: min(scan[f]["rows"], key=lambda r: r["fusion_mean_cm"]) for f in F}
    teal = "#0891B2"
    fig = new_figure(180 * MM, 70 * MM)

    ax = pl.axes_mm(fig, 12, 13, 48, 47)
    for f in F:
        e = np.array(own[f]["pf_fusion"]["errors_cm"])
        ax.plot(f + 5 * pl.beeswarm(e, 0.6, 0.9), e, "o", ms=2, color=C.fusion, mew=0, alpha=0.35)
    for name, y, colour, m, ls in (
            ("RAPID-W", [own[f]["rapidw_obs"]["mean_cm"] for f in F], C.rapidw, "s", (0, (4, 1.6))),
            ("fused filter", [own[f]["pf_fusion"]["mean_cm"] for f in F], C.fusion, "o", "-"),
            ("fused filter, 40 kHz velocity", [kept[f]["pf_fusion"]["mean_cm"] for f in F], teal, "^", "-")):
        ax.plot(F, y, color=colour, marker=m, ms=4.2, mec="white", mew=0.5, ls=ls, label=name, zorder=5)
    ax.set(xlim=(32, 128), ylim=(0, 46), xticks=F, xlabel="Excitation frequency (kHz)", ylabel="Localisation error (cm)")
    ax.legend(loc="upper left", fontsize=6.7, borderaxespad=0.1, labelspacing=0.25)
    pl.panel_label(ax, "a", "Mean error, dots: each damage")

    ax = pl.axes_mm(fig, 74, 13, 42, 47)
    ax.plot(F, [own[f]["velocity"]["v0"] for f in F], color=C.fusion, marker="o", ms=4.2, mec="white", mew=0.5)
    ax.plot(F, [best[f]["v0"] for f in F], color=C.muted, marker="D", ms=3.8, mec="white", mew=0.5, ls=(0, (3, 1.6)))
    ax.annotate("fit to the direct waves,\nno labels", (97, 1700), ha="right", color=C.fusion, fontsize=6.9)
    ax.annotate("best for the echoes,\nfound with the\ntrue positions", (36, 1350), ha="left", va="bottom", color=C.muted, fontsize=6.9)
    ax.set(xlim=(32, 128), ylim=(800, 2000), xticks=F, xlabel="Excitation frequency (kHz)", ylabel="Velocity (m/s)")
    pl.panel_label(ax, "b", "Velocity")

    ax = pl.axes_mm(fig, 131, 13, 38, 47)
    from ..colors import ramp

    cols = ramp(("#A5D8E6", "#0891B2", "#0B2F3F"), 5)
    for f, colour in zip(F, cols):
        v, e = (np.array([r[q] for r in scan[f]["rows"]]) for q in ("v0", "fusion_mean_cm"))
        ax.plot(v, e, color=colour, lw=1.2)
        i = int(np.argmin(np.abs(v - scan[f]["fitted_v0"])))
        if v[i] <= 1800:
            ax.plot(v[i], e[i], "o", ms=4.4, color=colour, mec="white", mew=0.6, zorder=5)
    ax.set(xlim=(800, 1800), ylim=(0, 27), xticks=[800, 1300, 1800], xlabel="Assumed velocity (m/s)", ylabel="Mean error, fused map (cm)")
    for i, (f, colour) in enumerate(zip(F, cols)):
        pl.text_mm(fig, 171, 55 - 4 * i, f"{f}", color=colour, fontweight="bold", fontsize=7.2)
    pl.text_mm(fig, 171, 59, "kHz", fontsize=6.8, color=C.muted)
    pl.panel_label(ax, "c", "Sensitivity, dot: fitted velocity")
    pl.text_mm(fig, 12, 2, f"All other settings are those chosen at 40 kHz. The 120 kHz fit ({own[120]['velocity']['v0']:.0f} m/s) is outside panel c.",
               fontsize=6.8, color=C.muted)
    return fig
