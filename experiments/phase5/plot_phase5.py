"""Figures for Phase 5: how the particle filter works on one damage, and results for all 28 damages."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import particle_filter as pf  # noqa: E402
from common import HERE, load_z, p4, true_cm  # noqa: E402
from rapidw.geometry import OGW_PAIRS, OGW_TRANSDUCERS  # noqa: E402

RES = HERE / "results"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
TR = np.array(OGW_TRANSDUCERS, float)


def plate(ax):
    ax.add_patch(plt.Rectangle((0, 0), 50, 50, fill=False, ec=INK2, lw=0.8))
    ax.plot(TR[:, 0], TR[:, 1], "s", ms=4, color=INK2)
    ax.set_xlim(-2, 52)
    ax.set_ylim(-2, 52)
    ax.set_aspect("equal")
    ax.set_xticks([0, 25, 50])
    ax.set_yticks([0, 25, 50])


def fig_how(k, z, t, t_min, t0, v0, zh):
    trace = []
    r = pf.run(z[k], t_min, t0, v0, w_edge=0.25, seed=k, fix_velocity=True, trace=trace, zh=zh, ref="mean")
    truth = true_cm()[k]
    fig = plt.figure(figsize=(11, 7.2))
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.15], hspace=0.38, wspace=0.25)
    for s, (X, h) in enumerate(zip(trace, r["history"])):
        ax = fig.add_subplot(gs[0, s])
        plate(ax)
        ax.plot(X[:, 0] * 100, X[:, 1] * 100, ".", ms=1.2, color=BLUE, alpha=0.25, rasterized=True)
        ax.plot(*truth, "+", ms=11, mew=2, color=ORANGE)
        ax.set_title(f"stage {s + 1}: tolerance {h['sigma_us']:.0f} us\ncloud size {h['spread_cm']:.1f} cm",
                     fontsize=8.5, color=INK)
        if s == 0:
            ax.set_ylabel("y (cm)")
        ax.set_xlabel("x (cm)")
    est = r["median_cm"]
    fig.axes[-1].plot(*est, "x", ms=8, mew=2, color=INK)
    fig.axes[-1].text(est[0] + 3, est[1] - 12, f"estimate\nerror {np.linalg.norm(est - truth):.1f} cm",
                      fontsize=8, color=INK)

    # four example paths: smoothed echo signal and the times the final estimate predicts
    lz = pf.stage_trace(z[k], 10.0, zh, "mean")
    tau = pf.arrival_times(est[None] / 100, np.zeros((1, 5)), t0, v0)[0]
    tau_true = pf.arrival_times(truth[None] / 100, np.zeros((1, 5)), t0, v0)[0]
    gsb = gs[1, :].subgridspec(1, 4, wspace=0.22)
    for j, p in enumerate((0, 11, 22, 33)):
        ax = fig.add_subplot(gsb[0, j])
        ax.axvspan(t[0] * 1e3, t_min[p] * 1e3, color=GRID, lw=0)
        ax.plot(t * 1e3, lz[:, p], color=INK2, lw=1)
        for h in range(1, 9):
            ax.axvline(tau[p, h] * 1e3, color=YELLOW, lw=1.2, alpha=0.9)
        ax.axvline(tau[p, 0] * 1e3, color=BLUE, lw=2)
        ax.axvline(tau_true[p, 0] * 1e3, color=ORANGE, lw=1.2, ls="--")
        a, b = OGW_PAIRS[p]
        ax.set_title(f"path T{a}-T{b}", fontsize=8.5, color=INK)
        ax.set_xlabel("time (ms)")
        ax.grid(axis="y", color=GRID, lw=0.6)
        if j == 0:
            ax.set_ylabel("echo signal above healthy mean")
    h = [plt.Line2D([], [], color=BLUE, lw=2), plt.Line2D([], [], color=YELLOW, lw=1.2),
         plt.Line2D([], [], color=ORANGE, lw=1.2, ls="--"),
         plt.Rectangle((0, 0), 1, 1, color=GRID)]
    fig.legend(h, ["predicted echo from the estimate", "predicted echoes via one plate edge (weight 0.25)",
                   "echo time from the true position", "before the direct wave (not used)"],
               loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle(f"Particle filter, damage D{k + 1}: 4000 position hypotheses, time tolerance narrowed in "
                 f"5 stages (M0 velocity fixed)", fontsize=10.5, color=INK, y=0.98)
    fig.text(0.5, 0.925, "Top: hypotheses (blue) and true damage (orange +). Bottom: the score of a "
             "hypothesis is the signal value at its predicted times, summed over all 36 paths.",
             ha="center", fontsize=8.5, color=INK2)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.12)
    fig.savefig(RES / "phase5_how_it_works.png", dpi=160)
    plt.close(fig)


def fig_results():
    s4 = json.loads((HERE.parent / "phase4" / "results" / "summary.json").read_text())
    fixed = json.loads((RES / "pf_mean_w0.25_fixed.json").read_text())
    free = json.loads((RES / "pf_mean_w0.25_free.json").read_text())
    methods = [("Thesis method (corrected time base)", np.array(s4["thesis_corrected"]["per_damage_cm"]), INK2),
               ("Phase 4 TOF map (M0)", np.array(s4["main"]["M0"]["per_damage_cm"]), AQUA),
               ("Particle filter, velocity fixed", np.array([r["err_median_est"] for r in fixed["rows"]]), BLUE),
               ("Particle filter, velocity free", np.array([r["err_median_est"] for r in free["rows"]]), ORANGE)]
    fig = plt.figure(figsize=(11, 5.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1, 1], wspace=0.5)
    ax = fig.add_subplot(gs[0, 0])
    order = np.argsort(methods[0][1])
    for i, (name, e, c) in enumerate(methods):
        ax.plot(np.arange(28), e[order], "o", ms=5, color=c, mec="white", mew=0.8,
                label=f"{name}: mean {e.mean():.1f}, median {np.median(e):.1f} cm, {(e <= 3).sum()} within 3 cm")
    ax.axhline(3, color=INK2, lw=0.8, ls=":")
    ax.set_xticks(np.arange(28))
    ax.set_xticklabels([f"D{k + 1}" for k in order], rotation=90, fontsize=7)
    ax.set_ylabel("localisation error (cm)")
    ax.set_title("Error per damage (sorted by the thesis error)", fontsize=9.5, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.22), ncol=1)

    ax = fig.add_subplot(gs[0, 1])
    plate(ax)
    tr = true_cm()
    est = []
    for r in fixed["rows"]:
        est.append(r["err_median_est"])
    # positions are not stored in the json, so the map shows the true positions coloured by error
    e = np.array(est)
    sc = ax.scatter(tr[:, 0], tr[:, 1], c=e, s=50, cmap="Blues", vmin=0, vmax=12, ec=INK2, lw=0.5)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("error (cm)")
    ax.set_title("Filter error by damage position\n(velocity fixed)", fontsize=9.5, color=INK)
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")

    ax = fig.add_subplot(gs[0, 2])
    sp = np.array([r["spread_cm"] for r in free["rows"]])
    ef = methods[3][1]
    ax.plot(sp, ef, "o", ms=5, color=ORANGE, mec="white", mew=0.8)
    ax.set_xlabel("cloud size at the end (cm)")
    ax.set_ylabel("error (cm)")
    ax.set_title(f"Velocity free: cloud size vs error\n(correlation {np.corrcoef(sp, ef)[0, 1]:.2f})",
                 fontsize=9.5, color=INK)
    ax.grid(color=GRID, lw=0.6)
    fig.text(0.5, 0.005, "Edge weight 0.25 was chosen after looking at the errors (not yet checked by "
             "leaving damages out). Differences between methods are not yet tested for significance.",
             ha="center", fontsize=8, color=INK2)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.9, bottom=0.3)
    fig.savefig(RES / "phase5_results.png", dpi=160)
    plt.close(fig)


def fig_velocity():
    z, t, t_min = load_z()
    zh = np.load(RES / "healthy_z_obs.npz")["zh"].astype(float)
    _, models, _, _ = p4.load_models()
    t0, v = models["M0"]
    v0 = float(np.mean(v))
    X = true_cm() / 100
    scales = np.linspace(0.90, 1.10, 41)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for d, c in ((0, BLUE), (50, AQUA), (100, ORANGE)):
        curves = []
        for k in range(28):
            lz = pf.stage_trace(z[k], 10.0, zh, "mean")
            th = np.zeros((len(scales), 5))
            th[:, 0] = np.log(scales)
            sc = pf.score(np.repeat(X[k:k + 1], len(scales), 0), th, lz, t_min + d * 1e-6, t0, v0, 0.25)
            curves.append(sc - sc.max())
        m = np.mean(curves, 0)
        ax.plot(scales, m - m.max(), color=c, lw=2, label=f"echo window starts {d} us after the direct wave")
        ax.plot(scales[np.argmax(m)], 0, "o", color=c, ms=7, mec="white")
    ax.axvline(1.0, color=INK2, lw=0.8, ls=":")
    ax.text(1.003, -17.0, "velocity from the\necho peaks (1.00)", fontsize=8, color=INK2, va="top")
    ax.set_xlabel("velocity scale (1 = M0 fit)")
    ax.set_ylabel("score at the true positions\n(relative to its maximum)")
    ax.set_title("The velocity the score prefers depends on the window start", fontsize=9.5, color=INK)
    ax.grid(color=GRID, lw=0.6)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.set_size_inches(6.2, 4.6)
    fig.tight_layout()
    fig.savefig(RES / "phase5_velocity_bias.png", dpi=160)
    plt.close(fig)


def main():
    z, t, t_min = load_z()
    zh = np.load(RES / "healthy_z_obs.npz")["zh"].astype(float)
    _, models, _, _ = p4.load_models()
    t0, v = models["M0"]
    rows = json.loads((RES / "pf_mean_w0.25_fixed.json").read_text())["rows"]
    e = np.array([r["err_median_est"] for r in rows])
    k = int(np.argsort(e)[len(e) // 2])  # a typical damage (median error)
    fig_how(k, z, t, t_min, t0, float(np.mean(v)), zh)
    fig_results()
    fig_velocity()
    print("example damage", k + 1)


if __name__ == "__main__":
    main()


def fig_bumps(k=9):
    """Score over the plate for one damage: energy score against the bump scores."""
    import bumps as bm

    z, t, t_min = load_z()
    zh = np.load(RES / "healthy_z_obs.npz")["zh"].astype(float)
    _, models, _, _ = p4.load_models()
    t0, v = models["M0"]
    v0 = float(np.mean(v))
    g = (np.arange(100) + 0.5) / 100 * 0.5
    GX, GY = np.meshgrid(g, g, indexing="ij")
    P = np.stack([GX.ravel(), GY.ravel()], 1)
    th = np.zeros((len(P), 5))
    hw = np.r_[1.0, np.full(8, 0.25)]
    tau = pf.arrival_times(P, th, t0, v0)
    maps = [("Old score: signal energy\nat the predicted times",
             pf.score(P, th, pf.stage_trace(z[k], 25.0, zh, "mean"), t_min, t0, v0, 0.25))]
    for dr, name in (("keep", "New score: only separate bumps"),
                     ("weaken", "New score: bumps, direct-wave\nbump weakened")):
        T, W, _ = bm.find_bumps(z[k], t, t_min, direct=dr)
        maps.append((name, bm.bump_score(tau, T, W, 25e-6, hw)))
    truth = true_cm()[k]
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.6))
    for ax, (name, s) in zip(axs, maps):
        S = s.reshape(100, 100)
        S = (S - S.min()) / (S.max() - S.min())
        ax.imshow(S.T, origin="lower", extent=(0, 50, 0, 50), cmap="Blues", vmin=0, vmax=1)
        plate(ax)
        ax.plot(*truth, "+", ms=12, mew=2.2, color=ORANGE)
        i = np.argmax(s)
        ax.plot(P[i, 0] * 100, P[i, 1] * 100, "x", ms=9, mew=2, color=INK)
        ax.set_title(name, fontsize=9.5, color=INK)
        ax.set_xlabel("x (cm)")
    axs[0].set_ylabel("y (cm)")
    fig.suptitle(f"Damage D{k + 1}: score of every position on the plate (dark = high). "
                 "Orange + true damage, black x best position", fontsize=10, color=INK, y=0.98)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.8, bottom=0.12, wspace=0.25)
    fig.savefig(RES / "phase5_bump_maps.png", dpi=160)
    plt.close(fig)
