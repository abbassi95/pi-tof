"""Figures 2, 3, 5 and 6: the processing chain, the echo signal, the maps and the particle filter."""

from __future__ import annotations

import numpy as np
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import MultipleLocator

from .. import data
from .. import plotting as pl
from ..colors import PUBLICATION as C
from ..geometry import PAIRS, TRANSDUCERS
from ..style import MM, new_figure

K = data.EXAMPLE


def echo_path(k: int, min_excess: float = 8.0) -> int:
    """Path with the strongest echo signal at the predicted time, among paths that miss the damage by at
    least ``min_excess`` cm of detour, so that echo and direct wave are apart."""
    d = data.truth()[k]
    A = np.array([TRANSDUCERS[a - 1] for a, _ in PAIRS])
    S = np.array([TRANSDUCERS[s - 1] for _, s in PAIRS])
    excess = np.linalg.norm(A - d, axis=1) + np.linalg.norm(S - d, axis=1) - np.linalg.norm(A - S, axis=1)
    lz, tau, t = data.trace(k, 10.0), data.echo_time(d), data.context()["t"]
    val = np.array([np.interp(tau[p], t, lz[:, p]) for p in range(36)])
    return int(np.argmax(np.where(excess >= min_excess, val, -np.inf)))


def strongest_path(k: int) -> int:
    """Path with the strongest echo signal at the predicted time of the true position."""
    lz, tau, t = data.trace(k, 25.0), data.echo_time(data.truth()[k]), data.context()["t"]
    return int(np.argmax([np.interp(tau[p], t, lz[:, p]) for p in range(36)]))


# ---------------------------------------------------------------------------------------------
def _arrow(fig, p, q, bend=0.0, colour=C.rule):
    fw, fh = fig.get_size_inches() * 25.4
    fig.add_artist(FancyArrowPatch((p[0] / fw, p[1] / fh), (q[0] / fw, q[1] / fh), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=6, lw=0.9, color=colour, shrinkA=0, shrinkB=0,
                                   connectionstyle=f"arc3,rad={bend}"))


def pipeline():
    sig, p = data.signals(K), strongest_path(K)
    t = sig["t"] * 1e6
    W, H = 180, 96
    fig = new_figure(W * MM, H * MM)
    s = 25.0  # side of a map
    x = [3, 37, 74, 111, 148]
    top, mid, low = 58, 34, 9

    def small(xx, y, w=s, h=s, map_=False):
        ax = pl.axes_mm(fig, xx, y, w, h)
        if map_:
            pl.plate_axes(ax, ticks="")
        else:
            ax.set(xticks=[], yticks=[])
        return ax

    def head(xx, y, n, title, note):
        pl.text_mm(fig, xx, y + 7.0, f"{n}", fontweight="bold", fontsize=7.6, color=C.muted)
        pl.text_mm(fig, xx + 3.2, y + 7.0, title, fontweight="bold", fontsize=7.6)
        pl.text_mm(fig, xx, y + 5.6, note, fontsize=6.7, color=C.muted, linespacing=1.15, va="top")

    a, b = PAIRS[p]
    ax = small(x[0], mid, 27, 22)
    m = (t > 100) & (t < 900)
    g = np.abs(sig["healthy"][m, p]).max()
    ax.plot(t[m], sig["healthy"][m, p] / g + 1.15, color=C.muted, lw=0.7)
    ax.plot(t[m], sig["damaged"][m, p] / g - 1.15, color=C.ink, lw=0.7)
    ax.set_ylim(-2.4, 2.9)
    ax.text(0.03, 0.97, "healthy", transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color=C.muted)
    ax.text(0.03, 0.46, "test", transform=ax.transAxes, ha="left", va="top", fontsize=6.5)
    head(x[0], mid + 22, 1, "Measurement", "36 paths, 40 kHz")
    pl.text_mm(fig, x[0], mid - 4, "Closest of 60 healthy\nbaselines is selected", fontsize=6.7, color=C.muted, va="top",
               linespacing=1.15)

    # upper branch
    ax = small(x[1], top + 3, 27, 22)
    r = sig["residual"][m, p]
    ax.plot(t[m], r / np.abs(r).max(), color=C.rule, lw=0.6)
    e = sig["envelope"][m, p]
    ax.plot(t[m], e / e.max(), color=C.tof, lw=1.2)
    ax.set_ylim(-1.15, 1.15)
    head(x[1], top + 25, 2, "Echo extraction", "difference, matched filter")

    ax = small(x[2], top, map_=True)
    B = data.path_maps(K, 25.0)
    pl.draw_map(ax, B[p], "tof")
    pl.draw_network(ax, size=2.0)
    pl.draw_path(ax, p, color=C.ink, lw=0.6, ls=(0, (3, 2)))
    head(x[2], top + s, 3, "Travel time", "band of one path")
    pl.text_mm(fig, x[2] + s + 1.2, top + 1, "36 x", fontsize=6.7, color=C.muted, va="bottom")
    ax = small(x[3], top, map_=True)
    S, R, F = data.tof_map(K), data.rapidw_map(K), data.fused_map(K)
    pl.draw_map(ax, S, "tof")
    pl.draw_network(ax, size=2.0)
    head(x[3], top + s, 4, "TOF score", "sum of all bands")

    # lower branch
    from rapidw.sdc import pearson_sdc

    sdc = pearson_sdc(sig["healthy"], sig["damaged"])
    ax = small(x[1] + 1, low, map_=True)
    for q in np.argsort(sdc):
        pl.draw_path(ax, q, color=C.rapidw, lw=0.2 + 2.2 * sdc[q] / sdc.max(), alpha=0.15 + 0.85 * sdc[q] / sdc.max())
    pl.draw_network(ax, size=2.0)
    head(x[1] + 1, low + s, 2, "Signal change", "1 - |correlation| per path")
    ax = small(x[3], low, map_=True)
    pl.draw_map(ax, R, "rapidw")
    pl.draw_network(ax, size=2.0)
    head(x[3], low + s, 4, "RAPID-W score", "ellipses, weighted")

    # fusion and outputs
    ax = small(x[4], top, map_=True)
    pl.draw_map(ax, F, "fusion")
    pl.draw_network(ax, size=2.0)
    head(x[4], top + s, 5, "Fusion", f"{1 - data.fold_share(K):.1f} TOF + {data.fold_share(K):.1f} RAPID-W")
    ax = small(x[4], low, map_=True)
    pl.draw_cells(ax, data.posterior(K), "probability")
    pl.region_contours(ax, data.posterior(K), levels=(0.9,), lw=0.7)
    pl.draw_network(ax, size=2.0)
    pl.mark_truth(ax, data.truth()[K], size=4)
    pl.mark_estimate(ax, data.estimates()[K], size=5)
    ax.set(xlim=(0, 50), ylim=(0, 50))
    head(x[4], low + s, 6, "Output", "position and 90 % region")

    y1, y2 = top + 12.5, low + 12.5
    _arrow(fig, (31, mid + 14), (36, top + 9), -0.25, C.tof)
    _arrow(fig, (31, mid + 8), (37, low + 17), 0.25, C.rapidw)
    _arrow(fig, (65.5, y1), (72.5, y1), colour=C.tof)
    _arrow(fig, (102.5, y1), (109.5, y1), colour=C.tof)
    _arrow(fig, (66, y2), (109.5, y2), colour=C.rapidw)
    _arrow(fig, (137.5, y1), (146.5, y1), colour=C.tof)
    _arrow(fig, (137.5, y2 + 4), (146.5, y1 - 7), 0.12, C.rapidw)
    _arrow(fig, (x[4] + 21, top - 2), (x[4] + 21, top - 9.5), colour=C.fusion)
    pl.text_mm(fig, 72, y2 - 2.0, "elliptical distribution of each path,\ndivided by the overlap of all paths", fontsize=6.7,
               color=C.muted, va="top", linespacing=1.15)
    pl.text_mm(fig, x[2], top - 2.2, "Velocity from the direct waves of\nthe healthy plate, no labels", fontsize=6.7, color=C.muted,
               va="top", linespacing=1.15)
    pl.text_mm(fig, 3, 2.2, f"All panels show measured data of damage D{K + 1}; the path in 1 to 3 is T{a}-T{b}.", fontsize=6.7,
               color=C.muted)
    return fig


# ---------------------------------------------------------------------------------------------
def _legend_above(ax):
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.97), ncol=2, borderaxespad=0, columnspacing=1.2)


def signal_processing():
    sig, p = data.signals(K), echo_path(K)
    d = data.truth()[K]
    t, tau = sig["t"] * 1e6, data.echo_time(d, p) * 1e6
    start = sig["t_min"][p] * 1e6
    a, b = PAIRS[p]
    fig = new_figure(180 * MM, 108 * MM)
    x, w = 16, 112
    axs = [pl.axes_mm(fig, x, y, w, h) for y, h in ((82, 20), (58, 17), (34, 17), (10, 17))]
    unit = 1e3 if np.abs(sig["healthy"][:, p]).max() < 0.5 else 1
    ax = axs[0]
    ax.plot(t, sig["healthy"][:, p] * unit, color=C.rule, lw=1.8, label="Healthy baseline")
    ax.plot(t, sig["damaged"][:, p] * unit, color=C.ink, lw=0.7, label="With damage")
    _legend_above(ax)
    ax = axs[1]
    ax.plot(t, sig["residual"][:, p] * unit, color=C.ink, lw=0.8)
    ratio = np.abs(sig["damaged"][:, p]).max() / np.abs(sig["residual"][:, p]).max()
    ax = axs[2]
    e, n = sig["envelope"][:, p], sig["noise"][:, p]
    g = e.max()
    ax.fill_between(t, 0, n / g, color=C.grid, lw=0, label="Healthy level (95th percentile of 60)")
    ax.plot(t, e / g, color=C.tof, label="Matched-filter envelope")
    _legend_above(ax)
    ax.set_ylim(0, 1.12)
    ax = axs[3]
    ax.plot(t, data.trace(K, 10.0)[:, p], color=C.tof, lw=0.7, label="Time width 10 µs")
    ax.plot(t, data.trace(K, 25.0)[:, p], color=C.tof, lw=1.6, label="Time width 25 µs")
    ax.axhline(0, color=C.rule, lw=0.6)
    _legend_above(ax)
    titles = ("Measured signals", "Difference", "Matched filter", "Echo signal above the healthy mean")
    labels = ("Amplitude\n(arb. units)", "Amplitude\n(arb. units)", "Relative\nenvelope", "log(1 + $z$)\nabove mean")
    for i, ax in enumerate(axs):
        ax.set(xlim=(20, 900), ylabel=labels[i])
        ax.yaxis.set_label_coords(-0.065, 0.5)
        ax.axvspan(20, start, color="#F1F5F9", lw=0, zorder=0)
        ax.axvline(tau, color=C.truth, lw=0.9, ls=(0, (4, 2)), zorder=1)
        pl.panel_label(ax, "abcd"[i], titles[i], right=f"peak {ratio:.0f} times smaller than in a" if i == 1 else "")
        if i < 3:
            ax.set_xticklabels([])
    axs[3].set_xlabel("Time after the start of the excitation (µs)")
    axs[0].annotate("before the\ndirect wave,\nnot used", (22, 0.94), xycoords=("data", "axes fraction"), xytext=(2, 0),
                    textcoords="offset points", va="top", fontsize=6.6, color=C.muted, linespacing=1.1)
    axs[0].annotate("arrival predicted for\nthe true position", (tau, 0.02), xycoords=("data", "axes fraction"),
                    xytext=(28, 0), textcoords="offset points", va="bottom", fontsize=6.8, color=C.truth, linespacing=1.1)

    ax = pl.axes_mm(fig, 139, 58, 38, 38)
    pl.plate_axes(ax, ticks="")
    A, S = TRANSDUCERS[a - 1], TRANSDUCERS[b - 1]
    ax.plot(*np.c_[A, S], color=C.ink, lw=0.9, ls=(0, (4, 2)), zorder=4)
    ax.plot(*np.c_[A, d, S], color=C.scatter, lw=1.2, zorder=4)
    pl.draw_network(ax, size=3.2, active=(a, b))
    pl.mark_truth(ax, d, size=5)
    legs = [np.linalg.norm(A - d), np.linalg.norm(S - d), np.linalg.norm(A - S)]
    pl.panel_label(ax, "e", f"Path T{a}-T{b}, damage D{K + 1}")
    ctx = data.context()
    txt = (f"Direct path {legs[2]:.1f} cm\nVia the damage {legs[0] + legs[1]:.1f} cm\n\n"
           f"Predicted arrival\n$\\tau = t_0 + (d_1 + d_2)\\,/\\,v$\n"
           f"$t_0$ = {ctx['t0'] * 1e6:.1f} µs, $v$ = {ctx['v0']:.0f} m/s\n$\\tau$ = {tau:.0f} µs")
    pl.text_mm(fig, 139, 53, txt, va="top", linespacing=1.45, fontsize=7.2)
    pl.text_mm(fig, 139, 10, "Path with the strongest echo at\nthe predicted time among those\nwith a detour of 8 cm or more.",
               fontsize=6.7, color=C.muted, linespacing=1.2)
    return fig


# ---------------------------------------------------------------------------------------------
def reconstruction():
    p = strongest_path(K)
    a, b = PAIRS[p]
    d, t = data.truth()[K], data.context()["t"] * 1e6
    fig = new_figure(180 * MM, 122 * MM)
    s, xs, ys = 44, (13, 70, 126), (66, 9)
    lz, tau = data.trace(K, 25.0)[:, p], data.echo_time(d, p) * 1e6
    start = data.context()["t_min"][p] * 1e6

    ax = pl.axes_mm(fig, xs[0], ys[0], s, s)
    ax.axvspan(20, start, color="#F1F5F9", lw=0)
    ax.axvspan(tau - 25, tau + 25, color=C.truth, alpha=0.12, lw=0)
    ax.plot(t, lz, color=C.tof, lw=1.6)
    ax.axvline(tau, color=C.truth, lw=0.9, ls=(0, (4, 2)))
    ax.axhline(0, color=C.rule, lw=0.6)
    ax.set(xlim=(20, 900), xlabel="Time (µs)", ylabel="Echo signal above the healthy mean")
    ax.annotate("arrival predicted\nfor the true position,\n±25 µs", (tau + 25, 0.97), xycoords=("data", "axes fraction"),
                xytext=(3, 0), textcoords="offset points", va="top", fontsize=6.8, color=C.truth)
    pl.panel_label(ax, "a", f"Echo signal of path T{a}-T{b}")

    maps = (("b", "One path: band of equal travel time", data.path_maps(K, 25.0, 200)[p], "tof", None),
            ("c", "TOF score, 36 paths", data.tof_map(K, n=200), "tof", data.grid_peak(K, 0.0)),
            ("d", "RAPID-W score", data.rapidw_map(K, 200), "rapidw", data.grid_peak(K, 1.0)),
            ("e", "Fused score", data.fused_map(K, n=200), "fusion", data.grid_peak(K)))
    for i, (letter, title, m, q, est) in enumerate(maps, 1):
        ax = pl.axes_mm(fig, xs[i % 3], ys[i // 3], s, s)
        pl.plate_axes(ax, ticks=("x" if i > 2 else "") + ("y" if i % 3 == 0 else ""))
        if i <= 2:
            ax.set_xticks([])
        im = pl.draw_map(ax, m, q)
        act = (a, b) if i == 1 else ()
        pl.draw_network(ax, size=3.4, active=act)
        note = ""
        if i == 1:
            pl.draw_path(ax, p, color=C.ink, lw=0.8, ls=(0, (4, 2)))
        pl.mark_truth(ax, d)
        if est is not None:
            pl.mark_estimate(ax, est)
            note = f"error {np.linalg.norm(est - d):.1f} cm"
        pl.panel_label(ax, letter, title, right=note)
        cax = ax.inset_axes((1.025, 0, 0.03, 1))
        cb = fig.colorbar(im, cax=cax, ticks=MultipleLocator(0.5 if i == 1 else 1))
        cb.outline.set(linewidth=0.4, edgecolor=C.rule)
        cb.ax.tick_params(length=1.5, width=0.4, pad=1.5, labelsize=6.6)

    ax = pl.axes_mm(fig, xs[2], ys[1], s, s)
    pl.plate_axes(ax, ticks="x")
    pl.draw_map(ax, data.fused_map(K, sigma_us=10.0, n=200), "neutral", vmax=5)
    X = data.filter_states(K)["steps"][-1, -1]
    ax.plot(*X.T, ".", ms=1.6, mew=0, color=C.fusion, alpha=0.5, zorder=5, rasterized=True)
    pl.draw_network(ax, size=3.4)
    pl.mark_truth(ax, d)
    est = data.estimates()[K]
    pl.mark_estimate(ax, est)
    pl.panel_label(ax, "f", "Particle filter", right=f"error {np.linalg.norm(est - d):.1f} cm")
    fig.legend(handles=pl.handles("actuator", "sensor", "truth", "estimate", "particles"), loc="lower left", ncol=5,
               bbox_to_anchor=(12 / 180, 116.2 / 122), borderaxespad=0, columnspacing=1.6, handletextpad=0.3)
    pl.text_mm(fig, 170, 117.2, f"Damage D{K + 1}, scores in standard deviations over the plate", fontsize=6.8, color=C.muted,
               ha="right")
    return fig


# ---------------------------------------------------------------------------------------------
def particle_filter():
    f, d = data.filter_states(K), data.truth()[K]
    clouds = [f["before"][0]] + [f["steps"][i, -1] for i in range(5)]
    sig = f["sigma_us"]
    fig = new_figure(180 * MM, 101 * MM)
    s = 26.5
    for i, X in enumerate(clouds):
        x = 5 + i * (s + 2.6)
        ax = pl.axes_mm(fig, x, 65, s, s)
        pl.plate_axes(ax, ticks="")
        if i:
            pl.draw_map(ax, data.fused_map(K, sigma_us=float(sig[i - 1])), "neutral", vmin=-2, vmax=6.5)
        ax.plot(*X.T, ".", ms=1.0, mew=0, color=C.fusion, alpha=0.55, zorder=5, rasterized=True)
        pl.draw_network(ax, size=2.2)
        pl.mark_truth(ax, d, size=4.4)
        if i:
            pl.mark_estimate(ax, np.median(X, 0), size=5)
        pl.text_mm(fig, x, 93.0, "Start" if i == 0 else f"Stage {i}", fontweight="bold")
        pl.text_mm(fig, x + s, 93.0, "uniform" if i == 0 else f"±{sig[i - 1]:.0f} µs", ha="right", color=C.muted)
    pl.text_mm(fig, 5, 97.3, "a", fontweight="bold", fontsize=8.6)
    pl.text_mm(fig, 9, 97.3, f"4000 particles of the fused filter for damage D{K + 1}, after the moves of each stage; grey: fused score "
               "at the time width of the stage")
    # every recorded state: start, and per stage the resampled cloud and four moves
    states = [f["before"][0]] + [X for st in f["steps"] for X in st]
    n = np.arange(len(states))
    sp = [data.spread(X) for X in states]
    er = [np.linalg.norm(np.median(X, 0) - d) for X in states]
    panels = (("b", "Size of the cloud (cm)", sp, C.fusion), ("c", "Error of the cloud median (cm)", er, C.estimate))
    for j, (letter, label, y, colour) in enumerate(panels):
        ax = pl.axes_mm(fig, 15 + 60 * j, 14, 44, 38)
        for i in range(5):
            ax.axvspan(0.5 + 5 * i, 5.5 + 5 * i, color="#F1F5F9" if i % 2 == 0 else "white", lw=0)
            ax.text(3 + 5 * i, 1.01, f"{sig[i]:.0f}", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=6.8, color=C.muted)
        ax.plot(n, y, color=colour, lw=1.0, zorder=3)
        rs = [1 + 5 * i for i in range(5)]
        ax.plot(n, y, "o", ms=2.6, color=colour, mec="white", mew=0.4, zorder=4)
        ax.plot(rs, np.array(y)[rs], "D", ms=3.4, color="white", mec=colour, mew=0.9, zorder=5)
        ax.set(xlim=(-0.6, 25.6), ylim=(0, max(y) * 1.08), xticks=[0, 5, 10, 15, 20, 25], xlabel="Recorded state", ylabel=label)
        pl.panel_label(ax, letter, "Time width (µs)", dy=12)
    ax = pl.axes_mm(fig, 135, 14, 42, 38)
    allf = [data.filter_states(k) for k in range(28)]
    S = np.array([[data.spread(g["before"][0])] + [data.spread(st[-1]) for st in g["steps"]] for g in allf])
    ax.plot(range(6), S.T, color=C.rule, lw=0.5, alpha=0.8)
    ax.plot(range(6), np.median(S, 0), color=C.ink, lw=1.6)
    ax.plot(range(6), S[K], color=C.fusion, lw=1.6)
    ax.annotate("median", (1, np.median(S, 0)[1]), xytext=(4, 5), textcoords="offset points", fontsize=7)
    ax.annotate(f"D{K + 1}", (2, S[K, 2]), xytext=(-4, -8), textcoords="offset points", fontsize=7, ha="right", color=C.fusion)
    ax.set(xlim=(0, 5), ylim=(0, 25), xticks=range(6), xlabel="Stage", ylabel="Size of the cloud (cm)")
    ax.set_xticklabels(["start", *"12345"])
    pl.panel_label(ax, "d", "All 28 damages", dy=12)
    pl.text_mm(fig, 15, 2.6, "Diamonds: cloud right after resampling. Dots: after each of the four moves that follow.", color=C.muted,
               fontsize=6.8)
    return fig
