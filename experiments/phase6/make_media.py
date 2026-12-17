"""Figures and GIFs that explain the method and show the results of Phases 5 and 6.

Outputs in media/:
  fig1_method.png          from one path to the fused map and the particle filter (damage D10)
  fig2_results.png         errors of all methods, effect of the RAPID-W share, true vs estimated positions
  fig3_gallery.png         particle cloud and estimate for all 28 damages
  gif1_bands.gif           the time-of-flight map builds up path by path, then the time width narrows
  gif2_particle_filter.gif the hypotheses converge on the fused map
  gif3_fusion_share.gif    the fused map from timing only to RAPID-W only
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "phase5"))
import particle_filter as pf  # noqa: E402
import pf_fusion as F  # noqa: E402
from common import load_z, true_cm  # noqa: E402
from rapidw.geometry import OGW_PAIRS, OGW_TRANSDUCERS  # noqa: E402

OUT = HERE / "media"
RES = HERE / "results"
P5 = HERE.parent / "phase5" / "results"
P4 = HERE.parent / "phase4" / "results"

BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
GREY = LinearSegmentedColormap.from_list("grey", ["#ffffff", "#e9e9e9", "#bdbdbd", "#8a8a8a"])
plt.rcParams.update({
    "font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 9.5, "axes.titlecolor": INK, "legend.frameon": False, "savefig.facecolor": SURF})
TR = np.array(OGW_TRANSDUCERS, float)
N_GRID = 100
GC = (np.arange(N_GRID) + 0.5) * 50 / N_GRID  # cell centres in cm
EXTENT = (0, 50, 0, 50)
K_EXAMPLE = 9  # D10, the damage with the median error of the Phase 5 filter


# ---------------------------------------------------------------------------------------------
# helpers

def plate(ax, ticks=True, labels=True):
    ax.add_patch(plt.Rectangle((0, 0), 50, 50, fill=False, ec=INK2, lw=0.8, zorder=3))
    ax.plot(TR[:, 0], TR[:, 1], "s", ms=4.2, color=INK, mec=SURF, mew=0.6, zorder=4)
    ax.set_xlim(-2, 52)
    ax.set_ylim(-2, 52)
    ax.set_aspect("equal")
    if ticks:
        ax.set_xticks([0, 25, 50])
        ax.set_yticks([0, 25, 50])
        if labels:
            ax.set_xlabel("x (cm)")
            ax.set_ylabel("y (cm)")
    else:
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)


def mark_truth(ax, xy, ms=12):
    ax.plot(*xy, "+", ms=ms, mew=2.4, color=SURF, zorder=6)
    ax.plot(*xy, "+", ms=ms - 2, mew=1.8, color=ORANGE, zorder=7)


def mark_est(ax, xy, ms=9):
    ax.plot(*xy, "x", ms=ms, mew=2.6, color=SURF, zorder=6)
    ax.plot(*xy, "x", ms=ms - 1, mew=1.8, color=INK, zorder=7)


def letter(ax, s):
    ax.text(-0.2, 1.0, s, transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK,
            ha="left", va="bottom")


def show_map(ax, M, cmap=SEQ):
    ax.imshow(M.T, origin="lower", extent=EXTENT, cmap=cmap, interpolation="bilinear", zorder=1)


def unit(M):
    return (M - M.min()) / (M.max() - M.min() + 1e-12)


def grid_points():
    X, Y = np.meshgrid(GC, GC, indexing="ij")
    return np.stack([X.ravel(), Y.ravel()], 1) / 100.0


class Gif:
    """Collect matplotlib frames and write one GIF with a shared palette (no flicker)."""

    def __init__(self, fps):
        self.ms = int(round(1000 / fps))
        self.frames = []
        self.hold = []

    def grab(self, fig, hold=1):
        fig.set_dpi(140)
        fig.canvas.draw()
        self.frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        self.hold.append(hold)

    def save(self, path):
        from PIL import Image

        from matplotlib.colors import to_rgb

        keys = [np.round(np.array(to_rgb(c)) * 255).astype(int) for c in (ORANGE, YELLOW, BLUE, INK, SURF, INK2)]
        sample = np.concatenate([f[::2, ::2].reshape(-1, 3) for f in self.frames[:: max(1, len(self.frames) // 16)]])
        rest = Image.fromarray(sample[None]).quantize(256 - len(keys), method=Image.Quantize.MEDIANCUT)
        colours = [int(v) for c in keys for v in c] + rest.getpalette()[: 3 * (256 - len(keys))]
        pal = Image.new("P", (1, 1))
        pal.putpalette(colours)
        imgs = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in self.frames]
        imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=[self.ms * h for h in self.hold],
                     loop=0, optimize=True)


# ---------------------------------------------------------------------------------------------
# data

class Data:
    def __init__(self):
        self.ctx = F.context()
        self.z, self.t, self.t_min = load_z()
        self.truth = true_cm()
        self.P = grid_points()
        self.th0 = np.zeros((len(self.P), 5))
        self.tau = pf.arrival_times(self.P, self.th0, self.ctx["t0"], self.ctx["v0"])[..., 0]  # (N, 36)

    def path_maps(self, k, sigma_us):
        """Contribution of every path to the TOF score on the grid: (36, n, n)."""
        lz = pf.stage_trace(self.z[k], sigma_us, self.ctx["zh"], "mean")
        n = lz.shape[0]
        f = np.clip((self.tau - pf.T_OFF) * pf.FS, 0, n - 1.001)
        i = np.floor(f).astype(int)
        w = f - i
        p = np.arange(36)[None]
        val = ((1 - w) * lz[i, p] + w * lz[i + 1, p]) * (self.tau >= self.t_min[None])
        return val.T.reshape(36, N_GRID, N_GRID)

    def fused(self, k, sigma_us, a=0.2):
        sc = F.fused_scorer(self.ctx, k, a=a)
        return sc(self.P, self.th0, sigma_us).reshape(N_GRID, N_GRID)

    def rapidw(self, k):
        R = self.ctx["R"][k]
        return F.bilinear((R - R.mean()) / R.std(), self.P).reshape(N_GRID, N_GRID)


def argmax_cm(M):
    i, j = np.unravel_index(np.argmax(M), M.shape)
    return np.array([GC[i], GC[j]])


# ---------------------------------------------------------------------------------------------
# figure 1: method

def fig_method(D):
    k = K_EXAMPLE
    truth = D.truth[k]
    B = D.path_maps(k, 25.0)
    tau_true = pf.arrival_times(truth[None] / 100, np.zeros((1, 5)), D.ctx["t0"], D.ctx["v0"])[0, :, 0]
    lz = pf.stage_trace(D.z[k], 25.0, D.ctx["zh"], "mean")
    # path used for the illustration: the one with the strongest signal at the true echo time
    p = int(np.argmax([np.interp(tau_true[q], D.t, lz[:, q]) for q in range(36)]))
    a_i, s_i = OGW_PAIRS[p]
    S = B.sum(0)
    R = D.rapidw(k)
    Fm = D.fused(k, 25.0)
    parts = np.load(RES / "pf_fusion_a0.2_fixed_particles.npz")[f"D{k + 1}"] * 100

    fig = plt.figure(figsize=(12, 7.6))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.28)

    ax = fig.add_subplot(gs[0, 0])
    letter(ax, "a")
    ax.axvspan(D.t[0] * 1e3, D.t_min[p] * 1e3, color=GRID, lw=0, zorder=0)
    ax.plot(D.t * 1e3, lz[:, p], color=INK, lw=1.3)
    sd = 25e-3
    ax.axvspan(tau_true[p] * 1e3 - sd, tau_true[p] * 1e3 + sd, color=BLUE, alpha=0.18, lw=0)
    ax.axvline(tau_true[p] * 1e3, color=BLUE, lw=1.8)
    ax.text(D.t[0] * 1e3 + 0.015, ax.get_ylim()[1] * 0.55, "not\nused", fontsize=7.5,
            color=INK2, va="top")
    ax.text(tau_true[p] * 1e3 + 0.06, ax.get_ylim()[1] * 0.97, "expected echo time\nfor the true position\n"
            "(+/- 25 us)", fontsize=7.5, color=BLUE, va="top")
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("echo signal above healthy level")
    ax.set_title(f"One path (T{a_i}-T{s_i}): signal change over time")
    ax.grid(axis="y", color=GRID, lw=0.6)

    ax = fig.add_subplot(gs[0, 1])
    letter(ax, "b")
    show_map(ax, unit(B[p]))
    plate(ax)
    ax.plot(*TR[[a_i - 1, s_i - 1]].T, color=INK2, lw=0.8, ls="--", zorder=3)
    for q in (a_i, s_i):
        ax.plot(*TR[q - 1], "s", ms=6.5, color=YELLOW, mec=INK, mew=0.8, zorder=5)
    mark_truth(ax, truth)
    ax.set_title("Same path on the plate: every point whose\necho time fits the signal (an ellipse band)")

    ax = fig.add_subplot(gs[0, 2])
    letter(ax, "c")
    show_map(ax, unit(S))
    plate(ax)
    mark_truth(ax, truth)
    mark_est(ax, argmax_cm(S))
    ax.set_title(f"Time of flight: all 36 bands added\nerror {np.linalg.norm(argmax_cm(S) - truth):.1f} cm")

    ax = fig.add_subplot(gs[1, 0])
    letter(ax, "d")
    show_map(ax, unit(R))
    plate(ax)
    mark_truth(ax, truth)
    mark_est(ax, argmax_cm(R))
    ax.set_title(f"RAPID-W: paths whose signal changed\nerror {np.linalg.norm(argmax_cm(R) - truth):.1f} cm")

    ax = fig.add_subplot(gs[1, 1])
    letter(ax, "e")
    show_map(ax, unit(Fm))
    plate(ax)
    mark_truth(ax, truth)
    mark_est(ax, argmax_cm(Fm))
    ax.set_title(f"Fusion: 0.8 x time of flight + 0.2 x RAPID-W\nerror {np.linalg.norm(argmax_cm(Fm) - truth):.1f} cm")

    ax = fig.add_subplot(gs[1, 2])
    letter(ax, "f")
    show_map(ax, unit(D.fused(k, 10.0)), GREY)
    plate(ax)
    ax.plot(parts[:, 0], parts[:, 1], ".", ms=2, color=BLUE, alpha=0.5, zorder=5)
    est = np.median(parts, 0)
    mark_truth(ax, truth)
    mark_est(ax, est)
    ax.set_title(f"Particle filter on the fused map: final\nhypotheses (blue), error {np.linalg.norm(est - truth):.1f} cm")

    h = [plt.Line2D([], [], ls="", marker="s", color=INK, ms=5), plt.Line2D([], [], ls="", marker="+", color=ORANGE,
                                                                            ms=10, mew=2),
         plt.Line2D([], [], ls="", marker="x", color=INK, ms=8, mew=2)]
    fig.legend(h, ["transducer", "true damage", "estimate"], loc="lower center", ncol=3,
               fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"How the localisation works, damage D{k + 1} (dark = high score)", fontsize=12, color=INK, y=0.985)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.1)
    fig.savefig(OUT / "fig1_method.png", dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# figure 2: results

def fig_results(D):
    s4 = json.loads((P4 / "summary.json").read_text())
    fs = json.loads((RES / "fusion_summary.json").read_text())
    p5 = json.loads((P5 / "pf_mean_w0.25_fixed.json").read_text())
    pf6 = json.loads((RES / "pf_fusion_a0.2_fixed.json").read_text())
    methods = [
        ("RAPID-W", np.array(fs["loo"]["RAPID-W only (a = 1)"]["loo_errors_cm"]), INK2),
        ("Thesis TOF method", np.array(s4["thesis_corrected"]["per_damage_cm"]), YELLOW),
        ("TOF map (Phase 4)", np.array(s4["main"]["M0"]["per_damage_cm"]), VIOLET),
        ("Particle filter, TOF only", np.array([r["err_median_est"] for r in p5["rows"]]), AQUA),
        ("Particle filter, TOF + RAPID-W", np.array([r["err_cm"] for r in pf6["rows"]]), BLUE),
    ]
    fig = plt.figure(figsize=(14, 5.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1, 0.9], wspace=0.32)

    ax = fig.add_subplot(gs[0, 0])
    letter(ax, "a")
    rng = np.random.default_rng(0)
    for i, (name, e, c) in enumerate(methods):
        y = i + rng.uniform(-0.17, 0.17, len(e))
        ax.scatter(np.minimum(e, 30), y, s=24, color=c, ec=SURF, lw=0.6, zorder=3)
        ax.plot([e.mean()] * 2, [i - 0.32, i + 0.32], color=INK, lw=2.2, zorder=4)
        ax.plot([np.median(e)] * 2, [i - 0.32, i + 0.32], color=INK, lw=1.1, ls=(0, (2, 1.5)), zorder=4)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([f"{m[0]}\nmean {m[1].mean():.1f}, median {np.median(m[1]):.1f} cm, "
                        f"{(m[1] <= 3).sum()}/28 within 3 cm" for m in methods], fontsize=8)
    ax.set_xlim(0, 30)
    ax.set_ylim(-0.6, len(methods) - 0.3)
    ax.set_xlabel("localisation error (cm); larger values drawn at 30")
    ax.set_title("Error per damage (solid line mean, dashed median)")
    ax.grid(axis="x", color=GRID, lw=0.6)

    ax = fig.add_subplot(gs[0, 1])
    letter(ax, "b")
    curve = [c for c in fs["alpha_curves"] if c["rapidw_baseline"] == "obs" and c["sigma_us"] == 25
             and c["w_edge"] == 0.0]
    a = np.array([c["a"] for c in curve])
    ax.plot(a, [c["mean_cm"] for c in curve], "-o", color=BLUE, lw=2, ms=5, mec=SURF, label="mean")
    ax.plot(a, [c["median_cm"] for c in curve], "--o", color=ORANGE, lw=2, ms=5, mec=SURF, label="median")
    ax.axvline(0.2, color=INK2, lw=0.8, ls=":")
    ax.text(0.23, 7.0, "share chosen by\nleaving one damage\nout (27 of 28 folds)", fontsize=7.8, color=INK2)
    ax.text(0.0, 9.6, "TOF only", fontsize=7.8, color=INK2, ha="left")
    ax.text(1.0, 9.6, "RAPID-W only", fontsize=7.8, color=INK2, ha="right")
    ax.set_ylim(1.5, 10)
    ax.set_xlabel("share of RAPID-W in the fused map")
    ax.set_ylabel("error over 28 damages (cm)")
    ax.set_title("Grid map: error against the RAPID-W share")
    ax.grid(color=GRID, lw=0.6)
    ax.legend(loc="lower right", fontsize=8)

    ax = fig.add_subplot(gs[0, 2])
    letter(ax, "c")
    plate(ax)
    est = np.array([r["est_cm"] for r in pf6["rows"]])
    for k in range(28):
        ax.annotate("", est[k], D.truth[k], arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 0.9,
                                                       "mutation_scale": 7, "shrinkA": 0, "shrinkB": 0})
    ax.scatter(*D.truth.T, s=18, color=ORANGE, ec=SURF, lw=0.6, zorder=5, label="true position")
    ax.plot([], [], color=INK, lw=0.9, label="to the estimate")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8)
    ax.set_title("Fused particle filter: true position\nand estimate for each damage")

    fig.suptitle("Localisation results on the 28 damages of the OGW plate (40 kHz)", fontsize=12, color=INK, y=0.99)
    fig.subplots_adjust(left=0.19, right=0.98, top=0.86, bottom=0.17)
    fig.savefig(OUT / "fig2_results.png", dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# figure 3: gallery

def fig_gallery(D):
    pf6 = json.loads((RES / "pf_fusion_a0.2_fixed.json").read_text())
    parts = np.load(RES / "pf_fusion_a0.2_fixed_particles.npz")
    fig, axs = plt.subplots(4, 7, figsize=(13, 8.2))
    for k, ax in enumerate(axs.ravel()):
        plate(ax, ticks=False)
        X = parts[f"D{k + 1}"] * 100
        ax.plot(X[:, 0], X[:, 1], ".", ms=1.4, color=BLUE, alpha=0.45, zorder=5)
        r = pf6["rows"][k]
        mark_truth(ax, D.truth[k], ms=10)
        mark_est(ax, r["est_cm"], ms=8)
        ax.set_title(f"D{k + 1}: {r['err_cm']:.1f} cm", fontsize=9,
                     color=INK if r["err_cm"] <= 5 else ORANGE)
    h = [plt.Line2D([], [], ls="", marker="o", color=BLUE, ms=4),
         plt.Line2D([], [], ls="", marker="+", color=ORANGE, ms=10, mew=2),
         plt.Line2D([], [], ls="", marker="x", color=INK, ms=8, mew=2)]
    fig.legend(h, ["final hypotheses of the particle filter", "true damage", "estimate (median of the hypotheses)"],
               loc="lower center", ncol=3, fontsize=9)
    fig.suptitle("Fused particle filter on every damage (titles: error; orange when above 5 cm)", fontsize=12,
                 color=INK)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.06, hspace=0.25, wspace=0.05)
    fig.savefig(OUT / "fig3_gallery.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# GIF 1: bands adding up, then the time width narrowing

def gif_bands(D):
    k = K_EXAMPLE
    truth = D.truth[k]
    gif = Gif(fps=4)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4.9))
    fig.subplots_adjust(left=0.04, right=0.98, top=0.8, bottom=0.07, wspace=0.08)

    def draw(Bp, Ssum, p, sig, note):
        for ax in (a1, a2):
            ax.clear()
        show_map(a1, unit(Bp))
        plate(a1, ticks=False)
        if p is not None:
            a_i, s_i = OGW_PAIRS[p]
            for q in (a_i, s_i):
                a1.plot(*TR[q - 1], "s", ms=7, color=YELLOW, mec=INK, mew=0.8, zorder=5)
            a1.set_title(f"Path T{a_i}-T{s_i}: one ellipse band", fontsize=10)
        else:
            a1.set_title("One path (T1-T7)", fontsize=10)
        mark_truth(a1, truth)
        show_map(a2, unit(Ssum))
        plate(a2, ticks=False)
        mark_truth(a2, truth)
        est = argmax_cm(Ssum)
        mark_est(a2, est)
        a2.set_title(f"Sum of the bands so far, best point {np.linalg.norm(est - truth):.1f} cm off", fontsize=10)
        fig.suptitle(f"Time-of-flight map, damage D{k + 1}: {note}\ntime width +/- {sig:.0f} us", fontsize=11,
                     color=INK)

    B = D.path_maps(k, 25.0)
    for p in range(36):
        draw(B[p], B[:p + 1].sum(0), p, 25, f"adding path {p + 1} of 36")
        gif.grab(fig, hold=4 if p == 35 else 1)
    for sig in (60, 40, 25, 15, 10, 6):
        Bs = D.path_maps(k, sig)
        draw(Bs[0], Bs.sum(0), None, sig, "narrower time width = thinner bands")
        gif.grab(fig, hold=3)
    plt.close(fig)
    gif.save(OUT / "gif1_bands.gif")


# ---------------------------------------------------------------------------------------------
# GIF 2: particle filter on the fused map

def gif_filter(D):
    k = K_EXAMPLE
    truth = D.truth[k]
    steps = []
    sc = F.fused_scorer(D.ctx, k)
    r = pf.run(D.ctx["z"][k], D.ctx["t_min"], D.ctx["t0"], D.ctx["v0"], seed=k, fix_velocity=True, scorer=sc,
               on_step=lambda st, sig, X: steps.append((st, sig, X * 100)))
    rng = np.random.default_rng(1)
    X0 = rng.uniform(1, 49, (4000, 2))
    frames = [(-1, None, X0)] + steps
    bg = {sig: unit(D.fused(k, sig)) for sig in pf.SIGMAS_US}
    spread = [float(np.sqrt(np.trace(np.cov(X.T)))) for _, _, X in frames]

    gif = Gif(fps=3)
    fig = plt.figure(figsize=(10, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1], wspace=0.28)
    a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    fig.subplots_adjust(left=0.04, right=0.97, top=0.8, bottom=0.12)
    for i, (st, sig, X) in enumerate(frames):
        a1.clear()
        a2.clear()
        if sig is not None:
            show_map(a1, bg[sig], GREY)
        plate(a1, ticks=False)
        a1.plot(X[:, 0], X[:, 1], ".", ms=1.6, color=BLUE, alpha=0.35, zorder=5)
        mark_truth(a1, truth)
        if i == len(frames) - 1:
            mark_est(a1, np.median(X, 0))
            a1.set_title(f"Estimate {np.linalg.norm(np.median(X, 0) - truth):.1f} cm from the damage", fontsize=10)
        else:
            a1.set_title("4000 hypotheses (blue), fused score in grey", fontsize=10)
        a2.plot(range(i + 1), spread[:i + 1], "-o", color=BLUE, ms=3.5, lw=1.8, mec=SURF)
        for s in range(len(pf.SIGMAS_US)):
            a2.axvline(1 + 5 * s, color=GRID, lw=1, zorder=0)
            a2.text(1 + 5 * s + 0.2, 33, f"{pf.SIGMAS_US[s]:.0f} us", fontsize=7.5, color=INK2)
        a2.set_xlim(-0.5, len(frames) - 0.5)
        a2.set_ylim(0, 36)
        a2.set_xlabel("step (keep the good hypotheses, then move them a little)")
        a2.set_ylabel("size of the hypothesis cloud (cm)")
        a2.set_title("The cloud shrinks as the time width narrows", fontsize=10)
        a2.grid(axis="y", color=GRID, lw=0.6)
        head = "start: hypotheses spread over the plate" if st < 0 else \
            f"stage {st + 1} of 5, time width +/- {sig:.0f} us"
        fig.suptitle(f"Particle filter on the fused map, damage D{k + 1}\n{head}", fontsize=11, color=INK)
        gif.grab(fig, hold=6 if i in (0, len(frames) - 1) else 1)
    plt.close(fig)
    gif.save(OUT / "gif2_particle_filter.gif")
    return r


# ---------------------------------------------------------------------------------------------
# GIF 3: fusion share

def gif_fusion(D):
    k = K_EXAMPLE
    truth = D.truth[k]
    fs = json.loads((RES / "fusion_summary.json").read_text())
    curve = [c for c in fs["alpha_curves"] if c["rapidw_baseline"] == "obs" and c["sigma_us"] == 25
             and c["w_edge"] == 0.0]
    shares = np.round(np.linspace(0, 1, 21), 2)
    maps = {a: D.fused(k, 25.0, a=a) for a in shares}
    errs = np.array([np.linalg.norm(argmax_cm(maps[a]) - truth) for a in shares])
    order = list(range(len(shares))) + list(range(len(shares) - 2, 0, -1))
    gif = Gif(fps=5)
    fig = plt.figure(figsize=(10, 5.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.05], wspace=0.3)
    a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    fig.subplots_adjust(left=0.04, right=0.97, top=0.82, bottom=0.12)
    for j in order:
        a = shares[j]
        a1.clear()
        a2.clear()
        show_map(a1, unit(maps[a]))
        plate(a1, ticks=False)
        mark_truth(a1, truth)
        mark_est(a1, argmax_cm(maps[a]))
        a1.set_title(f"D{k + 1}: best point {errs[j]:.1f} cm off", fontsize=10)
        a2.plot([c["a"] for c in curve], [c["mean_cm"] for c in curve], "-", color=BLUE, lw=2,
                label="mean error, all 28 damages")
        a2.plot(shares, errs, "-", color=INK2, lw=1.2, label=f"error, damage D{k + 1}")
        a2.axvline(a, color=ORANGE, lw=1.5)
        a2.plot(a, np.interp(a, [c["a"] for c in curve], [c["mean_cm"] for c in curve]), "o", color=BLUE,
                ms=7, mec=SURF)
        a2.set_xlim(-0.02, 1.02)
        a2.set_ylim(0, 12)
        a2.set_xlabel("share of RAPID-W (0 = TOF only, 1 = RAPID-W only)")
        a2.set_ylabel("error (cm)")
        a2.grid(color=GRID, lw=0.6)
        a2.legend(loc="upper left", fontsize=8)
        fig.suptitle(f"Fused map = {1 - a:.2f} x time of flight + {a:.2f} x RAPID-W", fontsize=11.5, color=INK)
        gif.grab(fig, hold=5 if a in (0.0, 0.2, 1.0) else 1)
    plt.close(fig)
    gif.save(OUT / "gif3_fusion_share.gif")


def main():
    OUT.mkdir(exist_ok=True)
    D = Data()
    for name, fn in (("fig1", fig_method), ("fig2", fig_results), ("fig3", fig_gallery), ("gif1", gif_bands),
                     ("gif2", gif_filter), ("gif3", gif_fusion)):
        if len(sys.argv) > 1 and name not in sys.argv[1:]:
            continue
        fn(D)
        print("done", name, flush=True)


if __name__ == "__main__":
    main()
