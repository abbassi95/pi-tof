"""Figure of the frequency test: results/frequencies.png (after run_frequency.py and velocity_scan.py)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES = Path(__file__).parent / "results"
FREQS = (40, 60, 80, 100, 120)
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e", "#06204a")
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def load(name):
    return json.loads((RES / name).read_text())


def main():
    refit = {f: load(f"freq_{f}.json") for f in FREQS}
    keep40 = {f: (refit[40] if f == 40 else load(f"freq_{f}_v40.json")) for f in FREQS}
    scan = {f: load(f"vscan_{f}.json") for f in FREQS}
    best = {f: min(scan[f]["rows"], key=lambda r: r["fusion_mean_cm"]) for f in FREQS}

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1.1, 1, 1.1]})
    x = np.array(FREQS)

    ax = axes[0]
    series = (
        ("RAPID-W alone", [refit[f]["rapidw_obs"]["mean_cm"] for f in FREQS], ORANGE, "-", "o"),
        ("PF fusion, velocity refitted", [refit[f]["pf_fusion"]["mean_cm"] for f in FREQS], BLUE, "-", "o"),
        ("PF fusion, 40 kHz velocity kept", [keep40[f]["pf_fusion"]["mean_cm"] for f in FREQS], AQUA, "-", "s"),
        ("Grid fusion, best velocity\n(chosen with the true positions)", [best[f]["fusion_mean_cm"] for f in FREQS],
         INK2, "--", "^"),
    )
    for label, y, c, ls, m in series:
        ax.plot(x, y, ls, color=c, lw=2, marker=m, ms=7, mec="white", mew=1.5, label=label)
    ax.set_xticks(x)
    ax.set_xlabel("Excitation frequency (kHz)")
    ax.set_ylabel("Mean localisation error, 28 damages (cm)")
    ax.set_ylim(0, 27)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("a  Error with the 40 kHz settings frozen", loc="left", fontsize=10, color=INK)

    ax = axes[1]
    ax.plot(x, [refit[f]["velocity"]["v0"] for f in FREQS], "-", color=BLUE, lw=2, marker="o", ms=7, mec="white",
            mew=1.5, label="Refit on direct-wave peaks (no labels)")
    ax.plot(x, [best[f]["v0"] for f in FREQS], "--", color=INK2, lw=2, marker="^", ms=7, mec="white", mew=1.5,
            label="Best for the echoes (true positions)")
    ax.axhline(refit[40]["velocity"]["v0"], color=AQUA, lw=1.5, label="40 kHz value, 1166 m/s")
    ax.set_xticks(x)
    ax.set_xlabel("Excitation frequency (kHz)")
    ax.set_ylabel("Isotropic group velocity (m/s)")
    ax.set_ylim(800, 2000)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("b  Velocity used for the echo times", loc="left", fontsize=10, color=INK)

    ax = axes[2]
    for f, c in zip(FREQS, SEQ):
        v = np.array([r["v0"] for r in scan[f]["rows"]])
        e = np.array([r["fusion_mean_cm"] for r in scan[f]["rows"]])
        ax.plot(v, e, color=c, lw=1.6, label=f"{f} kHz")
        i = int(np.argmin(np.abs(v - scan[f]["fitted_v0"])))
        if 800 <= v[i] <= 1800:
            ax.plot(v[i], e[i], "o", color=c, ms=7, mec="white", mew=1.5, zorder=5)
        else:
            ax.annotate(f"{f} kHz refit: {v[i]:.0f} m/s,\n{e[i]:.1f} cm (off the axis)", (810, 1.0),
                        ha="left", va="bottom", fontsize=8, color=INK2)
    ax.legend(frameon=False, fontsize=8, loc="lower right", title="Frequency", title_fontsize=8)
    ax.set_xlim(800, 1800)
    ax.set_ylim(0, 27)
    ax.set_xlabel("Isotropic group velocity (m/s), t0 from the refit")
    ax.set_ylabel("Mean error of the grid fusion (cm)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_title("c  Error against velocity (dots: refitted value)", loc="left", fontsize=10, color=INK)

    fig.suptitle("Localisation at 40 to 120 kHz with the settings chosen at 40 kHz (fusion share 0.2, "
                 "time width 25 us, OBS baseline)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(RES / "frequencies.png", dpi=200)
    print("saved", RES / "frequencies.png")


if __name__ == "__main__":
    main()
