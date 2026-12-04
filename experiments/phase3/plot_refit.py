"""Figure for the velocity refit (Phase 3, option B): v(phi) of Phase 2 against the refits B1 and B2."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from phase3_echo import p2  # noqa: E402

res = Path(__file__).parent / "results"
s = json.loads((res / "summary_refit.json").read_text())
old = np.load(res / "velocity_models.npz")
new = np.load(res / "velocity_models_refit.npz")
g = np.degrees(new["grid"])
t, d, phi = p2.load_data()
flag = np.array([list(pr) in s["consistency_check"]["flagged"] for pr in p2.PAIRS])

fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained", sharey=True)
for ax, b in zip(axes, ("B1", "B2")):
    t0 = float(new[f"{b}_t0_M2"])
    v_app = d / (t - t0)
    ax.axvspan(0, 47, color="0.92")
    ax.axvspan(133, 180, color="0.92", label="no direct-wave pair")
    ax.plot(g, old["v_M2"], c="tab:blue", ls="--", lw=1.2, label="M2, Phase 2 (outlier component)")
    ax.plot(g, old["v_M3"], c="tab:orange", ls="--", lw=1.2, label="M3, Phase 2")
    ax.plot(g, new[f"{b}_v_M2"], c="tab:blue", lw=2, label=f"M2, refit {b}")
    ax.plot(g, new[f"{b}_v_M3"], c="tab:orange", lw=2, label=f"M3, refit {b}")
    ax.axhline(float(new[f"{b}_v_M0"][0]), c="0.4", ls=":", lw=1.2, label=f"M0, refit {b}")
    if b == "B1":
        ax.scatter(np.degrees(phi[~flag]), v_app[~flag], s=16, c="k", zorder=3, label="pairs used")
        ax.scatter(np.degrees(phi[flag]), v_app[flag], s=24, facecolors="none", edgecolors="tab:red", zorder=3,
                   label="pairs removed (peak and onset disagree)")
    else:
        ax.scatter(np.degrees(phi), v_app, s=16, c="k", zorder=3, label="pairs (flagged ones from the onset)")
    ax.set_xlim(0, 180)
    ax.set_ylim(900, 1500)
    ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax.set_xlabel("ray direction (deg from the 0 deg fibre direction)", fontsize=10)
    ax.set_title(f"Refit {b}, {s[b]['n_pairs']} pairs, Gaussian likelihood", fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower center", ncol=2)
axes[0].set_ylabel("A0 group velocity at 40 kHz (m/s)", fontsize=10)
fig.savefig(res / "phase3_velocity_refit.png", dpi=130)
print("wrote", res / "phase3_velocity_refit.png")
