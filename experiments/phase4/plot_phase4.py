"""Figure for the Phase 4 report: example TOF maps, errors per damage, and the healthy null distribution."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rapidw.geometry import OGW_DAMAGES, OGW_TRANSDUCERS  # noqa: E402

res = Path(__file__).parent / "results"
s = json.loads((res / "summary.json").read_text())
z = np.load(res / "tof_maps.npz")
T = z["T_M0"]
pred = np.array(s["main"]["M0"]["pred_cm"])
thesis = np.array(s["thesis_corrected"]["pred_cm"])

fig = plt.figure(figsize=(17, 8.5), layout="constrained")
gs = fig.add_gridspec(2, 4)
for i, k in enumerate((0, 8, 15, 16)):
    ax = fig.add_subplot(gs[0, i])
    ax.imshow(T[k].T, origin="lower", extent=(0, 50, 0, 50), cmap="viridis")
    ax.scatter(*OGW_TRANSDUCERS.T, marker="s", s=18, c="w", edgecolors="k", lw=0.5)
    ax.scatter(*OGW_DAMAGES[k], marker="o", s=80, facecolors="none", edgecolors="r", lw=2, label="true")
    ax.scatter(*pred[k], marker="x", s=70, c="w", lw=2, label="TOF map (M0)")
    ax.scatter(*thesis[k], marker="+", s=90, c="orange", lw=2, label="thesis method")
    ax.set_title(f"D{k + 1}: error {s['main']['M0']['per_damage_cm'][k]:.1f} cm "
                 f"(thesis {s['thesis_corrected']['per_damage_cm'][k]:.1f} cm)", fontsize=10)
    ax.set_xlabel("x (cm)", fontsize=9)
    if i == 0:
        ax.set_ylabel("y (cm)", fontsize=9)
        ax.legend(fontsize=8, loc="lower left")

ax = fig.add_subplot(gs[1, :3])
x = np.arange(1, 29)
w = 0.2
series = [("thesis method, corrected time base", s["thesis_corrected"]["per_damage_cm"], "tab:orange")]
series += [(f"TOF map, {m}", s["main"][m]["per_damage_cm"], c) for m, c in
           (("M0", "0.35"), ("M2", "tab:blue"), ("M3", "tab:purple"))]
for i, (lab, e, c) in enumerate(series):
    ax.bar(x + (i - 1.5) * w, e, w, color=c, label=f"{lab}, mean {np.mean(e):.1f} cm, median {np.median(e):.1f} cm")
ax.set_xticks(x)
ax.set_xlabel("damage", fontsize=10)
ax.set_ylabel("localisation error (cm)", fontsize=10)
ax.legend(fontsize=9)
ax.grid(alpha=0.3, axis="y")

ax = fig.add_subplot(gs[1, 3])
n = s["main"]["M0"]["null"]
dmax = T.max(axis=(1, 2))
ax.hist(dmax, bins=15, color="tab:red", alpha=0.7, label="damaged, map maximum")
ax.axvline(n["healthy_max_p95"], c="k", ls="--", label="healthy, 95th percentile of the maximum")
ax.set_xlabel("maximum of the TOF map (M0)", fontsize=10)
ax.set_ylabel("number of damages", fontsize=10)
ax.set_title("Detection: damaged against healthy maps", fontsize=10)
ax.legend(fontsize=8)
fig.savefig(res / "phase4_tof_maps.png", dpi=120)
print("wrote", res / "phase4_tof_maps.png")
