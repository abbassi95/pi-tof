"""Figure for the Phase 0 report: per-damage errors and x/y split of RAPID-W and TOF."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rapidw.geometry import OGW_DAMAGES  # noqa: E402

res = Path(__file__).parent / "results"
z = np.load(res / "same_baseline_predictions.npz")
methods = {"RAPID-W": z["RAPID-W"], "TOF, thesis time base": z["TOF_thesis_convention"],
           "TOF, corrected time base": z["TOF_physical_time"]}
colors = {"RAPID-W": "tab:blue", "TOF, thesis time base": "tab:gray", "TOF, corrected time base": "tab:red"}

fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), layout="constrained")
ax = axes[0]
x = np.arange(28)
w = 0.27
for n, (m, p) in enumerate(methods.items()):
    e = np.linalg.norm(p - OGW_DAMAGES, axis=-1)  # (60, 28)
    med = np.median(e, axis=0)
    lo, hi = np.percentile(e, 10, axis=0), np.percentile(e, 90, axis=0)
    ax.bar(x + (n - 1) * w, med, width=w, color=colors[m], label=f"{m} (mean {e.mean():.1f} cm)")
    ax.errorbar(x + (n - 1) * w, med, yerr=[med - lo, hi - med], fmt="none", ecolor="black", lw=0.6)
ax.set_xticks(x, [f"D{i + 1}" for i in x], fontsize=9)
ax.set_xlim(-0.6, 27.6)
ax.set_ylabel("localisation error (cm)", fontsize=11)
ax.set_title("Error per damage, median over the 60 baselines (bars: 10th to 90th percentile)", fontsize=12)
ax.legend(fontsize=10, ncol=3, loc="upper left")
ax.grid(axis="y", alpha=0.3)

ax = axes[1]
groups = [f"D{4 * g + 1}-D{4 * g + 4}" for g in range(7)]
gx = np.arange(7)
w = 0.13
k = 0
for m in ("RAPID-W", "TOF, corrected time base"):
    p = methods[m]
    for axis_i, hatch in ((0, ""), (1, "//")):
        d = np.abs(p[..., axis_i] - OGW_DAMAGES[:, axis_i])
        vals = [d[:, 4 * g: 4 * g + 4].mean() for g in range(7)]
        ax.bar(gx + (k - 1.5) * w, vals, width=w, color=colors[m], hatch=hatch, edgecolor="white",
               label=f"{m}, {'x' if axis_i == 0 else 'y'} error")
        k += 1
ax.set_xticks(gx, groups, fontsize=10)
ax.set_ylabel("mean absolute error (cm)", fontsize=11)
ax.set_title("Error in x and y per damage group, all 60 baselines", fontsize=12)
ax.legend(fontsize=10, ncol=2)
ax.grid(axis="y", alpha=0.3)
fig.savefig(res / "phase0_errors.png", dpi=130)
print("wrote", res / "phase0_errors.png")
