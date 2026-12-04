"""Figure for the Phase 3 report: SNR trace of one path, echo timing by excess path, delay-and-sum errors."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from phase3_echo import echo_times  # noqa: E402
from rapidw.geometry import OGW_DAMAGES, OGW_PAIRS  # noqa: E402

res = Path(__file__).parent / "results"
s = json.loads((res / "summary.json").read_text())["obs"]
z = np.load(res / "echo_snr_obs.npz")
vm = np.load(res / "velocity_models.npz")
grid = vm["grid"]
models = {m: (float(vm[f"t0_{m}"]), vm[f"v_{m}"]) for m in ("M0", "M2", "M3")}
colors = {"M0": "tab:gray", "M2": "tab:blue", "M3": "tab:orange"}
ex = np.array(s["excess_cm"])

# example: a far echo (large excess path) with a clear peak
k, p = 8, 0
for kk in range(28):
    for pp in range(36):
        if 25 < ex[kk, pp] < 40 and z["z"][kk, :, pp].max() > 8:
            k, p = kk, pp
            break
    else:
        continue
    break

fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), layout="constrained")
ax = axes[0]
t_us = z["t"] * 1e6
ax.plot(t_us, z["z"][k, :, p], c="k", lw=1)
ax.axvline(z["t_min"][p] * 1e6, c="0.6", ls=":", lw=1, label="start of the direct wave")
for m, mod in models.items():
    te = echo_times(OGW_DAMAGES[k:k + 1] / 100, grid, mod)[0, p]
    ax.axvline(te * 1e6, c=colors[m], lw=1.5, label=f"expected echo, {m}")
ax.axhline(1, c="0.8", lw=1)
a, b = OGW_PAIRS[p]
ax.set_xlim(0, 800)
ax.set_xlabel("time after the start of the excitation (µs)", fontsize=10)
ax.set_ylabel("z(t), residual envelope / healthy 95th percentile", fontsize=10)
ax.set_title(f"Damage D{k + 1}, path T{a}-T{b}, excess path {ex[k, p]:.0f} cm", fontsize=11)
ax.legend(fontsize=8.5)
ax.grid(alpha=0.3)

ax = axes[1]
bins = list(s["by_excess"].keys())
w = 0.27
for i, m in enumerate(models):
    vals = [s["by_excess"][b][m]["peak_offset_median_us"] for b in bins]
    ax.bar(np.arange(len(bins)) + (i - 1) * w, vals, w, color=colors[m], label=m)
ax.axhline(0, c="k", lw=0.8)
ax.set_xticks(np.arange(len(bins)))
ax.set_xticklabels([f"{b} cm\n(n = {s['by_excess'][b]['n']})" for b in bins], fontsize=9)
ax.set_xlabel("excess path length of the damage", fontsize=10)
ax.set_ylabel("median offset, nearest SNR peak - expected (µs)", fontsize=10)
ax.set_title("Timing of the echoes against the velocity models", fontsize=11)
ax.legend(fontsize=9)
ax.grid(alpha=0.3, axis="y")

ax = axes[2]
x = np.arange(1, 29)
for i, m in enumerate(models):
    e = s[m]["das_per_damage_cm"]
    ax.bar(x + (i - 1) * w, e, w, color=colors[m], label=f"{m}, mean {np.mean(e):.1f} cm")
ax.set_xticks([1, 5, 9, 13, 17, 21, 25, 28])
ax.set_xlabel("damage", fontsize=10)
ax.set_ylabel("localisation error (cm)", fontsize=10)
ax.set_title("Delay-and-sum check with z(t)", fontsize=11)
ax.legend(fontsize=9)
ax.grid(alpha=0.3, axis="y")
fig.savefig(res / "phase3_echo.png", dpi=130)
print("wrote", res / "phase3_echo.png", "example", k + 1, OGW_PAIRS[p])
