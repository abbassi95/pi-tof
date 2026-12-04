"""Figure for the Phase 2 report: A0 group velocity against ray direction, and cross-validation errors."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from phase2_velocity import load_data  # noqa: E402

res = Path(__file__).parent / "results"
s = json.loads((res / "summary.json").read_text())
t, d, phi = load_data()
deg = np.degrees(phi)
mv = s["M2_velocity"]
pg = np.array(mv["phi_deg"])
t0 = s["M2_map"]["t0_us"] * 1e-6
v_app = d / (t - t0)

fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
ax = axes[0]
ax.fill_between(pg, mv["v_p05"], mv["v_p95"], color="tab:blue", alpha=0.25, label="M2, 90 % posterior band")
ax.plot(pg, mv["v_map"], c="tab:blue", lw=1.8, label="M2, fitted Mindlin stiffness")
ax.plot(pg, s["M1_velocity_b16_minus1"], c="0.4", ls="--", lw=1.2, label="M1, Mindlin theory from ply data")
ax.axhline(s["M0_v"], c="0.6", ls=":", lw=1.2, label=f"M0, isotropic ({s['M0_v']:.0f} m/s)")
ax.plot(pg, s["M3_full"]["v"], c="tab:orange", lw=1.5, label=f"M3, PINN (lambda = {s['M3_lambda']:g})")
ax.scatter(deg, v_app, s=18, c="k", zorder=3, label="pairs (apparent velocity with the M2 offset)")
ax.set_ylim(900, 1700)
ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
ax.set_xlabel("ray direction (deg from the 0 deg fibre direction)", fontsize=10)
ax.set_ylabel("A0 group velocity at 40 kHz (m/s)", fontsize=10)
ax.set_title("Velocity models, fitted to all 66 pairs", fontsize=11)
ax.grid(alpha=0.3)
ax.legend(fontsize=8.5, loc="upper center", ncol=2)

ax = axes[1]
splits = ["pairs_11fold", "leave_one_transducer_out", "direction_holdout"]
labels = ["11-fold over pairs", "leave one transducer out", "diagonals held out"]
names = list(s["cv"][splits[0]].keys())
w = 0.8 / len(names)
for k, n in enumerate(names):
    vals = [s["cv"][sp][n]["median_abs_us"] for sp in splits]
    ax.bar(np.arange(3) + (k - (len(names) - 1) / 2) * w, vals, w, label=n.split(" (")[0] if n.startswith("M3") else n)
ax.set_xticks(np.arange(3))
ax.set_xticklabels(labels, fontsize=10)
ax.set_ylabel("median abs. error of held-out arrival times (µs)", fontsize=10)
ax.set_title("Cross-validation", fontsize=11)
ax.grid(alpha=0.3, axis="y")
ax.legend(fontsize=8.5)
fig.savefig(res / "phase2_velocity.png", dpi=130)
print("wrote", res / "phase2_velocity.png")
