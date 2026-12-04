"""Figure for the Phase 1 report: apparent velocity against direction, and the slant stacks."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from laminate import a0_velocity_ratio, abd  # noqa: E402

res = Path(__file__).parent / "results"
s = json.loads((res / "summary.json").read_text())
z = np.load(res / "arrival_times.npz")
d = z["distance_cm"] / 100
ang = z["angle_deg"]
freqs = list(z["frequencies"])
D = abd()[1]
th = np.linspace(0, 180, 361)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")

for ax, fk, m, model in ((axes[0], 40, "peak", "laminate_mirrored"), (axes[1], 240, "onset", "isotropic")):
    fi = freqs.index(fk)
    e = s["frequencies"][str(fk)][m][model]
    t = np.median(z[m][fi], axis=1)
    v_app = d / (t - e["t0_us"] * 1e-6)
    out = np.isin(s["pairs"], e["outliers"])
    ax.scatter(ang[~out], v_app[~out], c="tab:blue", s=28, label="pairs used in the fit")
    ax.scatter(ang[out], v_app[out], facecolors="none", edgecolors="tab:red", s=40, label="rejected (> 3 MAD)")
    if model == "isotropic":
        ax.axhline(e["v90"], c="k", lw=1.5, label=f"isotropic fit, {e['v90']:.0f} m/s")
        ax.set_ylim(e["v90"] * 0.9, e["v90"] * 1.1)
    else:
        ax.plot(th, e["v90"] * a0_velocity_ratio(180 - th, D), c="k", lw=1.5,
                label="laminate theory, shape not fitted")
        iso = s["frequencies"][str(fk)][m]["isotropic"]
        ax.axhline(iso["v90"], c="0.5", ls="--", lw=1, label=f"isotropic fit, {iso['v90']:.0f} m/s")
        ax.set_ylim(700, 1700)
    ax.set_xlabel("propagation direction (deg from the 0 deg fibre direction)", fontsize=10)
    ax.set_ylabel("apparent group velocity (m/s)", fontsize=10)
    mode = "A0" if fk == 40 else "S0"
    ax.set_title(f"{mode} at {fk} kHz, {m} estimate, median over 60 baselines", fontsize=11)
    ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower left")

ax = axes[2]
v = z["stack_velocity"]
for fk in (40, 120, 180, 240):
    fi = freqs.index(fk)
    st = z["stacks"][fi]
    ax.plot(v, st / st.max(), lw=1.5, label=f"{fk} kHz (picked {s['frequencies'][str(fk)]['slant_stack_v_a0']:.0f} m/s)")
ax.set_xscale("log")
ax.set_xlabel("velocity of the stacking line (m/s)", fontsize=10)
ax.set_ylabel("stacked envelope / maximum", fontsize=10)
ax.set_title("Slant stack over all 66 pairs", fontsize=11)
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=9)
fig.savefig(res / "phase1_velocity.png", dpi=130)
print("wrote", res / "phase1_velocity.png")
