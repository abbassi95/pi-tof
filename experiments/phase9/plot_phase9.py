"""Figure of Phase 9: results/phase9_reports.png (after facts.py and report.py)."""

from __future__ import annotations

import json
import re
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import facts as fx  # noqa: E402
from rapidw.geometry import OGW_TRANSDUCERS  # noqa: E402

RES = HERE / "results"
EXAMPLE = "D1"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2})


def report_lines(path, width=64):
    text = path.read_text(encoding="utf-8").split("\nSources:")[0].strip()
    out = []
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        if para.startswith("#"):
            out.append(("head", para.lstrip("#").strip()))
        else:
            out += [("body", ln) for ln in textwrap.wrap(re.sub(r"\s+", " ", para), width)]
    return out


def main():
    allf = json.loads((RES / "facts.json").read_text())
    ev = json.loads((RES / "report_eval.json").read_text())
    k = int(EXAMPLE[1:]) - 1
    d = allf["damages"][k]
    F, setting, _, _ = fx.fold_maps()
    Fk = F[setting[k]]
    p = np.exp(fx.unc.log_post(Fk[k], fx.temperature(Fk, k)))

    fig = plt.figure(figsize=(15, 6.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1.6, 0.95], height_ratios=[1, 1], wspace=0.42, hspace=0.45)

    # a: map with region and evidence paths
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(p.T, origin="lower", extent=(-0.5, 49.5, -0.5, 49.5), cmap=SEQ, interpolation="nearest")
    s = np.sort(p.ravel())[::-1]
    thr = s[np.searchsorted(np.cumsum(s), 0.9)]
    ax.contour(np.arange(50), np.arange(50), p.T, levels=[thr], colors=[INK], linewidths=1.2)
    tr = np.array(OGW_TRANSDUCERS, float)
    for item, c in ((d["strongest_echo_paths"], AQUA), (d["strongest_rapidw_paths"], ORANGE)):
        for q in item:
            i, j = (int(t[1:]) - 1 for t in q["path"].split("-"))
            ax.plot(*tr[[i, j]].T, color=c, lw=1.6, alpha=0.9)
    ax.scatter(tr[:, 0], tr[:, 1], s=26, color=INK2, marker="s", zorder=4)
    for n, (x, y) in enumerate(tr):
        ax.text(x, y + (1.8 if y > 25 else -3.2), f"T{n + 1}", ha="center", fontsize=7, color=INK2)
    ax.scatter(d["estimate_x_cm"], d["estimate_y_cm"], s=70, marker="x", color=INK, lw=2.2, zorder=6)
    ax.plot([], [], color=AQUA, lw=1.6, label="3 strongest echo paths")
    ax.plot([], [], color=ORANGE, lw=1.6, label="3 strongest RAPID-W paths")
    ax.plot([], [], color=INK, lw=1.2, label="90 % region")
    ax.scatter([], [], marker="x", color=INK, label="estimate")
    ax.set_xlim(-1, 51)
    ax.set_ylim(-5, 52)
    ax.set_aspect("equal")
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, -0.12), ncol=2)
    ax.set_title(f"a  {EXAMPLE}: facts passed to the model", loc="left", fontsize=10, color=INK)

    # b: report text
    ax = fig.add_subplot(gs[:, 1])
    ax.axis("off")
    ax.set_title(f"b  Report written by qwen2.5:14b ({ev['qwen'][EXAMPLE]['drafts']} draft(s))", loc="left",
                 fontsize=10, color=INK)
    y = 0.98
    for kind, ln in report_lines(RES / "reports" / "qwen" / f"{EXAMPLE}.md"):
        if kind == "head":
            y -= 0.012
            ax.text(0.0, y, ln, fontsize=9.5, fontweight="bold", color=INK, va="top", transform=ax.transAxes)
        else:
            ax.text(0.0, y, ln, fontsize=8.6, color=INK, va="top", transform=ax.transAxes, family="DejaVu Sans")
        y -= 0.041

    # c: checks
    sm = ev["summary"]
    rows = [("Template", sm["template"]), ("Qwen, draft 1", sm["qwen"]["first_draft"]),
            ("Qwen, repaired", sm["qwen"])]
    colors = (INK2, VIOLET, BLUE)
    ax = fig.add_subplot(gs[0, 2])
    vals = [r["reports_fully_grounded"] for _, r in rows]
    ax.barh([n for n, _ in rows][::-1], vals[::-1], color=list(colors)[::-1], height=0.55)
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 0.3, i, f"{v} of 28", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, 33)
    ax.set_xlabel("Reports in which every number is grounded")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("c  Number check", loc="left", fontsize=10, color=INK)

    ax = fig.add_subplot(gs[1, 2])
    labels = ["Ungrounded\nnumbers", "Warnings\nmissed", "Invalid\ncitations"]
    keys = ["ungrounded_numbers", "warnings_missed", "invalid_citations"]
    xx = np.arange(3)
    for i, ((name, r), c) in enumerate(zip(rows, colors)):
        v = [r[kk] for kk in keys]
        ax.bar(xx + (i - 1) * 0.27, v, width=0.25, color=c, label=name)
        for xi, vi in zip(xx + (i - 1) * 0.27, v):
            ax.text(xi, vi + 0.2, str(vi), ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(xx)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Count over 28 reports")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.set_title("d  Errors found by the checks", loc="left", fontsize=10, color=INK)

    fig.suptitle("Phase 9: inspection reports from retrieved documentation and checked facts", fontsize=12,
                 color=INK, x=0.01, ha="left")
    fig.savefig(RES / "phase9_reports.png", dpi=200, bbox_inches="tight")
    print("saved", RES / "phase9_reports.png")


if __name__ == "__main__":
    main()
