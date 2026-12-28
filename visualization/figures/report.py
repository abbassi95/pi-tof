"""Figure 13: what the report layer is given, what it writes, and what is checked."""

from __future__ import annotations

import re
import textwrap

from matplotlib.lines import Line2D

from .. import data
from .. import plotting as pl
from ..colors import PUBLICATION as C
from ..style import MM, new_figure

K = data.EXAMPLE


def report_layer():
    ev = data.load_json("phase9/results/report_eval.json")["summary"]
    fact = data.load_json("phase9/results/facts.json")["damages"][K]
    text = (data.EXP / f"phase9/results/reports/qwen/D{K + 1}.md").read_text(encoding="utf-8")
    fig = new_figure(180 * MM, 104 * MM)

    def column(x, w, n, title, note, colour):
        pl.text_mm(fig, x, 99, f"{n}", fontweight="bold", color=C.muted)
        pl.text_mm(fig, x + 3.4, 99, title, fontweight="bold")
        pl.text_mm(fig, x, 95.4, note, fontsize=6.8, color=C.muted)
        fw, fh = fig.get_size_inches() * 25.4
        fig.add_artist(Line2D([x / fw, (x + w) / fw], [93.4 / fh] * 2, color=colour, lw=1.4, solid_capstyle="butt"))

    column(4, 40, 1, "Computed facts", "from the localisation, no labels", C.fusion)
    ax = pl.axes_mm(fig, 4, 52, 38, 38)
    pl.plate_axes(ax, ticks="")
    p = data.posterior(K)
    pl.draw_cells(ax, p, "probability")
    pl.region_contours(ax, p, levels=(0.9,), lw=0.8)
    pl.draw_network(ax, size=3)
    pl.mark_estimate(ax, data.estimates()[K], size=6)
    ax.set(xlim=(0, 50), ylim=(0, 50))
    e = data.estimates()[K]
    r90 = int((p >= data.region_threshold(p, 0.9)).sum())
    rows = (("Estimate", f"({e[0]:.1f}, {e[1]:.1f}) cm"), ("90 % region", f"{r90} cm²"),
            ("Warnings", str(len(fact.get("warnings", [])))))
    for i, (a, b) in enumerate(rows):
        pl.text_mm(fig, 4, 46 - 4.4 * i, a, color=C.muted, fontsize=7)
        pl.text_mm(fig, 42, 46 - 4.4 * i, b, ha="right", fontsize=7)

    column(52, 36, 2, "Retrieved passages", "BM25 search in the documentation", C.tof)
    src = re.findall(r"\[(S\d)\] experiments/(phase\d)/PHASE\d\.md, section \"([^\"]+)\"", text)
    for i, (tag, ph, sec) in enumerate(src[:6]):
        y = 87 - 7.6 * i
        pl.text_mm(fig, 52, y, tag, fontweight="bold", fontsize=7, color=C.tof)
        pl.text_mm(fig, 57.5, y, f"{ph.capitalize()[:5]} {ph[-1]}, {sec}", fontsize=7)

    column(96, 80, 3, "Generated text", f"language model qwen2.5:14b, D{K + 1}, three of four sections", C.rapidw)
    body = text.split("\nSources:")[0].split("\n", 1)[1]
    y = 88.5
    shown = True
    for para in (q.strip() for q in body.split("\n") if q.strip()):
        if para.startswith("#"):
            shown = "Evidence" not in para
        if not shown:
            continue
        if para.startswith("#"):
            y -= 1.0
            pl.text_mm(fig, 96, y, para.lstrip("# "), fontweight="bold", fontsize=6.9)
            y -= 3.4
        else:
            for line in textwrap.wrap(para, 76):
                pl.text_mm(fig, 96, y, line, fontsize=6.5)
                y -= 3.05
            if "applying a particle filter" in para:
                pl.text_mm(fig, 96, y, "Wrong and not caught by the checks: the region comes from the fused map alone.", fontsize=6.5,
                           color=C.truth, fontstyle="italic")
                y -= 3.05
    if y < 33:
        raise ValueError("the example report does not fit into the figure")

    column_y = 26
    pl.text_mm(fig, 4, column_y, "4", fontweight="bold", color=C.muted)
    pl.text_mm(fig, 7.4, column_y, "Checks over all 28 reports", fontweight="bold")
    q, first = ev["qwen"], ev["qwen"]["first_draft"]
    ax = pl.axes_mm(fig, 52, 7, 50, 15)
    vals = (("Template, no language model", ev["template"]["reports_fully_grounded"], C.rule),
            ("Language model, first draft", first["reports_fully_grounded"], "#F3BC62"),
            ("Language model, after repair", q["reports_fully_grounded"], C.rapidw))
    for i, (name, v, colour) in enumerate(vals):
        ax.barh(-i, 28, height=0.5, color="#F1F5F9")
        ax.barh(-i, v, height=0.5, color=colour)
        ax.text(28.6, -i, f"{v} of 28", va="center", fontsize=7)
    ax.set(xlim=(0, 28), xticks=[], yticks=[0, -1, -2])
    ax.set_yticklabels([v[0] for v in vals], color=C.ink)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    pl.text_mm(fig, 52, 24.5, "Reports in which every number is found in the facts or in a cited passage", fontsize=6.9, color=C.muted)
    pl.text_mm(fig, 122, 21, "The checks compare numbers, citations and warnings.\nThey do not test whether a sentence is true, and\n"
               "they do not confirm the position. That is only known\nfrom the 28 test positions (mean error "
               f"{data.errors().mean():.1f} cm).", fontsize=6.9, va="top", linespacing=1.3)
    return fig
