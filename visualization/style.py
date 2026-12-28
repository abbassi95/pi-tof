"""Fonts, sizes and Matplotlib settings shared by all figures and animations."""

from __future__ import annotations

from contextlib import contextmanager
from functools import cache
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .colors import PUBLICATION, Theme

MM = 1 / 25.4
SINGLE_COLUMN = 88 * MM  # inches
DOUBLE_COLUMN = 180 * MM
BASE_SIZE = 7.5  # points, normal text of a printed figure
LINE = 1.3
THIN = 0.6


@cache
def font_family() -> tuple[str, str]:
    """(regular, semibold) family names. Source Sans Pro if its package is installed, else DejaVu Sans."""
    try:
        import font_source_sans_pro
    except ImportError:
        return "DejaVu Sans", "DejaVu Sans"
    folder = Path(font_source_sans_pro.__file__).parent / "files"
    for face in ("Regular", "It", "Bold", "Semibold"):
        file = folder / f"SourceSansPro-{face}.ttf"
        if not file.is_file():
            return "DejaVu Sans", "DejaVu Sans"
        font_manager.fontManager.addfont(str(file))
    names = {font_manager.FontProperties(fname=str(folder / f"SourceSansPro-{f}.ttf")).get_name()
             for f in ("Regular",)}
    return names.pop(), "Source Sans Pro"


def rc_params(theme: Theme = PUBLICATION, size: float = BASE_SIZE) -> dict:
    family = font_family()[0]
    return {
        "font.family": [family, "DejaVu Sans"] if family != "DejaVu Sans" else [family],
        "font.size": size, "mathtext.fontset": "stix", "text.color": theme.ink,
        "axes.facecolor": theme.panel, "axes.edgecolor": theme.rule, "axes.labelcolor": theme.ink,
        "axes.linewidth": THIN * size / BASE_SIZE, "axes.labelsize": size, "axes.titlesize": size,
        "axes.labelpad": 2.5 * size / BASE_SIZE, "axes.titlepad": 4 * size / BASE_SIZE,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "grid.color": theme.grid, "grid.linewidth": THIN * size / BASE_SIZE,
        "xtick.color": theme.rule, "ytick.color": theme.rule,
        "xtick.labelcolor": theme.muted, "ytick.labelcolor": theme.muted,
        "xtick.labelsize": size * 0.94, "ytick.labelsize": size * 0.94,
        "xtick.major.size": 2.4 * size / BASE_SIZE, "ytick.major.size": 2.4 * size / BASE_SIZE,
        "xtick.major.width": THIN * size / BASE_SIZE, "ytick.major.width": THIN * size / BASE_SIZE,
        "xtick.major.pad": 2.0 * size / BASE_SIZE, "ytick.major.pad": 2.0 * size / BASE_SIZE,
        "legend.frameon": False, "legend.fontsize": size * 0.94, "legend.handlelength": 1.6,
        "lines.linewidth": LINE * size / BASE_SIZE, "lines.solid_capstyle": "round",
        "figure.facecolor": theme.background, "savefig.facecolor": theme.background,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "pi-tof",
    }


@contextmanager
def styled(theme: Theme = PUBLICATION, size: float = BASE_SIZE):
    with mpl.rc_context(rc_params(theme, size)):
        yield


def new_figure(width: float, height: float, dpi: float = 100) -> Figure:
    """Figure in inches that is not registered with pyplot, so it needs no display."""
    fig = Figure(figsize=(width, height), dpi=dpi)
    FigureCanvasAgg(fig)
    return fig
