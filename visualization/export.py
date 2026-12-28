"""Writing of figures: PNG for the web, PDF and SVG for print."""

from __future__ import annotations

from pathlib import Path

from .data import ROOT

ASSETS = ROOT / "assets"
PNG_DPI = 300
FORMATS = ("png", "pdf", "svg")


def save_figure(fig, name: str, out: Path | None = None, formats=FORMATS, dpi: float = PNG_DPI) -> list[Path]:
    """Write one file per format to out/<format>/. Dense layers are stored as images inside PDF and SVG."""
    out = Path(out) if out else ASSETS / "figures"
    files = []
    for fmt in formats:
        path = out / fmt / f"{name}.{fmt}"
        path.parent.mkdir(parents=True, exist_ok=True)
        # no time stamps, so that an unchanged figure gives an unchanged file
        meta = {"png": {"Software": None}, "pdf": {"CreationDate": None}, "svg": {"Date": None}}[fmt]
        extra = {"pil_kwargs": {"optimize": True}} if fmt == "png" else {}
        fig.savefig(path, dpi=dpi, metadata=meta, **extra)
        files.append(path)
    return files
