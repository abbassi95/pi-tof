"""Render the figures and animations.

    python -m visualization.render_all --figures       figures as PNG, PDF and SVG
    python -m visualization.render_all --animations    animations as MP4, GIF and still picture
    python -m visualization.render_all --all           both
    python -m visualization.render_all --preview       both, small and fast, to assets/preview/
    python -m visualization.render_all --sheets        contact sheets of the animations, to assets/preview/

``--only NAME ...`` limits the work, ``--list`` shows the names. Figures and animations whose input files
are missing are reported and skipped.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .animations import FILMS
from .figures import FIGURES


def _figure(name: str, out: Path | None, preview: bool) -> str:
    from .data import MissingResults
    from .figures import render

    try:
        files = render(name, out=out, **({"formats": ("png",), "dpi": 110} if preview else {}))
    except MissingResults as exc:
        return f"skipped {name}: {exc}"
    return f"{name}: {', '.join(f.suffix[1:] for f in files)}"


def _film(name: str, out: Path | None, preview: bool, workers: int) -> str:
    from .animation_utils import render_film

    start = time.time()
    try:
        files = render_film(name, preview=preview, workers=workers, out=out)
    except (RuntimeError, FileNotFoundError) as exc:
        if "MissingResults" in str(exc) or isinstance(exc, FileNotFoundError):
            return f"skipped {name}: {str(exc).strip().splitlines()[-1]}"
        raise
    sizes = ", ".join(f"{f.suffix[1:]} {f.stat().st_size / 1e6:.1f} MB" for f in files)
    return f"{name}: {sizes} ({time.time() - start:.0f} s)"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("figures", "animations", "all", "preview", "sheets", "list"):
        ap.add_argument(f"--{flag}", action="store_true")
    ap.add_argument("--only", nargs="+", metavar="NAME", default=[], choices=[*FIGURES, *FILMS])
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)), help="parallel processes")
    ap.add_argument("--out", type=Path, help="folder instead of assets/")
    a = ap.parse_args(argv)
    if a.list:
        print("figures:", *FIGURES, "animations:", *FILMS, sep="\n  ")
        return 0
    if not (a.figures or a.animations or a.all or a.preview or a.sheets or a.only):
        ap.error("choose --figures, --animations, --all, --preview, --sheets or --only")
    from .data import ROOT

    both = a.all or a.preview and not (a.figures or a.animations)
    figures = [n for n in FIGURES if (n in a.only if a.only else both or a.figures)]
    films = [n for n in FILMS if (n in a.only if a.only else both or a.animations or a.sheets)]
    out = a.out or (ROOT / "assets" / "preview" if a.preview or a.sheets else None)
    lines = []
    if figures:
        with ProcessPoolExecutor(min(a.workers, len(figures))) as pool:
            for line in pool.map(_figure, figures, [out and out / "figures"] * len(figures), [a.preview] * len(figures)):
                print(line, flush=True)
                lines.append(line)
    for name in films:
        if a.sheets:
            from .animation_utils import contact_sheet

            lines.append(str(contact_sheet(name, out / "sheets" / f"{name}.png")))
        else:
            lines.append(_film(name, out, a.preview, a.workers))
        print(lines[-1], flush=True)
    return int(any(q.startswith("skipped") for q in lines))


if __name__ == "__main__":
    sys.exit(main())
