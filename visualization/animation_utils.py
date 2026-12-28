"""Films: drawing by time, rendering in parallel and encoding as MP4 and GIF.

A film is a class whose ``draw(t)`` sets the whole picture for time t without using earlier frames. Any
range of frames can therefore be rendered in its own process, and a frame can be checked on its own.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from importlib import import_module
from pathlib import Path

import numpy as np
from PIL import Image

from .colors import DARK, Theme
from .data import ROOT
from .plotting import text_mm  # noqa: F401  (re-exported for the films)
from .style import new_figure, styled

ASSETS = ROOT / "assets"
WIDTH, HEIGHT, DPI = 1920, 1080, 120
VIDEO_FPS = 30


def ramp_up(t: float, start: float, length: float = 0.5) -> float:
    """0 before start, 1 after start + length, smooth in between."""
    x = min(max((t - start) / length, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def window(t: float, start: float, end: float, fade: float = 0.4) -> float:
    """1 between start and end with smooth flanks that lie inside the interval."""
    return ramp_up(t, start, fade) * (1 - ramp_up(t, end - fade, fade))


def mix(a, b, w: float):
    return (1 - w) * np.asarray(a) + w * np.asarray(b)


class Film:
    """Base class. Subclasses set the attributes, create artists in ``build`` and place them in ``draw``."""

    name = "film"
    duration = 10.0
    poster = 5.0  # time of the still picture
    checks: tuple[float, ...] = ()  # times of the contact sheet, evenly spread if empty
    theme: Theme = DARK
    font_size = 17.0
    gif_width = 1000
    gif_fps = 15
    gif_colours = 160
    loop = 0.5
    _first = None

    def __init__(self):
        self.fig = new_figure(WIDTH / DPI, HEIGHT / DPI, DPI)
        self.build()

    def build(self) -> None:
        raise NotImplementedError

    def draw(self, t: float) -> None:
        raise NotImplementedError

    def axes(self, x, y, w, h, **kw):
        """Axes in pixels of the 1920 x 1080 picture, measured from the upper left corner."""
        return self.fig.add_axes((x / WIDTH, 1 - (y + h) / HEIGHT, w / WIDTH, h / HEIGHT), **kw)

    def text(self, x, y, s="", **kw):
        return self.fig.text(x / WIDTH, 1 - y / HEIGHT, s, **kw)

    def _picture(self, t: float) -> np.ndarray:
        self.draw(t)
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()

    def frame(self, t: float) -> np.ndarray:
        """Picture at time t as (height, width, 3) bytes. The last ``loop`` seconds fade to the first picture."""
        picture = self._picture(t)
        if self.loop and t > self.duration - self.loop:
            if self._first is None:
                self._first = self._picture(0.0)
            picture = mix(picture, self._first, ramp_up(t, self.duration - self.loop, self.loop)).round().astype(np.uint8)
        return picture


def load(name: str) -> type[Film]:
    from .animations import FILMS

    module, cls = FILMS[name]
    return getattr(import_module(f".animations.{module}", __package__), cls)


def ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _run(args: list) -> None:
    done = subprocess.run([ffmpeg(), "-y", "-loglevel", "error", *map(str, args)], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(done.stderr)


def render_part(name: str, path: str, first: int, last: int, fps: float, scale: float) -> None:
    """Write the frames first ... last - 1 to a lossless video."""
    cls = load(name)
    with styled(cls.theme, cls.font_size):
        film = cls()
        film.fig.set_dpi(DPI * scale)
        w, h = round(WIDTH * scale), round(HEIGHT * scale)
        pipe = subprocess.Popen([ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                                 "-r", str(fps), "-i", "-", "-c:v", "libx264rgb", "-qp", "0", "-preset", "ultrafast", path],
                                stdin=subprocess.PIPE)
        for i in range(first, last):
            pipe.stdin.write(film.frame(i / fps).tobytes())
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError(f"ffmpeg failed for {path}")


def _render_frames(name: str, folder: Path, fps: float, scale: float, workers: int) -> Path:
    n = round(load(name).duration * fps)
    cuts = np.linspace(0, n, min(workers, n) + 1).astype(int)
    parts = [folder / f"part{i:02d}.mkv" for i in range(len(cuts) - 1)]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))}
    jobs = [subprocess.Popen([sys.executable, "-m", "visualization.animation_utils", name, str(p), str(a), str(b), str(fps),
                              str(scale)], env=env, stderr=subprocess.PIPE, text=True)
            for p, a, b in zip(parts, cuts[:-1], cuts[1:])]
    errors = [e for e in (j.communicate()[1] for j in jobs) if e]
    if any(j.returncode for j in jobs):
        raise RuntimeError("\n".join(errors)[-3000:])
    listing = folder / "parts.txt"
    listing.write_text("".join(f"file '{p.name}'\n" for p in parts))
    joined = folder / "all.mkv"
    _run(["-f", "concat", "-i", listing, "-c", "copy", joined])
    return joined


def write_gif(source: Path, target: Path, width: int, fps: float, colours: int = 160) -> None:
    """GIF with one palette for the whole film; only the changed rectangle of a frame is stored."""
    scale = f"fps={fps},scale={width}:-2:flags=lanczos"
    graph = (f"{scale},split[a][b];[a]palettegen=max_colors={colours}:stats_mode=full[p];"
             "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
    _run(["-i", source, "-filter_complex", graph, "-loop", "0", target])


def render_film(name: str, preview: bool = False, workers: int = 6, out: Path | None = None) -> list[Path]:
    """Render a film to MP4, GIF, a still picture and a small thumbnail. Preview: half size, 10 frames per second."""
    cls, out = load(name), Path(out) if out else (ASSETS / "preview" if preview else ASSETS)
    fps, scale = (10, 0.5) if preview else (VIDEO_FPS, 1.0)
    files = [out / "videos" / f"{name}.mp4", out / "animations" / f"{name}.gif", out / "thumbnails" / f"{name}.png"]
    for f in files:
        f.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pitof_") as tmp:
        master = _render_frames(name, Path(tmp), fps, scale, workers)
        _run(["-i", master, "-c:v", "libx264", "-preset", "slow", "-crf", 19, "-pix_fmt", "yuv420p", "-movflags", "+faststart",
              files[0]])
        write_gif(master, files[1], 640 if preview else cls.gif_width, fps if preview else cls.gif_fps, cls.gif_colours)
    with styled(cls.theme, cls.font_size):
        Image.fromarray(cls().frame(cls.poster)).resize((960, 540), Image.Resampling.LANCZOS).save(files[2], optimize=True)
    return files


def contact_sheet(name: str, path: Path, columns: int = 3, width: int = 640, times=None) -> Path:
    """Frames of a film at its check times in one picture, for inspection."""
    cls = load(name)
    times = times or cls.checks or tuple(np.linspace(0, cls.duration, 12, endpoint=False))
    with styled(cls.theme, cls.font_size):
        film = cls()
        small = [Image.fromarray(film.frame(t)).resize((width, width * 9 // 16), Image.Resampling.LANCZOS) for t in times]
    rows = -(-len(small) // columns)
    sheet = Image.new("RGB", (columns * (width + 6), rows * (width * 9 // 16 + 6)), "#777")
    for i, im in enumerate(small):
        sheet.paste(im, (i % columns * (width + 6), i // columns * (width * 9 // 16 + 6)))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path


if __name__ == "__main__":
    from visualization import animation_utils  # the registered module, not a second copy

    _name, _path, _first, _last, _fps, _scale = sys.argv[1:]
    animation_utils.render_part(_name, _path, int(_first), int(_last), float(_fps), float(_scale))
