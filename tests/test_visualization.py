"""Figures and animations can be built, and the files are written as documented."""

import numpy as np
import pytest
from PIL import Image

from visualization import figures
from visualization.animation_utils import ffmpeg, load, mix, ramp_up, window, write_gif
from visualization.animations import FILMS
from visualization.colors import _to_oklab, colormap
from visualization.data import MissingResults
from visualization.render_all import main


@pytest.mark.parametrize("theme", ["publication", "dark"])
@pytest.mark.parametrize("quantity", ["tof", "rapidw", "fusion", "probability", "neutral"])
def test_colour_maps_change_evenly_in_lightness(quantity, theme):
    light = _to_oklab(colormap(quantity, theme)(np.linspace(0, 1, 64))[:, :3])[:, 0]
    step = np.diff(light)
    assert np.all(step < 0) if theme == "publication" else np.all(step > 0)
    assert np.ptp(step) < 0.25 * np.abs(step).mean() + 0.004


@pytest.mark.parametrize("name", list(figures.FIGURES))
def test_figure_is_written(name, tmp_path):
    needs_files = figures.FIGURES[name][2]
    try:
        files = figures.render(name, out=tmp_path, formats=("png",), dpi=60)
    except MissingResults:
        assert needs_files, f"{name} is listed as independent of the experiments"
        pytest.skip("needs files written by the experiments")
    assert files[0].stat().st_size > 10_000


def test_pdf_and_svg_are_written_without_time_stamp(tmp_path):
    a = figures.render("fig11_ablation", out=tmp_path / "a", formats=("pdf", "svg"))
    b = figures.render("fig11_ablation", out=tmp_path / "b", formats=("pdf", "svg"))
    for p, q in zip(a, b):
        assert p.read_bytes() == q.read_bytes()


def test_timing_functions():
    assert ramp_up(0, 1) == 0 and ramp_up(2, 1) == 1 and ramp_up(1.25, 1) == pytest.approx(0.5)
    assert window(0, 1, 3) == 0 and window(2, 1, 3) == 1 and window(3, 1, 3) == 0
    assert mix(2, 4, 0.5) == 3


@pytest.mark.parametrize("name", list(FILMS))
def test_film_settings(name):
    film = load(name)
    assert film.name == name
    assert 0 < film.poster < film.duration
    assert all(0 <= t < film.duration for t in film.checks)


def test_gif_has_the_requested_size(tmp_path):
    import subprocess

    video = tmp_path / "a.mkv"
    w, h = 640, 360
    subprocess.run([ffmpeg(), "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc=size={w}x{h}:rate=30:duration=1", "-c:v", "libx264rgb",
                    "-qp", "0", str(video)], check=True)
    write_gif(video, tmp_path / "a.gif", 400, 15)
    with Image.open(tmp_path / "a.gif") as im:
        assert im.width == 400 and abs(im.height - 225) <= 1
        assert im.n_frames == 15


def test_command_line_lists_the_names(capsys):
    assert main(["--list"]) == 0
    assert "pi_tof_hero" in capsys.readouterr().out


def test_command_line_renders_one_figure(tmp_path):
    assert main(["--only", "fig11_ablation", "--preview", "--out", str(tmp_path), "--workers", "1"]) == 0
    assert (tmp_path / "figures" / "png" / "fig11_ablation.png").is_file()
