"""Registry of the publication figures."""

from __future__ import annotations

from importlib import import_module

# file name: (module, function, needs files that are not in the repository)
FIGURES = {
    "fig01_setup": ("setup", "setup", True),
    "fig01b_setup_oblique": ("setup", "oblique", False),
    "fig02_pipeline": ("method", "pipeline", True),
    "fig03_signal_processing": ("method", "signal_processing", True),
    "fig04_velocity": ("velocity", "velocity", True),
    "fig05_reconstruction": ("method", "reconstruction", True),
    "fig06_particle_filter": ("method", "particle_filter", True),
    "fig07_fusion": ("results", "fusion", True),
    "fig08_benchmark": ("results", "benchmark", False),
    "fig09_gallery": ("results", "gallery", True),
    "fig10_uncertainty": ("results", "uncertainty", True),
    "fig11_ablation": ("results", "ablation", False),
    "fig12_frequency": ("results", "frequency", False),
    "fig13_report_layer": ("report", "report_layer", True),
}


def build(name: str):
    module, function, _ = FIGURES[name]
    from ..style import styled

    with styled():
        return getattr(import_module(f".{module}", __package__), function)()


def render(name: str, **kwargs):
    from ..export import save_figure
    from ..style import styled

    with styled():
        return save_figure(build(name), name, **kwargs)
