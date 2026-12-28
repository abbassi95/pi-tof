"""Registry of the animations: name -> (module, class)."""

from __future__ import annotations

FILMS = {
    "pi_tof_hero": ("opening", "Opening"),
    "wave_propagation": ("wave_propagation", "WavePropagation"),
    "tof_reconstruction": ("tof_reconstruction", "TofReconstruction"),
    "particle_filter": ("particle_filter", "ParticleFilter"),
    "fusion": ("fusion", "Fusion"),
    "uncertainty": ("uncertainty", "Uncertainty"),
    "all_damages": ("all_damages", "AllDamages"),
}
