"""Numerical checks that need no measurements: particle filter, wave model, probability regions."""

import numpy as np
import pytest

from visualization import data, waves
from visualization.geometry import TRANSDUCERS, Camera
from visualization.plotting import beeswarm, binomial_band


def synthetic_echo(xy_cm, v0=1166.0):
    """z traces (636, 36) with one echo per path at the arrival time of a scatterer."""
    import particle_filter as pf

    tau = pf.arrival_times(np.array([xy_cm]) / 100, np.zeros((1, 5)), 0.0, v0)[0, :, 0]
    t = pf.T_OFF + np.arange(636) / pf.FS
    return 20 * np.exp(-0.5 * ((t[:, None] - tau) / 15e-6) ** 2)


@pytest.mark.parametrize("position", [(14.0, 30.0), (32.0, 26.0), (25.0, 12.0)])
def test_particle_filter_finds_a_synthetic_scatterer(position):
    import particle_filter as pf

    r = pf.run(synthetic_echo(position), np.zeros(36), 0.0, 1166.0, w_edge=0.0, n=800, seed=1, fix_velocity=True)
    assert np.linalg.norm(r["median_cm"] - position) < 1.0
    assert [h["sigma_us"] for h in r["history"]] == list(pf.SIGMAS_US)


def test_particle_filter_is_deterministic():
    import particle_filter as pf

    z = synthetic_echo((20.0, 20.0))
    a, b = (pf.run(z, np.zeros(36), 0.0, 1166.0, n=200, seed=3, fix_velocity=True)["X"] for _ in range(2))
    assert np.array_equal(a, b)


def test_arrival_time_of_a_point_on_the_path_is_the_direct_time():
    import particle_filter as pf

    a, s = TRANSDUCERS[0], TRANSDUCERS[6]
    tau = pf.arrival_times(np.array([(a + s) / 2]) / 100, np.zeros((1, 5)), 0.0, 1000.0)[0, 0, 0]
    assert np.isclose(tau, np.linalg.norm(a - s) / 100 / 1000.0)


def test_wave_arrives_with_the_group_velocity():
    source, d = np.array([25.0, 25.0]), 20.0
    w, S = waves.spectrum()
    t = np.linspace(0, 500e-6, 5001)
    for phi in np.radians((0, 45, 90, 120)):
        H = waves.transfer(source, *(source + d * np.array([np.cos(phi), np.sin(phi)]))[:, None])[:, 0]
        envelope = np.abs(np.exp(1j * np.outer(t, w)) @ (S * H))
        peak = t[np.argmax(envelope)] - 0.5 * waves.CYCLES / waves.F0
        assert abs(d / 100 / peak / waves.ray_speed(phi) - 1) < 0.05
        assert envelope[t < 80e-6].max() < 0.02 * envelope.max()  # nothing before the wave can be there


def test_wave_model_repeats_the_fitted_velocities():
    """The field uses the Bayesian Mindlin fit, whose velocity along 90 degrees is about 1207 m/s."""
    v = waves.ray_speed(np.radians([0, 90]))
    assert np.allclose(v, [1271, 1207], atol=5)


def test_region_holds_the_requested_probability():
    rng = np.random.default_rng(0)
    p = rng.random((50, 50)) ** 4
    p /= p.sum()
    for level in (0.5, 0.9):
        inside = p >= data.region_threshold(p, level)
        assert level <= p[inside].sum() < level + p.max()


def test_binomial_band_matches_the_text():
    assert tuple(round(28 * q) for q in binomial_band(28, 0.9)) == (22, 28)
    assert tuple(round(28 * q) for q in binomial_band(28, 0.5)) == (10, 18)


def test_view_from_above_keeps_plate_coordinates():
    x, y = Camera().project(np.array([0, 50]), np.array([0, 50]))
    assert np.allclose([x, y], [[-25, 25], [-25, 25]])


def test_beeswarm_is_deterministic_and_bounded():
    v = np.random.default_rng(1).normal(size=28)
    assert np.array_equal(beeswarm(v), beeswarm(v))
    assert np.abs(beeswarm(v, 0.3)).max() <= 0.3
