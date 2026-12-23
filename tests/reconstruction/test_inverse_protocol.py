"""Tests for inverse problem formulation, noise model, and blind dataset loading."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from wave_lab.measurements.acquisition import (
    acquire_multishot_phasors,
    load_reconstruction_dataset,
)
from wave_lab.numerical.grid import Grid2D
from wave_lab.physics.boundaries import SpongeConfig
from wave_lab.physics.media import AcousticMedium2D
from wave_lab.reconstruction.parameterization import SquaredSlownessParameterization
from wave_lab.reconstruction.problem import AcquisitionGeometry, InverseProblemSpec
from wave_lab.uncertainty.noise import add_complex_gaussian_noise, compute_realized_snr_db


def test_squared_slowness_parameterization_conversions_bounds_and_roi() -> None:
    grid = Grid2D(nx=21, ny=21, dx=0.01)
    param = SquaredSlownessParameterization.from_roi_bounds(
        grid, (0.04, 0.16), (0.04, 0.16), c0=1500.0, c_min=1000.0, c_max=2500.0
    )
    assert param.n_params == 13 * 13

    X, Y = grid.meshgrid()
    c_true = np.full(grid.shape, 1500.0)
    c_true[np.hypot(X - 0.10, Y - 0.10) <= 0.03] = 1650.0

    m_full = param.sound_speed_to_contrast(c_true)
    assert np.allclose(param.contrast_to_sound_speed(m_full), c_true, atol=1e-12)
    assert np.allclose(
        param.contrast_to_squared_slowness(m_full), 1.0 / (c_true * c_true), rtol=1e-12
    )

    m_roi = param.pack(m_full)
    assert m_roi.shape == (param.n_params,)
    assert np.allclose(param.unpack(m_roi), m_full)

    with pytest.raises(ValueError):
        param.sound_speed_to_contrast(np.full(grid.shape, 3000.0))
    with pytest.raises(ValueError):
        param.contrast_to_sound_speed(np.full(grid.shape, -0.9))


def test_inverse_problem_spec_complex_and_real_packing() -> None:
    grid = Grid2D(nx=11, ny=11, dx=0.02)
    param = SquaredSlownessParameterization(grid, c0=1500.0)
    geom = AcquisitionGeometry(
        source_positions=np.array([[0.05, 0.05], [0.15, 0.15]]),
        sensor_positions=np.array([[0.05, 0.15], [0.10, 0.15], [0.15, 0.05]]),
        frequencies=np.array([80_000.0, 100_000.0]),
        c0=1500.0,
    )
    spec = InverseProblemSpec(parameterization=param, geometry=geom)
    assert geom.data_shape == (2, 3, 2)
    assert geom.n_complex_measurements == 12
    assert geom.n_real_measurements == 24

    rng = np.random.default_rng(7)
    tensor = rng.normal(size=(2, 3, 2)) + 1j * rng.normal(size=(2, 3, 2))
    c_vec = spec.pack_complex_data(tensor)
    assert np.allclose(spec.unpack_complex_data(c_vec), tensor)

    r_vec = spec.complex_to_real_vector(c_vec)
    assert r_vec.shape == (24,)
    assert np.linalg.norm(r_vec) == pytest.approx(np.linalg.norm(c_vec), rel=1e-14)
    assert np.allclose(spec.real_to_complex_vector(r_vec), c_vec)


def test_complex_gaussian_noise_reproducibility_snr_and_immutability() -> None:
    rng = np.random.default_rng(0)
    y_clean = rng.normal(size=(500,)) + 1j * rng.normal(size=(500,))
    y_clean_copy = y_clean.copy()

    zero = add_complex_gaussian_noise(y_clean, snr_db=None, seed=1)
    assert np.array_equal(zero.y_noisy, y_clean)
    assert np.all(zero.noise == 0.0)
    assert math.isinf(zero.realized_snr_db or 0.0)

    n1 = add_complex_gaussian_noise(y_clean, snr_db=20.0, seed=123)
    n2 = add_complex_gaussian_noise(y_clean, snr_db=20.0, seed=123)
    n3 = add_complex_gaussian_noise(y_clean, snr_db=20.0, seed=456)
    assert np.array_equal(n1.y_noisy, n2.y_noisy)
    assert not np.allclose(n1.y_noisy, n3.y_noisy)
    assert np.array_equal(y_clean, y_clean_copy)

    assert n1.realized_snr_db == pytest.approx(compute_realized_snr_db(y_clean, n1.noise))
    assert abs((n1.realized_snr_db or 0.0) - 20.0) < 1.0


def test_multishot_acquisition_and_inv001_blind_dataset_loading() -> None:
    # General multi-shot phasor acquisition on a small homogeneous domain
    grid = Grid2D(nx=41, ny=41, dx=0.005)
    med = AcousticMedium2D.homogeneous(grid, c0=1500.0)
    geom = AcquisitionGeometry(
        source_positions=np.array([[0.05, 0.10]]),
        sensor_positions=np.array([[0.15, 0.10], [0.10, 0.15]]),
        frequencies=np.array([50_000.0]),
        c0=1500.0,
    )
    data, src_phasors, summary = acquire_multishot_phasors(
        med,
        geom,
        sponge=SpongeConfig(width=10, power=3.0, alpha=4.0),
        f0_source=50_000.0,
        total_time=1.5e-4,
        min_ppw=4.0,
    )
    assert data.shape == (1, 2, 1)
    assert src_phasors.shape == (1,)
    assert summary["forward_interior_shape"] == [41, 41]

    # Public INV-001 dataset loading: strictly blind (no ground-truth attributes)
    inv001_dir = Path(__file__).resolve().parents[2] / "experiments" / "inverse" / "INV-001"
    loaded = load_reconstruction_dataset(inv001_dir)
    assert not hasattr(loaded, "true_sound_speed")
    assert loaded.y_clean.shape == (8, 16, 1)
    assert loaded.y_noisy.shape == (8, 16, 1)
    assert not np.array_equal(loaded.y_clean, loaded.y_noisy)
    assert loaded.acquisition_summary["forward_dx"] == pytest.approx(0.0005)
    assert loaded.acquisition_summary["recon_dx"] == pytest.approx(0.002)
