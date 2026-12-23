"""Tests for Phase 2.2A complex residuals, objective functions, and diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wave_lab.measurements.acquisition import load_reconstruction_dataset
from wave_lab.reconstruction.objectives import (
    complex_residual,
    gaussian_nll_objective,
    least_squares_objective,
    objective_breakdown,
    pack_complex_residual,
    residual_metrics,
    unpack_complex_residual,
    weighted_least_squares_objective,
)


def test_complex_residual_conjugate_norm_and_packing() -> None:
    # Real-only, imaginary-only, and mixed complex residuals (with negative imaginary parts)
    r_real = np.array([[[3.0 + 0.0j, -4.0 + 0.0j]]])
    assert least_squares_objective(r_real) == pytest.approx(0.5 * (9.0 + 16.0))

    r_imag = np.array([[[0.0 + 3.0j, 0.0 - 4.0j]]])
    assert least_squares_objective(r_imag) == pytest.approx(0.5 * (9.0 + 16.0))

    pred = np.array([[[1.0 - 2.0j, 3.0 + 4.0j]], [[0.0 - 1.0j, -2.0 + 5.0j]]])
    obs = np.array([[[0.0 + 1.0j, 3.0 + 1.0j]], [[2.0 - 1.0j, -2.0 + 1.0j]]])
    # Residual entries: (1 - 3j), (0 + 3j), (-2 + 0j), (0 + 4j)
    # |r|^2 = (1+9) + (0+9) + (4+0) + (0+16) = 39 -> J = 19.5
    r = complex_residual(pred, obs)
    assert r.shape == (2, 1, 2)
    assert least_squares_objective(r) == pytest.approx(19.5)

    # Verify conjugation is used: un-conjugated r.ravel() @ r.ravel() != sum(|r|^2)
    flat = r.ravel()
    assert not np.isclose(0.5 * np.real(flat @ flat), 19.5)

    # Packing/unpacking exact round trip & L2 norm preservation
    packed = pack_complex_residual(r)
    assert packed.dtype == np.float64
    assert packed.shape == (2 * r.size,)
    assert np.linalg.norm(packed) == pytest.approx(np.linalg.norm(r), rel=1e-14)
    unpacked = unpack_complex_residual(packed, r.shape)
    assert np.array_equal(unpacked, r)


def test_phase_only_and_amplitude_only_perturbations() -> None:
    obs = np.array([[[2.0 * np.exp(1j * 0.3), 1.5 * np.exp(-1j * 0.8)]]])
    # Exact match -> zero residual and zero objective
    r_zero = complex_residual(obs, obs)
    assert np.all(r_zero == 0.0)
    assert least_squares_objective(r_zero) == 0.0

    # Phase-only perturbation (identical magnitudes, shifted phase) must NOT be zero
    delta_phi = np.pi / 3.0
    pred_phase = obs * np.exp(1j * delta_phi)
    assert np.allclose(np.abs(pred_phase), np.abs(obs))
    r_phase = complex_residual(pred_phase, obs)
    # |e^{i dphi} - 1|^2 = 2 - 2 cos(dphi) = 1.0 for pi/3
    expected_phase_obj = 0.5 * float(np.sum(np.abs(obs) ** 2)) * (2.0 - 2.0 * np.cos(delta_phi))
    assert least_squares_objective(r_phase) == pytest.approx(expected_phase_obj)
    assert least_squares_objective(r_phase) > 0.0

    # Amplitude-only perturbation
    pred_amp = 1.5 * obs
    r_amp = complex_residual(pred_amp, obs)
    expected_amp_obj = 0.5 * 0.25 * float(np.sum(np.abs(obs) ** 2))
    assert least_squares_objective(r_amp) == pytest.approx(expected_amp_obj)


def test_weighted_objective_broadcasting_gaussian_nll_and_validation() -> None:
    r = np.array(
        [
            [[1.0 - 1.0j, 2.0 + 0.0j], [0.0 + 3.0j, -1.0 + 2.0j]],
            [[2.0 - 2.0j, 0.0 - 1.0j], [1.0 + 1.0j, 3.0 - 4.0j]],
        ]
    )  # shape (2, 2, 2)

    # Scalar weight
    assert weighted_least_squares_objective(r, 2.0) == pytest.approx(
        4.0 * least_squares_objective(r)
    )

    # Frequency-axis broadcasting (1, 1, 2)
    w_freq = np.array([[[0.5, 2.0]]])
    expected = 0.5 * (
        0.25 * float(np.sum(np.abs(r[:, :, 0]) ** 2))
        + 4.0 * float(np.sum(np.abs(r[:, :, 1]) ** 2))
    )
    assert weighted_least_squares_objective(r, w_freq) == pytest.approx(expected)

    # Gaussian NLL with per-component sigma matches inverse-std weighted LS: w = 1/sigma
    sigma = 0.25
    nll = gaussian_nll_objective(r, sigma)
    assert nll == pytest.approx(float(np.sum(np.abs(r) ** 2)) / (2.0 * sigma**2))
    assert nll == pytest.approx(weighted_least_squares_objective(r, 1.0 / sigma))

    # Reject invalid weights and invalid sigma
    with pytest.raises(ValueError, match="non-negative"):
        weighted_least_squares_objective(r, -1.0)
    with pytest.raises(ValueError, match="real-valued"):
        weighted_least_squares_objective(r, np.ones_like(r, dtype=np.complex128))
    with pytest.raises(ValueError, match="broadcast"):
        weighted_least_squares_objective(r, np.ones((3, 3)))
    with pytest.raises(ValueError, match="finite"):
        weighted_least_squares_objective(r, np.nan)
    with pytest.raises(ValueError, match="strictly positive"):
        gaussian_nll_objective(r, 0.0)


def test_residual_metrics_breakdown_and_error_handling() -> None:
    pred = np.array(
        [
            [[1.0 + 1.0j, 2.0 - 1.0j], [0.0 + 0.0j, 1.0 + 0.0j]],
            [[0.0 + 2.0j, 1.0 + 1.0j], [2.0 - 2.0j, 0.0 - 1.0j]],
        ]
    )
    obs = np.array(
        [
            [[1.0 + 0.0j, 0.0 - 1.0j], [0.0 + 1.0j, 1.0 + 0.0j]],
            [[0.0 + 0.0j, 1.0 + 0.0j], [1.0 - 2.0j, 0.0 + 0.0j]],
        ]
    )
    bd = objective_breakdown(pred, obs)
    assert bd.weighted is False
    assert bd.objective == pytest.approx(least_squares_objective(pred - obs))
    assert np.sum(bd.objective_by_source) == pytest.approx(bd.objective)
    assert np.sum(bd.objective_by_sensor) == pytest.approx(bd.objective)
    assert np.sum(bd.objective_by_frequency) == pytest.approx(bd.objective)
    assert bd.metrics.norm_by_source.shape == (2,)
    assert bd.metrics.norm_by_sensor.shape == (2,)
    assert bd.metrics.norm_by_frequency.shape == (2,)
    assert bd.metrics.relative_residual_percent == pytest.approx(
        100.0 * bd.metrics.relative_residual
    )

    # Zero observations: relative metrics are None (never NaN/Inf)
    zero_obs = np.zeros_like(pred)
    m_zero = residual_metrics(pred, zero_obs)
    assert m_zero.observed_norm == 0.0
    assert m_zero.relative_residual is None
    assert m_zero.relative_residual_percent is None

    # Shape mismatch, NaN, and Inf rejection
    with pytest.raises(ValueError, match="Shape mismatch"):
        complex_residual(pred, np.zeros((2, 2, 1), dtype=np.complex128))
    bad_nan = pred.copy()
    bad_nan[0, 0, 0] = np.nan + 0.0j
    with pytest.raises(ValueError, match="finite"):
        complex_residual(bad_nan, obs)
    bad_inf = pred.copy()
    bad_inf[0, 0, 0] = 1.0 + 1j * np.inf
    with pytest.raises(ValueError, match="finite"):
        least_squares_objective(bad_inf)


def test_inv001_objective_evaluation_without_ground_truth_access() -> None:
    inv001_dir = Path(__file__).resolve().parents[2] / "experiments" / "inverse" / "INV-001"
    dataset = load_reconstruction_dataset(inv001_dir)
    assert not hasattr(dataset, "true_sound_speed")

    # Compare background prediction against clean and noisy INV-001 observations
    bd_clean = objective_breakdown(dataset.y_background_clean, dataset.y_clean)
    bd_noisy = objective_breakdown(dataset.y_background_clean, dataset.y_noisy)
    assert bd_clean.objective > 0.0
    assert bd_noisy.objective > 0.0
    assert bd_clean.objective != bd_noisy.objective
    assert bd_clean.metrics.norm_by_source.shape == (8,)
    assert bd_clean.metrics.norm_by_sensor.shape == (16,)
    assert bd_clean.metrics.norm_by_frequency.shape == (1,)

    # Gaussian NLL evaluation using recorded noise sigma_component
    sigma_comp = float(dataset.noise_metadata["sigma_component"])
    r_noise = complex_residual(dataset.y_clean, dataset.y_noisy)
    assert gaussian_nll_objective(r_noise, sigma_comp) > 0.0
