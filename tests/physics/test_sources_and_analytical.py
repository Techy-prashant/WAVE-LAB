"""Tests for wavelets, point-source normalization, and analytical solutions."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad

from wave_lab.numerical.grid import Grid1D, Grid2D
from wave_lab.physics.analytical import (
    dalembert_initial_displacement_1d,
    point_source_1d_freespace,
    point_source_2d_freespace,
    standing_wave_1d,
    standing_wave_2d,
)
from wave_lab.physics.sources import (
    build_spatial_weights_1d,
    build_spatial_weights_2d,
    gaussian_derivative_wavelet,
    ricker_wavelet,
    tone_burst_wavelet,
)


def test_ricker_wavelet_properties() -> None:
    f0 = 100_000.0
    t0 = 1.5 / f0
    t = np.linspace(0.0, 4.0 / f0, 4001)
    w = ricker_wavelet(t, f0=f0, t0=t0, amplitude=2.5)

    assert np.isclose(ricker_wavelet(t0, f0=f0, t0=t0, amplitude=2.5), 2.5)
    assert abs(w[0]) < 1e-7
    # Zero DC integral
    integral = np.trapezoid(w, t)
    assert abs(integral) < 1e-6 * np.trapezoid(np.abs(w), t)
    # Spectral peak near f0
    freqs = np.fft.rfftfreq(len(t), d=t[1] - t[0])
    peak_freq = freqs[int(np.argmax(np.abs(np.fft.rfft(w))))]
    assert abs(peak_freq - f0) / f0 < 0.05


def test_gaussian_derivative_and_tone_burst_properties() -> None:
    f0 = 80_000.0
    t = np.linspace(0.0, 5.0 / f0, 5001)
    g = gaussian_derivative_wavelet(t, f0=f0, amplitude=3.0)
    assert np.isclose(np.max(np.abs(g)), 3.0, rtol=1e-4)
    assert abs(np.trapezoid(g, t)) < 1e-6 * np.trapezoid(np.abs(g), t)

    tb = tone_burst_wavelet(t, f0=f0, n_cycles=4.0, amplitude=1.2)
    freqs = np.fft.rfftfreq(len(t), d=t[1] - t[0])
    peak_freq = freqs[int(np.argmax(np.abs(np.fft.rfft(tb))))]
    assert abs(peak_freq - f0) / f0 < 0.05


@pytest.mark.parametrize("bad_f0", [0.0, -10.0, float("nan"), float("inf")])
def test_wavelet_rejects_invalid_frequency(bad_f0: float) -> None:
    with pytest.raises(ValueError):
        ricker_wavelet(np.array([0.0, 1.0]), f0=bad_f0)


def test_spatial_source_normalization_1d_and_2d() -> None:
    g1 = Grid1D(nx=41, dx=0.005, x0=-0.1)
    for x_s in [-0.1, -0.023, 0.0, 0.071, 0.1]:
        w1 = build_spatial_weights_1d(g1, x_s)
        assert np.all(w1 >= 0.0)
        assert np.isclose(np.sum(w1) * g1.dx, 1.0, atol=1e-14)
        assert np.isclose(np.sum(g1.x * w1) * g1.dx, x_s, atol=1e-14)

    g2 = Grid2D(nx=31, ny=25, dx=0.004, dy=0.005, x0=-0.02, y0=0.01)
    X, Y = g2.meshgrid()
    for xs, ys in [(-0.02, 0.01), (0.013, 0.057), (0.1, 0.13)]:
        w2 = build_spatial_weights_2d(g2, xs, ys)
        assert np.all(w2 >= 0.0)
        assert np.isclose(np.sum(w2) * g2.cell_area, 1.0, atol=1e-14)
        assert np.isclose(np.sum(X * w2) * g2.cell_area, xs, atol=1e-14)
        assert np.isclose(np.sum(Y * w2) * g2.cell_area, ys, atol=1e-14)


def test_standing_waves_satisfy_pde_and_boundaries() -> None:
    x = np.linspace(0.0, 0.2, 201)
    p1 = standing_wave_1d(x, t=1e-4, c=1500.0, length=0.2, mode=2, amplitude=1.5)
    assert abs(p1[0]) < 1e-15 and abs(p1[-1]) < 1e-15

    g2 = Grid2D(nx=41, ny=31, dx=0.005, dy=0.004)
    X, Y = g2.meshgrid()
    p2 = standing_wave_2d(X, Y, t=2e-5, c=1500.0, lx=g2.lx, ly=g2.ly, mode_x=2, mode_y=3)
    assert np.max(np.abs(p2[0, :])) < 1e-15
    assert np.max(np.abs(p2[-1, :])) < 1e-15
    assert np.max(np.abs(p2[:, 0])) < 1e-15
    assert np.max(np.abs(p2[:, -1])) < 1e-15


def test_dalembert_splits_symmetric_pulse() -> None:
    x = np.linspace(-1.0, 1.0, 1001)
    profile = lambda z: np.exp(-((z / 0.05) ** 2))
    p = dalembert_initial_displacement_1d(x, t=0.4, c=1.0, initial_profile=profile)
    assert np.isclose(p[np.argmin(np.abs(x - 0.4))], 0.5, atol=1e-4)
    assert np.isclose(p[np.argmin(np.abs(x + 0.4))], 0.5, atol=1e-4)
    assert abs(p[np.argmin(np.abs(x))]) < 1e-10


def test_2d_greens_quadrature_matches_independent_scipy_quad() -> None:
    c = 1500.0
    f0 = 100_000.0
    wavelet = lambda t: ricker_wavelet(t, f0=f0)
    x_s, y_s = 0.0, 0.0
    x_r, y_r = 0.03, 0.04
    r = math.hypot(x_r - x_s, y_r - y_s)
    tau_r = r / c

    test_times = np.array([0.8 * tau_r, tau_r + 0.2e-5, tau_r + 1.5e-5, tau_r + 4.0e-5])
    ours = point_source_2d_freespace(x_r, y_r, test_times, x_s, y_s, c=c, wavelet_fn=wavelet)

    assert ours[0] == 0.0
    for idx in range(1, len(test_times)):
        t_val = float(test_times[idx])
        ref, _ = quad(
            lambda tau: wavelet(tau) / (2.0 * math.pi * math.sqrt((t_val - tau) ** 2 - tau_r**2)),
            0.0,
            t_val - tau_r,
            epsabs=1e-11,
            epsrel=1e-10,
            limit=200,
        )
        assert np.isclose(ours[idx], ref, rtol=1e-8, atol=1e-10)

    with pytest.raises(ValueError):
        point_source_2d_freespace(0.0, 0.0, 1e-4, 0.0, 0.0, c=c, wavelet_fn=wavelet)


def test_1d_greens_freespace_causality() -> None:
    c = 1.0
    wavelet = lambda t: gaussian_derivative_wavelet(t, f0=5.0)
    t = np.linspace(0.0, 1.0, 201)
    p = point_source_1d_freespace(x=0.3, t=t, x_s=0.0, c=c, wavelet_fn=wavelet)
    assert np.all(p[t <= 0.3] == 0.0)
    assert np.max(np.abs(p[t > 0.3])) > 1e-3


def test_greens_late_time_quadrature_accuracy() -> None:
    # Verify late-time accuracy when t >> pulse_duration (e.g., 100-500 cycles later)
    c = 1500.0
    f0 = 100_000.0
    wavelet = lambda t: ricker_wavelet(t, f0=f0)
    r = 0.03
    tau_r = r / c

    for t_val in [1.0e-3, 5.0e-3]:
        s_max = math.sqrt(t_val - tau_r)
        ref_2d, _ = quad(
            lambda s: wavelet(t_val - tau_r - s * s) / (math.pi * math.sqrt(2.0 * tau_r + s * s)),
            0.0,
            s_max,
            points=[math.sqrt(max(0.0, t_val - tau_r - 1.5 / f0))],
            epsabs=1e-13,
            epsrel=1e-11,
            limit=500,
        )
        auto_2d = float(point_source_2d_freespace(r, 0.0, t_val, 0.0, 0.0, c=c, wavelet_fn=wavelet))
        supp_2d = float(
            point_source_2d_freespace(
                r, 0.0, t_val, 0.0, 0.0, c=c, wavelet_fn=wavelet, support=(0.0, 5.0 / f0)
            )
        )
        assert abs(auto_2d - ref_2d) < 1e-12
        assert abs(supp_2d - ref_2d) < 1e-12

        ref_1d, _ = quad(
            lambda tau: 0.5 * c * wavelet(tau),
            0.0,
            t_val - tau_r,
            points=[1.5 / f0],
            epsabs=1e-13,
            epsrel=1e-11,
            limit=500,
        )
        auto_1d = float(point_source_1d_freespace(r, t_val, x_s=0.0, c=c, wavelet_fn=wavelet))
        supp_1d = float(
            point_source_1d_freespace(
                r, t_val, x_s=0.0, c=c, wavelet_fn=wavelet, support=(0.0, 5.0 / f0)
            )
        )
        assert abs(auto_1d - ref_1d) < 1e-10
        assert abs(supp_1d - ref_1d) < 1e-10
