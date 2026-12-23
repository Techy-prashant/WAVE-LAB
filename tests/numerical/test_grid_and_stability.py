"""Tests for Grid1D, Grid2D, CFL stability checks, and PPW dispersion warnings."""

from __future__ import annotations

import math

import numpy as np
import pytest

from wave_lab.numerical.fdtd import solve_1d_fdtd, solve_2d_fdtd
from wave_lab.numerical.grid import Grid1D, Grid2D
from wave_lab.numerical.stability import (
    StabilityError,
    compute_cfl_limit,
    compute_courant_number,
    points_per_wavelength,
    validate_fdtd_stability,
)
from wave_lab.physics.sources import PointSource2D, ricker_wavelet


def test_grid1d_and_grid2d_geometry() -> None:
    g1 = Grid1D(nx=11, dx=0.02, x0=-0.1)
    assert g1.length == pytest.approx(0.2)
    assert g1.shape == (11,)
    assert g1.x[0] == pytest.approx(-0.1)
    assert g1.x[-1] == pytest.approx(0.1)
    assert g1.nearest_index(0.001) == 5

    g2 = Grid2D(nx=21, ny=11, dx=0.01, dy=0.02, x0=0.0, y0=-0.1)
    assert g2.lx == pytest.approx(0.2)
    assert g2.ly == pytest.approx(0.2)
    assert g2.shape == (21, 11)
    assert g2.cell_area == pytest.approx(2e-4)
    X, Y = g2.meshgrid()
    assert X.shape == (21, 11) and Y.shape == (21, 11)
    assert np.allclose(X[:, 0], g2.x)
    assert np.allclose(Y[0, :], g2.y)

    # Endpoint coordinate clamping
    (i0, i1), (j0, j1), (wx0, wx1), (wy0, wy1) = g2.interpolation_weights(0.2, 0.1)
    assert (i0, i1) == (19, 20) and wx1 == pytest.approx(1.0)
    assert (j0, j1) == (9, 10) and wy1 == pytest.approx(1.0)

    with pytest.raises(ValueError):
        g2.interpolation_weights(0.25, 0.0)
    with pytest.raises(ValueError):
        Grid2D(nx=2, ny=10, dx=0.01)


def test_cfl_limits_1d_and_2d() -> None:
    c_max = 1500.0
    dx = 0.001
    dy = 0.002

    dt1 = compute_cfl_limit(c_max, dx)
    assert compute_courant_number(c_max, dt1, dx) == pytest.approx(1.0)

    dt2_sq = compute_cfl_limit(c_max, dx, dx)
    assert dt2_sq == pytest.approx(dx / (c_max * math.sqrt(2.0)))
    assert compute_courant_number(c_max, dt2_sq, dx, dx) == pytest.approx(1.0)

    dt2_rect = compute_cfl_limit(c_max, dx, dy)
    assert compute_courant_number(c_max, dt2_rect, dx, dy) == pytest.approx(1.0)


def test_stability_validator_enforces_cfl_and_warns_on_low_ppw() -> None:
    c_field = np.full((20, 20), 1500.0)
    dt_limit = compute_cfl_limit(1500.0, 0.001, 0.001)

    rep = validate_fdtd_stability(c_field, dt=0.9 * dt_limit, dx=0.001, dy=0.001, f_max=100_000.0)
    assert rep.is_stable is True
    assert rep.ppw == pytest.approx(15.0)
    assert rep.dispersion_ok is True

    with pytest.raises(StabilityError):
        validate_fdtd_stability(c_field, dt=0.95 * dt_limit, dx=0.001, dy=0.001, safety_factor=0.9)

    with pytest.warns(UserWarning, match="PPW"):
        low_ppw_rep = validate_fdtd_stability(
            c_field, dt=0.5 * dt_limit, dx=0.001, dy=0.001, f_max=300_000.0, min_ppw=10.0
        )
    assert low_ppw_rep.ppw == pytest.approx(5.0)
    assert low_ppw_rep.dispersion_ok is False
    assert points_per_wavelength(1500.0, 150_000.0, 0.001, 0.002) == pytest.approx(5.0)


def test_deliberate_cfl_violation_causes_numerical_blowup() -> None:
    # 1D blow-up above CFL = 1
    g1 = Grid1D(nx=51, dx=0.02)
    u0 = np.sin(math.pi * g1.x / g1.length)
    dt_bad_1d = 1.05 * compute_cfl_limit(1.0, g1.dx)
    res1 = solve_1d_fdtd(
        g1, c=1.0, dt=dt_bad_1d, nt=200, initial_pressure=u0, allow_unstable=True
    )
    assert res1.stability.is_stable is False
    assert np.max(np.abs(res1.final_field)) > 1e6

    # 2D blow-up above CFL = 1/sqrt(2)
    g2 = Grid2D(nx=31, ny=31, dx=0.002)
    dt_bad_2d = 1.05 * compute_cfl_limit(1500.0, g2.dx, g2.dy)
    src = PointSource2D(x=0.03, y=0.03, wavelet=lambda t: ricker_wavelet(t, f0=100_000.0))
    res2 = solve_2d_fdtd(
        g2, c=1500.0, dt=dt_bad_2d, nt=250, sources=[src], allow_unstable=True
    )
    assert res2.stability.is_stable is False
    assert np.max(np.abs(res2.final_field)) > 1e6
