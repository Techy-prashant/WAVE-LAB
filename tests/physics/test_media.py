"""Tests for constant-density heterogeneous acoustic media builders (Model B)."""

from __future__ import annotations

import numpy as np
import pytest

from wave_lab.numerical.fdtd import solve_1d_fdtd, solve_2d_fdtd
from wave_lab.numerical.grid import Grid1D, Grid2D
from wave_lab.physics.media import AcousticMedium1D, AcousticMedium2D
from wave_lab.physics.sources import PointSource1D, PointSource2D, ricker_wavelet


def test_medium_1d_properties_and_builders() -> None:
    g = Grid1D(nx=101, dx=0.002, x0=0.0)
    base = AcousticMedium1D.homogeneous(g, c0=1500.0, density=1000.0)
    assert np.all(base.c == 1500.0)
    assert base.c_min == 1500.0 and base.c_max == 1500.0
    assert np.allclose(base.contrast, 0.0)
    assert np.allclose(base.bulk_modulus, 1000.0 * 1500.0**2)
    assert np.allclose(base.impedance, 1000.0 * 1500.0)
    assert np.allclose(base.squared_slowness, 1.0 / 1500.0**2)

    gauss = base.with_gaussian_anomaly(center=0.1, sigma=0.015, delta_c=300.0)
    assert base.c_max == 1500.0  # Original remains immutable
    assert gauss.c_max == pytest.approx(1800.0)
    assert gauss.c[0] == pytest.approx(1500.0, abs=1e-6)

    slab_sharp = base.with_slab(x_min=0.06, x_max=0.12, c_value=1800.0)
    assert slab_sharp.c[g.nearest_index(0.09)] == 1800.0
    assert slab_sharp.c[g.nearest_index(0.02)] == 1500.0

    slab_smooth = base.with_slab(x_min=0.06, x_max=0.12, c_value=1800.0, transition_width=0.005)
    assert slab_smooth.c[g.nearest_index(0.06)] == pytest.approx(1650.0, rel=1e-6)

    padded = slab_sharp.with_slab(x_min=0.15, x_max=0.20, c_value=2000.0).padded(10)
    assert padded.grid.nx == g.nx + 20
    assert np.allclose(padded.grid.x[10:-10], g.x)
    assert np.all(padded.c[-10:] == 2000.0)  # Edge-extended without fake drop back to c0


def test_medium_2d_anomalies_and_edge_padding() -> None:
    g = Grid2D(nx=81, ny=61, dx=0.0025, dy=0.0025)
    base = AcousticMedium2D.homogeneous(g, c0=1500.0)

    disk = base.with_disk(center_x=0.10, center_y=0.075, radius=0.02, c_value=1700.0)
    assert disk.c[g.nearest_index(0.10, 0.075)] == 1700.0
    assert disk.c[0, 0] == 1500.0

    smooth_disk = base.with_disk(
        center_x=0.10, center_y=0.075, radius=0.02, c_value=1700.0, transition_width=0.004
    )
    assert 1500.0 < smooth_disk.c[g.nearest_index(0.12, 0.075)] < 1700.0

    rect = base.with_rectangle(0.04, 0.08, 0.05, 0.10, c_value=1350.0)
    assert rect.c[g.nearest_index(0.06, 0.075)] == 1350.0
    assert rect.c[g.nearest_index(0.15, 0.075)] == 1500.0

    layered = base.with_layer(axis="y", position=0.075, c_value=1900.0, side="above")
    assert layered.c[0, 0] == 1500.0
    assert layered.c[0, -1] == 1900.0

    padded = layered.padded(15, 12)
    assert padded.grid.shape == (111, 85)
    X, Y = g.meshgrid()
    Xp, Yp = padded.grid.meshgrid()
    assert np.allclose(Xp[15:-15, 12:-12], X)
    assert np.allclose(Yp[15:-15, 12:-12], Y)
    assert np.all(padded.c[:, -12:] == 1900.0)
    assert np.all(padded.c[:, :12] == 1500.0)


def test_medium_validation_and_fdtd_integration() -> None:
    g = Grid1D(nx=41, dx=0.01)
    with pytest.raises(ValueError):
        AcousticMedium1D.homogeneous(g, c0=0.0)
    with pytest.raises(ValueError):
        AcousticMedium1D.homogeneous(g, c0=1500.0).with_gaussian_anomaly(0.2, 0.05, -1600.0)

    g_other = Grid1D(nx=43, dx=0.01)
    med = AcousticMedium1D.homogeneous(g, c0=1500.0)
    with pytest.raises(ValueError, match="grid"):
        solve_1d_fdtd(g_other, med, total_time=1e-4)

    g2 = Grid2D(nx=41, ny=41, dx=0.005)
    med2 = AcousticMedium2D.homogeneous(g2, c0=1500.0).with_gaussian_anomaly(0.1, 0.1, 0.02, delta_c=200.0)
    src1 = PointSource1D(x=0.2, wavelet=lambda t: ricker_wavelet(t, f0=5000.0))
    src2 = PointSource2D(x=0.1, y=0.1, wavelet=lambda t: ricker_wavelet(t, f0=50_000.0))
    res1 = solve_1d_fdtd(g, med, total_time=1e-4, sources=[src1])
    res2 = solve_2d_fdtd(g2, med2, total_time=2e-5, sources=[src2])
    assert np.all(np.isfinite(res1.final_field))
    assert np.all(np.isfinite(res2.final_field))
