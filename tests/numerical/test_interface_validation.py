"""Normal-incidence planar interface validation and visualisation smoke tests.

Assumptions Tested
------------------
The analytical pressure coefficients

    R = (c2 - c1) / (c2 + c1),     T = 1 + R = 2 * c2 / (c1 + c2)

apply strictly to **normal incidence**, **constant-density** media (rho_1 == rho_2),
and the scalar pressure convention ``(1/c^2) p_tt - Laplacian(p) = s_p``.
"""

from __future__ import annotations

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from wave_lab.measurements.frequency import extract_fft_spectrum, extract_phasors
from wave_lab.measurements.sensors import SensorArray1D, SensorArray2D
from wave_lab.numerical.fdtd import solve_1d_fdtd, solve_2d_fdtd
from wave_lab.numerical.grid import Grid1D, Grid2D
from wave_lab.numerical.stability import compute_cfl_limit
from wave_lab.physics.boundaries import SpongeConfig
from wave_lab.physics.media import AcousticMedium1D, AcousticMedium2D
from wave_lab.physics.sources import PointSource1D, PointSource2D, ricker_wavelet
from wave_lab.visualization import (
    plot_frequency_amplitude,
    plot_frequency_phase,
    plot_seismograms,
    plot_wavefield_1d,
    plot_wavefield_2d,
)


@pytest.mark.parametrize("c2", [2100.0, 1100.0, 1500.0])
def test_1d_normal_incidence_interface_reflection_and_transmission(c2: float) -> None:
    c1 = 1500.0
    f0 = 100_000.0
    dx = 0.0005  # 30 PPW at c1, f0
    interior = Grid1D(nx=601, dx=dx)  # [0, 0.30] m
    sponge = SpongeConfig(width=60, power=3.0, alpha=6.0)

    med_het = AcousticMedium1D.homogeneous(interior, c0=c1).with_slab(0.16, 0.30, c2).padded(60)
    med_hom = AcousticMedium1D.homogeneous(interior, c0=c1).padded(60)
    sensors = SensorArray1D.from_positions(med_het.grid, [0.11, 0.21], sponge=sponge)
    src = PointSource1D(0.06, lambda t: ricker_wavelet(t, f0=f0), f_max=2.5 * f0)

    dt = 0.85 * compute_cfl_limit(max(c1, c2), dx)
    nt = math.ceil(1.6e-4 / dt)
    res_het = solve_1d_fdtd(
        med_het.grid, med_het, dt=dt, nt=nt, sources=[src], probes=sensors.as_probes(), boundary="sponge", sponge=sponge, min_ppw=5.0
    )
    res_hom = solve_1d_fdtd(
        med_hom.grid, med_hom, dt=dt, nt=nt, sources=[src], probes=sensors.as_probes(), boundary="sponge", sponge=sponge, min_ppw=5.0
    )
    assert res_het.probe_traces is not None and res_hom.probe_traces is not None

    # Separate incident, reflected, and transmitted waves via homogeneous reference subtraction
    p_inc = res_hom.probe_traces[0]
    p_refl = res_het.probe_traces[0] - p_inc
    p_trans = res_het.probe_traces[1]

    r_exact = (c2 - c1) / (c2 + c1)
    t_exact = (2.0 * c2) / (c1 + c2)

    ph_inc = extract_phasors(res_hom.times, p_inc, f0, allow_t0=True)
    ph_refl = extract_phasors(res_het.times, p_refl, f0, allow_t0=True)
    ph_trans = extract_phasors(res_het.times, p_trans, f0, allow_t0=True)

    if c2 == c1:
        # Homogeneous control: identically zero reflection, unit DFT transmission
        assert np.max(np.abs(p_refl)) == 0.0
        assert float(ph_trans.amplitudes[0] / ph_inc.amplitudes[0]) == pytest.approx(1.0, rel=0.01)
        return

    r_dft = float(ph_refl.amplitudes[0] / ph_inc.amplitudes[0])
    t_dft = float(ph_trans.amplitudes[0] / ph_inc.amplitudes[0])
    assert r_dft == pytest.approx(abs(r_exact), rel=0.02)
    assert t_dft == pytest.approx(t_exact, rel=0.02)

    # Verify reflection polarity (positive for c2 > c1, inverted for c2 < c1)
    idx_r = int(np.argmax(np.abs(p_refl)))
    idx_i = int(np.argmax(np.abs(p_inc)))
    measured_sign = np.sign(p_refl[idx_r] * p_inc[idx_i])
    assert measured_sign == np.sign(r_exact)

    # Energy flux balance: R^2 + (c1 / c2) * T^2 == 1
    assert r_dft**2 + (c1 / c2) * t_dft**2 == pytest.approx(1.0, abs=0.025)


def test_2d_planar_interface_normal_incidence_and_visualisation() -> None:
    c1, c2 = 1500.0, 2100.0
    f0 = 80_000.0
    dx = 0.001
    interior = Grid2D(nx=361, ny=201, dx=dx)  # [0, 0.36] x [0, 0.20]
    sponge = SpongeConfig(width=35, power=3.0, alpha=6.0)

    med_het = AcousticMedium2D.homogeneous(interior, c0=c1).with_layer("y", 0.11, c2, side="above").padded(35)
    med_hom = AcousticMedium2D.homogeneous(interior, c0=c1).padded(35)
    sensors = SensorArray2D.from_positions(med_het.grid, [(0.18, 0.085), (0.18, 0.135)], sponge=sponge)

    # Wide horizontal line source launches a normal-incidence plane wave at centerline x=0.18 m
    w_fn = lambda t: ricker_wavelet(t, f0=f0)
    srcs = [PointSource2D(float(x), 0.06, wavelet=w_fn) for x in np.linspace(0.01, 0.35, 341)]
    dt = 0.85 * compute_cfl_limit(c2, dx, dx)
    nt = math.ceil(8.5e-5 / dt)

    res_het = solve_2d_fdtd(
        med_het.grid, med_het, dt=dt, nt=nt, sources=srcs, probes=sensors.as_probes(), boundary="sponge", sponge=sponge
    )
    res_hom = solve_2d_fdtd(
        med_hom.grid, med_hom, dt=dt, nt=nt, sources=srcs, probes=sensors.as_probes(), boundary="sponge", sponge=sponge
    )
    assert res_het.probe_traces is not None and res_hom.probe_traces is not None

    p_inc = res_hom.probe_traces[0]
    p_refl = res_het.probe_traces[0] - p_inc
    p_trans = res_het.probe_traces[1]

    ph_inc = extract_phasors(res_hom.times, p_inc, f0, allow_t0=True)
    ph_refl = extract_phasors(res_het.times, p_refl, f0, allow_t0=True)
    ph_trans = extract_phasors(res_het.times, p_trans, f0, allow_t0=True)

    r_exact = (c2 - c1) / (c2 + c1)
    t_exact = (2.0 * c2) / (c1 + c2)
    r_dft = float(ph_refl.amplitudes[0] / ph_inc.amplitudes[0])
    t_dft = float(ph_trans.amplitudes[0] / ph_inc.amplitudes[0])
    assert r_dft == pytest.approx(r_exact, rel=0.035)
    assert t_dft == pytest.approx(t_exact, rel=0.025)

    # Smoke-test all visualisation helpers without persisting files
    freqs, spec = extract_fft_spectrum(res_het.times, np.stack([p_inc, p_refl, p_trans]), allow_t0=True)
    f1, _ = plot_wavefield_1d(Grid1D(nx=11, dx=0.1), np.zeros(11))
    f2, _ = plot_wavefield_2d(med_het.grid, res_het.final_field, sensor_positions=sensors.positions)
    f3, _ = plot_seismograms(res_het.times, np.stack([p_inc, p_refl, p_trans]), labels=["Inc", "Refl", "Trans"])
    f4, _ = plot_frequency_amplitude(freqs, spec, labels=["Inc", "Refl", "Trans"])
    f5, _ = plot_frequency_phase(freqs, spec, labels=["Inc", "Refl", "Trans"])
    for fig in (f1, f2, f3, f4, f5):
        plt.close(fig)
