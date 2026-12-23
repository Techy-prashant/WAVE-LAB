"""Tests for virtual sensor arrays and e^{-i*omega*t} frequency-domain extraction."""

from __future__ import annotations

import math

import numpy as np
import pytest

from wave_lab.measurements.frequency import extract_fft_spectrum, extract_phasors
from wave_lab.measurements.sensors import SensorArray1D, SensorArray2D
from wave_lab.numerical.fdtd import solve_2d_fdtd
from wave_lab.numerical.grid import Grid1D, Grid2D
from wave_lab.physics.boundaries import SpongeConfig
from wave_lab.physics.sources import PointSource2D, ricker_wavelet


def test_sensor_array_1d_geometries_and_sponge_guard() -> None:
    g = Grid1D(nx=101, dx=0.002, x0=0.0)  # [0, 0.20]
    sponge = SpongeConfig(width=15)  # Physical interior [0.03, 0.17]

    pt = SensorArray1D.point(g, 0.10, sponge=sponge)
    lin = SensorArray1D.linear(g, 0.04, 0.16, 5, sponge=sponge)
    assert pt.n_sensors == 1 and lin.n_sensors == 5
    assert np.allclose(lin.positions, [0.04, 0.07, 0.10, 0.13, 0.16])

    # Out-of-domain rejected
    with pytest.raises(ValueError):
        SensorArray1D.point(g, 0.25)

    # Inside sponge rejected by default, allowed with override
    with pytest.raises(ValueError, match="sponge"):
        SensorArray1D.point(g, 0.01, sponge=sponge)
    allowed = SensorArray1D.point(g, 0.01, sponge=sponge, allow_in_sponge=True)
    assert allowed.n_sensors == 1


def test_sensor_array_2d_geometries_interpolation_and_fdtd() -> None:
    g = Grid2D(nx=81, ny=81, dx=0.0025, dy=0.0025)  # [0, 0.20] x [0, 0.20]
    sponge = SpongeConfig(width=12)  # Physical interior [0.03, 0.17]^2

    lin = SensorArray2D.linear(g, (0.04, 0.05), (0.16, 0.05), count=4, sponge=sponge)
    ring = SensorArray2D.ring(g, center=(0.10, 0.10), radius=0.05, count=8, sponge=sponge)
    rect = SensorArray2D.grid_array(g, (0.05, 0.15), (0.06, 0.14), 3, 2, sponge=sponge)

    assert lin.n_sensors == 4
    assert ring.n_sensors == 8
    assert rect.n_sensors == 6
    # Ring theta=0 -> (+r, 0), theta=pi/2 -> (0, +r)
    assert np.allclose(ring.positions[0], [0.15, 0.10])
    assert np.allclose(ring.positions[2], [0.10, 0.15])

    with pytest.raises(ValueError, match="sponge"):
        SensorArray2D.ring(g, center=(0.10, 0.10), radius=0.08, count=8, sponge=sponge)

    # Bilinear interpolation is exact for affine fields f(x, y) = 2x - 3y + 1
    X, Y = g.meshgrid()
    affine = 2.0 * X - 3.0 * Y + 1.0
    sampled = ring.sample_field(affine)
    expected = 2.0 * ring.positions[:, 0] - 3.0 * ring.positions[:, 1] + 1.0
    assert np.allclose(sampled, expected, atol=1e-14)

    # Time-series probe recording matches final-field sampling
    src = PointSource2D(0.10, 0.10, wavelet=lambda t: ricker_wavelet(t, f0=60_000.0))
    res = solve_2d_fdtd(
        g, c=1500.0, total_time=2.0e-5, sources=[src], probes=ring.as_probes(), boundary="sponge", sponge=sponge
    )
    assert res.probe_traces is not None
    assert np.allclose(res.probe_traces[:, -1], ring.sample_field(res.final_field), atol=1e-14)


@pytest.mark.parametrize("phi", [0.0, math.pi / 3.0, -math.pi / 2.0, 2.1])
def test_phasor_extraction_amplitude_and_negative_exp_phase(phi: float) -> None:
    # p(t) = Re[A * exp(i * phi) * exp(-i * omega * t)] = A * cos(omega * t - phi)
    f0 = 50_000.0
    amp = 2.75
    dt = 2.0e-7  # f_nyq = 2.5 MHz >> f0
    n_cycles = 10
    n_per_cycle = int(round((1.0 / f0) / dt))
    t = np.arange(n_cycles * n_per_cycle) * dt
    signal = np.real(amp * np.exp(1j * phi) * np.exp(-1j * 2.0 * math.pi * f0 * t))

    meas = extract_phasors(t, signal, f0, allow_t0=True)
    assert meas.amplitudes[0] == pytest.approx(amp, rel=1e-10)
    # Compare wrapped phase difference on the unit circle
    phase_err = np.angle(np.exp(1j * (meas.phases[0] - phi)))
    assert abs(phase_err) < 1e-10

    freqs, spec = extract_fft_spectrum(t, signal, window="rect", allow_t0=True)
    idx = int(np.argmin(np.abs(freqs - f0)))
    assert abs(freqs[idx] - f0) < 1e-6
    assert abs(spec[idx]) == pytest.approx(amp, rel=1e-10)
    assert abs(np.angle(np.exp(1j * (np.angle(spec[idx]) - phi)))) < 1e-10


def test_phasor_transient_exclusion_and_leakage_trim() -> None:
    f0 = 40_000.0
    amp = 1.5
    phi = -0.8
    dt = 2.5e-7
    t = np.arange(2000) * dt  # 0 .. 0.5 ms (20 cycles total)

    # Strong early startup transient that decays by t = 0.2 ms
    transient = 5.0 * np.exp(-t / 2.5e-5)
    steady = amp * np.cos(2.0 * math.pi * f0 * t - phi)
    signal = steady + transient

    # Including t=0 warns and suffers transient contamination
    with pytest.warns(UserWarning, match="transient"):
        contaminated = extract_phasors(t, signal, f0)
    assert abs(contaminated.amplitudes[0] - amp) > 0.02

    # Excluding transient + trimming non-integer cycles removes leakage
    clean = extract_phasors(t, signal, f0, t_start=0.25e-3, t_end=0.483e-3, trim_to_cycles=True)
    assert clean.amplitudes[0] == pytest.approx(amp, rel=1e-3)
    assert abs(clean.amplitudes[0] - amp) < 0.05 * abs(contaminated.amplitudes[0] - amp)
    assert abs(np.angle(np.exp(1j * (clean.phases[0] - phi)))) < 1e-3


def test_frequency_validation_rejects_nyquist_and_bad_windows() -> None:
    t = np.linspace(0.0, 1.0, 101)  # dt = 0.01 -> f_nyq = 50 Hz
    sig = np.sin(2.0 * math.pi * 5.0 * t)
    with pytest.raises(ValueError, match="Nyquist"):
        extract_phasors(t, sig, 50.0, allow_t0=True)
    with pytest.raises(ValueError):
        extract_phasors(t, sig, 5.0, t_start=0.8, t_end=0.2)
