"""Quantitative validation of 1D and 2D FDTD against analytical physics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from wave_lab.numerical.fdtd import solve_1d_fdtd, solve_2d_fdtd
from wave_lab.numerical.grid import Grid1D, Grid2D
from wave_lab.numerical.stability import compute_cfl_limit
from wave_lab.physics.analytical import (
    dalembert_initial_displacement_1d,
    point_source_1d_freespace,
    point_source_2d_freespace,
    standing_wave_1d,
    standing_wave_2d,
)
from wave_lab.physics.sources import (
    PointSource1D,
    PointSource2D,
    gaussian_derivative_wavelet,
    ricker_wavelet,
)


def _relative_l2_error(approx: np.ndarray, exact: np.ndarray) -> float:
    denom = float(np.linalg.norm(exact))
    assert denom > 0.0
    return float(np.linalg.norm(approx - exact) / denom)


def test_1d_dalembert_propagation_speed_and_accuracy() -> None:
    c = 1.5
    grid = Grid1D(nx=401, dx=0.005, x0=-1.0)
    sigma = 0.06
    profile = lambda x: np.exp(-((x / sigma) ** 2))
    u0 = profile(grid.x)

    t_final = 0.35
    res = solve_1d_fdtd(grid, c=c, total_time=t_final, initial_pressure=u0, boundary="dirichlet")
    exact = dalembert_initial_displacement_1d(grid.x, res.times[-1], c=c, initial_profile=profile)

    assert _relative_l2_error(res.final_field, exact) < 2e-3


def test_1d_standing_wave_second_order_convergence() -> None:
    c = 1.0
    length = 1.0
    t_final = 0.8
    errors: list[float] = []

    for nx in [41, 81, 161, 321]:
        dx = length / (nx - 1)
        grid = Grid1D(nx=nx, dx=dx)
        u0 = standing_wave_1d(grid.x, 0.0, c=c, length=length, mode=2)
        dt = 0.5 * dx / c
        nt = int(round(t_final / dt))
        res = solve_1d_fdtd(grid, c=c, dt=dt, nt=nt, initial_pressure=u0, boundary="dirichlet")
        exact = standing_wave_1d(grid.x, res.times[-1], c=c, length=length, mode=2)
        errors.append(_relative_l2_error(res.final_field, exact))

    rates = [math.log2(errors[k] / errors[k + 1]) for k in range(len(errors) - 1)]
    assert all(rate > 1.95 for rate in rates), f"Expected O(h^2), got rates={rates}, errors={errors}"


def test_2d_standing_wave_unequal_spacing_second_order_convergence() -> None:
    c = 1500.0
    lx, ly = 0.2, 0.16
    t_final = 1.2e-4
    errors: list[float] = []

    dt_limit_base = compute_cfl_limit(c, lx / 20, ly / 16)
    base_nt = math.ceil(t_final / (0.8 * dt_limit_base))

    for scale in [1, 2, 4]:
        nx = 20 * scale + 1
        ny = 16 * scale + 1
        dx = lx / (nx - 1)
        dy = ly / (ny - 1)
        grid = Grid2D(nx=nx, ny=ny, dx=dx, dy=dy)
        X, Y = grid.meshgrid()
        u0 = standing_wave_2d(X, Y, 0.0, c=c, lx=lx, ly=ly, mode_x=2, mode_y=1)
        nt = base_nt * scale
        dt = t_final / nt
        res = solve_2d_fdtd(grid, c=c, dt=dt, nt=nt, initial_pressure=u0, boundary="dirichlet")
        exact = standing_wave_2d(X, Y, res.times[-1], c=c, lx=lx, ly=ly, mode_x=2, mode_y=1)
        errors.append(_relative_l2_error(res.final_field, exact))

    rates = [math.log2(errors[k] / errors[k + 1]) for k in range(len(errors) - 1)]
    assert all(rate > 1.95 for rate in rates), f"Expected O(h^2), got rates={rates}, errors={errors}"


def test_1d_temporal_timestep_convergence() -> None:
    # Isolate pure temporal truncation error O(dt^2) by comparing against the exact
    # semi-discrete spatial ODE solution (where k_tilde = (2/dx)*sin(k*dx/2)), avoiding
    # the 1D magic-step cancellation (C^2 - 1) against spatial error.
    c = 1.0
    length = 1.0
    grid = Grid1D(nx=101, dx=length / 100)
    k = 4.0 * math.pi / length
    k_tilde = (2.0 / grid.dx) * math.sin(0.5 * k * grid.dx)
    omega_semi = c * k_tilde
    u0 = np.sin(k * grid.x)
    t_final = 1.2
    exact_semi = u0 * math.cos(omega_semi * t_final)

    dt_max = compute_cfl_limit(c, grid.dx)
    base_nt = math.ceil(t_final / (0.8 * dt_max))
    errors: list[float] = []
    for factor in [1, 2, 4, 8]:
        nt = base_nt * factor
        dt = t_final / nt
        res = solve_1d_fdtd(grid, c=c, dt=dt, nt=nt, initial_pressure=u0, boundary="dirichlet")
        errors.append(_relative_l2_error(res.final_field, exact_semi))

    rates = [math.log2(errors[k] / errors[k + 1]) for k in range(len(errors) - 1)]
    assert all(rate > 1.99 for rate in rates), f"Expected O(dt^2), got rates={rates}, errors={errors}"


def test_1d_magic_time_step_machine_precision() -> None:
    # When Courant number C == 1 in 1D, temporal and spatial dispersion cancel identically.
    c = 1.5
    grid = Grid1D(nx=201, dx=0.01, x0=-1.0)
    profile = lambda x: np.exp(-((x / 0.1) ** 2))
    u0 = profile(grid.x)
    dt = grid.dx / c  # C == 1.0
    res = solve_1d_fdtd(
        grid, c=c, dt=dt, nt=35, initial_pressure=u0, boundary="dirichlet", safety_factor=1.0
    )
    exact = dalembert_initial_displacement_1d(grid.x, res.times[-1], c=c, initial_profile=profile)
    assert _relative_l2_error(res.final_field, exact) < 1e-13


def test_2d_neumann_cosine_mode_accuracy_and_convergence() -> None:
    c = 1.0
    lx, ly = 1.0, 1.0
    t_final = 0.7
    dt_limit_base = compute_cfl_limit(c, lx / 40, ly / 40)
    base_nt = math.ceil(t_final / (0.8 * dt_limit_base))
    errors: list[float] = []

    for scale in [1, 2, 4]:
        n = 40 * scale + 1
        grid = Grid2D(nx=n, ny=n, dx=lx / (n - 1), dy=ly / (n - 1))
        X, Y = grid.meshgrid()
        omega = c * math.hypot(math.pi / lx, 2.0 * math.pi / ly)
        u0 = np.cos(math.pi * X / lx) * np.cos(2.0 * math.pi * Y / ly)
        nt = base_nt * scale
        dt = t_final / nt
        res = solve_2d_fdtd(grid, c=c, dt=dt, nt=nt, initial_pressure=u0, boundary="neumann")
        exact = u0 * math.cos(omega * res.times[-1])
        errors.append(_relative_l2_error(res.final_field, exact))

    rates = [math.log2(errors[k] / errors[k + 1]) for k in range(len(errors) - 1)]
    assert errors[-1] < 1e-3
    assert all(rate > 1.95 for rate in rates), f"Expected O(h^2), got rates={rates}, errors={errors}"


def test_1d_point_source_scaling_invariance_and_greens_accuracy() -> None:
    c = 1.0
    f0 = 4.0
    wavelet = lambda t: gaussian_derivative_wavelet(t, f0=f0)
    x_s, x_probe = 1.5, 2.1
    t_end = 1.2

    errors: list[float] = []
    peaks: list[float] = []
    for nx in [301, 601]:
        dx = 3.0 / (nx - 1)  # PPW(f_max=10 Hz) = 10 and 20
        grid = Grid1D(nx=nx, dx=dx)
        src = PointSource1D(x=x_s, wavelet=wavelet, f_max=2.5 * f0)
        res = solve_1d_fdtd(grid, c=c, total_time=t_end, sources=[src], probes=[x_probe])
        assert res.probe_traces is not None
        exact = point_source_1d_freespace(x_probe, res.times, x_s=x_s, c=c, wavelet_fn=wavelet)
        errors.append(_relative_l2_error(res.probe_traces[0], exact))
        peaks.append(float(np.max(np.abs(res.probe_traces[0]))))

    assert errors[0] < 0.025
    assert errors[1] < errors[0] * 0.35
    assert np.isclose(peaks[0], peaks[1], rtol=0.02)


def test_2d_water_ultrasound_point_source_matches_analytical_greens_and_wake() -> None:
    # Water/ultrasound SI regime: c0 = 1500 m/s, f0 = 100 kHz -> lambda0 = 15 mm.
    c0 = 1500.0
    f0 = 100_000.0
    wavelet = lambda t: ricker_wavelet(t, f0=f0)

    lx = 0.24
    src_pos = (0.1203, 0.1197)
    probe_near = (0.1452, 0.1201)  # r1 ~ 24.9 mm
    probe_far = (0.1651, 0.1198)   # r2 ~ 44.8 mm
    t_end = 5.5e-5

    errors_near: list[float] = []
    errors_far: list[float] = []
    for nx in [241, 481]:  # dx = 1.0 mm (15 PPW at f0), then 0.5 mm (30 PPW at f0, 12 at 2.5*f0)
        dx = lx / (nx - 1)
        grid = Grid2D(nx=nx, ny=nx, dx=dx)
        src = PointSource2D(x=src_pos[0], y=src_pos[1], wavelet=wavelet, f_max=2.5 * f0)
        res = solve_2d_fdtd(
            grid,
            c=c0,
            total_time=t_end,
            sources=[src],
            probes=[probe_near, probe_far],
            f_max=2.5 * f0 if nx == 481 else f0,
            min_ppw=10.0,
        )
        assert res.probe_traces is not None
        exact_near = point_source_2d_freespace(
            probe_near[0], probe_near[1], res.times, src_pos[0], src_pos[1], c=c0, wavelet_fn=wavelet
        )
        exact_far = point_source_2d_freespace(
            probe_far[0], probe_far[1], res.times, src_pos[0], src_pos[1], c=c0, wavelet_fn=wavelet
        )

        err_near = _relative_l2_error(res.probe_traces[0], exact_near)
        err_far = _relative_l2_error(res.probe_traces[1], exact_far)
        errors_near.append(err_near)
        errors_far.append(err_far)

        # Cylindrical spreading: far peak < near peak; near peak matches analytical closely
        assert np.max(np.abs(res.probe_traces[1])) < np.max(np.abs(res.probe_traces[0]))
        assert np.isclose(
            np.max(np.abs(res.probe_traces[0])), np.max(np.abs(exact_near)), rtol=0.025
        )
        # Non-zero trailing 2D wake after main Ricker pulse passes at near probe
        wake_mask = res.times > 4.2e-5
        assert _relative_l2_error(res.probe_traces[0][wake_mask], exact_near[wake_mask]) < 0.08

    # Both probes refine ~4x when dx halves and achieve < 4% error at dx = 0.5 mm
    assert errors_near[1] < 0.025 and errors_far[1] < 0.04
    assert errors_near[1] < errors_near[0] * 0.3
    assert errors_far[1] < errors_far[0] * 0.3


def test_2d_symmetry_and_heterogeneous_reciprocity() -> None:
    grid = Grid2D(nx=81, ny=81, dx=0.0025)
    src = PointSource2D(x=0.1, y=0.1, wavelet=lambda t: ricker_wavelet(t, f0=80_000.0))
    res_sym = solve_2d_fdtd(grid, c=1500.0, total_time=4.0e-5, sources=[src])
    f = res_sym.final_field
    assert np.allclose(f, f.T, atol=1e-13)
    assert np.allclose(f, f[::-1, :], atol=1e-13)
    assert np.allclose(f, f[:, ::-1], atol=1e-13)

    X, Y = grid.meshgrid()
    c_het = 1500.0 + 250.0 * np.exp(-(((X - 0.11) / 0.025) ** 2 + ((Y - 0.09) / 0.025) ** 2))
    pos_a = (0.06, 0.07)
    pos_b = (0.14, 0.13)
    wavelet = lambda t: ricker_wavelet(t, f0=60_000.0)

    dt = 0.8 * compute_cfl_limit(float(np.max(c_het)), grid.dx, grid.dy)
    res_ab = solve_2d_fdtd(
        grid,
        c=c_het,
        dt=dt,
        nt=200,
        sources=[PointSource2D(pos_a[0], pos_a[1], wavelet=wavelet)],
        probes=[pos_b],
    )
    res_ba = solve_2d_fdtd(
        grid,
        c=c_het,
        dt=dt,
        nt=200,
        sources=[PointSource2D(pos_b[0], pos_b[1], wavelet=wavelet)],
        probes=[pos_a],
    )
    assert res_ab.probe_traces is not None and res_ba.probe_traces is not None
    assert _relative_l2_error(res_ab.probe_traces[0], res_ba.probe_traces[0]) < 1e-12


def test_2d_temporal_timestep_convergence() -> None:
    c = 1500.0
    lx, ly = 0.2, 0.16
    grid = Grid2D(nx=51, ny=41, dx=lx / 50, dy=ly / 40)
    X, Y = grid.meshgrid()
    kx = 2.0 * math.pi / lx
    ky = math.pi / ly
    kx_tilde = (2.0 / grid.dx) * math.sin(0.5 * kx * grid.dx)
    ky_tilde = (2.0 / grid.dy) * math.sin(0.5 * ky * grid.dy)
    omega_semi = c * math.hypot(kx_tilde, ky_tilde)

    u0 = np.sin(kx * X) * np.sin(ky * Y)
    t_final = 1.2e-4
    exact_semi = u0 * math.cos(omega_semi * t_final)

    dt_max = compute_cfl_limit(c, grid.dx, grid.dy)
    base_nt = math.ceil(t_final / (0.8 * dt_max))
    errors: list[float] = []
    for factor in [1, 2, 4]:
        nt = base_nt * factor
        dt = t_final / nt
        res = solve_2d_fdtd(grid, c=c, dt=dt, nt=nt, initial_pressure=u0, boundary="dirichlet")
        errors.append(_relative_l2_error(res.final_field, exact_semi))

    rates = [math.log2(errors[k] / errors[k + 1]) for k in range(len(errors) - 1)]
    assert all(rate > 1.99 for rate in rates), f"Expected O(dt^2), got rates={rates}, errors={errors}"


def test_initial_pressure_dt_nonzero_velocity_and_snapshots() -> None:
    # Exact solution p(x, t) = sin(omega * t) * sin(k * x) has p(x, 0) = 0, p_t(x, 0) = omega * sin(k * x)
    c = 1.0
    length = 1.0
    t_final = 0.4
    errors: list[float] = []
    for nx in [41, 81, 161]:
        dx = length / (nx - 1)
        grid = Grid1D(nx=nx, dx=dx)
        k = 2.0 * math.pi / length
        omega = c * k
        v0 = omega * np.sin(k * grid.x)
        dt = 0.5 * dx / c
        nt = int(round(t_final / dt))
        res = solve_1d_fdtd(
            grid,
            c=c,
            dt=dt,
            nt=nt,
            initial_pressure=None,
            initial_pressure_dt=v0,
            boundary="dirichlet",
            snapshot_stride=nt // 2,
        )
        exact = math.sin(omega * res.times[-1]) * np.sin(k * grid.x)
        errors.append(_relative_l2_error(res.final_field, exact))
        assert res.snapshots is not None and res.snapshot_times is not None
        assert res.snapshot_times[0] == 0.0
        assert res.snapshot_times[-1] == pytest.approx(res.times[-1])
        assert np.allclose(res.snapshots[-1], res.final_field)

    rates = [math.log2(errors[k] / errors[k + 1]) for k in range(len(errors) - 1)]
    assert all(rate > 1.95 for rate in rates), f"Expected O(h^2), got rates={rates}, errors={errors}"


def test_neumann_interior_reciprocity_and_boundary_quadrature_factor() -> None:
    grid = Grid2D(nx=51, ny=51, dx=0.004)
    X, Y = grid.meshgrid()
    c_het = 1500.0 + 300.0 * np.exp(-(((X - 0.12) / 0.03) ** 2 + ((Y - 0.08) / 0.03) ** 2))
    dt = 0.8 * compute_cfl_limit(float(np.max(c_het)), grid.dx, grid.dy)
    wavelet = lambda t: ricker_wavelet(t, f0=60_000.0)

    # Interior-to-interior reciprocity holds to machine precision even with Neumann wall bounces
    pos_a = (0.04, 0.05)
    pos_b = (0.16, 0.15)
    r_ab = solve_2d_fdtd(
        grid, c=c_het, dt=dt, nt=300, sources=[PointSource2D(*pos_a, wavelet)], probes=[pos_b], boundary="neumann"
    )
    r_ba = solve_2d_fdtd(
        grid, c=c_het, dt=dt, nt=300, sources=[PointSource2D(*pos_b, wavelet)], probes=[pos_a], boundary="neumann"
    )
    assert r_ab.probe_traces is not None and r_ba.probe_traces is not None
    assert _relative_l2_error(r_ab.probe_traces[0], r_ba.probe_traces[0]) < 1e-12

    # When a point source sits directly on a Neumann wall node (half-cell quadrature weight),
    # uniform 1/(dx*dy) source scaling yields 0.5x amplitude vs. boundary-to-interior swap.
    wall_pt = (0.0, 0.10)
    int_pt = (0.10, 0.10)
    r_wi = solve_2d_fdtd(
        grid, c=c_het, dt=dt, nt=300, sources=[PointSource2D(*wall_pt, wavelet)], probes=[int_pt], boundary="neumann"
    )
    r_iw = solve_2d_fdtd(
        grid, c=c_het, dt=dt, nt=300, sources=[PointSource2D(*int_pt, wavelet)], probes=[wall_pt], boundary="neumann"
    )
    assert r_wi.probe_traces is not None and r_iw.probe_traces is not None
    assert np.allclose(r_wi.probe_traces[0], 0.5 * r_iw.probe_traces[0], rtol=1e-12)


def test_conflicting_time_parameters_rejected() -> None:
    grid = Grid1D(nx=21, dx=0.05)
    with pytest.raises(ValueError, match="Inconsistent time parameters"):
        solve_1d_fdtd(grid, c=1.0, dt=0.01, nt=10, total_time=0.5)
