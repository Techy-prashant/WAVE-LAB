"""Quantitative validation of sponge absorbing boundaries and heterogeneous FDTD."""

from __future__ import annotations

import math

import numpy as np
import pytest

from wave_lab.numerical.fdtd import solve_1d_fdtd, solve_2d_fdtd
from wave_lab.numerical.grid import Grid1D, Grid2D
from wave_lab.numerical.stability import compute_cfl_limit
from wave_lab.physics.boundaries import (
    SpongeConfig,
    build_sponge_damping_1d,
    build_sponge_damping_2d,
    compute_reflection_metrics,
    interior_slice_1d,
    interior_slice_2d,
    padded_grid_1d,
    padded_grid_2d,
)
from wave_lab.physics.media import AcousticMedium1D, AcousticMedium2D
from wave_lab.physics.sources import PointSource1D, PointSource2D, ricker_wavelet


def test_sponge_config_and_damping_profile() -> None:
    g1 = Grid1D(nx=101, dx=0.01)
    cfg1 = SpongeConfig(width=20, power=3.0, alpha=6.0)
    sigma1 = build_sponge_damping_1d(g1, c_ref=1500.0, config=cfg1)
    assert np.all(sigma1[interior_slice_1d(g1.nx, 20)] == 0.0)
    assert sigma1[0] == pytest.approx(sigma1[-1])
    assert sigma1[0] > sigma1[10] > 0.0

    g2 = Grid2D(nx=101, ny=81, dx=0.001, dy=0.002)
    cfg2 = SpongeConfig(width=(20, 15), power=3.0, alpha=6.0)
    sigma2 = build_sponge_damping_2d(g2, c_ref=1500.0, config=cfg2)
    assert np.all(sigma2[interior_slice_2d(g2.shape, (20, 15))] == 0.0)
    # Corner equals sum of x- and y-edge maxima
    assert sigma2[0, 0] == pytest.approx(sigma2[0, 40] + sigma2[50, 0])

    with pytest.raises(ValueError):
        SpongeConfig(width=0)
    with pytest.raises(ValueError):
        build_sponge_damping_1d(Grid1D(nx=21, dx=0.01), c_ref=1.0, config=SpongeConfig(width=15))
    with pytest.raises(ValueError, match="sponge"):
        solve_1d_fdtd(g1, c=1.0, total_time=0.1, boundary="dirichlet", sponge=cfg1)


def test_1d_sponge_reflection_benchmark_vs_reflection_free_reference() -> None:
    c0 = 1500.0
    f0 = 100_000.0
    dx = 0.001
    interior = Grid1D(nx=161, dx=dx)  # [0, 0.16] m
    src_pos = 0.08
    probes = [0.08, 0.145]
    t_end = 1.8e-4  # Wavefront travels 0.27 m, bouncing multiple times without a sponge
    wavelet = lambda t: ricker_wavelet(t, f0=f0)
    src = PointSource1D(x=src_pos, wavelet=wavelet, f_max=2.5 * f0)

    dt = 0.85 * compute_cfl_limit(c0, dx)
    nt = math.ceil(t_end / dt)

    # Large reflection-free reference domain
    ref_grid = padded_grid_1d(interior, pad_cells=220)
    res_ref = solve_1d_fdtd(
        ref_grid, c=c0, dt=dt, nt=nt, sources=[src], probes=probes, boundary="dirichlet", min_ppw=5.0
    )

    # Un-damped hard wall on interior domain
    res_hard = solve_1d_fdtd(
        interior, c=c0, dt=dt, nt=nt, sources=[src], probes=probes, boundary="dirichlet", min_ppw=5.0
    )
    hard_metrics = compute_reflection_metrics(res_hard.probe_traces, res_ref.probe_traces)
    assert hard_metrics.max_relative_error > 0.5

    # Sponge layers of width 25, 40, and 60 cells (1.67, 2.67, and 4.0 wavelengths at f0)
    metrics_by_w = {}
    for w in [25, 40, 60]:
        cfg = SpongeConfig(width=w, power=3.0, alpha=6.0)
        res_w = solve_1d_fdtd(
            padded_grid_1d(interior, w),
            c=c0,
            dt=dt,
            nt=nt,
            sources=[src],
            probes=probes,
            boundary="sponge",
            sponge=cfg,
            min_ppw=5.0,
        )
        metrics_by_w[w] = compute_reflection_metrics(res_w.probe_traces, res_ref.probe_traces)

    assert metrics_by_w[25].max_relative_error < 0.15
    assert metrics_by_w[40].max_relative_error < 0.06
    assert metrics_by_w[60].max_relative_error < 0.03
    assert metrics_by_w[60].max_reflection_db < -30.0
    assert (
        metrics_by_w[60].l2_relative_error
        < metrics_by_w[40].l2_relative_error
        < metrics_by_w[25].l2_relative_error
        < hard_metrics.l2_relative_error
    )


def test_2d_sponge_reflection_benchmark_and_energy_dissipation() -> None:
    c0 = 1500.0
    f0 = 100_000.0
    dx = 0.001  # 15 PPW at f0
    interior = Grid2D(nx=141, ny=141, dx=dx)  # [0, 0.14] x [0, 0.14] m
    src_pos = (0.07, 0.07)
    probes = [(0.095, 0.07), (0.125, 0.105)]  # center-ish & near-edge probes
    t_end = 1.5e-4  # Wave travels 0.225 m -> hits all walls and returns across probes if un-damped
    wavelet = lambda t: ricker_wavelet(t, f0=f0)
    src = PointSource2D(x=src_pos[0], y=src_pos[1], wavelet=wavelet, f_max=2.5 * f0)

    dt = 0.85 * compute_cfl_limit(c0, dx, dx)
    nt = math.ceil(t_end / dt)

    # Oversized reflection-free reference
    ref_grid = padded_grid_2d(interior, pad_x=160)
    res_ref = solve_2d_fdtd(
        ref_grid, c=c0, dt=dt, nt=nt, sources=[src], probes=probes, boundary="dirichlet", min_ppw=5.0
    )

    # Hard Dirichlet wall reflection check
    res_hard = solve_2d_fdtd(
        interior, c=c0, dt=dt, nt=nt, sources=[src], probes=probes, boundary="dirichlet", min_ppw=5.0
    )
    m_hard = compute_reflection_metrics(res_hard.probe_traces, res_ref.probe_traces)
    assert m_hard.max_relative_error > 0.25

    # Sponge width 35 & 45
    m_by_width = {}
    for w in [35, 45]:
        cfg = SpongeConfig(width=w, power=3.0, alpha=6.0)
        res_sp = solve_2d_fdtd(
            padded_grid_2d(interior, w),
            c=c0,
            dt=dt,
            nt=nt,
            sources=[src],
            probes=probes,
            boundary="sponge",
            sponge=cfg,
            min_ppw=5.0,
        )
        m_by_width[w] = compute_reflection_metrics(res_sp.probe_traces, res_ref.probe_traces)
        # Verify final interior energy has decayed cleanly (wave left domain without late blow-up)
        interior_field = res_sp.final_field[interior_slice_2d(res_sp.grid.shape, w)]
        assert np.max(np.abs(interior_field)) < 0.05 * np.max(np.abs(res_sp.probe_traces[0]))

    assert m_by_width[35].max_relative_error < 0.02
    assert m_by_width[45].max_relative_error < 0.012
    assert m_by_width[45].max_reflection_db < -38.0
    assert m_by_width[45].l2_relative_error < m_by_width[35].l2_relative_error


def test_2d_heterogeneous_medium_with_sponge_self_convergence_and_reciprocity() -> None:
    # 1. Heterogeneous disk scatterer: sponge vs oversized reflection-free heterogeneous grid
    dx = 0.001
    interior = Grid2D(nx=121, ny=121, dx=dx)
    med_int = AcousticMedium2D.homogeneous(interior, c0=1500.0).with_disk(
        center_x=0.075, center_y=0.06, radius=0.015, c_value=1750.0, transition_width=0.002
    )
    src_a = (0.035, 0.06)
    probe_b = (0.095, 0.08)
    wavelet = lambda t: ricker_wavelet(t, f0=80_000.0)

    med_ref = med_int.padded(140)
    med_sp = med_int.padded(40)
    dt = 0.85 * compute_cfl_limit(med_int.c_max, dx, dx)
    nt = math.ceil(1.4e-4 / dt)

    res_ref = solve_2d_fdtd(
        med_ref.grid,
        med_ref,
        dt=dt,
        nt=nt,
        sources=[PointSource2D(*src_a, wavelet)],
        probes=[probe_b],
        boundary="dirichlet",
    )
    res_sp = solve_2d_fdtd(
        med_sp.grid,
        med_sp,
        dt=dt,
        nt=nt,
        sources=[PointSource2D(*src_a, wavelet)],
        probes=[probe_b],
        boundary="sponge",
        sponge=SpongeConfig(width=40, power=3.0, alpha=6.0),
    )
    het_metrics = compute_reflection_metrics(res_sp.probe_traces, res_ref.probe_traces)
    assert het_metrics.max_relative_error < 0.03
    assert het_metrics.max_reflection_db < -30.0

    # 2. Spatial reciprocity still holds to machine precision with heterogeneous c(x,y) + sponge
    res_swap = solve_2d_fdtd(
        med_sp.grid,
        med_sp,
        dt=dt,
        nt=nt,
        sources=[PointSource2D(*probe_b, wavelet)],
        probes=[src_a],
        boundary="sponge",
        sponge=SpongeConfig(width=40, power=3.0, alpha=6.0),
    )
    assert res_sp.probe_traces is not None and res_swap.probe_traces is not None
    rec_err = np.linalg.norm(res_sp.probe_traces[0] - res_swap.probe_traces[0]) / np.linalg.norm(
        res_sp.probe_traces[0]
    )
    assert rec_err < 1e-12

    # 3. 3-grid Cauchy / Richardson self-convergence for smooth heterogeneous Gaussian anomaly
    lx, ly = 0.16, 0.16
    t_final = 4.5e-5
    dt_base = compute_cfl_limit(1800.0, lx / 40, ly / 40)
    base_nt = math.ceil(t_final / (0.8 * dt_base))
    fields = []
    for scale in [1, 2, 4]:
        n = 40 * scale + 1
        g = Grid2D(nx=n, ny=n, dx=lx / (n - 1), dy=ly / (n - 1))
        med = AcousticMedium2D.homogeneous(g, c0=1500.0).with_gaussian_anomaly(
            0.08, 0.08, 0.02, delta_c=300.0
        )
        X, Y = g.meshgrid()
        u0 = np.sin(math.pi * X / lx) * np.sin(math.pi * Y / ly)
        nt_s = base_nt * scale
        res = solve_2d_fdtd(g, med, dt=t_final / nt_s, nt=nt_s, initial_pressure=u0, boundary="dirichlet")
        fields.append(res.final_field)

    # Compare RMS differences on identical shared coarsest-grid nodes (O(h^2) -> rate ~ 2.0)
    rms = lambda arr: float(np.sqrt(np.mean(arr * arr)))
    diff_12 = rms(fields[0] - fields[1][::2, ::2])
    diff_24 = rms(fields[1][::2, ::2] - fields[2][::4, ::4])
    cauchy_rate = math.log2(diff_12 / diff_24)
    assert cauchy_rate > 1.95
