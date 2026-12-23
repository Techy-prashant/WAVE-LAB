"""Explicit second-order central Finite-Difference Time-Domain (FDTD) solvers.

Governing Equation
------------------
Models homogeneous and heterogeneous constant-density linear acoustics
(with optional sponge absorbing damping ``sigma(x) >= 0``):

    (1 / c(x)^2) * (d^2p/dt^2 + sigma(x) * dp/dt) = Laplacian(p) + s_p(x, t)

Discretised with 2nd-order central differences in space and time
(``gamma = 0.5 * sigma * dt``):

    p^{n+1} = (2*p^n - (1 - gamma)*p^{n-1} + dt^2 * c^2 * (Laplacian_h(p^n) + s_p^n)) / (1 + gamma)

The initial step ``n = 0 -> 1`` uses the 2nd-order Taylor expansion

    p^1 = p^0 + dt * v_0 + 0.5 * dt^2 * (c^2 * (Laplacian_h(p^0) + s_p^0) - sigma * v_0)

so initial-value problems preserve second-order temporal accuracy from step 1.
When ``sigma == 0`` (Dirichlet or Neumann boundaries), the update reduces
identically to the undamped leapfrog scheme.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Literal, Sequence

import numpy as np
from numpy.typing import ArrayLike

from wave_lab.numerical.grid import Grid1D, Grid2D
from wave_lab.numerical.stability import (
    StabilityReport,
    compute_cfl_limit,
    validate_fdtd_stability,
)
from wave_lab.physics.boundaries import (
    OuterWallType,
    SpongeConfig,
    build_sponge_damping_1d,
    build_sponge_damping_2d,
)
from wave_lab.physics.media import AcousticMedium1D, AcousticMedium2D
from wave_lab.physics.sources import (
    PointSource1D,
    PointSource2D,
    build_spatial_weights_1d,
    build_spatial_weights_2d,
)

BoundaryType = Literal["dirichlet", "neumann", "sponge"]


@dataclass(frozen=True)
class FDTDResult1D:
    """Output container from a 1D acoustic FDTD simulation."""

    grid: Grid1D
    times: np.ndarray
    final_field: np.ndarray
    stability: StabilityReport
    probe_traces: np.ndarray | None = None
    snapshots: np.ndarray | None = None
    snapshot_times: np.ndarray | None = None


@dataclass(frozen=True)
class FDTDResult2D:
    """Output container from a 2D acoustic FDTD simulation."""

    grid: Grid2D
    times: np.ndarray
    final_field: np.ndarray
    stability: StabilityReport
    probe_traces: np.ndarray | None = None
    snapshots: np.ndarray | None = None
    snapshot_times: np.ndarray | None = None


def _resolve_c_field(
    c: ArrayLike | float | AcousticMedium1D | AcousticMedium2D,
    grid: Grid1D | Grid2D,
) -> np.ndarray:
    """Extract and validate a sound-speed array matching ``grid``."""
    if isinstance(c, (AcousticMedium1D, AcousticMedium2D)):
        if c.grid != grid:
            raise ValueError("Medium grid does not match the solver grid.")
        return c.sound_speed
    c_arr = np.broadcast_to(np.asarray(c, dtype=np.float64), grid.shape).copy()
    if not np.all(np.isfinite(c_arr)) or np.min(c_arr) <= 0.0:
        raise ValueError("Sound-speed field must be finite and strictly positive.")
    return c_arr


def _resolve_initial_field(
    field: ArrayLike | None, shape: tuple[int, ...], name: str
) -> np.ndarray:
    """Return a validated float64 copy of an initial condition array, or zeros."""
    if field is None:
        return np.zeros(shape, dtype=np.float64)
    arr = np.asarray(field, dtype=np.float64)
    if arr.shape != shape:
        raise ValueError(f"{name} shape {arr.shape} does not match grid shape {shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr.copy()


def _resolve_time_stepping(
    c_field: np.ndarray,
    dx: float,
    dy: float | None,
    *,
    dt: float | None,
    nt: int | None,
    total_time: float | None,
    safety_factor: float,
    f_max: float | None,
    min_ppw: float,
    allow_unstable: bool,
) -> tuple[float, int, StabilityReport]:
    """Validate time-stepping parameters and enforce CFL stability."""
    if not math.isfinite(safety_factor) or not (0.0 < safety_factor <= 1.0):
        raise ValueError(f"safety_factor must be in (0, 1], got {safety_factor!r}.")
    if nt is not None and total_time is not None and dt is None:
        raise ValueError("Specify dt when providing both nt and total_time, or omit one.")
    if nt is None and total_time is None:
        raise ValueError("Must specify either total_time or nt.")
    if nt is not None and nt < 1:
        raise ValueError(f"nt must be >= 1, got {nt}.")
    if total_time is not None and (not math.isfinite(total_time) or total_time <= 0.0):
        raise ValueError(f"total_time must be finite and > 0, got {total_time!r}.")

    if dt is None:
        c_max = float(np.max(c_field))
        if not math.isfinite(c_max) or c_max <= 0.0:
            raise ValueError("Sound-speed field must be finite and strictly positive.")
        rec_dt = safety_factor * compute_cfl_limit(c_max, dx, dy)
        assert total_time is not None
        resolved_nt = max(1, math.ceil(total_time / rec_dt))
        resolved_dt = total_time / resolved_nt
    else:
        resolved_dt = float(dt)
        if nt is not None and total_time is not None:
            if not math.isclose(nt * resolved_dt, total_time, rel_tol=1e-9, abs_tol=1e-15):
                raise ValueError(
                    f"Inconsistent time parameters: nt * dt = {nt * resolved_dt} != total_time = {total_time}."
                )
            resolved_nt = int(nt)
        elif total_time is not None:
            resolved_nt = max(1, math.ceil(total_time / resolved_dt))
        else:
            assert nt is not None
            resolved_nt = int(nt)

    report = validate_fdtd_stability(
        c_field,
        dt=resolved_dt,
        dx=dx,
        dy=dy,
        safety_factor=safety_factor,
        f_max=f_max,
        min_ppw=min_ppw,
        allow_unstable=allow_unstable,
    )
    return resolved_dt, resolved_nt, report


def _resolve_boundary_and_damping(
    grid: Grid1D | Grid2D,
    c_field: np.ndarray,
    boundary: BoundaryType,
    sponge: SpongeConfig | None,
) -> tuple[OuterWallType, np.ndarray | None]:
    """Resolve outer wall stencil type and optional sponge damping field."""
    if boundary in ("dirichlet", "neumann"):
        if sponge is not None:
            raise ValueError("sponge configuration is only valid when boundary='sponge'.")
        return boundary, None
    if boundary == "sponge":
        cfg = SpongeConfig() if sponge is None else sponge
        c_ref = float(np.max(c_field))
        if isinstance(grid, Grid1D):
            return cfg.outer_boundary, build_sponge_damping_1d(grid, c_ref, cfg)
        return cfg.outer_boundary, build_sponge_damping_2d(grid, c_ref, cfg)
    raise ValueError(f"Unsupported boundary type {boundary!r}.")


def _laplacian_1d(p: np.ndarray, inv_dx2: float, wall: OuterWallType) -> np.ndarray:
    """Second-order central Laplacian in 1D with Dirichlet or Neumann walls."""
    lap = np.zeros_like(p)
    lap[1:-1] = (p[2:] - 2.0 * p[1:-1] + p[:-2]) * inv_dx2
    if wall == "neumann":
        lap[0] = 2.0 * (p[1] - p[0]) * inv_dx2
        lap[-1] = 2.0 * (p[-2] - p[-1]) * inv_dx2
    elif wall != "dirichlet":
        raise ValueError(f"Unsupported outer wall type {wall!r}.")
    return lap


def _laplacian_2d(
    p: np.ndarray, inv_dx2: float, inv_dy2: float, wall: OuterWallType
) -> np.ndarray:
    """Second-order 5-point central Laplacian in 2D."""
    if wall == "dirichlet":
        lap = np.zeros_like(p)
        lap[1:-1, 1:-1] = (
            (p[2:, 1:-1] - 2.0 * p[1:-1, 1:-1] + p[:-2, 1:-1]) * inv_dx2
            + (p[1:-1, 2:] - 2.0 * p[1:-1, 1:-1] + p[1:-1, :-2]) * inv_dy2
        )
        return lap
    if wall == "neumann":
        padded = np.pad(p, 1, mode="reflect")
        return (
            (padded[2:, 1:-1] - 2.0 * p + padded[:-2, 1:-1]) * inv_dx2
            + (padded[1:-1, 2:] - 2.0 * p + padded[1:-1, :-2]) * inv_dy2
        )
    raise ValueError(f"Unsupported outer wall type {wall!r}.")


def _apply_dirichlet_1d(p: np.ndarray) -> None:
    p[0] = 0.0
    p[-1] = 0.0


def _apply_dirichlet_2d(p: np.ndarray) -> None:
    p[0, :] = 0.0
    p[-1, :] = 0.0
    p[:, 0] = 0.0
    p[:, -1] = 0.0


def _sample_probes_1d(
    p: np.ndarray, probe_weights: list[tuple[tuple[int, int], tuple[float, float]]]
) -> np.ndarray:
    return np.array(
        [w0 * p[i0] + w1 * p[i1] for (i0, i1), (w0, w1) in probe_weights],
        dtype=np.float64,
    )


def _sample_probes_2d(
    p: np.ndarray,
    probe_weights: list[
        tuple[tuple[int, int], tuple[int, int], tuple[float, float], tuple[float, float]]
    ],
) -> np.ndarray:
    return np.array(
        [
            wx0 * wy0 * p[i0, j0]
            + wx1 * wy0 * p[i1, j0]
            + wx0 * wy1 * p[i0, j1]
            + wx1 * wy1 * p[i1, j1]
            for (i0, i1), (j0, j1), (wx0, wx1), (wy0, wy1) in probe_weights
        ],
        dtype=np.float64,
    )


def _infer_f_max(sources: Sequence[PointSource1D | PointSource2D], f_max: float | None) -> float | None:
    if f_max is not None:
        return f_max
    src_fmax = [s.f_max for s in sources if s.f_max is not None]
    return max(src_fmax) if src_fmax else None


def _run_leapfrog_loop(
    shape: tuple[int, ...],
    times: np.ndarray,
    dt: float,
    dt2_c2: np.ndarray,
    src_data: list[tuple[np.ndarray, np.ndarray]],
    has_probes: bool,
    n_probes: int,
    initial_pressure: ArrayLike | None,
    initial_pressure_dt: ArrayLike | None,
    wall: OuterWallType,
    damping: np.ndarray | None,
    laplacian_fn: Callable[[np.ndarray], np.ndarray],
    apply_dirichlet_fn: Callable[[np.ndarray], None],
    sample_probes_fn: Callable[[np.ndarray], np.ndarray],
    snapshot_stride: int | None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Execute the shared 2nd-order Taylor startup + leapfrog (optionally damped) loop."""
    if snapshot_stride is not None and snapshot_stride < 1:
        raise ValueError(f"snapshot_stride must be >= 1 when provided, got {snapshot_stride}.")

    nt = len(times) - 1
    p_curr = _resolve_initial_field(initial_pressure, shape, "initial_pressure")
    v0 = _resolve_initial_field(initial_pressure_dt, shape, "initial_pressure_dt")
    if wall == "dirichlet":
        apply_dirichlet_fn(p_curr)
        apply_dirichlet_fn(v0)

    probe_traces = np.zeros((n_probes, nt + 1), dtype=np.float64) if has_probes else None
    snapshot_list: list[np.ndarray] = []
    snapshot_times_list: list[float] = []

    def record(step_idx: int, field: np.ndarray) -> None:
        if probe_traces is not None:
            probe_traces[:, step_idx] = sample_probes_fn(field)
        if snapshot_stride is not None and step_idx % snapshot_stride == 0:
            snapshot_list.append(field.copy())
            snapshot_times_list.append(float(times[step_idx]))

    def source_term(step_idx: int) -> np.ndarray:
        if not src_data:
            return np.zeros(shape, dtype=np.float64)
        total = np.zeros(shape, dtype=np.float64)
        for weights, wave in src_data:
            total += wave[step_idx] * weights
        return total

    record(0, p_curr)

    rhs0 = laplacian_fn(p_curr) + source_term(0)
    p_next = p_curr + dt * v0 + 0.5 * dt2_c2 * rhs0
    if damping is not None:
        p_next -= 0.5 * (dt * dt) * damping * v0
    if wall == "dirichlet":
        apply_dirichlet_fn(p_next)
    record(1, p_next)

    p_prev = p_curr
    p_curr = p_next

    if damping is not None:
        gamma = 0.5 * dt * damping
        one_minus_gamma = 1.0 - gamma
        inv_one_plus_gamma = 1.0 / (1.0 + gamma)

    for n in range(1, nt):
        rhs = laplacian_fn(p_curr) + source_term(n)
        if damping is None:
            p_next = 2.0 * p_curr - p_prev + dt2_c2 * rhs
        else:
            p_next = (2.0 * p_curr - one_minus_gamma * p_prev + dt2_c2 * rhs) * inv_one_plus_gamma
        if wall == "dirichlet":
            apply_dirichlet_fn(p_next)
        record(n + 1, p_next)
        p_prev, p_curr = p_curr, p_next

    snapshots = np.stack(snapshot_list, axis=0) if snapshot_list else None
    snapshot_times = np.array(snapshot_times_list, dtype=np.float64) if snapshot_times_list else None
    return p_curr, probe_traces, snapshots, snapshot_times


def solve_1d_fdtd(
    grid: Grid1D,
    c: ArrayLike | float | AcousticMedium1D,
    *,
    total_time: float | None = None,
    dt: float | None = None,
    nt: int | None = None,
    sources: Sequence[PointSource1D] = (),
    probes: Sequence[float] = (),
    boundary: BoundaryType = "dirichlet",
    sponge: SpongeConfig | None = None,
    initial_pressure: ArrayLike | None = None,
    initial_pressure_dt: ArrayLike | None = None,
    snapshot_stride: int | None = None,
    safety_factor: float = 0.9,
    f_max: float | None = None,
    min_ppw: float = 10.0,
    allow_unstable: bool = False,
) -> FDTDResult1D:
    """Run an explicit 2nd-order 1D acoustic FDTD simulation."""
    c_field = _resolve_c_field(c, grid)
    wall, damping = _resolve_boundary_and_damping(grid, c_field, boundary, sponge)
    resolved_dt, resolved_nt, stability = _resolve_time_stepping(
        c_field,
        grid.dx,
        None,
        dt=dt,
        nt=nt,
        total_time=total_time,
        safety_factor=safety_factor,
        f_max=_infer_f_max(sources, f_max),
        min_ppw=min_ppw,
        allow_unstable=allow_unstable,
    )

    times = np.arange(resolved_nt + 1, dtype=np.float64) * resolved_dt
    inv_dx2 = 1.0 / (grid.dx * grid.dx)
    dt2_c2 = (resolved_dt * resolved_dt) * (c_field * c_field)
    src_data = [
        (build_spatial_weights_1d(grid, s.x), np.asarray(s.wavelet(times[:-1]), dtype=np.float64))
        for s in sources
    ]
    probe_weights = [grid.interpolation_weights(px) for px in probes]

    final_field, probe_traces, snapshots, snapshot_times = _run_leapfrog_loop(
        shape=grid.shape,
        times=times,
        dt=resolved_dt,
        dt2_c2=dt2_c2,
        src_data=src_data,
        has_probes=len(probes) > 0,
        n_probes=len(probes),
        initial_pressure=initial_pressure,
        initial_pressure_dt=initial_pressure_dt,
        wall=wall,
        damping=damping,
        laplacian_fn=lambda p: _laplacian_1d(p, inv_dx2, wall),
        apply_dirichlet_fn=_apply_dirichlet_1d,
        sample_probes_fn=lambda p: _sample_probes_1d(p, probe_weights),
        snapshot_stride=snapshot_stride,
    )
    return FDTDResult1D(
        grid=grid,
        times=times,
        final_field=final_field,
        stability=stability,
        probe_traces=probe_traces,
        snapshots=snapshots,
        snapshot_times=snapshot_times,
    )


def solve_2d_fdtd(
    grid: Grid2D,
    c: ArrayLike | float | AcousticMedium2D,
    *,
    total_time: float | None = None,
    dt: float | None = None,
    nt: int | None = None,
    sources: Sequence[PointSource2D] = (),
    probes: Sequence[tuple[float, float]] = (),
    boundary: BoundaryType = "dirichlet",
    sponge: SpongeConfig | None = None,
    initial_pressure: ArrayLike | None = None,
    initial_pressure_dt: ArrayLike | None = None,
    snapshot_stride: int | None = None,
    safety_factor: float = 0.9,
    f_max: float | None = None,
    min_ppw: float = 10.0,
    allow_unstable: bool = False,
) -> FDTDResult2D:
    """Run an explicit 2nd-order 2D acoustic FDTD simulation."""
    assert grid.dy is not None
    c_field = _resolve_c_field(c, grid)
    wall, damping = _resolve_boundary_and_damping(grid, c_field, boundary, sponge)
    resolved_dt, resolved_nt, stability = _resolve_time_stepping(
        c_field,
        grid.dx,
        grid.dy,
        dt=dt,
        nt=nt,
        total_time=total_time,
        safety_factor=safety_factor,
        f_max=_infer_f_max(sources, f_max),
        min_ppw=min_ppw,
        allow_unstable=allow_unstable,
    )

    times = np.arange(resolved_nt + 1, dtype=np.float64) * resolved_dt
    inv_dx2 = 1.0 / (grid.dx * grid.dx)
    inv_dy2 = 1.0 / (grid.dy * grid.dy)
    dt2_c2 = (resolved_dt * resolved_dt) * (c_field * c_field)
    src_data = [
        (
            build_spatial_weights_2d(grid, s.x, s.y),
            np.asarray(s.wavelet(times[:-1]), dtype=np.float64),
        )
        for s in sources
    ]
    probe_weights = [grid.interpolation_weights(px, py) for px, py in probes]

    final_field, probe_traces, snapshots, snapshot_times = _run_leapfrog_loop(
        shape=grid.shape,
        times=times,
        dt=resolved_dt,
        dt2_c2=dt2_c2,
        src_data=src_data,
        has_probes=len(probes) > 0,
        n_probes=len(probes),
        initial_pressure=initial_pressure,
        initial_pressure_dt=initial_pressure_dt,
        wall=wall,
        damping=damping,
        laplacian_fn=lambda p: _laplacian_2d(p, inv_dx2, inv_dy2, wall),
        apply_dirichlet_fn=_apply_dirichlet_2d,
        sample_probes_fn=lambda p: _sample_probes_2d(p, probe_weights),
        snapshot_stride=snapshot_stride,
    )
    return FDTDResult2D(
        grid=grid,
        times=times,
        final_field=final_field,
        stability=stability,
        probe_traces=probe_traces,
        snapshots=snapshots,
        snapshot_times=snapshot_times,
    )
