"""Smooth sponge absorbing boundary layers and quantitative reflection metrics.

Mathematical Formulation
------------------------
Inside the outer sponge zone, the scalar acoustic wave equation includes a
non-negative damping coefficient ``sigma(x) >= 0`` (units: ``s^-1``):

    (1 / c(x)^2) * (d^2p/dt^2 + sigma(x) * dp/dt) = Laplacian(p) + s_p(x, t)

Discretising ``dp/dt`` with centered differences ``(p^{n+1} - p^{n-1}) / (2*dt)``
and defining ``gamma = 0.5 * sigma * dt >= 0`` yields the explicit update:

    p^{n+1} = (2*p^n - (1 - gamma)*p^{n-1} + dt^2 * c^2 * (Lap_h(p^n) + s^n)) / (1 + gamma)

By Von Neumann analysis, the damping term keeps amplification roots inside or on
the unit circle for all ``gamma >= 0`` under the unchanged CFL bound ``C <= 1``.

WKB Attenuation Scaling:
    With a polynomial taper ``sigma(u) = sigma_max * u^p`` over sponge thickness
    ``L_s = width * dx`` (``u in [0, 1]``), the high-frequency round-trip wall
    attenuation is approximately ``exp(-sigma_max * L_s / (c * (p + 1)))``.
    Setting ``sigma_max = (p + 1) * alpha * c_ref / L_s`` provides scale-invariant
    absorption across acoustic regimes (e.g., water ultrasound vs. dimensionless).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from wave_lab.numerical.grid import Grid1D, Grid2D

OuterWallType = Literal["dirichlet", "neumann"]


@dataclass(frozen=True)
class SpongeConfig:
    """Configuration for polynomial sponge absorbing boundary layers."""

    width: int | tuple[int, int] = 35
    power: float = 3.0
    alpha: float = 6.0
    sigma_max: float | None = None
    outer_boundary: OuterWallType = "dirichlet"

    def __post_init__(self) -> None:
        if isinstance(self.width, tuple):
            if len(self.width) != 2:
                raise ValueError(f"width tuple must have length 2, got {self.width!r}.")
            wx, wy = self.width
            if wx < 1 or wy < 1:
                raise ValueError(f"Sponge widths must be >= 1, got {self.width!r}.")
        else:
            if self.width < 1:
                raise ValueError(f"Sponge width must be >= 1, got {self.width!r}.")
        if not math.isfinite(self.power) or self.power < 1.0:
            raise ValueError(f"power must be finite and >= 1.0, got {self.power!r}.")
        if not math.isfinite(self.alpha) or self.alpha <= 0.0:
            raise ValueError(f"alpha must be finite and > 0, got {self.alpha!r}.")
        if self.sigma_max is not None and (not math.isfinite(self.sigma_max) or self.sigma_max <= 0.0):
            raise ValueError(f"sigma_max must be finite and > 0, got {self.sigma_max!r}.")
        if self.outer_boundary not in ("dirichlet", "neumann"):
            raise ValueError(f"outer_boundary must be 'dirichlet' or 'neumann', got {self.outer_boundary!r}.")

    def widths_1d(self) -> int:
        """Return integer sponge cell width for 1D grids."""
        if isinstance(self.width, tuple):
            raise ValueError("1D sponge requires a scalar integer width, not a 2-tuple.")
        return int(self.width)

    def widths_2d(self) -> tuple[int, int]:
        """Return ``(width_x, width_y)`` cell widths for 2D grids."""
        if isinstance(self.width, tuple):
            return (int(self.width[0]), int(self.width[1]))
        w = int(self.width)
        return (w, w)


@dataclass(frozen=True)
class ReflectionMetrics:
    """Quantitative boundary reflection error metrics vs. reflection-free reference."""

    max_relative_error: float
    l2_relative_error: float
    max_reflection_db: float
    l2_reflection_db: float


def _taper_1d(
    n_points: int,
    width: int,
    spacing: float,
    c_ref: float,
    power: float,
    alpha: float,
    sigma_max: float | None,
) -> np.ndarray:
    """Build a symmetric 1D sponge damping vector ``sigma(x) >= 0`` (units: 1/s)."""
    if 2 * width >= n_points:
        raise ValueError(
            f"Sponge width={width} on both ends leaves no physical interior for n_points={n_points}."
        )
    if not math.isfinite(c_ref) or c_ref <= 0.0:
        raise ValueError(f"c_ref must be finite and > 0, got {c_ref!r}.")

    idx = np.arange(n_points, dtype=np.float64)
    dist_cells = np.maximum(np.maximum(width - idx, idx - (n_points - 1 - width)), 0.0)
    u = dist_cells / float(width)
    thickness = width * spacing
    peak_sigma = (
        float(sigma_max)
        if sigma_max is not None
        else (power + 1.0) * alpha * c_ref / thickness
    )
    return peak_sigma * (u**power)


def build_sponge_damping_1d(
    grid: Grid1D, c_ref: float, config: SpongeConfig | None = None
) -> np.ndarray:
    """Construct the 1D damping field ``sigma(x)`` (1/s) on ``grid``."""
    cfg = SpongeConfig() if config is None else config
    w = cfg.widths_1d()
    return _taper_1d(grid.nx, w, grid.dx, c_ref, cfg.power, cfg.alpha, cfg.sigma_max)


def build_sponge_damping_2d(
    grid: Grid2D, c_ref: float, config: SpongeConfig | None = None
) -> np.ndarray:
    """Construct the additive 2D damping field ``sigma(x, y) = sigma_x + sigma_y`` (1/s)."""
    assert grid.dy is not None
    cfg = SpongeConfig() if config is None else config
    wx, wy = cfg.widths_2d()
    sx = _taper_1d(grid.nx, wx, grid.dx, c_ref, cfg.power, cfg.alpha, cfg.sigma_max)
    sy = _taper_1d(grid.ny, wy, grid.dy, c_ref, cfg.power, cfg.alpha, cfg.sigma_max)
    return sx[:, None] + sy[None, :]


def padded_grid_1d(grid: Grid1D, pad_cells: int) -> Grid1D:
    """Create a 1D grid padded by ``pad_cells`` on both ends preserving interior coordinates."""
    if pad_cells < 1:
        raise ValueError(f"pad_cells must be >= 1, got {pad_cells}.")
    return Grid1D(
        nx=grid.nx + 2 * pad_cells,
        dx=grid.dx,
        x0=grid.x0 - pad_cells * grid.dx,
    )


def padded_grid_2d(grid: Grid2D, pad_x: int, pad_y: int | None = None) -> Grid2D:
    """Create a 2D grid padded on all 4 sides preserving interior node coordinates."""
    px = int(pad_x)
    py = px if pad_y is None else int(pad_y)
    if px < 1 or py < 1:
        raise ValueError(f"pad_x and pad_y must be >= 1, got ({px}, {py}).")
    assert grid.dy is not None
    return Grid2D(
        nx=grid.nx + 2 * px,
        ny=grid.ny + 2 * py,
        dx=grid.dx,
        dy=grid.dy,
        x0=grid.x0 - px * grid.dx,
        y0=grid.y0 - py * grid.dy,
    )


def interior_slice_1d(nx: int, width: int) -> slice:
    """Return the index slice covering the undamped physical interior of a 1D grid."""
    if width < 0 or 2 * width >= nx:
        raise ValueError(f"Invalid width={width} for nx={nx}.")
    return slice(width, nx - width) if width > 0 else slice(None)


def interior_slice_2d(
    shape: tuple[int, int], width: int | tuple[int, int]
) -> tuple[slice, slice]:
    """Return ``(slice_x, slice_y)`` covering the undamped physical interior in 2D."""
    wx, wy = width if isinstance(width, tuple) else (width, width)
    return interior_slice_1d(shape[0], wx), interior_slice_1d(shape[1], wy)


def compute_reflection_metrics(
    probe_traces: ArrayLike, reference_traces: ArrayLike
) -> ReflectionMetrics:
    """Measure boundary reflection error relative to a reflection-free reference trace."""
    approx = np.asarray(probe_traces, dtype=np.float64)
    ref = np.asarray(reference_traces, dtype=np.float64)
    if approx.shape != ref.shape:
        raise ValueError(f"Shape mismatch: {approx.shape} != {ref.shape}.")
    ref_peak = float(np.max(np.abs(ref)))
    ref_norm = float(np.linalg.norm(ref))
    if ref_peak == 0.0 or ref_norm == 0.0:
        raise ValueError("Reference trace must be non-zero to compute relative reflection metrics.")

    diff = approx - ref
    max_rel = float(np.max(np.abs(diff)) / ref_peak)
    l2_rel = float(np.linalg.norm(diff) / ref_norm)
    floor = 1e-16
    return ReflectionMetrics(
        max_relative_error=max_rel,
        l2_relative_error=l2_rel,
        max_reflection_db=20.0 * math.log10(max(max_rel, floor)),
        l2_reflection_db=20.0 * math.log10(max(l2_rel, floor)),
    )
