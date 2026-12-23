"""Virtual acoustic sensor arrays and sub-cell field interpolation.

Coordinate & Angle Conventions
------------------------------
- All spatial coordinates are in metres (m), matching ``Grid1D`` / ``Grid2D``.
- In 2D ring arrays, angles ``theta`` are measured in radians counter-clockwise
  from the positive x-axis: ``(x, y) = (cx + r * cos(theta), cy + r * sin(theta))``.
- By default, sensors are validated to lie strictly inside the undamped physical
  interior when a ``SpongeConfig`` is provided (pass ``allow_in_sponge=True``
  only when intentionally probing attenuation inside the sponge layer).
- Interpolation reuses ``Grid1D.interpolation_weights`` and
  ``Grid2D.interpolation_weights`` directly without duplicating grid logic.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike

from wave_lab.numerical.grid import Grid1D, Grid2D
from wave_lab.physics.boundaries import SpongeConfig


def _validate_interior_bounds(
    coords: np.ndarray,
    origins: tuple[float, ...],
    spacings: tuple[float, ...],
    counts: tuple[int, ...],
    widths: tuple[int, ...],
    axis_names: tuple[str, ...],
) -> None:
    """Ensure every sensor lies outside sponge damping layers when required."""
    for axis, (origin, step, n_pts, width, name) in enumerate(
        zip(origins, spacings, counts, widths, axis_names)
    ):
        if 2 * width >= n_pts:
            raise ValueError(
                f"Sponge width={width} leaves no physical interior for n_{name}={n_pts}."
            )
        lo = origin + width * step
        hi = origin + (n_pts - 1 - width) * step
        tol = 1e-12 * max(1.0, abs(hi - lo))
        vals = coords[:, axis]
        if np.any(vals < lo - tol) or np.any(vals > hi + tol):
            raise ValueError(
                f"Sensor {name}-coordinate lies inside the sponge layer "
                f"(allowed physical interior: [{lo:.6g}, {hi:.6g}] m). "
                "Pass allow_in_sponge=True to override."
            )


@dataclass(frozen=True)
class SensorArray1D:
    """Validated collection of 1D virtual pressure sensors."""

    grid: Grid1D
    positions: np.ndarray
    _weights: tuple[tuple[tuple[int, int], tuple[float, float]], ...]

    @classmethod
    def from_positions(
        cls,
        grid: Grid1D,
        positions: ArrayLike,
        *,
        sponge: SpongeConfig | None = None,
        allow_in_sponge: bool = False,
    ) -> SensorArray1D:
        """Construct a 1D sensor array from explicit x coordinates (m)."""
        pts = np.atleast_1d(np.asarray(positions, dtype=np.float64))
        if pts.ndim != 1 or pts.size == 0:
            raise ValueError("positions must be a non-empty 1D sequence of coordinates.")
        weights = tuple(grid.interpolation_weights(float(x)) for x in pts)
        if sponge is not None and not allow_in_sponge:
            _validate_interior_bounds(
                pts[:, None],
                (grid.x0,),
                (grid.dx,),
                (grid.nx,),
                (sponge.widths_1d(),),
                ("x",),
            )
        return cls(grid=grid, positions=pts.copy(), _weights=weights)

    @classmethod
    def point(
        cls,
        grid: Grid1D,
        x: float,
        *,
        sponge: SpongeConfig | None = None,
        allow_in_sponge: bool = False,
    ) -> SensorArray1D:
        """Construct a single-sensor 1D array at coordinate ``x`` (m)."""
        return cls.from_positions(grid, [x], sponge=sponge, allow_in_sponge=allow_in_sponge)

    @classmethod
    def linear(
        cls,
        grid: Grid1D,
        x_start: float,
        x_end: float,
        count: int,
        *,
        sponge: SpongeConfig | None = None,
        allow_in_sponge: bool = False,
    ) -> SensorArray1D:
        """Construct ``count`` uniformly spaced 1D sensors on ``[x_start, x_end]``."""
        if count < 1:
            raise ValueError(f"count must be >= 1, got {count}.")
        pts = np.array([x_start], dtype=np.float64) if count == 1 else np.linspace(x_start, x_end, count)
        return cls.from_positions(grid, pts, sponge=sponge, allow_in_sponge=allow_in_sponge)

    @property
    def n_sensors(self) -> int:
        return int(self.positions.shape[0])

    def as_probes(self) -> list[float]:
        """Return sensor coordinates as a list compatible with ``solve_1d_fdtd(probes=...)``."""
        return [float(x) for x in self.positions]

    def sample_field(self, field: ArrayLike) -> np.ndarray:
        """Sample a 1D pressure field of shape ``(nx,)`` at all sensor positions."""
        arr = np.asarray(field, dtype=np.float64)
        if arr.shape != self.grid.shape:
            raise ValueError(f"Field shape {arr.shape} does not match grid shape {self.grid.shape}.")
        return np.array(
            [w0 * arr[i0] + w1 * arr[i1] for (i0, i1), (w0, w1) in self._weights],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class SensorArray2D:
    """Validated collection of 2D virtual pressure sensors."""

    grid: Grid2D
    positions: np.ndarray
    _weights: tuple[
        tuple[tuple[int, int], tuple[int, int], tuple[float, float], tuple[float, float]], ...
    ]

    @classmethod
    def from_positions(
        cls,
        grid: Grid2D,
        positions: ArrayLike | Sequence[tuple[float, float]],
        *,
        sponge: SpongeConfig | None = None,
        allow_in_sponge: bool = False,
    ) -> SensorArray2D:
        """Construct a 2D sensor array from ``(N, 2)`` coordinates ``[(x, y), ...]`` (m)."""
        pts = np.asarray(positions, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] == 0:
            raise ValueError("positions must have shape (N, 2) with N >= 1.")
        weights = tuple(grid.interpolation_weights(float(x), float(y)) for x, y in pts)
        if sponge is not None and not allow_in_sponge:
            assert grid.dy is not None
            wx, wy = sponge.widths_2d()
            _validate_interior_bounds(
                pts,
                (grid.x0, grid.y0),
                (grid.dx, grid.dy),
                (grid.nx, grid.ny),
                (wx, wy),
                ("x", "y"),
            )
        return cls(grid=grid, positions=pts.copy(), _weights=weights)

    @classmethod
    def point(
        cls,
        grid: Grid2D,
        x: float,
        y: float,
        *,
        sponge: SpongeConfig | None = None,
        allow_in_sponge: bool = False,
    ) -> SensorArray2D:
        """Construct a single-sensor 2D array at ``(x, y)`` (m)."""
        return cls.from_positions(grid, [(x, y)], sponge=sponge, allow_in_sponge=allow_in_sponge)

    @classmethod
    def linear(
        cls,
        grid: Grid2D,
        start: tuple[float, float],
        end: tuple[float, float],
        count: int,
        *,
        sponge: SpongeConfig | None = None,
        allow_in_sponge: bool = False,
    ) -> SensorArray2D:
        """Construct ``count`` uniformly spaced sensors along the segment ``start -> end``."""
        if count < 1:
            raise ValueError(f"count must be >= 1, got {count}.")
        xs = np.linspace(start[0], end[0], count)
        ys = np.linspace(start[1], end[1], count)
        pts = np.column_stack([xs, ys])
        return cls.from_positions(grid, pts, sponge=sponge, allow_in_sponge=allow_in_sponge)

    @classmethod
    def ring(
        cls,
        grid: Grid2D,
        center: tuple[float, float],
        radius: float,
        count: int,
        *,
        theta_start: float = 0.0,
        endpoint: bool = False,
        sponge: SpongeConfig | None = None,
        allow_in_sponge: bool = False,
    ) -> SensorArray2D:
        """Construct a circular ring array of ``count`` sensors around ``center`` (m)."""
        if count < 1:
            raise ValueError(f"count must be >= 1, got {count}.")
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError(f"radius must be finite and > 0, got {radius!r}.")
        theta_end = theta_start + 2.0 * math.pi
        angles = np.linspace(theta_start, theta_end, count, endpoint=endpoint)
        xs = center[0] + radius * np.cos(angles)
        ys = center[1] + radius * np.sin(angles)
        pts = np.column_stack([xs, ys])
        return cls.from_positions(grid, pts, sponge=sponge, allow_in_sponge=allow_in_sponge)

    @classmethod
    def grid_array(
        cls,
        grid: Grid2D,
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
        nx_sensors: int,
        ny_sensors: int,
        *,
        sponge: SpongeConfig | None = None,
        allow_in_sponge: bool = False,
    ) -> SensorArray2D:
        """Construct a rectangular ``nx_sensors x ny_sensors`` array (ordered in ``ij``)."""
        if nx_sensors < 1 or ny_sensors < 1:
            raise ValueError("nx_sensors and ny_sensors must be >= 1.")
        xs = np.linspace(x_bounds[0], x_bounds[1], nx_sensors)
        ys = np.linspace(y_bounds[0], y_bounds[1], ny_sensors)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        pts = np.column_stack([X.ravel(), Y.ravel()])
        return cls.from_positions(grid, pts, sponge=sponge, allow_in_sponge=allow_in_sponge)

    @property
    def n_sensors(self) -> int:
        return int(self.positions.shape[0])

    def as_probes(self) -> list[tuple[float, float]]:
        """Return coordinates as ``[(x, y), ...]`` for ``solve_2d_fdtd(probes=...)``."""
        return [(float(x), float(y)) for x, y in self.positions]

    def sample_field(self, field: ArrayLike) -> np.ndarray:
        """Sample a 2D pressure field of shape ``(nx, ny)`` at all sensor positions."""
        arr = np.asarray(field, dtype=np.float64)
        if arr.shape != self.grid.shape:
            raise ValueError(f"Field shape {arr.shape} does not match grid shape {self.grid.shape}.")
        return np.array(
            [
                wx0 * wy0 * arr[i0, j0]
                + wx1 * wy0 * arr[i1, j0]
                + wx0 * wy1 * arr[i0, j1]
                + wx1 * wy1 * arr[i1, j1]
                for (i0, i1), (j0, j1), (wx0, wx1), (wy0, wy1) in self._weights
            ],
            dtype=np.float64,
        )
