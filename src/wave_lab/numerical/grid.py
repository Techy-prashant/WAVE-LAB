"""Cartesian grid geometry and continuous coordinate interpolation helpers.

Array Indexing Convention
-------------------------
In 2D, arrays follow ``indexing="ij"`` with shape ``(nx, ny)``:
- Axis 0 (index ``i``) maps to coordinate ``x[i] = x0 + i * dx``.
- Axis 1 (index ``j``) maps to coordinate ``y[j] = y0 + j * dy``.

This matches mathematical stencil notation ``p[i, j] = p(x_i, y_j)``.
When plotting with ``matplotlib.pyplot.imshow``, transpose the array
(``p.T``) with ``origin="lower"`` so ``x`` is horizontal and ``y`` is vertical.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def _validate_axis(n_points: int, spacing: float, name: str) -> None:
    """Validate grid point count and positive finite spacing for one axis."""
    if not isinstance(n_points, (int, np.integer)) or isinstance(n_points, bool) or n_points < 3:
        raise ValueError(f"{name}_points must be an integer >= 3, got {n_points!r}.")
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError(f"{name} spacing must be finite and > 0, got {spacing!r}.")


def _linear_weights_1d(
    pos: float,
    origin: float,
    step: float,
    n_points: int,
    axis_name: str,
) -> tuple[tuple[int, int], tuple[float, float]]:
    """Compute bounding grid indices and linear interpolation weights along 1 axis.

    Maps a physical coordinate ``pos`` in ``[origin, origin + (n_points - 1) * step]``
    to neighboring indices ``(i0, i1)`` and weights ``(w0, w1)`` with ``w0 + w1 == 1``.
    """
    if not math.isfinite(pos):
        raise ValueError(f"{axis_name} coordinate must be finite, got {pos!r}.")
    axis_max = origin + (n_points - 1) * step
    tol = 1e-12 * max(1.0, abs(axis_max - origin))
    if pos < origin - tol or pos > axis_max + tol:
        raise ValueError(
            f"{axis_name} coordinate {pos} lies outside grid bounds [{origin}, {axis_max}]."
        )

    clamped = min(max(pos, origin), axis_max)
    frac = (clamped - origin) / step
    i0 = min(int(math.floor(frac)), n_points - 2)
    alpha = max(0.0, min(1.0, frac - i0))
    return (i0, i0 + 1), (1.0 - alpha, alpha)


@dataclass(frozen=True)
class Grid1D:
    """Uniform 1D Cartesian grid ``x_i = x0 + i * dx`` for ``i = 0 .. nx - 1``."""

    nx: int
    dx: float
    x0: float = 0.0

    def __post_init__(self) -> None:
        _validate_axis(self.nx, self.dx, "x")
        if not math.isfinite(self.x0):
            raise ValueError(f"x0 must be finite, got {self.x0!r}.")

    @property
    def length(self) -> float:
        """Physical domain length ``(nx - 1) * dx`` in metres."""
        return (self.nx - 1) * self.dx

    @property
    def shape(self) -> tuple[int]:
        """Array shape ``(nx,)``."""
        return (self.nx,)

    @property
    def x(self) -> np.ndarray:
        """1D array of grid node coordinates."""
        return self.x0 + np.arange(self.nx, dtype=np.float64) * self.dx

    def interpolation_weights(self, x_pos: float) -> tuple[tuple[int, int], tuple[float, float]]:
        """Return ``((i0, i1), (w0, w1))`` for linear interpolation at ``x_pos``."""
        return _linear_weights_1d(x_pos, self.x0, self.dx, self.nx, "x")

    def nearest_index(self, x_pos: float) -> int:
        """Return the closest grid index to ``x_pos`` within domain bounds."""
        (i0, i1), (w0, w1) = self.interpolation_weights(x_pos)
        return i0 if w0 >= w1 else i1


@dataclass(frozen=True)
class Grid2D:
    """Uniform 2D Cartesian grid with ``shape == (nx, ny)`` (``indexing='ij'``)."""

    nx: int
    ny: int
    dx: float
    dy: float | None = None
    x0: float = 0.0
    y0: float = 0.0

    def __post_init__(self) -> None:
        resolved_dy = self.dx if self.dy is None else self.dy
        object.__setattr__(self, "dy", resolved_dy)
        _validate_axis(self.nx, self.dx, "x")
        _validate_axis(self.ny, resolved_dy, "y")
        if not (math.isfinite(self.x0) and math.isfinite(self.y0)):
            raise ValueError(f"Origins must be finite, got ({self.x0!r}, {self.y0!r}).")

    @property
    def lx(self) -> float:
        """Physical width along x: ``(nx - 1) * dx``."""
        return (self.nx - 1) * self.dx

    @property
    def ly(self) -> float:
        """Physical height along y: ``(ny - 1) * dy``."""
        assert self.dy is not None
        return (self.ny - 1) * self.dy

    @property
    def shape(self) -> tuple[int, int]:
        """2D array shape ``(nx, ny)``."""
        return (self.nx, self.ny)

    @property
    def cell_area(self) -> float:
        """Grid cell area ``dx * dy``."""
        assert self.dy is not None
        return self.dx * self.dy

    @property
    def x(self) -> np.ndarray:
        """1D coordinate vector along x of length ``nx``."""
        return self.x0 + np.arange(self.nx, dtype=np.float64) * self.dx

    @property
    def y(self) -> np.ndarray:
        """1D coordinate vector along y of length ``ny``."""
        assert self.dy is not None
        return self.y0 + np.arange(self.ny, dtype=np.float64) * self.dy

    def meshgrid(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(X, Y)`` meshgrid arrays of shape ``(nx, ny)`` with ``indexing='ij'``."""
        return np.meshgrid(self.x, self.y, indexing="ij")

    def interpolation_weights(
        self, x_pos: float, y_pos: float
    ) -> tuple[tuple[int, int], tuple[int, int], tuple[float, float], tuple[float, float]]:
        """Return bilinear indices and weights ``(ix, iy, wx, wy)`` at ``(x_pos, y_pos)``."""
        assert self.dy is not None
        ix, wx = _linear_weights_1d(x_pos, self.x0, self.dx, self.nx, "x")
        iy, wy = _linear_weights_1d(y_pos, self.y0, self.dy, self.ny, "y")
        return ix, iy, wx, wy

    def nearest_index(self, x_pos: float, y_pos: float) -> tuple[int, int]:
        """Return the closest ``(i, j)`` grid index pair to ``(x_pos, y_pos)``."""
        (i0, i1), (j0, j1), (wx0, wx1), (wy0, wy1) = self.interpolation_weights(x_pos, y_pos)
        return (i0 if wx0 >= wx1 else i1, j0 if wy0 >= wy1 else j1)
