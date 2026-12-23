"""Medium parameterisations and physical-bound transforms for inverse problems.

Parameterisation Choice
-----------------------
Under constant-density linear acoustics (Model B), the Helmholtz operator is:

    Laplacian(P) + (omega^2 / c(x)^2) * P = -S_p(x, omega)

We parameterise the unknown medium via **dimensionless squared-slowness contrast**:

    m(x) = (c_0 / c(x))^2 - 1     <==>     c(x) = c_0 / sqrt(1 + m(x))

Advantages over direct sound speed ``c(x)``:
1. **Affine linearity in Born/Helmholtz operators:** ``1 / c(x)^2 = (1 + m(x)) / c_0^2``
   enters linearly in the Helmholtz operator for fixed wavefield ``P``.
2. **O(1) numerical conditioning:** ``m ~ O(1)`` whereas ``c ~ 1500 m/s`` and
   ``1/c^2 ~ 4.4e-7 s^2/m^2``.
3. **Zero homogeneous baseline:** Known water background ``c = c_0`` maps to ``m = 0``.
4. **Exact box bounds:** Physical bounds ``0 < c_min <= c(x) <= c_max`` map to
   ``m_min = (c_0 / c_max)^2 - 1 <= m(x) <= (c_0 / c_min)^2 - 1 = m_max``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import ArrayLike

from wave_lab.numerical.grid import Grid2D


@dataclass(frozen=True)
class SquaredSlownessParameterization:
    """Dimensionless squared-slowness contrast ``m(x) = (c_0 / c(x))^2 - 1`` on a 2D grid."""

    grid: Grid2D
    c0: float = 1500.0
    c_min: float = 1000.0
    c_max: float = 2500.0
    roi_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.c0) or self.c0 <= 0.0:
            raise ValueError(f"c0 must be finite and > 0, got {self.c0!r}.")
        if not (math.isfinite(self.c_min) and math.isfinite(self.c_max)) or not (
            0.0 < self.c_min <= self.c0 <= self.c_max
        ):
            raise ValueError(
                f"Require 0 < c_min <= c0 <= c_max, got ({self.c_min}, {self.c0}, {self.c_max})."
            )
        if self.roi_mask is None:
            mask = np.ones(self.grid.shape, dtype=bool)
        else:
            mask = np.asarray(self.roi_mask, dtype=bool)
            if mask.shape != self.grid.shape:
                raise ValueError(
                    f"roi_mask shape {mask.shape} does not match grid shape {self.grid.shape}."
                )
            if not np.any(mask):
                raise ValueError("roi_mask must contain at least one True (unknown) grid cell.")
        object.__setattr__(self, "roi_mask", mask.copy())

    @classmethod
    def from_roi_bounds(
        cls,
        grid: Grid2D,
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
        *,
        c0: float = 1500.0,
        c_min: float = 1000.0,
        c_max: float = 2500.0,
    ) -> SquaredSlownessParameterization:
        """Create parameterisation with unknown ROI inside ``[x_min, x_max] x [y_min, y_max]``."""
        X, Y = grid.meshgrid()
        mask = (
            (X >= x_bounds[0])
            & (X <= x_bounds[1])
            & (Y >= y_bounds[0])
            & (Y <= y_bounds[1])
        )
        return cls(grid=grid, c0=c0, c_min=c_min, c_max=c_max, roi_mask=mask)

    @property
    def n_params(self) -> int:
        """Number of unknown parameters inside the ROI."""
        assert self.roi_mask is not None
        return int(np.sum(self.roi_mask))

    @property
    def m_bounds(self) -> tuple[float, float]:
        """Lower and upper contrast bounds ``(m_min, m_max)`` corresponding to ``[c_min, c_max]``."""
        m_min = (self.c0 / self.c_max) ** 2 - 1.0
        m_max = (self.c0 / self.c_min) ** 2 - 1.0
        return (m_min, m_max)

    def sound_speed_to_contrast(self, c_field: ArrayLike) -> np.ndarray:
        """Convert 2D sound-speed array ``c(x, y)`` (m/s) to dimensionless contrast ``m``."""
        c_arr = np.asarray(c_field, dtype=np.float64)
        if c_arr.shape != self.grid.shape:
            raise ValueError(f"c_field shape {c_arr.shape} != grid shape {self.grid.shape}.")
        if not np.all(np.isfinite(c_arr)) or float(np.min(c_arr)) <= 0.0:
            raise ValueError("c_field must be finite and strictly positive.")
        tol = 1e-12 * self.c0
        if float(np.min(c_arr)) < self.c_min - tol or float(np.max(c_arr)) > self.c_max + tol:
            raise ValueError(
                f"c_field range [{np.min(c_arr):.2f}, {np.max(c_arr):.2f}] exceeds "
                f"bounds [{self.c_min:.2f}, {self.c_max:.2f}] m/s."
            )
        return (self.c0 / c_arr) ** 2 - 1.0

    def contrast_to_sound_speed(self, m_field: ArrayLike) -> np.ndarray:
        """Convert 2D contrast ``m(x, y)`` to sound speed ``c(x, y) = c0 / sqrt(1 + m)``."""
        m_arr = np.asarray(m_field, dtype=np.float64)
        if m_arr.shape != self.grid.shape:
            raise ValueError(f"m_field shape {m_arr.shape} != grid shape {self.grid.shape}.")
        if not np.all(np.isfinite(m_arr)):
            raise ValueError("m_field must be finite.")
        m_min, m_max = self.m_bounds
        tol = 1e-12
        if float(np.min(m_arr)) < m_min - tol or float(np.max(m_arr)) > m_max + tol:
            raise ValueError(
                f"m_field range [{np.min(m_arr):.4f}, {np.max(m_arr):.4f}] exceeds "
                f"bounds [{m_min:.4f}, {m_max:.4f}]."
            )
        one_plus_m = np.maximum(1.0 + m_arr, 1e-15)
        return self.c0 / np.sqrt(one_plus_m)

    def contrast_to_squared_slowness(self, m_field: ArrayLike) -> np.ndarray:
        """Return physical squared slowness ``s(x, y) = (1 + m) / c0^2`` (s^2 / m^2)."""
        m_arr = np.asarray(m_field, dtype=np.float64)
        if m_arr.shape != self.grid.shape:
            raise ValueError(f"m_field shape {m_arr.shape} != grid shape {self.grid.shape}.")
        return (1.0 + m_arr) / (self.c0 * self.c0)

    def pack(self, m_field: ArrayLike) -> np.ndarray:
        """Extract 1D vector of unknown ROI parameters from a 2D contrast field."""
        assert self.roi_mask is not None
        m_arr = np.asarray(m_field, dtype=np.float64)
        if m_arr.shape != self.grid.shape:
            raise ValueError(f"m_field shape {m_arr.shape} != grid shape {self.grid.shape}.")
        return m_arr[self.roi_mask].copy()

    def unpack(self, m_roi: ArrayLike) -> np.ndarray:
        """Scatter 1D ROI parameter vector into a 2D contrast field (0.0 outside ROI)."""
        assert self.roi_mask is not None
        vec = np.asarray(m_roi, dtype=np.float64)
        if vec.ndim != 1 or vec.size != self.n_params:
            raise ValueError(f"Expected 1D vector of length {self.n_params}, got shape {vec.shape}.")
        out = np.zeros(self.grid.shape, dtype=np.float64)
        out[self.roi_mask] = vec
        return out
