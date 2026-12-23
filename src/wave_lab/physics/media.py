"""Constant-density heterogeneous acoustic media models (Model B).

Physical Model & Assumptions
----------------------------
Represents spatially varying sound speed ``c(x)`` (m/s) under a **constant
equilibrium density** ``rho_0`` (kg/m^3) and spatially varying bulk modulus
``K(x) = rho_0 * c(x)^2`` (Pa):

    (1 / c(x)^2) * d^2p/dt^2 - Laplacian(p) = s_p(x, t)

Limitations:
    Because density is constant, interface reflection strength is governed solely
    by ``c_2 / c_1`` rather than physical acoustic impedance ``Z = rho * c``.
    Pure density contrasts (``c_1 == c_2``, ``rho_1 != rho_2``) produce zero
    reflections here; general variable-density acoustics (Model C) is planned
    for later phases.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from wave_lab.numerical.grid import Grid1D, Grid2D


def _validate_positive_scalar(value: float, name: str) -> float:
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}.")
    return val


def _validate_sound_speed_array(
    sound_speed: ArrayLike, expected_shape: tuple[int, ...]
) -> np.ndarray:
    arr = np.asarray(sound_speed, dtype=np.float64)
    if arr.shape != expected_shape:
        raise ValueError(
            f"sound_speed shape {arr.shape} does not match grid shape {expected_shape}."
        )
    if not np.all(np.isfinite(arr)) or float(np.min(arr)) <= 0.0:
        raise ValueError("sound_speed must contain only finite strictly positive values.")
    return arr.copy()


def _region_mask(signed_distance: np.ndarray, transition_width: float) -> np.ndarray:
    """Compute a sharp (step) or smooth (tanh) indicator mask in ``[0, 1]``.

    Points with ``signed_distance <= 0`` lie inside the inclusion/target region.
    When ``transition_width > 0``, transitions smoothly around ``signed_distance == 0``
    via ``0.5 * (1 - tanh(signed_distance / transition_width))``.
    """
    if not math.isfinite(transition_width) or transition_width < 0.0:
        raise ValueError(f"transition_width must be finite and >= 0, got {transition_width!r}.")
    if transition_width == 0.0:
        tol = 1e-12 * float(np.max(np.abs(signed_distance))) if signed_distance.size else 0.0
        return (signed_distance <= tol).astype(np.float64)
    scaled = np.clip(signed_distance / transition_width, -50.0, 50.0)
    return 0.5 * (1.0 - np.tanh(scaled))


def _apply_masked_value(
    current: np.ndarray, mask: np.ndarray, target_value: float
) -> np.ndarray:
    target = _validate_positive_scalar(target_value, "c_value")
    return current * (1.0 - mask) + target * mask


@dataclass(frozen=True)
class AcousticMedium1D:
    """1D constant-density heterogeneous acoustic medium ``c(x)``."""

    grid: Grid1D
    sound_speed: np.ndarray
    background_speed: float
    density: float = 1000.0

    def __post_init__(self) -> None:
        arr = _validate_sound_speed_array(self.sound_speed, self.grid.shape)
        object.__setattr__(self, "sound_speed", arr)
        object.__setattr__(
            self, "background_speed", _validate_positive_scalar(self.background_speed, "background_speed")
        )
        object.__setattr__(self, "density", _validate_positive_scalar(self.density, "density"))

    @classmethod
    def homogeneous(
        cls, grid: Grid1D, c0: float = 1500.0, density: float = 1000.0
    ) -> AcousticMedium1D:
        """Construct a uniform 1D medium with constant sound speed ``c0``."""
        c_val = _validate_positive_scalar(c0, "c0")
        return cls(
            grid=grid,
            sound_speed=np.full(grid.shape, c_val, dtype=np.float64),
            background_speed=c_val,
            density=density,
        )

    @property
    def c(self) -> np.ndarray:
        """Sound-speed field ``c(x)`` (m/s)."""
        return self.sound_speed

    @property
    def c_min(self) -> float:
        return float(np.min(self.sound_speed))

    @property
    def c_max(self) -> float:
        return float(np.max(self.sound_speed))

    @property
    def squared_slowness(self) -> np.ndarray:
        """Squared slowness ``1 / c(x)^2`` (s^2 / m^2)."""
        return 1.0 / (self.sound_speed * self.sound_speed)

    @property
    def contrast(self) -> np.ndarray:
        """Dimensionless squared-slowness contrast ``(c0 / c(x))^2 - 1``."""
        return (self.background_speed / self.sound_speed) ** 2 - 1.0

    @property
    def bulk_modulus(self) -> np.ndarray:
        """Bulk modulus ``K(x) = rho_0 * c(x)^2`` (Pa) under constant density."""
        return self.density * (self.sound_speed * self.sound_speed)

    @property
    def impedance(self) -> np.ndarray:
        """Acoustic impedance ``Z(x) = rho_0 * c(x)`` (Pa*s/m) under constant density."""
        return self.density * self.sound_speed

    def with_gaussian_anomaly(
        self, center: float, sigma: float, delta_c: float
    ) -> AcousticMedium1D:
        """Return a copy adding a Gaussian sound-speed perturbation ``delta_c``."""
        sig = _validate_positive_scalar(sigma, "sigma")
        if not (math.isfinite(center) and math.isfinite(delta_c)):
            raise ValueError("center and delta_c must be finite.")
        updated = self.sound_speed + delta_c * np.exp(-(((self.grid.x - center) / sig) ** 2))
        return AcousticMedium1D(
            grid=self.grid,
            sound_speed=updated,
            background_speed=self.background_speed,
            density=self.density,
        )

    def with_slab(
        self,
        x_min: float,
        x_max: float,
        c_value: float,
        transition_width: float = 0.0,
    ) -> AcousticMedium1D:
        """Return a copy placing a slab ``[x_min, x_max]`` with speed ``c_value``."""
        if not (math.isfinite(x_min) and math.isfinite(x_max)) or x_max <= x_min:
            raise ValueError(f"Require finite x_min < x_max, got ({x_min}, {x_max}).")
        half = 0.5 * (x_max - x_min)
        mid = 0.5 * (x_min + x_max)
        signed_dist = np.abs(self.grid.x - mid) - half
        mask = _region_mask(signed_dist, transition_width)
        return AcousticMedium1D(
            grid=self.grid,
            sound_speed=_apply_masked_value(self.sound_speed, mask, c_value),
            background_speed=self.background_speed,
            density=self.density,
        )

    def padded(self, pad_cells: int) -> AcousticMedium1D:
        """Extend the medium outward by ``pad_cells`` using edge values (no fake jump)."""
        if pad_cells < 1:
            raise ValueError(f"pad_cells must be >= 1, got {pad_cells}.")
        padded_grid = Grid1D(
            nx=self.grid.nx + 2 * pad_cells,
            dx=self.grid.dx,
            x0=self.grid.x0 - pad_cells * self.grid.dx,
        )
        padded_c = np.pad(self.sound_speed, pad_cells, mode="edge")
        return AcousticMedium1D(
            grid=padded_grid,
            sound_speed=padded_c,
            background_speed=self.background_speed,
            density=self.density,
        )


@dataclass(frozen=True)
class AcousticMedium2D:
    """2D constant-density heterogeneous acoustic medium ``c(x, y)``."""

    grid: Grid2D
    sound_speed: np.ndarray
    background_speed: float
    density: float = 1000.0

    def __post_init__(self) -> None:
        arr = _validate_sound_speed_array(self.sound_speed, self.grid.shape)
        object.__setattr__(self, "sound_speed", arr)
        object.__setattr__(
            self, "background_speed", _validate_positive_scalar(self.background_speed, "background_speed")
        )
        object.__setattr__(self, "density", _validate_positive_scalar(self.density, "density"))

    @classmethod
    def homogeneous(
        cls, grid: Grid2D, c0: float = 1500.0, density: float = 1000.0
    ) -> AcousticMedium2D:
        """Construct a uniform 2D medium with constant sound speed ``c0``."""
        c_val = _validate_positive_scalar(c0, "c0")
        return cls(
            grid=grid,
            sound_speed=np.full(grid.shape, c_val, dtype=np.float64),
            background_speed=c_val,
            density=density,
        )

    @property
    def c(self) -> np.ndarray:
        """Sound-speed field ``c(x, y)`` (m/s) with shape ``(nx, ny)``."""
        return self.sound_speed

    @property
    def c_min(self) -> float:
        return float(np.min(self.sound_speed))

    @property
    def c_max(self) -> float:
        return float(np.max(self.sound_speed))

    @property
    def squared_slowness(self) -> np.ndarray:
        """Squared slowness ``1 / c(x, y)^2`` (s^2 / m^2)."""
        return 1.0 / (self.sound_speed * self.sound_speed)

    @property
    def contrast(self) -> np.ndarray:
        """Dimensionless squared-slowness contrast ``(c0 / c(x, y))^2 - 1``."""
        return (self.background_speed / self.sound_speed) ** 2 - 1.0

    @property
    def bulk_modulus(self) -> np.ndarray:
        """Bulk modulus ``K(x, y) = rho_0 * c(x, y)^2`` (Pa) under constant density."""
        return self.density * (self.sound_speed * self.sound_speed)

    @property
    def impedance(self) -> np.ndarray:
        """Acoustic impedance ``Z(x, y) = rho_0 * c(x, y)`` (Pa*s/m) under constant density."""
        return self.density * self.sound_speed

    def with_disk(
        self,
        center_x: float,
        center_y: float,
        radius: float,
        c_value: float,
        transition_width: float = 0.0,
    ) -> AcousticMedium2D:
        """Return a copy placing a circular inclusion with speed ``c_value``."""
        rad = _validate_positive_scalar(radius, "radius")
        if not (math.isfinite(center_x) and math.isfinite(center_y)):
            raise ValueError("center_x and center_y must be finite.")
        X, Y = self.grid.meshgrid()
        signed_dist = np.hypot(X - center_x, Y - center_y) - rad
        mask = _region_mask(signed_dist, transition_width)
        return AcousticMedium2D(
            grid=self.grid,
            sound_speed=_apply_masked_value(self.sound_speed, mask, c_value),
            background_speed=self.background_speed,
            density=self.density,
        )

    def with_gaussian_anomaly(
        self,
        center_x: float,
        center_y: float,
        sigma_x: float,
        sigma_y: float | None = None,
        delta_c: float = 0.0,
    ) -> AcousticMedium2D:
        """Return a copy adding a 2D Gaussian sound-speed perturbation ``delta_c``."""
        sx = _validate_positive_scalar(sigma_x, "sigma_x")
        sy = sx if sigma_y is None else _validate_positive_scalar(sigma_y, "sigma_y")
        if not (math.isfinite(center_x) and math.isfinite(center_y) and math.isfinite(delta_c)):
            raise ValueError("center_x, center_y, and delta_c must be finite.")
        X, Y = self.grid.meshgrid()
        exponent = ((X - center_x) / sx) ** 2 + ((Y - center_y) / sy) ** 2
        updated = self.sound_speed + delta_c * np.exp(-exponent)
        return AcousticMedium2D(
            grid=self.grid,
            sound_speed=updated,
            background_speed=self.background_speed,
            density=self.density,
        )

    def with_layer(
        self,
        axis: Literal["x", "y"],
        position: float,
        c_value: float,
        side: Literal["above", "below"] = "above",
        transition_width: float = 0.0,
    ) -> AcousticMedium2D:
        """Return a copy setting a half-space layer relative to ``axis == position``."""
        if not math.isfinite(position):
            raise ValueError(f"position must be finite, got {position!r}.")
        X, Y = self.grid.meshgrid()
        coord = X if axis == "x" else Y if axis == "y" else None
        if coord is None:
            raise ValueError(f"axis must be 'x' or 'y', got {axis!r}.")
        if side == "above":
            signed_dist = position - coord
        elif side == "below":
            signed_dist = coord - position
        else:
            raise ValueError(f"side must be 'above' or 'below', got {side!r}.")
        mask = _region_mask(signed_dist, transition_width)
        return AcousticMedium2D(
            grid=self.grid,
            sound_speed=_apply_masked_value(self.sound_speed, mask, c_value),
            background_speed=self.background_speed,
            density=self.density,
        )

    def with_rectangle(
        self,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        c_value: float,
        transition_width: float = 0.0,
    ) -> AcousticMedium2D:
        """Return a copy placing an axis-aligned rectangular anomaly."""
        if not (
            math.isfinite(x_min)
            and math.isfinite(x_max)
            and math.isfinite(y_min)
            and math.isfinite(y_max)
            and x_max > x_min
            and y_max > y_min
        ):
            raise ValueError("Require finite bounds with x_min < x_max and y_min < y_max.")
        X, Y = self.grid.meshgrid()
        dx_box = np.abs(X - 0.5 * (x_min + x_max)) - 0.5 * (x_max - x_min)
        dy_box = np.abs(Y - 0.5 * (y_min + y_max)) - 0.5 * (y_max - y_min)
        # Exact signed distance (Chebyshev exterior/interior bound) for clean 0-contour & tanh smoothing
        outside = np.hypot(np.maximum(dx_box, 0.0), np.maximum(dy_box, 0.0))
        inside = np.minimum(np.maximum(dx_box, dy_box), 0.0)
        signed_dist = outside + inside
        mask = _region_mask(signed_dist, transition_width)
        return AcousticMedium2D(
            grid=self.grid,
            sound_speed=_apply_masked_value(self.sound_speed, mask, c_value),
            background_speed=self.background_speed,
            density=self.density,
        )

    def padded(self, pad_x: int, pad_y: int | None = None) -> AcousticMedium2D:
        """Extend the medium outward along x and y using boundary edge values."""
        px = int(pad_x)
        py = px if pad_y is None else int(pad_y)
        if px < 1 or py < 1:
            raise ValueError(f"pad_x and pad_y must be >= 1, got ({px}, {py}).")
        assert self.grid.dy is not None
        padded_grid = Grid2D(
            nx=self.grid.nx + 2 * px,
            ny=self.grid.ny + 2 * py,
            dx=self.grid.dx,
            dy=self.grid.dy,
            x0=self.grid.x0 - px * self.grid.dx,
            y0=self.grid.y0 - py * self.grid.dy,
        )
        padded_c = np.pad(self.sound_speed, ((px, px), (py, py)), mode="edge")
        return AcousticMedium2D(
            grid=padded_grid,
            sound_speed=padded_c,
            background_speed=self.background_speed,
            density=self.density,
        )
