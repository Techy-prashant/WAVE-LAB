"""Courant-Friedrichs-Lewy (CFL) stability and numerical dispersion checks.

Equations
---------
For explicit 2nd-order central-difference acoustic FDTD:
- 1D: ``c_max * dt / dx <= 1``
- 2D: ``c_max * dt * sqrt(1 / dx^2 + 1 / dy^2) <= 1``
  (for square grids ``dx == dy``, ``c_max * dt / dx <= 1 / sqrt(2)``).

Stability prevents exponential blow-up of high-frequency grid modes, whereas
accuracy requires resolving the shortest wavelength ``lambda_min = c_min / f_max``
with sufficient points per wavelength (typically ``PPW >= 10`` to ``15``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import warnings

import numpy as np
from numpy.typing import ArrayLike


class StabilityError(ValueError):
    """Raised when an explicit FDTD configuration violates the CFL condition."""


@dataclass(frozen=True)
class StabilityReport:
    """Summary of CFL stability and spatial dispersion metrics for a simulation."""

    courant_number: float
    max_stable_dt: float
    recommended_dt: float
    safety_factor: float
    is_stable: bool
    ppw: float | None = None
    dispersion_ok: bool | None = None


def _inv_spacing_sq_sum(dx: float, dy: float | None = None) -> float:
    """Compute ``1/dx^2`` (1D) or ``1/dx^2 + 1/dy^2`` (2D) after validating inputs."""
    if not math.isfinite(dx) or dx <= 0.0:
        raise ValueError(f"dx must be finite and > 0, got {dx!r}.")
    inv_sq = 1.0 / (dx * dx)
    if dy is not None:
        if not math.isfinite(dy) or dy <= 0.0:
            raise ValueError(f"dy must be finite and > 0, got {dy!r}.")
        inv_sq += 1.0 / (dy * dy)
    return inv_sq


def compute_cfl_limit(c_max: float, dx: float, dy: float | None = None) -> float:
    """Return the exact theoretical maximum stable time step ``dt_max`` (Courant = 1)."""
    if not math.isfinite(c_max) or c_max <= 0.0:
        raise ValueError(f"c_max must be finite and > 0, got {c_max!r}.")
    return 1.0 / (c_max * math.sqrt(_inv_spacing_sq_sum(dx, dy)))


def compute_courant_number(
    c_max: float, dt: float, dx: float, dy: float | None = None
) -> float:
    """Compute the dimensionless Courant number ``C`` (stable when ``C <= 1``)."""
    if not math.isfinite(c_max) or c_max <= 0.0:
        raise ValueError(f"c_max must be finite and > 0, got {c_max!r}.")
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be finite and > 0, got {dt!r}.")
    return c_max * dt * math.sqrt(_inv_spacing_sq_sum(dx, dy))


def points_per_wavelength(
    c_min: float, f_max: float, dx: float, dy: float | None = None
) -> float:
    """Compute minimum spatial points per wavelength ``lambda_min / max(dx, dy)``."""
    if not math.isfinite(c_min) or c_min <= 0.0:
        raise ValueError(f"c_min must be finite and > 0, got {c_min!r}.")
    if not math.isfinite(f_max) or f_max <= 0.0:
        raise ValueError(f"f_max must be finite and > 0, got {f_max!r}.")
    h_max = dx if dy is None else max(dx, dy)
    _inv_spacing_sq_sum(dx, dy)
    return (c_min / f_max) / h_max


def validate_fdtd_stability(
    c_field: ArrayLike | float,
    dt: float,
    dx: float,
    dy: float | None = None,
    *,
    safety_factor: float = 0.9,
    f_max: float | None = None,
    min_ppw: float = 10.0,
    allow_unstable: bool = False,
) -> StabilityReport:
    """Validate CFL stability (and optional PPW dispersion) for an FDTD run.

    Parameters
    ----------
    c_field:
        Scalar sound speed or spatial sound-speed array (m/s), strictly positive.
    dt:
        Time step (s).
    dx, dy:
        Spatial grid spacings (m). Omit ``dy`` for 1D runs.
    safety_factor:
        Maximum permitted Courant number ``C <= safety_factor`` in ``(0, 1]``.
    f_max:
        Optional maximum significant source frequency (Hz) for PPW check.
    min_ppw:
        Dispersion threshold (points per minimum wavelength) below which a warning is emitted.
    allow_unstable:
        If True, skips raising ``StabilityError`` when ``C > safety_factor`` (only for
        controlled numerical-instability tests).
    """
    if not math.isfinite(safety_factor) or not (0.0 < safety_factor <= 1.0):
        raise ValueError(f"safety_factor must be in (0, 1], got {safety_factor!r}.")

    c_arr = np.asarray(c_field, dtype=np.float64)
    if c_arr.size == 0 or not np.all(np.isfinite(c_arr)):
        raise ValueError("Sound-speed field must be non-empty and finite.")
    c_min = float(np.min(c_arr))
    c_max = float(np.max(c_arr))
    if c_min <= 0.0:
        raise ValueError(f"Sound-speed field must be strictly positive; got min={c_min}.")

    max_dt = compute_cfl_limit(c_max, dx, dy)
    rec_dt = safety_factor * max_dt
    courant = compute_courant_number(c_max, dt, dx, dy)
    is_stable = courant <= safety_factor

    if not is_stable and not allow_unstable:
        raise StabilityError(
            f"CFL condition violated: Courant number C={courant:.6f} exceeds "
            f"safety_factor={safety_factor:.3f} (dt={dt:.3e} s, max_stable_dt={max_dt:.3e} s, "
            f"recommended_dt={rec_dt:.3e} s)."
        )

    ppw: float | None = None
    dispersion_ok: bool | None = None
    if f_max is not None:
        ppw = points_per_wavelength(c_min, f_max, dx, dy)
        dispersion_ok = ppw >= min_ppw
        if not dispersion_ok:
            warnings.warn(
                f"Coarse spatial resolution: PPW={ppw:.2f} < min_ppw={min_ppw:.1f} at "
                f"f_max={f_max:.3e} Hz; expect visible numerical dispersion.",
                UserWarning,
                stacklevel=2,
            )

    return StabilityReport(
        courant_number=courant,
        max_stable_dt=max_dt,
        recommended_dt=rec_dt,
        safety_factor=safety_factor,
        is_stable=is_stable,
        ppw=ppw,
        dispersion_ok=dispersion_ok,
    )
