"""Acoustic time-domain source wavelets and grid-normalized point injection.

PDE Source Convention
---------------------
For the scalar wave equation

    (1 / c(x)^2) * d^2p/dt^2 - Laplacian(p) = s_p(x, t)

a point source at ``x_s`` with time signature ``w(t)`` represents
``s_p(x, t) = w(t) * delta(x - x_s)``. On a discrete grid, ``delta(x - x_s)``
must be divided by the cell length ``dx`` (1D) or cell area ``dx * dy`` (2D)
so that the spatial integral ``sum(spatial_weights) * cell_measure == 1`` stays
invariant as the grid is refined.

All sources are injected as **soft additive sources** so scattered waves pass
through the source region without spurious artificial reflections.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike

from wave_lab.numerical.grid import Grid1D, Grid2D


WaveletFn = Callable[[np.ndarray], np.ndarray]


def _validate_wavelet_args(f0: float, amplitude: float) -> None:
    if not math.isfinite(f0) or f0 <= 0.0:
        raise ValueError(f"Center frequency f0 must be finite and > 0, got {f0!r}.")
    if not math.isfinite(amplitude):
        raise ValueError(f"Amplitude must be finite, got {amplitude!r}.")


def ricker_wavelet(
    t: ArrayLike,
    f0: float,
    t0: float | None = None,
    amplitude: float = 1.0,
) -> np.ndarray:
    """Zero-phase Ricker (Mexican-hat) wavelet with dominant frequency ``f0`` (Hz).

    Formula:
        ``w(t) = A * (1 - 2 * pi^2 * f0^2 * tau^2) * exp(-pi^2 * f0^2 * tau^2)``
    where ``tau = t - t0``. Has zero DC integral and significant energy up to
    approximately ``2.5 * f0``. Default ``t0 = 1.5 / f0`` ensures near-zero start at ``t=0``.
    """
    _validate_wavelet_args(f0, amplitude)
    delay = 1.5 / f0 if t0 is None else t0
    t_arr = np.asarray(t, dtype=np.float64)
    arg = (math.pi * f0 * (t_arr - delay)) ** 2
    return amplitude * (1.0 - 2.0 * arg) * np.exp(-arg)


def gaussian_derivative_wavelet(
    t: ArrayLike,
    f0: float,
    t0: float | None = None,
    amplitude: float = 1.0,
) -> np.ndarray:
    """Unit-peak first derivative of a Gaussian with spectral peak at ``f0`` (Hz).

    Formula:
        ``w(t) = -A * sqrt(e) * (2 * pi * f0 * tau) * exp(-2 * pi^2 * f0^2 * tau^2)``
    where ``tau = t - t0``. Zero DC integral; default ``t0 = 1.5 / f0``.
    """
    _validate_wavelet_args(f0, amplitude)
    delay = 1.5 / f0 if t0 is None else t0
    t_arr = np.asarray(t, dtype=np.float64)
    u = 2.0 * math.pi * f0 * (t_arr - delay)
    return -amplitude * math.sqrt(math.e) * u * np.exp(-0.5 * u * u)


def tone_burst_wavelet(
    t: ArrayLike,
    f0: float,
    n_cycles: float = 5.0,
    t0: float | None = None,
    amplitude: float = 1.0,
) -> np.ndarray:
    """Gaussian-windowed sinusoidal tone burst centered at ``f0`` (Hz).

    Useful for narrowband frequency investigations while remaining smooth in time.
    """
    _validate_wavelet_args(f0, amplitude)
    if not math.isfinite(n_cycles) or n_cycles <= 0.0:
        raise ValueError(f"n_cycles must be finite and > 0, got {n_cycles!r}.")
    sigma = n_cycles / (2.5 * f0)
    delay = 3.0 * sigma if t0 is None else t0
    t_arr = np.asarray(t, dtype=np.float64)
    tau = t_arr - delay
    envelope = np.exp(-((tau / sigma) ** 2))
    return amplitude * np.sin(2.0 * math.pi * f0 * tau) * envelope


def build_spatial_weights_1d(grid: Grid1D, x_pos: float) -> np.ndarray:
    """Build grid-normalized spatial source distribution ``delta_h(x - x_pos)`` (1/m)."""
    (i0, i1), (w0, w1) = grid.interpolation_weights(x_pos)
    weights = np.zeros(grid.shape, dtype=np.float64)
    weights[i0] += w0 / grid.dx
    weights[i1] += w1 / grid.dx
    return weights


def build_spatial_weights_2d(grid: Grid2D, x_pos: float, y_pos: float) -> np.ndarray:
    """Build bilinear grid-normalized spatial distribution ``delta_h(x - x_s)`` (1/m^2)."""
    (i0, i1), (j0, j1), (wx0, wx1), (wy0, wy1) = grid.interpolation_weights(x_pos, y_pos)
    weights = np.zeros(grid.shape, dtype=np.float64)
    inv_area = 1.0 / grid.cell_area
    weights[i0, j0] += wx0 * wy0 * inv_area
    weights[i1, j0] += wx1 * wy0 * inv_area
    weights[i0, j1] += wx0 * wy1 * inv_area
    weights[i1, j1] += wx1 * wy1 * inv_area
    return weights


@dataclass(frozen=True)
class PointSource1D:
    """Point source in 1D with physical position ``x`` and time-domain ``wavelet``."""

    x: float
    wavelet: WaveletFn
    f_max: float | None = None


@dataclass(frozen=True)
class PointSource2D:
    """Line-source point injection in 2D at ``(x, y)`` with time-domain ``wavelet``."""

    x: float
    y: float
    wavelet: WaveletFn
    f_max: float | None = None
