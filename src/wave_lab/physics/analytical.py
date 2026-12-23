"""Analytical reference solutions for acoustic wave verification.

All solutions correspond to the homogeneous linear acoustic PDE:
    (1 / c^2) * d^2p/dt^2 - Laplacian(p) = s_p(x, t)

Dimensional Conventions
-----------------------
With pressure ``p`` in Pa, ``c`` in m/s, space in m, and time in s:
- In 2D, ``s_p(x, y, t) = w(t) * delta(x - x_s) * delta(y - y_s)`` has units
  ``Pa / m^2``; since ``delta(x) * delta(y)`` has units ``m^-2``, ``w(t)`` has
  units ``Pa``. The 2D causal Green's function ``G_2D(r, t)`` has units ``s^-1``.
- In 1D, ``s_p(x, t) = w(t) * delta(x - x_s)`` has units ``Pa / m^2``; since
  ``delta(x)`` has units ``m^-1``, ``w(t)`` has units ``Pa / m``. The 1D causal
  Green's function ``G_1D(x, t) = (c / 2) * H(t - |x|/c)`` has units ``m / s``.

These closed-form and quadrature-exact solutions serve as ground truth for
verifying FDTD wave speed, point-source scaling, 2D cylindrical spreading,
post-wavefront wakes, and second-order O(dx^2, dt^2) convergence.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import ArrayLike

from wave_lab.physics.sources import WaveletFn


def dalembert_initial_displacement_1d(
    x: ArrayLike,
    t: float,
    c: float,
    initial_profile: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Exact 1D free-space d'Alembert solution with zero initial velocity.

    For ``(1/c^2) p_tt - p_xx = 0`` with ``p(x, 0) = u_0(x)`` and ``p_t(x, 0) = 0``:
        ``p(x, t) = 0.5 * (u_0(x - c*t) + u_0(x + c*t))``.
    """
    if c <= 0.0:
        raise ValueError(f"Sound speed c must be > 0, got {c}.")
    x_arr = np.asarray(x, dtype=np.float64)
    return 0.5 * (initial_profile(x_arr - c * t) + initial_profile(x_arr + c * t))


def standing_wave_1d(
    x: ArrayLike,
    t: ArrayLike,
    c: float,
    length: float,
    mode: int = 1,
    amplitude: float = 1.0,
    x0: float = 0.0,
) -> np.ndarray:
    """Exact 1D Dirichlet standing-wave eigenmode on ``[x0, x0 + length]``.

    Formula:
        ``p(x, t) = A * cos(omega * t) * sin(m * pi * (x - x0) / length)``
    where ``omega = c * m * pi / length``. Satisfies ``p = 0`` at both walls and
    ``p_t(x, 0) = 0``.
    """
    if c <= 0.0 or length <= 0.0 or mode < 1:
        raise ValueError("Require c > 0, length > 0, and mode >= 1.")
    x_arr = np.asarray(x, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)
    kx = mode * math.pi / length
    omega = c * kx
    return amplitude * np.cos(omega * t_arr) * np.sin(kx * (x_arr - x0))


def standing_wave_2d(
    x: ArrayLike,
    y: ArrayLike,
    t: ArrayLike,
    c: float,
    lx: float,
    ly: float,
    mode_x: int = 1,
    mode_y: int = 1,
    amplitude: float = 1.0,
    x0: float = 0.0,
    y0: float = 0.0,
) -> np.ndarray:
    """Exact 2D Dirichlet standing-wave eigenmode on ``[x0, x0+lx] x [y0, y0+ly]``.

    Formula:
        ``p(x, y, t) = A * cos(omega * t) * sin(kx * (x - x0)) * sin(ky * (y - y0))``
    with ``kx = mode_x * pi / lx``, ``ky = mode_y * pi / ly``, and
    ``omega = c * sqrt(kx^2 + ky^2)``.
    """
    if c <= 0.0 or lx <= 0.0 or ly <= 0.0 or mode_x < 1 or mode_y < 1:
        raise ValueError("Require c > 0, lx > 0, ly > 0, and mode_x, mode_y >= 1.")
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)
    kx = mode_x * math.pi / lx
    ky = mode_y * math.pi / ly
    omega = c * math.hypot(kx, ky)
    return (
        amplitude
        * np.cos(omega * t_arr)
        * np.sin(kx * (x_arr - x0))
        * np.sin(ky * (y_arr - y0))
    )


def _validate_support(support: tuple[float, float] | None) -> None:
    if support is not None:
        t_min, t_max = support
        if not (math.isfinite(t_min) and math.isfinite(t_max)) or t_max <= t_min:
            raise ValueError(f"support must be finite (t_min, t_max) with t_max > t_min, got {support!r}.")


def _dyadic_tau_fractions() -> np.ndarray:
    """Dimensionless panel breakpoints on [0, 1] resolving early & full-span scales."""
    fracs = [0.0]
    val = 1e-5
    while val < 0.5:
        fracs.append(val)
        val *= 2.0
    fracs.extend([0.5, 0.625, 0.75, 0.875, 1.0])
    return np.unique(np.asarray(fracs, dtype=np.float64))


def _integrate_panels(
    a: np.ndarray, b: np.ndarray, n_quad: int
) -> tuple[np.ndarray, np.ndarray]:
    """Map ``n_quad`` Gauss-Legendre nodes/weights onto panel vectors ``[a, b]``."""
    nodes, weights = leggauss(n_quad)
    half_len = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    pts = mid[..., None] + half_len[..., None] * nodes
    jac_weights = half_len[..., None] * weights
    return pts, jac_weights


def point_source_1d_freespace(
    x: ArrayLike,
    t: ArrayLike,
    x_s: float,
    c: float,
    wavelet_fn: WaveletFn,
    n_quad: int = 64,
    support: tuple[float, float] | None = None,
) -> np.ndarray:
    """Exact 1D free-space response to a causal point source ``w(t) * delta(x - x_s)``.

    Uses the 1D causal Green's function ``G_1D(x, t) = (c / 2) * H(t - |x| / c)``:
        ``p(x, t) = (c / 2) * integral_{0}^{max(0, t - |x - x_s|/c)} w(tau) dtau``.

    When ``support`` is omitted, uses dyadic-graded composite Gauss-Legendre panels
    so compact causal pulses near ``tau >= 0`` remain accurate even at late times
    ``t >> pulse_duration``. Pass ``support=(tau_min, tau_max)`` for pulses placed
    at arbitrary intermediate delays.
    """
    if c <= 0.0:
        raise ValueError(f"Sound speed c must be > 0, got {c}.")
    _validate_support(support)
    x_b, t_b = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(t, dtype=np.float64))
    t_upper = t_b - np.abs(x_b - x_s) / c
    out = np.zeros(x_b.shape, dtype=np.float64)

    if support is None:
        active = t_upper > 0.0
        if not np.any(active):
            return out
        fracs = _dyadic_tau_fractions()
        tau_edges = t_upper[active][:, None] * fracs[None, :]
        n_panel_gl = max(16, n_quad // 3)
        tau_pts, w_pts = _integrate_panels(tau_edges[:, :-1], tau_edges[:, 1:], n_panel_gl)
        vals = np.sum(wavelet_fn(tau_pts) * w_pts, axis=(-2, -1))
        out[active] = 0.5 * c * vals
        return out

    tau_lo_bound = max(0.0, support[0])
    tau_hi_arr = np.minimum(t_upper, support[1])
    active = tau_hi_arr > tau_lo_bound
    if not np.any(active):
        return out
    a = np.full(int(np.sum(active)), tau_lo_bound, dtype=np.float64)
    b = tau_hi_arr[active]
    tau_pts, w_pts = _integrate_panels(a, b, n_quad)
    out[active] = 0.5 * c * np.sum(wavelet_fn(tau_pts) * w_pts, axis=-1)
    return out


def point_source_2d_freespace(
    x: ArrayLike,
    y: ArrayLike,
    t: ArrayLike,
    x_s: float,
    y_s: float,
    c: float,
    wavelet_fn: WaveletFn,
    n_quad: int = 96,
    support: tuple[float, float] | None = None,
) -> np.ndarray:
    """Exact 2D free-space response to ``w(t) * delta(x - x_s) * delta(y - y_s)``.

    The 2D causal Green's function is:
        ``G_2D(r, t) = H(t - r/c) / (2 * pi * sqrt(t^2 - (r/c)^2))``.
    Substituting ``s = sqrt(t - tau - r/c)`` (``d_tau = -2*s*ds``) removes the
    inverse-square-root wavefront singularity at ``t - tau = r/c``:
        ``p(x, y, t) = (1 / pi) * integral w(t - r/c - s^2) / sqrt(2*r/c + s^2) ds``.

    When ``support`` is omitted, uses dyadic-graded composite Gauss-Legendre panels
    in ``tau`` mapped to ``s`` so early-active pulses remain resolved even for late
    evaluation times ``t >> pulse_duration``.

    Raises
    ------
    ValueError:
        If any evaluation point coincides with the source ``r == 0``.
    """
    if c <= 0.0:
        raise ValueError(f"Sound speed c must be > 0, got {c}.")
    _validate_support(support)
    x_b, y_b, t_b = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
        np.asarray(t, dtype=np.float64),
    )
    r = np.hypot(x_b - x_s, y_b - y_s)
    if np.any(r <= 0.0):
        raise ValueError("2D free-space analytical Green's function is singular at r == 0.")

    tau_r = r / c
    excess = t_b - tau_r
    out = np.zeros(x_b.shape, dtype=np.float64)

    if support is None:
        active = excess > 0.0
        if not np.any(active):
            return out
        fracs = _dyadic_tau_fractions()
        excess_act = excess[active]
        tau_r_act = tau_r[active]
        tau_edges = excess_act[:, None] * fracs[None, :]
        s_edges = np.sqrt(np.maximum(0.0, excess_act[:, None] - tau_edges))[:, ::-1]
        n_panel_gl = max(24, n_quad // 4)
        s_pts, w_pts = _integrate_panels(s_edges[:, :-1], s_edges[:, 1:], n_panel_gl)
        tau_pts = excess_act[:, None, None] - s_pts * s_pts
        denom = np.sqrt(2.0 * tau_r_act[:, None, None] + s_pts * s_pts)
        vals = np.sum((wavelet_fn(tau_pts) / denom) * w_pts, axis=(-2, -1))
        out[active] = (1.0 / math.pi) * vals
        return out

    tau_lo_bound = max(0.0, support[0])
    tau_hi_arr = np.minimum(excess, support[1])
    active = tau_hi_arr > tau_lo_bound
    if not np.any(active):
        return out
    excess_act = excess[active]
    tau_r_act = tau_r[active]
    s_lo = np.sqrt(np.maximum(0.0, excess_act - tau_hi_arr[active]))
    s_hi = np.sqrt(np.maximum(0.0, excess_act - tau_lo_bound))
    s_pts, w_pts = _integrate_panels(s_lo, s_hi, n_quad)
    tau_pts = excess_act[:, None] - s_pts * s_pts
    denom = np.sqrt(2.0 * tau_r_act[:, None] + s_pts * s_pts)
    vals = np.sum((wavelet_fn(tau_pts) / denom) * w_pts, axis=-1)
    out[active] = (1.0 / math.pi) * vals
    return out
