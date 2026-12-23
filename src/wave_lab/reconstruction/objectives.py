"""Complex-valued residuals, objective functions, and diagnostic breakdowns.

Mathematical Conventions
------------------------
Measurements are complex frequency-domain pressure phasors following the
negative-exponential harmonic convention ``p(x, t) = Re[P(x) exp(-i omega t)]``.
Given predicted data ``F(m)`` and observed data ``y`` (typically shaped
``(n_sources, n_sensors, n_frequencies)``), the complex residual is:

    r(m) = F(m) - y

1. **Complex Least-Squares Objective:**

       J_LS(m) = 0.5 * ||r(m)||_2^2 = 0.5 * sum_j (Re(r_j)^2 + Im(r_j)^2)

   Always uses complex conjugation ``sum(|r|^2) = sum(conj(r) * r)``, never
   ``r @ r``.

2. **Weighted Least-Squares Objective (Amplitude / Inverse-Std Weights):**

       J_W(m) = 0.5 * ||W r(m)||_2^2 = 0.5 * sum_j w_j^2 * |r_j|^2

   Weights ``w >= 0`` are real, non-negative **amplitude weights** (such as
   inverse standard deviation ``w_j = 1 / sigma_j``), so squaring them yields
   inverse-variance weighting ``1 / sigma_j^2``.

3. **Circular Complex Gaussian Negative Log-Likelihood:**
   Under the Phase 2.1 noise model ``eps = eps_Re + i * eps_Im`` with
   ``eps_Re, eps_Im ~ N(0, sigma_comp^2)`` independently (so
   ``E[|eps|^2] = 2 * sigma_comp^2``), the joint negative log-likelihood
   (omitting additive constants independent of ``m``) is:

       J_NLL(m) = sum_j (Re(r_j)^2 / (2 * sigma_comp^2)
                       + Im(r_j)^2 / (2 * sigma_comp^2))
                = ||r(m)||_2^2 / (2 * sigma_comp^2)

   Note on normalization: ``J_NLL`` equals ``J_W`` with ``w = 1 / sigma_comp``.
   If one instead normalises by total complex variance ``2 * sigma_comp^2`` as
   ``0.5 * ||r||_2^2 / (2 * sigma_comp^2) = ||r||_2^2 / (4 * sigma_comp^2)``,
   the objective differs by a constant factor of ``0.5``, which scales the
   effective regularisation parameter ``lambda`` when combined with ``lambda * R(m)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class ResidualMetrics:
    """Diagnostic summary of a complex residual tensor."""

    residual_norm: float
    observed_norm: float
    relative_residual: float | None
    relative_residual_percent: float | None
    norm_by_source: np.ndarray | None
    norm_by_sensor: np.ndarray | None
    norm_by_frequency: np.ndarray | None


@dataclass(frozen=True)
class ObjectiveBreakdown:
    """Objective value together with residual diagnostics and axis contributions."""

    objective: float
    metrics: ResidualMetrics
    objective_by_source: np.ndarray | None
    objective_by_sensor: np.ndarray | None
    objective_by_frequency: np.ndarray | None
    weighted: bool


def _validate_complex_array(arr: ArrayLike, name: str) -> np.ndarray:
    """Convert ``arr`` to a non-empty, finite ``complex128`` array."""
    out = np.asarray(arr, dtype=np.complex128)
    if out.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not (np.all(np.isfinite(out.real)) and np.all(np.isfinite(out.imag))):
        raise ValueError(f"{name} must contain only finite values (no NaN or Inf).")
    return out


def _validate_weights(weights: ArrayLike, target_shape: tuple[int, ...]) -> np.ndarray:
    """Validate real, finite, non-negative amplitude weights broadcastable to ``target_shape``."""
    raw = np.asarray(weights)
    if np.iscomplexobj(raw):
        raise ValueError("weights must be real-valued amplitude weights, not complex.")
    w = np.asarray(raw, dtype=np.float64)
    if w.size == 0:
        raise ValueError("weights must be non-empty.")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights must contain only finite values (no NaN or Inf).")
    if np.any(w < 0.0):
        raise ValueError("weights must be non-negative (>= 0).")
    try:
        return np.broadcast_to(w, target_shape)
    except ValueError as exc:
        raise ValueError(
            f"weights with shape {w.shape} cannot be broadcast to residual shape {target_shape}."
        ) from exc


def complex_residual(predicted: ArrayLike, observed: ArrayLike) -> np.ndarray:
    """Compute complex data residual ``r = F(m) - y`` with shape and finiteness checks."""
    pred = _validate_complex_array(predicted, "predicted")
    obs = _validate_complex_array(observed, "observed")
    if pred.shape != obs.shape:
        raise ValueError(
            f"Shape mismatch between predicted {pred.shape} and observed {obs.shape}."
        )
    return pred - obs


def pack_complex_residual(residual: ArrayLike) -> np.ndarray:
    """Pack complex residual ``r`` into ``[Re(r), Im(r)]`` real vector preserving L2 norm."""
    r = _validate_complex_array(residual, "residual")
    flat = r.ravel()
    return np.concatenate([flat.real, flat.imag]).astype(np.float64, copy=False)


def unpack_complex_residual(vector: ArrayLike, shape: tuple[int, ...]) -> np.ndarray:
    """Unpack ``[Re(r), Im(r)]`` real vector back into a complex array of ``shape``."""
    if not shape or any(dim < 1 for dim in shape):
        raise ValueError(f"shape must contain strictly positive dimensions, got {shape!r}.")
    raw = np.asarray(vector)
    if np.iscomplexobj(raw):
        raise ValueError("Packed residual vector must be real-valued.")
    vec = np.asarray(raw, dtype=np.float64)
    if vec.ndim != 1:
        raise ValueError(f"Packed residual vector must be 1D, got shape {vec.shape}.")
    if not np.all(np.isfinite(vec)):
        raise ValueError("Packed residual vector must contain only finite values.")
    n_complex = int(np.prod(shape))
    if vec.size != 2 * n_complex:
        raise ValueError(
            f"Expected real vector of length {2 * n_complex} for shape {shape}, got {vec.size}."
        )
    return (vec[:n_complex] + 1j * vec[n_complex:]).reshape(shape).copy()


def least_squares_objective(residual: ArrayLike) -> float:
    """Compute ``0.5 * ||r||_2^2 = 0.5 * sum(|r|^2)`` as a real non-negative float."""
    r = _validate_complex_array(residual, "residual")
    sq_norm = float(np.sum(r.real * r.real + r.imag * r.imag))
    return 0.5 * sq_norm


def weighted_least_squares_objective(residual: ArrayLike, weights: ArrayLike) -> float:
    """Compute ``0.5 * ||W r||_2^2`` with real non-negative amplitude weights ``W``."""
    r = _validate_complex_array(residual, "residual")
    w = _validate_weights(weights, r.shape)
    wr_real = w * r.real
    wr_imag = w * r.imag
    sq_norm = float(np.sum(wr_real * wr_real + wr_imag * wr_imag))
    return 0.5 * sq_norm


def gaussian_nll_objective(residual: ArrayLike, sigma_component: float) -> float:
    """Compute circular complex Gaussian negative log-likelihood ``||r||_2^2 / (2 * sigma^2)``.

    Here ``sigma_component`` is the per-component (real and imaginary) standard
    deviation ``sigma`` under ``eps_Re, eps_Im ~ N(0, sigma^2)``.
    """
    if not np.isfinite(sigma_component) or sigma_component <= 0.0:
        raise ValueError(
            f"sigma_component must be finite and strictly positive, got {sigma_component!r}."
        )
    r = _validate_complex_array(residual, "residual")
    sq_norm = float(np.sum(r.real * r.real + r.imag * r.imag))
    return sq_norm / (2.0 * float(sigma_component) ** 2)


def residual_metrics(predicted: ArrayLike, observed: ArrayLike) -> ResidualMetrics:
    """Compute absolute, relative, and per-axis residual norms safely."""
    obs = _validate_complex_array(observed, "observed")
    r = complex_residual(predicted, obs)
    abs_sq = r.real * r.real + r.imag * r.imag

    res_norm = float(np.sqrt(np.sum(abs_sq)))
    obs_norm = float(np.sqrt(np.sum(obs.real * obs.real + obs.imag * obs.imag)))

    if obs_norm > 0.0:
        rel = res_norm / obs_norm
        rel_pct = 100.0 * rel
    else:
        rel = None
        rel_pct = None

    if r.ndim == 3:
        norm_by_source = np.sqrt(np.sum(abs_sq, axis=(1, 2)))
        norm_by_sensor = np.sqrt(np.sum(abs_sq, axis=(0, 2)))
        norm_by_frequency = np.sqrt(np.sum(abs_sq, axis=(0, 1)))
    else:
        norm_by_source = None
        norm_by_sensor = None
        norm_by_frequency = None

    return ResidualMetrics(
        residual_norm=res_norm,
        observed_norm=obs_norm,
        relative_residual=rel,
        relative_residual_percent=rel_pct,
        norm_by_source=norm_by_source,
        norm_by_sensor=norm_by_sensor,
        norm_by_frequency=norm_by_frequency,
    )


def objective_breakdown(
    predicted: ArrayLike,
    observed: ArrayLike,
    *,
    weights: ArrayLike | None = None,
) -> ObjectiveBreakdown:
    """Evaluate objective value alongside residual diagnostics and axis contributions."""
    metrics = residual_metrics(predicted, observed)
    r = complex_residual(predicted, observed)
    abs_sq = r.real * r.real + r.imag * r.imag

    if weights is not None:
        w = _validate_weights(weights, r.shape)
        terms = 0.5 * (w * w) * abs_sq
        weighted = True
    else:
        terms = 0.5 * abs_sq
        weighted = False

    total_obj = float(np.sum(terms))
    if r.ndim == 3:
        obj_by_source = np.sum(terms, axis=(1, 2))
        obj_by_sensor = np.sum(terms, axis=(0, 2))
        obj_by_frequency = np.sum(terms, axis=(0, 1))
    else:
        obj_by_source = None
        obj_by_sensor = None
        obj_by_frequency = None

    return ObjectiveBreakdown(
        objective=total_obj,
        metrics=metrics,
        objective_by_source=obj_by_source,
        objective_by_sensor=obj_by_sensor,
        objective_by_frequency=obj_by_frequency,
        weighted=weighted,
    )
