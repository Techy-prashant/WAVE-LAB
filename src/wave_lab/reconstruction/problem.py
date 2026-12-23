"""Inverse-problem specification and complex measurement-vector conventions.

Measurement Model
-----------------
Observations follow:

    y = F(m) + epsilon,    y in C^M

where ``y`` stacks complex frequency-domain pressure phasors (extracted under
``p(x, t) = Re[P(x) * exp(-i * omega * t)]``) with shape
``(n_sources, n_sensors, n_frequencies)``.

To avoid silently mixing real and complex residuals in deterministic
optimisation, ``pack_real_residual`` maps ``r in C^M`` to
``[Re(r), Im(r)] in R^{2M}``, preserving ``||r||_2^2 == ||Re(r)||_2^2 + ||Im(r)||_2^2``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from wave_lab.reconstruction.parameterization import SquaredSlownessParameterization


@dataclass(frozen=True)
class AcquisitionGeometry:
    """Known acquisition configuration exposed to the reconstruction algorithm.

    Contains *only* known source coordinates, sensor coordinates, excitation
    frequencies, and background medium speed—never hidden inclusion ground truth.
    """

    source_positions: np.ndarray
    sensor_positions: np.ndarray
    frequencies: np.ndarray
    c0: float = 1500.0

    def __post_init__(self) -> None:
        srcs = np.asarray(self.source_positions, dtype=np.float64)
        sens = np.asarray(self.sensor_positions, dtype=np.float64)
        freqs = np.atleast_1d(np.asarray(self.frequencies, dtype=np.float64))
        if srcs.ndim != 2 or srcs.shape[1] != 2 or srcs.shape[0] < 1:
            raise ValueError("source_positions must have shape (n_sources, 2) with n_sources >= 1.")
        if sens.ndim != 2 or sens.shape[1] != 2 or sens.shape[0] < 1:
            raise ValueError("sensor_positions must have shape (n_sensors, 2) with n_sensors >= 1.")
        if freqs.ndim != 1 or freqs.size < 1 or np.any(freqs <= 0.0) or not np.all(np.isfinite(freqs)):
            raise ValueError("frequencies must be finite and strictly positive.")
        if self.c0 <= 0.0 or not np.isfinite(self.c0):
            raise ValueError(f"c0 must be finite and > 0, got {self.c0!r}.")
        object.__setattr__(self, "source_positions", srcs.copy())
        object.__setattr__(self, "sensor_positions", sens.copy())
        object.__setattr__(self, "frequencies", freqs.copy())

    @property
    def n_sources(self) -> int:
        return int(self.source_positions.shape[0])

    @property
    def n_sensors(self) -> int:
        return int(self.sensor_positions.shape[0])

    @property
    def n_frequencies(self) -> int:
        return int(self.frequencies.size)

    @property
    def data_shape(self) -> tuple[int, int, int]:
        """Complex tensor shape ``(n_sources, n_sensors, n_frequencies)``."""
        return (self.n_sources, self.n_sensors, self.n_frequencies)

    @property
    def n_complex_measurements(self) -> int:
        return self.n_sources * self.n_sensors * self.n_frequencies

    @property
    def n_real_measurements(self) -> int:
        return 2 * self.n_complex_measurements


@dataclass(frozen=True)
class InverseProblemSpec:
    """Complete inverse-problem definition linking parameterisation and measurement space."""

    parameterization: SquaredSlownessParameterization
    geometry: AcquisitionGeometry

    def __post_init__(self) -> None:
        if self.parameterization.c0 != self.geometry.c0:
            raise ValueError(
                f"Background c0 mismatch: parameterization ({self.parameterization.c0}) != "
                f"geometry ({self.geometry.c0})."
            )

    def pack_complex_data(self, data_tensor: ArrayLike) -> np.ndarray:
        """Flatten ``(n_sources, n_sensors, n_frequencies)`` complex tensor into ``C^M``."""
        arr = np.asarray(data_tensor, dtype=np.complex128)
        if arr.shape != self.geometry.data_shape:
            raise ValueError(f"Expected shape {self.geometry.data_shape}, got {arr.shape}.")
        return arr.ravel().copy()

    def unpack_complex_data(self, data_vec: ArrayLike) -> np.ndarray:
        """Reshape 1D vector in ``C^M`` to ``(n_sources, n_sensors, n_frequencies)``."""
        vec = np.asarray(data_vec, dtype=np.complex128)
        if vec.ndim != 1 or vec.size != self.geometry.n_complex_measurements:
            raise ValueError(
                f"Expected 1D complex vector of length {self.geometry.n_complex_measurements}, "
                f"got {vec.shape}."
            )
        return vec.reshape(self.geometry.data_shape).copy()

    def complex_to_real_vector(self, complex_vec: ArrayLike) -> np.ndarray:
        """Convert ``z in C^M`` to ``[Re(z), Im(z)] in R^{2M}`` preserving L2 norm."""
        z = np.asarray(complex_vec, dtype=np.complex128).ravel()
        if z.size != self.geometry.n_complex_measurements:
            raise ValueError(
                f"Expected {self.geometry.n_complex_measurements} complex entries, got {z.size}."
            )
        return np.concatenate([z.real, z.imag])

    def real_to_complex_vector(self, real_vec: ArrayLike) -> np.ndarray:
        """Convert ``[Re(z), Im(z)] in R^{2M}`` back to ``z in C^M``."""
        r = np.asarray(real_vec, dtype=np.float64)
        m = self.geometry.n_complex_measurements
        if r.ndim != 1 or r.size != 2 * m:
            raise ValueError(f"Expected 1D real vector of length {2 * m}, got {r.shape}.")
        return r[:m] + 1j * r[m:]
