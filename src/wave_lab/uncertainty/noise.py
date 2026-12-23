"""Reproducible additive complex Gaussian noise model and SNR accounting.

Noise & SNR Convention
----------------------
For clean complex pressure measurements ``y_clean in C^M``, we add circularly
symmetric complex Gaussian noise:

    y_noisy = y_clean + epsilon,   epsilon = eps_Re + i * eps_Im

where ``eps_Re, eps_Im ~ N(0, sigma_component^2)`` independently, so
``E[|epsilon_j|^2] = 2 * sigma_component^2``.

Signal-to-Noise Ratio (SNR) is defined via **total complex signal energy**:

    SNR_dB = 10 * log10( ||y_clean||_2^2 / E[||epsilon||_2^2] )
           = 10 * log10( mean(|y_clean|^2) / (2 * sigma_component^2) )

Note: For finite sample size ``M``, ``sigma_component`` guarantees the
*expected* SNR equals ``target_snr_db``; the *realized* SNR of a single random
draw fluctuates around ``target_snr_db`` and is explicitly recorded.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class NoisyMeasurementResult:
    """Container holding clean-preserving noisy measurements and noise statistics."""

    y_noisy: np.ndarray
    noise: np.ndarray
    sigma_component: float
    target_snr_db: float | None
    realized_snr_db: float | None
    seed: int | None


def compute_realized_snr_db(y_clean: ArrayLike, noise: ArrayLike) -> float:
    """Compute realized complex-energy SNR (dB): ``10 * log10(||y||^2 / ||eps||^2)``."""
    y = np.asarray(y_clean, dtype=np.complex128)
    eps = np.asarray(noise, dtype=np.complex128)
    if y.shape != eps.shape:
        raise ValueError(f"Shape mismatch: {y.shape} != {eps.shape}.")
    sig_energy = float(np.sum(np.abs(y) ** 2))
    noise_energy = float(np.sum(np.abs(eps) ** 2))
    if sig_energy == 0.0:
        raise ValueError("y_clean has zero energy; SNR is undefined.")
    if noise_energy == 0.0:
        return float("inf")
    return 10.0 * math.log10(sig_energy / noise_energy)


def add_complex_gaussian_noise(
    y_clean: ArrayLike,
    snr_db: float | None,
    *,
    seed: int | None = None,
) -> NoisyMeasurementResult:
    """Add reproducible circular complex Gaussian noise to ``y_clean`` without mutating it.

    Pass ``snr_db=None`` or ``snr_db=math.inf`` for zero-noise (clean) output.
    """
    clean = np.asarray(y_clean, dtype=np.complex128)
    if clean.size == 0:
        raise ValueError("y_clean must be non-empty.")

    if snr_db is None or math.isinf(snr_db):
        if snr_db is not None and snr_db < 0:
            raise ValueError("snr_db cannot be -inf.")
        zeros = np.zeros_like(clean, dtype=np.complex128)
        return NoisyMeasurementResult(
            y_noisy=clean.copy(),
            noise=zeros,
            sigma_component=0.0,
            target_snr_db=None,
            realized_snr_db=float("inf"),
            seed=seed,
        )

    if not math.isfinite(snr_db):
        raise ValueError(f"snr_db must be finite, None, or +inf, got {snr_db!r}.")

    mean_power = float(np.mean(np.abs(clean) ** 2))
    if mean_power <= 0.0:
        raise ValueError("y_clean has zero signal power; cannot calibrate noise to target SNR.")

    target_noise_power = mean_power / (10.0 ** (snr_db / 10.0))
    sigma_comp = math.sqrt(0.5 * target_noise_power)

    rng = np.random.default_rng(seed)
    eps_re = rng.normal(0.0, sigma_comp, size=clean.shape)
    eps_im = rng.normal(0.0, sigma_comp, size=clean.shape)
    noise = eps_re + 1j * eps_im
    y_noisy = clean + noise
    realized = compute_realized_snr_db(clean, noise)

    return NoisyMeasurementResult(
        y_noisy=y_noisy,
        noise=noise,
        sigma_component=sigma_comp,
        target_snr_db=float(snr_db),
        realized_snr_db=realized,
        seed=seed,
    )
