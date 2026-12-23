"""Frequency-domain pressure phasor extraction under the e^{-i*omega*t} convention.

Time-Harmonic Convention
------------------------
WAVE//LAB represents steady-state time-harmonic pressure fields as:

    p(x, t) = Re[P(x) * exp(-i * omega * t)],   omega = 2 * pi * f

For a complex phasor ``P = A * exp(i * phi)``, ``p(t) = A * cos(omega * t - phi)``.
Projecting onto the positive-exponential basis ``exp(+i * omega * t)`` recovers
``P(x)`` with exact amplitude ``A`` and phase ``+phi``:

    P(x) ~= (2 / sum_k w_k) * sum_{k in window} w_k * p(x, t_k) * exp(+i * omega * t_k)

Sampling & Transient Limitations
--------------------------------
- Frequencies must strictly satisfy the Nyquist bound ``f < 1 / (2 * dt)``.
- Frequency resolution of a window of duration ``T_w = t_end - t_start`` is
  ``df = 1 / T_w``.
- Evaluating a steady-state phasor before startup transients have left or settled
  contaminates ``P(x)``. Pass ``t_start`` after the transient interval (or
  explicitly set ``allow_t0=True`` for full-pulse spectral transforms).
- When ``T_w`` is not an integer multiple of ``1 / f``, rectangular windows suffer
  spectral leakage between ``+omega`` and ``-omega``; use ``trim_to_cycles=True``
  for single-frequency steady-state tones or ``window='hann'`` for broadband spectra.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import warnings

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class FrequencyMeasurement:
    """Extracted complex pressure phasors and metadata for a measurement window."""

    frequencies: np.ndarray
    phasors: np.ndarray
    amplitudes: np.ndarray
    phases: np.ndarray
    t_start: float
    t_end: float
    dt: float
    freq_resolution: float
    n_samples: int


def _validate_uniform_time_axis(times: ArrayLike) -> tuple[np.ndarray, float]:
    t_arr = np.asarray(times, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.size < 2:
        raise ValueError("times must be a 1D array with at least 2 samples.")
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("times must be finite.")
    diffs = np.diff(t_arr)
    dt = float(np.mean(diffs))
    if dt <= 0.0 or not np.allclose(diffs, dt, rtol=1e-5, atol=1e-15):
        raise ValueError("times must be strictly increasing and uniformly spaced.")
    return t_arr, dt


def _select_window_indices(
    t_arr: np.ndarray,
    dt: float,
    t_start: float | None,
    t_end: float | None,
    *,
    allow_t0: bool,
) -> tuple[int, int]:
    start = float(t_arr[0]) if t_start is None else float(t_start)
    end = float(t_arr[-1]) if t_end is None else float(t_end)
    if start < float(t_arr[0]) - 1e-12 * dt or end > float(t_arr[-1]) + 1e-12 * dt or end <= start:
        raise ValueError(
            f"Invalid measurement window [{start}, {end}] for times in [{t_arr[0]}, {t_arr[-1]}]."
        )
    if t_start is None and not allow_t0:
        warnings.warn(
            "t_start not specified; window starts at t[0] and may include source/startup transients. "
            "Pass t_start explicitly or set allow_t0=True.",
            UserWarning,
            stacklevel=3,
        )
    i_start = int(np.searchsorted(t_arr, start - 1e-12 * dt, side="left"))
    i_end = int(np.searchsorted(t_arr, end + 1e-12 * dt, side="right"))
    if i_end - i_start < 2:
        raise ValueError("Measurement window contains fewer than 2 samples.")
    return i_start, i_end


def _window_weights(n: int, window: str) -> np.ndarray:
    if window == "rect":
        return np.ones(n, dtype=np.float64)
    if window == "hann":
        return np.hanning(n)
    raise ValueError(f"Unsupported window {window!r}; use 'rect' or 'hann'.")


def extract_phasors(
    times: ArrayLike,
    traces: ArrayLike,
    frequencies: ArrayLike | float,
    *,
    t_start: float | None = None,
    t_end: float | None = None,
    window: str = "rect",
    trim_to_cycles: bool = False,
    allow_t0: bool = False,
) -> FrequencyMeasurement:
    """Extract complex pressure phasors ``P(x, f)`` under ``p = Re[P exp(-i*omega*t)]``.

    Parameters
    ----------
    times:
        Uniformly spaced time vector of shape ``(nt,)``.
    traces:
        Pressure traces of shape ``(nt,)`` or ``(n_sensors, nt)``.
    frequencies:
        Target frequency or 1D array of frequencies (Hz), strictly below Nyquist.
    t_start, t_end:
        Optional analysis window bounds (s) to exclude startup transients.
    window:
        ``'rect'`` (default, exact amplitude for integer-cycle tones) or ``'hann'``.
    trim_to_cycles:
        If True (valid for a single frequency with ``window='rect'``), trims the
        end of the window to the largest integer number of periods ``1 / f`` to
        eliminate off-bin spectral leakage.
    allow_t0:
        Suppresses the transient warning when intentionally transforming from ``t[0]``.
    """
    t_arr, dt = _validate_uniform_time_axis(times)
    tr = np.asarray(traces, dtype=np.float64)
    squeeze_1d = tr.ndim == 1
    if squeeze_1d:
        tr = tr[None, :]
    if tr.ndim != 2 or tr.shape[1] != t_arr.size:
        raise ValueError(f"traces shape {tr.shape} incompatible with times length {t_arr.size}.")

    freqs = np.atleast_1d(np.asarray(frequencies, dtype=np.float64))
    if freqs.ndim != 1 or freqs.size == 0 or not np.all(np.isfinite(freqs)):
        raise ValueError("frequencies must be finite and non-empty.")
    if np.any(freqs <= 0.0):
        raise ValueError("frequencies must be strictly positive (DC f=0 not supported as phasor).")
    f_nyquist = 0.5 / dt
    if np.any(freqs >= f_nyquist):
        raise ValueError(
            f"All frequencies must be strictly below Nyquist ({f_nyquist:.3e} Hz); "
            f"got max={float(np.max(freqs)):.3e} Hz."
        )

    i_start, i_end = _select_window_indices(t_arr, dt, t_start, t_end, allow_t0=allow_t0)
    if trim_to_cycles:
        if freqs.size != 1:
            raise ValueError("trim_to_cycles=True requires a single target frequency.")
        if window != "rect":
            raise ValueError("trim_to_cycles=True requires window='rect'.")
        period = 1.0 / float(freqs[0])
        span = float(t_arr[i_end - 1] - t_arr[i_start]) + dt
        n_cycles = int(math.floor(span / period))
        if n_cycles < 1:
            raise ValueError("Window is shorter than one full wave period for trim_to_cycles.")
        n_keep = max(2, int(round((n_cycles * period) / dt)))
        i_end = min(i_end, i_start + n_keep)

    t_win = t_arr[i_start:i_end]
    tr_win = tr[:, i_start:i_end]
    weights = _window_weights(t_win.size, window)
    norm = float(np.sum(weights))
    if norm <= 0.0:
        raise ValueError("Window weights sum to zero.")

    omegas = 2.0 * math.pi * freqs
    # Positive exponential exp(+i * omega * t) projects out the exp(-i * omega * t) phasor
    basis = np.exp(1j * np.outer(omegas, t_win))  # shape (n_freq, n_win)
    weighted_tr = tr_win * weights[None, :]
    phasors = (2.0 / norm) * (weighted_tr @ basis.T)  # shape (n_sensors, n_freq)

    if squeeze_1d:
        phasors = phasors[0]

    duration = float(t_win[-1] - t_win[0]) + dt
    return FrequencyMeasurement(
        frequencies=freqs.copy(),
        phasors=phasors,
        amplitudes=np.abs(phasors),
        phases=np.angle(phasors),
        t_start=float(t_win[0]),
        t_end=float(t_win[-1]),
        dt=dt,
        freq_resolution=1.0 / duration,
        n_samples=int(t_win.size),
    )


def extract_fft_spectrum(
    times: ArrayLike,
    traces: ArrayLike,
    *,
    t_start: float | None = None,
    t_end: float | None = None,
    window: str = "hann",
    allow_t0: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute one-sided FFT spectrum conjugated to match ``exp(-i*omega*t)`` convention.

    Returns ``(freqs, spectrum)`` where ``freqs`` has shape ``(n_fft,)`` (Hz) and
    ``spectrum`` matches ``traces`` leading dimension (scaled by ``2 / sum(window)``
    for positive interior bins).
    """
    t_arr, dt = _validate_uniform_time_axis(times)
    tr = np.asarray(traces, dtype=np.float64)
    squeeze_1d = tr.ndim == 1
    if squeeze_1d:
        tr = tr[None, :]
    if tr.ndim != 2 or tr.shape[1] != t_arr.size:
        raise ValueError(f"traces shape {tr.shape} incompatible with times length {t_arr.size}.")

    i_start, i_end = _select_window_indices(t_arr, dt, t_start, t_end, allow_t0=allow_t0)
    t_win = t_arr[i_start:i_end]
    tr_win = tr[:, i_start:i_end]
    weights = _window_weights(t_win.size, window)
    norm = float(np.sum(weights))

    # rfft uses exp(-i*2*pi*f*t_rel); conjugating & shifting by exp(+i*omega*t_win[0])
    # matches the absolute-time Re[P * exp(-i*omega*t)] convention.
    raw = np.fft.rfft(tr_win * weights[None, :], axis=-1)
    freqs = np.fft.rfftfreq(t_win.size, d=dt)
    phase_shift = np.exp(1j * 2.0 * math.pi * freqs * float(t_win[0]))
    spectrum = np.conj(raw) * (2.0 / norm) * phase_shift[None, :]
    spectrum[:, 0] *= 0.5
    if t_win.size % 2 == 0:
        spectrum[:, -1] *= 0.5

    if squeeze_1d:
        spectrum = spectrum[0]
    return freqs, spectrum
