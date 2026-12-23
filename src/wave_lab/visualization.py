"""Reusable Matplotlib visualisation helpers for wavefields, seismograms, and spectra.

Kept strictly independent from the numerical solver modules (``physics/``,
``numerical/``, ``measurements/``). Follows WAVE//LAB's ``indexing="ij"`` array
convention: 2D fields of shape ``(nx, ny)`` are transposed (``.T``) when plotted
with ``imshow(..., origin="lower")`` so x runs horizontally and y vertically.
"""

from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
from numpy.typing import ArrayLike

from wave_lab.numerical.grid import Grid1D, Grid2D


def _resolve_axes(ax: Axes | None, figsize: tuple[float, float] = (7.0, 4.5)) -> tuple[Figure, Axes]:
    if ax is None:
        fig, created_ax = plt.subplots(figsize=figsize)
        return fig, created_ax
    return ax.figure, ax


def plot_wavefield_1d(
    grid: Grid1D,
    field: ArrayLike,
    *,
    ax: Axes | None = None,
    title: str = "1D Acoustic Pressure Field",
    ylabel: str = "Pressure p (Pa)",
    label: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot a 1D pressure snapshot ``p(x)`` against physical coordinate ``x`` (m)."""
    fig, target_ax = _resolve_axes(ax)
    arr = np.asarray(field, dtype=np.float64)
    target_ax.plot(grid.x, arr, label=label)
    target_ax.set_xlabel("x (m)")
    target_ax.set_ylabel(ylabel)
    target_ax.set_title(title)
    target_ax.grid(True, alpha=0.3)
    if label is not None:
        target_ax.legend()
    return fig, target_ax


def plot_wavefield_2d(
    grid: Grid2D,
    field: ArrayLike,
    *,
    ax: Axes | None = None,
    title: str = "2D Acoustic Pressure Field",
    cmap: str = "RdBu_r",
    vmax: float | None = None,
    sensor_positions: ArrayLike | None = None,
) -> tuple[Figure, Axes]:
    """Plot a 2D pressure snapshot ``p(x, y)`` using ``p.T`` with ``origin='lower'``."""
    fig, target_ax = _resolve_axes(ax, figsize=(6.2, 5.4))
    arr = np.asarray(field, dtype=np.float64)
    if arr.shape != grid.shape:
        raise ValueError(f"Field shape {arr.shape} does not match grid shape {grid.shape}.")
    assert grid.dy is not None
    limit = float(np.max(np.abs(arr))) if vmax is None else float(vmax)
    limit = max(limit, 1e-16)
    extent = [grid.x0, grid.x0 + grid.lx, grid.y0, grid.y0 + grid.ly]
    im = target_ax.imshow(
        arr.T,
        origin="lower",
        extent=extent,
        cmap=cmap,
        vmin=-limit,
        vmax=limit,
        aspect="equal",
    )
    fig.colorbar(im, ax=target_ax, label="Pressure p (Pa)")
    if sensor_positions is not None:
        pts = np.asarray(sensor_positions, dtype=np.float64)
        target_ax.scatter(pts[:, 0], pts[:, 1], s=25, c="k", marker="o", label="Sensors")
        target_ax.legend(loc="upper right")
    target_ax.set_xlabel("x (m)")
    target_ax.set_ylabel("y (m)")
    target_ax.set_title(title)
    return fig, target_ax


def plot_seismograms(
    times: ArrayLike,
    traces: ArrayLike,
    *,
    labels: Sequence[str] | None = None,
    ax: Axes | None = None,
    title: str = "Sensor Seismograms",
    offset: float = 0.0,
) -> tuple[Figure, Axes]:
    """Plot one or more time-domain sensor traces ``p(t)``."""
    fig, target_ax = _resolve_axes(ax)
    t_arr = np.asarray(times, dtype=np.float64)
    tr = np.asarray(traces, dtype=np.float64)
    if tr.ndim == 1:
        tr = tr[None, :]
    for idx in range(tr.shape[0]):
        lbl = labels[idx] if labels is not None else f"Sensor {idx}"
        target_ax.plot(t_arr, tr[idx] + idx * offset, label=lbl)
    target_ax.set_xlabel("Time t (s)")
    target_ax.set_ylabel("Pressure p (Pa)")
    target_ax.set_title(title)
    target_ax.grid(True, alpha=0.3)
    target_ax.legend()
    return fig, target_ax


def plot_frequency_amplitude(
    frequencies: ArrayLike,
    phasors: ArrayLike,
    *,
    labels: Sequence[str] | None = None,
    ax: Axes | None = None,
    title: str = "Frequency-Domain Pressure Amplitude |P(f)|",
) -> tuple[Figure, Axes]:
    """Plot amplitude ``|P(f)|`` against frequency ``f`` (Hz)."""
    fig, target_ax = _resolve_axes(ax)
    f_arr = np.asarray(frequencies, dtype=np.float64)
    spec = np.asarray(phasors, dtype=np.complex128)
    if spec.ndim == 1:
        spec = spec[None, :]
    for idx in range(spec.shape[0]):
        lbl = labels[idx] if labels is not None else f"Sensor {idx}"
        target_ax.plot(f_arr, np.abs(spec[idx]), label=lbl)
    target_ax.set_xlabel("Frequency f (Hz)")
    target_ax.set_ylabel("|P(f)| (Pa)")
    target_ax.set_title(title)
    target_ax.grid(True, alpha=0.3)
    target_ax.legend()
    return fig, target_ax


def plot_frequency_phase(
    frequencies: ArrayLike,
    phasors: ArrayLike,
    *,
    labels: Sequence[str] | None = None,
    ax: Axes | None = None,
    unwrap: bool = False,
    title: str = "Frequency-Domain Phase arg(P(f)) [exp(-i omega t)]",
) -> tuple[Figure, Axes]:
    """Plot phase ``arg(P(f))`` in radians under the ``exp(-i omega t)`` convention."""
    fig, target_ax = _resolve_axes(ax)
    f_arr = np.asarray(frequencies, dtype=np.float64)
    spec = np.asarray(phasors, dtype=np.complex128)
    if spec.ndim == 1:
        spec = spec[None, :]
    for idx in range(spec.shape[0]):
        lbl = labels[idx] if labels is not None else f"Sensor {idx}"
        ph = np.angle(spec[idx])
        if unwrap:
            ph = np.unwrap(ph)
        target_ax.plot(f_arr, ph, label=lbl)
    target_ax.set_xlabel("Frequency f (Hz)")
    target_ax.set_ylabel("Phase (rad)")
    target_ax.set_title(title)
    target_ax.grid(True, alpha=0.3)
    target_ax.legend()
    return fig, target_ax
