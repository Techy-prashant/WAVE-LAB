"""Multi-shot phasor acquisition and blind reconstruction dataset loading.

Exposes only general forward acquisition utilities and the reconstruction
measurement loader (``ReconstructionDataset`` / ``load_reconstruction_dataset``).
Hidden ground-truth fields for blind benchmarks such as ``INV-001`` are
intentionally withheld from the public repository.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from wave_lab.measurements.frequency import extract_phasors
from wave_lab.measurements.sensors import SensorArray2D
from wave_lab.numerical.fdtd import solve_2d_fdtd
from wave_lab.numerical.grid import Grid2D
from wave_lab.numerical.stability import compute_cfl_limit
from wave_lab.physics.boundaries import SpongeConfig
from wave_lab.physics.media import AcousticMedium2D
from wave_lab.physics.sources import PointSource2D, ricker_wavelet
from wave_lab.reconstruction.parameterization import SquaredSlownessParameterization
from wave_lab.reconstruction.problem import AcquisitionGeometry, InverseProblemSpec


@dataclass(frozen=True)
class ReconstructionDataset:
    """Observations and known metadata exposed to inverse reconstruction algorithms."""

    problem: InverseProblemSpec
    y_clean: np.ndarray
    y_noisy: np.ndarray
    y_background_clean: np.ndarray
    source_phasors: np.ndarray
    noise_metadata: dict[str, Any]
    acquisition_summary: dict[str, Any]


def acquire_multishot_phasors(
    interior_medium: AcousticMedium2D,
    geometry: AcquisitionGeometry,
    *,
    sponge: SpongeConfig,
    f0_source: float,
    total_time: float,
    safety_factor: float = 0.75,
    min_ppw: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run multi-shot 2D FDTD with sponge padding and extract complex phasors.

    Returns ``(data_tensor, source_phasors, run_summary)`` where ``data_tensor``
    has shape ``(n_sources, n_sensors, n_frequencies)``.
    """
    wx, wy = sponge.widths_2d()
    padded_med = interior_medium.padded(wx, wy)
    sensors = SensorArray2D.from_positions(
        padded_med.grid, geometry.sensor_positions, sponge=sponge
    )
    SensorArray2D.from_positions(padded_med.grid, geometry.source_positions, sponge=sponge)

    dx = padded_med.grid.dx
    dy = padded_med.grid.dy
    assert dy is not None
    dt_limit = compute_cfl_limit(padded_med.c_max, dx, dy)
    dt = safety_factor * dt_limit
    nt = max(1, int(np.ceil(total_time / dt)))
    dt = total_time / nt

    wavelet = lambda t: ricker_wavelet(t, f0=f0_source)
    data = np.zeros(geometry.data_shape, dtype=np.complex128)
    source_phasors: np.ndarray | None = None
    f_max = max(2.5 * f0_source, float(np.max(geometry.frequencies)))

    for s_idx, (sx, sy) in enumerate(geometry.source_positions):
        src = PointSource2D(x=float(sx), y=float(sy), wavelet=wavelet, f_max=f_max)
        res = solve_2d_fdtd(
            padded_med.grid,
            padded_med,
            dt=dt,
            nt=nt,
            sources=[src],
            probes=sensors.as_probes(),
            boundary="sponge",
            sponge=sponge,
            safety_factor=max(safety_factor, 0.9),
            f_max=f_max,
            min_ppw=min_ppw,
        )
        assert res.probe_traces is not None
        meas = extract_phasors(
            res.times,
            res.probe_traces,
            geometry.frequencies,
            t_start=0.0,
            trim_to_cycles=False,
        )
        data[s_idx, :, :] = meas.phasors
        if source_phasors is None:
            src_sig = wavelet(res.times)[np.newaxis, :]
            src_meas = extract_phasors(
                res.times,
                src_sig,
                geometry.frequencies,
                t_start=0.0,
                trim_to_cycles=False,
            )
            source_phasors = src_meas.phasors[0]

    assert source_phasors is not None
    summary = {
        "forward_interior_shape": list(interior_medium.grid.shape),
        "forward_padded_shape": list(padded_med.grid.shape),
        "forward_dx": float(dx),
        "forward_dy": float(dy),
        "dt": float(dt),
        "nt": int(nt),
        "total_time": float(total_time),
        "cfl_safety_factor": float(safety_factor),
        "sponge_width": [int(wx), int(wy)],
        "sponge_power": float(sponge.power),
        "sponge_alpha": float(sponge.alpha),
        "f0_source": float(f0_source),
    }
    return data, source_phasors, summary


def load_reconstruction_dataset(dataset_dir: str | Path) -> ReconstructionDataset:
    """Load *only* reconstruction inputs and metadata (never ground truth)."""
    root = Path(dataset_dir)
    meta = json.loads((root / "config.json").read_text(encoding="utf-8"))
    with np.load(root / "reconstruction_data.npz") as npz:
        gm = npz["recon_grid_meta"]
        recon_grid = Grid2D(
            nx=int(gm[0]),
            ny=int(gm[1]),
            dx=float(gm[2]),
            dy=float(gm[3]),
            x0=float(gm[4]),
            y0=float(gm[5]),
        )
        param = SquaredSlownessParameterization(
            grid=recon_grid,
            c0=float(npz["c0"]),
            c_min=float(npz["c_min"]),
            c_max=float(npz["c_max"]),
            roi_mask=npz["roi_mask"],
        )
        geom = AcquisitionGeometry(
            source_positions=npz["source_positions"],
            sensor_positions=npz["sensor_positions"],
            frequencies=npz["frequencies"],
            c0=float(npz["c0"]),
        )
        problem = InverseProblemSpec(parameterization=param, geometry=geom)
        return ReconstructionDataset(
            problem=problem,
            y_clean=npz["y_clean"].copy(),
            y_noisy=npz["y_noisy"].copy(),
            y_background_clean=npz["y_background_clean"].copy(),
            source_phasors=npz["source_phasors"].copy(),
            noise_metadata=meta["noise_metadata"],
            acquisition_summary=meta["acquisition_summary"],
        )
