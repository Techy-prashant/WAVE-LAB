"""Physical media, sources, absorbing boundaries, and analytical benchmarks."""

from wave_lab.physics.analytical import (
    dalembert_initial_displacement_1d,
    point_source_1d_freespace,
    point_source_2d_freespace,
    standing_wave_1d,
    standing_wave_2d,
)
from wave_lab.physics.boundaries import (
    ReflectionMetrics,
    SpongeConfig,
    build_sponge_damping_1d,
    build_sponge_damping_2d,
    compute_reflection_metrics,
    interior_slice_1d,
    interior_slice_2d,
    padded_grid_1d,
    padded_grid_2d,
)
from wave_lab.physics.media import AcousticMedium1D, AcousticMedium2D
from wave_lab.physics.sources import (
    PointSource1D,
    PointSource2D,
    build_spatial_weights_1d,
    build_spatial_weights_2d,
    gaussian_derivative_wavelet,
    ricker_wavelet,
    tone_burst_wavelet,
)

__all__ = [
    "AcousticMedium1D",
    "AcousticMedium2D",
    "PointSource1D",
    "PointSource2D",
    "ReflectionMetrics",
    "SpongeConfig",
    "build_spatial_weights_1d",
    "build_spatial_weights_2d",
    "build_sponge_damping_1d",
    "build_sponge_damping_2d",
    "compute_reflection_metrics",
    "dalembert_initial_displacement_1d",
    "gaussian_derivative_wavelet",
    "interior_slice_1d",
    "interior_slice_2d",
    "padded_grid_1d",
    "padded_grid_2d",
    "point_source_1d_freespace",
    "point_source_2d_freespace",
    "ricker_wavelet",
    "standing_wave_1d",
    "standing_wave_2d",
    "tone_burst_wavelet",
]
