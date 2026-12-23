"""Numerical grids, stability checks, and explicit FDTD solvers."""

from wave_lab.numerical.fdtd import FDTDResult1D, FDTDResult2D, solve_1d_fdtd, solve_2d_fdtd
from wave_lab.numerical.grid import Grid1D, Grid2D
from wave_lab.numerical.stability import (
    StabilityError,
    StabilityReport,
    compute_cfl_limit,
    compute_courant_number,
    points_per_wavelength,
    validate_fdtd_stability,
)

__all__ = [
    "FDTDResult1D",
    "FDTDResult2D",
    "Grid1D",
    "Grid2D",
    "StabilityError",
    "StabilityReport",
    "compute_cfl_limit",
    "compute_courant_number",
    "points_per_wavelength",
    "solve_1d_fdtd",
    "solve_2d_fdtd",
    "validate_fdtd_stability",
]
