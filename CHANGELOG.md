# Changelog

All notable curated public milestones of **WAVE-LAB** are documented here.

## [Unreleased — Curated Research Foundation]

### Phase 1 — Forward Acoustic Simulation (Complete & Validated)
- Implemented 1D and 2D uniform Cartesian grids (`Grid1D`, `Grid2D`) with linear/bilinear sub-cell interpolation.
- Implemented explicit CFL stability validation (`StabilityError`) and points-per-wavelength dispersion checks.
- Implemented Ricker, Gaussian-derivative, and tone-burst sources with grid-normalized point injection (`1/dx`, `1/(dx*dy)`).
- Implemented analytical verification solutions (1D d'Alembert, 1D/2D standing modes, 1D/2D free-space Green's convolutions).
- Implemented constant-density heterogeneous media (`AcousticMedium1D`, `AcousticMedium2D`) and polynomial sponge absorbing boundaries (`SpongeConfig`, `compute_reflection_metrics`).
- Implemented virtual sensor arrays (`SensorArray1D`, `SensorArray2D`), $e^{-i\omega t}$ phasor extraction (`extract_phasors`, `extract_fft_spectrum`), planar interface reflection validation, and decoupled Matplotlib helpers (`visualization.py`).

### Phase 2.1 — Inverse Problem Formulation & Blind Benchmark (Complete)
- Implemented dimensionless squared-slowness contrast parameterisation $m(\mathbf{x}) = (c_0/c(\mathbf{x}))^2 - 1$ (`SquaredSlownessParameterization`).
- Implemented complex measurement-vector packing (`AcquisitionGeometry`, `InverseProblemSpec`) and circular complex Gaussian noise (`add_complex_gaussian_noise`).
- Published the blind `INV-001` synthetic dataset (`reconstruction_data.npz`, `config.json`) with non-inverse-crime grid separation and withheld ground truth.

### Phase 2.2A — Complex Residuals & Reconstruction Objectives (Complete)
- Implemented conjugate complex least-squares, amplitude-weighted least-squares, circular complex Gaussian negative log-likelihood, and per-axis residual breakdowns (`objectives.py`).
- Added GitHub-compatible LaTeX documentation (`math-rendering-test.md`), issue templates, CI notebook/link checks, and research-lab visuals.


## [2026-12-26] Research Progress Report Published

### Active Research Workspace — Phase 2.2B–2.6.1
- Published a research progress report covering inverse reconstruction, multi-frequency continuation, robust inversion, model mismatch, uncertainty calibration, reproducibility, and identifiability.
- Recorded the Phase 2.6.1 checkpoint: 88 tests passed in the active research workspace at commit `632d57b`.
- Documented the corrected attenuation convergence benchmark, bias–variance findings, pointwise coverage limitations, and requirements for Phase 3 experimental design.
- Added candidate research questions for calibration-aware measurement budgeting, bias-aware sensor placement, residual-based model-mismatch diagnosis, cycle-skipping-aware frequency selection, and failure-aware sensor networks.
- Clarified that the public code snapshot remains at Phase 2.2A; later implementation files and experiment artifacts are not yet fully mirrored in this repository.

