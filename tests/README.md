# Tests Directory

Status: **Phase 2.2A Active** (`57 passed`).

Current and planned subdirectories aligned with development phases:
- `physics/`: **Active (M1.1–1.2A)** — `test_sources_and_analytical.py`, `test_media.py`.
- `numerical/`: **Active (M1.1–1.2B)** — `test_grid_and_stability.py`, `test_fdtd_validation.py`, `test_sponge_boundaries.py`, `test_interface_validation.py`.
- `measurements/`: **Active (M1.2B)** — `test_sensors_and_frequency.py`.
- `reconstruction/`: **Active (Phase 2.1–2.2A)** — `test_inverse_protocol.py`, `test_objectives.py` (complex residuals, LS/weighted/Gaussian-NLL objectives, per-axis breakdowns, `INV-001` truth-isolated evaluation). Regularisation, optimiser & adjoint gradient tests planned for Phase 2.2B–2.3.
- `validation/`: **Planned (Phase 2.4–3)** — End-to-end non-inverse-crime reconstruction benchmarks, noise sensitivity, and physical-model mismatch suites.
